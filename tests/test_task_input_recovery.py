"""可控时钟复现隔夜回答；重建用户输入不能续期外部资料或绕过恢复门。"""
from dataclasses import replace
import json

import pytest

from shinku.agent_runtime import AgentBoundaryError
from shinku.agent_runtime.materials import MaterialSource
from shinku.angelos.host import ServiceHost
from test_agent_questions import WAIT, FINAL, start
from test_agent_recovery import Runtime, service_at, close
from test_agent_runtime_boundary import settled, handle_from


def pending_saved_answer(tmp_path):
    service, host, port, runtime, handle, question = start(tmp_path)
    runtime.decisions = [dict(WAIT, text='请确认继续整理。'), FINAL]
    port.answer_question(handle, question_id=question['id'], text='中文')
    view = settled(port, handle.task_id)
    question = port.question(handle.task_id)
    original = service.authorize
    service.authorize = lambda scope, task, op: replace(original(scope, task, op), resume_safe=False) if op == 'resume' else original(scope, task, op)
    with pytest.raises(AgentBoundaryError, match='resume_effects_unconfirmed'):
        port.answer_question(handle_from(view), question_id=question['id'], text='继续')
    service.authorize = original
    task = service.task_store.read_current(handle.task_id, requester='owner', session='angelos:one')
    return service, host, port, runtime, handle_from(view), question, task


def material_rows(service, task):
    with service.task_store.reading() as db:
        return {ref: raw for ref, raw in db.execute('SELECT reference,payload FROM agent_task_materials WHERE task_id=?', (task['task_id'],))}


@pytest.mark.parametrize('restart', [False, True])
def test_overnight_answer_gets_new_input_references_and_does_not_replay(tmp_path, restart):
    service, host, port, runtime, handle, question, task = pending_saved_answer(tmp_path)
    now = service.task_store.clock() + 86400
    previous = material_rows(service, task)
    old_refs = [r['reference'] for r in task['material_package']['items'] if r['kind'] == 'clarification']
    assert len(old_refs) == 2
    if restart:
        close(service)
        service, _, _, runtime = service_at(tmp_path, Runtime([FINAL]), materials=True)
        host = ServiceHost(service, requester='owner', reply_delivery=True)
        port = host.port('one')
    service.task_store.clock = lambda: now
    try:
        calls_before = len(runtime.calls)
        result = port.answer_question(handle, question_id=question['id'], text='继续')
        assert settled(port, handle.task_id)['status'] == 'completed'
        current = service.task_store.read_current(handle.task_id, requester='owner', session='angelos:one')
        new_refs = [r['reference'] for r in current['material_package']['items'] if r['kind'] == 'clarification']
        assert set(old_refs).isdisjoint(new_refs) and len(new_refs) == 2
        assert all(material_rows(service, task)[ref] == previous[ref] for ref in old_refs)
        assert len(current['requests']) == 3 and len(current['material_supplements']) == 2
        assert len(current['recovery_history'][-1]['input_material_refreshes']) == 2
        assert len(runtime.calls) == calls_before + 1 and result.attempt == 3
        assert '中文' in runtime.calls[-1]['user_prompt'] and '继续' in runtime.calls[-1]['user_prompt']
        port.answer_question(handle, question_id=question['id'], text='继续')
        assert len(runtime.calls) == calls_before + 1
        for ref in old_refs:
            with pytest.raises(AgentBoundaryError, match='material_source_expired_or_revoked'):
                service.materials._record(ref, current)
    finally:
        close(service)


@pytest.mark.parametrize('failure', ['revoked', 'changed_input', 'forged_content', 'external', 'denied', 'cancelled'])
def test_only_matching_user_input_is_renewed_and_review_stays_readonly(tmp_path, failure):
    service, host, port, runtime, handle, question, task = pending_saved_answer(tmp_path)
    store = service.task_store
    first = next(r for r in task['material_package']['items'] if r['kind'] == 'clarification')
    try:
        if failure == 'revoked':
            service.materials.revoke(first['reference'], task=task)
        elif failure == 'changed_input':
            task['requests'][1]['text'] = '已改动的输入'
            # 正常 save 本身拒绝篡改原请求；此处故意模拟库中来源与原件不一致。
            with store._transaction() as db:
                db.execute('UPDATE agent_conversation_tasks SET payload=? WHERE task_id=?', (json.dumps(task), task['task_id']))
        elif failure == 'forged_content':
            with store._transaction() as db:
                r = service.materials.decode(db.execute('SELECT payload FROM agent_task_materials WHERE reference=?', (first['reference'],)).fetchone()[0])
                r['content'] = '伪造内容'
                db.execute('UPDATE agent_task_materials SET payload=? WHERE reference=?', (service.materials.encode(r), first['reference']))
        elif failure == 'external':
            row = service.materials.retain(task, MaterialSource('external-document', 'document', '必须重新核验的外部原件'), authorization_ref='fixture')
            task['material_package']['items'].append(row)
            task = store.save(task)
        elif failure == 'denied':
            original = service.authorize
            service.authorize = lambda *args: replace(original(*args), still_authorized=lambda: False)
        elif failure == 'cancelled':
            port.cancel(handle_from(port.status(task['task_id'])))
            task = store.read_current(handle.task_id, requester='owner', session='angelos:one')
        now = store.clock() + 86400
        store.clock = lambda: now
        before = material_rows(service, task)
        calls = len(runtime.calls)
        if failure == 'cancelled':
            port.resume(handle_from(port.status(handle.task_id)), request_key='explicit-cancelled-resume')
            assert settled(port, handle.task_id)['status'] == 'completed'
            assert len(runtime.calls) == calls + 1
            return
        # 使用当前句柄做恢复预检，避免测试被回答版本冲突提前挡住。
        with pytest.raises(AgentBoundaryError):
            port.resume(handle_from(port.status(handle.task_id)), request_key='blocked-review')
        assert len(runtime.calls) == calls and material_rows(service, task) == before
    finally:
        close(service)


def test_input_refresh_cannot_borrow_another_task_or_expired_lease_authority(tmp_path):
    import copy
    service, host, port, runtime, handle, question, task = pending_saved_answer(tmp_path)
    first = next(r for r in task['material_package']['items'] if r['kind'] == 'clarification')
    try:
        foreign = copy.deepcopy(task)
        foreign.update(task_id='foreign-task', requester='foreign', session='angelos:foreign')
        foreign.pop('execution_result', None)
        foreign = service.task_store.save(foreign)
        assert service.materials.recoverable_input(first['reference'], task=foreign, still_authorized=lambda: True) is None
        now = service.task_store.clock() + 7200
        service.task_store.clock = lambda: now
        with pytest.raises(AgentBoundaryError, match='material_authorization_denied'):
            service.materials.recoverable_input(first['reference'], task=task, still_authorized=lambda: False)
        with pytest.raises(AgentBoundaryError, match='material_source_expired_or_revoked'):
            service.materials.resolve(first['reference'], task=task, still_authorized=lambda: True)
    finally:
        close(service)


def test_revocation_between_review_and_registration_cannot_publish_fresh_input(tmp_path, monkeypatch):
    service, host, port, runtime, handle, question, task = pending_saved_answer(tmp_path)
    now = service.task_store.clock() + 7200
    service.task_store.clock = lambda: now
    original = service.materials._retain
    first = next(r for r in task['material_package']['items'] if r['kind'] == 'clarification')
    def revoke_during_stage(*args, **kwargs):
        row = original(*args, **kwargs)
        # 模拟原件撤销在预检之后落盘；旧引用已过期，普通 revoke 自身会拒绝读取。
        with service.task_store._transaction() as db:
            value = service.materials.decode(db.execute('SELECT payload FROM agent_task_materials WHERE reference=?', (first['reference'],)).fetchone()[0])
            value['revoked'] = True
            db.execute('UPDATE agent_task_materials SET payload=? WHERE reference=?', (service.materials.encode(value), first['reference']))
        return row
    monkeypatch.setattr(service.materials, '_retain', revoke_during_stage)
    try:
        with pytest.raises(AgentBoundaryError, match='material_input_refresh_unavailable'):
            port.answer_question(handle, question_id=question['id'], text='继续')
        current = service.task_store.read_current(task['task_id'], requester='owner', session='angelos:one')
        assert current['material_package'] == task['material_package'] and current['execution_attempt'] == 2
        assert len(runtime.calls) == 2
    finally:
        close(service)
