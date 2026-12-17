"""材料热点的成本与安全回归；真实SQLite/授权变化，不读取任何运行数据。"""
from collections import Counter
import json
import sqlite3

import pytest

from shinku.agent.task_state import AgentTaskStore, new_task
from shinku.agent_runtime import AgentBoundaryError
from shinku.agent_runtime.materials import MaterialPolicy, MaterialSource, TaskMaterialStore, TaskMaterialSession
from shinku.phase_timing import bind_observer, summarize_phases


@pytest.fixture
def active(tmp_path):
    clock = [1000.0]
    ledger = AgentTaskStore(tmp_path / 'ledger #1.sqlite3', clock=lambda: clock[0], ttl_seconds=100)
    task = ledger.save(new_task(task_id='task', requester='owner', session='session',
                               request='合成材料核对', message_id='m', contract=None))
    task.update(status='running', execution_attempt=1)
    task = ledger.save(task)
    material = TaskMaterialStore(ledger, policy=MaterialPolicy(ttl_seconds=50))
    task['material_package'] = material.package(task, [MaterialSource(
        f'source-{i}', 'document', f'合成材料{i}', required=False) for i in range(32)], authorization_ref='fixture')
    task = ledger.save(task)
    session = TaskMaterialSession(material, task, still_authorized=lambda: True)
    yield ledger, material, task, session, clock
    ledger.close()


def test_material_checkpoint_uses_one_batch_prune_and_still_reads_current_twice_per_source(active, monkeypatch):
    ledger, material, task, session, _ = active
    calls = Counter()
    for obj, name in [(ledger, '_prune'), (ledger, 'read_current'), (material, 'prune')]:
        original = getattr(obj, name)
        def wrapped(*args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(obj, name, wrapped)
    events = []
    with bind_observer('fixture', events.append):
        session.checkpoint()
    assert task['material_information']['required_status'] == 'complete'
    assert len(task['material_information']['sources']) == 32
    assert calls == {'prune': 1, 'read_current': 64}
    phases = summarize_phases(events)['phases']
    assert phases[0]['phase'] == 'material_check' and phases[0]['samples'] == 1
    assert '合成材料' not in json.dumps(events, ensure_ascii=False)


def test_read_current_uses_no_write_lock_and_does_not_delete_expired_original(active):
    ledger, _, task, _, clock = active
    with sqlite3.connect(ledger.path) as writer:
        writer.execute('BEGIN IMMEDIATE')
        # 另一个SQLite写入者存在时，热点读取仍能得到已提交版本。
        assert ledger.read_current('task', requester='owner', session='session')['revision'] == task['revision']
        writer.rollback()
    assert ledger.read_current('task', requester='foreign', session='session') is None
    assert ledger.read_current('task', requester='owner', session='foreign') is None
    clock[0] += 101
    assert ledger.read_current('task', requester='owner', session='session') is None
    with ledger.reading() as db:
        assert db.execute('SELECT count(*) FROM agent_conversation_tasks').fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match='readonly'):
            db.execute('DELETE FROM agent_conversation_tasks')
    # 原生命周期入口仍真正执行过期清理。
    assert ledger.get('task', requester='owner', session='session') is None
    with ledger.reading() as db:
        assert db.execute('SELECT count(*) FROM agent_conversation_tasks').fetchone()[0] == 0


def test_waiting_user_and_unsettled_outbox_have_same_ttl_pin_as_lifecycle(active):
    ledger, _, task, _, clock = active
    task['status'] = 'waiting_user'
    ledger.save(task)
    clock[0] += 101
    assert ledger.read_current('task', requester='owner', session='session')['status'] == 'waiting_user'
    assert ledger.get('task', requester='owner', session='session')['status'] == 'waiting_user'
    from shinku.agent_runtime.result_events import ResultEventStore
    ResultEventStore(ledger)
    with ledger._transaction() as db:
        row = json.loads(db.execute('SELECT payload FROM agent_conversation_tasks WHERE task_id=?', ('task',)).fetchone()[0])
        row['status'] = 'completed'
        db.execute('UPDATE agent_conversation_tasks SET payload=? WHERE task_id=?', (json.dumps(row), 'task'))
        db.execute("INSERT INTO agent_result_events VALUES ('event','scope','task','pending',1000,'{}')")
    assert ledger.read_current('task', requester='owner', session='session')['status'] == 'completed'
    with ledger._transaction() as db:
        db.execute("UPDATE agent_result_events SET status='done'")
    assert ledger.read_current('task', requester='owner', session='session') is None


@pytest.mark.parametrize('change', ['cancel', 'attempt', 'permission', 'expire', 'revoke', 'version'])
def test_no_checkpoint_cache_can_hide_changed_authority_or_material(active, change):
    ledger, material, task, session, clock = active
    ref = task['material_package']['items'][0]['reference']
    session.checkpoint()
    if change in {'cancel', 'attempt'}:
        current = ledger.read_current('task', requester='owner', session='session')
        current.update({'cancel_requested': True} if change == 'cancel' else {'execution_attempt': 2})
        ledger.save(current)
    elif change == 'permission':
        session.still_authorized = lambda: False
    elif change == 'expire':
        clock[0] += 51
    elif change == 'revoke':
        material.revoke(ref, task=task)
    else:
        with ledger._transaction() as db:
            current = json.loads(db.execute('SELECT payload FROM agent_conversation_tasks WHERE task_id=?', ('task',)).fetchone()[0])
            current['material_package']['items'][0]['version'] = 'changed'
            db.execute('UPDATE agent_conversation_tasks SET payload=? WHERE task_id=?', (json.dumps(current), 'task'))
    with pytest.raises(AgentBoundaryError):
        session.read(ref, offset=0, length=20)


def test_missing_ledger_cannot_be_recreated_by_reading(active):
    ledger = active[0]
    ledger.path.unlink()
    with pytest.raises(sqlite3.OperationalError):
        ledger.read_current('task', requester='owner', session='session')
    assert not ledger.path.exists()


@pytest.mark.parametrize('reads', [3, 7])
def test_native_rollover_keeps_inputs_once_and_persists_hot_path_timing(tmp_path, reads):
    """走真实Service/SDK隔离传输；归档不重放原资料，执行绑定覆盖新增三段计时。"""
    from dataclasses import replace
    from shinku.agent_runtime import AgentScope
    from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
    from shinku.angelos.usage_view import UsageView
    from test_agent_conversation_loop import native_sdk
    from test_agent_reply_delivery import direct_env, result_for

    with direct_env(tmp_path, lambda *a: {}, materials=True) as (service, _, _, port, _):
        service.materials = TaskMaterialStore(service.task_store, policy=MaterialPolicy(max_refs=3))
        authorize = service.authorize
        service.authorize = lambda *a: replace(authorize(*a), material_sources=(
            MaterialSource('history', 'related_message', '合成初始背景', required=False),))
        def respond(payload, index):
            if index <= reads:
                return ({'role': 'assistant', 'content': '', 'tool_calls': [{
                    'id': f'call-{index}', 'type': 'function', 'function': {
                        'name': 'read_self_state', 'arguments': '{"scope":"tools"}'}}]}, 'tool_calls')
            return ({'role': 'assistant', 'content': json.dumps({
                'kind': 'final', 'text': '合成自查结束。', 'task_outcome': 'completed'}, ensure_ascii=False)}, 'stop')
        view, usage = ReasoningView(), UsageView(tmp_path / 'usage.sqlite3')
        try:
            with native_sdk(respond) as (runtime, calls):
                service.executor.profile = replace(service.executor.profile,
                    runtime=AngelosRuntime(runtime, view, usage_sink=usage, compaction_supported=False),
                    runtime_meters_budget=True, native_tool_history=True)
                result, _ = result_for(port, '连续只读自查')
                assert result['status'] == 'completed' and len(calls) == reads + 1
                for call in calls:
                    assert json.dumps(call['messages'], ensure_ascii=False).count('[Current supplied inputs;') == 1
                task = service._get(AgentScope('owner', 'angelos:one'), result['task_id'])
                assert task['material_package']['archived_tool_refs']
                assert task['material_package']['source_count'] == reads + 1
                phases = {r['phase'] for r in usage.read_phases([result['task_id']])}
                assert {'material_check', 'task_snapshot', 'prompt_build'} <= phases
        finally:
            view.db.close()
            usage.db.close()
