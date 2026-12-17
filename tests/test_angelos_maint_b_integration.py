"""B 组接入真实 ServiceHost/AgentService/SQLite；模型为确定性离线夹具。"""
from dataclasses import replace

import pytest

from shinku.agent_runtime import AgentBoundaryError, AgentSupplement
from shinku.agent_runtime.service import AgentClient
from shinku.angelos.task_presentation import project_task_presentation
import test_agent_recovery as recovery
from test_agent_questions import start
from test_agent_recovery import close
from test_agent_runtime_boundary import handle_from


def action(data, name):
    return next(row for row in data['allowed_actions'] if row['action'] == name)


def test_real_wait_cancel_and_late_answer_use_current_facts_without_replay(tmp_path):
    service, host, port, runtime, handle, question = start(tmp_path)
    try:
        view = port.status(handle.task_id)
        presentation = project_task_presentation(view, question=question)
        assert presentation['revision'] == handle.version
        assert action(presentation, 'answer')['allowed']
        assert not action(presentation, 'resume')['allowed']
        before = service.task_store.get(handle.task_id, requester='owner', session='angelos:one')
        for _ in range(3):
            assert project_task_presentation(port.status(handle.task_id), question=question) == presentation
        assert service.task_store.get(handle.task_id, requester='owner', session='angelos:one') == before
        port.cancel(handle)
        with pytest.raises(AgentBoundaryError, match='question_canceled'):
            port.answer_question(handle, question_id=question['id'], text='中文')
        stopped = port.status(handle.task_id)
        fresh = project_task_presentation(stopped, question=question)
        assert fresh['execution']['status'] == 'canceled'
        assert not action(fresh, 'answer')['allowed']
        assert not project_task_presentation(stopped, expected={'revision': view['revision']})['available']
        with pytest.raises(AgentBoundaryError, match='task_not_found'):
            host.port('foreign').status(handle.task_id)
        assert len(runtime.calls) == 1
    finally:
        close(service)


def test_real_stale_handle_and_revoked_grant_still_reject_displayed_action(tmp_path):
    service, host, port, runtime, handle, question = start(tmp_path)
    try:
        shown = project_task_presentation(port.status(handle.task_id), question=question)
        assert action(shown, 'answer')['allowed']
        port.supplement(handle, AgentSupplement('extra-input', '采用简洁的格式。'))
        with pytest.raises(AgentBoundaryError, match='task_version_conflict'):
            port.answer_question(handle, question_id=question['id'], text='中文')
        latest = handle_from(port.status(handle.task_id))
        authorize = service.authorize
        service.authorize = lambda scope, task, operation: replace(
            authorize(scope, task, operation), still_authorized=lambda: False)
        with pytest.raises(AgentBoundaryError, match='host_authorization_denied'):
            port.answer_question(latest, question_id=question['id'], text='中文')
        assert len(runtime.calls) == 1
        assert port.status(handle.task_id)['attempt'] == handle.attempt
        blocked = project_task_presentation(port.status(handle.task_id), question=question,
                                            action_blocks={'answer': 'host_authorization_denied'})
        assert action(blocked, 'answer')['reason'] == 'host_authorization_denied'
    finally:
        close(service)


@pytest.mark.parametrize('stage', ['during_write', 'after_receipt', 'after_verification', 'after_commit'])
def test_crash_restart_hints_match_actual_endpoints_without_replaying_effects(tmp_path, monkeypatch, stage):
    """复用真实子进程崩溃夹具；展示不写账本，是否恢复仍由原服务门决定。"""
    original_resume, original_factory = AgentClient.resume, recovery.service_at
    observations = []

    def restore_with_materials(*args, **kwargs):
        # 父进程恢复时装上真实资料存储，使补充请求走实际状态门；子进程
        # 在另一解释器导入原夹具，崩溃位置和写文件/核验步骤保持原样。
        return original_factory(*args, **{**kwargs, 'materials': True})

    def observe_resume(client, handle, *, request_key):
        view = client.status(handle.task_id)
        before = client._service.task_store.get(handle.task_id, requester=recovery.SCOPE.requester,
                                                session=recovery.SCOPE.session)
        presentation = project_task_presentation(view, question=None)
        assert client._service.task_store.get(handle.task_id, requester=recovery.SCOPE.requester,
                                              session=recovery.SCOPE.session) == before
        record = {'view': view, 'presentation': presentation}
        observations.append(record)
        if stage in {'after_receipt', 'after_verification'}:
            with pytest.raises(AgentBoundaryError, match='task_already_failed'):
                client.cancel(handle)
            assert action(presentation, 'cancel')['reason'] == 'task_already_failed'
            with pytest.raises(AgentBoundaryError, match='material_supplement_not_allowed'):
                client.supplement(handle, AgentSupplement('restart-extra', '合成补充资料'))
            record['supplement_hint'] = action(presentation, 'supplement')
        try:
            resumed = original_resume(client, handle, request_key=request_key)
        except AgentBoundaryError as exc:
            record['resume_error'] = exc.code
            raise
        record['resumed_attempt'] = resumed.attempt
        return resumed

    monkeypatch.setattr(recovery, 'service_at', restore_with_materials)
    monkeypatch.setattr(AgentClient, 'resume', observe_resume)
    # 原公共用例同时断言：崩溃后文件仍在、恢复不会再次执行写工具，未知
    # 写入效果拒绝恢复，已封存结果仅允许原交付链；这里不削弱任何断言。
    recovery.test_actual_process_crash_keeps_receipts_and_recovery_never_replays_command(tmp_path, stage)
    assert len(observations) == 1
    record = observations[0]
    if stage in {'after_receipt', 'after_verification'}:
        assert record['resumed_attempt'] == 2
        assert action(record['presentation'], 'resume')['allowed']
        assert record['supplement_hint']['reason'] == 'material_supplement_not_allowed'
        assert record['view']['execution']['finalization_pending'] is (stage == 'after_verification')
    elif stage == 'during_write':
        assert action(record['presentation'], 'resume')['requires_revalidation']
        assert record['resume_error'] == 'recovery_effect_unknown'
    else:
        assert not action(record['presentation'], 'resume')['allowed']
        assert record['resume_error'] == 'execution_already_committed'
