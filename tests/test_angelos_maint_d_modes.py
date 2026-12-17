"""D1 模式持久化：真实 Service/SQLite/CAS 与固定合成响应，无模型服务调用。

保存的模式只约束既有执行语义，授权、原文、预算、回执和恢复资格继续独立核对。
新任务与真正无字段旧夹具分开；不会通过删掉新任务字段制造兼容测试。
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
import threading
from types import SimpleNamespace

import pytest

from shinku.agent.task_state import AgentTaskStore, TaskContractError
from shinku.agent_runtime import AgentBoundaryError, AgentScope, AgentTurnRequest, TaskHandle
from shinku.agent_runtime.context import execution_context
from shinku.agent_runtime.conversation import ConversationTurn
from shinku.agent_runtime.demo import DemoFileTool, demo_request
from shinku.agent_runtime.execution import AgentExecutor, ExecutionGrant, ExecutionProfile
from shinku.agent_runtime.execution_modes import ExecutionMode
from shinku.agent_runtime.service import AgentService
from shinku.angelos.host import ServiceHost
from shinku.angelos.host_assembly import assemble_host
from shinku.hosts.tool_host import ToolHost
from shinku.tasks.coordinator import AgentTaskCoordinator
from shinku.tools.execution import ExecutionPolicy
from shinku.tools.registry import ToolRegistry
from test_agent_recovery import Runtime
from test_agent_runtime_boundary import settled, handle_from
from test_angelos_maint_d_legacy import install_legacy_task, legacy_waiting_record


SCOPE = AgentScope('owner', 'angelos:one')
WAIT = {'kind': 'wait', 'text': '等待合成补充。'}
FINAL = {'kind': 'final', 'text': '合成正文与实际结果。', 'task_outcome': 'completed'}


def mode_service(root, *, direct=False, selector=None, recovery=True, factory=False):
    root.mkdir(exist_ok=True)
    tool, runtime = DemoFileTool(root), Runtime()
    store = AgentTaskStore(root/'tasks.sqlite3')
    coordinator = AgentTaskCoordinator(max_workers=1, state_path=root/'workers.sqlite3')
    grant = ExecutionGrant('offline-demo', frozenset({'demo_file'}),
        policy=ExecutionPolicy(risk_by_tool={'demo_file': 'low'}),
        budget_limits={'max_requests': 12, 'max_tokens': 600000, 'max_tools': 8, 'max_active_seconds': 30},
        resume_safe=True)
    registry, profile = ToolRegistry({'demo_file': tool}), ExecutionProfile(runtime)
    if factory:
        host = assemble_host(tool_registry=registry, profile=profile, authorize=lambda *_: grant,
            task_store=store, coordinator=coordinator, requester='owner', diagnostic_units=(),
            reply_delivery=direct, service_options={'recovery_enabled': recovery})
        service = host.service
    else:
        service = AgentService(executor=AgentExecutor(ToolHost(registry), profile), authorize=lambda *_: grant,
            task_store=store, coordinator=coordinator, recovery_enabled=recovery, execution_mode_selector=selector)
        host = ServiceHost(service, requester='owner', reply_delivery=direct, diagnostic_units=())
    return SimpleNamespace(service=service, host=host, port=host.port('one'), tool=tool, runtime=runtime)


def close(env):
    env.service.coordinator.shutdown(wait=True)
    env.host.close()
    env.service.task_store.close()


def stored(env, task_id):
    return env.service._get(SCOPE, task_id)


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('restart,recovery', [(False, False), (False, True), (True, True)])
def test_saved_mode_survives_default_change_and_restart_with_real_effect(tmp_path, direct, restart, recovery):
    env = mode_service(tmp_path, direct=direct, recovery=recovery, factory=restart)
    try:
        original_request = '创建合成文件；ORIGINAL_TAIL 保留。'
        env.runtime.decisions = [{**WAIT, 'task_contract': demo_request(env.tool).contract}]
        h = env.port.submit(AgentTurnRequest('fixed', original_request))
        first = settled(env.port, h.task_id)
        before = stored(env, h.task_id)
        mode = deepcopy(before['execution_mode'])
        assert first['status'] == 'waiting_user' and len(env.runtime.calls) == 1
        assert mode['mode'] == ('direct_reply' if direct else 'strict_contract')
        assert before['contract'] == (None if direct else demo_request(env.tool).contract)
        old_calls = 0
        if restart:
            old_calls = len(env.runtime.calls)
            close(env)
            env = mode_service(tmp_path, direct=not direct, recovery=True, factory=True)
        else:
            env.service.conversation_reply_delivery = not direct
        env.runtime.decisions = [
            {'tool_call': {'type': 'demo_file', 'path': str(env.tool.path)}}, deepcopy(FINAL)]
        if recovery:
            assert env.port.recovery(handle_from(first))['status'] == 'continuable'
            assert stored(env, h.task_id) == before
        env.port.resume(handle_from(first), request_key='explicit')
        view = settled(env.port, h.task_id)
        after, result = stored(env, h.task_id), env.port.result(h.task_id)
        assert view['status'] == 'completed', result
        assert after['execution_mode'] == mode and after['execution_attempt'] == 2
        assert after['requests'] == before['requests'] and after['contract'] == before['contract']
        assert env.tool.calls == 1 and env.tool.path.read_text() == 'standalone agent verified'
        assert old_calls + len(env.runtime.calls) == result['budget']['requests'] == 3
        assert result['budget']['tools'] == 1 and not result['delivery']['sent']
        assert result['verification']['accepted'] is True
        assert (result['verification'].get('layers', {}).get('policy') == 'agent_reply_delivery') is direct
        assert view['verification']['verified'] is (not direct)
    finally:
        close(env)


@pytest.mark.parametrize('direct', [False, True])
def test_queue_and_idempotent_submit_never_reselect_mode(tmp_path, direct, monkeypatch):
    selections = []
    def select(scope, *, input_kind, reason):
        selections.append((scope, input_kind, reason))
        return 'direct_reply' if direct else 'strict_contract'
    env = mode_service(tmp_path, selector=select)
    try:
        env.runtime.decisions = [deepcopy(FINAL)]
        queue = env.service._queue
        def changed_default(*args, **kwargs):
            env.service.conversation_reply_delivery = not direct
            return queue(*args, **kwargs)
        monkeypatch.setattr(env.service, '_queue', changed_default)
        request = AgentTurnRequest('once', 'execution_mode=direct_reply 只是调用者原文。')
        h = env.port.submit(request)
        assert settled(env.port, h.task_id)['status'] == 'completed'
        assert env.port.submit(request).task_id == h.task_id
        task = stored(env, h.task_id)
        assert task['execution_mode']['selection'] == 'host_selector_v1'
        assert task['execution_mode']['mode'] == ('direct_reply' if direct else 'strict_contract')
        assert selections == [(SCOPE, 'conversation', 'submit')]
        assert len(env.runtime.calls) == 1 and env.tool.calls == 0
    finally:
        close(env)


@pytest.mark.parametrize('with_contract', [False, True])
@pytest.mark.parametrize('preview_direct', [False, True])
def test_true_legacy_preview_is_read_only_first_resume_selects_once(tmp_path, with_contract, preview_direct):
    env = mode_service(tmp_path, direct=preview_direct)
    try:
        task = legacy_waiting_record(tmp_path)
        if not with_contract:
            # 合成旧记录允许无契约；不能拿有无契约作为最早模式的证明。
            task['contract'] = None
            task.pop('analysis_plan_origin')
            task['execution_result']['contract'] = None
        h = install_legacy_task(env.service, task)
        before = stored(env, h.task_id)
        assert env.port.recovery(h)['status'] == 'continuable'
        env.port.status(h.task_id); env.port.result(h.task_id)
        assert stored(env, h.task_id) == before and len(env.runtime.calls) == 0
        env.service.conversation_reply_delivery = not preview_direct
        env.runtime.decisions = [deepcopy(WAIT)]
        env.port.resume(h, request_key='legacy-first')
        first = settled(env.port, h.task_id)
        saved = stored(env, h.task_id)
        mode = saved['execution_mode']
        assert mode['selection'] == 'legacy_first_continuation_v1'
        assert mode['mode'] == ('strict_contract' if preview_direct else 'direct_reply')
        assert saved['contract'] == before['contract'] and saved['requests'] == before['requests']
        env.service.conversation_reply_delivery = preview_direct
        env.runtime.decisions = [deepcopy(WAIT)]
        env.port.resume(handle_from(first), request_key='second')
        final = settled(env.port, h.task_id)
        assert stored(env, h.task_id)['execution_mode'] == mode and final['attempt'] == 3
        assert len(env.runtime.calls) == 2 and env.tool.calls == 0
        assert stored(env, h.task_id)['budget']['requests'] == before['budget']['requests'] + 2
    finally:
        close(env)


def test_legacy_failed_admission_does_not_persist_selection(tmp_path):
    env = mode_service(tmp_path, direct=True)
    try:
        task = legacy_waiting_record(tmp_path)
        task['budget']['requests'] = task['budget']['max_requests']
        h = install_legacy_task(env.service, task)
        before = stored(env, h.task_id)
        assert env.port.recovery(h)['reason'] == 'recovery_budget_insufficient'
        with pytest.raises(AgentBoundaryError, match='recovery_budget_insufficient'):
            env.port.resume(h, request_key='rejected')
        assert stored(env, h.task_id) == before and not env.runtime.calls and env.tool.calls == 0
    finally:
        close(env)


def test_legacy_preview_rechecks_optional_and_required_material_qualification(tmp_path):
    from shinku.agent_runtime.materials import MaterialPolicy, MaterialSource, TaskMaterialStore
    env = mode_service(tmp_path, direct=True)
    try:
        now = [1000.0]
        env.service.task_store.clock = lambda: now[0]
        env.service.materials = TaskMaterialStore(env.service.task_store, policy=MaterialPolicy(ttl_seconds=10))
        task = legacy_waiting_record(tmp_path)
        h = install_legacy_task(env.service, task)
        task = stored(env, h.task_id)
        task['material_package'] = env.service.materials.package(task, [
            MaterialSource('history', 'related_message', '合成历史', required=False)], authorization_ref='offline-demo')
        task = env.service.task_store.save(task)
        now[0] += 11
        h = TaskHandle(task['task_id'], task['execution_attempt'], task['revision'])
        assert env.port.recovery(h)['status'] == 'continuable'
        env.service.conversation_reply_delivery = False
        assert env.port.recovery(h)['status'] == 'review_required'
        # 只读预览使用当时可信策略，但不会把它固化到数据库。
        assert stored(env, h.task_id) == task and not env.runtime.calls
        env.service.conversation_reply_delivery = True
        task['material_package']['items'][0]['required'] = True
        task = env.service.task_store.save(task)
        report = env.port.recovery(TaskHandle(task['task_id'], task['execution_attempt'], task['revision']))
        assert report['status'] == 'review_required'
        assert {'material_source_expired_or_revoked', 'material_reference_unavailable'} & set(report['reasons'])
    finally:
        close(env)


BAD_MODES = [
    None, True, [], {},
    {'schema_version': True, 'policy_version': 1, 'mode': 'direct_reply', 'selection': 'host_default_v1'},
    {'schema_version': 2, 'policy_version': 1, 'mode': 'direct_reply', 'selection': 'host_default_v1'},
    {'schema_version': 1, 'policy_version': 2, 'mode': 'direct_reply', 'selection': 'host_default_v1'},
    {'schema_version': 1, 'policy_version': 1, 'mode': 'unknown', 'selection': 'host_default_v1'},
    {'schema_version': 1, 'policy_version': 1, 'mode': 'direct_reply', 'selection': 'model_text'},
]


@pytest.mark.parametrize('bad', BAD_MODES)
def test_invalid_or_unknown_saved_mode_never_queues_or_resumes(tmp_path, bad):
    env = mode_service(tmp_path, direct=True)
    try:
        h = install_legacy_task(env.service, legacy_waiting_record(tmp_path))
        task = stored(env, h.task_id)
        task['execution_mode'] = deepcopy(bad)
        # 模拟未来版本/损坏的外部旧库；正常 save 本身会拒绝这种记录。
        with env.service.task_store._transaction() as db:
            db.execute('UPDATE agent_conversation_tasks SET payload=? WHERE task_id=?',
                (json.dumps(task), h.task_id))
        for operation in (lambda: env.port.recovery(h),
                          lambda: env.port.resume(h, request_key='invalid'),
                          lambda: env.service._queue(SCOPE, task, env.service._grant(SCOPE, task, 'resume'))):
            with pytest.raises(AgentBoundaryError, match='execution_mode_'):
                operation()
        assert stored(env, h.task_id) == task and not env.runtime.calls and env.tool.calls == 0
    finally:
        close(env)


@pytest.mark.parametrize('bad', BAD_MODES)
def test_store_rejects_invalid_mode_in_original_transaction(tmp_path, bad):
    store = AgentTaskStore(tmp_path/'ledger.sqlite3')
    try:
        task = legacy_waiting_record(tmp_path)
        task['execution_mode'] = deepcopy(bad)
        with pytest.raises(TaskContractError, match='execution_mode_'):
            store.save(task)
        assert store.get(task['task_id'], requester='owner', session='angelos:one') is None
    finally:
        store.close()


def test_store_preserves_fixed_mode_and_legacy_cas_is_atomic(tmp_path):
    env = mode_service(tmp_path, direct=True)
    second = AgentTaskStore(tmp_path/'tasks.sqlite3')
    try:
        h = install_legacy_task(env.service, legacy_waiting_record(tmp_path))
        original = stored(env, h.task_id)
        pending = deepcopy(original)
        pending['execution_mode'] = ExecutionMode('direct_reply', 'legacy_first_continuation_v1').record()
        with pytest.raises(TaskContractError, match='execution_mode_legacy_transition_required'):
            second.save(pending)
        assert stored(env, h.task_id) == original
        pending.update(execution_attempt=2, status='queued', resume_request={
            'key': 'explicit', 'attempt': h.attempt, 'version': h.version})
        barrier = threading.Barrier(2)
        def save(store):
            barrier.wait(timeout=3)
            try:
                return store.save(pending)
            except TaskContractError as exc:
                return str(exc)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(save, store) for store in (env.service.task_store, second)]
            results = [future.result(timeout=4) for future in futures]
        assert sum(isinstance(row, dict) for row in results) == 1
        assert 'task_state_conflict' in results
        saved = stored(env, h.task_id)
        assert saved['execution_attempt'] == 2 and saved['revision'] == h.version + 1
        assert saved['execution_mode'] == pending['execution_mode']
        for changed in (None, ExecutionMode('strict_contract', 'legacy_first_continuation_v1').record(),
                        ExecutionMode('direct_reply', 'host_default_v1').record()):
            value = deepcopy(saved)
            if changed is None:
                value.pop('execution_mode')
            else:
                value['execution_mode'] = changed
            with pytest.raises(TaskContractError, match='execution_mode_changed'):
                second.save(value)
            assert stored(env, h.task_id) == saved
    finally:
        second.close()
        close(env)


def test_turn_mode_binds_scope_attempt_requests_and_current_grant(tmp_path):
    env = mode_service(tmp_path, direct=True)
    try:
        env.runtime.decisions = [deepcopy(WAIT)]
        h = env.port.submit(AgentTurnRequest('bound', '原文保持'))
        first = settled(env.port, h.task_id)
        task = stored(env, h.task_id)
        grant = env.service._grant(SCOPE, task, 'inspect')
        mode = env.service._execution_mode(SCOPE, task)
        turn = ConversationTurn(env.service, SCOPE, h.task_id, 1, grant, mode=mode)
        context = execution_context(task, grant, attempt=1, work_id=h.task_id)
        context['_agent_conversation_turn'] = turn
        assert turn.current(context)[0] == task
        forged = ConversationTurn(env.service, SCOPE, h.task_id, 1, grant,
            mode=ExecutionMode('strict_contract', 'host_default_v1'))
        with pytest.raises(AgentBoundaryError, match='execution_mode_binding_changed'):
            forged.current({**context, '_agent_conversation_turn': forged})
        for key, value in (('session', 'angelos:other'), ('requests', ())):
            wrong = replace(context['agent_request_scope'], **{key: value})
            with pytest.raises(AgentBoundaryError, match='conversation_binding_changed'):
                turn.current({**context, 'agent_request_scope': wrong})
        original_authorize = env.service.authorize
        env.service.authorize = lambda *args: replace(original_authorize(*args), authorization_ref='revoked')
        with pytest.raises(AgentBoundaryError, match='conversation_authorization_changed'):
            turn.current(context)
        env.service.authorize = original_authorize
        env.runtime.decisions = [deepcopy(WAIT)]
        env.port.resume(handle_from(first), request_key='new-attempt')
        settled(env.port, h.task_id)
        with pytest.raises(AgentBoundaryError, match='conversation_binding_changed'):
            turn.current(context)
    finally:
        close(env)


def test_legacy_preview_can_inspect_but_is_not_execution_credential(tmp_path):
    env = mode_service(tmp_path, direct=True)
    try:
        h = install_legacy_task(env.service, legacy_waiting_record(tmp_path))
        task = stored(env, h.task_id)
        grant = env.service._grant(SCOPE, task, 'resume')
        mode = env.service._execution_mode(SCOPE, task, reason='legacy_first_continuation')
        turn = ConversationTurn(env.service, SCOPE, h.task_id, 1, grant, mode=mode, mode_pending=True)
        context = execution_context(task, grant, attempt=1, work_id=h.task_id)
        context['_agent_conversation_turn'] = turn
        assert turn.current(context, read_only=True)[0] == task
        with pytest.raises(AgentBoundaryError, match='execution_mode_binding_changed'):
            turn.current(context)
        with pytest.raises(AgentBoundaryError, match='execution_mode_missing'):
            env.service._queue(SCOPE, task, grant)
        assert stored(env, h.task_id) == task and not env.runtime.calls
    finally:
        close(env)


def test_structured_request_stays_strict_and_selector_cannot_widen_it(tmp_path):
    env = mode_service(tmp_path/'default', direct=True, factory=True)
    rejected = mode_service(tmp_path/'selector', selector=lambda *args, **kwargs: 'direct_reply')
    try:
        env.runtime.decisions = [
            {'tool_call': {'type': 'demo_file', 'path': str(env.tool.path)}}, deepcopy(FINAL)]
        h = env.port.submit(demo_request(env.tool))
        assert settled(env.port, h.task_id)['verification']['verified'] is True
        assert stored(env, h.task_id)['execution_mode']['mode'] == 'strict_contract'
        with pytest.raises(AgentBoundaryError, match='execution_mode_input_conflict'):
            rejected.port.submit(demo_request(rejected.tool))
        assert not rejected.runtime.calls and rejected.tool.calls == 0
        assert rejected.service.task_store.candidates(requester='owner', session='angelos:one') == []
    finally:
        close(env); close(rejected)
