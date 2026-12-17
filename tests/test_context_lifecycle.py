"""当前步骤正文在有界摘要后可继续比较，旧历史/工具配对与原件保持独立。"""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from shinku.agent.work_state import digest
from shinku.agent_runtime.work_context import focused_tool_ids
from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
from shinku.llm.context_compaction import ContextCompactor
from shinku.llm.native_messages import validate_native_messages
from shinku.llm.working_context import WorkingContextPolicy
from test_context_compaction import Summarizer, bundle, payload
from test_working_context import native_group, unknown_window
from work_state_fixture import plan


@pytest.mark.parametrize('focus', ['current', 'other-binding', 'too-large'])
def test_phase_summary_keeps_current_comparison_groups_only_within_budget(monkeypatch, focus):
    unknown_window(monkeypatch)
    runtime = Summarizer('先前阶段已调查，旧结果见材料引用；当前比较尚未完成。')
    manager = ContextCompactor(runtime, aware=True, working_policy=WorkingContextPolicy(
        target_tokens=4200, trigger_tokens=6000, max_input_tokens=8000, summary_tokens=500))
    source = payload(15000)
    for index in range(6):
        body = ('FILE_A_LITERAL' if index == 4 else 'FILE_B_LITERAL' if index == 5 else 'old') + '原文。' * (1800 if focus == 'too-large' and index == 4 else 100)
        source['messages'] += native_group(index, body)
    original = deepcopy(source)
    try:
        manager.retain_tools('other' if focus == 'other-binding' else 'task', ('read-4', 'read-5'))
        manager.request('task', '阶段转换，接着比较当前两份原文')
        projected = manager.project(source, bundle(), 2, 'task')
        ids = [row['tool_call_id'] for row in projected['messages'] if row['role'] == 'tool']
        assert 'read-5' in ids
        assert ('read-4' in ids) is (focus == 'current')
        assert source == original
        assert len(runtime.calls) == (2 if focus == 'too-large' else 1)
        assert projected['messages'][0] == source['messages'][0]
        assert source['messages'][2] in projected['messages']
        validate_native_messages([m for m in projected['messages'] if m['role'] != 'system'])
        record = manager.db.execute('SELECT payload FROM context_compactions').fetchone()[0]
        assert 'FILE_A_LITERAL' in record and 'FILE_B_LITERAL' in record
        assert manager.status('task')['estimated_tokens'] <= 8000
    finally:
        manager.db.close()


@pytest.mark.parametrize('change', ['none', 'stale', 'changed-receipt', 'missing-receipt', 'other-step'])
def test_focus_comes_from_current_plan_and_bound_original_receipts(change):
    call = {'id': 'read-a', 'name': 'workspace_read_lines', 'status': 'ok'}
    proposal = plan(references=({'kind': 'tool_call', 'id': 'read-a'},))
    work = {'status': 'active', 'plan': proposal,
        'references': [{'kind': 'tool_call', 'id': 'read-a', 'step_id': 'inspect', 'receipt_sha256': digest(call)}]}
    task = {'tool_calls': [call]}
    if change == 'stale': work['status'] = 'requires_review'
    if change == 'changed-receipt': call['status'] = 'error'
    if change == 'missing-receipt': task['tool_calls'] = []
    if change == 'other-step': work['references'][0]['step_id'] = 'later'
    assert focused_tool_ids(work, task) == (('read-a',) if change == 'none' else ())


def test_focus_clears_with_execution_binding_and_cannot_expand_other_task():
    view = ReasoningView()
    runtime = AngelosRuntime(SimpleNamespace(), view, context_awareness=True)
    try:
        runtime.retain_tool_context(('unbound',))
        assert runtime.compactor._tool_focus == {}
        with runtime.bind_task('one'):
            runtime.retain_tool_context(('call-a',))
            assert runtime.compactor._tool_focus == {'one': frozenset({'call-a'})}
        assert runtime.compactor._tool_focus == {}
    finally:
        runtime.compactor.db.close()
        view.db.close()


def test_focus_does_not_narrow_the_native_protocol_call_id_limit(monkeypatch):
    unknown_window(monkeypatch)
    manager = ContextCompactor(Summarizer(), aware=True, working_policy=WorkingContextPolicy())
    ident = 'x' * 512
    group = native_group(1, '当前比较仍需要这段原文。')
    group[0]['tool_calls'][0]['id'] = group[1]['tool_call_id'] = ident
    validate_native_messages(group)
    source = payload(4000)
    source['messages'] += group
    try:
        manager.retain_tools('task', (ident,))
        manager.request('task', '保留当前比较原文')
        projected = manager.project(source, bundle(), 2, 'task')
        assert any(row.get('tool_call_id') == ident for row in projected['messages'])
    finally:
        manager.db.close()


def test_real_sdk_phase_summary_retains_two_workspace_sources_without_rereading(tmp_path, monkeypatch):
    """真实文件→计划绑定→主动整理→同一SDK链比较，原件与完整调用组独立核验。"""
    from shinku.agent_runtime import AgentTurnRequest
    from shinku.agent_runtime.demo import demo_service
    from shinku.agent_runtime.materials import TaskMaterialStore
    from shinku.angelos.host import ServiceHost
    from shinku.llm.context_compaction import is_summary_call
    from shinku.tools.workspace import build_workspace_tools
    from test_agent_conversation_loop import native_sdk
    from test_agent_runtime_boundary import settled
    unknown_window(monkeypatch)
    bodies = {'old.txt': 'OBSOLETE_BODY_' + 'x' * 7000,
        'a.txt': 'CURRENT_A_LITERAL\n' + 'alpha\n' * 50,
        'b.txt': 'CURRENT_B_LITERAL\n' + 'beta\n' * 50}
    for name, body in bodies.items():
        (tmp_path / name).write_text(body)
    service, tool, _ = demo_service(tmp_path)
    handlers = build_workspace_tools(tmp_path, authorize=lambda context, write: not write)
    for handler in handlers:
        service.executor.tool_host.registry.register(handler)
    original = service.authorize
    service.authorize = lambda *args: replace(original(*args),
        allowed_tools=frozenset(handler.tool_type for handler in handlers),
        policy=replace(original(*args).policy, risk_by_tool={handler.tool_type: 'low' for handler in handlers}))
    service.materials = TaskMaterialStore(service.task_store, approved_roots=(tmp_path,))
    ordinary = []
    proposal = plan(references=({'kind': 'tool_call', 'id': 'ctx-2'}, {'kind': 'tool_call', 'id': 'ctx-3'}))
    def respond(wire, count):
        if is_summary_call():
            return {'role': 'assistant', 'content': json.dumps({'summary': '早期调查已结束；旧文件原文保存在材料引用，当前继续比较两份已读文件。'})}, 'stop'
        ordinary.append(wire)
        index = len(ordinary)
        if index <= 3:
            name, args = 'workspace_read_lines', {'path': list(bodies)[index - 1]}
        elif index == 4:
            name, args = 'update_work_plan', {'expected_revision': 0, 'plan': proposal}
        elif index == 5:
            name, args = 'request_context_compaction', {'reason': '早期调查结束，继续当前两文件比较'}
        else:
            visible = {m['tool_call_id']: m['content'] for m in wire['messages'] if m['role'] == 'tool'}
            assert 'ctx-1' not in visible
            assert 'CURRENT_A_LITERAL' in visible['ctx-2'] and 'CURRENT_B_LITERAL' in visible['ctx-3']
            return {'role': 'assistant', 'content': json.dumps({'kind': 'final',
                'text': '两份当前原文都仍在输入中；没有再次读取，也没有修改文件。', 'task_outcome': 'completed'})}, 'stop'
        return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'ctx-' + str(index), 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(args)}}]}, 'tool_calls'
    try:
        with native_sdk(respond) as (runtime, wires):
            from shinku.llm.runtime import ProviderToolProfile
            runtime._tool_profile = lambda bundle: ProviderToolProfile(supports_native_tools=True, force_response_json=False)
            service.executor.profile = replace(service.executor.profile, runtime=runtime,
                runtime_meters_budget=True, native_tool_history=True, max_rounds=10)
            port = ServiceHost(service, requester='owner').port('one')
            handle = port.submit(AgentTurnRequest('compare', '读取合成文件并比较a与b，保留原文，不修改文件。'))
            result = settled(port, handle.task_id)
            assert result['status'] == 'completed', (result.get('reason'), port.result(handle.task_id).get('execution'), len(wires), len(ordinary))
            task = service.task_store.get(handle.task_id, requester='owner', session='angelos:one')
            assert all(wire.get('tools') for wire in ordinary)
            assert len(ordinary) == 6 and len(wires) == task['budget']['requests'] == 7
            assert sum(row['name'] == 'workspace_read_lines' for row in task['tool_calls']) == 3
            assert not any(row['name'] == 'task_material_read' for row in task['tool_calls'])
            manager = service.executor.profile.runtime.compactor
            records = manager.db.execute('SELECT payload FROM context_compactions WHERE binding=?', (handle.task_id,)).fetchall()
            assert len(records) == 1 and 'OBSOLETE_BODY_' in records[0][0]
            for wire in ordinary:
                validate_native_messages([m for m in wire['messages'] if m['role'] != 'system'])
            assert tool.calls == 0 and all((tmp_path / name).read_text() == body for name, body in bodies.items())
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
