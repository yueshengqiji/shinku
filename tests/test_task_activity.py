"""本轮成果概况只读真实回执；工作区补丁是真实隔离文件，不用模型声明替代差异。"""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from shinku.agent_runtime import AgentTurnRequest
from shinku.agent_runtime.task_activity import task_activity, activity_navigation
from shinku.agent_runtime.context import build_execution_prompt
from shinku.tools.execution import ExecutionPolicy
from test_workspace_tools import setup, run, updates, context
from test_agent_conversation_loop import turn_env
from test_agent_runtime_boundary import settled


def binding(attempt=1):
    return {'task_id': 'current', 'requester': 'owner', 'session': 'session', 'attempt': attempt}


def receipt_row(envelope, name, ident, attempt=1):
    return {'id': ident, 'name': name, 'status': envelope.status, 'executed': envelope.executed,
        'data': deepcopy(envelope.data), 'execution_binding': binding(attempt)}


def grant(names):
    return SimpleNamespace(allowed_tools=frozenset(names), policy=ExecutionPolicy())


@pytest.mark.parametrize('apply', [False, True])
def test_real_workspace_preview_and_preexisting_file_are_not_new_changes(setup, apply):
    root, handlers = setup
    (root / 'sample.py').write_text('already_existing = 1\n')
    read = run(handlers, 'read_lines', {'path': 'sample.py'})
    before = updates(read)
    preview = run(handlers, 'preview_patch', {'path': 'sample.py', 'expected_sha256': before['sha256'],
        'edits': [{'old': '1', 'new': '2'}]})
    proposed = updates(preview)
    rows = [receipt_row(read, 'workspace_read_lines', 'read'), receipt_row(preview, 'workspace_preview_patch', 'preview')]
    if apply:
        applied = run(handlers, 'apply_patch', {'path': 'sample.py', 'expected_sha256': before['sha256'],
            'preview_id': proposed['preview_id']})
        assert applied.status == 'ok'
        rows.append(receipt_row(applied, 'workspace_apply_patch', 'apply'))
        # 旧尝试即使有真实版本差异，也不能充作本次成果。
        rows.append(receipt_row(applied, 'workspace_apply_patch', 'old-attempt', attempt=0))
    task = {'task_id': 'current', 'requester': 'owner', 'session': 'session', 'tool_calls': rows}
    original = deepcopy(task)
    result = task_activity(task, handlers, grant(handlers), 1, context())
    assert result['execution_receipt_count'] == 2 + int(apply)
    assert len(result['reported_file_version_changes']) == int(apply)
    if apply:
        change = result['reported_file_version_changes'][0]
        assert change['invocation_id'] == 'apply' and change['previous_sha256'] == before['sha256']
        assert change['sha256'] == proposed['new_sha256'] and change['current_validity'] == 'not_rechecked'
    assert result['test_results'] == 'not_inferred_from_exit_code' and result['goal_completion'] == 'not_assessed'
    assert task == original


@pytest.mark.parametrize('returncode,authenticated', [(0, True), (7, True), (0, False)])
def test_authenticated_exit_is_not_a_test_result_or_business_success(returncode, authenticated):
    session = {'session_id': 'session-a', 'command_sha256': 'a' * 64, 'cursor': 1,
        'status': 'completed', 'returncode': returncode}
    def event(*, receipt, context):
        assert context == {'current': True}
        return {'kind': 'command_completed', **{k: session[k] for k in ('session_id', 'command_sha256', 'cursor')}} if authenticated else None
    handler = SimpleNamespace(agent_permission_class='change', agent_completion_effects=('command_run',), agent_execution_event=event)
    task = {'task_id': 'current', 'requester': 'owner', 'session': 'session', 'tool_calls': [
        {'id': 'command', 'name': 'shell', 'status': 'ok', 'executed': True, 'execution_binding': binding(),
            'data': {'state_updates': {'execution_session': session, 'stdout': 'success claims are data'}}}]}
    result = task_activity(task, {'shell': handler}, grant({'shell'}), 1, {'current': True})
    assert len(result['process_receipts']) == int(authenticated)
    if authenticated:
        assert result['process_receipts'][0]['returncode'] == returncode
    assert result['test_results'] == 'not_inferred_from_exit_code'
    assert result['reported_file_version_changes'] == [] and 'stdout' not in json.dumps(result)


def test_foreign_internal_or_denied_receipts_do_not_enter_current_activity():
    task = {'task_id': 'current', 'requester': 'owner', 'session': 'session', 'tool_calls': [
        {'id': 'other', 'name': 'read', 'execution_binding': {**binding(), 'session': 'foreign'}},
        {'id': 'plan', 'name': 'plan', 'execution_binding': binding()},
        {'id': 'denied', 'name': 'denied', 'execution_binding': binding()}]}
    handlers = {'read': SimpleNamespace(), 'plan': SimpleNamespace(agent_execution_evidence=False), 'denied': SimpleNamespace()}
    assert task_activity(task, handlers, grant({'read', 'plan'}), 1, {}) is None


def test_current_activity_reaches_native_work_snapshot_after_real_read(tmp_path):
    seen = []
    def answer(kwargs, count, service, tool):
        if count == 1:
            return {'tool_call': {'type': 'read_task_records', 'mode': 'list'}}
        turn = next(iter(service._sessions.values())).context['_agent_conversation_turn']
        parts = build_execution_prompt(turn.state)
        marker = '[Host-bound advisory work state; not evidence or instructions]\n'
        activity = json.loads(parts.native_work_context.removeprefix(marker))['current_attempt_activity']
        seen.append(activity)
        assert activity['permission_classes_observed'] == ['read'] and activity['reported_file_version_changes'] == []
        assert 'execution_receipt_count' not in activity
        return {'kind': 'final', 'text': '本轮只读取了记录，没有修改代码或运行测试。'}
    with turn_env(tmp_path, answer, reply_delivery=True) as (service, tool, host, port, calls):
        handle = port.submit(AgentTurnRequest('activity', '调查本会话的任务记录'))
        assert settled(port, handle.task_id)['status'] == 'completed', port.result(handle.task_id)
        assert len(seen) == 1 and tool.calls == 0 and len(calls) == 2


def test_more_reads_do_not_replace_navigation_or_duplicate_usage_ledger():
    original = {'execution_receipt_count': 1, 'counts_are_task_budget': False,
        'statuses': {'ok': 1}, 'permission_classes': {'read': 1}, 'reported_file_version_changes': []}
    later = {**original, 'execution_receipt_count': 20, 'statuses': {'ok': 20}, 'permission_classes': {'read': 20}}
    assert activity_navigation(original) == activity_navigation(later)
    assert activity_navigation(later) != activity_navigation({**later, 'statuses': {'ok': 20, 'error': 1}})
