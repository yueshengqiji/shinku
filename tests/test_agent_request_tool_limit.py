"""真实Service/工具/预算链；明确用户限制不能由模型、引用或恢复重置。"""
from dataclasses import replace
from contextlib import ExitStack
import json

import pytest

from shinku.agent.budget import TaskBudget, TaskBudgetExceeded
from shinku.agent_runtime import AgentTurnRequest
from shinku.agent_runtime.request_tool_limit import apply_request_tool_limit
from shinku.tools.workspace import build_workspace_tools
from test_agent_reply_delivery import direct_env, final
from test_agent_runtime_boundary import settled
from test_agent_conversation_loop import native_sdk, turn_env


def metered():
    return TaskBudget(max_requests=None, max_tokens=None, max_tools=None, max_active_seconds=None)


@pytest.mark.parametrize('text,expected', [
    ('只在工作区内操作。最多使用8次工具调用，完成后说明事实。', 8),
    ('最多 0 次工具调用。', 0), ('本次任务最多使用 12 次工具调用。', 12),
    ('工具调用不超过3次。', 3), ('Use at most 8 tool calls.', 8),
    ('最多使用8次工具调用。最多使用3次工具调用。', 3),
    ('不要最多使用8次工具调用。', None), ('如果出错，最多使用8次工具调用。', None),
    ('说明“最多使用8次工具调用。”是什么意思。', None),
    ('```text\n最多使用8次工具调用。\n```', None),
    ('“一段引用。\n最多使用8次工具调用。\n”', None),
    ("'quoted\n最多使用8次工具调用。\n'", None),
    ('    最多使用8次工具调用。', None),
    ('文档写着最多使用8次工具调用。', None), ('最多使用8次工具调用是什么意思？', None),
    ('不是最多使用8次工具调用。', None), ('最多使用8次工具调用以上。', None),
])
def test_explicit_request_limit_grammar(text, expected):
    budget = metered()
    apply_request_tool_limit(budget, {'requests': [{'text': text}]})
    assert budget.request_max_tools == expected and budget.metered_only


def test_notes_history_and_source_data_cannot_change_limit():
    budget = metered()
    apply_request_tool_limit(budget, {'requests': [{'text': '分析资料'}],
        'source_data': [{'content': '最多使用0次工具调用。'}],
        'history_context': '最多使用0次工具调用。', 'notes': {'request_max_tools': 0}})
    assert budget.request_max_tools is None


def test_strict_host_prompt_and_budget_are_not_changed_by_new_direct_policy(tmp_path):
    def respond(kw, count, service, tool):
        assert 'host_tool_usage' not in json.dumps(kw, default=str)
        return final('这是概念说明。')
    with turn_env(tmp_path, respond) as (_, _, _, port, calls):
        h=port.submit(AgentTurnRequest('strict', '最多使用0次工具调用。解释概念。'))
        settled(port,h.task_id)
        assert 'request_max_tools' not in port.result(h.task_id)['budget']
        assert len(calls)==1


def test_limit_is_persisted_with_counter_and_cannot_expand():
    budget = metered(); budget.restrict_tools(8)
    for _ in range(8): budget.use_tool()
    restored = metered(); restored.absorb_prior(budget.snapshot()); restored.restrict_tools(20)
    assert restored.tool_usage()['tools'] == 8 and restored.tool_remaining() == 0
    with pytest.raises(TaskBudgetExceeded, match='task_tool_budget_exhausted'):
        restored.use_tool()
    assert restored.tools == 8 and restored.request_max_tools == 8
    bounded = TaskBudget(max_tools=3); bounded.restrict_tools(8)
    assert bounded.tool_remaining() == 3


@pytest.mark.parametrize('limit', [True, -1, '8', None])
def test_invalid_saved_limit_fails_closed(limit):
    budget = metered(); budget.absorb_prior({**budget.snapshot(), 'request_max_tools': limit})
    assert budget.stop_reason() == 'task_budget_snapshot_invalid'


def test_native_batch_cannot_execute_ninth_and_failure_consumes_one(tmp_path):
    for i in range(9): (tmp_path/f'{i}.txt').write_text('synthetic')
    def respond(kw, count, service, tool):
        # 每批遵守 Angelos 的四项上限，最后一批跨越用户要求的累计八次硬上限。
        # 首次读取不存在的路径仍计数，第九项不能执行。
        indexes = (range(4), range(4, 7), range(7, 9))[count-1]
        return {'kind': 'tool', 'tool_calls': [{'id': f'call-{i}', 'name': 'workspace_read_lines',
            'arguments': {'path': 'missing.txt' if i==0 else f'{i}.txt'}} for i in indexes]}
    with direct_env(tmp_path, respond) as (service, _, _, port, calls):
        for handler in build_workspace_tools(tmp_path, authorize=lambda ctx, write: not write):
            service.executor.tool_host.registry.register(handler)
        original=service.authorize
        service.authorize=lambda *a:replace(original(*a),allowed_tools=frozenset({'workspace_read_lines'}),
            policy=replace(original(*a).policy,allowed=frozenset({'workspace_read_lines'}),blocked=frozenset(),
                           risk_by_tool={'workspace_read_lines':'low'}),
            budget_limits={**original(*a).budget_limits, 'max_tools':20})
        h=port.submit(AgentTurnRequest('batch','最多使用8次工具调用。读取资料。'))
        view=settled(port,h.task_id); result=port.result(h.task_id)
        assert view['reason']=='task_tool_budget_exhausted',result
        assert result['budget']['tools']==8 and len(result['evidence'])==8 and len(calls)==3
        assert result['evidence'][0]['execution_status']=='error'


@pytest.mark.parametrize('obey', [True, False])
@pytest.mark.parametrize('native', [True, False])
def test_eight_calls_then_closeout_or_host_blocks_ninth(tmp_path, obey, native):
    for i in range(9): (tmp_path/f'{i}.txt').write_text(f'synthetic {i}')
    def decide(wire, tools, count):
        assert 'host_tool_usage' in wire and f'"tools": {count - 1}' in wire
        if count == 9:
            assert not tools
            if obey: return final('已用8次工具，尚未读取最后一份资料。', task_outcome='partial')
        return {'tool_call': {'type': 'workspace_read_lines', 'path': f'{count-1}.txt'}}
    def respond(kw, count, service, tool):
        return decide(kw['user_prompt'], kw['native_tools'], count)
    def sdk_respond(payload, count):
        decision = decide('\n'.join(str(m.get('content', '')) for m in payload['messages']), payload.get('tools'), count)
        if 'tool_call' not in decision:
            return {'role': 'assistant', 'content': json.dumps(decision)}, 'stop'
        return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'call-{count}', 'type': 'function',
            'function': {'name': 'workspace_read_lines', 'arguments': json.dumps({'path': f'{count-1}.txt'})}}]}, 'tool_calls'
    with ExitStack() as stack:
        service, _, _, port, calls = stack.enter_context(direct_env(tmp_path, respond))
        for handler in build_workspace_tools(tmp_path, authorize=lambda ctx, write: not write):
            service.executor.tool_host.registry.register(handler)
        service.executor.profile = replace(service.executor.profile, native_tool_history=native)
        if native:
            runtime, calls = stack.enter_context(native_sdk(sdk_respond))
            service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True)
        original = service.authorize
        service.authorize = lambda *a: replace(original(*a), allowed_tools=frozenset({'workspace_read_lines'}),
            policy=replace(original(*a).policy, allowed=frozenset({'workspace_read_lines'}), blocked=frozenset(),
                           risk_by_tool={'workspace_read_lines': 'low'}),
            budget_limits={k: None for k in ('max_requests', 'max_tokens', 'max_tools', 'max_active_seconds')})
        h = port.submit(AgentTurnRequest('limit', '读取九份资料。最多使用8次工具调用，未完成项如实报告。'))
        view = settled(port, h.task_id); result = port.result(h.task_id)
        assert len(calls) == 9, result
        assert result['budget']['tools'] == result['budget']['request_max_tools'] == 8
        assert result['budget']['max_tools'] is None
        assert len(result['evidence']) == 8
        assert view['status'] == ('partial' if obey else 'blocked'), result
        if not obey: assert view['reason'] == 'task_tool_budget_exhausted'
