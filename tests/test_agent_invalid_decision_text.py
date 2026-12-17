"""解析失败不能被交付成"没有回复"。

loop_decisions.plan_next_decision 的 invalid_decision 分支（第118行）此前只设
status/reason，final_text 为空，用户侧看到失败却没有任何正文。这里覆盖两点：
1) 该分支现在总是带可读正文（真实 AgentLoop、非 finalization 分片路径）；
2) 当本轮确实存在可放行原稿、且没有更早的分支接管时，正文展示该原稿并明确标注未核实。
原稿是否被保留仍由 retain_answer_draft 的既有门槛决定，本测试不放宽该门槛。
"""
from copy import deepcopy
from types import SimpleNamespace

from shinku.agent import loop_decisions
from shinku.agent.answer_protocol import retain_answer_draft
from shinku.agent.loop import AgentLoop
from shinku.agent.planner import LLMPlanner
from shinku.agent.task_state import new_task
from shinku.agent.verification import SmartCompletionVerifier
from shinku.agent_runtime.context import execution_context, build_execution_prompt
from shinku.tools.workspace import build_workspace_tools

RECOVERABLE = '配置现状：数值为10，未给出单位。维护建议：先确认两份配置各自的使用范围。'


class Runtime:
    """首轮读文件，次轮返回无法构成决策的对象（含 text 但 kind 未知）。"""

    def __init__(self, response):
        self.response, self.calls = response, []

    def chat_supports_native_tools(self):
        return True

    def call_chat_json(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            return {'tool_call': {'name': 'workspace_read_lines', 'arguments': {'path': 'input.txt'}}}
        return deepcopy(self.response) if len(self.calls) == 2 else {}


def _loop(tmp_path, response, *, local_answer=False):
    path = tmp_path / 'input.txt'
    path.write_text('当前配置的数值为10，未给出单位；两份配置独立。')
    requirements = [{'id': 'read', 'description': '读取输入', 'effect': 'read', 'targets': [str(path)],
                     'checks': {'unchanged': True}}]
    if local_answer:
        requirements.append({'id': 'answer', 'description': '分析', 'effect': 'local_answer', 'targets': [],
                             'checks': {'min_sources': 1, 'required_fields': ['配置现状', '维护建议']}})
    task = new_task(task_id='invalid-decision', requester='fixture', session='local:fixture', message_id='input',
        request='读取 input.txt 并给出分析。',
        contract={'goal': '分析配置', 'deliverables': ['配置分析'], 'scope': ['只读'], 'requirements': requirements})
    task['execution_attempt'] = 1
    ctx = execution_context(task, SimpleNamespace(tool_context={}, permission_mode='read',
                                                 authorization_ref='fixture-grant'), attempt=1)
    tools = {t.tool_type: t for t in build_workspace_tools(tmp_path, authorize=lambda c, w: not w)}
    gate = SmartCompletionVerifier(result_handlers=tools, tool_capabilities={
        'workspace_read_lines': {'effects': ['read'], 'target_arguments': ['path']}})
    runtime = Runtime(response)
    loop = AgentLoop(planner=LLMPlanner(runtime=runtime, system_prompt='fixture',
                                       build_user_prompt=build_execution_prompt),
                     handlers=tools, completion_gate=gate, sliced=True, max_rounds=8)
    return loop.run(task_id=task['task_id'], context=ctx), runtime


def test_invalid_decision_never_delivers_empty_text(tmp_path):
    result, _ = _loop(tmp_path, {'kind': 'unknown_answer', 'note': 'shape-only'})
    assert result.status == 'failed' and result.reason == 'invalid_decision'
    assert result.final_text.strip(), '解析失败时不能交付空正文'
    assert 'invalid_decision' in result.final_text
    assert '没有可交付的答复正文' in result.final_text
    assert result.completion.get('status') != 'completed'


def test_retained_draft_is_delivered_instead_of_being_silently_dropped(tmp_path, monkeypatch):
    """构造第118行分支本身：确认可放行原稿被写进正文，且标注为未核实。"""
    captured = {}
    real = loop_decisions.plan_next_decision

    class _Deps:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            value = getattr(self.inner, name)
            if name != 'result':
                return value

            def result(state, envelopes, **kw):
                captured.setdefault('final_text', kw.get('final_text'))
                captured.setdefault('status', kw.get('status'))
                captured.setdefault('reason', kw.get('reason'))
                return value(state, envelopes, **kw)

            return result

    monkeypatch.setattr(loop_decisions, 'plan_next_decision',
                        lambda run, deps: real(run, _Deps(deps)))
    result, _ = _loop(tmp_path, {'kind': 'unknown_answer', 'text': RECOVERABLE,
                                 'task_outcome': 'completed'}, local_answer=True)
    # 该会话存在可放行原稿时由更早的分支交付带标注的原稿；无论如何都不能吞掉正文。
    assert RECOVERABLE in result.final_text
    assert '未核实' in result.final_text
    assert '本轮模型输出未能解析为有效的任务决策，本次未完成，没有可交付的答复正文' not in result.final_text


def test_tool_bearing_invalid_payload_never_exposes_draft(tmp_path):
    result, _ = _loop(tmp_path, {'kind': 'unknown_answer', 'text': '不应展示的正文',
                                 'tool_calls': [{'name': 'workspace_read_lines'}]})
    assert result.status == 'failed' and result.reason == 'invalid_decision'
    assert '不应展示的正文' not in result.final_text
    assert result.final_text.strip()
