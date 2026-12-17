"""合成会话走真实循环与回执展示；不依赖私用实现或外部模型。"""
import copy
import json
import subprocess
from types import SimpleNamespace

import pytest

from shinku.agent.loop import AgentDecision, AgentLoop
from shinku.agent.shell_receipts import latest_shell_poll_receipt, shell_receipt_guidance
from shinku.agent.tool_context import model_tool_content
from shinku.agent_runtime.conversation import RegisteredShellHandler
from shinku.tools.invocation import ToolInvocation, ToolResultEnvelope


def updates(status='completed', cursor=12, **extra):
    return {'execution_session': {'session_id': 'fixture-session', 'command_sha256': 'a' * 64,
            'status': status, 'cursor': cursor, 'returncode': 0 if status == 'completed' else None},
            'stdout': '', 'stderr': '', 'has_more': False, **extra}


@pytest.mark.parametrize(('status', 'more', 'action'), [
    ('running', False, 'poll'), ('running', True, 'read_remaining_output'),
    ('completed', False, 'stop_polling'), ('completed', True, 'read_remaining_output'),
    ('failed', False, 'stop_polling'), ('timed_out', False, 'stop_polling'),
    ('cancelled', False, 'stop_polling'), ('interrupted', False, 'stop_polling')])
def test_cursor_terminal_and_remaining_output_are_distinguished(status, more, action):
    value = updates(status, has_more=more)
    original = copy.deepcopy(value)
    receipt = shell_receipt_guidance(value)
    assert receipt['next_action'] == action and receipt['next_cursor'] == 12
    assert receipt['business_verification'] == 'not_inferred_from_process_exit' and value == original


def test_masked_build_failure_is_not_promoted_to_business_success():
    # 原始 shell 语义允许后续成功命令盖住失败。展示层必须保留输出并声明证据边界。
    process = subprocess.run(['bash', '-c', 'printf "build failed\\n" >&2; false; printf "diagnostic done\\n"'],
                             capture_output=True, text=True, check=False)
    assert process.returncode == 0
    value = updates(stdout=process.stdout, stderr=process.stderr)
    envelope = ToolResultEnvelope('build', 'ok',
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}", {'state_updates': value}, executed=True)
    original = copy.deepcopy(envelope)
    wire = model_tool_content(envelope, {})
    guidance = json.loads(wire.split('\n', 2)[1])
    assert guidance['process_succeeded'] is True
    assert guidance['business_verification'] == 'not_inferred_from_process_exit'
    assert 'build failed' in wire and 'diagnostic done' in wire
    assert envelope == original and 'verified_effects' not in envelope.data['state_updates']
    # 独立调用或显式传播退出码才能让执行器正确记录失败。
    strict = subprocess.run(['bash', '-c', 'set -e; set -o pipefail; false | cat; printf unreachable'],
                            capture_output=True, text=True, check=False)
    assert strict.returncode != 0 and 'unreachable' not in strict.stdout


class ShellFixture:
    tool_type = 'private_shell'
    agent_progress_class = 'change'
    agent_observation_receipt_fields = ('execution_session', 'has_more')

    def __init__(self):
        self.calls = []

    def normalize_call(self, call):
        return call

    def execute(self, *, call, context):
        self.calls.append(call)
        value = updates('running', 1) if len(self.calls) == 1 else updates()
        return {'tool_type': self.tool_type, 'followup_context': 'fixture receipt', 'state_updates': value}


def test_old_cursor_duplicate_gets_latest_terminal_without_reexecuting():
    handler = ShellFixture()
    arguments = {'action': 'poll', 'session_id': 'fixture-session', 'cursor': 1}
    steps = iter([AgentDecision.tool(ToolInvocation('private_shell', arguments, id='poll-old')),
                  AgentDecision.tool(ToolInvocation('private_shell', {**arguments, 'cursor': 7}, id='poll-last')),
                  AgentDecision.tool(ToolInvocation('private_shell', arguments, id='poll-duplicate')),
                  AgentDecision.final('根据已返回的终态结束轮询。')])
    result = AgentLoop(planner=lambda **_: next(steps), handlers={'private_shell': handler}).run()
    assert len(handler.calls) == 2
    rejected = result.tool_envelopes[-1]
    assert rejected.executed is False and rejected.data['code'] == 'duplicate_tool_call'
    latest = rejected.data['latest_execution_receipt']
    assert latest['source_call_id'] == 'poll-last' and latest['status'] == 'completed'
    assert latest['next_cursor'] == 12 and latest['next_action'] == 'stop_polling'
    assert 'stop_polling' in rejected.model_feedback


def test_poll_receipt_does_not_cross_session_or_use_rejected_calls():
    invocation = ToolInvocation('private_shell', {'action': 'poll', 'session_id': 'other-session'})
    rows = [{'id': 'real', 'name': 'private_shell', 'executed': True, 'data': {'state_updates': updates()}}]
    assert latest_shell_poll_receipt(rows, invocation) is None
    invocation.arguments['session_id'] = 'fixture-session'
    rows.append({'id': 'rejected', 'name': 'private_shell', 'executed': False,
                 'data': {'state_updates': updates(cursor=999)}})
    assert latest_shell_poll_receipt(rows, invocation)['source_call_id'] == 'real'
    invocation.arguments['action'] = 'start'
    assert latest_shell_poll_receipt(rows, invocation) is None


def test_shell_schema_guides_before_start_without_mutating_adapter_metadata():
    metadata = SimpleNamespace(input_schema={'type': 'object', 'properties': {
        'command': {'type': 'string', 'description': 'start command'}, 'cursor': {'type': 'integer'}}})
    original = copy.deepcopy(metadata.input_schema)
    handler = SimpleNamespace(tool_metadata=lambda: metadata, tool_type='private_shell',
                              agent_observation_receipt_fields=('execution_session',))
    wrapped = RegisteredShellHandler(handler, SimpleNamespace(reply_delivery=True))
    schema = wrapped.tool_metadata().input_schema
    assert '关键步骤' in schema['properties']['command']['description']
    assert 'has_more=false' in schema['properties']['cursor']['description']
    assert metadata.input_schema == original and 'check' in schema['properties']
    assert 'has_more' in wrapped.agent_observation_receipt_fields


@pytest.mark.parametrize('session', [{}, {'session_id': 's'},
    {'session_id': 's', 'command_sha256': 'a' * 64, 'status': 'unknown'}])
def test_incomplete_receipts_do_not_synthesize_a_terminal(session):
    assert shell_receipt_guidance({'execution_session': session}) is None


def test_old_receipt_without_output_state_does_not_claim_output_fully_read():
    value = updates()
    del value['has_more']
    assert shell_receipt_guidance(value)['next_action'] == 'inspect_output_receipt'


@pytest.mark.parametrize('cursor', [-1, True, None, '12'])
def test_invalid_cursor_is_not_promoted_to_poll_instruction(cursor):
    assert shell_receipt_guidance(updates(cursor=cursor)) is None
