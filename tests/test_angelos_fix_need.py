"""fix_need线上故障的合成回归：真实SDK/Service，零供应商请求。"""
from dataclasses import replace
import copy
import json

import pytest

from shinku.agent_runtime import AgentTurnRequest
from shinku.llm.call_recovery import ModelRecoveryPolicy, RecoverySession, invoke_observed
from shinku.llm.response_protocol import observe_response, response_diagnostics, response_failure_kind
from shinku.llm.context_compaction import ContextCompactor
from shinku.llm.native_messages import NativeProtocolError
from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
from test_model_call_recovery import Clock, fake_call, OPTIONS
from test_agent_conversation_loop import native_sdk, turn_env
from test_agent_runtime_boundary import settled
from test_context_compaction import payload, window


@pytest.mark.parametrize('cost', [.08, .25, 1.01])
def test_slow_checks_cross_wait_boundary_without_negative_sleep(cost):
    clock = Clock(); calls = []
    def check(): clock.now += cost
    result, observation = invoke_observed(fake_call(['empty', 'ok'], calls), options=OPTIONS,
        policy=ModelRecoveryPolicy(), check=check, clock=clock.read, sleep=clock.sleep)
    assert result == {'text': 'ok'} and not response_failure_kind(observation)
    assert len(calls) == 2 and all(0 < v <= .25 for v in clock.sleeps)


def test_check_crosses_total_deadline_without_another_request():
    clock = Clock(); calls = []
    def check():
        if clock.sleeps: clock.now += 70
    _, observation = invoke_observed(fake_call(['empty', 'ok'], calls), options=OPTIONS,
        policy=ModelRecoveryPolicy(recovery_seconds=60), check=check, clock=clock.read, sleep=clock.sleep)
    assert len(calls) == 1 and response_failure_kind(observation) == 'output_empty'


def test_real_service_recovers_after_slow_wait_check(tmp_path, monkeypatch):
    clock = Clock(); original = RecoverySession.__init__
    def init(self, policy, check, notify, **kwargs):
        def slow():
            if check: check()
            clock.now += .08
        original(self, policy, slow, notify, clock=clock.read, sleep=clock.sleep)
    monkeypatch.setattr(RecoverySession, '__init__', init)
    with turn_env(tmp_path, lambda *a: pytest.fail('base runtime called'), reply_delivery=True) as (service, tool, host, port, _):
        with native_sdk(lambda p, i: ({'role': 'assistant', 'content': '' if i == 1 else '合成恢复完成。'}, 'stop')) as (base, calls):
            runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
            try:
                service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True, native_tool_history=True)
                handle = port.submit(AgentTurnRequest('wait-regression', '解释合成标识'))
                settled(port, handle.task_id); result = port.result(handle.task_id)
                assert result['execution']['reason'] == 'reply_delivered', result
                assert len(calls) == result['budget']['requests'] == 2
                assert tool.calls == 0 and all(v > 0 for v in clock.sleeps)
            finally: runtime.compactor.db.close()


SUMMARY = '已修改 tool_type = "example_tool"。\n命令 grep -rn "EXAMPLE_MODE" src/；路径 a\\b。\n```python\nx = {"key": "value"}\n```\n仍需验证，原回执另读。'


def test_summary_plain_text_host_encoding_preserves_original_and_current_tail(monkeypatch, tmp_path):
    window(monkeypatch, 3000)
    def reply(p, i):
        assert not p.get('response_format')
        assert '无需JSON包装' in str(p['messages'])
        return {'role': 'assistant', 'content': SUMMARY}, 'stop'
    with native_sdk(reply) as (base, calls):
        manager = ContextCompactor(base, tmp_path/'summary.sqlite3', aware=True)
        original = payload(14000); before = copy.deepcopy(original)
        try:
            result = manager.project(original, base.chat, 2, 'synthetic-summary')
            rows = [json.loads(r[0]) for r in manager.db.execute('SELECT payload FROM context_compactions')]
            assert rows[-1]['summary'] == SUMMARY and rows[-1]['raw_summary'] == '\n'.join([SUMMARY] * len(rows[-1]['summary_parts']))
            assert rows[-1]['summary_output_format'] == 'text_v1'
            assert rows[-1]['original_payload'] == before and original == before
            assert result['messages'][-1] == before['messages'][-1] and len(calls) >= 1
        finally: manager.db.close()


@pytest.mark.parametrize('finish', ['length', 'content_filter'])
def test_summary_incomplete_keeps_raw_and_refuses_same_failed_history(monkeypatch, tmp_path, finish):
    window(monkeypatch, 3000)
    with native_sdk(lambda p, i: ({'role':'assistant','content':SUMMARY[:50]}, finish)) as (base, calls):
        manager = ContextCompactor(base, tmp_path/'summary.sqlite3', aware=True)
        try:
            with pytest.raises(NativeProtocolError, match='context_summary_failed'):
                manager.project(payload(14000), base.chat, 2, 'synthetic-summary')
            saved = json.loads(manager.db.execute('SELECT payload FROM context_compactions').fetchone()[0])
            assert saved['raw_summary'] == SUMMARY[:50] and saved['status'] == 'failed'
            assert saved['response_status']['failure'] == ('output_length' if finish == 'length' else 'output_filtered')
            with pytest.raises(NativeProtocolError, match='context_summary_previous_failure'):
                manager.project(payload(14000), base.chat, 2, 'synthetic-summary')
            assert len(calls) == 1
        finally: manager.db.close()


def test_current_client_constructor_selects_stream_and_canonical_protocol_wins():
    from shinku.llm.client import build_llm_client
    from shinku.llm.runtime_types import client_protocol
    from shinku.llm.json_stream import enabled, json_stream_scope
    from shinku.llm.runtime_types import ModelBundle
    client = build_llm_client(api_key='synthetic', base_url='https://offline.invalid/v1', protocol='openai')
    try:
        assert not hasattr(client, '_shinku_protocol')
        bundle = ModelBundle(client, 'synthetic')
        with json_stream_scope(lambda value: None): assert enabled(bundle)
        client._shinku_protocol = 'anthropic'
        assert client_protocol(client) == 'openai'
    finally: client.close()


@pytest.mark.parametrize('native,expected', [('SAFETY','output_filtered'), ('MAX_TOKENS','output_length'),
    ('UNEXPECTED_TOOL_CALL','output_tool_protocol'), ('MALFORMED_FUNCTION_CALL','native_call')])
def test_sdk_stream_preserves_native_finish_instead_of_empty_stop(monkeypatch, tmp_path, native, expected):
    from test_angelos_json_stream import stream_sdk, delta
    from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD
    def script():
        chunk = delta(finish='stop'); chunk['choices'][0]['native_finish_reason'] = native
        yield chunk
    with stream_sdk(script, monkeypatch) as (base, calls, closed):
        host = AngelosRuntime(base, ReasoningView())
        try:
            with host.bind_task('native-finish'), observe_response(classify_invalid_output=True) as observation:
                if expected in {'output_filtered', 'output_length'}:
                    with pytest.raises(NativeProtocolError, match='model_stream_incomplete'):
                        host.call_chat_json(system_prompt='合成规则', user_prompt='合成任务', fallback={})
                else:
                    result = host.call_chat_json(system_prompt='合成规则', user_prompt='合成任务', fallback={})
                diagnostic = response_diagnostics()
            assert diagnostic['native_finish_reason'] == native.lower()
            assert diagnostic['response_shape']['transport'] == 'stream'
            assert diagnostic['response_shape']['body_shape'] == 'empty'
            if expected == 'native_call': assert result[NATIVE_TOOL_CALL_FIELD]['_malformed']
            else: assert response_failure_kind(observation) == expected
            assert len(calls) == 1 and closed
        finally: host.compactor.db.close()


def test_nonstream_diagnostics_project_shape_without_body_or_unknown_vendor_text():
    from shinku.llm.response_protocol import note_finish_reason, note_response_shape, note_response
    with observe_response(classify_invalid_output=True):
        note_finish_reason('stop', 'VENDOR_SECRET_UNRECOGNIZED')
        note_response_shape('PRIVATE_BODY_TEXT', transport='json')
        note_response('parse_invalid')
        value = response_diagnostics()
        assert value['native_finish_reason'] == 'unknown'
        assert value['response_shape']['body_chars'] == 17
        assert value['failure'] == 'output_invalid'
        assert 'PRIVATE_BODY_TEXT' not in json.dumps(value) and 'VENDOR_SECRET' not in json.dumps(value)


def test_followup_receives_prior_plan_and_unverified_operations_without_replaying(tmp_path):
    from agent_memory_fixture import memory_fixture, seed
    from work_state_fixture import record, plan
    from shinku.agent.loop import AgentState
    from shinku.agent_runtime.context import build_execution_prompt
    with memory_fixture(tmp_path) as f:
        receipt = {'id':'write-1','name':'workspace_apply_patch','status':'ok','executed':True,
            'arguments':{'command':'SECRET_COMMAND_NOT_FOR_INDEX'},
            'data':{'state_updates':{'path':'src/example.py','sha256':'b'*64,'previous_sha256':'a'*64,'changed':True}}}
        old, _, _ = seed(f, 'old-plan', text='修复合成模块', status='failed', calls=[receipt])
        value = plan(); value['next_action'] = '复测已经改好的合成文件，不重新设计'
        value['findings'] = ['原实现已改，尚未验证']
        f[0].task_store.save(old, work_state=record(old, value))
        _, _, ctx = seed(f, 'current-plan', text='继续')
        previous = f[1].memory.snapshot(ctx)['continuity']['candidates'][0]
        assert previous['prior_work']['next_action'] == value['next_action']
        assert previous['recent_operations'][0]['path'] == 'src/example.py'
        assert not previous['recorded_effects'] and not previous['grants_permissions']
        parts = build_execution_prompt(AgentState(context=ctx))
        assert value['next_action'] not in parts.native_context_update
        assert 'src/example.py' not in parts.native_context_update
        assert 'SECRET_COMMAND_NOT_FOR_INDEX' not in parts.native_context_update
        assert previous['prior_work']['retrieval']['task_id'] == 'old-plan'
        # 沿导航调用真实记录适配器分页回读，不以索引自身证明原计划可取回。
        handler = f[0].executor.tool_host.registry.get('read_task_records')
        pages, offset = [], 0
        while True:
            receipt = handler.execute(call={'mode':'detail', 'task_id':'old-plan',
                'offset':offset, 'length':4000}, context=ctx)['state_updates']
            assert not receipt.get('tool_error'), receipt
            pages.append(receipt['content'])
            offset = receipt['next_offset']
            if offset is None:
                break
        assert json.loads(''.join(pages))['work_state']['plan'] == value
        assert f[4].calls == 0 and not f[5].calls


def test_canonical_protocol_enables_summary_prefix_replay_without_changing_raw(monkeypatch, tmp_path):
    from test_context_compaction import Summarizer, bundle
    from shinku.phase_timing import phase_scope
    window(monkeypatch, 20000)
    b = bundle(); b.client.protocol = 'openai'; del b.client._shinku_protocol
    runtime = Summarizer(); manager = ContextCompactor(runtime, tmp_path/'replay.sqlite3', aware=True)
    original = payload(5000); original['response_format'] = {'type':'json_object'}
    before = copy.deepcopy(original)
    try:
        manager.request('replay', '阶段完成')
        with phase_scope('planning'):
            result = manager.project(original, b, 2, 'replay')
        saved = json.loads(manager.db.execute('SELECT payload FROM context_compactions').fetchone()[0])
        assert saved['summary_strategy'] == 'prefix_replay'
        assert saved['original_payload'] == before and original == before
        assert result['messages'][-1] == before['messages'][-1]
    finally: manager.db.close()


def test_old_json_summary_failure_is_retained_but_new_contract_can_continue(monkeypatch, tmp_path):
    from test_context_compaction import Summarizer, bundle
    from shinku.llm.context_compaction import _hash
    window(monkeypatch, 2000)
    b = bundle(); runtime = Summarizer(); manager = ContextCompactor(runtime, tmp_path/'upgrade.sqlite3')
    original = payload(9000); binding = 'same-task'
    legacy_id = _hash([binding, b.model, original['messages'][1:2], original['messages'][2]])
    legacy = {'status':'failed','original_payload':copy.deepcopy(original),
        'prefix_hash':_hash(original['messages'][1:2]),'covered_count':1,'model':b.model,
        'summary':'','raw_summary':'{"summary":"code = "broken""}','error':'context_summary_failed'}
    manager._write(legacy_id, binding, b.model, legacy)
    try:
        result = manager.project(original, b, 2, binding)
        saved = dict(manager.db.execute('SELECT id,payload FROM context_compactions'))
        assert json.loads(saved[legacy_id]) == legacy
        assert len(saved) == 2 and result['messages'][-1] == original['messages'][-1]
        assert len(runtime.calls) == 1
    finally: manager.db.close()


def test_sdk_empty_response_metadata_distinguishes_reasoning_from_no_candidate():
    with native_sdk(lambda p, i: ({'role':'assistant','content':'', 'reasoning_content':'PRIVATE_THINKING'}, 'stop')) as (base, calls):
        with observe_response(classify_invalid_output=True):
            base.call_chat_json(system_prompt='合成规则', user_prompt='合成问题', fallback={})
            value = response_diagnostics()
        assert value['response_shape']['choice_count'] == 1
        assert value['response_shape']['reasoning_chars'] == len('PRIVATE_THINKING')
        assert value['response_shape']['tool_call_count'] == 0
        assert value['failure'] == 'output_empty' and 'PRIVATE_THINKING' not in json.dumps(value)
