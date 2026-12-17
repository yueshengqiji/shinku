"""D2 固定前后差分：实际 SDK payload、原生推理和执行事实均保留。

本文件只用已有公共入口，可在拆分前后的独立树执行。时钟/ID 为合成输入；
捕获时不重排或删改消息、schema、正文及原生历史。回调只记录存在，不序列化代码。
"""
from collections.abc import Mapping
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import uuid

import pytest

from shinku.agent.loop import AgentDecision, AgentState
from shinku.agent.planner import AgentPromptParts, LLMPlanner
from shinku.agent_runtime import AgentRequest, AgentScope, AgentTurnRequest
from shinku.agent_runtime.demo import demo_request, demo_service
from shinku.agent_runtime.materials import TaskMaterialStore
from shinku.angelos.host import ServiceHost
from test_agent_conversation_loop import native_sdk
from test_agent_runtime_boundary import settled, handle_from


NOW = 1793700000.0
FINAL = {'kind': 'final', 'text': '合成答复保持原文与否定条件。FINAL_TAIL', 'task_outcome': 'completed'}


@pytest.fixture(autouse=True)
def fixed_inputs(monkeypatch):
    import shinku.agent.budget as budget
    import shinku.agent.planner as planner
    import shinku.agent.self_state as self_state
    from shinku.agent.self_state_receipts import StateObservationStore
    ids = itertools.count(1)
    monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=next(ids) << 64))
    # 只替换预算模块的时钟引用；实际线程等待/pytest超时仍使用真实单调时钟。
    monkeypatch.setattr(budget, 'time', SimpleNamespace(monotonic=lambda: 1000.0))
    # 真正的状态回执仍验证内容、作用域和新鲜度；仅把时钟作为相同合成输入注入。
    monkeypatch.setattr(self_state, 'StateObservationStore', lambda: StateObservationStore(clock=lambda: NOW))
    class FixedDate(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(NOW, tz or timezone.utc)
    monkeypatch.setattr(planner, 'datetime', FixedDate)


def json_value(value):
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if callable(value):
        return {'callback_present': True}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise AssertionError('unrecorded runtime value: ' + type(value).__name__)


def record(request, payload):
    destination = os.environ.get('D2_EVIDENCE')
    if destination:
        path = Path(destination)/'captures'
        path.mkdir(exist_ok=True)
        name = request.node.name.replace('/', '_') + '.json'
        output = path/name
        assert not output.exists()
        output.write_text(json.dumps(json_value(payload), ensure_ascii=False, indent=2)+'\n')


def capture_runtime(runtime, calls):
    original = runtime.call_chat_json
    def call(**kwargs):
        calls.append(json_value(kwargs))
        return original(**kwargs)
    runtime.call_chat_json = call


def freeze_service_clocks(service):
    # TaskViewReader 构造时已捕获 store.clock；三处须使用同一合成时间输入。
    service.task_store.clock = service.coordinator.clock = service.task_views.clock = lambda: NOW


def finished_attempt(port, handle, event):
    """等待真实 worker 退出，再核对该 attempt 的终态与结果；unknown 不是完成。"""
    assert event.wait(5), 'isolated attempt did not finish'
    view = port.status(handle.task_id)
    result = port.result(handle.task_id)
    assert view['attempt'] == result['attempt'] == handle.attempt
    assert not view['worker_active'] and view['status'] in {'completed', 'partial', 'failed', 'blocked', 'canceled', 'waiting_user'}
    assert result['execution']['result_available']
    return view


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('scenario', ['plain', 'effect', 'material', 'wait', 'revoke', 'truncated'])
def test_real_sdk_task_payloads_and_facts(tmp_path, request, monkeypatch, direct, scenario):
    service, tool, _ = demo_service(tmp_path)
    freeze_service_clocks(service)
    service.recovery_enabled = True
    finished = {attempt: threading.Event() for attempt in (1, 2)}
    run = service.coordinator._run
    def observed_run(task_id, attempt):
        try:
            return run(task_id, attempt)
        finally:
            finished[attempt].set()
    monkeypatch.setattr(service.coordinator, '_run', observed_run)
    if scenario == 'material':
        service.materials = TaskMaterialStore(service.task_store)
    runtime_calls, responses, facts, host, payloads = [], [], {}, None, []
    def respond(payload, index):
        if scenario == 'effect' and index <= 2:
            name, args = ('declare_task_contract', {'task_contract': demo_request(tool).contract}) if index == 1 else (
                'demo_file', {'path': str(tool.path)})
            message = {'role': 'assistant', 'content': '', 'reasoning_content': 'RETAIN_SYNTHETIC_REASONING',
                'tool_calls': [{'id': f'sdk_call_{index}', 'type': 'function',
                    'function': {'name': name, 'arguments': json.dumps(args)}}]}
            finish = 'tool_calls'
        elif scenario == 'wait' and index == 1:
            message, finish = {'role': 'assistant', 'content': json.dumps({'kind': 'wait', 'text': '等待合成补充。'})}, 'stop'
        elif scenario == 'revoke':
            original = service.authorize
            service.authorize = lambda *args: replace(original(*args), still_authorized=lambda: False)
            message = {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'revoked_call', 'type': 'function',
                'function': {'name': 'demo_file', 'arguments': json.dumps({'path': str(tool.path)})}}]}
            finish = 'tool_calls'
        else:
            message = {'role': 'assistant', 'content': json.dumps(FINAL, ensure_ascii=False),
                'reasoning_content': 'RETAIN_SYNTHETIC_REASONING'}
            finish = 'length' if scenario == 'truncated' else 'stop'
        responses.append({'message': deepcopy(message), 'finish_reason': finish})
        return message, finish
    try:
        with native_sdk(respond) as (runtime, payloads), ExitStack() as workers:
            # 测试断言失败也先等借用 SDK 的 worker 退出，避免关闭传输遮住原失败。
            workers.callback(service.coordinator.shutdown, wait=True)
            capture_runtime(runtime, runtime_calls)
            service.executor.profile = replace(service.executor.profile, runtime=runtime,
                runtime_meters_budget=True, native_tool_history=True)
            host = ServiceHost(service, requester='owner', reply_delivery=direct)
            port = host.port('one')
            sources = ({'id': 'input', 'content': '未读资料保留来源资格。'*650+'SOURCE_TAIL'},) if scenario == 'material' else ()
            h = port.submit(AgentTurnRequest('d2', '按原要求说明，不新增辅助验收。REQUEST_TAIL', sources=sources))
            view = finished_attempt(port, h, finished[h.attempt])
            if scenario == 'wait':
                assert view['status'] == 'waiting_user'
                service.conversation_reply_delivery = not direct
                resumed = port.resume(handle_from(view), request_key='explicit')
                assert resumed.attempt == h.attempt + 1
                view = finished_attempt(port, resumed, finished[resumed.attempt])
            task = service._get(AgentScope('owner', 'angelos:one'), h.task_id)
            result = task['execution_result']
            facts.update(task=task, result=result, status=view['status'], reason=view['reason'],
                file_sha256=hashlib.sha256(tool.path.read_bytes()).hexdigest() if tool.path.exists() else None,
                tools_executed=tool.calls)
            expected_calls = 3 if scenario == 'effect' else 2 if scenario == 'wait' else 1
            assert len(payloads) == len(runtime_calls) == result['budget']['requests'] == expected_calls
            assert tool.calls == (1 if scenario == 'effect' else 0)
            assert not result['delivery']['sent']
            if scenario == 'effect':
                assert view['status'] == 'completed'
                assert any(m.get('reasoning_content') == 'RETAIN_SYNTHETIC_REASONING' for m in payloads[1]['messages'])
                assert any(m.get('role') == 'tool' and m.get('tool_call_id') == 'sdk_call_1' for m in payloads[1]['messages'])
            elif scenario == 'truncated':
                assert view['status'] == 'failed' and view['reason'].startswith('conversation_output_')
            elif scenario == 'material':
                assert view['status'] == ('completed' if direct else 'partial')
            elif scenario == 'revoke':
                assert view['status'] == 'failed' and view['reason'] == 'planner_error:host_authorization_denied'
                failure = task['progress']['planner_failure']
                assert failure['exception'] == 'AgentBoundaryError' and failure['code'] == 'host_authorization_denied'
                # 拆分会改变真实诊断栈；完整记录，但不伪装成原文件/行号。
                assert failure['frames'][-1]['function'] == '_grant'
            else:
                assert view['status'] == 'completed'
    finally:
        service.coordinator.shutdown(wait=True)
        if host is not None: host.close()
        service.task_store.close()
        record(request, {'runtime_kwargs': runtime_calls, 'sdk_payloads': payloads,
            'provider_responses': responses, 'facts': facts})


@pytest.mark.parametrize('scenario', ['closeout', 'repair', 'research'])
def test_sdk_planner_closeout_repair_and_research(request, scenario, monkeypatch):
    from test_research_answer_protocol import state_for_review
    from test_research_evidence_ledger import ANSWER, review
    state = state_for_review() if scenario == 'research' else AgentState(
        transcript=[{'role': 'user', 'content': '保留原问题与数据尾部。ORIGINAL_TAIL'}])
    if scenario == 'closeout':
        state.finalization_only, state.tool_closeout_reason = True, 'repeated_tool_call'
    response_values = ([{'task_outcome': 'partial', 'task_notes': {'blocker': 'fixture'}},
                        {'responses': [{'kind': 'final', 'text': '保留未完成状态。', 'task_outcome': 'completed'}], 'task_outcome': 'partial'}]
        if scenario == 'repair' else [{'kind': 'final', 'text': ANSWER, 'task_outcome': 'completed'}, review(state.research)]
        if scenario == 'research' else [deepcopy(FINAL)])
    calls = []
    def respond(payload, index):
        assert index <= len(response_values)
        return {'role': 'assistant', 'content': json.dumps(response_values[index-1], ensure_ascii=False)}, 'stop'
    with native_sdk(respond) as (runtime, payloads):
        capture_runtime(runtime, calls)
        planner = LLMPlanner(runtime=runtime, system_prompt='固定系统前缀', tool_specs=[{'type': 'function',
            'function': {'name': 'read', 'description': '合成读取', 'parameters': {'type': 'object', 'properties': {}}}}])
        if scenario == 'closeout':
            for method in ('_review_research_candidates', '_review_research_answer', '_review_local_answer', '_repair_final_reply'):
                monkeypatch.setattr(planner, method, lambda *args, **kwargs: pytest.fail('closeout added review'))
        decision = planner(state=state)
        assert len(calls) == len(payloads) == len(response_values)
        assert decision is not None and decision.kind == 'final'
        if scenario == 'repair': assert decision.outcome == 'partial' and state.final_reply_repair_attempts == 1
        if scenario == 'research': assert state.research.evaluate_answer(ANSWER, 'completed').accepted
        if scenario == 'closeout': assert not payloads[0].get('tools')
        record(request, {'runtime_kwargs': calls, 'sdk_payloads': payloads, 'responses': response_values,
            'decision': asdict(decision), 'progress': state.progress, 'transcript': state.transcript})


def test_candidate_review_precedes_decision_in_same_runtime(request):
    from shinku.agent.research import ResearchLedger
    from shinku.tools.invocation import ToolInvocation
    from test_research_evidence_ledger import Search, URL, BODY, receipt
    ledger = ResearchLedger(reader_tools={'reader'})
    ledger.observe(ToolInvocation('catalog', {}), receipt({'results': [{'url': URL, 'title': 'Cedar', 'snippet': BODY}]}), Search())
    identifier = next(iter(ledger.candidates))
    responses = [{'candidate_reviews': [{'candidate_id': identifier, 'relevance': 'relevant', 'reason': '核对原件',
        'recommended_read': True}]}, {'kind': 'wait', 'text': '合成等待'}]
    state = AgentState(research=ledger, transcript=[{'role': 'user', 'content': '核对 Cedar 发布说明'}])
    calls = []
    def respond(payload, index):
        return {'role': 'assistant', 'content': json.dumps(responses[index-1], ensure_ascii=False)}, 'stop'
    with native_sdk(respond) as (runtime, payloads):
        capture_runtime(runtime, calls)
        decision = LLMPlanner(runtime=runtime, system_prompt='固定研究前缀')(state=state)
        assert decision.kind == 'wait' and len(payloads) == len(calls) == 2
        assert 'current_host_time' in calls[0]['user_prompt']
        record(request, {'runtime_kwargs': calls, 'sdk_payloads': payloads, 'responses': responses,
            'decision': asdict(decision), 'progress': state.progress, 'candidates': ledger.candidates})


@pytest.mark.parametrize('phase,base', [('drafting', 0), ('gathering', 1), ('drafting', 1)])
def test_native_draft_continuation_retains_all_inputs(request, phase, base):
    from shinku.agent.native_history import prepare_native_request
    from shinku.tools.invocation import ToolResultEnvelope
    prompt = 'ROOT\n[Navigation]\nv1\n[Original data]\nORIGINAL_TAIL'
    parts = AgentPromptParts(prompt, native_context_update='[Navigation]\nv1')
    marked, calls = [], []
    state = AgentState(task_id='draft-fixture', context={'agent_task_state': {'requests': [{'text': '原始要求'}]},
        'agent_material_session': SimpleNamespace(prompt_package=lambda: {'items': [
            {'required': True, 'content': 'ORIGINAL_TAIL', 'omitted_chars': 1}]}, mark_model_input=marked.append)})
    state.progress['local_analysis'] = {'phase': phase, 'base_tool_count': base}
    with native_sdk(lambda *_: ({'role': 'assistant', 'content': json.dumps({'kind': 'wait', 'text': '合成等待'})}, 'stop')) as (runtime, payloads):
        capture_runtime(runtime, calls)
        planner = LLMPlanner(runtime=runtime, system_prompt='固定系统前缀', native_tool_history=True,
            build_user_prompt=lambda _: parts)
        prepare_native_request(planner, state, dict(user_prompt=prompt, user_images=None, history_turns=None),
            native_context_update=parts.native_context_update)
        state.native_tool_history.capture({'role': 'assistant', 'content': '', 'reasoning_content': 'ORIGINAL_REASONING',
            'tool_calls': [{'id': 'read1', 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}]})
        state.tool_calls.append({'id': 'read1', 'name': 'read', 'status': 'ok'})
        state.last_envelope = ToolResultEnvelope(invocation_id='read1', status='ok', model_feedback='实际读取原文')
        first, second = planner(state=state), planner(state=state)
        assert first.kind == second.kind == 'wait' and len(payloads) == len(calls) == 2
        assert calls[0]['native_history'][0]['reasoning_content'] == 'ORIGINAL_REASONING'
        assert 'ORIGINAL_TAIL' in json.dumps(payloads, ensure_ascii=False)
        record(request, {'runtime_kwargs': calls, 'sdk_payloads': payloads, 'marked_inputs': marked,
            'decisions': [asdict(first), asdict(second)], 'progress': state.progress})


def test_legacy_parser_entrypoints_remain_replaceable(monkeypatch):
    runtime = SimpleNamespace(call_chat_json=lambda **kwargs: {'task_notes': {'blocker': 'fixture'}})
    planner = LLMPlanner(runtime=runtime, system_prompt='fixed')
    seen = []
    monkeypatch.setattr(planner, '_parse', lambda value: seen.append('parse') or None)
    monkeypatch.setattr(planner, '_missing_final_reply', lambda response, decision: seen.append('missing') or True)
    monkeypatch.setattr(planner, '_wrapped_final_reply', lambda response: seen.append('wrapped') or AgentDecision.final('合成修复', outcome='partial'))
    assert planner(state=AgentState()).text == '合成修复'
    assert seen == ['parse', 'missing', 'parse', 'wrapped']


def test_material_reference_is_not_reread_between_protocol_and_finish():
    class Context(dict):
        reads = 0
        def get(self, name, *default):
            if name == 'agent_material_session': self.reads += 1
            return super().get(name, *default)
    marked = []
    context = Context(agent_material_session=SimpleNamespace(prompt_package=lambda: {'items': []},
        information=lambda: {'required_status': 'complete'}, mark_model_input=marked.append))
    planner = LLMPlanner(runtime=SimpleNamespace(call_chat_json=lambda **kw: deepcopy(FINAL)),
        system_prompt='fixed', build_user_prompt=lambda _: '原输入')
    assert planner(state=AgentState(context=context)).text == FINAL['text']
    assert marked == ['原输入'] and context.reads == 2


@pytest.mark.parametrize('late_contract,isolated', [(False, False), (True, False), (False, True)])
def test_original_draft_and_isolated_generation_sdk_payloads(tmp_path, request, monkeypatch, late_contract, isolated):
    """复用原真实读取/原稿复提用例的全部断言，再保存请求及最终任务作固定树差分。"""
    import shinku.agent_runtime.demo as demo
    import test_agent_conversation_loop as conversation_tests
    from test_context_draft_reuse import test_actual_sdk_preserves_draft_history_and_avoids_duplicate_generation
    runtime_calls, payloads, responses, task = [], [], [], {}
    original_service = demo.demo_service
    def captured_service(path):
        service, tool, runtime = original_service(path)
        freeze_service_clocks(service)
        original_get = service.task_store.get
        def get(*args, **kwargs):
            value = original_get(*args, **kwargs)
            if value is not None:
                task.clear()
                task.update(deepcopy(value))
            return value
        monkeypatch.setattr(service.task_store, 'get', get)
        return service, tool, runtime
    @contextmanager
    def captured_sdk(responder):
        def respond(payload, index):
            message, finish = responder(payload, index)
            responses.append({'message': deepcopy(message), 'finish_reason': finish})
            return message, finish
        with native_sdk(respond) as (runtime, captured):
            capture_runtime(runtime, runtime_calls)
            yield runtime, captured
            payloads.extend(captured)
    monkeypatch.setattr(demo, 'demo_service', captured_service)
    monkeypatch.setattr(conversation_tests, 'native_sdk', captured_sdk)
    test_actual_sdk_preserves_draft_history_and_avoids_duplicate_generation(
        tmp_path, monkeypatch, late_contract, isolated)
    assert len(payloads) == len(runtime_calls) == 3
    assert task['status'] == 'completed'
    record(request, {'runtime_kwargs': runtime_calls, 'sdk_payloads': payloads,
        'provider_responses': responses, 'task': task})


def test_capability_report_keeps_actual_material_inputs_and_separate_generation(tmp_path, request):
    from shinku.agent_runtime.capability_answer import capability_contract
    from shinku.angelos.conversation_context import conversation_source
    from test_agent_answer_context import decode, old_turn
    service, tool, _ = demo_service(tmp_path)
    freeze_service_clocks(service)
    service.materials = TaskMaterialStore(service.task_store)
    source = conversation_source([{**old_turn(), 'result': {'execution_report': {
        'text': '旧资料' * 2300 + 'HISTORY_TAIL'}}, 'view': {'status': 'failed'}}])
    runtime_calls, responses = [], []
    def respond(payload, index):
        kwargs = runtime_calls[-1]
        data = decode(kwargs['user_prompt']) if kwargs['user_prompt'].startswith('[Host') else json.loads(kwargs['user_prompt'])
        if index == 1:
            gap = next(g for g in data['information']['gaps'] if g['source_id'] == 'conversation-history')
            item = data['task_materials']['items'][0]
            value = {'tool_call': {'type': 'task_material_read', 'reference': item['reference'],
                'offset': item['content_chars'] - gap['remaining_chars'],
                'length': min(gap['remaining_chars'], data['task_materials']['read_limits']['page_chars'])}}
        else:
            assert index in (2, 3)
            assert ('HISTORY_TAIL' in kwargs['user_prompt']) == (index == 2)
            if index == 3: assert 'current_tool_observation' in data
            value = {'kind': 'final', 'text': '现有文件工具可继续使用，当前没有明确需求证明应新增工具。', 'task_outcome': 'completed'}
        responses.append(deepcopy(value))
        return {'role': 'assistant', 'content': json.dumps(value, ensure_ascii=False)}, 'stop'
    try:
        with native_sdk(respond) as (runtime, payloads):
            capture_runtime(runtime, runtime_calls)
            service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True)
            port = service.bind(AgentScope('fixture', 'local:fixture'))
            handle = port.submit(AgentRequest('long', '你有哪些工具', capability_contract(), sources=(source,)))
            view = settled(port, handle.task_id)
            task = service.task_store.get(handle.task_id, requester='fixture', session='local:fixture')
            result = task['execution_result']
            assert view['status'] == 'completed'
            assert len(payloads) == len(runtime_calls) == result['budget']['requests'] == 3
            assert tool.calls == 0 and task['material_information']['required_status'] == 'complete'
            assert [row['tool'] for row in result['evidence']] == ['read_self_state', 'task_material_read']
            assert task['source_data'][0]['content'] == source['content']
            record(request, {'runtime_kwargs': runtime_calls, 'sdk_payloads': payloads,
                'provider_responses': responses, 'task': task, 'result': result})
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
