"""当前执行路径回归：真实会话/自查/SDK，供应商响应来自隔离传输。"""
from dataclasses import replace
import json
import os
import sys
from types import SimpleNamespace

import pytest

from shinku.agent_runtime import AgentTurnRequest
from shinku.agent_runtime.context import build_execution_prompt
from shinku.agent_runtime.execution_path import assembly_policy, path_snapshot
from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
from shinku.llm.working_context import WorkingContextPolicy
from test_agent_conversation_loop import native_sdk, observed_contract, turn_env
from test_agent_runtime_boundary import settled
from test_angelos_session_models import bench, new, A, B
from test_angelos_controls import controls


@pytest.mark.parametrize('direct,native,window,supported,expected,limit', [
    (True, True, 0, True, 'direct_reply', 16777216),
    (False, True, 0, True, 'conversation_contract', 16777216),
    (True, False, 0, True, 'direct_reply', 98304),
    (True, True, 32000, True, 'direct_reply', 128000),
    (True, True, 0, False, 'direct_reply', 98304),
])
def test_current_executor_path_matches_actual_prompt_and_self_read(tmp_path, direct, native, window, supported, expected, limit):
    """同一工具看到当前执行器；基础executor故意使用不同模型，防止回归到全局默认。"""
    snapshots = []
    def respond(kw, count, service, tool):
        context = service.executor.profile.runtime.active_context
        if count == 1:
            route = path_snapshot(context)
            snapshots.append(route)
            assert route['model'] == 'session-fixture'
            assert route['prompt_profile'] == expected
            assert route['assembly']['max_bytes'] == limit
            assert route['provider_window'] == (window or None)
            assert route['process_id'] == os.getpid()
            assert route['python_executable'] == sys.executable
            assert sys.executable in kw['user_prompt']
            assert ('conversation' in route['system_blocks_bytes']) is (not direct)
            assert sum(route['system_blocks_bytes'].values()) + len(route['system_blocks_bytes'])-1 <= len(kw['system_prompt'].encode())
            assert 'execution_path' in kw['user_prompt']
            assert ('声明完整验收契约' in kw['system_prompt']) is (not direct)
            # 改变基础执行器的默认模型不能改变已选任务路径。
            service.executor.profile.runtime.chat.model = 'base-default'
            return {'tool_call': {'type': 'read_self_state', 'scope': 'runtime'}}
        assert 'session-fixture' in kw['user_prompt']
        return {'kind': 'final', 'text': '当前任务路径已读取。', 'task_outcome': 'completed',
                **({} if direct else {'task_contract': observed_contract('read_self_state')})}
    with turn_env(tmp_path, respond, reply_delivery=direct) as (service, tool, host, port, calls):
        runtime = service.executor.profile.runtime
        runtime.chat = SimpleNamespace(model='session-fixture')
        runtime.compaction_supported = supported
        runtime.context_window_tokens = lambda: window
        # 保存实际run收到的上下文，测试不从字符串拼回宿主状态。
        original_run = service.executor.run
        def run(**kwargs):
            runtime.active_context = kwargs['context']
            kwargs['context']['_agent_execution_path'] = {'model': 'forged'}
            return original_run(**kwargs)
        service.executor.run = run
        service.executor.profile = replace(service.executor.profile, native_tool_history=native)
        # DemoRuntime未实现原生消息传输；矩阵验证组装路径，不启用原生历史对象。
        if native:
            from contextlib import nullcontext
            runtime.native_message_scope = nullcontext
        handle = port.submit(AgentTurnRequest('path', '查看本次执行路径'))
        settled(port, handle.task_id)
        task = service.task_store.get(handle.task_id, requester='owner', session='angelos:one')
        observations = [r['data']['state_updates']['self_state']['runtime'] for r in task['tool_calls'] if r['name']=='read_self_state']
        assert observations and observations[0]['model'] == 'session-fixture', json.dumps(port.result(handle.task_id),ensure_ascii=False)
        assert observations[0]['execution_path'] == snapshots[0]
        assert tool.calls == 0


def test_real_sdk_receives_selected_route_once_and_self_state_keeps_budget_numbers(tmp_path, monkeypatch):
    """真实SDK的首轮导航、后续tool观察一致；不把token额度被通用脱敏器误删当成功。"""
    monkeypatch.setenv('SHINKU_LLM_CONTEXT_WINDOW_TOKENS', '0')
    def respond(payload, index):
        if index == 1:
            assert '"prompt_profile": "direct_reply"' in json.dumps(payload, ensure_ascii=False).replace('\\"','"')
            return {'role':'assistant','content':'','tool_calls':[{'id':'state','type':'function',
                'function':{'name':'read_self_state','arguments':'{"scope":"runtime"}'}}]}, 'tool_calls'
        receipts = [json.loads(m['content'].split('[host receipt]\n')[-1]) for m in payload['messages'] if m['role']=='tool']
        observed = receipts[-1]['data']['state_updates']['self_state']['runtime']['execution_path']
        assert observed['prompt_profile'] == 'direct_reply'
        assert observed['context_policy']['configured_working_budget']['maximum'] == 96000
        assert observed['context_policy']['configured_working_budget']['trigger'] == 64000
        assert observed['context_policy']['working_budget_applied'] is True
        assert '<redacted>' not in json.dumps(observed)
        return {'role':'assistant','content':'本轮使用直接交付与原生历史，工作输入上限96000 token。'}, 'stop'
    with turn_env(tmp_path, lambda *a: pytest.fail('base runtime called'), reply_delivery=True) as (service, tool, host, port, _):
        with native_sdk(respond) as (base, calls):
            runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
            try:
                service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True, native_tool_history=True)
                handle = port.submit(AgentTurnRequest('native-path','核对当前执行路径'))
                settled(port, handle.task_id)
                result = port.result(handle.task_id)
                assert len(calls) == result['budget']['requests'] == 2, result
                assert result['execution_report']['text'].startswith('本轮使用')
                assert tool.calls == 0
            finally:
                runtime.compactor.db.close()


@pytest.mark.parametrize('mode,supported,aware', [('observe',True,True),('enforce',False,True),('enforce',True,False)])
def test_runtime_policy_reports_actual_enablement(mode,supported,aware):
    runtime=AngelosRuntime(SimpleNamespace(),ReasoningView(),context_awareness=aware,compaction_supported=supported,
        working_context_policy=WorkingContextPolicy(mode=mode))
    try:
        result=runtime.execution_context_policy()
        assert result['working_budget_applied'] is (mode=='enforce' and supported and aware)
        assert (result['configured_working_budget'] is not None) is aware
    finally:
        runtime.compactor.db.close()


def test_missing_or_dictionary_route_is_unknown_and_assembly_uses_shared_selector():
    context={'_agent_execution_path':{'prompt_profile':'forged'}, 'agent_context_compaction_supported':True}
    assert path_snapshot(context)=={'status':'not_selected'}
    assert assembly_policy(context,native_rules=True)['max_bytes']==16777216
    assert assembly_policy(context,native_rules=False)['max_bytes']==98304
    state=SimpleNamespace(context=context,transcript=[])
    assert build_execution_prompt(state,native_rules=True)


def test_real_workbench_session_self_read_uses_its_selected_executor(bench, monkeypatch):
    """经过实际会话模型路由，而非只把全局模型名改掉来模拟不同任务。"""
    import time
    workbench, host, client, made = bench
    original = host.models.create_runtime
    def create(selected):
        runtime = original(selected)
        count = [0]
        def answer(**kwargs):
            count[0] += 1
            if count[0] == 1:
                return {'tool_call': {'type':'read_self_state','scope':'runtime'}}
            return {'kind':'final','text':'本次会话模型已读取。','task_outcome':'completed'}
        runtime.call_chat_json = answer
        return runtime
    monkeypatch.setattr(host.models, 'create_runtime', create)
    ids = [new(client), new(client)]
    assert client.post(f'/angelos/api/conversations/{ids[1]}/model',json=B).status_code==200
    for cid in ids:
        assert client.post(f'/angelos/api/conversations/{cid}/messages',json={'text':'核对当前执行路径','request_key':cid}).status_code==200
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        rows=[workbench.refresh(cid) for cid in ids]
        if all(row['turns'][-1]['stage']=='finished' for row in rows):break
        time.sleep(.01)
    for row,expected in zip(rows,(A['modelId'],B['modelId'])):
        tid=row['turns'][-1]['task_id']
        task=host.service.task_store.get(tid,requester=host.requester,session='angelos:'+row['id'])
        state=next(c['data']['state_updates']['self_state']['runtime'] for c in task['tool_calls'] if c['name']=='read_self_state')
        assert state['model']==state['execution_path']['model']==expected
        assert state['execution_path']['prompt_profile']=='direct_reply'
