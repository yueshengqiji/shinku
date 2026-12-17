"""模型请求恢复：合成时钟、真实SDK模拟传输及真实工具；不访问供应商。"""
from dataclasses import replace
import json

import httpx
from openai import APIStatusError
import pytest

from shinku.agent.budget import TaskBudgetExceeded
from shinku.agent_runtime import AgentTurnRequest
from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
from shinku.llm.call_recovery import ModelRecoveryPolicy, active_recovery, invoke_observed
from shinku.llm.policy import RuntimePolicy
from shinku.llm.response_protocol import note_response, note_call_failure, note_finish_reason
from test_agent_conversation_loop import native_sdk, turn_env
from test_agent_runtime_boundary import settled


OPTIONS={'classify_invalid_output':True}
FAST=ModelRecoveryPolicy(empty_delays=(0,0),transient_delays=(0,0))


class Clock:
    def __init__(self):self.now=0.;self.sleeps=[]
    def read(self):return self.now
    def sleep(self,seconds):self.sleeps.append(seconds);self.now+=seconds


def fake_call(outcomes, calls):
    def call():
        session=active_recovery();session.before_send();session.attempt_budget['remaining']-=1
        result=outcomes[min(len(calls),len(outcomes)-1)];calls.append(result)
        if result=='empty':note_finish_reason('stop');note_response('empty_response')
        return {'text':result}
    return call


def test_empty_then_success_waits_without_polluting_final_observation():
    clock=Clock();calls=[];events=[]
    result,observation=invoke_observed(fake_call(['empty','ok'],calls),options=OPTIONS,
        policy=ModelRecoveryPolicy(),notify=events.append,clock=clock.read,sleep=clock.sleep)
    assert result=={'text':'ok'} and observation.events==[]
    assert len(calls)==2 and clock.now==1 and max(clock.sleeps)<=.25
    assert events[0]['status']=='waiting' and events[0]['next_attempt']==2
    assert events[-2]['status']=='recovered' and events[-1] is None
    assert active_recovery() is None


def test_five_empty_replies_exhaust_one_shared_attempt_limit():
    clock=Clock();calls=[];events=[]
    result,observation=invoke_observed(fake_call(['empty'],calls),options=OPTIONS,
        policy=ModelRecoveryPolicy(),notify=events.append,clock=clock.read,sleep=clock.sleep)
    assert len(calls)==5 and clock.now==20
    assert events[-2]['status']=='exhausted' and events[-1] is None
    assert observation.events==[{'stage':'empty_response'}]


@pytest.mark.parametrize('reason',['task_canceled','agent_permission_changed','request_changed','task_budget_exceeded'])
def test_interrupt_during_wait_stops_before_another_request(reason):
    clock=Clock();calls=[];events=[]
    def check():
        if clock.now>=.5:raise TaskBudgetExceeded(reason)
    with pytest.raises(TaskBudgetExceeded,match=reason):
        invoke_observed(fake_call(['empty'],calls),options=OPTIONS,policy=ModelRecoveryPolicy(),
            check=check,notify=events.append,clock=clock.read,sleep=clock.sleep)
    assert len(calls)==1 and clock.now==.5 and events[-1] is None


def test_recovery_deadline_includes_slow_retry_and_wait():
    clock=Clock();calls=[]
    call=fake_call(['empty'],calls)
    def slow():
        result=call()
        if len(calls)>1:clock.now+=3
        return result
    invoke_observed(slow,options=OPTIONS,policy=ModelRecoveryPolicy(recovery_seconds=2),clock=clock.read,sleep=clock.sleep)
    assert len(calls)==2


def status_error(status,body=None,headers=None):
    response=httpx.Response(status,json=body or {'error':{'message':'synthetic'}},
        headers=headers,request=httpx.Request('POST','https://offline.example.invalid/v1'))
    return APIStatusError('synthetic',response=response,body=body)


@pytest.mark.parametrize('header',['120','Wed, 21 Oct 2099 07:28:00 GMT'])
def test_retry_after_larger_than_recovery_window_does_not_retry_early(header):
    clock=Clock();calls=[];events=[]
    def call():
        session=active_recovery();session.before_send();session.attempt_budget['remaining']-=1;calls.append(True)
        note_call_failure('service_call',status_error(429,headers={'Retry-After':header}));note_response('transport_error')
        return {}
    invoke_observed(call,options=OPTIONS,policy=ModelRecoveryPolicy(recovery_seconds=60),clock=clock.read,sleep=clock.sleep,notify=events.append)
    assert len(calls)==1 and clock.now==0


@pytest.mark.parametrize('status,body',[(401,None),(403,None),(404,None),(402,None),(400,None),
    (503,{'error':{'code':'upstream_authentication_required','type':'server_error'}}),
    (429,{'error':{'code':'insufficient_quota'}}),(400,{'error':{'code':'context_length_exceeded'}})])
def test_permanent_provider_failure_is_not_retried(status,body):
    calls=[]
    def call():
        session=active_recovery();session.before_send();session.attempt_budget['remaining']-=1;calls.append(True)
        note_call_failure('service_call',status_error(status,body));note_response('transport_error');return {}
    invoke_observed(call,options=OPTIONS,policy=FAST)
    assert len(calls)==1


def test_sdk_tool_effect_happens_once_and_empty_retries_keep_identical_history(tmp_path):
    with turn_env(tmp_path,lambda *a:pytest.fail('base called'),reply_delivery=True) as (service,tool,host,port,_):
        def reply(payload,index):
            if index==1:
                return {'role':'assistant','content':'','tool_calls':[{'id':'write','type':'function',
                    'function':{'name':'demo_file','arguments':json.dumps({'path':str(tool.path)})}}]},'tool_calls'
            if index in {2,3}:return {'role':'assistant','content':''},'stop'
            assert tool.calls==1
            return {'role':'assistant','content':'合成文件已经写入；本轮已完成。'},'stop'
        with native_sdk(reply) as (base,calls):
            base.runtime_policy=RuntimePolicy(http_attempts=8)
            # 固定合成输出上界；失败请求仍保守记账，不把未知费用当零。
            base.chat.client._shinku_model_limits={'model':base.chat.model,'maxOutputTokens':1024}
            runtime=AngelosRuntime(base,ReasoningView(),context_awareness=True);runtime.model_call_recovery_policy=replace(FAST,prompt_jitter=False)
            try:
                service.executor.profile=replace(service.executor.profile,runtime=runtime,runtime_meters_budget=True,native_tool_history=True)
                handle=port.submit(AgentTurnRequest('recover','创建合成文件 '+str(tool.path)))
                settled(port,handle.task_id);result=port.result(handle.task_id)
                assert result['execution']['reason']=='reply_delivered',result
                assert len(calls)==result['budget']['requests']==4 and result['budget']['reported_tokens']==64
                assert tool.calls==result['budget']['tools']==1
                assert calls[1]['messages']==calls[2]['messages']==calls[3]['messages']
                outputs=runtime.view.outputs(handle.task_id)
                assert sum(r.get('diagnostics',{}).get('failure')=='output_empty' for r in outputs)==2
                assert any(r.get('recovery',{}).get('status')=='recovered' for r in outputs)
                assert runtime.view.activity(handle.task_id) is None
            finally:runtime.compactor.db.close()


@pytest.mark.parametrize('failures,expected', [(['empty','empty'],3),(['network','empty'],3),
    (['network','network','network'],4), (['empty','network','empty','rate'],5), (['empty']*5,5),(['timeout','empty'],3),(['server','empty'],3),(['rate','empty'],3)])
def test_sdk_transport_and_empty_responses_share_five_physical_requests(tmp_path,failures,expected):
    def reply(payload,index):
        failure=failures[index-1] if index<=len(failures) else ''
        if failure=='network':raise httpx.ConnectError('synthetic disconnect')
        if failure=='timeout':raise status_error(408)
        if failure in {'server','rate'}:raise status_error(500 if failure=='server' else 429)
        return {'role':'assistant','content':'' if failure else '已恢复并交付。'},'stop'
    with turn_env(tmp_path,lambda *a:pytest.fail('base called'),reply_delivery=True) as (service,tool,host,port,_):
        with native_sdk(reply) as (base,calls):
            base.runtime_policy=RuntimePolicy(http_attempts=8)
            base.chat.client._shinku_model_limits={'model':base.chat.model,'maxOutputTokens':1024}
            runtime=AngelosRuntime(base,ReasoningView(),context_awareness=True);runtime.model_call_recovery_policy=FAST
            try:
                service.executor.profile=replace(service.executor.profile,runtime=runtime,runtime_meters_budget=True,native_tool_history=True)
                handle=port.submit(AgentTurnRequest('recover','解释当前问题'))
                settled(port,handle.task_id);result=port.result(handle.task_id)
                assert len(calls)==result['budget']['requests']==expected,json.dumps({'result':result,'outputs':runtime.view.outputs(handle.task_id)},ensure_ascii=False)
                assert (result['execution']['reason']=='reply_delivered') is (len(failures)<5)
                assert tool.calls==0 and runtime.view.activity(handle.task_id) is None
            finally:runtime.compactor.db.close()


def test_progress_exposes_recovery_through_existing_activity():
    from test_angelos_progress import sample
    from shinku.angelos.progress_view import project
    task,view=sample();task['inflight']=[]
    activity={'started':10,'recovery':{'status':'waiting','reason':'output_empty','next_attempt':2,'maximum':3}}
    result=project(task,view,activity=activity,now=10)
    assert result['phase']=='model_recovery' and '2/3' in result['text'] and '空内容' in result['text']


def test_summary_calls_do_not_borrow_decision_recovery_attempts():
    from shinku.llm.context_compaction import summary_call_scope
    calls=[]
    call=fake_call(['ok'],calls)
    def with_summary():
        session=active_recovery()
        with summary_call_scope():assert active_recovery() is None
        assert active_recovery() is session
        return call()
    invoke_observed(with_summary,options=OPTIONS,policy=FAST)
    assert len(calls)==1


def test_broken_progress_receiver_does_not_retry_valid_response():
    calls=[]
    def broken(event):raise OSError('synthetic display failure')
    result,_=invoke_observed(fake_call(['empty','ok'],calls),options=OPTIONS,policy=FAST,notify=broken)
    assert result=={'text':'ok'} and len(calls)==2 and active_recovery() is None


@pytest.mark.parametrize('action',['cancel','revoke','budget'])
def test_real_service_interrupts_recovery_without_a_second_http_request(tmp_path,action):
    import threading
    waiting=threading.Event();revoked=threading.Event()
    with turn_env(tmp_path,lambda *a:pytest.fail('base called'),reply_delivery=True) as (service,tool,host,port,_):
        original=service.authorize
        def authorize(*args):
            grant=original(*args)
            return replace(grant,still_authorized=lambda:not revoked.is_set(),
                budget_limits={**grant.budget_limits,**({'max_requests':1} if action=='budget' else {})})
        service.authorize=authorize
        with native_sdk(lambda *args:({'role':'assistant','content':''},'stop')) as (base,calls):
            runtime=AngelosRuntime(base,ReasoningView(),context_awareness=True)
            if action!='cancel':runtime.model_call_recovery_policy=FAST
            original_notify=runtime.report_model_recovery
            def notify(event):
                original_notify(event)
                if event and event['status']=='waiting':
                    waiting.set()
                    if action=='revoke':revoked.set()
            runtime.report_model_recovery=notify
            try:
                service.executor.profile=replace(service.executor.profile,runtime=runtime,runtime_meters_budget=True,native_tool_history=True)
                handle=port.submit(AgentTurnRequest('interrupt','解释当前问题'))
                if action=='cancel':
                    assert waiting.wait(3)
                    port.cancel(handle)
                settled(port,handle.task_id);result=port.result(handle.task_id)
                expected={'cancel':'task_canceled','revoke':'agent_permission_changed','budget':'task_model_budget_exhausted'}[action]
                assert result['execution']['reason']==expected,result
                assert len(calls)==1 and tool.calls==0 and runtime.view.activity(handle.task_id) is None
            finally:runtime.compactor.db.close()


def test_unknown_failed_usage_keeps_original_conservative_budget(tmp_path):
    def disconnect(*args):raise httpx.ConnectError('synthetic disconnect')
    with turn_env(tmp_path,lambda *a:pytest.fail('base called'),reply_delivery=True) as (service,tool,host,port,_):
        with native_sdk(disconnect) as (base,calls):
            runtime=AngelosRuntime(base,ReasoningView(),context_awareness=True);runtime.model_call_recovery_policy=FAST
            try:
                service.executor.profile=replace(service.executor.profile,runtime=runtime,runtime_meters_budget=True,native_tool_history=True)
                handle=port.submit(AgentTurnRequest('unknown-usage','解释当前问题'))
                settled(port,handle.task_id);result=port.result(handle.task_id)
                assert len(calls)==result['budget']['requests']==1
                assert result['budget']['reported_tokens']==0 and result['budget']['estimated_requests']==1
                assert result['budget']['tokens']==result['budget']['max_tokens']
                assert result['execution']['reason']=='task_token_budget_exhausted'
                assert tool.calls==0
            finally:runtime.compactor.db.close()


def test_empty_output_retry_applies_prompt_jitter(tmp_path):
    """验证空返回重试时自动注入引导提示词打破死循环，并适度提高温度。"""
    with turn_env(tmp_path, lambda *a: pytest.fail('base called'), reply_delivery=True) as (service, tool, host, port, _):
        def reply(payload, index):
            if index == 1:
                return {'role': 'assistant', 'content': ''}, 'stop'
            assert any('宿主提示' in str(m.get('content', '')) for m in payload['messages'])
            assert payload.get('temperature', 0.2) > 0.2
            return {'role': 'assistant', 'content': '收到提示，成功根据上下文生成正常答复。'}, 'stop'

        with native_sdk(reply) as (base, calls):
            base.runtime_policy = RuntimePolicy(http_attempts=8)
            base.chat.client._shinku_model_limits = {'model': base.chat.model, 'maxOutputTokens': 1024}
            runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
            runtime.model_call_recovery_policy = FAST
            try:
                service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True, native_tool_history=True)
                handle = port.submit(AgentTurnRequest('jitter-test', '分析当前状态'))
                settled(port, handle.task_id)
                result = port.result(handle.task_id)
                assert result['execution']['reason'] == 'reply_delivered'
                assert len(calls) == 2
                assert '宿主提示' in str(calls[1]['messages'])
            finally:
                runtime.compactor.db.close()


def test_fallback_model_switching_on_consecutive_empty(tmp_path):
    """验证同模型空返回重试耗尽前，自动切换至备选模型完成故障转移。"""
    import threading
    from shinku.llm.runtime_types import ModelBundle
    with turn_env(tmp_path, lambda *a: pytest.fail('base called'), reply_delivery=True) as (service, tool, host, port, _):
        def reply(payload, index):
            model = payload.get('model', '')
            if model == 'deepseek-flash':
                return {'role': 'assistant', 'content': ''}, 'stop'
            if model == 'glm-4-flash':
                return {'role': 'assistant', 'content': '来自备选模型 GLM 的成功回复。'}, 'stop'
            return {'role': 'assistant', 'content': ''}, 'stop'

        with native_sdk(reply) as (base, calls):
            base.runtime_policy = RuntimePolicy(http_attempts=8)
            base.chat.client._shinku_model_limits = {'model': base.chat.model, 'maxOutputTokens': 1024}
            base._counters = {'chat_fallback_model_used': 0}
            base._counters_lock = threading.RLock()
            base._add_metric = lambda key, amount=1: base._counters.update({key: base._counters.get(key, 0) + amount})
            base.fallback_chat = ModelBundle(client=base.chat.client, model='glm-4-flash')
            runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
            runtime.model_call_recovery_policy = FAST
            try:
                service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True, native_tool_history=True)
                handle = port.submit(AgentTurnRequest('fallback-test', '执行故障转移'))
                settled(port, handle.task_id)
                result = port.result(handle.task_id)
                assert result['execution']['reason'] == 'reply_delivered'
                assert len(calls) == 3
                assert calls[0]['model'] == 'deepseek-flash'
                assert calls[1]['model'] == 'deepseek-flash'
                assert calls[2]['model'] == 'glm-4-flash'
                assert base._counters['chat_fallback_model_used'] >= 1
            finally:
                runtime.compactor.db.close()


def test_soft_degradation_preserves_checkpoint_and_tool_summary(tmp_path):
    """验证遇到不可恢复的空返回时，不粗暴丢弃执行成果，保留工具执行摘要与恢复检查点。"""
    with turn_env(tmp_path, lambda *a: pytest.fail('base called'), reply_delivery=True) as (service, tool, host, port, _):
        def reply(payload, index):
            if index == 1:
                return {'role': 'assistant', 'content': '', 'tool_calls': [{
                    'id': 'demo_call_1', 'type': 'function',
                    'function': {'name': 'demo_file', 'arguments': json.dumps({'path': str(tool.path)})}}]}, 'tool_calls'
            return {'role': 'assistant', 'content': ''}, 'stop'

        with native_sdk(reply) as (base, calls):
            base.runtime_policy = RuntimePolicy(http_attempts=8)
            base.chat.client._shinku_model_limits = {'model': base.chat.model, 'maxOutputTokens': 1024}
            runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
            runtime.model_call_recovery_policy = FAST
            try:
                service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True, native_tool_history=True)
                handle = port.submit(AgentTurnRequest('soft-degrade-test', '写入文件并分析'))
                settled(port, handle.task_id)
                result = port.result(handle.task_id)
                assert result['execution']['reason'] == 'conversation_output_empty'
                assert result['execution']['status'] == 'failed'
                report_text = result['execution_report']['text']
                assert '已保留的前序执行成果' in report_text
                assert 'demo_file' in report_text
                assert '共完成 1 项工具操作' in report_text
                task = service.task_store.get(handle.task_id, requester='owner', session='angelos:one')
                assert task['progress'].get('checkpoint_available') is True
                assert task['progress'].get('resumable_after_empty') is True
                assert task['progress'].get('tool_calls_retained') == 1
            finally:
                runtime.compactor.db.close()



@pytest.mark.parametrize('interruption', ['sse_error', 'missing_finish'])
def test_stream_interrupt_retries_decision_without_replaying_tool(tmp_path, monkeypatch, interruption):
    """完整工具调用已执行，下一步的半截工具参数须丢弃，只重试该步。"""
    from test_angelos_json_stream import delta, stream_sdk, USAGE

    with turn_env(tmp_path, lambda *a: pytest.fail('base called'), reply_delivery=True) as (service, tool, _, port, _):
        def stream():
            if len(calls) == 3:
                yield delta({'content': '合成文件已经写入。'})
                yield delta(finish='stop')
            else:
                arguments = json.dumps({'path': str(tool.path)}) if len(calls) == 1 else '{"path":'
                yield delta({'tool_calls': [{'index': 0, 'id': 'write', 'type': 'function',
                                             'function': {'name': 'demo_file', 'arguments': arguments}}]})
                if len(calls) == 2:
                    if interruption == 'sse_error':
                        yield {'error': {'message': 'unexpected EOF'}}
                    return
                yield delta(finish='tool_calls')
            yield USAGE

        with stream_sdk(stream, monkeypatch) as (base, calls, closed):
            base.chat.client._shinku_model_limits = {'model': base.chat.model, 'maxOutputTokens': 1024}
            runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
            runtime.model_call_recovery_policy = FAST
            try:
                service.executor.profile = replace(service.executor.profile, runtime=runtime,
                    runtime_meters_budget=True, native_tool_history=True)
                handle = port.submit(AgentTurnRequest('stream-recovery', '创建合成文件 ' + str(tool.path)))
                settled(port, handle.task_id)
                result = port.result(handle.task_id)
                assert result['execution']['reason'] == 'reply_delivered'
                assert tool.calls == result['budget']['tools'] == 1
                assert len(calls) == result['budget']['requests'] == len(closed) == 3
                assert calls[1]['messages'] == calls[2]['messages']
            finally:
                runtime.compactor.db.close()
                runtime.view.db.close()


@pytest.mark.parametrize('code', ['invalid_api_key', 'insufficient_quota', 'unrecognized_error'])
def test_stream_error_with_other_provider_code_is_not_retried(monkeypatch, code):
    from test_angelos_json_stream import call, stream_sdk

    def stream():
        yield {'error': {'code': code, 'message': 'unexpected EOF'}}

    with stream_sdk(stream, monkeypatch) as (base, calls, closed):
        runtime = AngelosRuntime(base, ReasoningView())
        try:
            with runtime.bind_task('nontransient'):
                answer, observation = invoke_observed(lambda: call(runtime), options=OPTIONS, policy=FAST)
            assert answer == {} and observation.call_failure['exception_types'] == ['APIError']
            assert len(calls) == len(closed) == 1
        finally:
            runtime.compactor.db.close()
            runtime.view.db.close()


@pytest.mark.parametrize('cancel', [False, True])
def test_slow_summary_timeouts_use_five_attempts_and_backoff_can_be_canceled(cancel):
    from shinku.llm.context_compaction import summary_call_scope
    from shinku.llm.native_messages import NativeProtocolError

    clock, sent = Clock(), []
    def request():
        session = active_recovery()
        session.before_send()
        session.attempt_budget['remaining'] -= 1
        sent.append(clock.now)
        clock.now += 120
        note_call_failure('service_call', TimeoutError())
        note_response('transport_error')
        return {}

    def check():
        if cancel and clock.sleeps:
            raise NativeProtocolError('context_compaction_canceled')

    with summary_call_scope():
        def run():
            return invoke_observed(request, options=OPTIONS, policy=ModelRecoveryPolicy(),
                                   check=check, clock=clock.read, sleep=clock.sleep)
        if cancel:
            with pytest.raises(NativeProtocolError, match='context_compaction_canceled'):
                run()
            assert sent == [0]
        else:
            run()
            assert sent == [0, 122, 247, 377, 517]
