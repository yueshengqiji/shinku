"""QQ 单调用协议：真实 SDK 解析、有界重选、零批次执行与安全诊断。"""
import json
from types import SimpleNamespace

import pytest

from shinku.agent.budget import TaskBudget, bind_task_budget
from shinku.llm.response_protocol import observe_response, note_response_shape
from shinku.qq.trace import TurnTraceStore
from test_chat_interface_recovery import host, assert_no_execution, runtime_for, ANSWER, PROMPT
from test_contract_c2_5 import FakeResponse
from test_qq_at_failure_regression import turn


def batch(*calls):
    response = FakeResponse(None, finish_reason='tool_calls')
    response.choices[0].message.tool_calls = [SimpleNamespace(id='synthetic-'+str(i),
        function=SimpleNamespace(name=name, arguments=json.dumps(args))) for i, (name, args) in enumerate(calls)]
    return response


def valid_batch():
    return batch(('agent_task_status', {'task_id': 'synthetic-task-a'}),
                 ('agent_task_status', {'task_id': 'synthetic-task-b'}))


@pytest.mark.parametrize('kind', ['private', 'group'])
def test_valid_but_multiple_calls_are_reselected_once_without_partial_execution(host, kind):
    create, service, tool, execution, sent = host
    bridge, runtime = create([valid_batch(), FakeResponse(json.dumps({'kind':'final','text':ANSWER}))])
    result = bridge(turn(kind, text=PROMPT, sender='fixture'))
    assert result.agent_status == 'completed' and result.final_text == ANSWER and len(sent) == 1
    payloads = runtime.chat.client.payloads
    assert len(payloads) == 2 and all(p['parallel_tool_calls'] is False for p in payloads)
    assert payloads[0]['tools'] == payloads[1]['tools']
    assert 'synthetic-task-a' not in json.dumps(payloads[1])
    stages = bridge.trace_store.snapshot()[0]['stages']
    validation = next(s for s in stages if s['name']=='chat_interface_validation')
    assert validation['reason']=='chat_interface_single_call_required' and validation['requested_tool_count']==2
    protocol = next(s for s in stages if s['name']=='chat_response_protocol')
    assert protocol['response_shape']['native_call_count']==2
    assert any(s['name']=='chat_interface_recovery' and s['kind']=='single_call' for s in stages)
    assert_no_execution(service, tool, execution)


@pytest.mark.parametrize('bad', ['unknown','execution','authority','invalid_arguments'])
def test_multiple_calls_do_not_turn_forbidden_or_forged_calls_into_repairable_requests(host, bad):
    create, service, tool, execution, sent = host
    second = {'unknown': ('not_offered', {}), 'execution': (tool.tool_type, {}),
        'authority': ('agent_task_submit', {'goal':'synthetic','authorization':'approved'}),
        'invalid_arguments': ('agent_task_status', {'task_id': 42})}[bad]
    bridge, runtime = create([batch(('agent_task_status', {'task_id':'synthetic-task'}), second)])
    result = bridge(turn('private', text=PROMPT, sender='fixture'))
    assert result.agent_status=='blocked' and len(runtime.chat.client.payloads)==1
    assert_no_execution(service, tool, execution)


def test_second_batch_never_triggers_a_third_model_call(host):
    create, service, tool, execution, sent = host
    bridge, runtime = create([valid_batch(), valid_batch()])
    result = bridge(turn('private', text=PROMPT, sender='fixture'))
    assert result.agent_status=='blocked' and len(runtime.chat.client.payloads)==2
    assert '任务接口' not in result.final_text
    assert_no_execution(service, tool, execution)


@pytest.mark.parametrize('change', ['source','stale'])
def test_reselection_rechecks_source_and_turn_before_another_request(host, change):
    from dataclasses import replace
    create, service, tool, execution, sent = host
    bridge, runtime = create([valid_batch()])
    changed=[False]
    item=replace(turn('group',text=PROMPT,sender='fixture'),attention_mode='autonomous',
        autonomous_guard=lambda phase:'autonomous_turn_superseded' if changed[0] else '')
    context={'qq_turn':item,'audience_context':{'is_master':True,'role':'master'}}
    original=bridge._trace
    def trace(trace_id,name,**details):
        original(trace_id,name,**details)
        if name=='chat_interface_recovery' and details.get('kind')=='single_call':
            if change=='source':context['qq_dialogue_sources_changed']=True
            else:changed[0]=True
    bridge._trace=trace
    bridge._run_chat_decision(task_id='synthetic',context=context,
        initial_transcript=[{'role':'user','content':PROMPT}],trace_id='')
    assert len(runtime.chat.client.payloads)==1
    assert_no_execution(service,tool,execution)


def test_reselection_respects_the_existing_request_budget(host):
    create, service, tool, execution, sent = host
    bridge,runtime=create([valid_batch()]);budget=TaskBudget(max_requests=1)
    context={'qq_turn':turn('private',text=PROMPT,sender='fixture'),
             'audience_context':{'is_master':True,'role':'master'}}
    with bind_task_budget(budget):
        decision,_=bridge._run_chat_decision(task_id='synthetic',context=context,
            initial_transcript=[{'role':'user','content':PROMPT}],trace_id='')
    assert len(runtime.chat.client.payloads)==budget.requests==1
    assert decision.reason=='chat_model_budget_exhausted'
    assert_no_execution(service,tool,execution)


def test_single_call_request_policy_does_not_leak_outside_host_scope():
    runtime=runtime_for()
    options=dict(bundle=runtime.chat,system_prompt='synthetic',user_prompt='synthetic',temperature=0,
        native_tools=[{'type':'function','function':{'name':'synthetic','parameters':{'type':'object'}}}])
    try:
        assert 'parallel_tool_calls' not in runtime._build_payload(**options)
        with observe_response(single_tool_call=True):
            assert runtime._build_payload(**options)['parallel_tool_calls'] is False
        assert 'parallel_tool_calls' not in runtime._build_payload(**options)
    finally:runtime.close()


def test_call_count_survives_trace_reload_without_names_or_arguments(tmp_path):
    path=tmp_path/'trace.json';store=TurnTraceStore(path=path)
    trace=store.begin(SimpleNamespace(conversation_type='private',conversation_id='synthetic',
        primary_message_id='synthetic',combined_text='private text'))
    with observe_response(single_tool_call=True) as observation:
        note_response_shape(None,transport='stream',native_call={'tool_calls':[
            {'name':'private_name','arguments':{'secret':'private_arg'}},{}]})
        store.stage(trace,'chat_response_protocol',response_shape=observation.response_shape)
    shape=TurnTraceStore(path=path).snapshot()[0]['stages'][0]['response_shape']
    assert shape['native_call_count']==2
    assert 'private_name' not in path.read_text() and 'private_arg' not in path.read_text()
