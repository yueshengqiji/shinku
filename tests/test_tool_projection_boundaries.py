"""CTX5供给边界：真实工作区/材料库、原生SDK模拟及命令回执展示，不访问供应商。"""
import copy
from dataclasses import replace
import json

import pytest

from shinku.agent.tool_context import model_tool_content, _excerpt
from shinku.agent.tool_projection import PREVIEW_TOKENS, INLINE_TOKENS
from shinku.llm.context_budget import estimate_text_tokens
from shinku.tools.execution import execute_invocation, ExecutionPolicy
from shinku.tools.invocation import ToolInvocation, ToolResultEnvelope
from test_working_context import retained_workspace
from test_shell_tool_context import materials, envelope, retain, receipt


def decode(text):
    return json.loads(text.split('[host receipt]\n',1)[1])


def capture(active, invocation, result):
    call={'id':invocation.id,'name':invocation.name,'status':result.status}
    call['material_reference']=active.capture_tool_output(invocation,result)
    saved=active.store.store.save(active.task);active.task.clear();active.task.update(saved)
    return call


def read_result(fixture, text, *, operation='workspace_read_lines', args=None):
    active,_,_,path,tools,context,_=fixture;path.write_text(text)
    invocation=ToolInvocation(operation,args or {'path':'example.py','start_line':1,'line_count':120},id='ctx5')
    _,result=execute_invocation(invocation,handlers=tools,context=context)
    assert result.status=='ok',result
    return active,result,capture(active,invocation,result)


def recover(active, view):
    proof=view['evidence_view'];source=proof['source_range'];offset=0;raw=''
    while offset<source['length']:
        page=active.read(proof['material_reference']['reference'],offset=offset,
            length=min(proof['page_chars'],source['length']-offset))
        raw+=page['content'];offset+=page['returned_chars']
    return json.loads(raw)


def test_requested_hundred_line_scope_is_complete_without_material_reads(retained_workspace):
    text=''.join(f'value_{i} = "'+('x'*65)+'"\n' for i in range(120))
    active,result,call=read_result(retained_workspace,text,args={'path':'example.py','start_line':11,'line_count':100})
    original=copy.deepcopy(result);wire=model_tool_content(result,call,active);view=decode(wire)
    assert PREVIEW_TOKENS<estimate_text_tokens(wire)<=INLINE_TOKENS
    assert 'evidence_view' not in view and view['data']['state_updates']==result.data['state_updates']
    assert view['data']['state_updates']['text']==''.join(text.splitlines(keepends=True)[10:110])
    assert view['data']['state_updates']['start_line']==11 and view['data']['state_updates']['end_line']==110
    assert not view['data']['state_updates']['read_complete']  # 完整范围不冒充完整文件。
    assert active.store.read_receipts(active.task)==[] and result==original


@pytest.mark.parametrize('text', ['X'*20000+'\n', '超长正文'*4800+'\n',
    ''.join(f'row_{i}: '+('x'*160)+'\n' for i in range(120)),
    ''.join(f'row_{i}: '+('x'*160)+'\r\n' for i in range(120))])
def test_large_read_fits_final_budget_and_original_remains_recoverable(retained_workspace,text):
    active,result,call=read_result(retained_workspace,text)
    original=copy.deepcopy(result);wire=model_tool_content(result,call,active);view=decode(wire)
    assert estimate_text_tokens(wire)<=PREVIEW_TOKENS
    proof=view['evidence_view'];span=proof['field_ranges']['text'];prefix=text[:span['end']]
    shown=view['data']['state_updates']['text']
    assert shown.startswith(prefix) and '[后续正文按材料引用补读]' in shown
    assert span['total']==len(text) and 0<span['end']<len(text)
    if 'provided_lines' in span:
        assert prefix==''.join(text.splitlines(keepends=True)[:span['provided_lines']])
        assert span['next_line']==1+span['provided_lines']
    assert active.store.read_receipts(active.task)==[]
    assert recover(active,view)['state_updates']==original.data['state_updates']
    assert result==original


def test_real_search_preserves_entries_and_source_pagination(retained_workspace):
    text=''.join(f'needle-{i}: '+('x'*180)+'\n' for i in range(240))
    active,result,call=read_result(retained_workspace,text,operation='workspace_search',
        args={'path':'.','glob':'example.py','query':'needle','mode':'content','limit':100})
    original=copy.deepcopy(result);wire=model_tool_content(result,call,active);view=decode(wire)
    assert estimate_text_tokens(wire)<=PREVIEW_TOKENS
    updates=view['data']['state_updates'];span=view['evidence_view']['field_ranges']['matches']
    assert span['unit']=='entries' and 0<span['end']<span['total']==100
    assert updates['matches']==result.data['state_updates']['matches'][:span['end']]
    for key in ('total_matches','next_offset','snapshot','search_scope','scan_complete'):
        assert updates[key]==result.data['state_updates'][key]
    cursor = span['next_read']
    ref = view['evidence_view']['material_reference']['reference']
    page = active.read(ref, **cursor, length=512)
    assert json.loads(page['content']) == result.data['state_updates']['matches'][span['end']]
    assert recover(active,view)['state_updates']==original.data['state_updates'] and result==original


def test_multiple_body_fields_share_budget_instead_of_forcing_full_fallback(retained_workspace):
    active=retained_workspace[0]
    updates={'text':'x'*8000,'entries':[{'name':'entry-'+str(i)+'x'*70} for i in range(100)],
        'source_candidates':[{'name':'source-'+str(i)+'x'*70} for i in range(100)],'status':'known'}
    result=ToolResultEnvelope('multi','ok',json.dumps(updates),
        {'tool_type':'workspace_info','state_updates':updates},executed=True)
    call=capture(active,ToolInvocation('workspace_info',id='multi'),result)
    original=copy.deepcopy(result);wire=model_tool_content(result,call,active);view=decode(wire)
    assert estimate_text_tokens(wire)<=PREVIEW_TOKENS
    ranges=view['evidence_view']['field_ranges']
    assert all(0<span['end']<span['total'] for span in ranges.values())
    assert view['data']['state_updates']['status']=='known'
    assert recover(active,view)['state_updates']==updates and result==original


def test_unprojectable_metadata_is_preserved_in_full(retained_workspace):
    active=retained_workspace[0];updates={'text':'BODY'*4000,'error_details':'DETAIL'*2000}
    result=ToolResultEnvelope('protected','error',json.dumps(updates),
        {'tool_type':'workspace_info','state_updates':updates},executed=True)
    call=capture(active,ToolInvocation('workspace_info',id='protected'),result)
    view=decode(model_tool_content(result,call,active))
    assert 'evidence_view' not in view and view['data']['state_updates']==updates


def test_medium_shell_output_is_complete_and_errors_are_unchanged(materials):
    active,ledger,_,_=materials;output=''.join(f'line {i}: '+('x'*65)+'\n' for i in range(100))
    result=envelope(output,'error-marker',status='error');call=retain(active,ledger,result)
    original=copy.deepcopy(result);wire=model_tool_content(result,call,active);view=receipt(wire)
    assert len(output)>6000 and estimate_text_tokens(wire)<=INLINE_TOKENS
    assert 'output_preview' not in view and output in wire and wire.count('error-marker')==1
    assert view['status']=='error' and view['data']['state_updates']['returncode']==7
    assert active.store.read_receipts(active.task)==[] and result==original


@pytest.mark.parametrize('text',[''.join(f'line {i}: '+('x'*65)+'\n' for i in range(400)), 'x'*20000])
def test_shell_excerpt_uses_available_line_boundaries_and_exact_offsets(text):
    shown,span=_excerpt(text,6000);left,right=span
    assert shown.startswith(text[:left]) and shown.endswith(text[right:])
    assert len(text[:left])+len(text[right:])<=6000
    if '\n' in text:
        assert text[left-1]=='\n' and text[right-1]=='\n'


def test_sdk_receives_complete_requested_scope_in_two_model_calls(tmp_path):
    """实际文件适配器、Service和SDK MockTransport；模型脚本只检查供给，不衡量真实模型质量。"""
    from shinku.agent_runtime.demo import demo_service
    from shinku.agent_runtime import AgentTurnRequest
    from shinku.agent_runtime.materials import TaskMaterialStore
    from shinku.hosts.tool_host import ToolHost
    from shinku.tools.registry import ToolRegistry
    from shinku.tools.workspace import build_workspace_tools
    from shinku.angelos.host import ServiceHost
    from test_agent_conversation_loop import native_sdk
    from test_agent_runtime_boundary import settled
    root=tmp_path/'project';root.mkdir();text=''.join(f'value_{i} = "'+('x'*65)+'"\n' for i in range(120))
    (root/'sample.py').write_text(text);service,_,_=demo_service(tmp_path)
    tools={t.tool_type:t for t in build_workspace_tools(root,authorize=lambda ctx,write:True)}
    service.executor.tool_host=ToolHost(ToolRegistry(tools));service.materials=TaskMaterialStore(service.task_store)
    original=service.authorize
    service.authorize=lambda *args:replace(original(*args),allowed_tools=frozenset(tools),permission_mode='full',
        policy=ExecutionPolicy(risk_by_tool={name:'low' for name in tools}))
    errors=[]
    def reply(payload,index):
        if index==1:
            return {'role':'assistant','content':'','tool_calls':[{'id':'read','type':'function','function':{
                'name':'workspace_read_lines','arguments':json.dumps({'path':'sample.py','start_line':11,'line_count':100})}}]},'tool_calls'
        bodies=[m['content'] for m in payload['messages'] if m['role']=='tool']
        try:
            assert index==2 and len(bodies)==1
            assert decode(bodies[0])['data']['state_updates']['text']==''.join(text.splitlines(keepends=True)[10:110])
        except AssertionError as exc:errors.append(str(exc));raise
        return {'role':'assistant','content':'已完整取得指定的第11至110行。'},'stop'
    try:
        with native_sdk(reply) as (runtime,calls):
            service.executor.profile=replace(service.executor.profile,runtime=runtime,runtime_meters_budget=True,native_tool_history=True)
            port=ServiceHost(service,requester='owner').port('one')
            handle=port.submit(AgentTurnRequest('ctx5-sdk','读取sample.py第11至110行'))
            settled(port,handle.task_id);result=port.result(handle.task_id)
            assert not errors and len(calls)==result['budget']['requests']==2,result
            assert result['budget']['tools']==1 and result['execution_report']['text'].startswith('已完整')
    finally:service.coordinator.shutdown(wait=True);service.task_store.close()


def test_preview_cursor_and_search_read_same_frozen_workspace_version(retained_workspace):
    from shinku.agent_runtime.material_session import MaterialReadTool
    text = ''.join(f'row_{i}: "' + 'x'*140 + '"\r\n' for i in range(175))
    args = {'path': 'example.py', 'start_line': 20, 'line_count': 120}
    active, result, call = read_result(retained_workspace, text, args=args)
    proof = decode(model_tool_content(result, call, active))['evidence_view']
    reader = MaterialReadTool(active)
    ref = proof['material_reference']
    def page(**lookup):
        value = reader.execute(call={'reference': ref['reference'], 'version': ref['version'], **lookup}, context={})
        assert value['status'] == 'ok', value
        return json.loads(value['followup_context'])
    cursor = proof['field_ranges']['text']['next_read']
    captured = result.data['state_updates']['text']
    assert page(**cursor, length=80)['content'] == captured[cursor['offset']:cursor['offset'] + 80]
    retained_workspace[3].write_text("row_112: updated\n")
    found = page(find='row_112: "', length=100)
    assert found['matches'] == [{'field': 'text', 'offset': captured.index('row_112:'), 'line': 113}]
    assert found['content'] == captured[found['offset']:found['next_offset']]
    assert 'updated' not in found['content']
    _, current = execute_invocation(ToolInvocation('workspace_read_lines', {'path': 'example.py'}),
                                    handlers=retained_workspace[4], context=retained_workspace[5])
    assert current.data['state_updates']['text'] == "row_112: updated\n"


def test_scope_audit_stays_visible_on_projected_read(retained_workspace):
    active = retained_workspace[0]
    updates = {'text': 'body line\n' * 2000, 'path': 'example.py'}
    audited = {**updates, 'scope_audit': {'reason': 'fixture scope'}}
    result = ToolResultEnvelope('audited', 'ok', json.dumps(updates),
        {'tool_type': 'workspace_read_lines', 'state_updates': audited}, executed=True)
    call = capture(active, ToolInvocation('workspace_read_lines', id='audited'), result)
    view = decode(model_tool_content(result, call, active))
    assert view['data']['state_updates']['scope_audit'] == audited['scope_audit']
    assert view['evidence_view']['field_ranges']['text']['next_read']['field'] == 'text'
