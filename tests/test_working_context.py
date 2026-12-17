"""工作上下文端到端边界：未知容量、最新笔记与可回读工具投影；全部合成输入。"""
import copy
import json

import pytest

from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
from shinku.agent.tool_context import model_tool_content
from shinku.llm.context_compaction import ContextCompactor
from shinku.tools.invocation import ToolResultEnvelope
from test_context_compaction import Summarizer, bundle, payload


def unknown_window(monkeypatch):
    monkeypatch.delenv('SHINKU_LLM_CONTEXT_WINDOW_TOKENS', raising=False)
    monkeypatch.delenv('SHINKU_LLM_MODEL_CONTEXT_WINDOWS_JSON', raising=False)


def test_angelos_unknown_window_has_working_budget_and_compacts(monkeypatch, tmp_path):
    unknown_window(monkeypatch)
    model = Summarizer(); model.chat = bundle()
    view = ReasoningView()
    runtime = AngelosRuntime(model, view, context_awareness=True, compaction_path=tmp_path/'context.sqlite3')
    original = payload(280000)
    try:
        out = runtime.compactor.project(original, bundle(), 2, 'task')
        assert model.calls and out != original
        status = runtime.compactor.status('task')
        assert status['window_tokens'] == 0 and status['remaining_tokens'] is None
        assert status['working_input_limit'] == 96000
        assert status['estimated_tokens'] <= status['working_target_tokens']
        assert status['breakdown']['tools'] > 0 and status['automatic_compaction']
    finally:
        runtime.compactor.db.close(); view.db.close()


def test_legacy_work_notes_keep_the_sent_prefix_without_summary(monkeypatch):
    unknown_window(monkeypatch)
    model = Summarizer(); host = ContextCompactor(model, aware=True)
    old, new = '旧的宿主工作笔记', '最新的宿主工作笔记'
    host.register_work_context('task', old); host.register_work_context('task', new)
    p = payload(40); p['messages'] += [{'role':'user','content':old}, {'role':'user','content':new}]
    original = copy.deepcopy(p)
    try:
        out = host.project(p, bundle(), 2, 'task')
        assert out == original
        assert out['messages'][-1]['content'] == new
        assert p == original and not model.calls
    finally:
        host.db.close()


def test_workspace_result_has_one_lossless_body_and_separate_host_status():
    updates = {'path':'fixture.py','text':'UNIQUE_SOURCE_BODY','start_line':1,'end_line':1,
               'sha256':'a'*64,'read_complete':True,'verified_effects':['read']}
    result = ToolResultEnvelope('read-1', 'ok', json.dumps(updates, ensure_ascii=False),
        {'tool_type':'workspace_read_lines','state_updates':updates}, executed=True)
    original = copy.deepcopy(result)
    rendered = model_tool_content(result, {'name':'workspace_read_lines'})
    assert rendered.count('UNIQUE_SOURCE_BODY') == 1
    assert result == original and 'read_complete' in rendered and 'sha256' in rendered


def working_policy(**changes):
    from shinku.llm.working_context import WorkingContextPolicy
    return WorkingContextPolicy(**{'target_tokens':1500, 'trigger_tokens':2500,
        'max_input_tokens':4000, 'summary_tokens':200, **changes})


def native_group(index, text):
    return [{'role':'assistant','content':'','tool_calls':[{'id':f'read-{index}',
        'type':'function','function':{'name':'fixture_read','arguments':'{}'}}]},
        {'role':'tool','tool_call_id':f'read-{index}','content':text}]


def test_longer_than_summary_target_is_accepted_if_request_fits(monkeypatch, tmp_path):
    from shinku.llm.context_budget import ContextBudgetPolicy, measure_payload
    from test_agent_conversation_loop import native_sdk
    unknown_window(monkeypatch)
    summary = '观察与原文引用。' * 120
    sizing = ContextBudgetPolicy()
    policy = working_policy()
    assert measure_payload({'messages': [{'role': 'user', 'content': summary}]}, sizing)['total'] > policy.summary_tokens
    original = payload(11200)
    tail = native_group(2, '必须保留的合成工具回执')
    original['messages'] += native_group(1, '历史回执') + tail
    with native_sdk(lambda p, i: ({'role': 'assistant', 'content': summary}, 'stop')) as (base, requests):
        host = ContextCompactor(base, tmp_path/'long-summary.sqlite3', aware=True, working_policy=policy)
        try:
            projected = host.project(original, base.chat, 2, 'above-target')
            assert len(requests) == 1
            assert summary in projected['messages'][1]['content']
            assert original['messages'][2] in projected['messages'] and projected['messages'][-2:] == tail
            assert measure_payload(projected, sizing)['total'] < measure_payload(original, sizing)['total']
            assert host.status('above-target')['estimated_tokens'] < policy.max_input_tokens
        finally:
            host.db.close()


@pytest.mark.parametrize('finish', ['fits', 'too_large', 'truncated'])
def test_only_one_tightening_when_reassembled_request_is_over(monkeypatch, tmp_path, finish):
    from shinku.agent.budget import TaskBudget, bind_task_budget
    from shinku.agent.loop_decisions import _planner_failure_report
    from shinku.llm.native_messages import NativeProtocolError
    from test_agent_conversation_loop import native_sdk
    unknown_window(monkeypatch)
    policy = working_policy()
    original = payload(7200)
    original['messages'][2]['content'] += 'p' * 12800
    latest = native_group(2, '保留原回执')
    original['messages'] += native_group(1, '已观察的旧结果') + latest
    long = '观察与原文引用。' * 450
    short = '方向已核对，核验结果见原回执。'

    def respond(request, index):
        if index == 1:
            assert 'history_fragment' in request['messages'][-1]['content']
            return {'role': 'assistant', 'content': long}, 'stop'
        assert index == 2 and '重组后的请求超出可用空间' in request['messages'][0]['content']
        assert json.loads(request['messages'][-1]['content']) == {'prior_summary': long}
        assert not request.get('tools')
        return {'role': 'assistant', 'content': long if finish == 'too_large' else short}, (
            'length' if finish == 'truncated' else 'stop')

    with native_sdk(respond) as (base, requests):
        # 通过宿主计费包装和 SDK 模拟响应，核对两次调用共用同一任务预算。
        from shinku.agent_runtime.execution import _MeteredRuntime
        ledger = TaskBudget(max_requests=4, max_tokens=100000)
        host = ContextCompactor(_MeteredRuntime(base), tmp_path/'tighten.sqlite3', aware=True, working_policy=policy)
        try:
            with bind_task_budget(ledger):
                if finish == 'fits':
                    projected = host.project(original, base.chat, 2, 'tight')
                    assert projected['messages'][1] == original['messages'][2]
                    assert short in projected['messages'][2]['content']
                    assert projected['messages'][-2:] == latest
                else:
                    with pytest.raises(NativeProtocolError, match='context_summary_insufficient') as exc:
                        host.project(original, base.chat, 2, 'tight')
                    detail = exc.value.detail
                    assert detail['protected_tokens'] < detail['input_limit'] == 4000 < detail['input_tokens']
                    report = _planner_failure_report(str(exc.value), exc.value, detail, None)
                    assert '4,000' in report and f"{detail['protected_tokens']:,}" in report and '近期回执' in report
                    with pytest.raises(NativeProtocolError, match='context_summary_previous_failure'):
                        host.project(original, base.chat, 2, 'tight')
            assert len(requests) == ledger.requests == 2
            archived = json.loads(host.db.execute('SELECT payload FROM context_compactions').fetchone()[0])
            assert archived['original_payload'] == original and archived['summary_parts'][0]['summary'] == long
            assert archived['summary_retry']['prior_estimated_tokens'] > policy.max_input_tokens
            if finish == 'truncated':
                assert archived['summary_retry']['failure'] == 'context_summary_failed'
        finally:
            host.db.close()


@pytest.mark.parametrize('strategy,finish,prior,expected', [
    ('prefix_replay', 'stop', False, True),
    ('prefix_replay', 'stop', True, True),
    ('serialized_fragments', 'stop', False, False),
    ('prefix_replay', 'length', False, False),
])
def test_saved_legacy_summary_revalidated_without_sending_original_again(monkeypatch, tmp_path, strategy, finish, prior, expected):
    from shinku.llm.context_compaction import _hash
    from shinku.llm.native_messages import NativeProtocolError
    unknown_window(monkeypatch)
    model = Summarizer(failure=True)
    policy = working_policy()
    path = tmp_path/'historical.sqlite3'
    original = payload(11200)
    if prior:
        original['messages'][1]['content'] = 'x' * 4800
        original['messages'].insert(2, {'role': 'user', 'content': 'y' * 6400})
    current_index = len(original['messages']) - 1
    prefix = original['messages'][1:current_index]
    summary = '已观察的事实和原文定位。' * 120
    identity = _hash(['historical', 'synthetic', prefix, original['messages'][current_index], vars(policy), 'summary_text_v1'])
    record = {'status': 'failed', 'error': 'context_summary_insufficient', 'model': 'synthetic',
        'original_payload': original, 'prefix_hash': _hash(prefix), 'covered_count': len(prefix), 'summary': '',
        'summary_parts': [], 'raw_summary': summary, 'summary_output_format': 'text_v1', 'summary_strategy': strategy,
        'response_status': {'failure': '', 'finish_reason': finish, 'call_failure': {},
            'response_shape': {'body_shape': 'text', 'native_call': 'none'}}}
    seed = ContextCompactor(model, path, aware=True, working_policy=policy)
    if prior:
        # 旧的已验收摘要足以低于整理触发线，仍应复验后来被长度硬挡的结果。
        seed._write('first', 'historical', 'synthetic', {'status': 'completed', 'covered_count': 1,
            'prefix_hash': _hash(prefix[:1]), 'summary': '此前摘要'})
        seed.project(original, bundle(), current_index, 'historical')
        assert seed.status('historical')['working_status'] == 'within_budget'
    seed._write(identity, 'historical', 'synthetic', record)
    seed.db.close()
    host = ContextCompactor(model, path, aware=True, working_policy=policy)
    try:
        if expected:
            projected = host.project(original, bundle(), current_index, 'historical')
            assert summary in projected['messages'][1]['content']
            assert host.project(original, bundle(), current_index, 'historical') == projected
            accepted = [json.loads(row[0]) for row in host.db.execute(
                'SELECT payload FROM context_compactions WHERE id NOT IN (?, ?)', (identity, 'first'))]
            assert len(accepted) == 1 and accepted[0]['revalidated_from'] == identity and accepted[0]['status'] == 'completed'
        else:
            with pytest.raises(NativeProtocolError, match='context_summary_previous_failure'):
                host.project(original, bundle(), current_index, 'historical')
        historical = host.db.execute('SELECT payload FROM context_compactions WHERE id=?', (identity,)).fetchone()
        assert json.loads(historical[0]) == record and not model.calls
    finally:
        host.db.close()


def test_summary_without_reduction_keeps_valid_request_without_repeating(monkeypatch):
    unknown_window(monkeypatch)
    model = Summarizer(summary='a'*11300)
    host = ContextCompactor(model, aware=True, working_policy=working_policy())
    original = payload(11200)
    try:
        assert host.project(original, bundle(), 2, 'no-shrink') == original
        assert host.status('no-shrink')['request_status'] == 'summary_not_reduced'
        assert host.project(original, bundle(), 2, 'no-shrink') == original
        assert len(model.calls) == 1
    finally:
        host.db.close()


def test_fifty_rounds_keep_input_bounded_without_changing_raw_history(monkeypatch, tmp_path, record_property):
    from shinku.llm.context_budget import ContextBudgetPolicy, measure_payload
    from shinku.llm.native_messages import validate_native_messages
    unknown_window(monkeypatch)
    model = Summarizer(); host = ContextCompactor(model, tmp_path/'long.sqlite3', aware=True,
                                                working_policy=working_policy())
    p = payload(20); peaks = []
    try:
        for i in range(50):
            p['messages'] += native_group(i, f'合成观察{i}：' + '资料正文。'*150)
            saved = copy.deepcopy(p)
            out = host.project(p, bundle(), 2, 'long')
            peaks.append(measure_payload(out, ContextBudgetPolicy())['total'])
            assert peaks[-1] <= 4000 and p == saved
            validate_native_messages([m for m in out['messages'] if m['role'] != 'system'])
            assert p['messages'][2] in out['messages']
            count = len(model.calls)
            assert host.project(p, bundle(), 2, 'long') == out
            assert len(model.calls) == count
        assert 1 < len(model.calls) < 25 and peaks[-1] < measure_payload(p, ContextBudgetPolicy())['total']//4
        record_property('rounds', 50); record_property('summary_calls', len(model.calls))
        record_property('max_input_estimate', max(peaks))
    finally:
        host.db.close()


def test_real_sdk_fifty_rounds_meter_summary_and_keep_current_constraints(monkeypatch, tmp_path, record_property):
    from test_structured_output_budget import sdk
    from shinku.llm.context_compaction import is_summary_call
    from shinku.llm.context_budget import ContextBudgetPolicy, measure_payload
    from shinku.agent.budget import TaskBudget, bind_task_budget
    unknown_window(monkeypatch)
    response = lambda p: {'summary':'观察见原引用；原因待验证。下一步继续核对。'} if is_summary_call() else {'reply':'下一步'}
    with sdk(response) as (base, calls):
        view = ReasoningView(); runtime = AngelosRuntime(base, view, context_awareness=True,
            working_context_policy=working_policy(), compaction_path=tmp_path/'sdk.sqlite3')
        budget = TaskBudget(max_requests=90, max_tokens=1_000_000)
        history = []; constraints = '只核对合成资料；保留否定：不要部署。'
        try:
            with bind_task_budget(budget), runtime.bind_task('sdk-long'):
                for i in range(50):
                    history += native_group(i, f'材料引用tm:{i}，' + '已读取的合成原文。'*50)
                    assert runtime.call_chat_json(system_prompt='合成JSON响应', user_prompt=constraints,
                        native_history=history, fallback={}, temperature=0) == {'reply':'下一步'}
            regular = [p for p in calls if not any('只压缩历史' in str(m.get('content','')) for m in p['messages'])]
            assert len(regular) == 50 and 50 < len(calls) < 75
            assert budget.requests == len(calls)
            assert all(any(m.get('content') == constraints for m in p['messages']) for p in regular)
            assert max(measure_payload(p, ContextBudgetPolicy())['total'] for p in regular) <= 4000
            assert len(history) == 100
            record_property('regular_sdk_requests',len(regular));record_property('total_sdk_requests',len(calls))
        finally:
            runtime.compactor.db.close(); view.db.close()


@pytest.mark.parametrize('change', ['other_task','mixed_user','missing_latest'])
def test_projection_removes_only_registered_superseded_notes(monkeypatch, change):
    unknown_window(monkeypatch)
    host = ContextCompactor(Summarizer(), aware=True)
    host.register_work_context('task', 'old'); host.register_work_context('task', 'new')
    p = payload(20); p['messages'] += [{'role':'user','content':'old'}]
    if change != 'missing_latest':p['messages'].append({'role':'user','content':'new'})
    if change == 'mixed_user':p['messages'][-2]['content'] += '\n用户新增要求：不得写入'
    try:
        out = host.project(p, bundle(), 2, 'other' if change == 'other_task' else 'task')
        assert out == p
    finally:host.db.close()


def test_unknown_capacity_calibrates_usage_and_keeps_provider_capacity_unknown(monkeypatch):
    from shinku.llm.context_awareness import capacity
    unknown_window(monkeypatch)
    host = ContextCompactor(Summarizer(), aware=True, working_policy=working_policy())
    p = payload(1000)
    try:
        host.project(p,bundle(),2,'task');raw=host.status('task')['raw_estimated_tokens']
        host.observe_usage('task',{'status':'completed','phase':'planning','usage':{
            'input_tokens':raw*2,'cache_hit_tokens':raw*2,'output_tokens':100}})
        out=capacity(p,bundle(),host.status('task'),working_policy=host.working_policy)
        assert out['estimated_tokens']==raw*2 and out['window_tokens']==0 and out['remaining_tokens'] is None
        assert out['working_input_limit']==4000 and out['provider_input_tokens']==raw*2
    finally:host.db.close()


def test_protected_oversize_does_not_summarize_user_conditions(monkeypatch):
    from shinku.llm.native_messages import NativeProtocolError
    unknown_window(monkeypatch);model=Summarizer()
    host=ContextCompactor(model,aware=True,working_policy=working_policy())
    p=payload(100);p['messages'][2]['content']='保留用户原文'*1000
    original=copy.deepcopy(p)
    try:
        with pytest.raises(NativeProtocolError,match='protected_input_too_large'):host.project(p,bundle(),2,'task')
        assert not model.calls and p==original
    finally:host.db.close()


def test_soft_threshold_alone_does_not_reject_unsummarizable_current_input(monkeypatch):
    unknown_window(monkeypatch);model=Summarizer();host=ContextCompactor(model,aware=True,working_policy=working_policy())
    p=payload(1);del p['messages'][1];p['messages'][1]['content']='current '*1700
    try:
        assert host.project(p,bundle(),1,'task')==p and not model.calls
        assert host.status('task')['request_status']=='no_compressible_history'
    finally:host.db.close()


def test_failed_working_summary_is_not_retried_after_restart(monkeypatch,tmp_path):
    from shinku.llm.native_messages import NativeProtocolError
    unknown_window(monkeypatch);model=Summarizer(failure=True);p=payload(15000);path=tmp_path/'failed.sqlite3'
    for expected in ('summary_failed','previous_failure'):
        host=ContextCompactor(model,path,aware=True,working_policy=working_policy())
        try:
            with pytest.raises(NativeProtocolError,match=expected):host.project(p,bundle(),2,'task')
        finally:host.db.close()
    assert len(model.calls)==1


def test_small_known_window_reserves_space_for_output(monkeypatch):
    from shinku.llm.context_awareness import capacity
    monkeypatch.setenv('SHINKU_LLM_CONTEXT_WINDOW_TOKENS','3000')
    out=capacity(payload(20),bundle(),working_policy=working_policy())
    assert 0 < out['working_input_limit'] < 3000 and out['window_tokens']==3000


@pytest.fixture
def retained_workspace(tmp_path):
    """真实工作区适配器与材料库共用本测试任务，不接生产数据。"""
    from shinku.agent.task_state import AgentTaskStore, new_task
    from shinku.agent_runtime.materials import TaskMaterialStore, MaterialPolicy
    from shinku.agent_runtime.material_session import TaskMaterialSession
    from shinku.agent.request_scope import RequestScope
    from shinku.hosts.tool_host import ToolHost
    from shinku.tools.registry import ToolRegistry
    from shinku.tools.execution import ExecutionPolicy, execute_invocation
    from shinku.tools.invocation import ToolInvocation
    from shinku.tools.workspace import build_workspace_tools
    ledger=AgentTaskStore(tmp_path/'materials.sqlite3')
    task=new_task(task_id='fixture',requester='owner',session='session',request='读取合成文件',message_id='m',contract=None)
    task.update(status='running',execution_attempt=1);task=ledger.save(task)
    allowed=[True]
    material=TaskMaterialStore(ledger,policy=MaterialPolicy(inline_chars=64))
    active=TaskMaterialSession(material,task,still_authorized=lambda:allowed[0])
    active.tool_host(ToolHost(ToolRegistry({})),set(),ExecutionPolicy())
    root=tmp_path/'workspace';root.mkdir();path=root/'example.py'
    path.write_text('SOURCE-BEGIN\n'+'合成代码行。'*1600+'\nSOURCE-END\n')
    tools={t.tool_type:t for t in build_workspace_tools(root,authorize=lambda ctx,write:True)}
    ctx={'agent_request_scope':RequestScope('owner','session','m',(('m','读取合成文件'),)), 'agent_permission_mode':'full'}
    invocation=ToolInvocation('workspace_read_lines',{'path':'example.py'},id='read-workspace')
    _,result=execute_invocation(invocation,handlers=tools,context=ctx)
    assert result.status=='ok'
    call={'id':invocation.id,'name':invocation.name,'status':result.status}
    call['material_reference']=active.capture_tool_output(invocation,result)
    saved=ledger.save(active.task);active.task.clear();active.task.update(saved)
    try:yield active,result,call,path,tools,ctx,allowed
    finally:ledger.close()


def test_actual_workspace_adapter_returns_bounded_preview_and_exact_retrieval(retained_workspace):
    from shinku.llm.context_budget import estimate_text_tokens
    active,result,call,path,tools,ctx,_=retained_workspace
    before=copy.deepcopy(result);text=model_tool_content(result,call,active)
    view=json.loads(text.split('\n\n[host receipt]\n',1)[1])
    assert estimate_text_tokens(text)<=2100 and result==before
    proof=view['evidence_view'];assert proof['observed_state']=='at_call_time' and not proof['provided_complete']
    assert proof['material_reference']['version']==call['material_reference']['version']
    assert active.store.read_receipts(active.task)==[]
    reference=proof['material_reference']['reference'];offset=0;raw=''
    while offset<proof['source_range']['length']:
        page=active.read(reference,offset=offset,length=min(12000,proof['source_range']['length']-offset))
        raw+=page['content'];offset+=page['returned_chars']
    assert json.loads(raw)['state_updates']['text']==path.read_text()
    # 原读取观察仍可回查，但外部修改会使“当前文件未变”的独立核验失败。
    path.write_text('外部更新')
    assert not tools['workspace_read_lines'].agent_verify_result(receipt=result.data['state_updates'],context=ctx)['result_valid']


@pytest.mark.parametrize('boundary',['permission','revoke','read_budget','wrong_reference'])
def test_unrecoverable_preview_keeps_full_body_and_never_reexecutes(retained_workspace,boundary):
    active,result,call,path,_,_,allowed=retained_workspace
    if boundary=='permission':allowed[0]=False
    elif boundary=='revoke':active.store.revoke(call['material_reference']['reference'],task=active.task)
    elif boundary=='wrong_reference':call['material_reference']={**call['material_reference'],'version':'wrong'}
    else:
        with active.store.store._transaction() as db:
            db.execute('UPDATE agent_task_material_limits SET payload=? WHERE task_id=?',
                       (json.dumps({**active.store.limits(active.task),'reads':active.store.policy.max_reads}),'fixture'))
    text=model_tool_content(result,call,active)
    assert 'evidence_view' not in text and 'SOURCE-END' in text
    assert text.count('SOURCE-BEGIN')==1 and path.read_text()==result.data['state_updates']['text']


def test_unknown_window_large_summary_parts_also_fit_input_budget(monkeypatch,tmp_path):
    from test_structured_output_budget import sdk
    from shinku.llm.context_compaction import is_summary_call
    from shinku.llm.context_budget import ContextBudgetPolicy,measure_payload
    unknown_window(monkeypatch)
    with sdk(lambda p:{'summary':'已观察结果见引用；其他待核实。'} if is_summary_call() else {'reply':'继续'}) as (base,calls):
        view=ReasoningView();runtime=AngelosRuntime(base,view,context_awareness=True,
            working_context_policy=working_policy(),compaction_path=tmp_path/'large.sqlite3')
        try:
            with runtime.bind_task('large'):
                result=runtime.call_chat_json(system_prompt='合成JSON',user_prompt='当前要求，不部署',
                    history_turns=[{'role':'user','content':'合成历史。'*2500}],fallback={},temperature=0)
            assert result=={'reply':'继续'} and len(calls)>2
            assert all(measure_payload(p,ContextBudgetPolicy())['total']<=4000 for p in calls)
        finally:runtime.compactor.db.close();view.db.close()


def test_working_target_keeps_multiple_recent_complete_groups(monkeypatch):
    unknown_window(monkeypatch);model=Summarizer()
    host=ContextCompactor(model,aware=True,working_policy=working_policy(
        target_tokens=4200,trigger_tokens=6000,max_input_tokens=8000))
    p=payload(20)
    for i in range(20):p['messages']+=native_group(i,'合成读取。'*100)
    try:
        out=host.project(p,bundle(),2,'task')
        ids=[m['tool_call_id'] for m in out['messages'] if m['role']=='tool']
        assert model.calls and 2 < len(ids) < 20 and ids[-1]=='read-19'
        assert host.status('task')['estimated_tokens']<=4200
    finally:host.db.close()


def test_feedback_and_receipt_type_disagreement_is_not_deduplicated():
    updates={'path':'fixture.py','text':'TYPE_SENSITIVE_BODY','read_complete':1}
    feedback={**updates,'read_complete':True}
    result=ToolResultEnvelope('read-type','ok',json.dumps(feedback),
        {'tool_type':'workspace_read_lines','state_updates':updates},executed=True)
    text=model_tool_content(result,{'name':'workspace_read_lines'})
    assert text.count('TYPE_SENSITIVE_BODY')==2
    assert 'true' in text and '"read_complete": 1' in text


def test_successive_task_summaries_keep_root_prefix_and_later_controls(monkeypatch, tmp_path):
    unknown_window(monkeypatch)
    path = tmp_path / 'stable-prefix.sqlite3'
    model = Summarizer(summary='第一次整理')
    policy = working_policy()
    packet = payload(20)
    root = packet['messages'][2]
    systems = [{'role': 'system', 'content': '合成系统约束'}, packet['messages'][0]]
    packet['messages'][:1] = systems
    first_tail = native_group(2, '保留的第一组' * 600)
    correction = {'role': 'user', 'content': '新增约束：只做离线核验'}
    packet['messages'] += native_group(1, '旧回执' * 600) + [correction, *first_tail]
    host = ContextCompactor(model, path, aware=True, working_policy=policy)
    try:
        host.request('task', '第一次阶段结束')
        first = host.project(packet, bundle(), 3, 'task')['messages']
        assert first[:3] == [*systems, root]
        assert first[3]['content'].endswith('第一次整理')
        assert first[4:] == [correction, *first_tail]
    finally:
        host.db.close()

    host = ContextCompactor(model, path, aware=True, working_policy=policy)
    try:
        assert host.project(packet, bundle(), 3, 'task')['messages'] == first
        model.summary = '第二次整理'
        latest = native_group(3, '最新回执')
        packet['messages'].extend(latest)
        host.request('task', '第二次阶段结束')
        second = host.project(packet, bundle(), 3, 'task')['messages']
        assert len(model.calls) == 2 and second[:3] == first[:3]
        assert second[3]['content'].endswith('第二次整理')
        assert second[4:] == [correction, *latest]
    finally:
        host.db.close()


def test_repeat_compaction_accumulates_from_last_summary_across_restart(monkeypatch, tmp_path):
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)
    path = tmp_path / 'repeat.sqlite3'
    model = Summarizer()
    policy = WorkingContextPolicy()
    original = payload(40_000)
    original['messages'][2]['content'] += '约' * 64_000
    host = ContextCompactor(model, path, aware=True, working_policy=policy)
    try:
        first = host.project(original, bundle(), 2, 'task')
        assert len(model.calls) == 1
        added = native_group(1, '读' * 4_100) + native_group(2, '写' * 4_100)
        original['messages'].extend(added)
        deferred = host.project(original, bundle(), 2, 'task')
        assert deferred['messages'] == first['messages'] + added
        status = host.status('task')
        assert status['request_status'] == 'insufficient_new_history'
        assert 4_100 <= status['new_history_tokens'] < status['minimum_new_history_tokens'] == 8_000
        assert len(model.calls) == 1
    finally:
        host.db.close()

    host = ContextCompactor(model, path, aware=True, working_policy=policy)
    try:
        assert host.project(original, bundle(), 2, 'task') == deferred
        tail = native_group(3, '最后一组回执')
        original['messages'].extend(tail)
        out = host.project(original, bundle(), 2, 'task')
        assert len(model.calls) == 2 and out['messages'][-2:] == tail
        assert host.status('task')['new_history_tokens'] >= 8_000
    finally:
        host.db.close()


@pytest.mark.parametrize('reason', ['explicit', 'working_pressure', 'provider_pressure', 'large_receipt'])
def test_repeat_compaction_distinguishes_small_growth_from_explicit_or_large_receipt(monkeypatch, reason):
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)
    model = Summarizer()
    host = ContextCompactor(model, aware=True, working_policy=WorkingContextPolicy())
    original = payload(48_000)
    original['messages'][2]['content'] += '约' * 64_000
    try:
        first = host.project(original, bundle(), 2, 'task')
        # 供应商路径单独越过真实窗口的九成线，工作上限的九成线仍有余量。
        if reason == 'provider_pressure':
            monkeypatch.setenv('SHINKU_LLM_CONTEXT_WINDOW_TOKENS', '75400')
        text = '读' * {'large_receipt': 13_000, 'explicit': 750}.get(reason, 80)
        tail = native_group(2, '当前回执')
        added = native_group(1, text) + tail
        original['messages'] += added
        if reason == 'provider_pressure':
            from shinku.llm.context_awareness import capacity
            before = capacity({**first, 'messages': first['messages'] + added}, bundle(),
                              working_policy=host.working_policy)
            assert before['projected_tokens'] * 10 >= before['window_tokens'] * 9
            assert (before['estimated_tokens'] + before['next_growth_tokens']) * 10 < before['working_input_limit'] * 9
        if reason == 'explicit':
            host.request('task', '结束调查阶段')
        if reason == 'working_pressure':
            original['messages'].append({'role': 'user', 'content': '新' * 22_000})
        out = host.project(original, bundle(), 2, 'task')
        assert all(row in out['messages'] for row in tail)
        status = host.status('task')
        if reason.endswith('pressure'):
            # 刚过软线、仍有可用空间时，不为小段新增历史更换稳定摘要。
            assert len(model.calls) == 1 and status['compaction_decision'] == 'reuse'
            assert status['compaction_trigger'] != 'input_limit'
        else:
            assert len(model.calls) == 2 and status['compaction_decision'] == 'new_summary'
        if reason == 'explicit':
            row = host.db.execute('SELECT payload FROM context_compactions ORDER BY created DESC LIMIT 1').fetchone()
            assert json.loads(row[0])['request_reason'] == '结束调查阶段'
    finally:
        host.db.close()


@pytest.mark.parametrize('usable', [200_000, 500_000])
def test_line_window_budget_boundaries(usable):
    from shinku.llm.working_context import WorkingContextPolicy
    policy = WorkingContextPolicy()
    threshold = usable * 9 // 10
    for growth, expected in [(99, 'within_budget'), (100, 'compact_before_next_request')]:
        status = policy.assess(used=threshold-100, growth=growth, provider_window=usable+6000,
                               output=5000, margin=1000)
        assert status['working_status'] == expected
        assert (status['working_trigger_tokens'], status['working_target_tokens'],
                status['working_input_limit']) == (threshold, usable*7//10, usable)


def test_switching_model_window_rechecks_full_input_before_dispatch(monkeypatch):
    from shinku.llm.working_context import WorkingContextPolicy
    from shinku.llm.native_messages import NativeProtocolError
    unknown_window(monkeypatch)
    model = Summarizer()
    host = ContextCompactor(model, aware=True, working_policy=WorkingContextPolicy())
    original = payload(40)
    original['messages'][2]['content'] += '新' * 105_000
    large, small = bundle('large'), bundle('small')
    large.client._shinku_model_limits = {'model':'large', 'contextWindow':500_000}
    small.client._shinku_model_limits = {'model':'small', 'contextWindow':80_000}
    try:
        assert host.project(original, large, 2, 'switch') == original
        assert host.status('switch')['working_trigger_tokens'] > 400_000
        assert host.status('switch')['capacity_source'] == 'provider_metadata'
        with pytest.raises(NativeProtocolError, match='context_protected_input_too_large'):
            host.project({**original, 'model':'small'}, small, 2, 'switch')
        assert host.status('switch')['compaction_decision'] == 'blocked'
        assert not model.calls
    finally:
        host.db.close()


def test_usable_limit_allows_urgent_repeat_with_a_small_new_group(monkeypatch):
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)
    model = Summarizer()
    host = ContextCompactor(model, aware=True, working_policy=WorkingContextPolicy())
    original = payload(48_000)
    original['messages'][2]['content'] += '约' * 64_000
    try:
        host.project(original, bundle(), 2, 'urgent')
        original['messages'] += native_group(1, '新' * 250) + native_group(2, '当前回执')
        original['messages'].append({'role':'user','content':'新' * 30_900})
        host.project(original, bundle(), 2, 'urgent')
        status = host.status('urgent')
        assert status['compaction_trigger'] == 'input_limit'
        assert status['minimum_new_history_tokens'] == 1 and len(model.calls) == 2
    finally:
        host.db.close()


def test_summary_retries_separate_physical_requests_from_fragments(monkeypatch):
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)

    class RetryingSummary(Summarizer):
        def call_chat_json(self, **kwargs):
            for outcome in ('started', 'timeout', 'started', 'completed'):
                host.observe_usage('retry', {'phase':'compaction', 'status':outcome})
            return super().call_chat_json(**kwargs)

    model = RetryingSummary()
    host = ContextCompactor(model, aware=True, working_policy=WorkingContextPolicy())
    try:
        host.project(payload(540_000), bundle(), 2, 'retry')
        assert len(model.calls) > 1
        row, = host.db.execute('SELECT payload FROM context_compactions').fetchone()
        saved = json.loads(row)
        assert saved['summary_retry_count'] == len(model.calls)
        assert saved['summary_request_count'] == 2 * len(model.calls)
        assert host.status('retry')['summary_retry_count'] == len(model.calls)
    finally:
        host.db.close()


def test_repeat_estimates_net_space_before_requesting_summary(monkeypatch):
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)
    model = Summarizer()
    host = ContextCompactor(model, aware=True, working_policy=WorkingContextPolicy(summary_tokens=7_000))
    original = payload(40_000)
    original['messages'][2]['content'] += '约' * 64_000
    try:
        host.project(original, bundle(), 2, 'gain')
        original['messages'] += native_group(1, '读' * 8_200) + native_group(2, '最近一组')
        host.project(original, bundle(), 2, 'gain')
        status = host.status('gain')
        assert status['new_history_tokens'] >= status['minimum_new_history_tokens']
        assert status['estimated_reclaim_tokens'] < 7_000 and status['request_status'] == 'insufficient_reclaim'
        assert status['compaction_decision'] == 'reuse' and len(model.calls) == 1
    finally:
        host.db.close()


def test_large_route_uses_native_sdk_without_truncating_prior_receipts(monkeypatch):
    from test_structured_output_budget import sdk
    from shinku.llm.context_budget import ContextBudgetPolicy, measure_payload
    unknown_window(monkeypatch)
    with sdk(lambda p: {'reply':'继续'}) as (base, requests):
        base.chat.client._shinku_model_limits = {'model':base.chat.model, 'contextWindow':500_000}
        view = ReasoningView()
        runtime = AngelosRuntime(base, view, context_awareness=True)
        try:
            with runtime.bind_task('large-native'):
                history = native_group(1, '读' * 67_000)
                for i in (2, 3):
                    runtime.call_chat_json(system_prompt='助手', user_prompt='核对资料', native_history=history, fallback={})
                    history += native_group(i, '写' * 35_000)
            assert len(requests) == 2
            assert measure_payload(requests[1], ContextBudgetPolicy())['total'] > 96_000
            assert requests[1]['messages'][:len(requests[0]['messages'])] == requests[0]['messages']
            assert runtime.compactor.status('large-native')['compaction_decision'] == 'keep'
        finally:
            runtime.compactor.db.close()
            view.db.close()


@pytest.mark.parametrize('used,growth,trigger,limit,expected', [
    (56_720, 7_752, 64_000, 96_000, True),
    (56_720, 7_279, 64_000, 96_000, False),
    (56_720, 7_280, 64_000, 96_000, True),
    (64_000, 7_752, 64_000, 96_000, False),
    (85_000, 7_500, 90_000, 100_000, False),
    (85_000, 15_000, 90_000, 100_000, False),
])
def test_forecast_deferral_respects_effective_line_budget(used, growth, trigger, limit, expected):
    from shinku.llm.working_context import WorkingContextPolicy
    assert WorkingContextPolicy.can_wait_for_growth({
        'estimated_tokens': used, 'working_predicted_tokens': used + growth, 'next_growth_tokens': growth,
        'working_trigger_tokens': trigger, 'working_input_limit': limit}) is expected


@pytest.mark.parametrize('next_step', ['still_crosses', 'growth_subsides', 'explicit'])
def test_forecast_crossing_defers_one_input_then_rechecks(monkeypatch, tmp_path, next_step):
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)
    path = tmp_path/'contexts.sqlite3'
    model = Summarizer()
    host = ContextCompactor(model, path, aware=True, working_policy=WorkingContextPolicy())
    try:
        # 先归档旧背景，再追加足以触发常规重复整理的工具回执。
        src = payload(280_000)
        src['messages'][2]['content'] += '约' * 46_000
        first = host.project(src, bundle(), 2, 'scope')
        assert len(model.calls) == 1
        tail = native_group(1, '读' * 10_000) + native_group(2, '最新一组')
        src['messages'].extend(tail)
        def report_growth(growth):
            state = host.status('scope')
            state['observed_growth_tokens'] = growth
            host._status('scope', state)
        report_growth(9_600)
        deferred = host.project(src, bundle(), 2, 'scope')
        assert deferred['messages'] == first['messages'] + tail
        assert host.status('scope')['request_status'] == 'growth_forecast_deferred'
        assert len(model.calls) == 1
        host.db.close()
        host = ContextCompactor(model, path, aware=True, working_policy=WorkingContextPolicy())
        assert host.project(src, bundle(), 2, 'scope') == deferred
        assert len(model.calls) == 1
        if next_step == 'explicit':
            host.request('scope', '阶段结束')
        else:
            # 用量回执走实际入口：低增长回到线下，高增长持续时交回正常整理流程。
            state = host.status('scope')
            raw = state['raw_estimated_tokens']
            state['provider_input_tokens'] = raw - (1 if next_step == 'growth_subsides' else 9_600)
            host._status('scope', state)
            host.observe_usage('scope', {'status':'completed','phase':'planning','usage':{'input_tokens':raw}})
            src['messages'] += native_group(3, '新回执')
        host.project(src, bundle(), 2, 'scope')
        assert len(model.calls) == (1 if next_step == 'growth_subsides' else 2)
        status = host.status('scope')
        if next_step == 'growth_subsides':
            assert status['working_status'] == 'within_budget' and status['compaction_decision'] == 'reuse'
        else:
            assert status['compaction_decision'] == 'new_summary'
    finally:
        host.db.close()


@pytest.mark.parametrize('mode', ['retry', 'explicit', 'over_limit'])
def test_summary_timeout_reuses_only_fitting_automatic_context(tmp_path, monkeypatch, mode):
    from shinku.llm.native_messages import NativeProtocolError
    from shinku.llm.response_protocol import note_call_failure, note_response
    from shinku.llm.working_context import WorkingContextPolicy
    unknown_window(monkeypatch)
    model = Summarizer()
    host = ContextCompactor(model, tmp_path/'context.db', aware=True, working_policy=WorkingContextPolicy())
    try:
        src = payload(280_000)
        src['messages'][2]['content'] += '约' * 46_000
        first = host.project(src, bundle(), 2, 'task')
        def timeout(**kwargs):
            note_call_failure('service_call', TimeoutError())
            note_response('transport_error')
            return {}
        monkeypatch.setattr(model, 'call_chat_json', timeout)
        tail = native_group(1, '读' * (70_000 if mode == 'over_limit' else 23_000)) + native_group(2, '新回执')
        src['messages'].extend(tail)
        if mode == 'explicit':
            host.request('task', '整理本阶段')
        if mode == 'retry':
            for _ in range(2):
                assert host.project(src, bundle(), 2, 'task')['messages'] == first['messages'] + tail
                assert host.status('task')['request_status'] == 'summary_transport_deferred'
        else:
            with pytest.raises(NativeProtocolError, match='context_summary_failed'):
                host.project(src, bundle(), 2, 'task')
    finally:
        host.db.close()


def test_dialogue_compacts_whole_exchanges_and_reuses_only_matching_prefix(monkeypatch, tmp_path):
    unknown_window(monkeypatch)
    model = Summarizer('已讲声明，仍需讲定义。')
    host = ContextCompactor(model, tmp_path/'dialogue.db', aware=True, working_policy=working_policy())
    p = payload()
    rounds = [{'role': 'user', 'content': f'question-{i} ' + 'z' * 1250 + f' answer-{i}'} for i in range(10)]
    p['messages'][1:] = [*rounds, {'role': 'user', 'content': 'CURRENT_ONLY'}]
    dialogue = ('dialogue:one', len(rounds))
    try:
        out = host.project(p, bundle(), len(rounds) + 1, 'first', dialogue=dialogue)
        assert model.calls and all('CURRENT_ONLY' not in call['user_prompt'] for call in model.calls)
        assert '已讲内容' in model.calls[0]['system_prompt']
        assert model.summary in out['messages'][1]['content']
        kept = out['messages'][2:-1]
        assert 0 < len(kept) < len(rounds) and kept == rounds[-len(kept):]
        assert out['messages'][-1] == p['messages'][-1]
        assert host.status('first')['estimated_tokens'] <= host.working_policy.target_tokens
        calls = len(model.calls)
        later = copy.deepcopy(p)
        later['messages'][-1:] = [{'role': 'user', 'content': '补充问答'}, {'role': 'user', 'content': '最新条件'}]
        again = host.project(later, bundle(), len(rounds) + 2, 'next', dialogue=('dialogue:one', len(rounds) + 1))
        assert again['messages'][:-2] == out['messages'][:-1] and len(model.calls) == calls
        assert again['messages'][-2:] == later['messages'][-2:]
        # 增大容量使新输入无需整理，从投影本身检查跨会话或原文修订后旧摘要不会被采用。
        host.working_policy = working_policy(target_tokens=8000, trigger_tokens=9000, max_input_tokens=10000)
        assert host.project(p, bundle(), 11, 'foreign', dialogue=('dialogue:two', 10)) == p
        changed = copy.deepcopy(p)
        changed['messages'][1]['content'] = '撤回后只剩这条'
        assert host.project(changed, bundle(), 11, 'changed', dialogue=dialogue) == changed
    finally:
        host.db.close()


def test_latest_accepted_summary_after_clock_rollback(monkeypatch):
    """系统时间回拨后也必须复用最后一次完成的前缀，避免相同请求再次调用摘要模型。"""
    from types import SimpleNamespace
    from shinku.llm import context_compaction
    unknown_window(monkeypatch)
    timestamps = iter(range(12345, 0, -1))
    monkeypatch.setattr(context_compaction, 'time', SimpleNamespace(time=lambda: next(timestamps)))
    model = Summarizer()
    host = ContextCompactor(model, aware=True, working_policy=working_policy())
    p = payload(20)
    try:
        for i in range(12):
            p['messages'] += native_group(i, f'合成观察{i}：' + '资料正文。' * 150)
            first = host.project(p, bundle(), 2, 'same-time')
            count = len(model.calls)
            assert host.project(p, bundle(), 2, 'same-time') == first
            assert len(model.calls) == count
        assert count >= 2
    finally:
        host.db.close()
