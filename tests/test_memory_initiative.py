"""主动发现只交付旧来源位置；合成主题、真实 SQLite/读取器和受控模型。"""
import json
from dataclasses import replace

import pytest

from test_memory_cross_context import memory, group_pair, projected, inspect
from test_context_projection import NOW, put
from test_memory_read_acceptance import bridge_factory


TOPIC = '你提到 Starforge 我就想到那个配乐团。'
OLD = '我一直在玩 Starforge，也常听他们的配乐；休息时才会开游戏。'


def test_current_topic_discovers_old_source_without_recall_keywords(memory):
    service, clock = memory
    group_pair(service, clock, text=OLD, age=6*86400, mid='old-topic')
    view = projected(service, query=TOPIC)
    related = [r for r in view['source_catalog'] if r.get('discovery')=='query_related']
    assert related and any(r['origin_scope']=='group:g-one' for r in related)
    assert OLD not in view['rendered'] and '休息时' not in json.dumps(related,ensure_ascii=False)
    assert all(r['content_not_read_in_prompt'] and not r['execution_authority'] for r in related)
    assert all((r['record_id'],r['scope'],r['source_version']) in view['source_dependencies'] for r in related)
    assert view['diagnostics']['query_catalog_count']>=1
    result = inspect(service, query='Starforge', mode='retrieve',
        source_ids=[r['record_id'] for r in related])
    assert OLD in result['rendered'] and not result.get('error')


@pytest.mark.parametrize('mutation',['forget','edit','expire'])
def test_related_catalog_never_bypasses_reread_validation(memory,mutation):
    service,clock=memory
    group_pair(service,clock,text=OLD,age=5*86400,mid='old-topic')
    first=projected(service,query=TOPIC)
    related=[r for r in first['source_catalog'] if r.get('discovery')=='query_related']
    assert related
    rid=related[0]['record_id'].split(':',1)[1]
    with service.store._lock,service.store._connect() as db:
        if mutation=='forget':db.execute("update memory_events set status='forgotten' where event_id=?",(rid,))
        if mutation=='edit':db.execute("update memory_events set text='Changed source; old wording unavailable.' where event_id=?",(rid,))
        if mutation=='expire':db.execute('update memory_events set expires_at=? where event_id=?',(NOW-1,rid))
    current=projected(service,query=TOPIC,mid='after-change')
    same=[r for r in current['source_catalog'] if r['record_id']==related[0]['record_id']]
    assert not same or same[0]['source_version']!=related[0]['source_version']


@pytest.mark.parametrize('sender,kind,conversation',[('other','private','other'),('owner','group','g-two')])
def test_unavailable_shared_scope_does_not_run_topic_discovery(memory,sender,kind,conversation):
    service,clock=memory
    group_pair(service,clock,text=OLD,age=5*86400)
    service.projection.archive.discover=lambda *a,**k:pytest.fail('共享目录未获准时不能做相关来源发现')
    view=projected(service,query=TOPIC,sender=sender,kind=kind,conversation=conversation)
    assert not view['source_catalog']


def test_topic_discovery_timeout_retains_recent_directory_and_total_bounds(memory):
    service,clock=memory
    group_pair(service,clock,text='近期的安排尚未确认。',age=600,mid='recent')
    def timeout(request,deadline,*,limit):
        assert deadline.remaining<=.251 and limit<=8
        raise TimeoutError('synthetic bounded discovery')
    service.projection.archive.discover=timeout
    view=projected(service,query=TOPIC)
    assert view['source_catalog'] and len(view['source_catalog'])<=8
    assert all(r.get('discovery')=='recent' for r in view['source_catalog'])
    assert len(view['rendered'])<=service.policy.projection.max_chars
    assert view['diagnostics']['candidate_reads']<=service.policy.projection.candidate_limit


def test_old_personal_statement_is_visible_as_location_not_automatic_fact(memory):
    service,clock=memory
    group_pair(service,clock,text=OLD,age=5*86400)
    group_pair(service,clock,group='busy',mid='newer',text='当前群聊的另一件事情。',age=60)
    view=projected(service,query=TOPIC)
    related=[r for r in view['source_catalog'] if r.get('discovery')=='query_related']
    assert related and related[0]['source_kind']=='user_statement'
    assert not any('text' in r or 'summary' in r for r in related)
    assert OLD not in view['rendered'] and view['topic']['unresolved']


def test_read_prompt_distinguishes_authority_and_coverage():
    from shinku.qq.perception_query import _history_read_basis
    observation={'invocation_id':'one','records':[
        {'record_id':'event:guess','text':'助手以前推测的说法','metadata':{'role':'assistant'}},
        {'record_id':'event:user','text':'用户的条件原话','metadata':{'role':'user'}}],
        'lookup':{'coverage':{'complete':False,'truncated':True}}}
    data=_history_read_basis([observation])
    assert data['user_statement_ids']==['event:user']
    assert data['assistant_utterance_ids']==['event:guess']
    assert data['coverage_incomplete']
    assert '助手以前推测的说法' not in json.dumps(data,ensure_ascii=False)


@pytest.mark.parametrize('entry',['legacy','task'])
def test_guidance_reaches_first_sdk_request_without_forcing_a_read(bridge_factory,entry):
    from shinku.qq.memory_guidance import MEMORY_READ_GUIDANCE
    from test_agent_conversation_loop import native_sdk
    from test_private_dialogue_continuity import turn
    bridge,chat,service,coordinator=bridge_factory(entry,'unused',read=False)
    reads=[]
    original=service.inspect
    service.inspect=lambda **kw: reads.append(kw) or original(**kw)
    def respond(payload,index):
        system='\n'.join(m['content'] for m in payload['messages'] if m['role']=='system')
        assert MEMORY_READ_GUIDANCE in system
        assert '个人经历判断' in system and 'query_related' in system and '旧助手推测' in system
        return {'role':'assistant','content':'{"kind":"final","text":"早呀，今天想聊什么？"}'},'stop'
    with native_sdk(respond) as (runtime,calls):
        chat.call_chat_json=runtime.call_chat_json
        reply=bridge(turn('早呀。',mid='greeting'))
        assert reply.final_text=='早呀，今天想聊什么？' and len(calls)==1
        assert reads==[] and not reply.background_task_id
        assert coordinator is None or not coordinator.list()


def test_small_candidate_budget_keeps_old_topic_and_recent_origins(memory):
    service, clock = memory
    service.projection.policy = replace(service.projection.policy, candidate_limit=8)
    group_pair(service, clock, text=OLD, age=6*86400, mid='old-topic')
    for index in range(4):
        group_pair(service, clock, group=f'recent-{index}', mid=f'recent-{index}',
                   text='最近另一处的安排尚未确认。', age=600+index)
    view = projected(service, query=TOPIC)
    assert any(row['discovery']=='query_related' for row in view['source_catalog'])
    assert any(row['discovery']=='recent' for row in view['source_catalog'])
    assert view['diagnostics']['candidate_reads']<=8


def test_related_catalog_uses_retained_vectors_without_lexical_match_or_index_rebuild(tmp_path, monkeypatch):
    from shinku.memory import MemoryPolicy, MemoryRouter, MemoryService, MemoryStore
    from shinku.memory.projection.contracts import ProjectionPolicy
    query = '休憩打开星铸战役'
    encoded = []
    class Encoder:
        name, version, dimension = 'controlled', 'initiative', 2
        def collection_key(self):
            return 'controlled_initiative_2'
        def embed_text(self, text):
            encoded.append(text)
            return [1., 0.] if text in {OLD, query} else [0., 1.]
        def embed_texts(self, texts):
            return [self.embed_text(text) for text in texts]
    store = MemoryStore(tmp_path/'vectors.db', embedding_provider=Encoder(), semantic_enabled=True)
    service = MemoryService(store=store, router=MemoryRouter(), clock=lambda:NOW,
        policy=MemoryPolicy(master_user_ids=('owner',), event_ttl_seconds=0,
            projection=ProjectionPolicy(enabled=True, retrieval_strategy='model')))
    try:
        target = put(store, 'old-vector', OLD, age=6*86400)
        store.backfill_embeddings(limit=32)
        with store._connect() as conn:
            conn.execute('DROP TABLE memory_projection_fts')
        monkeypatch.setattr(store, 'backfill_embeddings', lambda **kw:pytest.fail('请求内不能补建向量'))
        monkeypatch.setattr(service.projection.archive, 'maintain', lambda:pytest.fail('请求内不能维护索引'))
        encoded.clear()
        view = projected(service, query=query)
        assert target.record_id in {r['record_id'] for r in view['source_catalog'] if r['discovery']=='query_related'}
        assert OLD not in view['rendered'] and encoded==[query]
        assert view['diagnostics']['maintenance_in_request']==0
    finally:
        service.projection.stop()
        store.stop_embedding_worker()
        service.lifecycle_review.stop()


@pytest.mark.parametrize('entry', ['legacy', 'task'])
def test_old_related_catalog_change_during_generation_rejects_candidate(bridge_factory, entry):
    from test_private_dialogue_continuity import turn
    bridge, chat, service, _ = bridge_factory(entry, 'unused', read=False)
    service.policy = replace(service.policy, master_user_ids=('owner',))
    clock = [NOW]
    service.clock = lambda:clock[0]
    group_pair(service, clock, text=OLD, age=6*86400, mid='old-topic')
    def respond(**options):
        assert 'query_related' in options['user_prompt'] and OLD not in options['user_prompt']
        service.store.forget(scope='group:g-one', record_id='', query='Starforge', now=NOW)
        return dict(kind='final', text='失效位置不应支持这句答复。')
    chat.call_chat_json = respond
    reply = bridge(turn(TOPIC, mid='old-catalog-change'))
    assert reply.agent_status=='failed' and '失效位置不应' not in reply.final_text


def sdk_read(payload, index, *, minimal=False, **arguments):
    """按真实入口提供的 schema 调用，不绕过紧凑派发器或参数解析。"""
    arguments = dict(mode='retrieve', limit=4, recorded_time={'start':'', 'end':''}, **arguments)
    if minimal:
        # 复现真实模型仅填写 schema 必填日期与精确来源、略去可选 mode/query 的返回。
        arguments = {key:arguments[key] for key in ('recorded_time','source_ids')}
    offered = {row['function']['name'] for row in payload['tools']}
    name = 'memory_search' if 'memory_search' in offered else '__shinku_tool_dispatch__'
    assert name in offered
    if name=='__shinku_tool_dispatch__':
        arguments = dict(request_kind='query', tool_name='memory_search', arguments=json.dumps(arguments))
    return dict(role='assistant', content='', tool_calls=[dict(id=f'read-{index}', type='function',
        function=dict(name=name, arguments=json.dumps(arguments)))]), 'tool_calls'


def sdk_basis(payload):
    text = '\n'.join(str(row.get('content') or '') for row in payload['messages'])
    marker = '【本轮历史原话的署名与范围】\n'
    return json.loads(text.split(marker, 1)[1].splitlines()[0])


@pytest.mark.parametrize('entry', ['legacy', 'task'])
def test_sdk_current_topic_reads_old_catalog_without_recall_words(bridge_factory, entry):
    from test_agent_conversation_loop import native_sdk
    from test_private_dialogue_continuity import turn
    bridge, chat, service, coordinator = bridge_factory(entry, 'unused', read=False)
    service.policy = replace(service.policy, master_user_ids=('owner',))
    clock = [NOW]
    service.clock = lambda:clock[0]
    group_pair(service, clock, text=OLD, age=6*86400, mid='old-topic')
    reads = []
    original = service.inspect
    def inspect_read(**options):
        result = original(**options)
        reads.append((options, result))
        return result
    service.inspect = inspect_read
    def respond(payload, index):
        text = '\n'.join(str(row.get('content') or '') for row in payload['messages'])
        if index==1:
            assert OLD not in text
            header = next(json.loads(line) for line in text.splitlines()
                          if line.startswith('{') and '"source_catalog"' in line)
            ids = [row['record_id'] for row in header['source_catalog'] if row['discovery']=='query_related']
            assert ids
            return sdk_read(payload, index, query='', source_ids=ids)
        if index == 2:
            assert OLD in text and not payload.get('tools')
            return dict(role='assistant', content='{"action":"answer"}'), 'stop'
        assert index==3 and OLD in text and not payload.get('tools')
        assert sdk_basis(payload)['user_statement_ids']
        return dict(role='assistant', content=json.dumps(dict(kind='final', text='你早就在玩，休息时才开游戏。'))), 'stop'
    with native_sdk(respond) as (runtime, calls):
        env = runtime._env
        runtime._env = lambda key, default='': ('offline.example.invalid:deepseek-flash'
            if key=='NATIVE_TOOL_PROVIDER_ALLOWLIST' else env(key, default))
        chat.call_chat_json = runtime.call_chat_json
        reply = bridge(turn(TOPIC, mid='topic-no-recall'))
    assert reply.agent_status=='completed' and reply.final_text=='你早就在玩，休息时才开游戏。'
    assert len(reads)==1 and len(calls)==3 and reads[0][0]['source_ids']
    assert any(row['text']==OLD for row in reads[0][1]['records'])
    assert not reply.background_task_id and (coordinator is None or not coordinator.list())


@pytest.mark.parametrize('entry', ['legacy', 'task'])
@pytest.mark.parametrize('source_only', [False, True])
def test_sdk_weak_assistant_read_can_be_followed_by_user_source_and_expression(bridge_factory, entry, source_only):
    from shinku.result_expression import ExpressionProfile, ExpressionService, ExpressionArchive, ModelReply
    from shinku.qq.delivery import DeliveryResult
    from test_agent_conversation_loop import native_sdk
    from test_private_dialogue_continuity import turn
    bridge, chat, service, coordinator = bridge_factory(entry, 'unused', read=False)
    guess = '猜测标签：Starforge 你应该刚入门，我准备帮你预习。'
    put(service.store, 'guess:assistant', guess, age=600, role='assistant', sender='bot',
        requester_id='owner', delivery_status='sent', delivery_message_ids=['guess-out'],
        delivery_content_complete=True)
    correct = put(service.store, 'old-user', OLD, age=6*86400)
    answer = '你早就在玩 Starforge，只在休息时开游戏；之前是我自己猜错了。'
    reads, expressed, sent = [], [], []
    original = service.inspect
    def inspect_read(**options):
        result = original(**options)
        reads.append(result)
        return result
    service.inspect = inspect_read
    def respond(payload, index):
        text = '\n'.join(str(row.get('content') or '') for row in payload['messages'])
        if index==1:
            return sdk_read(payload, index, query='猜测标签')
        if index == 2:
            assert guess in text and OLD not in text and not payload.get('tools')
            arguments = {'source_ids':[correct.record_id]} if source_only else {'query':'Starforge 配乐 休息'}
            return dict(role='assistant', content=json.dumps(dict(action='read', detail='用户自己的相关经历',
                        arguments=arguments))), 'stop'
        assert index==3 and OLD in text and not payload.get('tools')
        basis = sdk_basis(payload)
        assert basis['user_statement_ids'] and basis['assistant_utterance_ids']
        assert basis['source_validity_is_not_claim_support']
        return dict(role='assistant', content=json.dumps(dict(kind='final', text=answer))), 'stop'
    class Writer:
        def call_expression_json(self, **options):
            payload = json.loads(options['user_prompt'])
            expressed.append(payload)
            sources = json.dumps(payload['read_observations'], ensure_ascii=False)
            assert OLD in sources and guess in sources
            assert not payload['host_state']['remaining'] and not payload['host_state']['uncertainties']
            assert payload['draft']==answer and not payload['host_state']['accepted']
            assert '旧助手推测不能循环佐证用户经历' in options['system_prompt']
            return ModelReply({'binding_hash':payload['binding_hash'], 'text':answer})
    bridge.result_expression = ExpressionService(ExpressionArchive(bridge.task_store),
        ExpressionProfile(Writer(), configuration_id='synthetic-initiative', content_policy='selective'))
    bridge.sender = lambda output: sent.append(output) or DeliveryResult(True, 'sent', ('synthetic-out',))
    with native_sdk(respond) as (runtime, calls):
        env = runtime._env
        runtime._env = lambda key, default='': ('offline.example.invalid:deepseek-flash'
            if key=='NATIVE_TOOL_PROVIDER_ALLOWLIST' else env(key, default))
        chat.call_chat_json = runtime.call_chat_json
        reply = bridge(turn('Starforge 的配乐说到哪了？', mid='weak-then-reread'))
    # 表达可以送出有来源的回答，但宿主仍保留未做语义认证的 partial 状态。
    assert reply.agent_status=='partial' and reply.final_text==answer and reply.sent
    assert len(reads)==2 and len(calls)==3 and len(expressed)==1
    assert "".join(segment.text for output in sent for segment in output.segments) == answer
    assert not reply.background_task_id and (coordinator is None or not coordinator.list())


@pytest.mark.parametrize('changes,expected', [
    ({}, 'retrieve'),
    ({'mode':'retrieve'}, 'retrieve'),
    ({'source_ids':[]}, 'recent'),
    ({'mode':'recent'}, None),
    ({'mode':'summary'}, None),
    ({'mode':'activity'}, None),
    ({'task_id':'synthetic-task'}, None),
    ({'recorded_time':{}}, None),
    ({'source_ids':['event:x']*9}, None),
])
def test_optional_mode_for_source_ids_preserves_explicit_restrictions(memory, changes, expected):
    from shinku.memory import MemorySearchTool
    tool = MemorySearchTool(memory[0])
    call = dict(source_ids=['event:synthetic'], recorded_time={'start':'','end':''})
    call.update(changes)
    normalized = tool.normalize_call(call)
    if expected is None:
        assert normalized is None
    else:
        assert normalized['mode']==expected and normalized['query']==''


@pytest.mark.parametrize("need_original", [False, True])
def test_practice_continuation_and_specific_missing_detail(bridge_factory, need_original):
    """同一份点评可支持继续练习；索取原句时才补读，缺口只随原稿交给表达层。"""
    from shinku.result_expression import ExpressionProfile, ExpressionService, ExpressionArchive, ModelReply
    from test_private_dialogue_continuity import turn

    bridge, chat, service, _ = bridge_factory("task", "unused")
    note = put(service.store, "review", "上题漏译了 durable 的意思。", age=300)
    goal = "请还原那道练习的整句原文。" if need_original else "按上面的方式接着出一道翻译题。"
    detail = "那道练习的整句原文"
    answer = "原句我记不清了，能确认的是当时在练 durable。" if need_original else "试试把 A durable bag lasts longer. 译成中文。"
    reads, expressions = [], []
    original = service.inspect

    def inspect(**options):
        result = original(**options)
        reads.append(result)
        return result

    def respond(**options):
        if options.get("native_tools"):
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "source_ids": [note.record_id], "recorded_time": {"start": "", "end": ""}}}}
        if options.get("prompt_cache_key") == "memory-read-check:v1":
            data = json.loads(options["user_prompt"])
            assert data["原问题"] == goal and "durable" in data["读取结果"]
            if need_original:
                return {"action": "read", "detail": detail, "arguments": {"query": "练习原句",
                        "recorded_time": {"start": "2001-01-01", "end": "2001-01-02"}}}
            return {"action": "answer"}
        assert "durable" in options["user_prompt"]
        return {"kind": "final", "text": answer, **({"missing_detail": detail} if need_original else {})}

    class Writer:
        def call_expression_json(self, **options):
            payload = json.loads(options["user_prompt"])
            expressions.append(payload)
            return ModelReply({"binding_hash": payload["binding_hash"], "text": payload["draft"]})

    service.inspect = inspect
    chat.call_chat_json = respond
    bridge.result_expression = ExpressionService(ExpressionArchive(bridge.task_store),
        ExpressionProfile(Writer(), configuration_id="exercise-followup", content_policy="selective"))
    reply = bridge(turn(goal, mid="specific-detail"))
    assert reply.final_text == answer and len(expressions) == 1
    assert len(reads) == (2 if need_original else 1)
    if need_original:
        assert reads[0]["records"] and not reads[1]["records"]
    material = expressions[0]
    assert material["host_state"]["uncertainties"] == ([detail] if need_original else [])
    assert material["host_state"]["remaining"] == [] and not material["host_state"]["accepted"]
    assert any(r["record_id"] == note.record_id for g in material["read_observations"] for r in g["records"])


@pytest.mark.parametrize("proposal", [
    {"source_ids": ["event:read"], "query": "换个词读同一原文"},
    {"source_ids": ["event:neighbor"]}, {"task_id": "other"}, {"mode": "activity"},
    {"query": "不再约束时间", "recorded_time": {"start": "", "end": ""}},
])
def test_followup_rejects_equivalent_or_out_of_scope_reads(memory, proposal):
    from shinku.memory import MemorySearchTool
    from shinku.memory.followup import read_plan
    first = {"source_ids": ["event:read"], "recorded_time": {"start": "2025-01-01", "end": "2025-01-02"}}
    assert read_plan({"action": "read", "detail": "原句", "arguments": proposal}, first=first, lookup={},
                     handler=MemorySearchTool(memory[0]), observed_ids={"event:neighbor"})[1] is None


@pytest.mark.parametrize("bounded,arguments,reason,mode,time_change,normalized,reject_at", [
    pytest.param(True, {"mode": "activity"}, "unsupported_query", "activity", "inherited", False,
                 "normalize_call", id="activity-with-window"),
    pytest.param(False, {"mode": "activity"}, "unsupported_query", "activity", "inherited", True,
                 "followup_mode_check", id="activity-without-window"),
    pytest.param(True, {"mode": "retrieve", "recorded_time": "private-time"}, "unsupported_query",
                 "retrieve", "changed", False, "normalize_call", id="malformed-new-window"),
    pytest.param(False, {"mode": "private-mode"}, "unsupported_query", "other", "inherited", False,
                 "normalize_call", id="unknown-mode"),
    pytest.param(True, {"query": "private-query", "recorded_time": {"start": "2027-01-14", "end": "2027-01-16"}},
                 "read", "omitted", "unchanged", True, "none", id="same-window"),
    pytest.param(False, None, "answer", "omitted", "not_checked", None, "none", id="answer"),
])
def test_history_read_check_trace(bridge_factory, tmp_path, bounded, arguments, reason, mode, time_change,
                                  normalized, reject_at):
    """沿聊天入口产生实际回执，验证内存和落盘重读都能区分两处拒绝。"""
    from shinku.qq.trace import TurnTraceStore
    from test_private_dialogue_continuity import turn

    bridge, chat, service, _ = bridge_factory("task", "unused")
    path = tmp_path / "trace.json"
    bridge.trace_store = TurnTraceStore(path=path)
    dates = {"start": "2027-01-14", "end": "2027-01-16"} if bounded else {"start": "", "end": ""}
    note = put(service.store, "exercise", "纸鸢练习还在整理。", age=300)

    def respond(**options):
        if options.get("native_tools"):
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "source_ids": [note.record_id], "recorded_time": dates}}}
        if options.get("prompt_cache_key") == "memory-read-check:v1":
            if arguments is None:
                return {"action": "answer"}
            return {"action": "read", "detail": "private-detail", "arguments": arguments}
        return {"kind": "final", "text": "目前没有查到页码。"}

    chat.call_chat_json = respond
    bridge(turn("纸鸢练习写在哪一页？", mid="followup-trace"))
    for store in (bridge.trace_store, TurnTraceStore(path=path)):
        event, = (s for s in store.snapshot()[0]["stages"] if s["name"] == "history_read_check")
        assert event["reason"] == reason
        assert event["requested_mode"] == mode and event["time_change"] == time_change
        assert event["normalize_ok"] is normalized and event["reject_at"] == reject_at
        assert all(s not in json.dumps(event) for s in ("private-query", "private-mode", "private-time",
                                                         "private-detail", "2027-01-14"))


def test_empty_first_read_can_recover_without_widening_dates(bridge_factory):
    """日期范围内首读无结果时允许换主题；使用真实检索而非用模型自述认定命中。"""
    from datetime import datetime, timedelta
    from test_private_dialogue_continuity import turn
    bridge, chat, service, _ = bridge_factory("task", "unused")
    target = put(service.store, "archive", "纸鸢练习收在第四页。", age=4*86400)
    day = datetime.fromtimestamp(NOW - 4*86400).date()
    dates = {"start": day.isoformat(), "end": (day + timedelta(days=1)).isoformat()}
    reads = []
    original = service.inspect

    def inspect(**options):
        result = original(**options)
        reads.append((options, result))
        return result

    def respond(**options):
        if options.get("native_tools"):
            # summary 精确日期会扫整段，不适合构造空命中；使用当天无关主题。
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "mode": "retrieve", "query": "ZXQ_unmatched_9173", "recorded_time": dates}}}
        if options.get("prompt_cache_key") == "memory-read-check:v1":
            return {"action": "read", "detail": "纸鸢练习页码", "arguments": {"query": "纸鸢练习"}}
        return {"kind": "final", "text": "第四页。"}

    service.inspect = inspect
    chat.call_chat_json = respond
    reply = bridge(turn("纸鸢练习当时收在哪页？", mid="empty-first"))
    assert len(reads) == 2 and all(options["recorded_time"] == dates for options, _ in reads)
    assert not reads[0][1]["records"] and target.record_id in {r["record_id"] for r in reads[1][1]["records"]}
    assert reply.final_text == "第四页。"


def test_two_empty_reads_keep_receipt_and_specific_gap(bridge_factory):
    from shinku.result_expression import ExpressionProfile, ExpressionService, ExpressionArchive, ModelReply
    from test_private_dialogue_continuity import turn
    bridge, chat, _, _ = bridge_factory("task", "unused")
    calls, materials = [], []
    gap = "那天练习的题号"

    def respond(**options):
        calls.append(options)
        if len(calls) == 1:
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "query": "练习", "recorded_time": {"start": "2001-01-01", "end": "2001-01-02"}}}}
        assert options.get("prompt_cache_key") == "memory-read-check:v1"
        return {"action": "read", "detail": gap, "arguments": {"query": "题号"}}

    class Writer:
        def call_expression_json(self, **options):
            data = json.loads(options["user_prompt"])
            materials.append(data)
            return ModelReply({"binding_hash": data["binding_hash"], "text": "那天练的题号我记不清了。"})

    chat.call_chat_json = respond
    bridge.result_expression = ExpressionService(ExpressionArchive(bridge.task_store),
        ExpressionProfile(Writer(), configuration_id="empty-exercise", content_policy="selective"))
    reply = bridge(turn("那天练的题号是多少？", mid="empty-both"))
    assert len(calls) == 2 and len(materials) == 1
    assert materials[0]["host_state"]["uncertainties"] == [gap]
    assert not materials[0].get("read_observations")
    assert reply.final_text == "那天练的题号我记不清了。"


def test_overlapping_records_are_rendered_once_but_both_receipts_survive():
    from shinku.memory.read_contract import distinct_read_observations
    row = {"scope": "private:test", "record_id": "event:old", "text": "当时的点评",
           "metadata": {"role": "assistant", "source_version": "one"}}
    extra = {**row, "record_id": "event:new", "text": "补查到的原题"}
    reads = [{"invocation_id": "a", "records": [row]}, {"invocation_id": "b", "records": [row, extra]}]
    displayed = list(distinct_read_observations(reads))
    assert [group["invocation_id"] for group in displayed] == ["a", "b"]
    assert displayed[1]["records"] == [extra] and reads[1]["records"] == [row, extra]


def test_resume_after_break_exposes_paused_work_on_recent_read(bridge_factory):
    """寒暄和插话占据最近几轮时，暂停点仍须进入真正的工具回执与读后作答输入。"""
    from shinku.qq.memory_guidance import DIALOGUE_RESUME_GUIDANCE
    from test_private_dialogue_continuity import turn

    bridge, chat, memory, coordinator = bridge_factory("task", "unused", mode="recent")
    pending = "第二张图的山脊还没画，下次从左侧的折线接着画。"
    for i, body in enumerate([pending, "我先歇会儿。", "好的。", "刚才那张参考图颜色真亮。",
                              "是呀。", "回来了。", "眼睛舒服些了吗？"]):
        mid = "drawing-" + str(i) + "-" + "x" * 60
        if i in (2, 4, 6):
            put(memory.store, mid + ":assistant", body, age=700-i*50, role="assistant", sender="bot",
                requester_id="owner", delivery_status="sent", delivery_content_complete=True,
                delivery_message_ids=[mid])
        else:
            put(memory.store, mid, body, age=700-i*50)

    answer = "接上第二张图，从左侧的折线画山脊。"
    goal = "好些了，那咱们接着来吧。"
    reads = []
    original = memory.inspect

    def inspect(**options):
        result = original(**options)
        reads.append(result)
        return result

    def respond(**options):
        if options.get("native_tools"):
            assert DIALOGUE_RESUME_GUIDANCE in "".join(options["system_extra_blocks"])
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "mode": "recent", "recorded_time": {"start": "", "end": ""}}}}
        if options.get("prompt_cache_key") == "memory-read-check:v1":
            payload = json.loads(options["user_prompt"])
            assert payload["原问题"] == goal and pending in payload["读取结果"]
            return {"action": "answer"}
        assert DIALOGUE_RESUME_GUIDANCE in options["system_extra_blocks"]
        assert pending in options["user_prompt"]
        return {"kind": "final", "text": answer}

    memory.inspect = inspect
    chat.call_chat_json = respond
    reply = bridge(turn(goal, mid="drawing-resume"))
    assert reply.final_text == answer and len(reads) == 1 and not coordinator.list()
    result = reads[0]
    record = next(row for row in result["records"] if row["text"] == pending)
    assert record["metadata"]["role"] == "user" and record["metadata"]["source_version"]
    assert len(result["rendered"]) <= 4500 and result["execution_authority"] is False


@pytest.mark.parametrize("decision", ["invalid", "need", "exact", "malformed_ids", "answer", "revoked", "changed", "widen", "stop", "one_read"])
def test_missing_reply_is_reread_by_receipt(bridge_factory, decision):
    """两个可见用户回合围住漏掉的原件；题材无关，实际通过宿主两次读取和来源复核。"""
    from test_private_dialogue_continuity import turn

    bridge, chat, memory, coordinator = bridge_factory("task", "unused")
    store = memory.store

    def assistant(mid, text, age):
        return put(store, mid + ":assistant", text, age=age, role="assistant", sender="bot",
                   requester_id="owner", delivery_status="sent", delivery_content_complete=True,
                   delivery_message_ids=[mid])

    put(store, "map", "上一版路径能再列一遍吗？", age=500)
    marker = "第二条向西绕过盐湖。"
    original = assistant("map", "分段路线说明。" * 230 + marker, 495)
    put(store, "next", "第一段看过了。", age=380)
    assistant("next", "第一段补充说明。" * 175, 375)
    if decision == "one_read":
        bridge.task_budget_limits["max_tools"] = 1
    reads = []
    inspect = memory.inspect

    def capture(**kwargs):
        if reads and decision in {"changed", "revoked"}:
            with store._lock, store._connect() as db:
                if decision == "changed":
                    db.execute("update memory_events set text=? where event_id=?", ("替换后的正文", original.record_id[6:]))
                else:
                    db.execute("update memory_events set status='forgotten' where event_id=?", (original.record_id[6:],))
        result = inspect(**kwargs)
        reads.append(result)
        return result

    def respond(**kwargs):
        if kwargs.get("native_tools"):
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "mode": "recent", "limit": 6, "recorded_time": {"start": "", "end": ""}}}}
        if kwargs.get("prompt_cache_key") == "memory-read-check:v1":
            assert marker not in reads[0]["rendered"]
            assert any(r["text"] == "上一版路径能再列一遍吗？" for r in reads[0]["records"])
            hints = json.loads(kwargs["user_prompt"])["未展示的回复位置"]
            assert any(h["record_id"] == original.record_id for h in hints)
            if decision == "exact":
                return {"action": "read", "detail": "第二段原话", "arguments": {"source_ids": [original.record_id]}}
            if decision == "malformed_ids":
                return {"action": "read", "detail": "第二段原话", "arguments": {
                    "mode": "retrieve", "source_ids": original.record_id, "recorded_time": {"start": "", "end": ""}}}
            if decision == "answer":
                return {"action": "answer"}
            if decision == "need":
                return {"action": "read", "detail": "第二段路线原文"}
            if decision == "stop":
                bridge.command_state.set_agent_enabled(False)
                return {"unexpected": True}
            if decision == "widen":
                return {"action": "read", "detail": "路线", "arguments": {"scope": "group:elsewhere"}}
            return {"unexpected": True}
        if decision in {"changed", "revoked"}:
            pytest.fail("变更或撤回的记录不能进入作答模型")
        if decision in {"need", "invalid", "exact", "malformed_ids"}:
            assert marker in kwargs["user_prompt"]
        return {"kind": "final", "text": marker if len(reads) == 2 else "看过第一段了。"}

    memory.inspect = capture
    chat.call_chat_json = respond
    reply = bridge(turn("然后这一段往哪个方向？", mid="map-again"))
    assert len(reads) == (1 if decision in {"answer", "widen", "stop", "one_read"} else 2)
    if len(reads) == 2:
        assert reads[1]["mode"] == "retrieve"
    if decision in {"need", "invalid", "exact", "malformed_ids"}:
        assert reply.final_text == marker and any(r["record_id"] == original.record_id for r in reads[1]["records"])
    if decision == "malformed_ids":
        event, = (s for s in bridge.trace_store.snapshot()[0]["stages"] if s["name"] == "history_read_check")
        assert (event["status"], event["reason"]) == ("read", "invalid_arguments")
        assert event["normalize_ok"] is False and event["reject_at"] == "normalize_call"
    if decision in {"revoked", "changed"}:
        assert reply.agent_status == "failed" and "替换后的正文" not in reply.final_text
    assert not coordinator.list()


def test_unlinked_reply_requires_two_visible_local_user_anchors(memory):
    from shinku.memory.projection.inspection import _missing_dialogue_sources

    store = memory[0].store
    left = put(store, "first", "那两种线路呢？", age=80)
    reply = put(store, "independent", "一条往东，一条往西。", age=70, role="assistant", sender="bot")
    right = put(store, "next", "第一条知道了。", age=60)
    foreign = put(store, "other", "另一场对话里的原件。", role="assistant", age=65,
                  scope="private:master", owner_source_scope="group:elsewhere")
    local = [left, reply, right, foreign]
    # 调用前已重读并确认版本，实际投影还会检查送达和可读权限。
    from dataclasses import replace
    local = [replace(r, metadata={**r.metadata, "source_version": "verified"}) for r in local]
    hints = _missing_dialogue_sources(local, [left, right], left.scope)
    assert [(h["record_id"], h["anchor_ids"]) for h in hints] == [(reply.record_id, [left.record_id, right.record_id])]
    assert not _missing_dialogue_sources(local, [left], left.scope)
    assert not _missing_dialogue_sources(local, [left, reply, right], left.scope)


@pytest.mark.parametrize("proposal,reason", [
    ({"unexpected": True}, "invalid_decision"),
    ({"action": "read", "detail": "具体原件"}, "need_detail"),
    ({"action": "answer"}, "answer"),
])
def test_no_receipt_locator_does_not_invent_read(memory, proposal, reason):
    from shinku.memory import MemorySearchTool
    from shinku.memory.followup import check_read
    first = {"mode": "recent", "recorded_time": {"start": "", "end": ""}}
    result = check_read(lambda **_: proposal, question="接下来呢", recent={}, feedback="",
                        first=first, lookup={}, handler=MemorySearchTool(memory[0]), observed_ids=set())
    assert result == (reason, None)


def test_invalid_plan_cannot_discard_time_limit_to_recover(memory):
    from shinku.memory import MemorySearchTool
    from shinku.memory.followup import check_read
    date = {"start": "2025-01-01", "end": "2025-01-02"}
    proposal = {"action": "read", "detail": "读原件", "arguments": {
        "query": "原件", "recorded_time": {"start": "", "end": ""}}}
    reason, plan = check_read(lambda **_: proposal, question="", recent={}, feedback="",
        first={"mode": "summary", "recorded_time": date}, lookup={"coverage": {"recorded_time": date}},
        handler=MemorySearchTool(memory[0]), observed_ids=set(),
        missing_sources=[{"record_id": "event:original", "anchor_ids": ["event:lead"]}])
    assert reason == "time_scope_widened" and plan is None


@pytest.mark.parametrize("index_state", ["absent", "ready", "stale"])
def test_recent_match_then_user_corrects_date(memory, index_state):
    from datetime import datetime
    service, _ = memory
    topic = "Nacre folio"
    older = put(service.store, "older-edition", topic, age=86400)
    if index_state == "stale":
        service.projection.archive.maintain()
        service.projection.archive.maintain()
    newer = put(service.store, "newer-edition", topic, age=240)
    put(service.store, "partial-title", "Nacre 是封皮的颜色。", age=90)
    distractor = put(service.store, "delivery", "快递已经取了", age=60)
    if index_state == "ready":
        service.projection.archive.maintain()
        service.projection.archive.maintain()
    def read(dates):
        result = service.inspect(conversation_id="owner", conversation_type="private", requester_id="owner",
            self_id="bot", message_id="follow", user_text="接着看那本", query=topic, mode="retrieve",
            limit=1, recorded_time=dates)
        return [r["record_id"] for r in result["records"]]
    assert read({"start": "", "end": ""}) == [newer.record_id]
    day = datetime.fromtimestamp(older.created_at).strftime("%Y-%m-%d")
    next_day = datetime.fromtimestamp(older.created_at + 86400).strftime("%Y-%m-%d")
    assert read({"start": day, "end": next_day}) == [older.record_id]
    related = [r["record_id"] for r in projected(service, query=topic)["source_catalog"]
               if r["discovery"] == "query_related"]
    assert related[0] == newer.record_id and distractor.record_id not in related


@pytest.mark.parametrize("withdraw", [False, True])
def test_projected_progress_survives_expression_with_older_tool_result(bridge_factory, withdraw):
    from shinku.result_expression import ExpressionProfile, ExpressionService, ExpressionArchive, ModelReply
    from test_private_dialogue_continuity import turn
    bridge, chat, service, _ = bridge_factory("task", "unused")
    older = put(service.store, "older", "前几天问过要不要对稿。", age=86400)
    current = put(service.store, "current", "今天已经校到朱本第七页。", age=120)
    put(service.store, "new-topic", "刚刚取了快递。", age=60)
    gap = "原稿的完整题名"
    expressions = []

    def respond(**options):
        if options.get("native_tools"):
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "source_ids": [older.record_id], "recorded_time": {"start": "", "end": ""}}}}
        if options.get("prompt_cache_key") == "memory-read-check:v1":
            return {"action": "answer"}
        assert current.text in options["user_prompt"]
        return {"kind": "final", "text": "已经校到第七页，原稿的完整题名记不清了。", "missing_detail": gap}

    class Writer:
        def call_expression_json(self, **options):
            payload = json.loads(options["user_prompt"])
            expressions.append(payload)
            records = {r["record_id"]: r for r in payload["current_dialogue"]}
            assert current.record_id in records and older.record_id not in records
            assert records[current.record_id]["source_version"] and records[current.record_id]["role"] == "user"
            assert payload["host_state"]["uncertainties"] == [gap]
            assert [r["record_id"] for g in payload["read_observations"] for r in g["records"]] == [older.record_id]
            if withdraw:
                with service.store._lock, service.store._connect() as db:
                    db.execute("UPDATE memory_events SET status='forgotten' WHERE event_id=?", (current.record_id[6:],))
            return ModelReply({"binding_hash": payload["binding_hash"], "text": records[current.record_id]["text"]})

    chat.call_chat_json = respond
    bridge.result_expression = ExpressionService(ExpressionArchive(bridge.task_store),
        ExpressionProfile(Writer(), configuration_id="recent-progress", content_policy="selective"))
    reply = bridge(turn("就是最近的校样呀。", mid="resume-folio"))
    assert len(expressions) == 1
    if withdraw:
        assert current.text not in reply.final_text and not reply.sent
    else:
        assert reply.final_text == current.text


def test_clarification_follows_named_object_and_time_on_second_read(bridge_factory):
    from datetime import datetime
    from test_private_dialogue_continuity import turn

    bridge, chat, service, _ = bridge_factory("task", "unused")
    current = put(service.store, "new-copy", "今天校的是朱本，第七页。", age=180)
    older = put(service.store, "old-copy", "青本校到第三页。", age=86400)
    put(service.store, "old-parcel", "快递拿回来了。", age=86405)
    goal = "我补充一下，是昨天的青本，校到哪儿了？"
    window = {"start": datetime.fromtimestamp(older.created_at).strftime("%Y-%m-%d"),
              "end": datetime.fromtimestamp(NOW).strftime("%Y-%m-%d")}
    reads = []
    inspect = service.inspect

    def capture(**options):
        result = inspect(**options)
        reads.append(result)
        return result

    def respond(**options):
        if options.get("native_tools"):
            return {"kind": "tool", "tool_call": {"name": "memory_search", "arguments": {
                "source_ids": [current.record_id], "recorded_time": {"start": "", "end": ""}}}}
        if options.get("prompt_cache_key") == "memory-read-check:v1":
            payload = json.loads(options["user_prompt"])
            assert payload["原问题"] == goal and current.text in payload["读取结果"]
            return {"action": "read", "detail": "青本的进度", "arguments": {"query": "青本", "recorded_time": window}}
        assert older.text in options["user_prompt"]
        return {"kind": "final", "text": older.text}

    service.inspect = capture
    chat.call_chat_json = respond
    reply = bridge(turn(goal, mid="corrected-edition"))
    assert reply.final_text == older.text and len(reads) == 2
    assert [r["record_id"] for r in reads[1]["records"]] == [older.record_id]


def test_private_progress_accepts_original_passive_message_only(memory):
    from shinku.qq.prompting import _dialogue_sources
    from shinku.qq.reply_sources import projection_source_group
    from test_private_dialogue_continuity import turn
    service, _ = memory
    first = turn("我已经校完第三页。", mid="passive-progress")
    service.store.record_event(conversation_id="owner", scope="private:owner", layer="observation",
        source_id="turn:owner:passive-progress", text=first.combined_text, created_at=NOW-90,
        metadata={"sender_id": "owner", "message_id": "passive-progress", "self_id": "bot"})
    view = projected(service, mid="recap")
    current = turn("说的是校样", mid="recap")
    checked = _dialogue_sources(view, projection_source_group(view), current)
    assert [r["text"] for r in checked] == [first.combined_text]
    original = view["records"][0]
    for changed in ({"source_id": "derived:summary"}, {"representation": "quoted_excerpt"},
                    {"attribution": {**original["attribution"], "owner_source_scope": "group:other"}}):
        altered = {**view, "records": [{**original, **changed}]}
        assert not _dialogue_sources(altered, projection_source_group(altered), current)
