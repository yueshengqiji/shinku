"""精确观察保留动态任务事实，但稳定正文不重传；实际 HTTP/DOM 成本只用合成记录。"""
import json
import math
import os
from pathlib import Path
import statistics

import pytest

from test_angelos_coding_view import coding
from test_angelos_maint_e_artifact_browser import delivered
from test_angelos_maint_e_browser import wait_pending
from test_angelos_maint_e_paging import node
from test_angelos_maint_i1_http import integration


@pytest.mark.parametrize('conversations,turns', [(10, 20), (100, 100)])
def test_idle_latest_and_pin_keep_original_without_retransmission(coding, request, conversations, turns):
    c, page = coding, coding.page
    cid = c.conversation['id']
    rows = [{'id':f't{i}', 'text':f'提问 {i:03d}', 'reply':'合成原文标记 ' + 'R'*4096,
             'stage':'replied', 'attachments':[], 'created':i+1} for i in range(turns)]
    with c.bench.store.transaction() as db:
        for i in range(conversations):
            c.bench.store.put(db, 'conversation', {
                **c.conversation, 'id':cid if i == 0 else f'cost-conversation-{i}', 'turns':rows})
    c.bench.store.change_turn(cid, 't0', lambda row: row.update(question={'id':'pin-question','text':'页外待答'}))
    def clean_synthetic_question():
        try:c.bench.store.change_turn(cid,'t0',lambda row:row.update(question=None))
        except ValueError as error:
            if str(error) not in {'record_not_found','turn_not_found'}:raise
    request.addfinalizer(clean_synthetic_question)
    # 只隔开性能样本的定时触发；每个样本仍完整执行页面真实 refresh/HTTP/渲染链。
    page.add_init_script('''(()=>{const interval=window.setInterval;
      window.setInterval=(callback,delay,...args)=>delay===2500&&
        String(callback).replace(/\\s/g,'')==='()=>refresh()'?0:interval(callback,delay,...args)})()''')
    page.reload()
    page.locator('#view-chat').click()
    page.locator(f'[data-message="user-t{turns-1}"]').wait_for()
    page.wait_for_function('(id)=>state.history?.details.has(id)', arg=f't{turns-1}')
    page.locator('#history-query').fill(f'提问 {turns-1:03d}')
    page.locator('#history-search button').filter(has_text='搜索').click()
    page.locator('#history-status').filter(has_text='已加载 1 轮').wait_for()
    page.locator('[data-history-target="t0"]').click()
    page.locator('[data-question-answer="pin-question"]').wait_for()
    c.bench.store.change_turn(cid, 't0', lambda row: row.update(question=None))
    page.evaluate('refresh()')
    page.locator('[data-question-answer="pin-question"]').wait_for(state='detached')
    assert page.locator('[data-message="agent-t0"]').count() == 1
    page.locator('#message-input').fill('性能采样期间保留草稿')
    page.locator('#message-input').focus()
    # blur 队列已在用户切换之前完成；测量本轮 GET，不混合草稿 POST 的完整兼容返回。
    page.evaluate('Promise.allSettled([...writes.values()])')
    responses = []
    page.on('response', lambda response: responses.append(response) if response.request.method == 'GET' and '/angelos/api/' in response.url else None)
    samples = []
    for _ in range(5):
        responses.clear()
        sample = page.evaluate('''async()=>{
          const counts={added:0,removed:0,attributes:0,characterData:0,records:0};
          const collect=rows=>{for(const row of rows){counts.records++;counts.added+=row.addedNodes.length;
            counts.removed+=row.removedNodes.length;if(row.type==='attributes')counts.attributes++;
            if(row.type==='characterData')counts.characterData++}};
          const observer=new MutationObserver(collect);
          observer.observe(document.querySelector('#messages'),{subtree:true,childList:true,characterData:true,attributes:true});
          const start=performance.now();await refresh();await new Promise(requestAnimationFrame);
          collect(observer.takeRecords());observer.disconnect();
          return {elapsed_ms:performance.now()-start,dom:counts}
        }''')
        exact, history, other = [], [], []
        for response in responses:
            item={'url':response.url, 'status':response.status, 'bytes':len(response.body())}
            if f'/conversations/{cid}/turns/' in response.url:
                payload=response.json()
                item.update(original=isinstance(payload.get('turn'),dict), unchanged=payload.get('unchanged') is True)
                exact.append(item)
            elif f'/conversations/{cid}/history/changes?' in response.url:
                assert response.json()['items'] == []
                history.append(item)
            else:other.append(item)
        sample.update(exact=exact, history=history, other=other,
                      http_bytes=sum(row['bytes'] for row in [*exact,*history,*other]))
        samples.append(sample)
    elapsed=sorted(row['elapsed_ms'] for row in samples)
    evidence={'conversations':conversations,'turns_per_conversation':turns,'body_chars':4096,
              'samples':samples,'median_ms':statistics.median(elapsed),'p95_ms':elapsed[math.ceil(len(elapsed)*.95)-1],
              'scope':'真实 GET 响应正文与手动 await refresh；DOM 只统计 messages；不测物理I/O或生产性能',
              'real_model_calls':len(c.calls),'tool_calls':c.tool.calls}
    dest=os.environ.get('ANGELOS_UI_EVIDENCE_DIR')
    if dest:
        path=Path(dest);path.mkdir(parents=True,exist_ok=True)
        (path/f'idle-cost-{conversations}-{turns}.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    assert all(len(row['exact']) == 2 and len(row['history']) == 1 for row in samples), evidence
    assert all(not item['original'] and item['unchanged'] for row in samples for item in row['exact']), evidence
    assert all(row['dom']['records'] == 0 for row in samples), evidence
    assert page.locator('[data-message="agent-t0"]').count() == 1
    assert page.locator('#message-input').input_value() == '性能采样期间保留草稿'
    assert not c.calls and c.tool.calls == 0
    # 页外 pin 仍每次向源头核对；原文改变、查询切换和真实删除不能被条件缓存吞掉。
    c.bench.store.change_turn(cid, 't0', lambda row: row.update(reply='页外原文确已改变'))
    page.evaluate('refresh()')
    page.locator('[data-message="agent-t0"]').filter(has_text='页外原文确已改变').wait_for()
    page.locator('#history-clear').click()
    page.locator('#history-status').filter(has_text=f'会话共 {turns} 轮').wait_for()
    page.wait_for_function('()=>state.history.cache.query===""&&!state.history.busy.page')
    page.evaluate('refresh()')
    assert '页外原文确已改变' in page.locator('[data-message="agent-t0"]').inner_text()
    # 用 store 的公开事务写入，连同查询索引一起维护，不直接调用内部低层 DELETE。
    c.bench.store.change('conversation',cid,lambda row:row.update(turns=[turn for turn in row['turns'] if turn['id']!='t0']))
    page.evaluate('refresh()')
    page.locator('[data-message="agent-t0"]').wait_for(state='detached')
    assert page.locator('#message-input').input_value() == '性能采样期间保留草稿'


OBSERVATION = r'''
const observation=(version=2,extra={})=>({task_id:'task:t',view:{version,status:'running'},
 question:null,task_binding:{task_id:'task:t',attempt:1,revision:version},read_error:null,
 presentation:p(version),live_progress:{available:true,text:'progress '+version},...extra});
const unchanged=(version=2,extra={})=>({unchanged:true,epoch:'epoch',revision:10,turn_id:'t',
 observation:observation(version),...extra});
'''


def test_conditional_observation_updates_projection_and_clears_stored_error(tmp_path):
    node(tmp_path, OBSERVATION+r'''
const h=await start(),raw=h.cache.records.get('t').turn;
raw.read_error='old read error';raw.task_binding={revision:1};raw.question={id:'old'};
const reading=display.detail('t',{force:true}),request=calls.shift();
assert(request.path.includes('if_epoch=epoch')&&request.path.includes('if_revision=10'));
request.resolve(unchanged(8));await reading;
const shown=display.find('t');assert.equal(shown.text,'initial');assert.equal(shown.read_error,null);
assert.equal(shown.question,null);assert.equal(shown.task_binding.revision,8);
assert.equal(shown.presentation.revision,8);assert.equal(shown.live_progress.text,'progress 8');
assert.equal(raw.read_error,'old read error'); // 观察不改 A2 原文。
const later=display.detail('t',{force:true});calls.shift().resolve(unchanged(7));await later;
assert.equal(display.find('t').presentation.revision,8);assert.equal(display.find('t').view.version,8);
assert.equal(display.find('t').live_progress.text,'progress 8'); // 旧任务版本不能带回旧尝试进度。
const unavailable=display.detail('t',{force:true});calls.shift().resolve(unchanged(9,{observation:observation(9,{
 presentation:{schema_version:1,available:false,reason:'new read failure'},read_error:'new read failure',
 live_progress:{available:false}})}));await unavailable;
assert.equal(display.find('t').presentation.available,false);assert.equal(display.find('t').read_error,'new read failure');
assert.equal(display.find('t').live_progress.available,false); // 新失败不能被旧成功掩盖。
''')


@pytest.mark.parametrize('bad', ['no_current_base', 'wrong_revision', 'wrong_turn', 'wrong_task', 'missing_field'])
def test_unusable_conditional_response_is_atomic_and_can_request_full(tmp_path,bad):
    node(tmp_path, OBSERVATION+'const bad='+repr(bad)+r''';
const h=await start(),reading=display.detail('t',{force:true}),request=calls.shift(),result=unchanged();
if(bad==='no_current_base')h.cache.records.clear();
if(bad==='wrong_revision')result.revision=11;
if(bad==='wrong_turn')result.turn_id='other';
if(bad==='wrong_task')result.observation.task_id='other';
if(bad==='missing_field')delete result.observation.read_error;
request.resolve(result);assert.equal(await reading,null);assert.equal(h.details.size,0);
assert.equal(h.detailError.reason,'turn_observation_base_missing');
const retry=display.detail('t',{full:true});const full=calls.shift();assert(!full.path.includes('?'));
full.resolve({turn:turn('t','complete retry',3),epoch:'epoch',revision:12});await retry;
assert.equal(h.details.get('t').turn.text,'complete retry');assert.equal(h.detailError,null);
''')


@pytest.mark.parametrize('kind',['selection','query','epoch','newer_row'])
def test_late_conditional_response_cannot_cross_source_binding(tmp_path,kind):
    node(tmp_path, OBSERVATION+'const kind='+repr(kind)+r''';
const h=await start(),reading=display.detail('t',{force:true}),request=calls.shift();
if(kind==='selection')state.selection++;
if(kind==='query')ctx.AngelosHistory.reset(h.cache,{query:'other'});
if(kind==='epoch')h.cache.epoch='new-epoch';
if(kind==='newer_row')ctx.AngelosHistory.applyChanges(h.cache,ctx.AngelosHistory.request(h.cache,'changes'),delta({
 items:[{...row('t',99,20,'new original'),operation:'upsert',changed_revision:20}]}));
request.resolve(unchanged());assert.equal(await reading,null);assert.equal(h.details.size,0);
if(kind==='newer_row')assert.equal(display.find('t').text,'new original');
''')


def test_conditional_request_accepts_legacy_complete_response(tmp_path):
    node(tmp_path, r'''
const h=await start(),reading=display.detail('t',{force:true});
assert(calls[0].path.includes('if_revision=10'));
calls.shift().resolve({turn:turn('t','legacy complete',3),epoch:'epoch',revision:10});await reading;
assert.equal(display.find('t').text,'initial');assert.equal(display.find('t').presentation.revision,3);
''')


def test_preparing_turn_without_task_accepts_explicit_null_identity(tmp_path):
    node(tmp_path, OBSERVATION+r'''
const h=await start(),raw=h.cache.records.get('t').turn;
delete raw.task_id;raw.presentation=null;raw.read_error='old preparation observation';
const reading=display.detail('t',{force:true});calls.shift().resolve(unchanged(2,{observation:observation(2,{
 task_id:null,view:null,task_binding:null,presentation:null,question:{id:'new-question'},live_progress:{text:'preparing'}})}));
await reading;assert.equal(display.find('t').read_error,null);assert.equal(display.find('t').question.id,'new-question');
assert.equal(display.find('t').live_progress.text,'preparing');assert.equal(display.find('t').text,'initial');
''')


def test_conditional_clear_reaches_actual_message_dom(delivered):
    c,page=delivered,delivered.page
    page.wait_for_function('()=>state.history?.details.has("write")&&state.history.detailRequests.size===0')
    c.bench.store.change_turn(c.cid,'write',lambda turn:turn.update(read_error='synthetic_persisted_read_error'))
    pending,hold=[],[True]
    def delay(route):
        if hold[0]:pending.append((route,route.fetch()))
        else:route.continue_()
    page.route('**/turns/write?**',delay)
    page.evaluate('void historyDisplay.reload()')
    wait_pending(page,pending)
    page.locator('#messages').filter(has_text='synthetic_persisted_read_error').wait_for()
    assert pending[0][1].json()['unchanged'] is True
    assert pending[0][1].json()['observation']['read_error'] is None
    hold[0]=False
    for route,response in tuple(pending):route.fulfill(response=response)
    page.wait_for_function('()=>!document.querySelector("#messages").textContent.includes("synthetic_persisted_read_error")')
    page.unroute('**/turns/write?**')
    assert c.bench.store.turn(c.cid,'write')['read_error']=='synthetic_persisted_read_error'
    assert c.tool.calls==1
