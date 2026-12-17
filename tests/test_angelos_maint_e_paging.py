"""E2 请求编排的可控乱序；真实 JS 合并器、唯一状态、精确行版本及 B/F 边界。"""
from pathlib import Path
import subprocess

import pytest

HELPER = r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const ctx={URLSearchParams,crypto:require('node:crypto').webcrypto};ctx.window=ctx;
vm.createContext(ctx);
for(const file of ['history.js','presentation.js','session-state.js','history-controller.js','artifact-view.js'])
 vm.runInContext(fs.readFileSync(process.argv[2]+'/'+file,'utf8'),ctx);
const storage={getItem(k){return this[k]??null},setItem(k,v){this[k]=v}},calls=[];
const api=(path,body)=>new Promise((resolve,reject)=>calls.push({path,body,resolve,reject}));
const store=ctx.AngelosSessionState.create({api,storage,showError:e=>{throw e}}),state=store.state;
const display=ctx.AngelosHistoryController.create({store,api});
const tick=()=>new Promise(r=>setImmediate(r));
const plain=x=>JSON.parse(JSON.stringify(x));
const p=(version,status='running')=>({schema_version:1,available:true,task_id:'task:t',attempt:1,revision:version,status,
 execution:{status},delivery:{status:'not_recorded'},verification:{status:'reply_only'},allowed_actions:[{action:'cancel',allowed:true}]});
const turn=(id='t',text='initial',version=1)=>({id,text,attachments:[],task_id:'task:'+id,presentation:p(version),stage:'finished'});
const row=(id,position,revision,text='initial',version=1)=>({turn_id:id,position,revision,turn:turn(id,text,version)});
const page=(extra={})=>({schema_version:1,conversation_id:'c',epoch:'epoch',revision:10,observed_revision:10,
 upper_position:99,conversation:{id:'c',workspaceId:'w',title:'title',draft:'server'},
 summary:{id:'c',turnCount:100,activeTurnCount:1,activeTurn:{turnId:'off'},waiting:[],latestTurn:null},
 items:[row('t',99,10)],next_cursor:'page2',sync_cursor:'sync10',...extra});
const delta=(extra={})=>({schema_version:1,conversation_id:'c',epoch:'epoch',revision:20,observed_revision:20,
 conversation:{id:'c',workspaceId:'w',title:'new'},summary:{id:'c',turnCount:100,activeTurnCount:0,waiting:[],latestTurn:null},
 items:[],next_cursor:null,sync_cursor:'sync20',...extra});
async function start(){state.selection=1;const opening=display.open('c',1);calls.shift().resolve(page());calls.shift().resolve({attachments:[{id:'a',name:'a.txt'}]});
 const h=await opening;display.install(h,{modelId:'m'});return h;}
'''


def node(tmp_path, body):
    script = tmp_path/'paging.cjs'
    script.write_text(HELPER + '\n(async()=>{\n' + body + '\n})().catch(e=>{console.error(e);process.exitCode=1});')
    result = subprocess.run(['node', '--unhandled-rejections=strict', str(script),
                             str(Path(__file__).resolve().parents[1]/'frontend/angelos')],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr


def test_complete_summary_local_state_and_target_row_fence(tmp_path):
    node(tmp_path, r'''
const h=await start();assert.equal(store.turnCount(),100);assert.equal(store.busy(),true);
state.current.draft='local';state.current.pending=[{id:'a'}];store.prepareMessage(state.current);const key=state.current.request.key;
const pending=display.detail('off',{pin:true,force:true}),request=calls.shift();
// 无关元信息推进不使页外目标失效；它携带服务器自己的行版本。
ctx.AngelosHistory.applyChanges(h.cache,ctx.AngelosHistory.request(h.cache,'changes'),delta());
request.resolve({turn:turn('off','outside'),epoch:'epoch',revision:3});await pending;
assert.equal(display.find('off').text,'outside');assert(!h.cache.records.has('off'));
assert.equal(display.turns().length,2);assert.equal(state.current.turns.length,1);
assert.equal(store.busy(),false);assert.equal(store.turnCount(),100);
assert.equal(state.current.draft,'local');assert.equal(state.current.request.key,key);assert.equal(state.current.pending[0].id,'a');
assert.equal(state.current.modelSettings.modelId,'m');
''')


@pytest.mark.parametrize('kind', ['newer_row', 'epoch', 'selection', 'query'])
def test_late_exact_response_cannot_replace_new_row_or_binding(tmp_path, kind):
    node(tmp_path, "const kind="+repr(kind)+r''';
const h=await start(),pending=display.detail('t',{pin:true,force:true}),request=calls.shift();
if(kind==='newer_row')ctx.AngelosHistory.applyChanges(h.cache,ctx.AngelosHistory.request(h.cache,'changes'),delta({
 items:[{...row('t',99,20,'new body',9),operation:'upsert',changed_revision:20}]}));
if(kind==='selection')state.selection++;
if(kind==='query')ctx.AngelosHistory.reset(h.cache,{query:'other'});
request.resolve({turn:turn('t','late exact',2),epoch:kind==='epoch'?'other':'epoch',revision:10});
assert.equal(await pending,null);assert(!h.details.has('t'));
if(kind==='newer_row')assert.equal(display.find('t').text,'new body');
''')


def test_delta_batches_commit_once_and_late_page_keeps_new_task_projection(tmp_path):
    node(tmp_path, r'''
const h=await start();
let pending=display.detail('t',{force:true});calls.shift().resolve({turn:turn('t','not authority',8),epoch:'epoch',revision:10});await pending;
assert.equal(display.find('t').text,'initial');assert.equal(display.find('t').presentation.revision,8);
const more=display.more(),oldPage=calls.shift();const sync=display.sync(),first=calls.shift();
assert(first.path.includes('since=sync10'));first.resolve(delta({next_cursor:'batch2',sync_cursor:'sync20',
 items:[{...row('x',100,15,'new turn'),operation:'upsert',changed_revision:15}]}));await tick();
assert.equal(h.cache.sync.cursor,'sync10');const second=calls.shift();assert(second.path.includes('cursor=batch2'));
second.resolve(delta());await sync;assert.equal(h.cache.sync.cursor,'sync20');
oldPage.resolve(page({items:[row('older',1,1),row('t',99,10,'old duplicate',1)],next_cursor:null}));await more;
assert.equal(h.cache.sync.cursor,'sync20');assert.equal(display.find('t').presentation.revision,8);
assert.equal(display.find('t').text,'initial');assert.equal(state.current.turns.length,3);
assert(!calls.some(c=>/^\/conversations\/c$/.test(c.path)));
''')


def test_expired_cursor_requires_explicit_reload_without_clearing_draft(tmp_path):
    node(tmp_path, r'''
await start();state.current.draft='keep';state.current.pending=[{id:'local'}];
const pending=display.more(),request=calls.shift();const e=new Error('expired');e.reason='turn_cursor_expired';request.reject(e);await pending;
assert.equal(state.history.cache.status,'reload_required');await display.sync();assert.equal(calls.length,0);
assert.equal(state.current.draft,'keep');assert.equal(state.current.pending[0].id,'local');assert.equal(state.current.turns.length,1);
''')


def test_projection_and_archive_meanings_are_independent(tmp_path):
    node(tmp_path, r'''
const P=ctx.AngelosPresentation,F=ctx.AngelosArtifactView,t=turn();
t.presentation=p(5,'completed');const html=P.facts(t,x=>x,{completed:'验收通过'});
assert(html.includes('执行：已结束'));assert(html.includes('无外部送达记录'));assert(html.includes('答复已接受，整项未核验'));
assert.equal(P.newer(p(8),p(7)).revision,8);
t.presentation={schema_version:1,available:false,reason:'task_state_unavailable'};
assert.equal(P.action(t,'resume').allowed,false);assert(!P.facts(t,x=>x,{}).includes('整项验收通过'));
assert.equal(F.status({reason:'artifact_archive_incomplete'}),'副本保存尚未确认');
assert(F.status({reason:'artifact_archive_queue_full'}).includes('被队列拒绝'));
assert.equal(F.status({reason:'artifact_access_denied',downloadable:false}),'当前无读取资格');
assert.equal(F.status({reason:'artifact_unavailable'}),'原字节当前不可用于补建');
''')


def test_epoch_recreation_clears_old_details_while_same_epoch_query_keeps_pin(tmp_path):
    node(tmp_path, r'''
const h=await start();let pending=display.detail('outside',{pin:true,force:true});
calls.shift().resolve({turn:turn('outside','old epoch text'),epoch:'epoch',revision:4});await pending;
state.current.draft='keep local';state.current.pending=[{id:'owned'}];
let reload=display.reload('query');calls.shift().resolve(page({items:[],next_cursor:null,
 summary:{id:'c',turnCount:100,waiting:[],latestTurn:null}}));await tick();
calls.shift().resolve({turn:turn('outside','same epoch pin'),epoch:'epoch',revision:4});await reload;
assert.equal(display.turns()[0].text,'same epoch pin');assert(h.pins.has('outside'));
reload=display.reload('');calls.shift().resolve(page({epoch:'epoch-new',items:[],next_cursor:null,
 summary:{id:'c',turnCount:0,waiting:[],latestTurn:null}}));await reload;
assert.equal(h.details.size,0);assert.equal(h.pins.size,0);assert.equal(display.turns().length,0);
assert.equal(state.current.historyEpoch,'epoch-new');assert.equal(state.current.draft,'keep local');assert.equal(state.current.pending[0].id,'owned');
''')


def test_exact_404_removes_old_pin_but_query_delete_alone_does_not(tmp_path):
    node(tmp_path, r'''
const h=await start();let pending=display.detail('t',{pin:true,force:true});calls.shift().resolve({turn:turn(),epoch:'epoch',revision:10});await pending;
ctx.AngelosHistory.applyChanges(h.cache,ctx.AngelosHistory.request(h.cache,'changes'),delta({items:[
 {operation:'delete',turn_id:'t',position:99,revision:20,changed_revision:20,turn:null}]}));display.publish(h);
assert.equal(display.turns().length,1);assert(h.pins.has('t'));
pending=display.detail('t',{force:true});const e=new Error('missing');e.reason='turn_not_found';calls.shift().reject(e);await pending;
assert.equal(h.details.has('t'),false);assert.equal(h.pins.has('t'),false);assert.equal(display.find('t'),undefined);
assert.equal(display.turns().length,0);
''')


def test_background_target_outside_last_fifty_keeps_completion_notice(tmp_path):
    node(tmp_path, r'''
vm.runInContext(fs.readFileSync(process.argv[2]+'/sessions.js','utf8'),ctx);
vm.runInContext(fs.readFileSync(process.argv[2]+'/notifications.js','utf8'),ctx);
const nodes=new Map(),$=id=>{if(!nodes.has(id))nodes.set(id,{dataset:{},classList:{toggle(){}},addEventListener(){}});return nodes.get(id)};
const saved={},messages=[];state.agent.historyPaging=true;state.workspaces=[{id:'w',name:'synthetic'}];
state.current={id:'other',draft:'other draft'};
const notices=ctx.AngelosNotifications.create({state,$,api,esc:x=>String(x),time:String,
 readLocal:(key,fallback)=>saved[key]||fallback,saveLocal:(key,value)=>{saved[key]=plain(value)},notify:x=>messages.push(x),safely:f=>f,selectConversation(){}});
const recent=Array.from({length:50},(_,i)=>({id:'recent-'+i,attempt:1,status:'completed',stage:'finished'}));
await notices.observe([{id:'c',title:'background',workspaceId:'w',taskStates:recent,
 activeTurn:{turnId:'old',stage:'executing',presentation:p(1)}}]);
assert.equal(saved['task-notices'].notices.length,0);
const observing=notices.observe([{id:'c',title:'background',workspaceId:'w',taskStates:recent,activeTurn:null}]);
assert.equal(calls[0].path,'/conversations/c/turns/old');
calls.shift().resolve({turn:{id:'old',stage:'finished',presentation:p(2,'completed')},epoch:'epoch',revision:99});await observing;
assert.equal(saved['task-notices'].notices.length,1);assert.equal(saved['task-notices'].notices[0].label,'答复已接受');
assert.equal(state.current.draft,'other draft');assert.equal(messages.length,1);
''')


def test_distinct_control_targets_recheck_submit_lock_after_exact_await(tmp_path):
    node(tmp_path, r'''
await start();const exact=[];
Object.assign(ctx,{state,api,paged:()=>true,historyDisplay:{detail:id=>new Promise(resolve=>exact.push({id,resolve})),sync:async()=>{}},
 updateComposer(){},messageError:x=>x,upsert(){},renderConversation(){},notify(){},saveLocal(){}});
const app=fs.readFileSync(process.argv[2]+'/app.js','utf8');
vm.runInContext(app.slice(app.indexOf('async function controlTurn('),app.indexOf("$('stop-response').addEventListener")),ctx);
const first=ctx.controlTurn({id:'one'},'cancel'),second=ctx.controlTurn({id:'two'},'cancel');
exact[0].resolve({id:'one',stage:'preparing'});await tick();assert.equal(state.actionBusy,true);assert.equal(calls.length,1);
exact[1].resolve({id:'two',stage:'preparing'});await second;assert.equal(calls.length,1);
assert.equal(calls[0].path,'/conversations/c/turns/one/cancel');
calls.shift().resolve({conversation:{id:'c'}});await first;assert.equal(state.actionBusy,false);
''')
