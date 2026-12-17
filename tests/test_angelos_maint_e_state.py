"""E1 显式工厂的请求归属/草稿行为；使用真实 JS 实现和可控制的异步边界。"""
from pathlib import Path
import subprocess


def test_session_state_writes_retry_attachments_and_late_navigation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = tmp_path/'state.cjs'
    script.write_text(r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const storage={getItem(k){return this[k]??null},setItem(k,v){this[k]=v},removeItem(k){delete this[k]}};
const ctx={window:{},localStorage:storage,crypto:require('node:crypto').webcrypto};vm.createContext(ctx);
for(const file of ['session-state.js','sessions.js'])vm.runInContext(fs.readFileSync(process.argv[2]+'/'+file,'utf8'),ctx);
const tick=()=>new Promise(r=>setImmediate(r)),calls=[],errors=[];
let request=(path,body)=>new Promise((resolve,reject)=>calls.push({path,body,resolve,reject}));
const store=ctx.window.AngelosSessionState.create({api:(...a)=>request(...a),showError:e=>errors.push(e),storage}),state=store.state;
const base=id=>({id,workspaceId:'w',title:id,turns:[],draft:'',pending:[],attachments:[]});
(async()=>{
store.adopt(base('a'),[]);state.current.draft='first';store.queueDraft(state.current);
state.current.draft='second';store.queueDraft(state.current);
store.adopt(base('b'),[]);state.current.draft='other';store.queueDraft(state.current);
await tick();assert.equal(calls.length,2);assert.deepEqual(calls.map(c=>c.path),['/conversations/a','/conversations/b']);
assert.equal(calls[0].body.draft,'first');assert.equal(calls[1].body.draft,'other');
calls[0].reject(new Error('offline'));calls[1].resolve({});await tick();assert.equal(calls.length,3);
assert.equal(calls[2].body.draft,'second');calls[2].resolve({});await Promise.allSettled([...store.writes.values()]);assert.equal(errors.length,1);
// 网络失败保留提交身份；重载从原会话草稿恢复 key，正文/附件变更才新建。
state.current.draft='retry text';const payload=store.prepareMessage(state.current),key=state.current.request.key;
assert.equal(store.prepareMessage(state.current).text,payload.text);assert.equal(state.current.request.key,key);
store.adopt(base('a'),[]);store.adopt(base('b'),[]);assert.equal(state.current.request.key,key);
assert.equal(store.attach('a',{id:'late',name:'late.txt'}),false);assert.equal(state.current.pending.length,0);
assert.equal(store.drafts({id:'a'}).pending[0].id,'late');assert.equal(store.attach('b',{id:'here',name:'here.txt'}),true);
store.prepareMessage(state.current);assert.notEqual(state.current.request.key,key);
store.adopt({...base('b'),draft:'server stale'},[]);assert.equal(state.current.draft,'retry text');
// 导航同时跨越详情、目录两个 await；旧结果不得替换后来选中的会话。
const nodes=new Map(),$=id=>{if(!nodes.has(id))nodes.set(id,{dataset:{},close(){},showModal(){},focus(){}});return nodes.get(id)};
const noop=()=>{},shown=[];
const sessions=ctx.AngelosSessions.create({store,$,api:(...a)=>request(...a),renderModelSelectors:noop,
 renderConversation:()=>shown.push(state.current.id),renderSidebar:noop,renderMessages:noop,closeSidebar:noop,
 updateComposer:noop,showError:e=>{throw e},clearError:noop,notify:noop,safely:f=>f,permissions:async()=>{},observeNotices:noop});
const catalog=id=>({models:{available:true,providers:[],conversationId:id,selected:{modelId:id}}});
request=(path,body)=>{
 if(path.includes('/instructions'))return Promise.resolve({instructions:{status:'absent',files:[],issues:[]}});
 return new Promise((resolve,reject)=>calls.push({path,body,resolve,reject}));
};
const first=sessions.selectConversation('a'),firstDetail=calls.at(-1);
const second=sessions.selectConversation('b');calls.at(-1).resolve({conversation:base('b'),attachments:[]});await tick();
assert.equal(calls.at(-1).path,'/models?conversationId=b');calls.at(-1).resolve(catalog('b'));await second;
firstDetail.resolve({conversation:base('a'),attachments:[]});await first;
assert.equal(state.current.id,'b');assert.deepEqual(shown,['b']);
const third=sessions.selectConversation('a');calls.at(-1).resolve({conversation:base('a'),attachments:[]});await tick();const lateCatalog=calls.at(-1);
const fourth=sessions.selectConversation('b');calls.at(-1).resolve({conversation:base('b'),attachments:[]});await tick();calls.at(-1).resolve(catalog('b'));await fourth;
lateCatalog.resolve(catalog('a'));await third;assert.equal(state.current.id,'b');assert.equal(state.model.catalog.conversationId,'b');
// 删除等待本地草稿写队列；墓碑禁止旧导航与 upsert 恢复删除记录。
const deleting=sessions.selectConversation('a'),lateDelete=calls.at(-1);sessions.openConversationDelete('a');
const deletion=$('confirm-conversation-delete').onclick();await tick();assert.equal(calls.at(-1).path,'/conversations/a/delete');
calls.at(-1).resolve({});await deletion;lateDelete.resolve({conversation:base('a'),attachments:[]});await deleting;
store.upsert(base('a'));assert.equal(state.current.id,'b');assert(!state.conversations.some(c=>c.id==='a'));
assert.equal(storage.getItem('angelos:draft:a'),null);assert.equal(state.conversationDeleting,false);
console.log('serialized drafts, stable retry key, late attachments, both navigation awaits, delete tombstone passed');
})().catch(e=>{console.error(e);process.exitCode=1});
''')
    result = subprocess.run(['node', str(script), str(root/'frontend/angelos')], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
