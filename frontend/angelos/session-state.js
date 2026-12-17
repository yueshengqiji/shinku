'use strict';
/* 浏览器会话状态的唯一容器。后端拥有会话/任务事实；这里只拥有选择代际、
   未提交草稿、附件及请求 key。所有消费者注入同一 state，不复制第二份当前会话。
   阅读顺序：create → adopt/upsert → queueDraft/prepareMessage/attach。 */
window.AngelosSessionState={
  create({api,showError,storage=localStorage}){
    const state={token:'',workspaces:[],conversations:[],current:null,activeWorkspaceId:'',
      selection:0,history:null,online:false,agent:{},sending:false,actionBusy:false,
      creatingConversation:false,conversationDeleting:false,
      model:{catalog:{available:false,providers:[],selected:{}},saving:false,revision:0,draft:null,status:null}};
    const writes=new Map(),deletedConversations=new Set();
    const active=t=>['preparing','submitting','executing'].includes(t.stage);
function readLocal(key,fallback){try{return JSON.parse(storage.getItem('angelos:'+key))??fallback}catch{return fallback}}
function saveLocal(key,value){try{storage.setItem('angelos:'+key,JSON.stringify(value))}catch{}}
state.preferences=readLocal('preferences',{size:'standard',send:'enter',compact:false,details:false});
// 任务状态取后端阶段及回执；不依据回复里的“失败/完成”等词猜测。
function conversationActivity(turns){const t=[...turns].reverse().find(active);return t?{stage:t.stage,status:t.view?.status||t.stage}:null}
function drafts(c){return readLocal('draft:'+c.id,{text:c.draft||'',pending:[],request:null})}
function saveDraft(c){saveLocal('draft:'+c.id,{text:c.draft,pending:c.pending,request:c.request});}
function queueDraft(c){
  const cid=c.id,text=c.draft;
  const previous=writes.get(cid)||Promise.resolve();
  const pending=previous.catch(()=>{}).then(()=>api('/conversations/'+cid,{draft:text}));
  writes.set(cid,pending);pending.catch(showError);
}
function adopt(c, attachments){
  const local=state.current?.id===c.id?{text:state.current.draft,pending:state.current.pending,request:state.current.request}:drafts(c);
  state.current={...c,draft:local.text,pending:local.pending,request:local.request,attachments:attachments||(state.current?.id===c.id?state.current.attachments:[])||[]};
  state.activeWorkspaceId=c.workspaceId;upsert(c);
}
function upsert(c){if(c.summary)c={...c.summary,title:c.title,modelSettings:c.modelSettings};if(deletedConversations.has(c.id))return;const i=state.conversations.findIndex(x=>x.id===c.id);const item={...c,waiting:c.turns?c.turns.filter(t=>t.question).map(t=>({...t.question,turnId:t.id})):c.waiting,activity:c.turns?conversationActivity(c.turns):c.activity,search:c.turns?.map(t=>t.text).join('\n')||c.search};if(state.agent.historyPaging===true)delete item.turns;if(i<0)state.conversations.push(item);else state.conversations[i]=item;}
function pruneDeletedDrafts(){
 // 刷新完整列表后清掉已从其他页面或维护入口删除的会话草稿。
 const ids=new Set(state.conversations.map(c=>c.id));
 for(const key of Object.keys(storage))if(key.startsWith('angelos:draft:')&&!ids.has(key.slice('angelos:draft:'.length)))storage.removeItem(key);
}
function questionDraft(id){return readLocal('question:'+id,'');}

    // 全会话摘要来自服务器；分页子集不能决定空会话、运行锁或最新容量。
    const turnCount=(c=state.current)=>c?.summary?.turnCount??c?.turns?.length??0;
    const busy=(c=state.current)=>c?.summary?!!(c.summary.activeTurnCount||c.summary.activity||state.conversations.find(row=>row.id===c.id)?.activity):!!c?.turns?.some(active);
    const findTurn=id=>state.current?.turns.find(t=>t.id===id)||state.history?.details.get(id)?.turn;
    const latestTurn=()=>state.current?.summary?findTurn(state.current.summary.latestTurn?.turnId):state.current?.turns.at(-1);
    const activeTurn=()=>state.current?.summary?findTurn(state.current.summary.activeTurn?.turnId):state.current?.turns.findLast(active);

    // 同一会话的失败重试复用 key；正文/附件变化才生成新身份，网络失败不清除请求。
    function prepareMessage(c){
      const payload={text:c.draft.trim(),attachments:c.pending.map(a=>a.id)};
      const signature=JSON.stringify(payload);
      if(c.request?.signature!==signature)c.request={signature,key:crypto.randomUUID()};
      saveDraft(c);return payload;
    }
    // 上传发起时固定 cid。迟到附件只写原会话草稿，调用者仅在当前会话命中时重绘。
    function attach(cid,attachment){
      if(deletedConversations.has(cid))return false; // 已删会话的迟到上传不得恢复草稿。
      if(state.current?.id===cid){state.current.pending.push(attachment);state.current.attachments.push(attachment);saveDraft(state.current);return true}
      const draft=drafts({id:cid});draft.pending.push(attachment);saveLocal('draft:'+cid,draft);return false;
    }
    return {state,writes,deletedConversations,active,readLocal,saveLocal,drafts,saveDraft,queueDraft,
      adopt,upsert,pruneDeletedDrafts,questionDraft,prepareMessage,attach,turnCount,busy,findTurn,latestTurn,activeTurn};
  }
};
