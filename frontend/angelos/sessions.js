'use strict';
/* 终态来自宿主，不从回答猜测。每个任务尝试只提醒一次；首次访问只建立基线。
   已观察的运行任务即使页面重载/隐藏后完成也会留下未读提醒。只保存ID/标题/状态。 */
class AngelosTaskNotices {
  constructor(saved,persist){this.persist=persist;this.state=saved&&saved.version===2?saved:{version:2,initialized:false,seen:{},notices:[]};this.fresh=[];
    // 旧提醒只有状态，没有具体缺项；改为中性的结束提示，保留已读标记与去重身份。
    for(const n of this.state.notices)if(n.label==='任务部分完成')n.label='本轮已结束';
  }
  observe(conversations){
    const labels={completed:'任务完成',replied:'已回复',failed:'任务失败',interrupted:'任务中断',partial:'本轮已结束',blocked:'任务受阻',waiting_user:'等待主管回答',canceled:'任务已取消',unverified:'任务未通过验收'};
    for(const c of conversations){
      const seen=this.state.seen[c.id]||{};const turns=c.taskStates||(c.latestTask?[c.latestTask]:[]);
      const next={};
      for(const t of turns){const key=JSON.stringify([c.id,t.id,t.attempt]),status=t.status,previous=seen[t.id];
        // worker尚未结束/结果尚未归档时，不能依据中间视图提前发终态提醒。
        const settled=!['preparing','submitting','executing'].includes(t.stage);
        const signature=JSON.stringify([key,status,settled]);
        if(this.state.initialized&&settled&&labels[status]&&previous!==signature){
          const notice={key:JSON.stringify([key,status]),cid:c.id,title:c.title,label:t.noticeLabel||labels[status],at:Date.now()/1000};
          if(!this.state.notices.some(n=>n.key===notice.key)){this.state.notices.push(notice);this.fresh.push(notice);}
        }
        next[t.id]=signature;
      }
      this.state.seen[c.id]=next;
    }
    const ids=new Set(conversations.map(c=>c.id));
    for(const id of Object.keys(this.state.seen))if(!ids.has(id))delete this.state.seen[id];
    this.state.notices=this.state.notices.filter(n=>ids.has(n.cid)).slice(-100);
    this.state.initialized=true;this.persist(this.state);
  }
  unread(){return this.state.notices.filter(n=>!n.read).slice().reverse();}
  takeFresh(){const rows=this.fresh;this.fresh=[];return rows;}
  read(key){for(const n of this.state.notices)if(n.key===key)n.read=true;this.persist(this.state);}
  readAll(){for(const n of this.state.notices)n.read=true;this.persist(this.state);}
}

/* 会话导航与轮询控制器。共享 state 由 session-state.js 创建；这里推进选择代际，
   对每个 await 后的会话/模型归属进行校验。页面渲染和工作区能力通过回调注入，
   不复制会话，也不因切换页面取消后台任务。 */
globalThis.AngelosSessions={
  create({store,$,api,renderModelSelectors,renderConversation,renderSidebar,renderMessages,
    closeSidebar,updateComposer,showError,clearError,notify,safely,permissions,observeNotices,history}){
    const {state,writes,deletedConversations,readLocal,saveDraft,adopt,upsert,pruneDeletedDrafts}=store;
    let conversationDeleteTarget='';
async function bootstrap(){
  const revision=state.model.revision;
  const data=await api('/bootstrap?compact=true');
  state.token=data.token;
  if(state.model.saving||revision!==state.model.revision)return;
  state.workspaces=data.workspaces;
  state.conversations=data.conversations.filter(c=>!deletedConversations.has(c.id));
  pruneDeletedDrafts();state.agent=data.agent;
  await permissions();
  const cid=state.current?.id,version=state.selection;
  const catalog=(await api('/models'+(cid?'?conversationId='+encodeURIComponent(cid):''))).models;
  // 列表和目录先后返回；只将仍属于当前选择/保存代际的目录写入共享状态。
  if(version===state.selection&&!state.model.saving&&revision===state.model.revision){
    state.model.catalog=catalog;
    if(state.current&&catalog.conversationId===state.current.id)state.current.modelSettings=catalog.selected;
    renderModelSelectors();
  }
  await observeNotices(state.conversations);state.online=true;
}
async function selectConversation(id){
  const version=++state.selection,revision=state.model.revision;
  state.model.draft=null;state.model.status=null;$('settings-dialog').close();
  const paged=state.agent.historyPaging===true;
  const h=paged?await history.open(id,version):null;
  const data=paged?null:await api('/conversations/'+id);
  if(version!==state.selection||deletedConversations.has(id))return;
  const catalog=(await api('/models?conversationId='+encodeURIComponent(id))).models;
  // 详情与目录两个 await 都检查归属；删除墓碑阻止迟到详情恢复旧会话。
  if(version!==state.selection||deletedConversations.has(id))return;
  if(state.model.saving||revision!==state.model.revision){
    const saved=state.conversations.find(c=>c.id===id)?.modelSettings;
    if(saved)catalog.selected=saved;
  }
  state.model.catalog=catalog;
  if(paged){if(!h||!history.install(h,catalog.selected))return}
  else{state.history=null;adopt({...data.conversation,modelSettings:catalog.selected},data.attachments)}
  renderModelSelectors(false,true);$('messages').dataset.rendered='';
  renderConversation(true);closeSidebar();
  if(paged)await history.targets();
  if(version!==state.selection)return;
  await loadWorkspaceInstructions(state.current.workspaceId);
}
// 新建只操作会话，不中断后台任务；空白页连续点击复用当前会话，草稿/附件不清空。
async function newConversation(workspaceId){
  if(state.sending||state.creatingConversation)return;
  const wid=typeof workspaceId==='string'?workspaceId:state.activeWorkspaceId||state.workspaces[0]?.id;
  if(!state.workspaces.some(w=>w.id===wid))return;
  if(state.current?.workspaceId===wid&&!store.turnCount()&&!state.current.draft.trim()&&!state.current.pending.length&&!state.current.request){closeSidebar();$('message-input').focus();return}
  const intent=++state.selection;state.creatingConversation=true;
  $('new-conversation').disabled=true;$('mobile-new').disabled=true;renderSidebar();
  try{
    if(state.current)saveDraft(state.current);
    const c=(await api('/conversations',{workspaceId:wid})).conversation;upsert(c);
    if(intent!==state.selection)return; // 迟到创建回执不抢走用户随后选中的会话。
    await selectConversation(c.id);$('message-input').focus();
  }finally{state.creatingConversation=false;$('new-conversation').disabled=false;$('mobile-new').disabled=false;renderSidebar()}
}
async function selectWorkspace(id){
  if(state.creatingConversation||!state.workspaces.some(w=>w.id===id))return;
  $('conversation-search').value='';
  const previous=readLocal('last:'+id,null);
  const c=state.conversations.find(c=>c.id===previous&&c.workspaceId===id)||state.conversations.filter(c=>c.workspaceId===id).sort((a,b)=>b.updated-a.updated)[0];
  if(c)await selectConversation(c.id);else await newConversation(id);
  $('workspace-dialog').close();
}
let refreshing=false;
async function refresh(explicit=false){
  if(refreshing||state.creatingConversation||state.conversationDeleting||state.model.saving)return;
  refreshing=true;const wasOffline=!state.online;
  try{
    await bootstrap();
    if(state.current&&!state.conversations.some(c=>c.id===state.current.id)){
      localStorage.removeItem('angelos:draft:'+state.current.id);state.current=null;state.history=null;state.selection++;
    }
    if(state.current){
      const id=state.current.id,version=state.selection,revision=state.model.revision;
      if(state.agent.historyPaging===true){
        await history.sync();
        if(version===state.selection&&state.current?.id===id)renderConversation();
      }else{
        const data=await api('/conversations/'+id);
        if(version===state.selection&&state.current?.id===id&&!deletedConversations.has(id)&&!state.model.saving&&revision===state.model.revision){
          adopt(data.conversation,data.attachments);renderConversation();
        }
      }
    }else{
      const chosen=readLocal('selection',{});
      state.activeWorkspaceId=state.workspaces.some(w=>w.id===chosen.workspace)?chosen.workspace:state.workspaces[0].id;
      const c=state.conversations.find(c=>c.id===chosen.conversation&&c.workspaceId===state.activeWorkspaceId);
      if(c)await selectConversation(c.id);else await selectWorkspace(state.activeWorkspaceId);
    }
    if(explicit||wasOffline)clearError();
    if(explicit)notify('已重新连接');
  }catch(e){state.online=false;showError(e)}
  finally{refreshing=false;updateComposer();renderMessages()}
}
// 删除与自动刷新互斥；迟到响应不抢走后来选择的会话，也不恢复已删草稿。

function openConversationDelete(id){if(state.conversationDeleting)return;const c=state.conversations.find(c=>c.id===id);if(!c)return;conversationDeleteTarget=id;$('conversation-delete-name').textContent=c.title;$('conversation-delete-error').hidden=true;$('conversation-delete-dialog').showModal()}
$('cancel-conversation-delete').onclick=()=>{if(!state.conversationDeleting)$('conversation-delete-dialog').close()};
$('confirm-conversation-delete').onclick=safely(async()=>{
 if(state.conversationDeleting||state.sending||state.creatingConversation)return;
 const id=conversationDeleteTarget;if(!id)return;state.conversationDeleting=true;$('confirm-conversation-delete').disabled=true;
 try{
  // 等待已经排队的草稿保存，后端拒绝任何迟到写入已删除记录。
  await Promise.allSettled([...writes.values()]);
  await api('/conversations/'+id+'/delete',{confirm:true});deletedConversations.add(id);
  state.conversations=state.conversations.filter(c=>c.id!==id);localStorage.removeItem('angelos:draft:'+id);
  for(const w of state.workspaces)if(readLocal('last:'+w.id,null)===id)localStorage.removeItem('angelos:last:'+w.id);
  $('conversation-delete-dialog').close();
  if(state.current?.id===id){state.current=null;state.history=null;state.selection++;localStorage.removeItem('angelos:selection');await selectWorkspace(state.activeWorkspaceId)}
  renderSidebar();notify('会话已删除；工作区、文件和累计用量保留');
 }catch(e){$('conversation-delete-error').textContent=e.message;$('conversation-delete-error').hidden=false}
 finally{state.conversationDeleting=false;$('confirm-conversation-delete').disabled=false}
});
async function loadWorkspaceInstructions(id){
 const version=state.selection,node=$('workspace-instructions');node.textContent='正在读取 AGENTS.md…';
 try{const {instructions:r}=await api('/workspaces/'+id+'/instructions');if(version!==state.selection||state.current?.workspaceId!==id)return;
 node.textContent=({unbound:'未关联目录',absent:'未找到 AGENTS.md',loaded:'已读取 '+r.files.length+' 份 AGENTS.md',partial:'AGENTS.md 部分读取失败',unavailable:'工作区目录不可用'})[r.status];
 node.title=[...r.files.map(f=>f.path),...r.issues.map(x=>typeof x==='string'?x:x.path+'：'+x.reason)].join('\n');
 }catch(e){if(version===state.selection){node.textContent='AGENTS.md 读取失败';node.title=e.message}}
}

    return {bootstrap,selectConversation,newConversation,selectWorkspace,refresh,openConversationDelete};
  }
};
