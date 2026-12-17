'use strict';
/* 任务提醒与跨工作区运行/等待列表的展示。宿主 taskStates 决定提醒，
   AngelosTaskNotices 持有已读/去重记录；本模块只渲染并转交选中的 cid。 */
window.AngelosNotifications={
  create({state,$,esc,time,readLocal,saveLocal,notify,safely,selectConversation,api}){
function conversationBadge(c){
 const a=c.activity;if(!a)return '';
 const p=c.activeTurn?.presentation;if(p?.available===false)return '<span class="conversation-running">任务状态待核对</span>';
 const label=a.stage==='preparing'?'准备中':a.stage==='submitting'?'提交中':({queued:'排队中',planning:'规划中',yielded:'执行中',waiting_background:'等待工具',waiting_user:'等待主管',blocked:'受阻',completed:'同步结果',failed:'同步结果',canceled:'同步结果'})[a.status]||'执行中';
 return `<span class="conversation-running" aria-label="任务${esc(label)}"><span aria-hidden="true">●</span> ${esc(label)}</span>`;
}
const taskNotices=new AngelosTaskNotices(readLocal('task-notices',null),value=>saveLocal('task-notices',value));
function renderRunningSessions(){
 const rows=state.conversations.filter(c=>c.activity).sort((a,b)=>b.updated-a.updated);
 $('running-count').textContent=rows.length;
 const html=rows.map(c=>`<button class="conversation-item" data-conversation="${esc(c.id)}" aria-current="${c.id===state.current?.id}"><strong>${esc(c.title)}</strong>${conversationBadge(c)}<small>${esc(state.workspaces.find(w=>w.id===c.workspaceId)?.name||'工作区')}</small></button>`).join('')||'<p class="list-empty">暂无运行中的任务</p>';
 if($('running-list').dataset.rendered!==html){$('running-list').innerHTML=html;$('running-list').dataset.rendered=html}
}
$('running-list').addEventListener('click',safely(async e=>{const b=e.target.closest('[data-conversation]');if(b)await selectConversation(b.dataset.conversation)}));
// 旧提醒的 key 已包含宿主状态；只读取它做配色，不按标签文字推断成功或失败。
function noticeStatus(n){try{return JSON.parse(n.key)[1]||''}catch{return ''}}
function renderTaskNotices(){
 const rows=taskNotices.unread();$('task-notices-count').textContent=rows.length;
 $('task-notices-button').classList.toggle('has-unread',!!rows.length);
 const html=rows.map(n=>`<button class="task-notice" data-state="${esc(noticeStatus(n))}" data-notice="${esc(n.key)}" data-conversation="${esc(n.cid)}"><strong>${esc(n.label)} · ${esc(n.title)}</strong><small>${esc(time(n.at))} · 点击查看</small></button>`).join('')||'<p class="list-empty">没有未读任务提醒</p>';
 $('task-notices-list').innerHTML=html;
 const fresh=taskNotices.takeFresh();if(fresh.length){const last=fresh.at(-1);notify(last.label+'：'+last.title);$('task-live-notice').hidden=false;$('task-live-notice').dataset.state=noticeStatus(last);$('task-live-notice').innerHTML=`<button data-conversation="${esc(last.cid)}">${esc(last.label)} · ${esc(last.title)}${fresh.length>1?' 等 '+fresh.length+' 项':''} ↗</button><button id="dismiss-task-live" aria-label="收起任务提示">×</button>`;}
}
$('task-notices-button').addEventListener('click',()=>{renderTaskNotices();$('task-notices-dialog').showModal()});
$('task-notices-list').addEventListener('click',safely(async e=>{const b=e.target.closest('[data-notice]');if(!b)return;await selectConversation(b.dataset.conversation);taskNotices.read(b.dataset.notice);renderTaskNotices();$('task-notices-dialog').close();$('task-live-notice').hidden=true}));
$('task-live-notice').addEventListener('click',safely(async e=>{const b=e.target.closest('[data-conversation]');if(b)await selectConversation(b.dataset.conversation);$('task-live-notice').hidden=true}));
$('clear-task-notices').addEventListener('click',()=>{taskNotices.readAll();renderTaskNotices();$('task-live-notice').hidden=true});
function renderWaitingSessions(){
 const rows=state.conversations.filter(c=>c.waiting?.length).sort((a,b)=>b.updated-a.updated);
 $('waiting-count').textContent=rows.length;$('waiting-sessions').hidden=!rows.length;
 const html=rows.map(c=>`<button class="conversation-item" data-conversation="${esc(c.id)}" aria-current="${c.id===state.current?.id}"><strong>${esc(c.title)}</strong><span class="waiting-badge">${c.waiting.every(q=>q.deferred)?'已暂存':'待回答'}</span><small>${esc(state.workspaces.find(w=>w.id===c.workspaceId)?.name||'工作区')}</small></button>`).join('');
 if($('waiting-list').dataset.rendered!==html){$('waiting-list').innerHTML=html;$('waiting-list').dataset.rendered=html;}
}
$('waiting-list').addEventListener('click',safely(async e=>{const b=e.target.closest('[data-conversation]');if(b)await selectConversation(b.dataset.conversation);}));

    let observation=0;
    async function observe(conversations){
      const version=++observation,rows=[];
      for(const c of conversations){
        if(!state.agent.historyPaging){rows.push(c);continue}
        const projections=new Map((c.taskPresentations||[]).map(row=>[row.turnId,row.presentation]));
        const turns=[...(c.taskStates||[])];
        if(c.activeTurn&&!turns.some(t=>t.id===c.activeTurn.turnId)){
          const t=c.activeTurn;turns.push({id:t.turnId,stage:t.stage,attempt:t.presentation?.attempt,status:t.presentation?.status||t.stage});
          projections.set(t.turnId,t.presentation);
        }
        // 最近 50 个任务不是存在集合。已观察且仍运行的页外目标，终态前保留精确读取。
        for(const [id,signature] of Object.entries(taskNotices.state.seen[c.id]||{})){
          let settled;try{settled=JSON.parse(signature)[2]}catch{continue}
          if(settled||turns.some(t=>t.id===id)||!api)continue;
          try{const {turn}=await api('/conversations/'+encodeURIComponent(c.id)+'/turns/'+encodeURIComponent(id));
            turns.push({id,stage:turn.stage,attempt:turn.presentation?.attempt??turn.view?.attempt,status:turn.presentation?.status||turn.view?.status||turn.stage});projections.set(id,turn.presentation);
          }catch{ // 读取失败保留原签名，不假造终态；会话存在性只由完整 bootstrap 判断。
            const saved=JSON.parse(signature),key=JSON.parse(saved[0]);turns.push({id,attempt:key[2],status:saved[1],stage:'executing'});
          }
        }
        rows.push({...c,taskStates:turns.map(t=>{const p=projections.get(t.id);return p?{...t,attempt:p.attempt??t.attempt,
          status:p.available?p.status:'unknown',noticeLabel:p.verification?.status==='reply_only'?'答复已接受':undefined}:t})});
      }
      if(version!==observation)return;taskNotices.observe(rows);renderTaskNotices();
    }
    return {observe,conversationBadge,renderRunningSessions,renderWaitingSessions};
  }
};
