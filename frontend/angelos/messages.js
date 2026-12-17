'use strict';
/* 本模块只拥有阅读状态：选区、拖选、延后补丁和滚动；消息事实始终读同一 state.current。
   同会话保留节点/展开/选区；会话改变立即换内容，旧阅读保护不能把旧会话带入新会话。 */
window.AngelosMessages={
  create({state,$,renderHTML,activityDisplay,openPath,saveLocal}){
    let messagesDeferred=false,reasoningDrag=null,selectionFrame=0;
function selectedReasoning(){
  const selected=new Set(),selection=document.getSelection();
  $('messages').querySelectorAll('.reasoning-detail,.task-updates,.message').forEach(detail=>{
    if(detail===reasoningDrag)selected.add(detail);
    if(!selection||selection.isCollapsed)return;
    const content=detail.querySelector('.reasoning-content')||detail;
    for(let i=0;i<selection.rangeCount;i++){
      if(content&&selection.getRangeAt(i).intersectsNode(content))selected.add(detail);
    }
  });
  return selected;
}
// 复用键必须包含每一行自己的稳定身份：消息/详情/进展/工具调用分别带 data-message、
// data-detail、data-update、data-call。只用 className 会让同类兄弟节点互相顶替，
// 把用户已展开的详情挂到另一条记录上。
function messageNodeKey(node){
  if(node.nodeType!==1)return '#'+node.nodeType;
  const identity=node.dataset.message||node.dataset.detail||node.dataset.update||node.dataset.call||'';
  return node.tagName+':'+identity+':'+(identity?'':(node.className||''));
}
function patchMessages(parent,next,paused){
  // 对话节点按轮次/类型保留，禁止重建选区的祖先。先删过期兄弟节点，避免
  // 新进度插入时搬动正在选择的思考节点；其他状态仍可继续更新。
  const desired=[...next.childNodes];
  for(const old of [...parent.childNodes]){
    if(!desired.some(node=>messageNodeKey(node)===messageNodeKey(old))){if(paused.has(old))messagesDeferred=true;else old.remove()}
  }
  let cursor=parent.firstChild;
  for(const node of desired){
    let found=cursor;
    while(found&&messageNodeKey(found)!==messageNodeKey(node))found=found.nextSibling;
    if(!found){found=node.cloneNode(true);parent.insertBefore(found,cursor)}
    else{
      if(found!==cursor)parent.insertBefore(found,cursor);
      if(paused.has(found)){messagesDeferred=true}
      else if(found.nodeType===1){
        // details 展开状态由用户持有，轮询只更新内容；已有子滚动容器保持原节点。
        for(const attr of [...found.attributes]){
          if(attr.name!=='open'&&!node.hasAttribute(attr.name))found.removeAttribute(attr.name);
        }
        for(const attr of [...node.attributes]){
          if(attr.name!=='open'&&found.getAttribute(attr.name)!==attr.value)found.setAttribute(attr.name,attr.value);
        }
        patchMessages(found,node,paused);
      }else if(found.nodeValue!==node.nodeValue)found.nodeValue=node.nodeValue;
    }
    cursor=found.nextSibling;
  }
  while(cursor){const nextSibling=cursor.nextSibling;if(paused.has(cursor))messagesDeferred=true;else cursor.remove();cursor=nextSibling}
}
function renderMessages(){
  if(!state.current)return;
  const html=renderHTML();
  const messages=$('messages'),sameConversation=messages.dataset.conversation===state.current.id&&messages.dataset.epoch===String(state.current.historyEpoch||'');
  if(sameConversation&&messages.dataset.rendered===html&&!messagesDeferred)return;
  // 回答输入框被轮询替换会丢选区；同会话编辑期间延迟消息补丁，侧栏仍刷新。
  if(sameConversation&&messages.contains(document.activeElement)&&document.activeElement.matches('[data-question-answer]')){messagesDeferred=true;return;}
  const paused=sameConversation?selectedReasoning():new Set();
  const previous=new Map([...messages.querySelectorAll('.reasoning-content')].map(node=>[node,node.innerHTML]));
  const scroll=$('conversation-scroll'),top=scroll.scrollTop,nearEnd=scroll.scrollHeight-top-scroll.clientHeight<100;
  // 加载旧页时锚定第一条仍可见的消息；仅恢复 scrollTop 会把正文顶离读者；插入后用实时 scrollTop 补差，兼容浏览器原生锚定。
  const anchor=sameConversation?[...messages.querySelectorAll('[data-message]')].find(node=>node.getBoundingClientRect().bottom>scroll.getBoundingClientRect().top):null;
  const anchorTop=anchor?.getBoundingClientRect().top;
  messagesDeferred=false;
  if(!sameConversation){messages.innerHTML=html;reasoningDrag=null}
  else{const next=document.createElement('template');next.innerHTML=html;patchMessages(messages,next.content,paused)}
  messages.dataset.rendered=html;messages.dataset.conversation=state.current.id;messages.dataset.epoch=String(state.current.historyEpoch||'');
  messages.querySelectorAll('.reasoning-detail[open]').forEach(detail=>{
    const content=detail.querySelector('.reasoning-content')||detail;
    if(!paused.has(detail)&&previous.get(content)!==content.innerHTML)content.scrollTop=content.scrollHeight;
  });
  scroll.scrollTop=nearEnd&&!paused.size?scroll.scrollHeight:anchor?.isConnected?scroll.scrollTop+anchor.getBoundingClientRect().top-anchorTop:top;
}
function scheduleSelectionRender(){
  if(!selectionFrame)selectionFrame=requestAnimationFrame(()=>{selectionFrame=0;renderMessages()});
}
// 选择期间仅冻结被选中的消息或思考区域；取消选择后用已经收到的快照补齐，不增网络请求。
document.addEventListener('selectionchange',scheduleSelectionRender);
$('messages').addEventListener('pointerdown',e=>{
  reasoningDrag=e.target.closest('.reasoning-content')?.closest('.reasoning-detail')||null;
});
$('messages').addEventListener('click',e=>{const b=e.target.closest('[data-show-tools]');if(b)activityDisplay?.show(b.dataset.showTools)});
// 正文路径链接：只转发路径字符串，打开、越界校验和草稿保护全部由 workspace.js 负责。
$('messages').addEventListener('click',e=>{const b=e.target.closest('[data-open-path]');if(!b)return;e.preventDefault();openPath(b.dataset.openPath)});
function endReasoningDrag(){reasoningDrag=null;scheduleSelectionRender()}
document.addEventListener('pointerup',endReasoningDrag);
document.addEventListener('pointercancel',endReasoningDrag);
window.addEventListener('blur',endReasoningDrag);
$('messages').addEventListener('toggle',e=>{
  const detail=e.target;
  if(detail.matches('.reasoning-detail[open]')&&!selectedReasoning().has(detail)){
    const content=detail.querySelector('.reasoning-content')||detail;content.scrollTop=content.scrollHeight;
  }
},true);
$('messages').addEventListener('input',e=>{const input=e.target.closest('[data-question-answer]');if(input)saveLocal('question:'+input.dataset.questionAnswer,input.value);});
return {renderMessages};
  }
};
