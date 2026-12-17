'use strict';
/* 会话/结果归后端所有。浏览器只持有当前选择、未提交草稿、附件选择和阅读设置。
   请求归属固定 cid；切换会话后迟到的响应不能改写新会话。写入 key 在网络失败后保留。 */
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const states = {preparing:'正在理解要求',submitting:'正在提交任务',executing:'执行中',replied:'已回复',finished:'已结束',failed:'提交失败',interrupted:'准备已中断',canceled:'已取消',queued:'排队中',running:'执行中',completed:'验收通过',waiting_user:'等待主管',blocked:'暂时受阻',partial:'本轮已结束',unverified:'尚未通过验收',unknown:'状态待核实',conflict:'状态待核实'};
const errors = {conversation_delete_confirmation_required:'请确认删除会话。',workspace_busy:'这个工作区还有任务正在准备或执行，请结束后再删除。',workspace_default_required:'默认工作区用于保留历史会话，不能删除。',workspace_delete_confirmation_required:'请先确认删除工作区。',model_stream_canceled:'任务已停止，已收到的思考片段保留。',model_stream_missing_finish:'未收到完整结束标记，原始片段已保留，本轮未继续执行。',model_stream_incomplete:'流式返回被截断或过滤，原稿保留，本轮未继续执行。',model_stream_content_invalid:'供应商返回的流式正文格式不符合协议，已停止本轮请求。',model_stream_after_finish:'供应商在结束标记后继续返回正文，已停止本轮请求。',context_compaction_canceled:'任务已停止，摘要原文保留，未继续派发请求。',context_summary_previous_failure:'相同上下文的摘要此前失败，原文保留，未自动重复调用。',context_summary_failed:'上下文摘要失败，原文已保留，未继续派发执行请求。',context_summary_insufficient:'摘要仍过长，原文已保留，未自动重试。',context_protected_input_too_large:'当前必需输入超过可用输入预算，请缩小本轮范围或按引用分批读取。',conversation_history_resource_limit:'会话原文超过本机传输资源保护范围，原记录保留。',model_change_busy:'还有任务在运行，请结束后再切换模型。',model_discovery_failed:'读取供应商模型列表失败，请检查原供应商配置或稍后重试。',provider_not_configured:'供应商尚未配置密钥。',reasoning_effort_unsupported:'当前模型未声明支持这个思考档位，请刷新模型列表。',model_native_tools_unsupported:'当前连接未配置此模型的原生工具能力，无法保存选择；原模型保持不变。请先验证并配置对应模型的工具调用能力。',execution_native_tools_unsupported:'当前模型连接未通过工具调用能力检查，任务尚未开始执行。请核对供应商协议与模型能力配置。',execution_capability_unknown:'当前模型连接的工具调用能力尚未确认，任务尚未开始执行。请核对供应商协议与模型能力配置。',selected_model_unavailable:'当前会话所选模型已不在可用目录中。请在模型列表中选择替代模型。',model_not_discovered:'请先刷新供应商模型列表，再选择模型。',task_model_changed:'这条旧任务使用的模型已改变，请恢复原模型设置或发送新任务。',task_workspace_changed:'当前工作区与这条旧任务的原约束不同。请发送一条新消息，按当前工作区重新执行；原记录保留。',contract_preparation_rejected:'Agent 未能形成覆盖本次要求的有效任务条件，尚未开始执行。可重新编辑并发送。',agent_unavailable:'Agent 当前未连接或未启用。会话和草稿会继续保留。',agent_disabled:'Agent 当前已停用，请先在控制中枢启用。',conversation_busy:'这个会话还有任务在执行，可先停止，或新建会话。',workspace_directory_missing:'找不到该本地目录，请填写已有目录的绝对路径。',workspace_name_exists:'已有同名工作区，请换一个名称。',invalid_workspace_access:'请选择有效的工作区权限。',attachment_text_required:'目前支持 UTF-8 文本附件，每个最多 12,000 字。图片、PDF 和二进制文件暂不能直接上传。',conversation_context_full:'当前会话内容已达到本轮输入上限，请新建会话继续。',execution_input_oversized:'本轮消息与资料过长，请减少附件或新建会话。',resume_effects_unconfirmed:'当前 Agent 未允许安全恢复此任务，尚未重新执行。',resume_via_host_required:'该任务需要通过原宿主入口恢复。',task_version_conflict:'任务状态已变化，请刷新后再操作。',artifact_changed_or_oversized:'文件已发生变化或超过 32 MB，不能作为原产物下载。',artifact_unavailable:'原产物已不存在或缺少可验证的文件回执。',input_preparation_failed:'要求准备失败，尚未取得执行回执。请检查 Agent 配置后重新发送。',preparation_interrupted:'服务在准备要求时重启，这条消息没有自动重放。',preparation_canceled:'已取消准备；迟到的回复不会提交执行。',input_queue_full:'待处理的输入较多，请稍后再试。',host_authorization_denied:'当前 Agent 权限不允许此操作。',session_token_required:'连接已更新，请重试刚才的操作。',task_not_found:'任务已不在运行账本中，保留此前归档记录。'};
// 恢复错误来自宿主执行回执；说明阻塞原因，不把继续任务误写成重新执行命令。
Object.assign(errors,{conversation_waiting_answer:'会话还有待回答任务，请先回答或取消任务再删除。',question_not_current:'这个问题已失效或已有新的问题，请查看最新任务状态。',question_canceled:'任务已取消，迟到的回答不会恢复执行。',question_answer_conflict:'这个问题已有另一份回答，不能用重复提交覆盖。',question_answer_required:'请先填写回答。',recovery_effect_unknown:'旧工具调用的执行结果尚无法核实，继续任务已暂停。原记录保留，需要先核对执行回执。',recovery_process_requires_poll:'旧命令尚无结束回执，请先核对其运行状态，再继续任务。',recovery_process_identity_unavailable:'无法核对旧命令的执行身份，继续任务已暂停；原记录保留。',recovery_effect_unconfirmed:'原文件或执行回执已变化，继续任务已暂停，请先核对变化。',recovery_budget_insufficient:'任务累计预算已用完，未继续执行；原记录保留。',recovery_required_material_missing:'恢复所需的原始资料不完整，请补齐资料后继续。',resume_permission_expansion:'当前权限超出了旧任务提交时的范围，请使用原权限继续或发送新任务。'});


// 组合入口先创建唯一 UI 状态，再依次接入展示与导航；回调只在装配结束后触发。
const store=window.AngelosSessionState.create({api,showError});
const {state,writes,active,readLocal,saveLocal,drafts,saveDraft,queueDraft,adopt,upsert,questionDraft,prepareMessage,attach}=store;
let workspaceFormMode='create',attachmentTarget=null,currentPreview=null,logEpoch=null,toastTimer;
const usageDisplay=window.AngelosUsage.create({api,changed:()=>{renderUsage();renderMessages()}});
// 日志面板先建实例，再交给 activity 面板的回调使用；两边只共享展示函数，不共享任务事实。
const logDisplay=window.AngelosLog?.create({
  root:document.getElementById('log-panel'),
  api,
  esc:v=>String(v??'').replace(/[&<>"']/g,c=>({"&":'&amp;',"<":'&lt;',">":'&gt;','"':'&quot;',"'":'&#39;'}[c])),
  selectionInside:node=>{
    const textSelection=document.getSelection();
    if(!textSelection||textSelection.isCollapsed||!node)return false;
    for(let i=0;i<textSelection.rangeCount;i++)if(textSelection.getRangeAt(i).intersectsNode(node))return true;
    return false;
  },
  onChange:()=>{}
});
const activityDisplay=window.AngelosActivity?.create({api,changed:()=>renderMessages(),layout:()=>resizeComposer(),log:logDisplay||null});
let usageScope='session',usageConversation='';
function renderUsage(){
  // 复用低频快照，不因打开浮层或切换统计范围增加请求；浮层不参与页面排版。
  if(usageConversation!==state.current?.id){usageConversation=state.current?.id;usageScope='session';$('usage-details').open=false;}
  const ctx=lastTurn()?.context_usage;
  const working=ctx?.working_input_limit;
  const contextText=working?'工作输入约 '+ctx.estimated_tokens.toLocaleString('zh-CN')+' token':ctx?.window_tokens&&typeof ctx.ratio==='number'?'上下文 '+Math.round(ctx.ratio*100)+'%':'上下文未知';
  $('usage-context').textContent=contextText;
  $('usage-context').title=working?'工作输入上限 '+working.toLocaleString('zh-CN')+' token；模型窗口'+(ctx.window_tokens?' '+ctx.window_tokens.toLocaleString('zh-CN')+' token':'未知'):ctx?.window_tokens?'本轮窗口 '+ctx.window_tokens.toLocaleString('zh-CN')+' token，使用量为估算':'尚无本轮窗口占用数据；容量未知时无法计算90%阈值';
  $('usage-session-hit').textContent=usageDisplay.statusHTML();
  $('usage-session-hit').hidden=!$('usage-session-hit').textContent;
  if($('usage-instance-hit'))$('usage-instance-hit').textContent=usageDisplay.instanceStatusHTML?.()||'累计命中待采样';
  for(const button of document.querySelectorAll('[data-usage-scope]'))button.setAttribute('aria-pressed',String(button.dataset.usageScope===usageScope));
  if(!$('usage-popover').matches(':popover-open'))return;
  const panel=usageDisplay.panel(usageScope,lastTurn()?.id),textSelection=window.getSelection();
  for(const [id,html] of [['usage-summary',panel.summary],['usage-advanced',panel.advanced]]){
    const el=$(id);
    // 选中文本时暂缓替换，保留复制内容与阅读位置；下次渲染再补齐快照。
    if(textSelection&&!textSelection.isCollapsed&&(el.contains(textSelection.anchorNode)||el.contains(textSelection.focusNode)))continue;
    if(el.innerHTML!==html){const body=$('usage-popover').querySelector('.usage-popover-body'),top=body.scrollTop;el.innerHTML=html;body.scrollTop=top;}
  }
}
$('usage-popover').addEventListener('toggle',renderUsage);
for(const button of document.querySelectorAll('[data-usage-scope]'))button.addEventListener('click',()=>{usageScope=button.dataset.usageScope;$('usage-details').open=false;renderUsage()});
const workspace=()=>state.workspaces.find(w=>w.id===state.activeWorkspaceId)||state.workspaces[0];
const time=v=>new Date(v*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'});


const paged=()=>state.agent.historyPaging===true&&state.history?.cache.cid===state.current?.id;
const lastTurn=()=>paged()?historyDisplay.find(state.current.summary?.latestTurn?.turnId):store.latestTurn();
// 次数由宿主预算强制执行；停止不撤销已产生的文件，已有回执继续可查。
errors.task_tool_budget_exhausted='本任务的工具调用次数已用完，已停止后续调用。已有结果保留，未执行的步骤尚未完成。';
const messageError=code=>{
  if(!code)return '';
  if(errors[code])return errors[code];
  if(typeof code==='string'){
    if(code.startsWith('planner_error:')){
      const sub=code.slice('planner_error:'.length);
      if(sub==='context_summary_failed')return '规划中断 · 上下文摘要整理失败（模型或网关调用异常，错误码：'+code+'）';
      if(sub==='context_summary_insufficient')return '规划中断 · 上下文摘要压缩后仍超出单轮预算限制（错误码：'+code+'）';
      if(sub==='context_protected_input_too_large')return '规划中断 · 必需输入超过可用预算限制（错误码：'+code+'）';
      if(sub==='native_tool_receipt_missing')return '规划中断 · 工具执行缺少回执记录，协议校验未通过（错误码：'+code+'）';
      if(sub==='native_tool_call_invalid')return '规划中断 · 模型生成的工具调用结构不符合规范（错误码：'+code+'）';
      if(sub==='TaskBudgetExceeded')return '规划中断 · 超出任务预算限制（错误码：'+code+'）';
      if(['APITimeoutError','TimeoutError','ConnectTimeout','ReadTimeout'].includes(sub))return '规划中断 · 模型服务响应超时（错误码：'+code+'）';
      if(errors[sub])return '规划中断 · '+errors[sub]+'（错误码：'+code+'）';
      return '规划执行异常 · '+sub+'（错误码：'+code+'）';
    }
    if(code.startsWith('conversation_')){
      const sub=code.slice('conversation_'.length);
      if(sub==='call_failed')return '模型调用连接或传输失败（错误码：'+code+'）';
      if(sub==='call_timeout')return '模型调用超时，未取得完整答复（错误码：'+code+'）';
      if(sub==='output_empty')return '模型返回空白内容，未提供可用答复或工具调用（错误码：'+code+'）';
      if(sub==='output_invalid')return '模型返回内容无法解析为有效决策（错误码：'+code+'）';
      if(sub==='output_incomplete')return '模型响应未完整结束（错误码：'+code+'）';
      if(sub==='output_filtered')return '模型输出被安全策略过滤（错误码：'+code+'）';
      if(sub==='output_length')return '模型输出达到长度上限被截断（错误码：'+code+'）';
    }
    if(code.startsWith('model_')){
      const sub=code.slice('model_'.length);
      if(sub==='output_empty')return '模型返回空白内容，未提供可用答复（错误码：'+code+'）';
      if(sub==='output_invalid')return '模型返回内容无法解析为决策（错误码：'+code+'）';
    }
    if(code==='direct_reply_unverified')return '直接答复未通过验收核验，不能确认任务成功（错误码：'+code+'）';
    if(code==='no_progress')return '连续多次执行未产生有效进展，任务已暂停（错误码：'+code+'）';
    if(code==='invalid_decision')return '模型输出未能解析为有效决策（错误码：'+code+'）';
    if(code==='execution_rejected')return '执行请求被宿主拒绝（错误码：'+code+'）';
  }
  return '操作未完成：'+code;
};

const {modelProvider,modelDraftForCurrent,renderModelSelectors}=window.AngelosModelSelection.create({
  state,$,esc,api,active,safely,notify,updateComposer,isBusy:store.busy});
const historyDisplay=window.AngelosHistoryController.create({store,api,changed:()=>{if(state.current)renderConversation()}});
const artifactDisplay=window.AngelosArtifactView.create({state,$,api,esc,findTurn:id=>paged()?historyDisplay.find(id):store.findTurn(id),safely});
const turnView=window.AngelosTurnView.create({state,esc,states,time,active,activityDisplay,usageDisplay,messageError,questionDraft,
  turns:()=>paged()?historyDisplay.turns():state.current.turns,artifactDisplay});
const {artifactURL,artifactsHTML,turnLabel}=turnView;
const {renderMessages}=window.AngelosMessages.create({state,$,renderHTML:turnView.html,activityDisplay,
  openPath:path=>window.angelosWorkspace.openPath(path),saveLocal});
const {observe:observeNotices,conversationBadge,renderRunningSessions,renderWaitingSessions}=window.AngelosNotifications.create({
  state,$,esc,time,readLocal,saveLocal,notify,safely,api,selectConversation:id=>selectConversation(id)});
const {bootstrap,selectConversation,newConversation,selectWorkspace,refresh,openConversationDelete}=window.AngelosSessions.create({
  store,$,api,renderModelSelectors,renderConversation,renderSidebar,renderMessages,closeSidebar,updateComposer,
  showError,clearError,notify,safely,permissions:()=>window.angelosWorkspace.permissions(),observeNotices,history:historyDisplay});

function notify(text){$('toast').textContent=text;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,4500)}
function showError(error){$('connection-error').replaceChildren();const span=document.createElement('span');span.textContent=error.message||String(error);$('connection-error').append(span);const button=document.createElement('button');button.type='button';button.textContent='重新连接';button.addEventListener('click',()=>refresh(true));$('connection-error').append(button);$('connection-error').hidden=false}
function clearError(){$('connection-error').hidden=true}
function resizeComposer(){
  const input=$('message-input'),scroll=$('conversation-scroll');
  const nearEnd=scroll.scrollHeight-scroll.scrollTop-scroll.clientHeight<48,top=scroll.scrollTop,inputTop=input.scrollTop;
  // 先释放旧高度，才能在删字/换草稿时缩回；超过视口上限才在输入框内滚动。
  // 只调整尺寸，不替换编辑器，保留输入焦点、选区和正在阅读的会话位置。
  input.style.height='auto';
  input.style.height=input.scrollHeight+'px';
  const overflowing=input.scrollHeight>input.clientHeight+1;
  input.style.overflowY=overflowing?'auto':'hidden';
  if(overflowing)input.scrollTop=inputTop;
  scroll.scrollTop=nearEnd?scroll.scrollHeight:top;
}
async function api(path, data, timeoutMs=15000){
  const controller=new AbortController(), timeout=setTimeout(()=>controller.abort(),timeoutMs);
  try{
    const response=await fetch('/angelos/api'+path,{method:data===undefined?'GET':'POST',credentials:'same-origin',cache:'no-store',signal:controller.signal,
      headers:data===undefined?{}:{'Content-Type':'application/json','X-Angelos-Token':state.token},body:data===undefined?undefined:JSON.stringify(data)});
    const value=await response.json();
    // 保留机器错误码，文件定位仅对明确的不存在做补查，不能误吞权限或网络错误。
    if(!response.ok||value.ok===false){if(value.reason==='session_token_required')await bootstrap();const error=new Error(messageError(value.reason||'request_failed'));error.reason=value.reason||'request_failed';throw error}
    return value;
  }catch(error){if(error.name==='AbortError')throw new Error(path==='/native-picker'?'文件选择超时，请重新打开选择窗口。':'连接超时。消息草稿已保留，重试会使用同一个提交编号。');if(error instanceof TypeError)throw new Error('无法连接本机 Agent，正在保留当前页面与草稿。');throw error}
  finally{clearTimeout(timeout)}
}
// 原生窗口等待可长于普通请求；不重试弹窗，取消不视为错误。
async function chooseNativePath(kind){
  if(!state.agent.nativePicker)throw new Error('当前服务未启用系统文件选择器，请先手动输入路径。');
  try{return await api('/native-picker',{kind,workspaceId:state.activeWorkspaceId||''},160000)}
  catch(error){const messages={native_picker_busy:'已有选择窗口打开，请在桌面完成或取消。',native_picker_unavailable:'系统文件选择器不可用，请手动输入路径。',native_picker_workspace_required:'请先为工作区选择本地目录。',native_picker_timeout:'选择窗口已超时关闭，请重新选择。',native_picker_directory_missing:'工作区目录已不存在，请先更新目录。',native_picker_failed:'系统选择窗口未能完成，请手动输入路径。'};throw new Error(messages[error.message.replace(/^操作未完成：/,'')]||error.message)}
}
let workspaceFormRevision=0;
$('browse-workspace').addEventListener('click',async()=>{
  const revision=workspaceFormRevision,wid=state.activeWorkspaceId,old=$('workspace-path').value;
  $('browse-workspace').disabled=true;$('workspace-picker-status').textContent='请在系统窗口选择目录…';
  try{
    const result=await chooseNativePath('directory');
    // 迟到结果不能覆盖另一表单、另一个工作区或等待期间的手工输入。
    if(revision!==workspaceFormRevision||wid!==state.activeWorkspaceId||$('workspace-form').hidden||!$('workspace-dialog').open||$('workspace-path').value!==old)return;
    if(!result.cancelled)$('workspace-path').value=result.path;
    $('workspace-picker-status').textContent=result.cancelled?'已取消选择。':'目录已填入，点击保存后生效。';
  }catch(error){if(revision===workspaceFormRevision&&wid===state.activeWorkspaceId)$('workspace-picker-status').textContent=error.message}
  finally{$('browse-workspace').disabled=false}
});
function safely(fn){return (...args)=>{try{Promise.resolve(fn(...args)).catch(showError)}catch(error){showError(error)}}}
function renderSidebar(){
  const w=workspace();if(!w)return;
  $('sidebar-workspace').textContent=w.name;$('sidebar-path').textContent=w.path||'未关联目录';
  const options=state.workspaces.map(row=>`<option value="${esc(row.id)}">${esc(row.name)}</option>`).join('');
  for(const id of ['workspace-select','header-workspace-select']){const el=$(id);if(el.dataset.options!==options){el.innerHTML=options;el.dataset.options=options}if(document.activeElement!==el)el.value=w.id;el.disabled=state.creatingConversation}
  if($('status-workspace')){$('status-workspace').textContent=w.name;$('status-workspace').title=w.path||'未关联目录';}
  $('sidebar-path').title=w.path||'未关联目录';$('new-target').textContent=w.name;
  $('new-conversation').title='在「'+w.name+'」中新建独立对话';

  renderRunningSessions();
  renderWaitingSessions();
  const all=state.conversations.filter(c=>c.workspaceId===state.activeWorkspaceId&&!c.activity&&!c.waiting?.length).sort((a,b)=>b.updated-a.updated);
  const query=$('conversation-search').value.trim().toLocaleLowerCase();const shown=all.filter(c=>(c.title+' '+c.search).toLocaleLowerCase().includes(query));
  $('conversation-count').textContent=all.length;
  const markup=shown.length?shown.map(c=>`<div class="conversation-row"><button class="conversation-item" data-conversation="${esc(c.id)}" aria-current="${c.id===state.current?.id}" title="${esc(c.title)} · 最后使用 ${esc(time(c.updated))}"><strong>${esc(c.title)}</strong>${conversationBadge(c)}${drafts(c).text?'<span class="conversation-draft">草稿</span>':''}<span class="conversation-time" role="tooltip">最后使用 ${esc(time(c.updated))}</span></button><button class="conversation-delete" data-delete-conversation="${esc(c.id)}" aria-label="删除会话 ${esc(c.title)}">删除</button></div>`).join(''):`<p class="list-empty">${query?'没有匹配的历史会话':state.conversations.some(c=>c.workspaceId===state.activeWorkspaceId&&(c.activity||c.waiting?.length))?'当前任务见上方运行或等待列表':'还没有会话，点击「新会话」开始。'}</p>`;
  if($('conversation-list').dataset.rendered!==markup){$('conversation-list').innerHTML=markup;$('conversation-list').dataset.rendered=markup}
}
function renderHeader(){
  if(!state.current)return;const w=workspace();
  $('header-title').textContent=state.current.title;$('header-workspace').textContent=w.name;$('rename-conversation').hidden=false;
  const ctx=lastTurn()?.context_usage;
  const remaining=typeof ctx?.remaining_tokens==='number'?' · 预计可用 '+ctx.remaining_tokens.toLocaleString('zh-CN')+' token':'';
  const usage=ctx?(ctx.working_input_limit?' · 工作输入约 '+ctx.estimated_tokens.toLocaleString('zh-CN')+' / '+ctx.working_input_limit.toLocaleString('zh-CN')+' token'+(ctx.compacted?' · 已整理':''):ctx.window_tokens?' · 上下文约 '+Math.round(ctx.ratio*100)+'%'+remaining+(ctx.compacted?' · 已摘要':''):' · 上下文窗口未知'):'';
  $('conversation-title').textContent=state.current.title;$('conversation-caption').textContent=w.name+' · '+store.turnCount()+' 轮对话'+usage;
  $('conversation-status').textContent=lastTurn()?turnLabel(lastTurn()):'未开始';
  $('composer-workspace').textContent=w.name;$('composer-scope').textContent=store.turnCount()?'继续当前会话':'新会话 · 独立上下文';
  $('empty-workspace-name').textContent=w.name;$('empty-workspace-path').textContent=w.path||'未关联目录，可直接对话';
  renderModelSelectors();
}
function renderPending(){if(!state.current)return;$('pending-files').innerHTML=state.current.pending.map(a=>`<div class="pending-file"><span>${esc(a.name)}</span><button type="button" data-remove="${esc(a.id)}" aria-label="移除附件 ${esc(a.name)}">×</button></div>`).join('');updateComposer()}
function updateComposer(){
  const busy=store.busy(), send=$('send-message'), steer=$('steer-input'), stop=$('stop-response');
  send.disabled=!state.online||!state.current||state.sending||state.model.saving||!!modelDraftForCurrent()||!$('message-input').value.trim();
  send.textContent=state.sending?'提交中…':busy?'排队':'发送';
  $('message-input').readOnly=state.sending;
  steer.hidden=!busy;
  steer.disabled=send.disabled;
  stop.hidden=!busy;
  stop.disabled=state.actionBusy||!!(paged()&&window.AngelosPresentation.action(store.activeTurn(),'cancel')?.allowed===false);
  $('composer-hint').textContent=state.preferences.send==='enter'?'Enter 发送 / Shift + Enter 换行':'Ctrl / ⌘ + Enter 发送';
  const progressButton=$('query-progress');
  if(progressButton){
    // 页面静态资源可能先于服务更新，只有宿主声明支持时才开通进度入口。
    progressButton.hidden=!busy||state.agent.taskProgressQuery!==true;
    progressButton.disabled=!state.online||state.sending||state.actionBusy;
  }
}
function renderConversation(reset=false){if(!state.current)return;
  activityDisplay?.select(state.current.id,paged()?historyDisplay.tools():state.current.turns,paged()?{epoch:state.current.historyEpoch,busy:store.busy(),latest:state.current.summary?.latestTurn?.turnId}:null);
  artifactDisplay.select();
  if(currentPreview&&(currentPreview.cid!==state.current.id||currentPreview.selection!==state.selection||currentPreview.epoch!==state.current.historyEpoch)){currentPreview=null;$('preview-dialog').close()}
  renderHistory();
  // 切换会话时关闭并清空日志面板：日志必须属于原任务，不能把上一会话的行留在新会话里。
  if(logDisplay&&logDisplay.current()&&(logDisplay.current().cid!==state.current.id||logEpoch!==state.current.historyEpoch))logDisplay.hide();
  logEpoch=state.current.historyEpoch;
  const empty=!store.turnCount();$('stage').classList.toggle('is-empty',empty);$('empty-intro').hidden=!empty;$('empty-workspace').hidden=!empty;$('chat-document').hidden=empty;usageDisplay.select(state.current.id,state.agent.usageStats);renderUsage();renderSidebar();renderHeader();renderMessages();if(reset){syncComposerDraft();resizeComposer()}renderPending();if($('context-dialog').open)renderContext();saveLocal('selection',{workspace:state.activeWorkspaceId,conversation:state.current.id});saveLocal('last:'+state.activeWorkspaceId,state.current.id);window.angelosWorkspace?.refresh()}
// Chromium 对有焦点 textarea 的 value 写入会清全局文字选区。只在确有变化时写，
// 并保留仍属于当前消息 DOM 的 Range；换 cid/epoch 已由消息渲染撤掉旧节点，不能恢复旧原文。
function syncComposerDraft(){
  const input=$('message-input');if(input.value===state.current.draft)return;
  const selection=document.getSelection(),ranges=[];
  if(selection&&!selection.isCollapsed)for(let i=0;i<selection.rangeCount;i++){
    const range=selection.getRangeAt(i);if($('messages').contains(range.commonAncestorContainer))ranges.push(range.cloneRange());
  }
  input.value=state.current.draft;
  if(ranges.length&&ranges.every(range=>range.startContainer.isConnected&&range.endContainer.isConnected)){
    selection.removeAllRanges();for(const range of ranges)selection.addRange(range);
  }
}
// 历史栏只展示已加载数量；空会话、锁定和目标始终来自完整 summary。
function renderHistory(){
  const enabled=paged();$('history-toolbar').hidden=!enabled;if(!enabled)return;
  const h=state.history,c=h.cache,count=window.AngelosHistory.items(c).length;
  $('history-more').disabled=h.busy.page||!c.page?.nextCursor||['reload_required','missing'].includes(c.status);
  $('history-more').hidden=c.page?.nextCursor===null;
  $('history-reload').hidden=!c.error&&!['reload_required','missing'].includes(c.status);
  $('history-status').textContent='已加载 '+count+' 轮 / 会话共 '+store.turnCount()+' 轮'+(c.query?' · 搜索提问结果':'')+
    (h.busy.page?' · 读取中…':c.status==='reload_required'?' · 历史游标已失效，请重新读取':c.status==='missing'?' · 会话已不可用':c.error?' · 历史读取失败，可重试':'');
  if(document.activeElement!==$('history-query'))$('history-query').value=c.query;
  const targets=new Map(),summary=state.current.summary||{};
  if(summary.latestTurn)targets.set(summary.latestTurn.turnId,'最新一轮');
  if(summary.activeTurn)targets.set(summary.activeTurn.turnId,'运行任务');
  for(const q of summary.waiting||[])targets.set(q.turnId,q.deferred?'已暂存问题':'待回答问题');
  const markup=[...targets].filter(([id])=>!state.current.turns.some(t=>t.id===id)).map(([id,label])=>`<button type="button" data-history-target="${esc(id)}">查看页外${esc(label)}</button>`).join('');
  if($('history-targets').dataset.rendered!==markup){$('history-targets').innerHTML=markup;$('history-targets').dataset.rendered=markup}
  if(h.detailError)$('history-status').textContent+=' · 目标读取未完成：'+h.detailError.reason;
}
$('history-more').addEventListener('click',safely(()=>historyDisplay.more()));
$('history-reload').addEventListener('click',safely(()=>historyDisplay.reload()));
$('history-search').addEventListener('submit',safely(e=>{e.preventDefault();return historyDisplay.reload($('history-query').value)}));
$('history-clear').addEventListener('click',safely(()=>historyDisplay.reload('')));
$('history-targets').addEventListener('click',safely(async e=>{const b=e.target.closest('[data-history-target]');if(!b)return;const t=await historyDisplay.detail(b.dataset.historyTarget,{pin:true,force:true});if(t)document.querySelector('[data-message="agent-'+CSS.escape(t.id)+'"]')?.scrollIntoView({block:'center'})}));
function renderWorkspaces(){$('workspace-options').innerHTML=state.workspaces.filter(w=>(w.name+' '+w.path).toLocaleLowerCase().includes($('workspace-search').value.trim().toLocaleLowerCase())).map(w=>`<div class="workspace-row"><button class="workspace-option" data-select-workspace="${esc(w.id)}" aria-pressed="${w.id===state.activeWorkspaceId}"><span class="workspace-symbol">↳</span><span class="option-copy"><strong>${esc(w.name)}</strong><small class="mono">${esc(w.path||'未关联目录')}</small><small>${state.conversations.filter(c=>c.workspaceId===w.id).length} 个会话</small></span><span class="option-check">${w.id===state.activeWorkspaceId?'当前工作区':'进入 ↗'}</span></button><button class="workspace-new" data-new-workspace-conversation="${esc(w.id)}" aria-label="在 ${esc(w.name)} 中新建对话">新对话</button>${w.id==='default'?'<small class="workspace-protected">默认保留</small>':`<button class="workspace-delete" data-delete-workspace="${esc(w.id)}" aria-label="删除工作区 ${esc(w.name)}">删除</button>`}</div>`).join('')}
let workspaceDeleteTarget='',workspaceDeleting=false;
function openWorkspaceDelete(id){
  const target=state.workspaces.find(w=>w.id===id);if(!target||id==='default')return;
  workspaceDeleteTarget=id;$('workspace-delete-name').textContent=target.name;
  $('workspace-delete-note').textContent=`${state.conversations.filter(c=>c.workspaceId===id).length} 个会话及其草稿将移到「${state.workspaces.find(w=>w.id==='default')?.name||'默认工作区'}」。`;
  $('workspace-delete-error').hidden=true;$('workspace-delete-dialog').showModal();$('cancel-workspace-delete').focus();
}
async function deleteWorkspace(){
  if(workspaceDeleting||!workspaceDeleteTarget)return;
  const id=workspaceDeleteTarget;workspaceDeleting=true;$('confirm-workspace-delete').disabled=true;$('cancel-workspace-delete').disabled=true;
  try{
    await api('/workspaces/'+encodeURIComponent(id)+'/delete',{confirm:true});await bootstrap();
    // 只迁移本机归属，沿用会话ID及本地草稿；其他工作区的运行任务和编辑器草稿不动。
    if(state.activeWorkspaceId===id){state.activeWorkspaceId='default';if(state.current)await selectConversation(state.current.id);else await selectWorkspace('default')}
    else renderConversation();
    localStorage.removeItem('angelos:last:'+id);renderWorkspaces();$('workspace-form').hidden=true;
    $('workspace-delete-dialog').close();notify('工作区已删除，历史会话已保留，磁盘文件未删除。');
  }catch(error){$('workspace-delete-error').textContent=error.message;$('workspace-delete-error').hidden=false}
  finally{workspaceDeleting=false;$('confirm-workspace-delete').disabled=false;$('cancel-workspace-delete').disabled=false}
}
function openWorkspace(){if(!state.workspaces.length)return;closeSidebar();$('workspace-search').value='';renderWorkspaces();$('workspace-form').hidden=true;$('workspace-error').hidden=true;$('workspace-dialog').showModal()}
function showWorkspaceForm(mode){workspaceFormRevision++;$('workspace-picker-status').textContent='';workspaceFormMode=mode;$('workspace-form').reset();$('workspace-form').hidden=false;$('workspace-error').hidden=true;$('workspace-form-title').textContent=mode==='edit'?'编辑当前工作区':'新工作区';$('save-workspace').textContent=mode==='edit'?'保存工作区':'创建并进入';if(mode==='edit'){$('workspace-name').value=workspace().name;$('workspace-path').value=workspace().path;$('workspace-description').value=workspace().description;$('workspace-access').value=workspace().access||'inherit'}$('workspace-name').focus()}
function renderContext(){if(!state.current)return;$('context-workspace-name').textContent=workspace().name;$('context-path').textContent=workspace().path||'未关联目录';$('context-description').textContent=workspace().description||'暂无说明';$('context-conversation-name').textContent=state.current.title;$('context-resources').innerHTML=state.current.attachments.map(a=>`<div class="resource-row"><strong>${esc(a.name)}</strong><small>本机文本附件</small></div>`).join('')||'<p class="empty-copy">尚未添加资料。支持 UTF-8 文本附件。</p>';$('context-artifacts').innerHTML=(paged()?'<p class="empty-copy">以下仅显示已加载记录的文件；更早记录请在历史栏加载。</p>':'')+(state.current.turns.map(artifactsHTML).join('')||'<p class="empty-copy">已加载记录没有文件产物。</p>');$('context-records').innerHTML=state.current.turns.map(t=>`<div class="record-row"><time>${esc(time(t.created))}</time><span>${esc(turnLabel(t))}<br>${esc(t.model||'')}</span></div>`).join('')||'<p class="empty-copy">发送消息后，这里会显示执行记录。</p>';$('task-control').hidden=!store.busy()}
function openRename(){if(!state.current)return;$('context-dialog').close();$('rename-input').value=state.current.title;$('rename-dialog').showModal()}
function applyPreferences(){document.body.classList.toggle('large-text',state.preferences.size==='large');document.body.classList.toggle('compact',state.preferences.compact);resizeComposer()}
function openSettings(){renderModelSelectors(true);$('reading-size').value=state.preferences.size;$('send-mode').value=state.preferences.send;$('compact-setting').checked=state.preferences.compact;$('details-setting').checked=state.preferences.details;$('settings-dialog').showModal()}
function closeSidebar(){$('sidebar').classList.remove('open');$('drawer-scrim').classList.remove('open');$('sidebar-toggle').setAttribute('aria-expanded','false');syncSidebarAccess()}
function syncSidebarAccess(){const mobile=matchMedia('(max-width:760px)').matches,open=mobile&&$('sidebar').classList.contains('open');$('sidebar').inert=mobile&&!open;$('stage').inert=open;document.querySelector('.topbar').inert=open;const footer=document.querySelector('.workbench-statusbar');if(footer)footer.inert=open}
$('conversation-search').addEventListener('input',renderSidebar);
$('conversation-list').addEventListener('click',safely(async e=>{const remove=e.target.closest('[data-delete-conversation]');if(remove){openConversationDelete(remove.dataset.deleteConversation);return}const b=e.target.closest('[data-conversation]');if(b)await selectConversation(b.dataset.conversation)}));
$('new-conversation').addEventListener('click',safely(newConversation));$('mobile-new').addEventListener('click',safely(newConversation));
$('sidebar-toggle').addEventListener('click',()=>{if($('sidebar').classList.contains('open'))return closeSidebar();$('sidebar').classList.add('open');$('drawer-scrim').classList.add('open');$('sidebar-toggle').setAttribute('aria-expanded','true');syncSidebarAccess()});$('drawer-scrim').addEventListener('click',closeSidebar);
addEventListener('resize',()=>{syncSidebarAccess();resizeComposer()});addEventListener('keydown',e=>{if(e.key==='Escape')closeSidebar()});
document.querySelectorAll('[data-workspace]').forEach(b=>b.addEventListener('click',openWorkspace));$('context-workspace').addEventListener('click',()=>{$('context-dialog').close();openWorkspace()});
$('workspace-options').addEventListener('click',safely(async e=>{const start=e.target.closest('[data-new-workspace-conversation]');if(start){await newConversation(start.dataset.newWorkspaceConversation);$('workspace-dialog').close();return}const remove=e.target.closest('[data-delete-workspace]');if(remove)return openWorkspaceDelete(remove.dataset.deleteWorkspace);const b=e.target.closest('[data-select-workspace]');if(b)await selectWorkspace(b.dataset.selectWorkspace)}));
$('cancel-workspace-delete').addEventListener('click',()=>$('workspace-delete-dialog').close());
$('workspace-delete-dialog').addEventListener('cancel',e=>{if(workspaceDeleting)e.preventDefault()});
$('confirm-workspace-delete').addEventListener('click',deleteWorkspace);
$('show-create-workspace').addEventListener('click',()=>showWorkspaceForm('create'));$('edit-workspace').addEventListener('click',()=>showWorkspaceForm('edit'));['hide-workspace-form','cancel-workspace-form'].forEach(id=>$(id).addEventListener('click',()=>{$('workspace-form').hidden=true}));
$('workspace-form').addEventListener('submit',safely(async e=>{e.preventDefault();$('save-workspace').disabled=true;try{const data={name:$('workspace-name').value.trim(),path:$('workspace-path').value.trim(),description:$('workspace-description').value.trim(),access:$('workspace-access').value};const result=await api('/workspaces'+(workspaceFormMode==='edit'?'/'+state.activeWorkspaceId:''),data);await bootstrap();await selectWorkspace(result.workspace.id);notify('工作区已保存')}catch(error){$('workspace-error').textContent=error.message;$('workspace-error').hidden=false}finally{$('save-workspace').disabled=false}}));
$('context-button').addEventListener('click',()=>{renderContext();$('context-dialog').showModal()});$('settings-button').addEventListener('click',openSettings);$('rename-conversation').addEventListener('click',openRename);$('context-rename').addEventListener('click',openRename);
$('rename-form').addEventListener('submit',safely(async e=>{e.preventDefault();const id=state.current.id,title=$('rename-input').value.trim();await api('/conversations/'+id,{title});if(state.current.id===id){state.current.title=title;upsert(state.current);renderHeader();renderSidebar()}$('rename-dialog').close()}));
$('settings-form').addEventListener('submit',e=>{e.preventDefault();state.preferences={size:$('reading-size').value,send:$('send-mode').value,compact:$('compact-setting').checked,details:$('details-setting').checked};saveLocal('preferences',state.preferences);applyPreferences();$('messages').querySelectorAll('.tool-detail').forEach(d=>{d.open=state.preferences.details});$('messages').dataset.rendered='';renderMessages();updateComposer();$('settings-dialog').close();notify('阅读设置已保存')});
$('message-input').addEventListener('input',()=>{if(!state.current)return;state.current.draft=$('message-input').value;saveDraft(state.current);resizeComposer();updateComposer();renderSidebar()});
$('message-input').addEventListener('blur',()=>{if(state.current)queueDraft(state.current)});
$('message-input').addEventListener('keydown',e=>{if(e.isComposing||e.key!=='Enter'||e.shiftKey)return;if(state.preferences.send==='enter'||e.ctrlKey||e.metaKey){e.preventDefault();if(!$('send-message').disabled)$('composer').requestSubmit()}});
$('composer').addEventListener('submit',safely(async e=>{
  e.preventDefault();if(!state.current||state.sending||state.model.saving||modelDraftForCurrent())return;
  const c=state.current,text=c.draft.trim();if(!text)return;
  if(c.request?.inbox?.text===text)return sendTurnInput(c.request.inbox.mode);
  if(store.busy())return sendTurnInput('queue');
  const payload=prepareMessage(c);
  state.sending=true;clearError();updateComposer();
  // 发送时的跟随意图在同步用户动作中确定。后续历史/精确读取可能迟到，
  // 不得再抢走用户已转到正文选区、工具、问题或代码编辑器的焦点与位置。
  $('message-input').focus();$('conversation-scroll').scrollTop=$('conversation-scroll').scrollHeight;
  try{
    // 先等本会话已排队的草稿写入，避免迟到写入在发送成功后恢复旧草稿。
    await (writes.get(c.id)||Promise.resolve()).catch(()=>{});
    const result=await api('/conversations/'+c.id+'/messages',{...payload,request_key:c.request.key});
    c.draft='';c.pending=[];c.request=null;saveDraft(c);upsert(result.conversation);
    if(state.current?.id===c.id){if(!paged())adopt(result.conversation,c.attachments);state.current.draft='';state.current.pending=[];state.current.request=null;saveDraft(state.current);renderConversation(true);if(paged())await historyDisplay.sync();if(state.current?.id===c.id){renderConversation()}}
  }finally{state.sending=false;updateComposer()}
}));
// 消息键随同一份草稿保存。迟到的网络回执只修改原会话，重复发送可按键核对。
async function sendTurnInput(mode){
  const c=state.current;
  if(!c||state.sending||!c.draft.trim())return;
  if(c.pending.length)throw new Error('插入和排队目前支持文字，请先移除附件。');
  const text=c.draft.trim(), previous=c.request?.inbox;
  if(previous?.text!==text){
    const turn=store.activeTurn()||c.summary?.activeTurn;
    if(!turn)throw new Error('正在同步执行轮次，请稍后重试。');
    const target=turn.id||turn.turnId, attempt=turn.presentation?.attempt||turn.view?.attempt||1;
    c.request={key:crypto.randomUUID(),inbox:{mode,target,attempt,text}};
    saveDraft(c);
  }
  state.sending=true;clearError();updateComposer();
  try{
    const {receipt}=await api('/conversations/'+c.id+'/inbox',{...c.request.inbox,key:c.request.key});
    c.draft='';c.request=null;saveDraft(c);
    if(state.current?.id===c.id){state.current.draft='';state.current.request=null;$('message-input').value='';saveDraft(state.current)}
    notify(receipt.state==='queued'?'已排队'+(receipt.position?' · 第 '+receipt.position+' 位':''):'宿主已接收，可在输入箱查看状态');
  }catch(error){
    if(error.reason){
      c.request=null;saveDraft(c);
      if(state.current?.id===c.id){state.current.request=null;saveDraft(state.current)}
    }
    throw error;
  }finally{state.sending=false;updateComposer()}
}
$('steer-input').addEventListener('click',safely(()=>sendTurnInput('steer')));
const inputStates={received:'宿主已收到',provided:'已交给模型',undelivered:'未交给模型',queued:'排队中',sent:'已启动',paused:'已暂停',withdrawn:'已撤回'};
async function showInputs(){
  const cid=state.current?.id;if(!cid)return;
  const {rows}=await api('/conversations/'+cid+'/inbox');
  if(cid!==state.current?.id)return;
  const list=$('input-rows');list.replaceChildren();
  if(!rows.length)list.textContent='输入箱为空。';
  for(const row of rows){
    const item=document.createElement('p');item.textContent=(inputStates[row.state]||row.state)+' · '+row.text+(row.reason?' · '+row.reason:'');
    for(const mode of row.state==='paused'?['release','withdraw']:row.state==='queued'?['withdraw']:[]){
      const button=document.createElement('button');button.textContent=mode==='release'?'继续队列':'撤回';
      button.onclick=safely(async()=>{await api('/conversations/'+cid+'/inbox',{mode,key:row.key});await showInputs()});
      item.append(button);
    }
    list.append(item);
  }
  if(!$('inputs-dialog').open)$('inputs-dialog').showModal();
}
$('show-inputs').addEventListener('click',safely(showInputs));
async function controlTurn(turn, action){
  if(state.actionBusy||!turn)return;
  const cid=state.current.id,selection=state.selection;
  if(paged()){turn=await historyDisplay.detail(turn.id,{force:true});if(!turn||state.current?.id!==cid||state.selection!==selection)return}
  if(state.actionBusy)return; // 精确读取期间可能已有另一轮操作先取得提交锁。
  const permission=window.AngelosPresentation.action(turn,action);
  if(permission?.allowed===false)return notify(messageError(permission.reason));
  const p=window.AngelosPresentation.read(turn),body={attempt:p?.attempt??turn.view?.attempt,version:p?.revision??turn.view?.version,request_key:crypto.randomUUID()};
  if(action==='supplement'){body.text=state.current.draft.trim();if(!body.text){$('context-dialog').close();$('message-input').focus();return notify('先在输入框写下补充要求，再点击这项操作。')}if(state.current.pending.length)throw new Error('任务补充暂不接受新附件，请将资料文字写在输入框中。')}
  if(['answer','defer','undefer'].includes(action)){
    body.question_id=turn.question?.id;
    if(action==='answer'){body.text=(turn.question?.answer_received?turn.question.answer_text:questionDraft(turn.question?.id)).trim();if(!body.text)return notify('请先填写回答，再点击回答并继续。');}
  }
  state.actionBusy=true;updateComposer();
  try{const result=await api('/conversations/'+cid+'/turns/'+encodeURIComponent(turn.id)+'/'+action,body);if(action==='answer')saveLocal('question:'+body.question_id,'');upsert(result.conversation);if(state.current?.id===cid){if(action==='supplement'){state.current.draft='';saveDraft(state.current)}if(paged())await historyDisplay.sync();else adopt(result.conversation,state.current.attachments);if(state.current?.id===cid)renderConversation(action==='supplement')}notify(action==='answer'?'回答已交给任务，正在继续':action==='defer'?'问题已暂存，任务不会自动执行':action==='undefer'?'已展开待回答问题':action==='cancel'?'停止请求已提交，正在核实执行状态':action==='supplement'?'补充已交给 Agent；继续执行仍需点击「继续任务」':'继续请求已提交')}
  finally{state.actionBusy=false;updateComposer()}
}
$('stop-response').addEventListener('click',safely(()=>controlTurn(store.activeTurn(),'cancel')));
$('query-progress')?.addEventListener('click',safely(async()=>{
  const conversation=state.current;
  if(!conversation||state.agent.taskProgressQuery!==true||!state.online||state.sending||state.actionBusy)return;
  state.actionBusy=true;
  updateComposer();
  try{
    // 单独查询宿主状态，用户正在编辑的草稿和附件仍留在输入框。
    const result=await api('/conversations/'+conversation.id+'/messages',{
      text:'/status',request_key:crypto.randomUUID(),attachments:[]
    });
    upsert(result.conversation);
    if(state.current?.id!==conversation.id)return;
    if(paged())await historyDisplay.sync();
    else adopt(result.conversation,conversation.attachments);
    if(state.current?.id===conversation.id)renderConversation(true);
  }finally{
    state.actionBusy=false;
    updateComposer();
  }
}));
$('task-control').addEventListener('click',()=>{$('context-dialog').close();$('cancel-dialog').showModal()});
$('cancel-form').addEventListener('submit',safely(async e=>{e.preventDefault();await controlTurn(store.activeTurn(),'cancel');$('cancel-dialog').close()}));
$('messages').addEventListener('click',safely(async e=>{const retry=e.target.closest('[data-retry]');if(retry){const turn=(paged()?historyDisplay.find(retry.dataset.retry):store.findTurn(retry.dataset.retry));state.current.draft=turn.text;state.current.pending=state.current.attachments.filter(a=>turn.attachments.includes(a.id));state.current.request=null;saveDraft(state.current);renderConversation(true);$('message-input').focus();return}const archive=e.target.closest('[data-artifact-history]');if(archive)return artifactDisplay.open(archive.dataset.artifactHistory);const b=e.target.closest('[data-control]');if(b)await controlTurn((paged()?historyDisplay.find(b.dataset.turn):store.findTurn(b.dataset.turn)),b.dataset.control);await fileClick(e)}));
function chooseFiles(){if(!state.current)return;attachmentTarget=state.current.id;$('file-picker').click()}
$('attach-file').addEventListener('click',chooseFiles);$('context-attach').addEventListener('click',()=>{$('context-dialog').close();chooseFiles()});
$('file-picker').addEventListener('change',safely(async e=>{
  const cid=attachmentTarget,files=[...e.target.files];e.target.value='';if(!cid)return;
  if(files.length>8)throw new Error('每轮最多选择 8 个文本附件。');
  for(const file of files){if(file.size>48000)throw new Error(messageError('attachment_text_required'));const bytes=new Uint8Array(await file.arrayBuffer());const data=btoa(Array.from(bytes,b=>String.fromCharCode(b)).join(''));const result=await api('/conversations/'+cid+'/attachments',{name:file.name,data});
    if(attach(cid,result.attachment))renderPending()
  }notify('文本资料已保存，可随下一条消息发送。')
}));
$('pending-files').addEventListener('click',e=>{const b=e.target.closest('[data-remove]');if(!b)return;state.current.pending=state.current.pending.filter(a=>a.id!==b.dataset.remove);saveDraft(state.current);renderPending()});
async function fileClick(e){
  const archive=e.target.closest('[data-artifact-history]');if(archive)return artifactDisplay.open(archive.dataset.artifactHistory);
  const b=e.target.closest('[data-preview]');if(!b)return;
  const cid=state.current.id,selection=state.selection,epoch=state.current.historyEpoch;
  const t=paged()?historyDisplay.find(b.dataset.preview):store.findTurn(b.dataset.preview);if(!t)return;
  const index=Number(b.dataset.index),url=artifactURL(t,index);
  // 文件字节与错误同属发起时的会话实例；同 cid 重建也不能把旧内容贴到新 epoch。
  const belongs=()=>state.current?.id===cid&&state.selection===selection&&state.current.historyEpoch===epoch;
  const response=await fetch(url,{cache:'no-store'});if(!belongs())return;
  if(!response.ok){const error=await response.json();if(!belongs())return;throw new Error(messageError(error.reason))}
  const blob=await response.blob();if(!belongs())return;
  if(blob.size>300000)throw new Error('这个文件较大，请下载后查看。');
  let text;try{text=new TextDecoder('utf-8',{fatal:true}).decode(await blob.arrayBuffer());if(text.includes('\0'))throw new Error()}
  catch{if(!belongs())return;throw new Error('这是二进制文件，请下载后用对应软件打开。')}
  if(!belongs())return;
  const f=t.result.artifacts[index];currentPreview={cid,selection,epoch,url,name:(f.path||'产物').split(/[\\/]/).pop()};
  $('preview-title').textContent=currentPreview.name;$('preview-note').textContent='当前文件已与本轮回执校验；原交付副本有独立入口';
  $('preview-content').textContent=text;$('preview-dialog').showModal();
}

$('context-artifacts').addEventListener('click',safely(fileClick));$('download-preview').addEventListener('click',()=>{if(!currentPreview)return;const a=document.createElement('a');a.href=currentPreview.url;a.download=currentPreview.name;document.body.append(a);a.click();a.remove()});
document.querySelectorAll('[data-close]').forEach(b=>b.addEventListener('click',()=>b.closest('dialog').close()));
// 字体和可用宽度变化会改变自动换行；观察宽度，避免高度变化触发自身循环。
let composerWidth=0;
new ResizeObserver(([entry])=>{if(entry.contentRect.width!==composerWidth){composerWidth=entry.contentRect.width;resizeComposer()}}).observe($('composer'));
document.fonts.ready.then(resizeComposer);

// 常用选择直接呈现；创建/编辑/删除保留在明确的管理入口。
for(const id of ['workspace-select','header-workspace-select'])$(id).addEventListener('change',safely(async e=>{await selectWorkspace(e.target.value);renderSidebar()}));
$('manage-workspaces').addEventListener('click',openWorkspace);
$('quick-create-workspace').addEventListener('click',()=>{openWorkspace();showWorkspaceForm('create')});
$('workspace-search').addEventListener('input',renderWorkspaces);

// 会话级入口靠近输入框；供应商切换仍使用已发现的模型与原权限验证。
$('session-model-settings').addEventListener('click',openSettings);

// 快捷操作只转交既有入口；不持有任务状态，不隐式发送、取消或批准任务。
// 列表来自当前已加载会话，搜索不会增加网络轮询；打开其它对话仍由原作用域逻辑处理。
(()=>{
 const dialog=$('command-dialog'),input=$('command-search'),list=$('command-results');
 if(!dialog||!input||!list)return; // 兼容热更新期间仍在加载旧 HTML 的页面。
 let visible=[],cursor=0;
 function entries(){return [
  {label:'新建对话',hint:'当前工作区',run:()=>newConversation()},
  {label:'打开文件',hint:'文件路径或系统选择器',run:()=>{document.getElementById('view-code').click();$('open-code-path').focus()}},
  {label:'查看文件改动',hint:'当前工作区',run:()=>document.getElementById('view-code').click()},
  {label:'查看工具调用',hint:'当前会话',run:()=>{if($('tools-panel').hidden)$('tools-button').click()}},
  {label:'切换工作区',hint:'工作区管理',run:()=>$('manage-workspaces').click()},
  {label:'设置与阅读密度',hint:'字号、发送方式、模型',run:()=>$('settings-button').click()},
  ...state.conversations.map(c=>({label:c.title||'新会话',hint:state.workspaces.find(w=>w.id===c.workspaceId)?.name||'会话',run:()=>selectConversation(c.id)}))
 ];}
 function render(){const q=input.value.trim().toLocaleLowerCase();visible=entries().filter(c=>(c.label+' '+c.hint).toLocaleLowerCase().includes(q));cursor=0;
  list.innerHTML=visible.map((c,i)=>`<button type="button" data-command-index="${i}"><span>${esc(c.label)}</span><small>${esc(c.hint)}</small></button>`).join('')||'<p class="list-empty">没有匹配的操作或会话</p>';highlight();}
 function highlight(){list.querySelectorAll('button').forEach((b,i)=>b.classList.toggle('command-current',i===cursor));}
 async function run(index){const entry=visible[index];if(!entry)return;dialog.close();await entry.run();}
 function open(){if(document.querySelector('dialog[open]'))return;input.value='';render();dialog.showModal();input.focus();}
 // 顶栏换行后使用实际高度，避免窄屏面板和输入区互相遮挡。
 const topbar=document.querySelector('.topbar');
 if(topbar&&typeof ResizeObserver==='function')new ResizeObserver(()=>{
  document.body.style.setProperty('--top',Math.ceil(topbar.getBoundingClientRect().height)+'px');
 }).observe(topbar);
 $('command-button')?.addEventListener('click',open);input.addEventListener('input',render);
 list.addEventListener('click',safely(e=>{const b=e.target.closest('[data-command-index]');if(b)return run(Number(b.dataset.commandIndex))}));
 input.addEventListener('keydown',safely(e=>{if(e.isComposing)return;if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();cursor=(cursor+(e.key==='ArrowDown'?1:-1)+visible.length)%Math.max(1,visible.length);highlight();list.querySelector('.command-current')?.scrollIntoView({block:'nearest'});}else if(e.key==='Enter'){e.preventDefault();return run(cursor)}}));
 document.addEventListener('keydown',e=>{if(!e.isComposing&&(e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();open()}},true);
 // 面板切换只隐藏视图，编辑器、选区与未保存草稿仍由 workspace.js 持有。
 document.querySelectorAll('[data-detail-tab]').forEach(b=>b.addEventListener('click',()=>{
  if(b.dataset.detailTab==='files')$('view-code').click();else if($('tools-panel').hidden)$('tools-button').click();
 }));
 $('usage-instance-hit')?.addEventListener('click',()=>{usageScope='instance';$('usage-popover').showPopover();renderUsage()});
})();

window.angelosWorkspace=window.AngelosWorkspace.create({state,errors,esc,api,active,safely,notify,showError,workspace,
  chooseNativePath,readLocal,saveLocal,upsert,selectConversation,renderPending,resizeComposer,attach});
window.AngelosContext.create({state,$,errors,lastTurn,modelProvider,api});
applyPreferences();syncSidebarAccess();refresh();setInterval(()=>refresh(),2500);
