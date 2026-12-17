'use strict';
/* 轮次展示只解释既有宿主字段，不持有会话或改变任务状态。
   上游为注入的 state/活动快照；下游 messages.js 负责 DOM、选区与滚动。
   历史回执、答复交付与整项核验保留原有区别，当前文件仍使用原校验下载接口，历史副本交给 artifact-view.js。 */
window.AngelosTurnView={
  create({state,esc,states,time,active,activityDisplay,usageDisplay,messageError,questionDraft,turns=()=>state.current.turns,artifactDisplay=null}){
const presentation=window.AngelosPresentation;
const turnState=t=>presentation?.read(t)?.status||t.view?.status||t.stage;
// 分层结果只描述分析交付；证据是否核验另列，避免把正文交付写成全部事实通过。
const acceptanceLayers=t=>t.result?.verification?.layers||t.view?.verification?.layers||{};
// partial是执行状态，不能单凭它断言用户目标只完成一部分。
// 仅将宿主列出的缺项ID关联到具体要求；不从回答措辞猜测完成度。
function turnRemaining(t){
  if(turnState(t)!=='partial')return [];
  const requirements=t.result?.contract?.requirements||[];
  return [...new Set((t.result?.remaining||[]).map(id=>requirements.find(r=>r.id===id)?.description).filter(s=>typeof s==='string'&&s.trim()).map(s=>s.trim()))];
}
function turnLabel(t){const projected=presentation?.label(t,states);if(projected)return projected;const state=turnState(t),layers=acceptanceLayers(t);if(state==='partial')return turnRemaining(t).length?'部分完成':'本轮已结束';if(layers.policy==='conversation_reply')return '已回复';if(layers.policy==='agent_reply_delivery')return state==='completed'?'答复已交付':(t.view?.reason==='reply_delivered'?'答复已交付 · 未通过整项验收':(states[state]||state));return layers.policy==='ordinary_readonly_analysis'&&state==='completed'?'分析已交付':(states[state]||state)}
function remainingHTML(t){const rows=turnRemaining(t);return rows.length?`<div class="decision-record" aria-label="尚未完成事项"><strong>尚未完成</strong><ul>${rows.map(text=>`<li>${esc(text)}</li>`).join('')}</ul></div>`:'';}
function artifactURL(t,index){return '/angelos/api/conversations/'+state.current.id+'/artifacts/'+encodeURIComponent(t.id)+'/'+index}
function artifactsHTML(t){
  const artifacts=t.result?.artifacts||[],latest=new Map();
  artifacts.forEach((f,index)=>latest.set(f.path,{f,index}));
  return [...latest.values()].map(({f,index})=>`<div class="artifact-row"><span class="file-icon">FILE</span><button class="file-preview" data-preview="${esc(t.id)}" data-index="${index}"><strong>${esc((f.path||'产物').split(/[\\/]/).pop())}</strong><small>当前文件 · 本轮最后修改 · ${esc(f.bytes??'未知')} 字节 · 打开时校验</small></button><a class="text-button" href="${artifactURL(t,index)}" download>下载当前文件 ↧</a></div>`).join('')+(artifactDisplay?.html(t)||'');
}
function toolHTML(t){
  const events=t.result?.evidence||t.view?.done||[];
  if(!events.length&&!t.view&&!t.result?.budget)return '';
  const details={任务展示:presentation?.read(t),执行状态:turnLabel(t),核验:presentation?.read(t)?presentation.read(t).verification?.status||'unknown':acceptanceLayers(t).policy==='agent_reply_delivery'?'答复已交付，执行事实见工具回执；整项目标未核验':acceptanceLayers(t).policy==='conversation_reply'?'普通回复，不涉及行动验收':t.view?.verification?.verified?'硬条件已通过':'尚未通过',模型诊断:t.model_outputs||[],分层核验:acceptanceLayers(t),原因:t.view?.reason||'',剩余条件:t.result?.remaining||[],上下文:t.context_usage||{},预算:t.view?.budget||{}};
  return `<button class="tool-panel-link" data-show-tools="${esc(t.id)}">查看执行回执 ↗</button><details class="tool-detail" data-detail="${esc(t.id)}" ${state.preferences?.details?'open':''}><summary>执行详情</summary><div class="tool-output">${esc(JSON.stringify(details,null,2))}</div></details>`;
}
function reasoningHTML(t){
  const rows=activityDisplay?.reasoning(t)||t.reasoning||[];if(!rows.length)return '';
  const streaming=rows.some(r=>r.streaming),interrupted=rows.some(r=>['interrupted','incomplete'].includes(r.status));
  const returned=rows.filter(r=>r.returned&&r.text);
  const content=returned.length?returned.map((r)=>`<p class="reasoning-source">模型思考 · ${esc(r.model)}${r.streaming?' · 接收中':''}</p><pre>${esc(r.text)}${r.omitted_chars?`\n[展示省略 ${r.omitted_chars} 字符]`:''}</pre>`).join(''):streaming?'<p>正在接收模型响应，尚无可展示的推理字段…</p>':'<p>本轮供应商未返回可展示的推理字段。可在模型设置中查看或调整支持的思考档位。</p>';
  return `<details class="reasoning-detail" data-detail="reasoning-${esc(t.id)}" ${streaming?'open':''}><summary>模型推理<small>${streaming?'接收中':interrupted?'接收已中断':returned.length?'已返回 · 点击查看':'未返回'}</small></summary><div class="reasoning-content"><p class="reasoning-source">由模型供应商返回，供查看；不代表执行成功或事实核验。</p>${content}</div></details>`;
}
function progressHTML(t){
  const p=activityDisplay?.progress(t)||t.live_progress||(active(t)?{
    phase:t.stage==='preparing'?'preparing':'working',text:t.stage==='preparing'?'正在接收要求并准备执行。':'任务正在执行，正在连接进度记录。',events:[],totalEvents:0}:null);
  if(!p)return '';
  let updates=p.updates?.rows||[];
  const events=p.events||[];
  if(!active(t)&&!events.length&&!updates.length)return '';
  // 客户端降噪兜底：若后端 updates 为空但有 events，自动提取主要动作与报错，过滤只读探索
  if(!updates.length&&events.length){
    const filtered=[];
    for(const e of events){
      const text=e.text||'';
      const isErr=e.state==='error'||/退出码\s*[1-9]/.test(text)||text.includes('执行报错');
      const isAction=/^(?:应用文件修改|写入文件|修改文件|执行命令)/.test(text);
      if(isErr){
        filtered.push({id:e.id||'err_'+filtered.length,text:`[error] 报错提示：${text.replace(/：执行报错$/,'')}`,is_error:true});
      }else if(isAction){
        const prefix=text.startsWith('执行命令')?'[exec] ':'[patch] ';
        filtered.push({id:e.id||'act_'+filtered.length,text:`${prefix}${text.replace(/：已取得回执$/,'')}`,is_error:false});
      }
    }
    updates=filtered;
  }
  // 助手面向用户的进展与宿主状态、工具回执分别标识，不从日志伪造叙述。
  const entry=u=>{
    const isErr=Boolean(u.is_error||(typeof u.text==='string'&&(u.text.includes('[error]')||u.text.includes('🚨'))));
    const errClass=isErr?' task-update-error':'';
    return `<li class="task-update${errClass}" data-update="${esc(u.id)}"><span class="update-marker"></span>${typeof u.created==='number'&&Number.isFinite(u.created)?`<time class="update-time">${esc(new Date(u.created*1000).toLocaleTimeString('zh-CN',{hour12:false}))}</time>`:''}<div>${esc(u.text)}${u.omitted_chars?`<small>另有 ${u.omitted_chars} 字符，完整原文保留在执行详情。</small>`:''}</div></li>`;
  };
  const older=updates.slice(0,-8),recent=updates.slice(-8);
  const earlier=older.length?`<details class="earlier-updates" data-detail="updates-${esc(t.id)}"><summary>更早的进展记录</summary><ol>${older.map(entry).join('')}</ol></details>`:'';
  const comments=updates.length?`${earlier}<ol class="task-update-list">${recent.map(entry).join('')}</ol>`:'';
  const receiptRows=events.map(e=>`<li class="progress-event progress-${esc(e.state)}">${esc(e.text)}</li>`).join('');
  const receipts=events.length?`<details class="progress-receipts" data-detail="receipts-${esc(t.id)}"><summary>工具执行记录</summary><ol class="progress-events">${receiptRows}</ol></details>`:'';
  const message=state.online?p.text:'连接中断，保留最后一次进展，正在等待重新连接。';
  const status=active(t)?`<div class="progress-current" role="status"><span class="progress-dot"></span>${esc(message)}</div>`:'';
  return `<section class="task-updates ${active(t)?'is-running':'is-finished'}" aria-label="任务进展" data-detail="commentary-${esc(t.id)}"><div class="progress-heading"><strong>过程</strong><small>${active(t)?'执行中':'已结束'}</small></div>${p.updates?.omitted?'<p class="update-omitted">较早记录已折叠，原文保留。</p>':''}${comments}${status}${receipts}</section>`;
}
function snapshotHTML(t){
  const p=activityDisplay?.progress?.(t)||t.live_progress, s=p?.snapshot;
  if(!s || s.turn_id!==t.id || s.task_id!==t.task_id)return '';
  const shown=presentation?.read(t);
  if(shown && (!shown.available || shown.attempt!==s.attempt || shown.revision!==s.revision))return '';
  const fields=(row,keys)=>keys.filter(k=>row?.[k]!=null).map(k=>esc(k)+'='+esc(JSON.stringify(row[k]))).join(' · ');
  const ledger=s.progress_ledger;
  const lines=[
    fields(s,['workbench_stage','ledger_status','view_status','stop_reason','worker_active','awaiting_answer']),
    fields(s.last_receipt,['id','name','status','executed','path','start_line','end_line','reused_read']),
    [fields(s,['patch_receipts']),fields(ledger,['stalled']),fields(ledger?.last_event,['tool','new_evidence','progress'])].filter(Boolean).join(' · '),
    fields(s.receipt_projection,['included_previews','duplicate_lines','preview_tokens_estimate','input_tokens_estimate']),
    fields(s.model_plan,['current','next','blocker'])
  ];
  const connection=activityDisplay?.connectionNote?.(t)||(state.online===false?'连接中断，显示最后取得的快照。':'');
  return `<section class="task-updates" aria-label="任务快照"><strong>任务快照</strong>${connection?'<p role="status">'+esc(connection)+'</p>':''}${lines.filter(Boolean).map(v=>'<div>'+v+'</div>').join('')}<details data-detail="snapshot-${esc(t.id)}"><summary>原始字段 · rev ${esc(s.revision)}</summary><pre>${esc(JSON.stringify(s,null,2))}</pre></details></section>`;
}
function taskOverviewHTML(t){
  // B 不可用时不再拿旧进度工作卡宣称成功；原回执仍可在执行详情单独查看。
  if(presentation?.read(t)?.available===false)return '';
  const o=(activityDisplay?.progress(t)||t.live_progress)?.overview;
  if(!o)return '';
  const verdicts={reply_delivered:'答复已交付 · 执行结果见回执',verified:'执行验收通过',analysis_delivered:'分析已交付',partial:'部分结果获接受',not_verified:'尚未通过整项验收',pending:'等待当前尝试的验收'};
  const checks={satisfied:'已核验',missing:'尚未满足',pending:'待核验'};
  // 工作卡仅解释宿主回执；保留原控制按钮，不从展示状态自动恢复或执行任务。
  const rows=(o.checks||[]).map(r=>`<li><span class="task-check-${esc(r.state)}">${esc(checks[r.state]||'待核验')}</span><span>${esc(r.description||r.id)}</span></li>`).join('');
  // 有效回执也可能记录失败退出；进程、回执和用户目标各自显示。
  const receiptRows=(o.receiptChecks||[]).map(r=>{
    const process=r.process;
    const outcome=process?.receipt_authenticated!==true?'':process.command_succeeded===true?'命令成功退出':
      Number.isInteger(process.returncode)&&process.returncode!==0?'命令失败退出':'命令成功未确认';
    const detail=outcome?`${outcome}（进程 ${esc(process.status)}，退出码 ${esc(process.returncode??'未知')}）；`:'';
    return `<li><span>${esc(r.tool)} · ${esc(r.execution_status)}</span><small>${detail}${r.executed===false?'未执行':r.receipt_valid===true?'回执重验有效':r.receipt_valid===false?'回执核验未通过':'回执未独立核验'}</small></li>`;
  }).join('');
  const goals={verified:'已通过整项验收',partial:'仅部分条件获核验',pending:'等待当前尝试的验收',
    unknown:'无法确认当前验收状态',not_verified:'尚无整项验收通过的记录'};
  // 旧服务尚未提供独立字段时，只沿用既有的明确验收状态。
  const goal=o.goalVerification||(Object.hasOwn(goals,o.verification)?o.verification:'not_verified');
  const files=(o.files||[]).map(f=>`<li><span>${esc(f.name)}</span><small>${f.state==='receipt_valid'?'当时回执有效':'文件结果待核实'}</small></li>`).join('');
  const uncertain=o.status==='unknown'||o.status==='conflict';
  const next=o.cancelRequested&&o.workerActive?'停止请求已提交，仍在等待操作退出；已发生的改动保留。':
    uncertain?'当前运行状态无法确认，请先查看错误与过程记录。':
    ['failed','blocked','waiting_user','partial','canceled'].includes(o.status)?'可补充要求或使用下方「继续任务」；恢复仍会检查权限和执行状态。':
    o.report==='not_recorded'&&o.verification==='verified'?'执行已有验收结果，但还没有归档答复正文。':'查看下方正文、工具详情和可用产物。';
  return `<details class="task-overview" data-detail="overview-${esc(t.id)}"><summary>任务工作卡<small>${esc(verdicts[o.verification]||'状态待核对')}</small></summary><div class="task-overview-body"><p>${state.online?'当前':'上次读取的'}执行状态：${esc(o.verification==='reply_delivered'?'本轮已结束':states[o.status]||o.status)} · 第 ${o.attempt} 次尝试</p><p>答复正文：${o.report==='available'?'已归档（不等于外部送达）':'尚无当前尝试的归档正文'}</p><p>用户目标：${esc(Object.hasOwn(goals,goal)?goals[goal]:goals.unknown)}</p>${o.verification==='analysis_delivered'?`<p>${o.answerEvidence==='verified'?'分析证据已核验。':'分析中的观点或引用仍须结合正文限制判断。'}</p>`:''}${receiptRows?`<h4>实际工具回执</h4><ul class="task-files">${receiptRows}</ul><p>回执只说明所列调用；用户目标的验收状态见上方。</p>`:''}${rows?`<h4>目标与核验</h4><ul class="task-checks">${rows}</ul>`:''}${o.omittedChecks?`<p>另有 ${o.omittedChecks} 项，请查看执行详情。</p>`:''}${files?`<h4>本次执行关联的文件记录</h4><ul class="task-files">${files}</ul><p class="task-note">来自本次工具回执；不是当前磁盘差异，也不包含对外部编辑的归因。</p>`:''}${o.omittedFiles?`<p>另有 ${o.omittedFiles} 条文件记录，请查看工具详情。</p>`:''}${o.reason&&o.reason!=='reply_delivered'?`<p class="decision-record">${esc(messageError(o.reason))}</p>`:''}<p class="task-next">${esc(next)}</p></div></details>`;
}
// 回复正文里的路径链接：只把“当前工作区内存在的文本文件路径”渲染成按钮，其余保持纯文本。
// 判定从保守出发——绝对路径须以当前工作区根开头，正文若含 ~/、..、file:// 等写法一律不识别；
// 点击后交给 workspace.js 的 openPath 做最终换算与越界校验，本函数不新增任何读取接口。
function replyHTML(turn){
 const text=turn.reply||turn.result?.verified_answer?.text||turn.result?.execution_report?.text||'';
 if(!text)return '';
 const workspacePath=state.workspaces.find(w=>w.id===state.current?.workspaceId)?.path||'';
 // 允许的前置分隔符：行首、空白、常见中英文括号/引号；分隔符本身仍按纯文本输出。
 const lead='(^|[\\s(\\[\\u3000\u300a\u300c\u201c`\'\uff08])';
 // 路径候选：以 / 开头的绝对路径，或带扩展名的文件名/相对路径；字符集不含引号、尖括号、反引号，
 // 因此不可能把引号/尖括号带进属性值，从源头上避免了属性逃逸。
 const pattern=new RegExp(lead+'((?:\\/(?:[A-Za-z0-9_.\\-]+))+|(?:[A-Za-z0-9_.\\-]+\\/)*[A-Za-z0-9_\\-][A-Za-z0-9_.\\-]*)`?','g');
 // 纯数字/纯版本号的候选（如 v1.2）和域名式写法不是文件路径，不识别。
 const notFile=/^[vV]?\d+(\.\d+)+$/;
 const unsafe=/(^|\/)(\.\.|~)(\/|$)/;
 let out='',cursor=0,match;
 while((match=pattern.exec(text))){
  const raw=match[2],start=match.index+match[1].length;
  // 尾部的句点不是路径的一部分（“见 src/a.py.” 里的句号）。
  const candidatePath=raw.replace(/[.]+$/,'');
  const looksLikeFile=/\.[A-Za-z0-9]{1,8}$/.test(candidatePath);
  const insideWorkspace=workspacePath&&(candidatePath.startsWith(workspacePath+'/')||!candidatePath.startsWith('/'));
  if(!looksLikeFile||notFile.test(candidatePath)||unsafe.test(candidatePath)||!insideWorkspace){pattern.lastIndex=start+1;continue}
  out+=esc(text.slice(cursor,start));
  // 按钮只携带路径字符串，不携带动作或权限；点击行为由 workspace.js 的既有校验决定。
  out+=`<button class="path-link" type="button" data-open-path="${esc(candidatePath)}" title="在右侧文件栏打开 ${esc(candidatePath)}">${esc(candidatePath)}</button>`;
  cursor=start+raw.length;
 }
 if(!cursor)return `<p class="message-text">${esc(text)}</p>`;
 return `<p class="message-text">${out}${esc(text.slice(cursor))}</p>`;
}
// 问题内容来自宿主waiting_user结果，草稿只留当前浏览器；回答按钮绑定问题ID。
function actionButton(t,action,label,primary=false){
 const permission=presentation?.action(t,action),disabled=permission?.allowed===false;
 return `<button ${primary?'class="primary"':''} data-control="${action}" data-turn="${esc(t.id)}" ${disabled?'disabled':''} title="${esc(disabled?messageError(permission.reason):'提交时重新核对任务状态和权限')}">${label}</button>`;
}
function questionHTML(t){
 const q=t.question;
 if(q.deferred)return `<section class="question-card"><strong>等待主管 · 已暂存</strong><p class="message-text">${esc(q.text)}</p>${actionButton(t,'undefer','现在回答')}${actionButton(t,'cancel','取消任务')}</section>`;
 return `<section class="question-card" aria-label="等待主管回答"><strong>等待主管</strong><p class="message-text">${esc(q.text)}</p><p class="question-note">${q.answer_received?'回答已保存，但恢复尚未获准。核对提示原因后可重试继续。':'已暂停执行，等待不消耗模型请求。回答后会核对当前状态再继续。'}</p><textarea rows="2" maxlength="12000" ${q.answer_received?'readonly':''} data-question-answer="${esc(q.id)}" aria-label="回答 Angelos 的问题" placeholder="输入你的决定，或说明已完成的操作…">${esc(q.answer_received?q.answer_text:questionDraft(q.id))}</textarea><div class="task-actions">${actionButton(t,'answer',q.answer_received?'重试继续':'回答并继续',true)}${actionButton(t,'defer','稍后回答')}${actionButton(t,'cancel','取消任务')}</div></section>`;
}
function questionHistoryHTML(t){
 const rows=(t.questions||[]).filter(q=>q.id!==t.question?.id);
 return rows.length?`<details class="question-history" data-detail="questions-${esc(t.id)}"><summary>此前提问 · ${rows.length}</summary>${rows.map(q=>`<p class="message-text">${esc(q.text)}</p>`).join('')}</details>`:'';
}
function html(){
  return turns().map(original=>{
    const t={...original,presentation:activityDisplay?.presentation?.(original)||original.presentation};
    const turnStatus=turnState(t), result=t.result||{};
    const supplements=(t.supplements||[]).map((s,i)=>`<article class="message user" data-message="supplement-${esc(t.id)}-${i}"><div class="message-head"><span class="avatar">X</span><strong>主管 · 补充</strong><time>${esc(time(s.created))}</time></div><div class="message-body"><p class="message-text">${esc(s.text)}</p></div></article>`).join('');
    const report=t.reply||result.verified_answer?.text||result.execution_report?.text||'';
    const layers=acceptanceLayers(t),reason=t.read_error||t.error||(t.question&&t.question_error_id===t.question.id?t.question_error:'')||(t.question?'':(layers.analysis_delivery==='delivered'||['conversation_reply','agent_reply_delivery'].includes(layers.policy)?'':t.view?.reason));
    const progress=snapshotHTML(t)+(t.question?'':progressHTML(t)+taskOverviewHTML(t));
    const reply=t.question?'':report||(progress&&active(t)?'':t.stage==='preparing'?'正在理解这条要求…':states[turnStatus]||turnStatus);
    const retry=['failed','interrupted'].includes(t.stage)&&!t.task_id?`<div class="task-actions"><button data-retry="${esc(t.id)}">重新编辑并发送</button></div>`:'';
    const controls=t.question?questionHTML(t):t.task_id&&!active(t)&&['failed','blocked','waiting_user','partial','canceled','unknown'].includes(turnStatus)?`<div class="task-actions">${actionButton(t,'resume','继续任务')}${actionButton(t,'supplement','将输入补充到此任务')}</div>`:'';
    return `<article class="message user" data-message="user-${esc(t.id)}"><div class="message-head"><span class="avatar">X</span><strong>主管</strong><time>${esc(time(t.created))}</time></div><div class="message-body"><p class="message-text">${esc(t.text)}</p>${t.attachments?.length?`<div class="message-attachments">${t.attachments.map(id=>`<span class="label">${esc(state.current.attachments.find(a=>a.id===id)?.name||'附件')}</span>`).join('')}</div>`:''}</div></article>${supplements}<article class="message agent" data-message="agent-${esc(t.id)}"><div class="message-head"><span class="avatar">A</span><strong class="blue">Angelos</strong><small>${esc(turnLabel(t))}</small></div><div class="message-body">${t._outsidePage?'<p class="outside-page-note">页外目标 · 独立读取，未改变当前搜索结果</p>':''}${presentation?.facts(t,esc,states)||''}${progress}${reasoningHTML(t)}${reply?'<div class="result-heading">结果</div>'+replyHTML(t):''}${remainingHTML(t)}${layers.analysis_delivery==='delivered'?`<p class="decision-record">${esc(layers.answer_evidence==='verified'?'证据核验已通过。':layers.warning||'部分观点或引用待核实。')}</p>`:''}${reason?`<p class="decision-record">${esc(messageError(reason))}</p>`:''}${toolHTML(t)}${artifactsHTML(t)}${questionHistoryHTML(t)}${controls}${retry}${usageDisplay.turnHTML(t.id)}</div></article>`;
  }).join('');
}
return {html,artifactURL,artifactsHTML,turnState,turnLabel,progressHTML,taskOverviewHTML,replyHTML,toolHTML,reasoningHTML};
  }
};
