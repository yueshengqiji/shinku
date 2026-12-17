'use strict';
/* B 展示协议的只读解释器。执行、送达、核验各自保留事实来源；按钮提示不是授权。
   task attempt/revision 仅比较 B 投影，绝不与历史 row revision、SSE 或文件版本互换。 */
window.AngelosPresentation={
  read(turn){
    const p=turn?.presentation;
    if(!p)return null; // 没有 task_id 的准备阶段及旧宿主保留原展示。
    if(p.schema_version!==1||p.available!==true||p.task_id!==turn.task_id||!Number.isSafeInteger(p.attempt)||!Number.isSafeInteger(p.revision)||p.attempt<1||p.revision<1||p.version!==undefined&&p.version!==p.revision)
      return {...p,available:false,status:'unknown',allowed_actions:[]};
    return p;
  },
  newer(previous,next){
    if(!next)return previous;
    // 不可用观察不能借旧成功掩盖；恢复可用必须由外层请求代际保证是新的读取。
    if(!previous||next.available!==true||previous.available!==true)return next;
    if(previous.task_id!==next.task_id)return next;
    if(next.attempt<previous.attempt||next.attempt===previous.attempt&&next.revision<previous.revision)return previous;
    return next;
  },
  action(turn,name){
    const p=this.read(turn);
    if(!p)return null;
    return p.available?p.allowed_actions?.find(a=>a.action===name)||{allowed:false,reason:'task_state_unavailable'}:
      {allowed:false,reason:p.reason||'task_state_unavailable'};
  },
  label(turn,states){
    const p=this.read(turn);if(!p)return null;
    if(!p.available)return '任务状态暂不可核对';
    if(p.verification?.status==='reply_only')return p.status==='completed'?'答复已接受':'答复已接受 · '+(states[p.status]||p.status);
    // completed 与 partial 必须分开：partial 是“本轮已结束但并非全部完成”，
    // 否则同一轮头部会同时出现“本轮已结束”和下方“尚未完成”两套结论。
    if(p.status==='completed')return '本轮已结束';
    if(p.status==='partial')return '部分完成';
    return states[p.status]||p.status;
  },
  facts(turn,esc,states){
    const p=this.read(turn);if(!p)return '';
    if(!p.available)return `<p class="task-facts" role="status">任务状态暂不可核对 · ${esc(p.reason||'task_state_unavailable')}</p>`;
    const execution={completed:'已结束',partial:'部分完成',unverified:'已结束，待核验',canceling:'正在停止'};
    const delivery={not_recorded:'无外部送达记录',not_sent:'未发送',pending:'等待发送',sending:'发送中',sent:'已送达',failed:'发送失败',uncertain:'送达结果不确定',dry_run:'演练未发送',unknown:'送达状态未知',suppressed:'本次未发送'};
    const verdict={unknown:'核验状态未知',pending:'等待本次核验',not_verified:'尚未通过整项验收',reply_only:'答复已接受，整项未核验',verified:'整项验收通过',analysis_delivered:'分析已交付',partial:'部分条件获接受'};
    return `<div class="task-facts" aria-label="任务事实"><span>执行：${esc(execution[p.execution?.status]||states[p.execution?.status]||p.execution?.status||'未知')}</span><span>送达：${esc(delivery[p.delivery?.status]||'未知')}</span><span>核验：${esc(verdict[p.verification?.status]||'未知')}</span></div>`;
  }
};
