'use strict';
/* A2 页面请求编排；唯一 cache/details/pins 位于 session-state.state.history。
   /turns 的 epoch/revision 属于服务器原文快照，只作独立目标观察，不写入 A2 records。
   B 动态投影仍独立比较任务版本；无关元信息更新不废弃目标读取。模型输入仍由宿主读取。 */
window.AngelosHistoryController={
  create({store,api,changed=()=>{},operator=window.AngelosHistory,presentation=window.AngelosPresentation}){
    const {state,adopt,deletedConversations}=store;
    const path=id=>'/conversations/'+encodeURIComponent(id);
    const current=h=>state.history===h&&state.selection===h.selection&&!deletedConversations.has(h.cache.cid);
    function create(cid,selection,query=''){
      return {cache:operator.create({cid,query}),selection,details:new Map(),detailRequests:new Map(),pins:new Set(),
        attachments:[],observedEpoch:null,missing:new Map(),busy:{page:false,changes:false},sequence:0,detailError:null};
    }
    // 条件观察只能引用 state.history 已持有的同版原文；查询墓碑不是原文，不能作基底。
    // details 与 records 都由本会话持有，不另建一份长期正文缓存。
    function original(h,id){
      const row=h.cache.records.get(id),detail=h.details.get(id);
      const candidates=[detail,row&&!row.deleted?{turn:row.turn,epoch:h.cache.epoch,revision:row.revision}:null]
        .filter(value=>value?.epoch===h.cache.epoch&&value.turn?.id===id&&Number.isSafeInteger(value.revision));
      return candidates.sort((a,b)=>b.revision-a.revision)[0]||null;
    }
    function knownTurn(h,id){
      const row=h.cache.records.get(id),observed=h.details.get(id),missing=h.missing.get(id);
      const detail=observed?.epoch===h.cache.epoch?observed:null;
      if(missing?.epoch===h.cache.epoch){
        if(!row||row.revision<=missing.revision)return undefined;
        h.missing.delete(id);
      }
      if(!row||row.deleted)return detail?.turn;
      const turn=row.turn;
      if(!detail||(detail.turn.task_id??null)!==(turn.task_id??null))return turn;
      // 原文只取 A2 行。精确观察只补实时字段；B 版本独立比较，旧页不压回新任务投影。
      const chosen=row.revision>detail.revision&&(turn.presentation?.available===false||detail.turn.presentation?.available===false)?turn.presentation:presentation.newer(turn.presentation,detail.turn.presentation);
      return {...turn,presentation:chosen,
        ...(row.revision<=detail.revision?{live_progress:detail.turn.live_progress,context_usage:detail.turn.context_usage,
          stage:detail.turn.stage,view:detail.turn.view,question:detail.turn.question,questions:detail.turn.questions,
          task_binding:detail.turn.task_binding,read_error:detail.turn.read_error,
          question_error:detail.turn.question_error,question_error_id:detail.turn.question_error_id}:{} )};
    }
    function publish(h){
      if(!current(h)||state.current?.id!==h.cache.cid||!h.cache.conversation)return;
      const selected=state.current.modelSettings;
      const turns=operator.items(h.cache).map(row=>knownTurn(h,row.turn_id)).filter(Boolean);
      adopt({...h.cache.conversation,summary:h.cache.summary,historyEpoch:h.cache.epoch,turns,modelSettings:selected},h.attachments);
      changed();
    }
    async function read(h,kind){
      if(!current(h)||h.busy[kind])return false;
      const token=operator.request(h.cache,kind);if(!token)return false;
      h.busy[kind]=true;changed();
      const query=new URLSearchParams({limit:'50',q:token.query});
      if(kind==='page')query.set('order',token.order);else query.set('since',token.since);
      if(token.cursor)query.set('cursor',token.cursor);
      try{
        const value=await api(path(token.cid)+'/history'+(kind==='changes'?'/changes':'')+'?'+query);
        if(!current(h))return false;
        const result=kind==='page'?operator.applyPage(h.cache,token,value):operator.applyChanges(h.cache,token,value);
        if(result.accepted&&h.observedEpoch!==h.cache.epoch){
          // 首屏重取确认的是新会话实例：旧精确原文、手选目标与404观察不能跨 epoch 复用。
          if(h.observedEpoch!==null){h.details.clear();h.detailRequests.clear();h.pins.clear();h.missing.clear()}
          h.observedEpoch=h.cache.epoch;
        }
        publish(h);return result.accepted;
      }catch(error){if(current(h)){operator.reject(h.cache,token,error.reason||'history_request_failed');publish(h)}return false}
      finally{h.busy[kind]=false;if(current(h))changed()}
    }
    async function open(cid,selection){
      const h=create(cid,selection);state.history=h;
      const [accepted,files]=await Promise.all([read(h,'page'),api(path(cid)+'/attachments')]);
      if(!current(h))return null;
      if(!accepted){const error=new Error('历史记录读取失败，请重新进入会话。');error.reason=h.cache.error?.reason;throw error}
      h.attachments=files.attachments;return h;
    }
    function install(h,modelSettings){
      if(!current(h))return false;
      adopt({...h.cache.conversation,summary:h.cache.summary,historyEpoch:h.cache.epoch,turns:operator.items(h.cache).map(row=>row.turn),modelSettings},h.attachments);
      return true;
    }
    async function detail(id,{pin=false,force=false,full=false}={}){
      const h=state.history;if(!h||!current(h)||state.current?.id!==h.cache.cid||!id||['reload_required','missing'].includes(h.cache.status))return null;
      if(pin)h.pins.add(id);
      if(!force&&!full&&h.details.get(id)?.epoch===h.cache.epoch){publish(h);return knownTurn(h,id)}
      const token={sequence:++h.sequence,generation:h.cache.generation,epoch:h.cache.epoch,
        base:full?null:original(h,id)};
      h.detailRequests.set(id,token);
      try{
        const condition=token.base?'?'+new URLSearchParams({if_epoch:token.base.epoch,if_revision:String(token.base.revision)}):'';
        const result=await api(path(h.cache.cid)+'/turns/'+encodeURIComponent(id)+condition);
        if(!current(h)||h.detailRequests.get(id)!==token||token.generation!==h.cache.generation||
          token.epoch!==h.cache.epoch)return null;
        if(result.epoch!==h.cache.epoch||!Number.isSafeInteger(result.revision)||result.revision<0){
          h.detailError={id,reason:'turn_cursor_expired'};changed();return null;
        }
        const row=h.cache.records.get(id),previous=h.details.get(id);
        if(result.revision<(row?.revision??0)||result.revision<(previous?.revision??0))return null;
        let turn=result.turn;
        const base=original(h,id),fields=['task_id','view','question','task_binding','read_error','presentation','live_progress'];
        if(result.unchanged===true){
          // 响应省略原文时，先校验本次请求和当前仍持有的同版基底；不能拼接更老正文。
          // 缺基底/坏响应只留下明确错误；调用者可 full:true 完整重取，不重置整个会话。
          const observation=result.observation;
          if(!token.base||!base||token.base.epoch!==result.epoch||token.base.revision!==result.revision||
            base.epoch!==result.epoch||base.revision!==result.revision||result.turn_id!==id||
            !observation||Array.isArray(observation)||!fields.every(key=>Object.hasOwn(observation,key))||
            observation.task_id!==(base.turn.task_id??null)){
            const error=new Error('精确观察缺少同版原文，请重新读取');error.reason='turn_observation_base_missing';throw error;
          }
          turn={...base.turn,...Object.fromEntries(fields.map(key=>[key,observation[key]]))};
        }
        if(turn?.id!==id)throw new Error('精确轮次身份不一致');
        // B 的任务版本独立于原文版本；同版原文上的迟到任务投影不能压回较新观察。
        if(base&&(base.turn.task_id??null)===(turn.task_id??null)){
          const chosen=presentation.newer(base.turn.presentation,turn.presentation);
          if(chosen===base.turn.presentation&&chosen!==turn.presentation)turn={...turn,presentation:chosen,
            ...Object.fromEntries(['view','question','task_binding','read_error','live_progress'].map(key=>[key,base.turn[key]]))};
        }
        h.missing.delete(id);h.details.set(id,{turn,revision:result.revision,epoch:result.epoch});h.detailError=null;
        publish(h);return turn;
      }catch(error){
        if(current(h)&&h.detailRequests.get(id)===token&&token.generation===h.cache.generation&&token.epoch===h.cache.epoch){
          if(['turn_not_found','record_not_found'].includes(error.reason)){
            // 这是精确读取确认的真实不存在，区别于搜索 delete；保留查询墓碑，撤下旧目标。
            h.details.delete(id);h.pins.delete(id);h.missing.set(id,{epoch:h.cache.epoch,revision:h.cache.metadataRevision});publish(h);
          }
          h.detailError={id,reason:error.reason||'turn_read_failed'};changed();
        }
        return null;
      }finally{if(h.detailRequests.get(id)===token)h.detailRequests.delete(id)}
    }
    async function targets(){
      const h=state.history;if(!h||!current(h))return;
      const summary=h.cache.summary||{},ids=new Set([summary.activeTurn?.turnId,summary.latestTurn?.turnId,...h.pins].filter(Boolean));
      // 自动只精确读取运行/最新及手选目标；其余待答由完整摘要列入口，点击时读取。
      for(const id of ids){if(!current(h))break;await detail(id,{force:true})}
    }
    async function sync(){
      const h=state.history;if(!h||!current(h)||h.busy.changes)return;
      // 固定 U 所有批次完整合并后，纯合并器才推进 sync；暂时失败保留同一批次游标。
      do{if(!await read(h,'changes'))return}while(current(h)&&h.cache.changes);
      if(current(h))await targets();
    }
    async function reload(query=state.history?.cache.query||''){
      const h=state.history;if(!h||!current(h))return;
      operator.reset(h.cache,{query});h.detailRequests.clear();h.busy={page:false,changes:false};
      // 查询改变不取消任务，也不清草稿、手选目标、附件或问题输入。
      if(await read(h,'page'))await targets();
    }
    function turns(){
      const h=state.history;if(!h||!current(h))return state.current?.turns||[];
      const rows=[...(state.current?.turns||[])],loaded=new Set(rows.map(t=>t.id));
      for(const id of h.pins){const turn=knownTurn(h,id);if(turn&&!loaded.has(id))rows.push({...turn,_outsidePage:true})}
      return rows;
    }
    function tools(){
      const rows=turns(),h=state.history;if(!h)return rows;
      const ids=new Set(rows.map(t=>t.id));
      for(const [id] of h.details){if(!ids.has(id)){const t=knownTurn(h,id);if(t)rows.push(t)}}
      return rows;
    }
    return {open,install,sync,targets,detail,reload,more:()=>state.history?read(state.history,'page'):false,publish,turns,tools,
      find:id=>state.history?knownTurn(state.history,id):store.findTurn(id)};
  }
};
