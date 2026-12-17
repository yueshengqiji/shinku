'use strict';
/* F 历史副本入口。这里只保存当前弹窗的短期观察，不声明任务成功或持有文件权限。
   原引用按 cid/turn/attempt/result_hash/index 绑定；GET 不归档，显式按钮才 POST {}。
   当前文件继续使用原 /artifacts 接口，两个来源之间绝不自动回退。 */
window.AngelosArtifactView={
  status(value){
    const reason=value?.reason;
    const labels={artifact_archive_incomplete:'副本保存尚未确认',artifact_archive_queue_full:'上次保存被队列拒绝，可再次尝试',
      artifact_archive_canceled:'上次副本保存已中止，可再次尝试',artifact_not_archived:'尚无可读取的原交付副本',
      artifact_unavailable:'原字节当前不可用于补建',artifact_changed_or_oversized:'当前字节与原回执不符或超限',
      artifact_store_capacity:'副本暂未保存：存储容量不足',artifact_store_busy:'副本存储当前忙碌',artifact_store_unavailable:'副本存储暂不可用',
      artifact_blob_unavailable:'历史副本字节不可用',artifact_blob_corrupt:'历史副本校验失败',
      host_authorization_denied:'当前无读取资格',artifact_access_denied:'当前无读取资格',artifact_authorization_unavailable:'暂时无法核对读取资格',
      artifact_reference_unavailable:'原交付引用不可用',artifact_reference_conflict:'原交付引用冲突',record_not_found:'所属会话已不可用'};
    return labels[reason]||(value?.downloadable===true&&value?.status==='archived'?'已保存原交付副本':reason?'副本状态：'+reason:'尚未确认副本状态');
  },
  create({state,$,api,esc,findTurn,safely,fetchFile=(url)=>fetch(url,{cache:'no-store',credentials:'same-origin'})}){
    let view=null,sequence=0;
    const denied=value=>['host_authorization_denied','artifact_access_denied','artifact_authorization_unavailable'].includes(value?.reason);
    const valid=v=>!!v&&view===v&&state.current?.id===v.cid&&state.selection===v.selection&&state.current.historyEpoch===v.epoch&&$('artifact-dialog').open;
    const base=v=>'/conversations/'+encodeURIComponent(v.cid)+'/artifact-history/'+encodeURIComponent(v.tid);
    const refPath=(v,r)=>base(v)+'/'+r.attempt+'/'+encodeURIComponent(r.result_hash)+'/'+r.index;
    const name=(v,r)=>{
      const t=findTurn(v.tid),result=t?.result;
      // 旧尝试清单没有文件名，禁止借当前同 index 的名字伪装历史文件。
      return result?.attempt===r.attempt&&result?.result_hash===r.result_hash?
        (result.artifacts?.[r.index]?.path||'产物').split(/[\\/]/).pop():`第 ${r.attempt} 次尝试 · 产物 ${r.index+1}`;
    };
    function clearPreview(){$('artifact-preview').textContent='';$('artifact-preview').hidden=true}
    function render(){
      const v=view;if(!valid(v))return;
      $('artifact-list').innerHTML=v.items.map((r,i)=>{
        const observed=r.latest||r.observation,blocked=denied(observed),code=observed?.reason;
        const retry=!blocked&&!['artifact_blob_corrupt','artifact_blob_unavailable','artifact_reference_conflict','record_not_found'].includes(code)&&observed?.downloadable!==true;
        return `<section class="archive-row"><strong>${esc(name(v,r))}</strong><p data-artifact-status="${i}">${esc(window.AngelosArtifactView.status(observed))}</p>${r.latest&&r.observation?.reason&&r.latest.reason!==r.observation.reason?`<small>上次保存观察：${esc(window.AngelosArtifactView.status(r.observation))}</small>`:''}<div class="task-actions"><button data-archive-action="describe" data-archive-index="${i}" ${v.busy?'disabled':''}>刷新副本状态</button><button data-archive-action="preview" data-archive-index="${i}" ${v.busy||blocked?'disabled':''}>查看原交付副本</button><button data-archive-action="download" data-archive-index="${i}" ${v.busy||blocked?'disabled':''}>下载原交付副本</button>${retry?`<button data-archive-action="archive" data-archive-index="${i}" ${v.busy?'disabled':''}>尝试保存原交付副本</button>`:''}</div></section>`;
      }).join('')||'<p>这轮尚无原交付引用。当前文件入口仍单独校验。</p>';
    }
    async function open(tid){
      const v={cid:state.current.id,tid,selection:state.selection,epoch:state.current.historyEpoch,sequence:++sequence,items:[],busy:true};view=v;
      $('artifact-title').textContent='原交付副本';$('artifact-list').textContent='正在读取交付引用…';$('artifact-note').textContent='每次打开或下载都会重新核对资格与字节；不会转而读取当前文件。';clearPreview();$('artifact-dialog').showModal();
      try{const result=await api(base(v));if(!valid(v))return;
        if(result.history?.schema_version!==1||!Array.isArray(result.history.items))throw new Error('交付引用格式不可用');
        v.items=result.history.items;
      }catch(error){if(valid(v))$('artifact-note').textContent=error.message}
      finally{if(valid(v)){v.busy=false;render()}}
    }
    async function action(index,operation){
      const v=view,r=v?.items[index];if(!valid(v)||!r||v.busy)return;
      v.busy=true;clearPreview();render();
      try{
        const result=await api(refPath(v,r)+(operation==='archive'?'/archive':''),operation==='archive'?{}:undefined);
        if(!valid(v))return;
        const item=result.artifact;
        if(item?.artifact_id!==r.artifact_id||item.task_id!==r.task_id||item.attempt!==r.attempt)throw new Error('交付副本身份不一致');
        r.latest=item;
        if(['preview','download'].includes(operation)){
          if(item.downloadable!==true){$('artifact-note').textContent=window.AngelosArtifactView.status(item);return}
          const response=await fetchFile('/angelos/api'+refPath(v,r)+'/download');
          if(!valid(v))return;
          if(!response.ok){const failure=await response.json();const error=new Error(window.AngelosArtifactView.status(failure));error.reason=failure.reason;throw error}
          const blob=await response.blob();if(!valid(v))return;
          if(operation==='preview'){
            if(blob.size>300000)throw new Error('这个副本较大，请下载后查看。');
            let text;try{text=new TextDecoder('utf-8',{fatal:true}).decode(await blob.arrayBuffer());if(text.includes('\0'))throw new Error()}catch{throw new Error('这是二进制副本，请下载后查看。')}
            if(!valid(v))return;$('artifact-preview').textContent=text;$('artifact-preview').hidden=false;
            $('artifact-note').textContent='已核对原交付副本；当前文件可能已变化或不存在。';
          }else{const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name(v,r);a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
        }
      }catch(error){if(valid(v)){if(error.reason)r.latest={downloadable:false,reason:error.reason};clearPreview();$('artifact-note').textContent=error.message}}
      finally{if(valid(v)){v.busy=false;render()}}
    }
    $('artifact-list').addEventListener('click',safely(e=>{const b=e.target.closest('[data-archive-action]');if(b)return action(Number(b.dataset.archiveIndex),b.dataset.archiveAction)}));
    $('artifact-dialog').addEventListener('close',()=>{view=null;clearPreview();$('artifact-list').textContent=''});
    return {open,select(){if(view&&(view.cid!==state.current?.id||view.selection!==state.selection||view.epoch!==state.current.historyEpoch))$('artifact-dialog').close()},
      html:turn=>turn.task_id?`<button class="text-button archive-open" data-artifact-history="${esc(turn.id)}">原交付副本 · 查看历次记录 ↗</button>`:''};
  }
};
