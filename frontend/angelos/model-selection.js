'use strict';
/* 模型目录为后端展示副本；state.model 由单一会话容器持有。
   保存代际与 cid 固定请求归属，拒绝跨保存边界的旧轮询；焦点中的下拉框不被刷新重建。
   入口 create 注入共享状态、请求和界面回调，本模块不创建执行器或推断模型能力。 */
window.AngelosModelSelection={
  create({state,$,esc,api,active,safely,notify,updateComposer,isBusy=()=>state.current?.turns.some(active)}){
// 模型目录属于后端；浏览器只持有展示副本。显示能力未知时不虚构可用档位。
const effortLabels={auto:'供应商默认',off:'关闭思考',minimal:'极低',low:'低',medium:'中',high:'高',xhigh:'更高',max:'最高'};
// 徽标只来自后端目录中的供应商元数据，仅作显示；选项值仍是真实模型 ID。
function modelBadgeText(model){const text=model?.badge?.text;return typeof text==='string'&&text.trim()?` [${text}]`:''}
function modelProvider(id){return state.model.catalog.providers.find(p=>p.id===id)}
function modelEfforts(providerId,modelId){const row=modelProvider(providerId)?.models.find(m=>m.id===modelId);return ['auto',...(row?.thinkingControl?['off',...(row.effortLevels||[])]:[])]}
function updateModelSelect(id,html,value,force=false){const el=$(id);if(!force&&document.activeElement===el)return;if(el.dataset.options!==html){el.innerHTML=html;el.dataset.options=html}el.value=value}
function fillEfforts(id,providerId,modelId,selected,force=false){const levels=modelEfforts(providerId,modelId);updateModelSelect(id,levels.map(v=>`<option value="${esc(v)}">${esc(effortLabels[v]||v)}</option>`).join(''),levels.includes(selected)?selected:'auto',force)}
// 未保存的供应商选择仅属于当前会话；轮询不能把用户正在选择的内容覆盖。
function modelDraftForCurrent(){return state.model.draft?.cid===state.current?.id?state.model.draft:null}
function modelSelectionForCurrent(){return modelDraftForCurrent()||state.current?.modelSettings||state.model.catalog.selected||{}}
function renderModelStatus(){const status=state.model.status?.cid===state.current?.id?state.model.status:null,el=$('session-model-status');el.hidden=!status;el.textContent=status?.text||'';el.classList.toggle('error',!!status?.error)}
function changeModelProvider(){
 if(!state.current||state.model.saving||state.sending||isBusy())return;
 const providerId=$('provider-select').value;
 if(providerId===(state.current.modelSettings||state.model.catalog.selected).providerId){state.model.draft=null;state.model.status=null}
 else{state.model.draft={cid:state.current.id,providerId,modelId:'',effort:'auto'};state.model.status={cid:state.current.id,text:'请选择该供应商的模型，选定后保存；当前尚未切换。'}}
 renderModelSelectors(false,true);updateComposer();
}
function renderModelSelectors(settings=false,force=false){
  const selected=modelSelectionForCurrent(),p=modelProvider(selected.providerId),busy=!state.current||isBusy()||state.model.saving||state.sending;
  const providerOptions=state.model.catalog.providers.map(v=>`<option value="${esc(v.id)}" ${!v.configured?'disabled':''}>${esc(v.label)}</option>`).join('');updateModelSelect('provider-select',providerOptions,selected.providerId||'',force);$('provider-select').disabled=!state.model.catalog.available||!!busy;
  // 保留会话绑定的名称；已撤下的选项只用于解释当前状态，不能再次保存。
  // 未发现目录或目录为空时不再用全局默认模型冒充本会话模型；没有来源就明确写未取得。
  const rows=p?.discovered?p.models:(p?.models?.length?p.models:[]);
  const withdrawn=!!(p?.discovered && selected.modelId && !rows.some(m=>m.id===selected.modelId));
  let placeholder='';
  if(!rows.length&&!withdrawn) placeholder=selected.modelId
    ?`<option value="${esc(selected.modelId)}">${esc(selected.modelId)} · 本会话模型目录未取得</option>`
    :'<option value="" disabled>本会话模型目录未取得</option>';
  else if(withdrawn) placeholder=`<option value="${esc(selected.modelId)}" disabled>${esc(selected.modelId)} · 已不在目录中，请另选</option>`;
  else if(modelDraftForCurrent()&&!selected.modelId) placeholder='<option value="" disabled>选择模型…</option>';
  const modelOptions=placeholder+rows.map(m=>`<option value="${esc(m.id)}">${esc(m.id+modelBadgeText(m))}</option>`).join('');
  // 选中值只能是本会话真实保存过的模型ID；不再回落到全局默认模型。
  updateModelSelect('model-select',modelOptions,selected.modelId||'',force);
  $('model-select').disabled=!state.model.catalog.available||!!busy;fillEfforts('effort-select',selected.providerId,selected.modelId,selected.effort,force);$('effort-select').disabled=!state.model.catalog.available||!!busy||!selected.modelId||withdrawn;
  if(settings){
    $('settings-provider').innerHTML=state.model.catalog.providers.map(v=>`<option value="${esc(v.id)}" ${!v.configured?'disabled':''}>${esc(v.label)}${!v.configured?' · 未配置密钥':''}</option>`).join('');$('settings-provider').value=selected.providerId||'';renderSettingsModels(selected.modelId,selected.effort);
  }
  renderModelStatus();$('apply-model').disabled=!state.model.catalog.available||!!busy;$('refresh-models').disabled=!state.model.catalog.available||state.model.saving;
}
function renderSettingsModels(modelId,effort){const pid=$('settings-provider').value,p=modelProvider(pid);$('settings-model').innerHTML=(p?.models||[]).map(m=>`<option value="${esc(m.id)}">${esc((m.name||m.id)+modelBadgeText(m))}</option>`).join('');if(modelId&&p?.models.some(m=>m.id===modelId))$('settings-model').value=modelId;fillEfforts('settings-effort',pid,$('settings-model').value,effort);$('model-capability-note').textContent=(modelEfforts(pid,$('settings-model').value).length>1?'档位来自供应商实际模型元数据。':'尚无可调档位信息，可刷新模型列表。')+' 未返回推理内容时不会补造。'}
async function applyModelSelection(data){
 const cid=state.current?.id;if(!cid||state.model.saving||state.sending||isBusy()||!data.modelId)return;
 // 保存开始和结束均推进代际，拒绝任何跨越保存边界的旧轮询响应。
 state.model.saving=true;state.model.revision++;state.model.draft={...data,cid};state.model.status={cid,text:'正在保存 '+data.modelId+'…'};
 renderModelSelectors(false,true);updateComposer();
 try{const result=await api('/conversations/'+encodeURIComponent(cid)+'/model',data);
  const c=state.conversations.find(c=>c.id===cid);if(c)c.modelSettings=result.models.selected;
  if(state.current?.id===cid){state.current.modelSettings=result.models.selected;state.model.catalog=result.models;state.model.status={cid,text:'已应用：'+result.models.selected.modelId};$('model-setting-status').textContent=state.model.status.text}
  notify('会话模型已保存，其他会话不受影响');return true;
 }catch(error){
  // 模型选择失败在原入口显示，不能冒充整个工作台连接中断。
  if(state.current?.id===cid){state.model.status={cid,text:data.modelId+'：'+error.message,error:true};$('model-setting-status').textContent=state.model.status.text}
  return false;
 }finally{state.model.saving=false;state.model.revision++;if(state.model.draft?.cid===cid)state.model.draft=null;renderModelSelectors(false,true);updateComposer()}
}
$('settings-provider').addEventListener('change',()=>renderSettingsModels());$('settings-model').addEventListener('change',()=>renderSettingsModels($('settings-model').value));
// 刷新只更新目录，保留当前未提交的模型/思考选择；失败在设置框内可见。
$('refresh-models').addEventListener('click',safely(async()=>{const pid=$('settings-provider').value,mid=$('settings-model').value,effort=$('settings-effort').value;$('refresh-models').disabled=true;$('model-setting-status').textContent='正在读取供应商模型列表…';try{state.model.catalog=(await api('/models/refresh',{providerId:pid})).models;renderSettingsModels(mid,effort);$('model-setting-status').textContent='模型列表已更新'}catch(error){$('model-setting-status').textContent=error.message;throw error}finally{$('refresh-models').disabled=false}}));
$('apply-model').addEventListener('click',safely(()=>applyModelSelection({providerId:$('settings-provider').value,modelId:$('settings-model').value,effort:$('settings-effort').value})));
$('model-select').addEventListener('change',safely(()=>applyModelSelection({providerId:modelSelectionForCurrent().providerId,modelId:$('model-select').value,effort:'auto'})));
$('effort-select').addEventListener('change',safely(()=>applyModelSelection({providerId:modelSelectionForCurrent().providerId,modelId:modelSelectionForCurrent().modelId,effort:$('effort-select').value})));
$('provider-select').addEventListener('change',changeModelProvider);

    return {modelProvider,modelDraftForCurrent,modelSelectionForCurrent,renderModelSelectors,
      changeModelProvider,applyModelSelection};
  }
};
