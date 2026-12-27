'use strict';
const el = id => document.getElementById(id);
const form = el('record');
const times = ['elapsed_s','contact_s','detached_s','hold_s','failure_s','assistance_s'];
const observations = ['target_correct','grasped','detached','dropped'];
const names = {operator:'操作者', batch:'复位批次', site:'静态起点', target:'目标销钉', skill:'本次技能', initial:'起始状态', criterion:'本次达标判据', outcome:'单项技能结果', assistance:'人工介入', failure:'首个问题', elapsed_s:'实测耗时（选填）',
  time_origin:'统一计时起点及依据', contact_s:'首次接触', detached_s:'完全脱离时刻', hold_s:'脱离后连续持有时长', failure_s:'首个问题时刻', assistance_s:'首次介入时刻',
  target_correct:'目标正确', grasped:'曾夹住', detached:'完全脱离', dropped:'曾掉落', review_source:'主要核验依据（选填）',
  phone:'手机录像编号 / 时段（选填）', log_ref:'运行日志目录（选填）', notes:'现场备注', reason:'修订原因', editor:'记录人', registered:'登记时间', finished:'首次记录结果', episode_id:'试次编号', checkpoint_step:'计划模型步数'};
const actions = {register:'登记试次', finish:'记录结果', revise:'修订记录'};
const guides = {
  pi05:'观察目标、夹持、完全脱离和连续持有。首批先测时长，未知就留空，正式标准待定。',
  advance:'从已夹住的状态继续，区分拔取进展、停滞和滑脱。',
  regrasp:'说明空抓或滑脱后，重新建立有效夹持的独立判据。',
  check:'说明希望辨别哪种状态。事后记录反馈是否有用、检查是否改变夹持。',
  realign:'注明重新对准的可核验位置标准，和后续是否拔出分开记录。'
};
let state, active, editing, sending=false, toastID, dirty=false;
function h(value) {
  return String(value ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function label(key,value){
  if(times.includes(key)&&value!=null) return value+' 秒';
  return state.options[key]?.[value] ?? value ?? '—';
}
function toast(message) {
  el('toast').textContent=message;
  el('toast').hidden=false;
  clearTimeout(toastID);
  toastID=setTimeout(()=>{el('toast').hidden=true},3400);
}
function showStats() {
  const s=state.summary;
  el('metrics').innerHTML=[['已执行',s.attempts],['无介入达标',s.unassisted_pass],['人工介入',s.assisted],['结果未知',s.unknown],['未执行',s.unused],['待补结果',s.open]].map(([a,b])=>'<div class="metric"><small>'+a+'</small><b>'+b+'</b></div>').join('');
  el('skills').innerHTML=Object.entries(state.by_skill).map(([key,x])=>'<div class="skill-row"><div class="meta-line"><span>'+h(label('skill',key))+'</span><b><span class="success">'+x.unassisted_pass+'</span> / '+x.attempts+'</b></div><progress max="'+(x.attempts||1)+'" value="'+x.unassisted_pass+'" aria-label="'+h(label('skill',key))+'无介入达标占比"></progress></div>').join('');
}
function field(key,value='',size='',placeholder='',optional=false,options=state.options[key]) {
  const attrs=' name="'+key+'" '+(optional?'':'required')+' ';
  let contents;
  if (options) {
    contents='<select'+attrs+'><option value="">'+(optional?'留空':'请选择')+'</option>'+Object.entries(options).map(([id,name])=>'<option value="'+id+'" '+(value===id?'selected':'')+'>'+h(name)+'</option>').join('')+'</select>';
  } else if (key==='notes'){
    contents='<textarea rows="2" maxlength="2000" placeholder="'+h(placeholder)+'"'+attrs+'>'+h(value)+'</textarea>';
  } else {
    const max={operator:80,site:80,batch:80,editor:80,phone:500,log_ref:500}[key]||240;
    contents='<input'+attrs+(times.includes(key)?'type="text" inputmode="decimal" maxlength="24"':'type="text" maxlength="'+max+'"')+' value="'+h(value)+'" placeholder="'+h(placeholder)+'">';
  }
  return '<label class="'+size+'">'+h(names[key])+contents+'</label>';
}
function picks(key,value) {
  const group=Object.entries(state.options[key]).map(([id,name])=>'<label class="choice"><input type="radio" required name="'+key+'" value="'+id+'" '+(id===value?'checked':'')+'><span>'+h(name)+'</span></label>').join('');
  return '<fieldset><legend>'+h(names[key])+'</legend><div class="picks">'+group+'</div></fieldset>';
}
function setup(row){
  return field('operator',row.operator,'third','姓名或工号')+field('batch',row.batch,'third','例如 B01')+field('site',row.site,'third','例如 S1')+
    (editing?'':'<div class="shortcut"><button type="button" id="firstTrial" class="quiet">选好左上和抓取并拔出</button><span>起点与状态需现场核对</span></div>')+
    picks('target',row.target)+picks('skill',row.skill)+field('initial',row.initial)+
    field('criterion',row.criterion,'','登记前先约定怎样算本项达标')+
    '<p class="hint" id="guide">'+h(guides[row.skill]||'选择技能后查看判据提示。')+'</p>';
}
function seconds(text){
  const s=text.trim().replace('：',':');
  if(!s) return null;
  const clock=s.match(/^(\d+):([0-5]\d(?:\.\d+)?)$/);
  const value=clock ? 60*Number(clock[1])+Number(clock[2]) : /^(?:\d+\.?\d*|\.\d+)$/.test(s)? Number(s):NaN;
  return value<=86400?value:NaN;
}
function details(row){
  const filled=[...times.slice(1),...observations,'time_origin'].some(k=>row[k]!=null&&row[k]!=='');
  return '<details class="timing" id="process"'+(filled?' open':'')+'><summary>过程核对与分段计时　·　选填</summary>'+
    '<div class="fields"><p class="sub">先看腕部录像中的脱离和连续持有，再用左右画面辅助核对。看不清选“无法确认”，没走到该步选“未到达”。</p>'+
    observations.map(k=>field(k,row[k],'quarter','',true)).join('')+
    field('time_origin',row.time_origin,'','例如本次第一条有效观测请求，见会话日志',true)+
    '<p class="sub">各时刻从同一起点算起。可填秒或分:秒。持有时长单独填，无法确认请留空。</p>'+
    times.slice(1).map(k=>field(k,row[k],'third',k==='hold_s'?'只填持续时间':'相对起点',true)).join('')+
    '<output id="timingPreview" class="hint" aria-live="polite"></output></div></details>';
}
function preview(){
  const get=k=>seconds(form.elements[k].value);
  const end=get('elapsed_s'), contact=get('contact_s'), detached=get('detached_s'), hold=get('hold_s');
  const values=[];
  const fmt=n=>Number(n.toFixed(6));
  if(Number.isFinite(end)) values.push('整次 '+fmt(end)+' 秒');
  if(Number.isFinite(end)&&Number.isFinite(contact)&&end>=contact)
    values.push('首次接触至结束 '+fmt(end-contact)+' 秒');
  if(Number.isFinite(detached)&&Number.isFinite(hold))
    values.push('持续持有至第 '+fmt(detached+hold)+' 秒');
  el('timingPreview').textContent=values.join('　·　')||'记录按秒保存。实际耗时取自证据，页面登记时间不参与计算。';
}
function result(row){
  const legacyPhone=row.phone||row.review_source==='self_phone';
  const sources={...state.options.review_source};
  if(!legacyPhone) delete sources.self_phone;
  return picks('outcome',row.outcome)+picks('assistance',row.assistance)+
    field('failure',row.failure,'half')+field('elapsed_s',row.elapsed_s,'half','秒或分:秒，例如 93.5 或 1:33.5',true)+
    details(row)+
    (legacyPhone?field('phone',row.phone,'half','原片编号与时段',true):'')+
    field('log_ref',row.log_ref,legacyPhone?'half':'','例如 raw/'+row.episode_id+'/会话目录/',true)+
    field('review_source',row.review_source,'','',true,sources)+
    field('notes',row.notes,'','可记录前后变化、异常和证据来源。未执行请写明原因。',true);
}
function showForm(){
  dirty=false;
  const row=editing||active;
  const last=state.records[0]||{};
  const action=editing?'revise':active?'finish':'register';
  el('step').textContent=editing?'版本 '+row.revision:active?'02 / 补充结果':'01 / 准备试次';
  el('title').textContent=actions[action];
  el('explain').textContent=editing?'原始快照将保留。注明修订原因，统计只计算最新版本。':active?'用本次编号关联三路录像和反馈。结束后再看腕部录像，按实际证据选择核验依据。':'先核对三路试录画面和静态起点。登记只生成编号。';
  const meta=row?'<div class="metadata"><div class="meta-line"><strong>'+h(row.episode_id)+'</strong><button type="button" id="copy" class="quiet">复制编号</button></div><div class="sub">'+[label('target',row.target),label('skill',row.skill),row.batch,row.site,row.registered.slice(11,19)].map(h).join(' · ')+'</div><div class="sub">'+h(row.criterion)+'</div></div>':'';
  const start=editing?setup(row):active?'':setup({operator:last.operator,batch:last.batch,site:last.site});
  const end=row?result(row)+field('editor',row.operator,editing?'half':'')+(editing?field('reason','','half','修订原因，必填'):''):'';
  form.innerHTML=meta+start+end+'<p class="form-error" role="alert" hidden id="formError"></p><div class="actions">'+(editing?'<button id="cancel" type="button">取消修订</button>':'')+'<button class="cta" type="submit">'+(editing?'保存修订':active?'保存试次结果':'登记并生成编号')+'</button></div>';
  if(row){
    preview();
    el('copy').onclick=async()=>{
      try{await navigator.clipboard.writeText(row.episode_id);toast('试次编号已复制')}
      catch{
        const range=document.createRange(),selection=window.getSelection();
        range.selectNodeContents(form.querySelector('.metadata strong'));
        selection.removeAllRanges();selection.addRange(range);toast('编号已选中，请手动复制');
      }
    };
  } else {
    el('firstTrial').onclick=()=>{
      form.elements.target.value='pull_out_lu';
      form.elements.skill.value='pi05';
      el('guide').textContent=guides.pi05;
      dirty=true;
    };
  }
  if(editing) el('cancel').onclick=()=>{editing=null;showForm()};
}
function snapshot(row) {
  return '<section><h3>第 '+row.revision+' 版 · '+actions[row.action]+'</h3><p class="sub">'+h(row.saved_at)+' · '+h(row.editor)+'</p><dl>'+Object.entries(names).filter(([key])=>key in row && row[key]!==null && row[key]!=='').map(([key,name])=>'<dt>'+h(name)+'</dt><dd>'+h(label(key,row[key]))+'</dd>').join('')+'</dl></section>';
}
function list() {
  const q=el('filter').value.trim().toLowerCase();
  const skill=el('filter-skill').value;
  const rows=state.records.filter(row=>(!skill||row.skill===skill)&&[row.episode_id,row.batch,row.site,row.operator].join(' ').toLowerCase().includes(q));
  const table=rows.map(row=>{
    const tone=!row.finished||row.outcome==='unknown'?'warning':row.outcome==='pass'&&row.assistance==='no'?'good':row.outcome==='fail'?'bad':'';
    const outcome=row.finished?label('outcome',row.outcome):'待补结果';
    return '<tr><td>'+h(row.episode_id)+'</td><td>'+h(row.batch)+' / '+h(row.site)+'</td><td>'+h(label('target',row.target))+' · '+h(label('skill',row.skill))+'</td><td>'+h(row.operator)+'</td><td><span class="badge '+tone+'">'+h(outcome)+'</span></td><td>'+h(label('assistance',row.assistance))+'</td><td>'+h(row.elapsed_s??'—')+'</td><td><button class="quiet" data-view="'+h(row.episode_id)+'">详情 v'+row.revision+'</button>'+(row.finished?'<button class="quiet" data-edit="'+h(row.episode_id)+'">修订</button>':'')+'</td></tr>';
  }).join('');
  el('list').innerHTML=rows.length?'<table><thead><tr><th>编号</th><th>批次 / 起点</th><th>目标 · 技能</th><th>操作者</th><th>结果</th><th>介入</th><th>秒</th><th>记录</th></tr></thead><tbody>'+table+'</tbody></table>':'<div class="empty">'+(state.records.length?'没有匹配的试次':'还没有试次。完成第一份登记后，记录会显示在这里。')+'</div>';
  el('rowCount').textContent='显示 '+rows.length+' 条，共 '+state.records.length+' 条。筛选只影响流水，导出包含全部记录。';
}
async function refresh(){
  const res=await fetch('/api/records');
  if(!res.ok) throw new Error('无法读取试次库，请检查本地服务。');
  state=await res.json();
  active=state.records.find(r=>!r.finished);
  editing=null;
  const demo=state.mode==='demo';
  el('mode').textContent=state.mode_label;
  el('mode').className='badge '+(demo?'warning':'good');
  el('notice').textContent=demo?'演练模式 · 请勿在此登记真实数据。此页不会连接任何设备。':'台架摸底 · 本页只保存人工观察，不会启动机械臂或相机。';
  if(el('filter-skill').options.length===1){
    for(const [k,v] of Object.entries(state.options.skill)) el('filter-skill').add(new Option(v,k));
  }
  showStats();showForm();list();
}
function mayDiscard(){return !sending&&(!dirty||window.confirm('尚有未保存的内容，确认放弃？'))}
el('list').onclick=e=>{
  const {view,edit}=e.target.dataset;
  if(view){
    el('history').innerHTML=state.revisions.filter(r=>r.episode_id===view).reverse().map(snapshot).join('');
    el('details').showModal();
  } else if(edit && mayDiscard()){
    editing=state.records.find(r=>r.episode_id===edit);
    showForm();el('title').scrollIntoView({block:'start',behavior:'smooth'});
  }
};
el('close').onclick=()=>el('details').close();
el('filter').oninput=list;el('filter-skill').onchange=list;
el('refresh').onclick=()=>{if(mayDiscard())refresh().catch(err=>toast(err.message))};
form.oninput=e=>{
  dirty=true;
  if(e.target.name==='skill')el('guide').textContent=guides[e.target.value];
  if(times.includes(e.target.name)) preview();
};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
form.onsubmit=async e=>{
  e.preventDefault();
  if(sending) return;
  const data=Object.fromEntries(new FormData(form));
  const row=editing||active;
  const body={mode:state.mode,action:editing?'revise':active?'finish':'register',data};
  if(row){
    Object.assign(body,{episode_id:row.episode_id,revision:row.revision,editor:data.editor});
    delete data.editor;
    for(const k of times){
      data[k]=seconds(data[k]);
      if(Number.isNaN(data[k])||(data.outcome==='unused'&&data[k]!==null)){
        if(k!=='elapsed_s') el('process').open=true;
        const input=form.elements[k];
        input.focus();
        input.setCustomValidity(data.outcome==='unused'?'未执行请留空时间。':'请填 0 到 86400 秒，或分:秒，例如 1:32.5。无法确认请留空。');
        input.reportValidity();
        input.setCustomValidity('');
        return;
      }
    }
    if(editing){body.reason=data.reason;delete data.reason}
  }
  sending=true;
  const submit=form.querySelector('button[type=submit]');
  submit.disabled=true;
  try{
    const response=await fetch('/api/records',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const r=await response.json();
    if(!response.ok){
      if(el('process')&&response.status===400) el('process').open=true;
      const message=el('formError');
      message.textContent=r.error;
      message.hidden=false;
      message.scrollIntoView({block:'nearest'});
      return;
    }
    dirty=false;
    await refresh();
    toast(actions[body.action]+'已保存');
    el('title').scrollIntoView({block:'start'});
  }catch(err){
    const message=el('formError');
    message.textContent=err.message+' 如连接中断，请先刷新核对是否已保存。';
    message.hidden=false;
  }finally{sending=false;submit.disabled=false}
};
refresh().catch(err=>{el('notice').textContent=err.message});

