'use strict';

const $ = id => document.getElementById(id);
const state = {card:null, window:'7d', product:'temp_2m', lead:12, peer:'hrrr', measure:'mae', byDate:false, land:null, request:0};
const names = {temp_2m:'2 m temperature', dewpoint_2m:'2 m dewpoint', wind_speed:'Wind speed',
  mslp:'Sea level pressure', precip_6h:'6 h precipitation', snow_depth:'Snow depth'};
const measures = {mae:'MAE', rmse:'RMSE', bias:'Bias'};
const mint = '#52e0be', gold = '#ffb369', gray = '#9baec4';
const count = n => n == null ? '—' : n.toLocaleString('en-US');
const fxx = h => 'F' + String(h).padStart(2,'0');
const productName = key => key.startsWith('change_') ? names[key.slice(7)]+' · 6 h change' : names[key] || state.card.metrics[key].label;
const date = d => d ? new Date(typeof d === 'number' ? d*1000 : d).toISOString() : '';
const clock = d => d ? date(d).slice(11,19)+' UTC' : '—';
const short = d => d ? date(d).slice(5,10).replace('-','/')+' '+date(d).slice(11,16)+'Z' : '—';
const cycle = t => t ? t.slice(4,6)+'/'+t.slice(6,8)+' '+t.slice(8,10)+'Z' : '—';
const elapsed = sec => sec >= 0 ? Math.floor(sec/60)+'m '+String(Math.floor(sec%60)).padStart(2,'0')+'s' : '—';
const pct = (n,d) => d ? (100*n/d).toFixed(1)+'%' : '—';
const safe = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const unit = (key=state.product) => key==='rh' ? 'pp' : state.card.metrics[key].unit;
const value = (v,key=state.product,signed=false) => v == null ? '—' :
  (signed && v>0 ? '+' : '') + v.toFixed(key==='precip_6h'?3:2);
const option = (k,v) => `<option value="${safe(k)}">${safe(v)}</option>`;
const badge = (s,cls='') => `<span class="badge ${cls}">${safe(s)}</span>`;
const get = async url => {
  const res = await fetch(url,{cache:'no-cache',signal:AbortSignal.timeout(15000)});
  if (!res.ok) throw new Error(String(res.status));
  return res.json();
};

/** Small inline traces use their own range and actual sample spacing. */
function spark(samples, color=mint) {
  if (samples.length < 2) return '—';
  const ys = samples.map(p=>p[1]), lo = Math.min(...ys), span = Math.max(...ys)-lo;
  const x0 = samples[0][0], dx = samples.at(-1)[0]-x0 || 1;
  const points = samples.map(([x,y])=>`${(x-x0)*108/dx},${span?27-24*(y-lo)/span:15}`);
  return `<svg class="spark" width="108" height="30" aria-hidden="true"><polyline stroke="${color}" stroke-width="2" stroke-linejoin="round" fill="none" points="${points.join(' ')}"/></svg>`;
}

function training(name, host={}, stale=false) {
  const h = host;
  const status = stale ? 'stale' : h.state || 'pending';
  const active = ['training','preparing'].includes(status);
  const labels = {training:'Training',preparing:'Data prep',idle:'Idle',unreachable:'Offline',unconfigured:'No feed',pending:'Checking',stale:'Stale'};
  const scope = [h.year,h.member && 'Member '+h.member+(h.members?' of '+h.members:''),h.stage && 'Stage '+h.stage,h.device==='MPS'?'Apple GPU':h.device].filter(Boolean);
  const series = h.history || [];
  const metric = {loss:'Loss',ema:'Smoothed loss',raw:'Raw loss',cov:'Coverage'}[h.metric];
  const statusClass = active ? '' : status==='idle' ? 'quiet':'warn';
  return `<article class="panel host"><div class="row"><h3>${name}</h3>${badge(labels[status], statusClass)}</div>
    <h4>${h.job ? (active?'':'Last · ')+safe(h.job) : active?'Job in progress':'No job reported'}</h4>
    <small>${scope.map(safe).join(' · ')}</small>
    ${h.total?`<p class="row"><span>${count(h.step)} / ${count(h.total)} ${h.year?'cycles':'steps'}</span><b>${pct(h.step,h.total)}</b></p>
      <div class="bar"><div style="width:${pct(h.step,h.total)};background:${active?mint:gray}"></div></div>`:''}
    ${series.length?`<div class="row"><span>${metric} <b>${series.at(-1)[1]}${h.metric==='cov'?'%':''}</b></span>${spark(series,active?mint:gray)}</div>`:''}
    ${active?`<p>CPU ${h.cpu}% · ${h.gib} GiB RAM · ${safe(h.uptime)} elapsed</p>`:''}
    ${h.completed?'<p>'+count(h.completed)+' member'+(h.completed===1?'':'s')+' reached the final step</p>':''}
    <div class="note">Log ${short(h.logged)} · Last contact ${short(h.checked)}</div></article>`;
}

function activity(j, stale) {
  const running = !stale && j.state==='running';
  const latest = j.ready.at(-1);
  const phase = {observations:'Gathering observations',forecast:'Computing forecasts and vertical profiles',
    starting:'Starting publisher',render:'Rendering forecast hours',check:'Checking final output'};
  const status = stale ? 'stale' : j.state;
  const title = {complete:'Forecast published',failed:'Publication failed',timeout:'Publication timed out',
    stale:'Waiting for a fresh report',unknown:'Publisher unavailable'};
  const active = j.work.filter(w=>!w.written);
  const pending = j.work.filter(w=>w.written);
  const detail = active.map(w=>`${fxx(w.lead)} · ${w.count} layers written · Latest ${safe(w.layer.replaceAll('_',' '))}`);
  if (pending.length) detail.push('Awaiting publication · '+pending.map(w=>fxx(w.lead)).join(', '));
  const step = active.length ? 'Rendering '+active.map(w=>fxx(w.lead)).join(' + ') :
    pending.length?'Waiting for publication':phase[j.phase];
  const through = latest==null?'No hours published':'Published through '+fxx(latest);
  const finishedAt = j.finished || (j.state==='stale'?j.heartbeat:j.time);
  const duration = j.started ? elapsed(finishedAt-j.started):'—';
  const total = j.horizon+1;
  const progress = j.horizon ? Array.from({length:total},(_,i)=>{
    const cls = j.ready.includes(i)?'ready':running&&j.work.some(w=>w.lead===i)?'busy':'';
    return `<i title="${fxx(i)} ${cls==='ready'?'published':cls?'in progress':'unpublished'}" class="${cls}"></i>`;
  }).join(''):'';
  $('live').innerHTML = `<div class="liveTop">
      <div><div class="eyebrow">Forecast cycle ${j.release?' · '+safe(j.release):''}</div>
        <div class="row"><h3>${cycle(j.stamp)}</h3>${badge(status,running||status==='complete'?'':'warn')}</div></div>
      <div><h3>${running?step:title[status]||'Checking publisher'}</h3>
        <p>${running&&detail.length?detail.join('<br>'):through}</p></div>
      <div class="progress"><strong>${j.horizon?pct(j.ready.length,total):'—'}</strong>
        <div><small>${j.ready.length} / ${j.horizon?total:'—'} hours ready</small></div></div></div>
    <div class="track">${progress}</div>
    <div class="row ticks">${Array.from({length:8},(_,i)=>'<span>'+fxx(i*12)+'</span>').join('')}</div>
    <div class="row note"><span>${through} · ${duration} elapsed</span>
    <span>Publisher heartbeat ${clock(j.heartbeat)}</span></div>`;
  $('hosts').innerHTML = ['Vibe','M1','M5'].map(n=>training(n,j.hosts[n],stale || j.time-j.hosts[n]?.checked>180 && j.hosts[n]?.state!=='unreachable')).join('');
  $('history').innerHTML = j.recent.map(r=>`<tr><td>${cycle(r.stamp)}</td><td>${r.complete?'Complete':j.stamp===r.stamp?status:'Partial'}</td>
    <td>${r.ready.length}</td><td>${r.layers}</td><td>${short(r.published)}</td>
    <td>${elapsed((Date.parse(r.published)-Date.parse(r.start))/1000)}</td></tr>`).join('');
  const r = j.recent[0];
  calibration(r);
  const labels = {surface:'Surface sites',balloons:'Balloons',radars:'Radar sites',gauges:'Gauges',doppler_sites:'Doppler sites',cwop:'CWOP reports',buoys:'Buoys',arctic:'Arctic sites'};
  $('inputs').innerHTML = r ? `<div class="row"><h3>Observations · ${cycle(r.stamp)}</h3>
    <small>${r.spacing/1000} km grid · ${count(r.cells)} cells · ${count(r.members)} core members · ${count(r.air)} upper-air members</small></div>
    <div id="sources">${Object.entries(labels).map(([k,v])=>`<div><small>${v}</small><br><b>${count(r.sources[k])}</b></div>`).join('')}</div>` : 'Awaiting run metadata';
}

async function refreshLive() {
  if (document.hidden || state.busy) return;
  state.busy=true;
  let expired=false;
  try { state.live=await get('/fart/live.json'); }
  catch { expired=true; }
  finally { state.busy=false; }
  const j=state.live;
  const stale=expired || !j || Date.now()/1000-j.time>35;
  $('asof').classList.toggle('online',!stale);
  $('asof').textContent=j?(stale?'Last report ':'Updated ')+clock(j.time):'Status unavailable · retrying';
  if (j) activity(j,stale);
  else $('live').textContent='Waiting for publisher telemetry.';
}

/** HEAD-TO-HEAD always uses the pair's own FART score, never all-site MAE. */
function report(key=state.product, lead=state.lead, model=state.peer) {
  return state.card.scores[key]?.[lead]?.[model];
}

function stat(label, v, color, good='') {
  return `<div class="stat"><div>${color?`<i style="background:${color}"></i>`:''}${label}</div>
    <b class="${good}">${value(v,state.product,state.measure==='bias')}</b>${v!=null?`<small>${unit()}</small>`:''}</div>`;
}

function tooltip(parent, content, x, y) {
  const tip=parent.querySelector('.tooltip');
  tip.innerHTML=content;
  tip.hidden=false;
  tip.style.left=Math.max(0,Math.min(x+10,parent.clientWidth-tip.offsetWidth))+'px';
  tip.style.top=Math.max(0,y-tip.offsetHeight-8)+'px';
}

function selectLead(lead) {
  state.lead=lead;
  $('lead').value=lead;
  draw();
}

/** Plot at the actual forecast-hour spacing, ending each series at its last sample. */
function chart() {
  if (!state.card) return;
  const {card,peer,lead,product,measure}=state;
  const panel=$('chart'), bias=measure==='bias', solo=peer==='plains';
  const label=card.models[peer].label, pair=report();
  const byDate=state.byDate;
  const hourly=state.window==='24h';
  const series=pair?.trend||[];
  const startDate=t=>Date.UTC(+t.slice(0,4),+t.slice(4,6)-1,+t.slice(6,8),+(t.slice(8)||0));
  const base=series.length?startDate(series[0][0]):0;
  const period=hourly?3600000:86400000;
  const offset=2+['mae','rmse','bias'].indexOf(measure);
  const rows=byDate?series.map(row=>({
    h:(startDate(row[0])-base)/period,
    r:{n:row[1],fart:{[measure]:row[offset]},peer:solo?null:{[measure]:row[offset+3]}}
  })):card.leads.map(h=>({h,r:report(product,h)})).filter(p=>p.r);
  const a=pair?.fart[measure], b=pair?.peer?.[measure];
  const delta=b==null ? null : Math.abs(a)-Math.abs(b);
  $('chartTitle').textContent=measures[measure]+(byDate?' · '+fxx(lead):' by forecast hour');
  $('direction').textContent=bias?'Closer to zero is better':'Lower is better';
  $('summary').innerHTML=stat('FART',a,mint)+(solo?'':stat(label,b,gold)+stat(
    delta==null?'Difference':delta<0?(bias?'Closer to zero':'FART lower'):delta>0?(bias?'Farther from zero':'FART higher'):'Equal',delta==null?null:Math.abs(delta),null,delta<0?'good':delta>0?'warn':''));
  const partial=pair && pair.start.slice(0,8)>card.begin.slice(0,8);
  $('chartInfo').textContent=pair?fxx(lead)+' · '+count(pair.n)+' '+(solo?'':'matched ')+'pairs · '+count(pair.hours)+' valid hours · '+cycle(pair.start)+' – '+cycle(pair.end)+(partial?' · Partial window':''):
    'No '+(solo?'':'matched ')+'reports at '+fxx(lead)+'. Choose a plotted hour or another model.';
  if (!rows.length) {
    panel.innerHTML='<p>No reports for this selection. Try a different hour, period or comparison.</p>';
    return;
  }
  const vals=rows.flatMap(p=>[p.r.fart[measure],p.r.peer?.[measure]]).filter(v=>v!=null);
  const width=panel.clientWidth,height=width<540?230:255;
  const left=48, right=width-18, top=14, bottom=height-30;
  const low=Math.min(...vals,0), high=Math.max(...vals,0);
  const raw=(high-low||1)/4, factor=10**Math.floor(Math.log10(raw));
  const step=[1,1.25,1.5,2,2.5,3,4,5,6,7.5,8,10].find(v=>v*factor>=raw)*factor;
  const min=Math.floor(low/step)*step, max=Math.ceil(high/step)*step||(!low?step:0);
  const horizon=Math.max(byDate?1:12,rows.at(-1).h);
  const labelAt=h=>{
    if(!byDate) return fxx(h);
    const iso=new Date(base+h*period).toISOString();
    return hourly?iso.slice(11,13)+'Z':iso.slice(5,10).replace('-','/');
  };
  const x=h=>left+(right-left)*h/horizon;
  const y=v=>bottom-(bottom-top)*(v-min)/(max-min);
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${measures[measure]} in ${unit()} by forecast hour">
    <defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="${mint}" stop-opacity=".22"/><stop offset="1" stop-color="${mint}" stop-opacity=".01"/></linearGradient></defs>
    <g font-size="11" fill="${gray}" font-family="Mono, monospace">`;
  for(let i=0;i<=Math.round((max-min)/step);i++) {
    const v=min+step*i;
    svg+=`<path d="M${left} ${y(v)}H${right}" stroke="${Math.abs(v)<1e-9?'#48596d':'#29384b'}" stroke-dasharray="${Math.abs(v)<1e-9?'0':'3 4'}"/>
      <text x="${left-9}" y="${y(v)+4}" text-anchor="end">${Number(v.toFixed(4))}</text>`;
  }
  const interval=(byDate?[1,2,3,4,6,8,12]:[3,6,12,24]).find(v=>v*(right-left)/horizon>48)||24;
  for(let i=0;i<=rows.at(-1).h;i+=interval) svg+=`<text x="${x(i)}" y="${bottom+22}" text-anchor="middle">${labelAt(i)}</text>`;
  svg+='</g>';
  if(pair && !byDate) svg+=`<path d="M${x(lead)} ${top}V${bottom}" stroke="#8196ad" stroke-dasharray="4 4"/>`;
  for (const [key,color] of solo?[['fart',mint]]:[['fart',mint],['peer',gold]]) {
    const points=rows.map(({h,r})=>[x(h),y(r[key][measure])]);
    const path='M'+points.map(p=>p.join(',')).join('L');
    if(key==='fart') svg+=`<path d="${path}V${bottom}H${points[0][0]}Z" fill="url(#shade)"/>`;
    svg+=`<path d="${path}" fill="none" stroke="${color}" stroke-width="2.7" stroke-linejoin="round"/>`;
    points.forEach(([px,py],i)=>{
      const selected=!byDate && rows[i].h===lead;
      svg+=`<circle cx="${px}" cy="${py}" r="${selected?5.4:3.2}" stroke="${selected?'#fff':'#101a28'}" stroke-width="1.5" fill="${color}"/>`;
    });
  }
  panel.innerHTML=svg+'</svg><div class="tooltip" hidden></div>';
  const canvas=panel.firstElementChild;
  canvas.style.cursor='crosshair';
  function nearest(e) {
    const px=e.clientX-canvas.getBoundingClientRect().left;
    return rows.reduce((a,b)=>Math.abs(x(a.h)-px)<Math.abs(x(b.h)-px)?a:b);
  }
  canvas.onpointermove=function inspect(e) {
    const {h,r}=nearest(e);
    tooltip(panel,`<b>${labelAt(h)}</b> · ${count(r.n)} pairs<br>FART ${value(r.fart[measure])} ${unit()}${solo?'':'<br>'+label+' '+value(r.peer[measure])+' '+unit()}`,x(h),y(r.fart[measure]));
  };
  canvas.onpointerleave=()=>panel.lastElementChild.hidden=true;
  canvas.onclick=byDate?canvas.onpointermove:e=>selectLead(nearest(e).h);
}

/** Albers projection shared with the local Natural Earth outline. */
function point(lat,lon) {
  const t=.603*(lon+96)*Math.PI/180;
  const r=1110*Math.sqrt(1.3512-1.206*Math.sin(lat*Math.PI/180));
  return [350+r*Math.sin(t),220+r*Math.cos(t)-851];
}

function stationMap() {
  const sites=report(state.product,state.lead,'plains')?.sites||[];
  const panel=$('map'), colors=[[38,126,255],[82,197,255],[186,201,217],[255,186,98],[255,101,73]];
  $('mapCount').textContent=fxx(state.lead)+' · '+sites.length+' sites';
  $('station').textContent='All FART pairs · Hover or tap a station for details';
  $('scale').innerHTML='';
  if (!sites.length || !state.land) {
    panel.innerHTML='<p>'+(sites.length?'Station outline unavailable':'No reports for this lead')+'</p>';
    $('station').textContent='';
    return;
  }
  const sorted=sites.map(p=>Math.abs(p[2])).sort((a,b)=>a-b);
  const cap=Number((sorted[Math.floor(sorted.length*.95)]||sorted.at(-1)||1).toPrecision(2));
  const dots=sites.map(([idx,n,bias],i)=>{
    const [,lat,lon]=state.card.stations[idx], [x,y]=point(lat,lon);
    const f=Math.min(4,Math.max(0,2+2*bias/cap)), k=Math.min(3,Math.floor(f));
    const rgb=colors[k].map((c,j)=>Math.round(c+(colors[k+1][j]-c)*(f-k)));
    return `<circle data-index="${i}" cx="${x}" cy="${y}" r="3.45" fill="rgb(${rgb.join(',')})"/>`;
  });
  panel.innerHTML=`<svg viewBox="94 69 505 322" role="img" aria-label="US station bias, blue low and orange high">
    <path fill="#172b3e" stroke="#4e6a82" d="${state.land[0]}"/>
    <path fill="none" stroke="#405b73" d="${state.land[1]}"/>${dots.join('')}</svg>
    <div class="tooltip" hidden></div>`;
  $('scale').innerHTML=`<span>≤ −${cap}</span><i></i><span>≥ +${cap} ${unit()}</span>`;
  panel.onpointerover=panel.onclick=function inspectStation(e) {
    if(!e.target.hasAttribute('data-index')) return;
    const [idx,n,bias,mae]=sites[e.target.dataset.index];
    const id=safe(state.card.stations[idx][0]);
    const desc=`<b>${id}</b> · Bias ${value(bias,state.product,true)} ${unit()} · MAE ${value(mae)} ${unit()} · ${n} pairs`;
    $('station').innerHTML=desc;
    const bounds=panel.getBoundingClientRect();
    tooltip(panel,id+' · '+value(bias,state.product,true)+' '+unit(),e.clientX-bounds.left,e.clientY-bounds.top);
  };
  panel.onpointerleave=()=>{const tip=panel.querySelector('.tooltip'); if(tip) tip.hidden=true;};
}

function tables() {
  const {card,peer,lead,product,measure}=state;
  const pair=report();
  const peers=Object.keys(card.models).filter(m=>m!=='plains');
  document.querySelectorAll('.context').forEach(el=>el.textContent=productName(product)+' · '+fxx(lead)+' · '+state.window);
  $('compareHead').innerHTML=`<tr><th>Model</th><th>FART ${measures[measure]}</th><th>Peer ${measures[measure]}</th>
    <th>${measure==='bias'?'|FART bias| − |peer bias|':'FART − peer'}</th><th>Pairs</th><th>Hours</th><th>Valid times (UTC)</th></tr>`;
  $('compareRows').innerHTML=peers.map(m=>{
    const r=report(product,lead,m);
    const cell=`<td><button data-peer="${m}">${card.models[m].label}</button></td>`;
    const start=`<tr class="${peer===m?'active':''}">${cell}`;
    if(!r) return start+'<td colspan="6"><small>No matched reports</small></td></tr>';
    const a=r.fart[measure], b=r.peer[measure], delta=Math.abs(a)-Math.abs(b);
    return start+`<td>${value(a)} ${unit()}</td><td>${value(b)} ${unit()}</td>
      <td class="${delta<0?'good':delta>0?'warn':''}">${value(delta,product,true)} ${unit()}</td>
      <td>${count(r.n)}</td><td>${r.hours}</td><td>${cycle(r.start)} – ${cycle(r.end)}</td></tr>`;
  }).join('');
  const event=card.metrics[product].event;
  $('events').hidden=!event||!pair;
  if(event && pair) {
    $('eventTitle').textContent='Event detection · '+event[1]+' '+event[0]+' '+card.metrics[product].unit;
    $('eventRows').innerHTML=(pair.peer?['fart','peer']:['fart']).map(k=>{
      const {hits:h,misses:m,false:f}=pair[k];
      return `<tr><td>${k==='fart'?'FART':card.models[peer].label}</td>
        <td>${count(h)}</td><td>${count(m)}</td><td>${count(f)}</td><td>${pct(h,h+m)}</td>
        <td>${pct(f,h+f)}</td><td>${pct(h,h+m+f)}</td></tr>`;
    }).join('');
  }
  $('productTitle').textContent=fxx(lead)+' · '+state.window+' window';
  $('productRows').innerHTML=Object.keys(card.metrics).map(k=>{
    const r=report(k,lead,'plains');
    const samples=card.leads.flatMap(h=>report(k,h,'plains')?[[h,report(k,h,'plains').fart.mae]]:[]);
    const row=`<tr class="${k===product?'active':''}"><td><button data-product="${k}">${productName(k)}</button></td>
      <td>${spark(samples)}</td>`;
    if(!r) return row+'<td colspan="5"><small>No reports at this lead</small></td></tr>';
    return row+['mae','rmse','bias'].map(m=>`<td>${value(r.fart[m],k,m==='bias')} ${unit(k)}</td>`).join('')+
      `<td>${count(r.sites.length)}</td><td>${count(r.n)}</td></tr>`;
  }).join('');
  $('verified').textContent='Updated '+short(card.updated)+' · '+card.stations.length+' reference sites · Lines show MAE across available leads. Select a product to explore it.';
}

function draw() {
  chart();
  stationMap();
  tables();
}

function setProduct(k) {
  state.product=k;
  $('product').value=k;
  const available=state.card.leads.filter(h=>report(k,h,'plains'));
  if (available.length && !available.includes(state.lead)) {
    const matched=available.filter(h=>report(k,h));
    selectLead((matched.length?matched:available)[0]);
  } else draw();
}

async function loadWindow(windowName) {
  const token=++state.request;
  $('message').hidden=false;
  $('message').textContent='Updating verification records…';
  try {
    const card=await get('/fart/'+windowName+'.json');
    if(token!==state.request) return;
    state.card=card;
    state.window=windowName;
    $('windows').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.value===windowName));
    $('product').innerHTML=Object.keys(card.metrics).map(k=>option(k,productName(k))).join('');
    $('peer').innerHTML=Object.keys(card.models).map(k=>option(k,k==='plains'?'FART only':card.models[k].label)).join('');
    $('lead').innerHTML=card.leads.map(h=>option(h,fxx(h))).join('');
    for(const k of ['lead','peer','product']) $(k).value=state[k];
    $('stats').hidden=false;
    $('message').hidden=true;
    draw();
    setNav();
  } catch (error) {
    if(token!==state.request) return;
    console.error(error);
    $('message').textContent='Could not refresh accuracy. '+(state.card?'Showing the previous update. ':'')+'Select a period to retry.';
  }
}

/** Export the exact samples summarized in the product and paired tables, at every lead. */
function exportScores() {
  const {card}=state;
  const rows=[['updated_utc','window','product','unit','lead','comparison','first_utc','last_utc','hours','pairs','model','mae','rmse','bias','hits','misses','false_alarms']];
  for(const [key,leads] of Object.entries(card.scores)) {
    for(const [h,group] of Object.entries(leads)) {
      for(const [model,r] of Object.entries(group)) {
        for(const k of r.peer?['fart','peer']:['fart']) {
          const s=r[k];
          rows.push([card.updated,card.window,productName(key),unit(key),h,model==='plains'?'all':card.models[model].label,r.start,r.end,r.hours,r.n,
            k==='fart'?'FART':card.models[model].label,s.mae,s.rmse,s.bias,s.hits,s.misses,s.false]);
        }
      }
    }
  }
  const blob=new Blob(['\ufeff'+rows.map(r=>r.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='fart-'+card.window+'-'+date(card.updated).slice(0,10)+'.csv';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}

function setNav() {
  const links=[...document.querySelectorAll('nav a')];
  const selected=links.filter(a=>document.querySelector(a.hash).getClientRects().length && document.querySelector(a.hash).getBoundingClientRect().top<100).at(-1)||links[0];
  links.forEach(a=>a.classList.toggle('current',a===selected));
}

$('axis').onclick=function changeAxis(e) {
  if (!e.target.value) return;
  state.byDate=e.target.value==='date';
  $('axis').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.value===e.target.value));
  chart();
};
$('windows').onclick=function changeWindow(e) { if(e.target.value) loadWindow(e.target.value); };
$('product').onchange=()=>setProduct($('product').value);
$('lead').onchange=()=>selectLead(Number($('lead').value));
for(const k of ['peer','measure']) $(k).onchange=function changeSelection() { state[k]=$(k).value; draw(); };
$('compareRows').onclick=$('productRows').onclick=function drillDown(e) {
  const {product,peer}=e.target.dataset;
  if(product) setProduct(product);
  else if(peer) {
    state.peer=peer;
    $('peer').value=peer;
    draw();
  } else return;
  $('accuracy').scrollIntoView();
};
$('export').onclick=exportScores;
window.addEventListener('scroll',setNav,{passive:true});
window.addEventListener('resize',chart);
document.addEventListener('visibilitychange',refreshLive);
setNav();
refreshLive();
setInterval(refreshLive,10000);
get('/static/fart/us.json').then(land=>{state.land=land; if(state.card) stationMap();}).catch(()=>{});
loadWindow(state.window);
setInterval(()=>{if (!document.hidden) loadWindow(state.window);},600000);

/** These are within-run calibration checks, independent of the archive window. */
function calibration(run) {
  const data=run?.learning;
  $('learning').hidden=!data?.bands?.length;
  if ($('learning').hidden) return;
  const fields={temperature:'Temperature °F',dew_point:'Dewpoint °F',speed:'Wind mph',peak:'Peak wind mph',pressure:'Pressure hPa'};
  const n=data.bands.reduce((sum,row)=>sum+Object.values(row.fields).filter(v=>v[3]).length,0);
  $('learningInfo').textContent=cycle(run.stamp)+' · '+count(data.issues)+' prior runs · '+n+' accepted';
  $('learningHead').innerHTML='<tr><th>Forecast hours</th>'+Object.values(fields).map(f=>`<th>${f}</th>`).join('')+'</tr>';
  $('learningRows').innerHTML=data.bands.map(row=>{
    const cells=Object.keys(fields).map(k=>{
      if(!row.fields[k]) return '<td>—</td>';
      const [before,after,pairs,accepted]=row.fields[k];
      return `<td title="${count(pairs)} pairs" class="${accepted?'good':''}">${before.toFixed(3)} → ${after.toFixed(3)}${accepted?' ✓':''}</td>`;
    }).join('');
    return `<tr><td>${row.leads.map(fxx).join('–')}</td>${cells}</tr>`;
  }).join('');
}
