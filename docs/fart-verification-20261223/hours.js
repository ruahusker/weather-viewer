'use strict';

/** Read only the local files generated from matched forecasts. */
const byId = id => document.getElementById(id);
const controls = Object.fromEntries(['issue', 'field', 'metric', 'level'].map(id => [id, byId(id)]));
const units = {temp_F: '°F', dew_F: '°F', speed_mph: ' mph', precip_in: ' in'};
const metricNames = {
  csi: 'Critical success index', area: 'Neighborhood agreement (33 km)',
  detection: 'Detection rate', falseAlarm: 'False alarm ratio',
  mae: 'Mean absolute error', bias: 'Mean signed error'
};
const explanations = {
  csi: 'CSI counts correct events divided by the total of hits, misses and false alarms. Higher is better. Correct forecasts of no event do not raise the score.',
  area: 'The fractions skill score compares the share of each 33 km square covered by echoes above the threshold. Higher scores indicate more similar coverage.',
  detection: 'This is the percentage of observed events each forecast caught. Higher is better. Check false alarms too.',
  falseAlarm: 'This is the percentage of predicted events that did not occur. Lower is better.',
  mae: 'This is the average size of the error regardless of direction. Lower is better.',
  bias: 'Average forecast minus observed. Positive values mean forecasts were too high on average. Values near zero can hide offsetting errors.'
};
const metrics = {radar: ['csi', 'area', 'detection', 'falseAlarm'], rain: ['mae', 'csi', 'detection', 'falseAlarm', 'bias'], other: ['mae', 'bias']};
const state = {modelNames: ['FART', 'HRRR'], pos: 0, span: null};
const count = n => n.toLocaleString('en-US');
const pad = h => String(h).padStart(2, '0');
const time = stamp => stamp.slice(-2) + 'Z';
const rows = () => wxComparisons[controls.issue.value];
const group = () => ['reflectivity','refl_1km'].includes(controls.field.value) ? 'radar' : controls.field.value === 'precip_in' ? 'rain' : 'other';
const key = () => controls.field.value + (group() === 'radar' ? '-' + controls.level.value : '');
const ratio = (a, b) => b ? a / b : null;

/** Return null for undefined ratios so gaps cannot look like zero skill. */
function score(row, model, metric) {
  const val = row[model];
  switch (metric) {
    case 'csi': return ratio(val.hits, row.events + val.false);
    case 'detection': return ratio(val.hits, row.events);
    case 'falseAlarm': return ratio(val.false, val.hits + val.false);
    default: return val[metric];
  }
}

function showValue(value, metric) {
  if (value == null) return '—';
  if (['hits', 'misses', 'false'].includes(metric)) return count(value);
  if (['detection', 'falseAlarm'].includes(metric)) return (value * 100).toFixed(1) + '%';
  if (['csi', 'area'].includes(metric)) return value.toFixed(3);
  const places = group() === 'rain' ? 4 : 2;
  const fixed = value.toFixed(places);
  return (Number(fixed) === 0 ? Math.abs(value).toFixed(places) : fixed) + units[controls.field.value];
}

/** Render the selected pair with its denominator. */
function describe() {
  const frame = rows()[state.pos];
  const sample = frame[key()];
  const category = group();
  const m = controls.metric.value;
  const heading = category === 'radar' ? 'grid cells' : category === 'rain' ? 'gauge reports' : 'station reports';
  const scores = state.modelNames.map(name => score(sample,name,m));
  byId('hour').textContent = 'Hour ' + (state.pos + 1) + ' · Valid ' + time(frame.valid);
  const [a, b] = scores;
  const higher = ['csi','area','detection'].includes(m);
  byId('chartTitle').textContent = m === 'bias' ? 'Closer to zero is better' : higher ? 'Higher is better' : 'Lower is better';
  byId('difference').textContent = 'FART ' + showValue(a,m) + ' · HRRR ' + showValue(b,m);
  const body = byId('detail');
  body.replaceChildren();
  const names = {...metricNames, csi:'CSI', area:'33 km score', mae:'Absolute error', bias:'Signed error', hits:'Hits', misses:'Misses', false:'False alarms'};
  const labels = [...metrics[category]];
  if ('events' in sample) labels.push('hits', 'misses', 'false');
  for (const label of labels) {
    const tr = body.insertRow();
    if (label === m) tr.classList.add('focus');
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = names[label];
    tr.append(th);
    for (const name of state.modelNames) tr.insertCell().textContent = showValue(score(sample,name,label),label);
  }
  const n = category === 'radar' ? controls.level.value + ' dBZ' : '0.01 inch';
  const site = count(sample.pairs) + ' matched ' + heading + '.';
  const wet = 'events' in sample ? ' Observations reached ' + n + ' in ' + count(sample.events) + ' of them.' : '';
  byId('sample').textContent = site + wet + (m === 'area' ? ' The area score uses ' + count(sample.boxes) + ' neighborhoods with at least 90% coverage.' : '');
  const gap = rows().some(r => state.modelNames.some(name => score(r[key()], name, m) == null));
  const reason = m === 'falseAlarm' ? 'the model predicted no events'
    : m === 'detection' ? 'no events were observed' : 'there were no qualifying cases';
  byId('explain').textContent = explanations[m] + ' Select an hour to see the paired scores.' +
    (gap ? ' A gap or dash means ' + reason + ' for that hour.' : '');
  byId('fieldNote').textContent = category === 'radar'
    ? 'Both forecasts use the same 3 km U.S. cells with NEXRAD Level II coverage. A nearby storm displaced by a few cells can count as both a miss and a false alarm.'
    : 'The comparison uses the same observing stations and valid times. Missing reports are excluded from both forecasts.' +
      (category === 'rain' ? ' A wet hour means at least 0.01 inch at a gauge. Error averages include dry hours.' : '');
  const series = controls.issue.value.endsWith('05') ? 'rollout' : 'dec24';
  byId('source').href = series + (category === 'radar' ? '-echo.csv' : '-surface.csv');
  byId('checks').href = series + '-evidence.csv';
}

/** Create a responsive line plot with distinct markers and gaps for missing scores. */
function chart() {
  const graph = byId('graph');
  const width = Math.max(215, Math.round(graph.getBoundingClientRect().width));
  const height = Math.min(286, Math.max(202, Math.round(width * .46)));
  const m = controls.metric.value;
  const data = state.modelNames.map(model => rows().map(r => score(r[key()],model,m)));
  const defined = data.flat().filter(x => x != null);
  const unitless = !['mae','bias'].includes(m);
  const percent = ['falseAlarm','detection'].includes(m);
  const extreme = Math.max(.0001,...defined.map(Math.abs));
  const scale = Math.pow(10, Math.floor(Math.log10(extreme)));
  const limit = unitless ? (extreme <= .2 ? .2 : extreme <= .4 ? .4 : 1) : Math.ceil(extreme / scale * 2) * scale / 2;
  const floor = m === 'bias' ? -limit : 0;
  const left = limit < 0.1 ? 65 : 47;
  const right = width - 13;
  const top = 27;
  const bottom = height - 36;
  const length = rows().length;
  const x = i => length > 1 ? left + i * (right - left) / (length - 1) : (left + right) / 2;
  const y = v => top + (limit - v) * (bottom - top) / (limit - floor);
  const tick = v => percent ? Math.round(v*100) + '%' : v === 0 ? '0' : Number(v.toPrecision(3)).toString();
  const add = (tag, attrs, value) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,String(v));
    if (value != null) el.textContent = value;
    graph.append(el);
  };
  state.span = {left,right};
  graph.setAttribute('viewBox',[0,0,width,height].join(' '));
  graph.setAttribute('aria-label',metricNames[m] + ' for hours 1 through ' + length + '. Use the buttons below the chart for exact values.');
  graph.replaceChildren();
  const style = {fill:'#b5c6cf','font-size':12};
  for (let k=0;k<=4;k++) {
    const v = floor + k*(limit-floor)/4;
    add('line',{x1:left,x2:right,y1:y(v),y2:y(v),stroke:v===0?'#607d89':'#344753'});
    add('text',{...style,x:left-8,y:y(v)+4,'text-anchor':'end'},tick(v));
  }
  add('line',{x1:x(state.pos),x2:x(state.pos),y1:top-8,y2:bottom,stroke:'#b8ccd3','stroke-dasharray':'3 4'});
  for (let i=0;i<length;i++) {
    if (width >= 410 || i%2===0 || i===length-1) {
      add('text',{...style,x:x(i),y:bottom+22,'text-anchor':'middle'},i+1);
    }
  }
  for (const [j,line] of data.entries()) {
    const color = j ? '#ffba7d' : '#68dfc5';
    const path = line.map((v,i) => v == null ? '' : (i && line[i-1]!=null?'L':'M')+x(i)+' '+y(v)).join(' ');
    if (path) add('path',{d:path,stroke:color,fill:'none','stroke-width':2.5,'stroke-linejoin':'round'});
    line.forEach((v,i) => {
      if (v==null) return;
      const r = i===state.pos ? 5.6 : 3.2;
      const attrs = {fill:i===state.pos?color:'#111f28',stroke:color,'stroke-width':2};
      if (j) add('rect',{...attrs,x:x(i)-r*.8,y:y(v)-r*.8,width:r*1.6,height:r*1.6,transform:'rotate(45 '+x(i)+' '+y(v)+')'});
      else add('circle',{...attrs,cx:x(i),cy:y(v),r});
    });
  }
}

/** Keep the hour selection when changing fields or comparing two forecast cycles. */
function selectHour(pos) {
  state.pos = Math.max(0,Math.min(rows().length-1,pos));
  [...byId('leads').children].forEach((button,i)=>button.setAttribute('aria-pressed',String(i===state.pos)));
  describe();
  chart();
}

function chooseCycle() {
  const leads = byId('leads');
  leads.replaceChildren();
  rows().forEach((row,i) => {
    const button = document.createElement('button');
    button.textContent = pad(i+1);
    button.setAttribute('aria-label','Hour ' + (i+1) + ', valid ' + time(row.valid));
    button.addEventListener('click',function pickHour() {selectHour(i);});
    leads.append(button);
  });
  changeField();
}

function changeField() {
  const kind = group();
  byId('levelControl').hidden = kind !== 'radar';
  byId('filters').classList.toggle('noradar',kind !== 'radar');
  const prior = controls.metric.value;
  controls.metric.replaceChildren(...metrics[kind].map(m=>new Option(metricNames[m],m)));
  if (metrics[kind].includes(prior)) controls.metric.value = prior;
  selectHour(state.pos);
}

function inspectGraph(event) {
  if (event.type==='pointermove' && !event.buttons) return;
  const {left,right}=state.span;
  const point=event.clientX-event.currentTarget.getBoundingClientRect().left;
  const i=Math.round((point-left)/(right-left)*(rows().length-1));
  if (i!==state.pos) selectHour(i);
}

function redraw() {selectHour(state.pos);}
for (const stamp of Object.keys(wxComparisons).sort().reverse()) {
  controls.issue.add(new Option(time(stamp)+(stamp.endsWith('05')?' · Storm tracking':' · Previous radar method'),stamp));
}
controls.issue.addEventListener('change',chooseCycle);
controls.field.addEventListener('change',changeField);
controls.level.addEventListener('change',redraw);
controls.metric.addEventListener('change',redraw);
byId('graph').addEventListener('pointerdown',inspectGraph);
byId('graph').addEventListener('pointermove',inspectGraph);
chooseCycle();
new ResizeObserver(chart).observe(byId('graph'));
