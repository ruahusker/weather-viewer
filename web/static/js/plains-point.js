'use strict';

(() => {
  const el = id => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  let horizon = 84;
  let hours = [];
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const fmt = (x, unit = '', n = 0) => Number.isFinite(x) ? x.toFixed(n) + unit : '—';
  const percent = x => x > 0 && x < 1 ? '<1%' : x < 100 && x > 99 ? '>99%' : fmt(x, '%');
  const inches = x => x > 0 && x < 0.01 ? '<0.01 in' : fmt(x, ' in', 2);
  const nudge = (a, b, weight) => a + weight * (b - a);
  const compass = 'N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split(' ');
  const from = degrees => Number.isFinite(degrees) ? compass[Math.round(degrees/22.5) % 16] : '—';
  const validRun = id => /^[0-9]{10}$/.test(id);
  const colors = {orange:'#ffb17b', green:'#68e3c2', blue:'#80c8ff', purple:'#c3abff', yellow:'#f4d373'};
  const models = {
    temp: {
      label:'Temp', unit:'°F', parameter:'temp_2m',
      lines:[['temp_2m','Air',colors.orange], ['dewpoint_2m','Dew point',colors.green], ['apparent_temp','Feels like',colors.purple]],
      help:'The shaded area shows the estimated middle 80% of temperatures. Feels like uses wind chill or heat index when applicable.'
    },
    precip: {
      label:'Precip', unit:'%', parameter:'pop_1h',
      lines:[['pop_1h','Precip',colors.blue], ['prob_snow','Snow',colors.purple], ['prob_ice','Ice or sleet',colors.orange]],
      help:'Hourly chance of at least 0.01 inch of liquid precipitation, plus chances of reported snow and freezing precipitation. A station can report more than one type.'
    },
    phase: {
      label:'Type', unit:'%', parameter:'precip_phase', available:'phase_rain',
      lines:[['phase_rain','Rain',colors.green], ['phase_snow','Snow',colors.blue], ['phase_mix','Ice/mix','#ff93bb']],
      help:'These chances include traces at report time. The 1h precip figure above needs at least 0.01 inch over the hour. Rain includes drizzle. Ice/mix includes freezing rain or drizzle, sleet and mixed rain and snow.'
    },
    snow: {
      label:'6h snow', unit:'%', parameter:'snow_6h_ge01',
      lines:[['snow_6h_ge01','≥0.1 in',colors.blue], ['snow_6h_ge05','≥0.5 in',colors.purple]],
      help:'Chance of new snowfall in the six hours ending at the selected time, starting at forecast hour 6. Nearby hours share five of those six hours.'
    },
    wind: {
      label:'Wind', unit:' mph', parameter:'wind_speed',
      lines:[['wind_speed','Speed',colors.green], ['wind_gusts','Report',colors.orange],
        ['gust_p50','Max P50',colors.blue], ['gust_p90','Max P90',colors.purple]],
      help:'Peak wind is the reported gust when available or the sustained wind. Short-lived gusts can be stronger.'
    },
    gusts: {
      label:'Gust risk', unit:'%', parameter:'gust_ge40',
      lines:[['gust_ge40','≥40 mph',colors.yellow], ['gust_ge50','≥50 mph',colors.orange]],
      help:'Chance the strongest gust reaches each threshold in the hour ending at the selected time.'
    },
    sky: {
      label:'Sky', unit:'%', parameter:'cloud_cover',
      lines:[['cloud_cover','Sky cover',colors.blue], ['rh_2m','Humidity',colors.green]],
      help:'Sky cover estimates the portion of the sky covered by clouds at a weather station. Relative humidity is measured near the surface.'
    },
    energy: {
      label:'CAPE', unit:' J/kg', parameter:'cape',
      lines:[['cape','Surface',colors.orange], ['mlcape','Mixed layer',colors.green], ['mucape','Most unstable',colors.purple]],
      help:'Energy available to rising air through 200 mb. The three curves lift air from different starting conditions. A large value alone cannot tell you whether a storm will form.'
    },
    echoes: {
      label:'6h radar', unit:'%', parameter:'echo_35dbz_6h',
      lines:[['echo_35dbz_6h','≥35 dBZ',colors.blue], ['echo_45dbz_6h','≥45 dBZ',colors.orange]],
      help:'Chance that one or more of the six hourly scans ending at this time reaches the threshold within 20 km. Brief storms can pass between scans.'
    },
    storms: {
      label:'Storms', unit:'%', parameter:'thunder_1h',
      lines:[['thunder_1h','Thunder',colors.yellow], ['flash_40km','Lightning',colors.purple], ['echo_35dbz','35 dBZ',colors.blue]],
      help:'Thunder refers to station reports. Lightning covers flashes within 40 km in the last 10 minutes of the hour. Radar refers to at least three 3 km cells at 35 dBZ within 20 km.'
    }
  };
  const scales = {
    rh_pct: {range:[0,100], unit:'%', colors:['#463953','#684f63','#394666','#25537d','#1a7994','#1ea8aa','#6bd9c0','#d1f6de']},
    temp_c: {range:[-60,40], unit:'°C', colors:['#4f3b80','#805fb2','#5073ad','#388bb9','#1cb7c3','#afe0df','#fff3cc','#fcd67c','#e8904c','#d6563d','#933837']},
    speed: {range:[0,120], unit:' kt', colors:['#1b283c','#254d6a','#327d94','#4ab9af','#9eca76','#f2d878','#efa661','#ef715f','#cb5e90','#9162ba']}
  };
  const state = {
    hour: clamp(Math.round(Number(params.get('fxx')) || 0), 0, horizon),
    mode: Object.hasOwn(models, params.get('mode')) ? params.get('mode') : 'temp',
    altitude: 5000, cities:[], data:null, times:[], labels:[],
    load:0, controller:null, redraw:0, heatmap:null, expired:false
  };

  function text(id, message) {
    el(id).textContent = message;
  }

  function node(tag, content) {
    const item = document.createElement(tag);
    item.textContent = content;
    return item;
  }

  function readout(target, parts) {
    const entries = parts.map(([label, value, color]) => {
      const entry = node('span', label + ' ');
      const number = node('b', value);
      number.style.color = color || 'var(--ink)';
      entry.append(number);
      return entry;
    });
    el(target).replaceChildren(...entries);
  }

  function value(key, h = state.hour) {
    return state.data.series[key]?.[h];
  }

  /** Use absolute UTC hours across local daylight saving time transitions. */
  function times() {
    const zone = el('clock').value === 'UTC' ? 'UTC' : state.data.time_zone;
    const format = options => new Intl.DateTimeFormat('en-US',{timeZone:zone, ...options});
    const display = format({weekday:'short',month:'short',day:'numeric',hour:'numeric',timeZoneName:'short'});
    const weekday = format({weekday:'short'});
    const date = format({day:'numeric'});
    const clock = format({hour:'numeric',timeZoneName:'short'});
    const start = Date.parse(state.data.init_time);
    state.times = hours.map(h => new Date(start + h * 3600000));
    state.labels = state.times.map(time => {
      const parts = clock.formatToParts(time);
      const part = key => parts.find(p => p.type === key)?.value || '';
      const hour = part('hour') + ' ' + part('dayPeriod');
      return {
        date:display.format(time), day:weekday.format(time) + ' ' + date.format(time), hour, zone:part('timeZoneName'),
        tick:hour.replace(' ', '').toLowerCase()
      };
    });
  }

  function setSummary() {
    const d = state.data.series;
    const temperature = d.temp_2m[state.hour];
    const max = Math.max(...d.temp_2m);
    const min = Math.min(...d.temp_2m);
    const summary = [
      ['Air temp',fmt(temperature,'°F'), 'Feels ' + fmt(value('apparent_temp'),'°')],
      ['Wind',fmt(value('wind_speed'),' mph'), 'Peak ' + fmt(value('wind_gusts'),' mph')],
      ['1h precip',percent(value('pop_1h')), state.hour ? inches(value('precip')) : 'Analysis'],
      [horizon + 'h range',fmt(min,'°') + ' – ' + fmt(max,'°'), 'Hourly lows and highs'],
      [horizon + 'h total', inches(value('precip_total',horizon)), 'Liquid equivalent']
    ];
    el('headlines').replaceChildren(...summary.map(([label,number,note]) => {
      const item = node('div','');
      const unit = number.match(/ (mph|in)$/);
      const main = node('dd',unit ? number.slice(0,-unit[0].length) : number);
      if (unit) main.append(node('em',unit[0]));
      item.append(node('dt',label),main,node('dd',note));
      return item;
    }));
  }

  function updateLinks() {
    const [name, lat, lon] = state.cities[+el('place').value];
    const run = state.data.run_id;
    const mode = models[state.mode];
    const h = state.hour;
    const query = new URLSearchParams({run,lat,lon,fxx:h,mode:state.mode,clock:el('clock').value});
    const map = new URLSearchParams({run,lat,lon,fxx:h,view:'models',model:'plains',z:8,
      param:Number.isFinite(value(mode.available || mode.parameter)) ? mode.parameter : 'temp_2m'});
    el('map').href = '/wx/?' + map;
    el('guide').href = '/static/plains.html?run=' + run;
    document.title = name + ' · ' + horizon + '-hour forecast · FART';
    // Only update share links after the pointer settles. Some browsers limit rapid history changes.
    clearTimeout(state.history);
    state.history = setTimeout(() => history.replaceState(null, '', '?' + query), 180);
  }

  function table() {
    text('clock-label', 'Time · ' + state.labels[0].zone);
    const rows = hours.map(h => {
      const row = document.createElement('tr');
      const label = state.labels[h];
      const select = node('button', label.day + ' · ' + label.hour);
      select.type = 'button';
      select.setAttribute('aria-label', 'Select ' + label.date + ' forecast hour ' + h);
      select.addEventListener('click', function selectForecastHour() {
        chooseHour(h);
        el('hour').focus({preventScroll:true});
        el('content').scrollIntoView({block:'start'});
      });
      row.insertCell().append(select);
      for (const key of ['temp_2m','dewpoint_2m','apparent_temp','wind_speed','wind_from','wind_gusts','pop_1h','precip','cloud_cover']) {
        const v = value(key,h);
        const unit = state.data.units[key];
        row.insertCell().textContent = key === 'wind_from' ? from(v) : key === 'precip' ? inches(v) :
          unit === '%' ? percent(v) : fmt(v, unit === '°F' ? '°' : ' ' + unit);
      }
      return row;
    });
    el('hours').replaceChildren(...rows);
  }

  /** Numeric data only. The hour ending times in the download are unambiguous UTC. */
  function download() {
    const {grid_lat:lat,grid_lon:lon,series,run_id:run} = state.data;
    const keys = Object.keys(series);
    const unitName = unit => unit.replace('°','deg').replace('%','pct').replace('/','_per_').replace(/[^a-zA-Z0-9_]/g,'');
    const columns = keys.map(k => k + '_' + unitName(state.data.units[k]));
    const rows = [['valid_utc','forecast_hour','grid_lat','grid_lon',...columns]];
    hours.forEach(h => rows.push([state.times[h].toISOString(),h,lat,lon,...keys.map(k => value(k,h) ?? '')]));
    const content = rows.map(row => row.join(',')).join('\r\n') + '\r\n';
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([content], {type:'text/csv;charset=utf-8'}));
    a.download = 'FART-' + run + '-' + lat + '-' + Math.abs(lon) + 'W.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  /** Shared plot margins align the selected hour on both charts. */
  function geometry(canvas) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const left = width < 450 ? 34 : 46;
    const right = width - (width < 450 ? 17 : 23);
    const top = 14;
    const bottom = height - 43;
    return {width,height,top,bottom,left,right,x:h => left + h / Math.max(1, horizon) * (right - left)};
  }

  function drawLine(ctx, x0, y0, x1, y1, color, thickness = 1) {
    ctx.beginPath();
    ctx.moveTo(x0,y0);
    ctx.lineTo(x1,y1);
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;
    ctx.stroke();
  }

  function frame(canvas) {
    const g = geometry(canvas);
    const scale = clamp(window.devicePixelRatio || 1,1,3);
    const w = Math.round(g.width * scale), h = Math.round(g.height * scale);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(scale,0,0,scale,0,0);
    ctx.clearRect(0,0,g.width,g.height);
    ctx.font = (g.width < 450 ? '10' : '11') + 'px "Geist Mono",monospace';
    ctx.lineJoin = 'round';
    ctx.textBaseline = 'middle';
    return {...g,ctx};
  }

  function axis(g, y, ticks, label, dark = false) {
    const {ctx,left,right,bottom,top,x,width} = g;
    ctx.textAlign = 'right';
    for (const t of ticks) {
      drawLine(ctx,left,y(t),right,y(t),dark ? '#0e192838' : '#26323e');
      ctx.fillStyle = '#a3b5c7';
      ctx.fillText(label(t),left-7,y(t));
    }
    const every = width < 410 ? 12 : width < 760 ? 6 : 3;
    ctx.textAlign = 'center';
    let lastDay = '';
    for (let h = 0; h <= horizon; h += every) {
      const {tick,day} = state.labels[h];
      const position = x(h);
      drawLine(ctx,position,top,position,bottom,dark ? '#13253b33' : '#27344288');
      ctx.fillStyle = '#bac9d8';
      ctx.fillText(tick,position,bottom+14);
      if (day !== lastDay) {
        ctx.fillStyle = '#76a5c9';
        ctx.textAlign = h === horizon ? 'right' : 'left';
        ctx.fillText(day,position,bottom+31);
        ctx.textAlign = 'center';
        lastDay = day;
      }
    }
    drawLine(ctx,x(state.hour),top-3,x(state.hour),bottom+2,'#f7fbffbf',1.25);
  }

  function surface() {
    const choice = models[state.mode];
    const lines = choice.lines.filter(([key]) => state.data.series[key]);
    const temp = state.mode === 'temp';
    const g = frame(el('surface-plot'));
    const {ctx,top,bottom,left,right,x} = g;
    const wind = state.mode === 'wind';
    const choose = temp && !!state.data.series.dewpoint_2m_p10 && !!state.data.series.dewpoint_2m_p90;
    el('band-label').hidden = !choose;
    const field = wind ? 'wind_speed' : choose ? el('band').value : 'temp_2m';
    const spread = [field + '_p10', field + '_p90'];
    const showBand = (temp || wind) && spread.every(k => state.data.series[k]);
    const shade = field === 'temp_2m' ? colors.orange : colors.green;
    const keys = lines.map(line => line[0]).concat(showBand ? spread : []);
    const samples = keys.flatMap(k => state.data.series[k] || []).filter(Number.isFinite);
    const low = temp ? Math.min(...samples)-1 : 0;
    const high = Math.max(...samples) + (temp ? 1 : 0);
    const step = [1,2,5,10,15,20,25,50,100,200,250,500,1000,2000,5000].find(n => n >= (high-low)/5) || 5000;
    const min = Math.floor(low/step) * step;
    const max = Math.max(min + 3*step,Math.ceil(high/step) * step);
    const ticks = Array.from({length:Math.round((max-min)/step)+1},(_,i) => min + i*step);
    const y = v => bottom - (v - min) / (max - min) * (bottom-top);
    const tick = v => v + (temp ? '°' : choice.unit === '%' ? '%' : '');
    const readings = lines.map(([key,label,color]) =>
      [label, choice.unit === '%' ? percent(value(key)) : fmt(value(key),choice.unit),color]);
    if (wind) readings.push(['From', from(value('wind_from'))]);
    if (showBand && spread.every(k => Number.isFinite(value(k)))) {
      readings.push(['P10–P90', fmt(value(spread[0]), '', 1) + ' to ' + fmt(value(spread[1]), choice.unit, 1), shade]);
    }
    readout('surface-key',readings);
    const quantity = wind ? 'sustained wind speed' : field === 'temp_2m' ? 'temperature' : 'dew point';
    const detail = wind && lines.length > 2
      ? 'Report uses the gust or sustained wind at report time. Max estimates the strongest gust within the hour. P50 is the median and P90 is the high-end estimate.'
      : temp ? 'Feels like uses wind chill or heat index when applicable.' : choice.help;
    const band = showBand ? 'Shading shows the estimated middle 80% of ' + quantity + ' forecasts from hour 1. ' : '';
    text('description', band + detail);
    axis(g,y,ticks,tick);
    if (showBand) {
      const valid = hours.filter(h => spread.every(k => Number.isFinite(value(k,h))));
      ctx.fillStyle = shade + '28';
      ctx.beginPath();
      for (const h of valid) ctx.lineTo(x(h),y(value(spread[0],h)));
      for (const h of valid.reverse()) ctx.lineTo(x(h),y(value(spread[1],h)));
      ctx.closePath();
      ctx.fill();
    }
    if (temp && min < 32 && max > 32) {
      ctx.setLineDash([4,5]);
      drawLine(ctx,left,y(32),right,y(32),'#84bdf2b0');
      ctx.setLineDash([]);
    }
    for (const [key, ,color] of [...lines].reverse()) {
      ctx.strokeStyle = color;
      ctx.lineWidth = key === choice.parameter ? 2.6 : 1.7;
      ctx.beginPath();
      let gap = true;
      for (const h of hours) {
        const v = value(key,h);
        if (!Number.isFinite(v)) { gap = true; continue; }
        if (gap) ctx.moveTo(x(h),y(v));
        else ctx.lineTo(x(h),y(v));
        gap = false;
      }
      ctx.stroke();
      const here = value(key);
      if (Number.isFinite(here)) {
        ctx.beginPath();
        ctx.arc(x(state.hour),y(here),4,0,2*Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = '#10161d';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    }
  }

  /** Sample a height inside a pair of forecast levels. Never fill above the profile. */
  function vertical(h,ft) {
    const section = state.data.section;
    const heights = section.height_m[h];
    const z = ft * 0.3048;
    let lower = 0;
    for (let j = 1; j < heights.length; j++) {
      if (!Number.isFinite(heights[j]) || heights[j] <= heights[lower]) continue;
      if (z > heights[j]) { lower = j; continue; }
      const f = clamp((z-heights[lower])/(heights[j]-heights[lower]),0,1);
      const sample = key => nudge(section[key][h][lower], section[key][h][j], f);
      const u = sample('u_kt'), v = sample('v_kt');
      const speed = Math.hypot(u,v);
      const direction = speed >= 1 ? (270 - Math.atan2(v,u)*180/Math.PI + 360)%360 : null;
      return {temp_c:sample('temp_c'),rh_pct:sample('rh_pct'),speed,direction};
    }
    return null;
  }

  // The square-root height scale expands the lowest few thousand feet.
  const roof = 30000;
  const altitude = fraction => roof * fraction * fraction;

  function palette({colors,range}) {
    const channels = colors.map(c => c.slice(1).match(/../g).map(v => parseInt(v,16)));
    const table = Array.from({length:256}, (_,i) => {
      const x = i / 255 * (channels.length-1);
      const j = Math.min(Math.floor(x),channels.length-2);
      return channels[j].map((v,k) => Math.round(nudge(v,channels[j+1][k],x-j)));
    });
    return v => table[clamp(Math.round((v-range[0]) * 255 / (range[1]-range[0])),0,255)];
  }

  /** Rasterize hourly columns. Interpolate only between adjacent valid samples. */
  function heatmap(field) {
    const canvas = document.createElement('canvas');
    const w = canvas.width = 16 * horizon + 1, h = canvas.height = 360;
    const ctx = canvas.getContext('2d');
    const raster = ctx.createImageData(w,h);
    const map = palette(scales[field]);
    for (let j = 0; j < h; j++) {
      const height = altitude((h-1-j)/(h-1));
      const samples = hours.map(index => vertical(index,height)?.[field]);
      for (let i = 0; i < w; i++) {
        const t = i / 16;
        const left = Math.max(0, Math.min(horizon-1,Math.floor(t)));
        const v = horizon ? nudge(samples[left],samples[left+1],t-left) : samples[0];
        if (!Number.isFinite(v)) continue;
        const color = map(v);
        const at = 4*(j*w+i);
        raster.data[at] = color[0];
        raster.data[at+1] = color[1];
        raster.data[at+2] = color[2];
        raster.data[at+3] = 255;
      }
    }
    ctx.putImageData(raster,0,0);
    const key = scales[field];
    const bar = node('i','');
    bar.style.background = 'linear-gradient(90deg,' + key.colors.join(',') + ')';
    el('scale').replaceChildren(node('span',key.range[0]+key.unit),bar,node('span',key.range[1]+key.unit));
    return canvas;
  }

  function aloft() {
    if (!state.data.section) return;
    const g = frame(el('section-plot'));
    const {ctx,top,bottom,left,right,x} = g;
    const y = feet => bottom - (bottom-top)*Math.sqrt(feet/roof);
    if (!state.heatmap) state.heatmap = heatmap(el('field').value);
    ctx.drawImage(state.heatmap,left,top,right-left,bottom-top);
    axis(g,y,[0,1000,3000,6000,10000,15000,22000,30000],v => v ? v/1000+'k' : '0 ft',true);
    if (state.data.series.frzlvl) {
      ctx.beginPath();
      let gap = true;
      for (const h of hours) {
        const height = value('frzlvl',h);
        if (!Number.isFinite(height) || height <= 0 || height > roof) {gap = true; continue;}
        if (gap) ctx.moveTo(x(h),y(height));
        else ctx.lineTo(x(h),y(height));
        gap = false;
      }
      ctx.strokeStyle = '#13243968';
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.setLineDash([5,4]);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.45;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const feet = state.altitude;
    const point = vertical(state.hour,feet);
    drawLine(ctx,left,y(feet),right,y(feet),'#ffffff88');
    ctx.beginPath();
    ctx.arc(x(state.hour),y(feet),4.5,0,2*Math.PI);
    ctx.fillStyle = '#10161d';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    readout('profile-key', [['Height',feet.toLocaleString('en-US')+' ft'],['Temp',fmt(point?.temp_c,'°C',1)],
      ['Humidity',fmt(point?.rh_pct,'%')],['Wind',from(point?.direction)+' '+fmt(point?.speed,' kt')]]);
    const plot = el('section-plot');
    plot.setAttribute('aria-valuenow',feet);
    const details = Array.from(el('profile-key').children, item => item.textContent).join(', ');
    plot.setAttribute('aria-valuetext',state.labels[state.hour].date + ', ' + details);
  }

  function render() {
    state.redraw = 0;
    if (el('content').hidden || !state.data) return;
    const {hour,labels} = state;
    text('when',labels[hour].date);
    text('frame','F' + String(hour).padStart(2,'0'));
    el('previous').disabled = hour === 0;
    el('next').disabled = hour === horizon;
    el('hour').value = hour;
    el('hour').setAttribute('aria-valuetext',labels[hour].date);
    for (const button of el('modes').children) {
      button.setAttribute('aria-pressed',String(button.dataset.mode === state.mode));
    }
    el('hours').querySelector('[aria-current]')?.removeAttribute('aria-current');
    el('hours').children[hour].setAttribute('aria-current','true');
    setSummary();
    surface();
    aloft();
    updateLinks();
  }

  function paint() {
    if (!state.redraw) state.redraw = requestAnimationFrame(render);
  }

  function chooseHour(h) {
    state.hour = clamp(Math.round(h),0,horizon);
    paint();
  }

  function inspect(event) {
    const canvas = event.currentTarget;
    const box = canvas.getBoundingClientRect();
    const g = geometry(canvas);
    const f = clamp((event.clientX-box.left-g.left)/(g.right-g.left),0,1);
    if (canvas.id === 'section-plot') {
      const height = altitude(clamp((box.top+g.bottom-event.clientY)/(g.bottom-g.top),0,1));
      state.altitude = Math.round(height/100)*100;
    }
    chooseHour(f*horizon);
  }

  function changeClock() {
    if (el('content').hidden || !state.data) return;
    times();
    table();
    paint();
  }

  /** Keyboard access to every hour and the same 100 ft steps as the pointer. */
  function inspectLevel(event) {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    const step = event.shiftKey ? 1000 : 100;
    switch (event.key) {
      case 'ArrowLeft': chooseHour(state.hour-1); break;
      case 'ArrowRight': chooseHour(state.hour+1); break;
      case 'ArrowUp': state.altitude += step; break;
      case 'ArrowDown': state.altitude -= step; break;
      case 'PageUp': state.altitude += 1000; break;
      case 'PageDown': state.altitude -= 1000; break;
      case 'Home': state.altitude = 0; break;
      case 'End': state.altitude = roof; break;
      default: return;
    }
    event.preventDefault();
    state.altitude = clamp(state.altitude,0,roof);
    paint();
  }

  function modes() {
    const visible = Object.keys(models).filter(k => state.data.series[models[k].available || models[k].parameter]);
    if (!visible.includes(state.mode)) state.mode = 'temp';
    el('modes').replaceChildren(...visible.map(mode => {
      const button = node('button',models[mode].label);
      button.type = 'button';
      button.dataset.mode = mode;
      button.addEventListener('click',function selectMode() {state.mode = mode; paint();});
      return button;
    }));
  }

  async function load(url,signal) {
    const response = await fetch(url,{signal,cache:'no-cache'});
    if (!response.ok) throw new Error('Unavailable point forecast');
    return response.json();
  }

  let refreshPoint;
  async function forecast(refresh = false) {
    clearTimeout(refreshPoint);
    const token = ++state.load;
    state.controller?.abort();
    state.controller = new AbortController();
    const run = el('run').value;
    const [,lat,lon] = state.cities[Number(el('place').value)];
    if (refresh !== true) {
      text('notice','Loading the point forecast…');
      el('content').hidden = true;
    }
    clearTimeout(state.history);
    try {
      const url = '/api/plains/' + run + '/point?' + new URLSearchParams({lat,lon});
      const data = await load(url,state.controller.signal);
      if (token !== state.load) return;
      if (data.model !== 'plains' || run !== data.run_id) throw new Error('Run mismatch');
      const end = data.series.temp_2m.length - 1;
      const length = data.forecast_horizon ?? end;
      if (![48, 60, 84].includes(length) || end < 0 || end > length || data.horizon !== end ||
          (end < length && data.is_complete !== false)) throw new Error('Incomplete forecast');
      horizon = end;
      hours = Array.from({length:horizon+1}, (_, h) => h);
      state.hour = clamp(state.hour, 0, horizon);
      el('hour').max = String(horizon);
      text('allHours', end < length ? 'Available hours' : 'All ' + horizon + ' hours');
      state.data = data;
      state.heatmap = null;
      const gridZone = new Intl.DateTimeFormat('en-US', {timeZone:data.time_zone, timeZoneName:'longGeneric'})
        .formatToParts(new Date(data.init_time)).find(part => part.type === 'timeZoneName');
      el('clock').options[0].text = gridZone?.value.replace(/ Time$/, '') || 'Grid time';
      const z = data.section ? ' · ' + Math.round(data.section.elevation_m/0.3048).toLocaleString('en-US') + ' ft MSL' : '';
      text('coordinates','Grid ' + data.grid_lat.toFixed(3) + '°N, ' + Math.abs(data.grid_lon).toFixed(3) + '°W' + z);
      let warning = state.expired ? 'That run has expired. Showing the latest available run.' : '';
      if (end < length) {
        warning += ' Updating · Through hour ' + end + ' of ' + length + '.';
        refreshPoint = setTimeout(() => forecast(true), 30000);
      } else {
        const selected = el('run').selectedOptions[0];
        selected.text = selected.text.replace(' · Updating', '');
      }
      if (Date.now() - Date.parse(data.init_time) >= 10800000) {
        warning += ' This run is at least three hours old. Check the issue time.';
      }
      text('notice', warning.trim());
      state.expired = false;
      el('aloft').hidden = !data.section;
      el('content').hidden = false;
      modes();
      changeClock();
    } catch (err) {
      if (token !== state.load) return;
      if (refresh === true) {
        text('notice','Showing the last available hours. Checking for an update…');
        refreshPoint = setTimeout(() => forecast(true), 60000);
        return;
      }
      text('coordinates','Forecast unavailable for this location');
      text('notice','Choose another run or a location inside this run’s forecast area.');
    }
  }

  async function init() {
    try {
      const all = await load('/api/runs?model=plains');
      const ready = all.filter(r => (r.is_complete || r.completed_fxx?.length) && validRun(r.run_id));
      if (!ready.length) throw new Error('No runs');
      const requested = params.get('run');
      const run = ready.find(r => r.run_id === requested) || ready[0];
      state.expired = Boolean(requested && requested !== run.run_id);
      const runDate = new Intl.DateTimeFormat('en-US',{day:'numeric',month:'short',timeZone:'UTC'});
      for (const r of ready) {
        const latest = !r.is_complete ? ' · Updating' : r === ready[0] ? ' · Latest' : '';
        el('run').add(new Option(runDate.format(new Date(r.init_time)) + ' · ' + r.run_id.slice(-2) + 'Z' + latest,r.run_id));
      }
      el('run').value = run.run_id;
      el('clock').value = params.get('clock') === 'UTC' ? 'UTC' : 'auto';
      const catalog = await load('/rendered/plains/' + run.run_id + '/temp_2m/cities.json');
      state.cities = [...catalog.cities].sort((a,b) => a[0].localeCompare(b[0]));
      const [lat,lon] = ['lat','lon'].map(k => params.has(k) ? Number(params.get(k)) : NaN);
      let index = state.cities.findIndex(c => c[0] === 'Lincoln');
      if (Number.isFinite(lat) && Number.isFinite(lon)) {
        index = state.cities.findIndex(c => c[1] === lat && c[2] === lon);
        if (index === -1) {
          state.cities.unshift(['Selected point',lat,lon]);
          index = 0;
        }
      }
      el('place').replaceChildren(...state.cities.map(([name],i) => new Option(name,String(i))));
      el('place').value = String(Math.max(0,index));
      el('place').addEventListener('change',forecast);
      el('run').addEventListener('change',forecast);
      el('clock').addEventListener('change',changeClock);
      el('field').addEventListener('change',function changeField() {state.heatmap = null; paint();});
      el('hour').addEventListener('input',function slide() { chooseHour(+this.value); });
      el('previous').addEventListener('click',function previousHour() {chooseHour(state.hour-1);});
      el('next').addEventListener('click',function nextHour() {chooseHour(state.hour+1);});
      el('band').addEventListener('change', surface);
      el('download').addEventListener('click',download);
      el('section-plot').addEventListener('keydown',inspectLevel);
      for (const canvas of document.querySelectorAll('canvas')) {
        canvas.addEventListener('pointerdown', inspect);
        canvas.addEventListener('pointermove',function follow(event) {
          if (event.pointerType === 'mouse' || event.buttons) inspect(event);
        });
      }
      window.addEventListener('resize',paint);
      document.fonts.ready.then(paint);
      await forecast();
    } catch (err) {
      text('notice','This point forecast could not be loaded. Return to the map or refresh later.');
    }
  }

  init();
})();
