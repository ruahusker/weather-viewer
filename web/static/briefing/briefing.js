'use strict';
const el = (id) => document.getElementById(id);
const loc = { OMA: 'Omaha', LNK: 'Lincoln' };
const fmt = (opts, date) =>
  new Intl.DateTimeFormat('en-US', { timeZone: 'America/Chicago', ...opts }).format(new Date(date));
const hour = (date) => fmt({ weekday: 'short', hour: 'numeric' }, date);
const when = (date) =>
  fmt(
    {
      weekday: 'short',
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    },
    date,
  );
const runLabel = (r) => r.slice(4, 6) + '/' + r.slice(6, 8) + ' ' + r.slice(8) + 'Z';
const num = (n) => Math.round(n);
const pct = (n) => (Number.isFinite(n) ? num(n * 100) + '%' : '—');
const esc = (t) => String(t).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const state = { site: 'OMA', day: 0, chart: 'temp', timer: null, edition: null, checking: false };
try {
  if (localStorage.getItem('wxFcCity') === 'LNK') state.site = 'LNK';
} catch {}
async function fetchJson(path) {
  const r = await fetch(path, { cache: 'no-store', signal: AbortSignal.timeout(15000) });
  if (!r.ok) throw Error('Forecast unavailable');
  return r.json();
}
async function refresh() {
  if (state.checking || document.hidden) return;
  state.checking = true;
  try {
    const latest = await fetchJson('editions/latest.json?t=' + Date.now());
    if (!/^\d{8}T\d{6}Z$/.test(latest.edition)) throw Error('Bad edition');
    if (!state.edition) {
      const base = 'editions/' + latest.edition + '/';
      const packet = await fetchJson(base + 'forecast.json');
      if (packet.edition !== latest.edition) throw Error('Incomplete edition');
      mount(packet, base);
      state.edition = packet.edition;
    } else if (latest.edition > state.edition && el('audio').paused) {
      location.reload();
    } else {
      state.updateStatus();
      window.wxHours(state.site);
    }
  } catch (error) {
    console.warn('Forecast update', error);
    if (!state.edition)
      el('loading').textContent =
        'The forecast could not be loaded. We’ll retry automatically. The radar and models tabs are still available.';
    else state.updateStatus();
  } finally {
    state.checking = false;
  }
}
document.addEventListener('visibilitychange', refresh);
setInterval(refresh, 120000);
refresh();

function mount(data, base) {
  const { story: s, map: m, sites } = data;
  const snow = data.mode === 'snow';
  state.index = s.frame;
  state.layer = s.layer;
  state.day = data.focus;
  const valid = (i) => hour(data.times[i]) + ' CT';
  const day = (i) =>
    fmt({ weekday: 'short', month: 'short', day: 'numeric' }, data.dates[i] + 'T12:00:00Z');
  const issueHour = Number(fmt({ hour: 'numeric', hourCycle: 'h23' }, data.issue));
  const heading = issueHour < 12 ? 'Morning' : issueHour < 18 ? 'Afternoon' : 'Evening';
  el('editionTitle').textContent = 'Nebraska / ' + heading + ' forecast';
  el('issued').textContent = when(data.issue) + ' · AI forecast';
  el('focus').textContent = 'Show ' + valid(s.frame) + ' ↗';
  el('run').textContent = 'RRFS · ' + runLabel(sites.OMA.models.rrfs.run);
  const rangeLabels = document.querySelectorAll('.controls .mono');
  rangeLabels[0].textContent = hour(data.times[0]);
  rangeLabels[1].textContent = hour(data.times.at(-1));
  const desktop = el('desktop');
  if (window.frameElement)
    document.querySelector('.brand').innerHTML = '<span>Forecast <em>desk</em></span>';
  if (window.frameElement && parent.document.documentElement.classList.contains('fc-mobile')) {
    desktop.hidden = false;
    desktop.href = parent.location.pathname + '?view=desktop';
  }
  el('members').textContent =
    'Daily probabilities and high ranges use ' +
    Object.entries(data.parts)
      .map(([k, v]) => k.toUpperCase() + ' ' + runLabel(v))
      .join(', ') +
    '. Systems get equal weight. The forecast picks apply judgment to guidance. Model amounts use matched accumulation periods.';
  state.updateStatus = () => {
    const stale = Date.now() > Date.parse(data.nextIssue) + 30 * 60000;
    el('warning').hidden = !stale;
    el('warning').textContent =
      'Forecast update delayed. Last issued ' + when(data.issue) + '. Check NWS for current guidance.';
    const alerts = data.alerts[state.site];
    if (!Array.isArray(alerts)) {
      el('alerts').innerHTML =
        '<div class="advisory flex"><b>Alert status unavailable for ' + loc[state.site] +
        '</b><a href="https://www.weather.gov/oax/" target="_blank" rel="noopener">Check NWS for current alerts ↗</a></div>';
      return;
    }
    el('alerts').innerHTML = alerts
      .filter((a) => Date.parse(a.end) > Date.now())
      .map(
        (a) =>
          '<div class="advisory flex"><b>△ NWS ' +
          esc(a.event) +
          '</b><span>' +
          when(a.start) +
          ' – ' +
          when(a.end) +
          '</span><a href="https://www.weather.gov/oax/" target="_blank" rel="noopener">NWS Omaha ↗</a></div>',
      )
      .join('');
  };
  function weather(kind) {
    const shapes = {
      rain: 'M14 28a9 9 0 0 1-1-18 12 12 0 0 1 23 3 8 8 0 1 1 0 15ZM15 33l-3 7m12-7-3 7m12-7-3 7',
      moon: 'M25 4A19 19 0 1 0 44 29 18 18 0 0 1 25 4Z',
      sun: 'M14 24a10 10 0 1 1 20 0 10 10 0 1 1-20 0M24 3v5m0 32v5M3 24h5m32 0h5M9 9l4 4m22 22 4 4M9 39l4-4m22-22 4-4',
      snow: 'M24 4v40M7 14l34 20M7 34l34-20M18 8l6 6 6-6M18 40l6-6 6 6M8 21l8-2-2-8M40 27l-8 2 2 8M8 27l8 2-2 8M40 21l-8-2 2-8',
      wind: 'M5 17h22a6 6 0 1 0-6-6M3 25h35a5 5 0 1 0-5-5M8 33h16a6 6 0 1 1-6 6',
      cloud: 'M14 36a9 9 0 0 1-1-18 12 12 0 0 1 23 3 8 8 0 1 1 0 15Z',
    };
    return (
      '<svg width="36" height="36" viewBox="0 0 48 48" stroke="' +
      ({ sun: '#d69024', snow: '#48a7dc', wind: '#36a59c' }[kind] || '#89a8c4') +
      '" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' +
      shapes[kind] +
      '"/></svg>'
    );
  }
  for (const k of ['headline', 'deck', 'mapNote', 'outlook', 'discussionTitle', 'timingTitle'])
    el(k).textContent = s[k];
  el('transcript').textContent = s.audio + ' (Synthetic narration.)';
  el('timeline').innerHTML = s.checkpoints
    .map(
      (v, i) =>
        '<article class="moment">' +
        weather(v.icon) +
        '<div class="mono">' +
        esc(v.time) +
        '</div><h3>' +
        esc(v.title) +
        '</h3><p>' +
        esc(v.text) +
        '</p></article>',
    )
    .join('');
  el('analysis').innerHTML = s.analysis
    .map((v) => '<section><h3>' + esc(v.title) + '</h3><p>' + esc(v.text) + '</p></section>')
    .join('');
  el('cases').innerHTML = s.alternatives
    .map(
      (v, i) =>
        '<article><div class="k">' +
        ['Lower totals', 'Most likely', 'Higher totals'][i] +
        '</div><h3>' +
        esc(v.title) +
        '</h3><p>' +
        esc(v.text) +
        '</p></article>',
    )
    .join('');
  const sound = el('audio');
  el('listen').onclick = async () => {
    if (sound.paused) {
      try {
        await sound.play();
      } catch {
        sound.controls = true;
      }
    } else sound.pause();
  };
  el('read').onclick = () => {
    const show = el('transcript').hidden;
    el('transcript').hidden = !show;
    el('read').textContent = show ? 'Transcript −' : 'Transcript +';
    el('read').setAttribute('aria-expanded', show);
  };
  function audioState() {
    el('listenLabel').textContent = sound.paused ? 'Listen to the brief' : 'Pause briefing';
    el('listen').setAttribute(
      'aria-label',
      sound.paused ? 'Play audio briefing' : 'Pause audio briefing',
    );
  }
  sound.onplay = sound.onpause = audioState;
  sound.onloadedmetadata = sound.ontimeupdate = () => {
    const remaining = Math.ceil(sound.duration - (sound.ended ? 0 : sound.currentTime));
    if (Number.isFinite(remaining))
      el('duration').textContent =
        Math.floor(remaining / 60) + ':' + String(remaining % 60).padStart(2, '0');
  };
  sound.src = base + 'brief.mp3';

  for (const key of ['states', 'counties']) el(key).setAttribute('d', m[key]);
  function drawMap() {
    const i = state.index,
      f = m.frames[i],
      temp = state.layer === 'temp_2m',
      time = valid(i);
    el('slider').value = i;
    el('slider').setAttribute('aria-valuetext', time);
    el('valid').textContent = time;
    el('frame').src = base + f[state.layer];
    el('frame').alt =
      'RRFS ' +
      (temp ? 'air temperature' : 'simulated reflectivity') +
      ' forecast at ' +
      time +
      '. Omaha ' +
      num(sites.OMA.models.rrfs.temps[i]) +
      '°F, Lincoln ' +
      num(sites.LNK.models.rrfs.temps[i]) +
      '°F.';
    el('freeze').setAttribute('d', f.line);
    el('mapkey').textContent = f.line ? '– – 32°F air temperature' : 'RRFS forecast';
    el('legend').innerHTML =
      '<div class="gradient" style="background:linear-gradient(90deg,' +
      (temp
        ? '#caa8f2,#735693 15%,#5847aa 23%,#334cbe 31%,#1375c3 35%,#20abc3 40%,#278679 46%,#bd884a 54%,#d15d45 62%,#a43459 69%,#a31e62 81%,#74114d 92%,#3d1139'
        : '#264764,#157eb3,#3cd9c1,#f8cb5a,#fc6958,#d35fc6') +
      ')"></div><div class="between">' +
      (temp ? ['−20°', '0', '20', '40', '60', '80', '110°F'] : ['10', '20', '30', '40', '50', '60 dBZ'])
        .map((x) => '<span>' + x + '</span>')
        .join('') +
      '</div>';
    el('labels').innerHTML = Object.entries(m.cities)
      .map(([name, [x, y]]) => {
        const n = ['Omaha', 'Lincoln'].includes(name),
          major = [
            'North Platte',
            'Sioux Falls',
            'Des Moines',
            'Kansas City',
            'St. Louis',
            'Rapid City',
            'Wichita',
            'Rochester',
            'Valentine',
            'Peoria',
          ].includes(name);
        if (['Topeka', 'Columbia', 'Springfield', 'Davenport', 'Grand Island'].includes(name))
          return '';
        const offset =
          name === 'Lincoln' ? 48 : name === 'Omaha' ? -27 : name === 'Des Moines' ? -25 : -15;
        const labelX =
          x + (name === 'Des Moines' ? 76 : name === 'Rapid City' ? 52 : name === 'Omaha' ? -24 : 0);
        const key = name === loc[state.site];
        return (
          '<g class="' +
          (n || major ? '' : 'cityminor') +
          '">' +
          (key
            ? '<circle cx="' +
              x +
              '" cy="' +
              y +
              '" r="17" fill="none" stroke="#fff" stroke-width="3"/>'
            : '') +
          '<circle class="dot" cx="' +
          x +
          '" cy="' +
          y +
          '" r="' +
          (n ? 8 : 5) +
          '"/><text class="city ' +
          (n ? 'special' : major ? 'major' : '') +
          '" x="' +
          labelX +
          '" y="' +
          (y + offset) +
          '" text-anchor="middle">' +
          name +
          (temp || n
            ? ' ' +
              (n
                ? num(sites[name === 'Omaha' ? 'OMA' : 'LNK'].models.rrfs.temps[i])
                : f.cityTemps[name]) +
              '°'
            : '') +
          '</text></g>'
        );
      })
      .join('');
  }
  function stop() {
    clearInterval(state.timer);
    state.timer = null;
    el('play').setAttribute('aria-label', 'Play forecast');
    el('play').innerHTML =
      '<svg width="15" height="15" viewBox="0 0 16 16"><path d="M4 1L15 8L4 15Z" fill="currentColor"/></svg>';
  }
  el('play').onclick = () => {
    if (state.timer) {
      stop();
      return;
    }
    el('play').textContent = 'Ⅱ';
    el('play').setAttribute('aria-label', 'Pause forecast');
    state.timer = setInterval(() => {
      state.index = (state.index + 1) % m.frames.length;
      drawMap();
    }, 1100);
  };
  el('slider').oninput = (e) => {
    stop();
    state.index = Number(e.target.value);
    drawMap();
  };
  el('focus').onclick = () => {
    stop();
    state.index = s.frame;
    drawMap();
    el('map').scrollIntoView({ block: 'nearest' });
  };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stop();
  });
  window.addEventListener('message', (event) => {
    if (event.origin !== location.origin || event.source !== parent) return;
    if (event.data === 'wx-hide') {
      stop();
      sound.pause();
    }
    if (event.data === 'wx-show') refresh();
  });
  for (const btn of document.querySelectorAll('[data-layer]'))
    btn.onclick = () => {
      state.layer = btn.dataset.layer;
      for (const item of btn.parentElement.children) item.setAttribute('aria-pressed', btn === item);
      drawMap();
    };
  function chart() {
    const { models, trends } = sites[state.site],
      t = state.chart === 'temp';
    const palette = [
      ['ecmwf', '#1864c4'],
      ['gfs', '#d27519'],
      ['rrfs', '#07866f'],
      ['plains', '#9c36b5'],
    ];
    const label = (k) => models[k]?.name || (k === 'plains' ? 'FART' : k.toUpperCase());
    el('chartTitle').textContent =
      loc[state.site] + (t ? ' temperature forecasts' : ' precipitation revisions');
    el('subtitle').textContent = t
      ? 'Air temperature in °F · ' + valid(0) + ' to ' + valid(16)
      : 'Liquid equivalent, inches · ' + data.trendStart + ' to ' + data.trendEnd;
    if (t) {
      const active = palette.filter(([k]) => models[k]);
      const vals = active.flatMap(([k]) => models[k].temps.filter(Number.isFinite));
      const lo = 5 * Math.floor((Math.min(...vals) - 2) / 5),
        hi = Math.ceil((Math.max(...vals) + 2) / 5) * 5;
      const x = (i) => 36 + i * 23.5,
        y = (v) => 176 - ((v - lo) * 154) / (hi - lo);
      let plot = '';
      for (let v = lo; v <= hi; v += hi - lo > 35 ? 10 : 5) {
        plot +=
          '<path d="M36 ' +
          y(v) +
          'h376" stroke="#e6e9ed"/><text class="plottext" x="1" y="' +
          (y(v) + 4) +
          '">' +
          v +
          '°</text>';
      }
      if (lo <= 32 && hi >= 32)
        plot += '<path d="M36 ' + y(32) + 'h376" stroke="#394f66" stroke-dasharray="4 4"/>';
      for (const i of [0, 4, 8, 12, 16])
        plot +=
          '<text text-anchor="middle" class="plottext" x="' +
          x(i) +
          '" y="202">' +
          hour(data.times[i]).replace(' ', '').replace(' ', '') +
          '</text>';
      active.forEach(([key, color]) => {
        let path = '',
          pen = 'M';
        models[key].temps.forEach((v, i) => {
          if (!Number.isFinite(v)) {
            pen = 'M';
            return;
          }
          path += pen + x(i) + ' ' + y(v);
          pen = 'L';
          plot +=
            '<circle cx="' +
            x(i) +
            '" cy="' +
            y(v) +
            '" r="3" fill="' +
            color +
            '"><title>' +
            esc(label(key)) +
            ' · ' +
            valid(i) +
            ' · ' +
            v.toFixed(1) +
            '°F</title></circle>';
        });
        plot += '<path fill="none" stroke-width="2.8" stroke="' + color + '" d="' + path + '"/>';
      });
      el('chartNote').textContent =
        'Three-hour samples. ' +
        (lo <= 32 && hi >= 32 ? 'The dashed line marks freezing. ' : '') +
        active.map(([k]) => label(k) + ' ' + runLabel(models[k].run)).join(' · ');
      el('chart').innerHTML =
        '<div class="key">' +
        active
          .map(
            ([key, color]) =>
              '<span><i class="swatch" style="background:' +
              color +
              '"></i>' +
              esc(label(key)) +
              '</span>',
          )
          .join('') +
        '</div><svg class="plot" viewBox="0 0 448 218" role="img" aria-label="Comparison of model temperature forecasts">' +
        plot +
        '</svg>';
    } else {
      const max = Math.max(
        0.1,
        ...Object.values(trends)
          .flat()
          .map(([, v]) => v),
      );
      el('chart').innerHTML =
        palette
          .map(([k, color]) =>
            !trends[k]
              ? ''
              : '<div style="margin:18px 0"><b>' +
                esc(label(k)) +
                '</b>' +
                trends[k]
                  .map(
                    ([r, v]) =>
                      '<div class="plotrow" style="margin:5px 0"><span class="mono">' +
                      runLabel(r) +
                      '</span><div class="track"><div class="bar" style="background:' +
                      color +
                      ';width:' +
                      (v * 100) / max +
                      '%"></div></div><b class="mono">' +
                      v.toFixed(2) +
                      '″</b></div>',
                  )
                  .join('') +
                '</div>',
          )
          .join('') || 'No comparable runs available.';
      el('chartNote').textContent =
        'Oldest to newest for the same 24 hours. This is liquid precipitation, including melted snow.';
    }
  }
  function daily() {
    const d = sites[state.site].days,
      p = s[state.site],
      a = d[state.day];
    el('weekTitle').textContent = loc[state.site] + ' through ' + day(6);
    el('days').innerHTML = data.dates
      .map(
        (v, i) =>
          '<button data-date="' +
          v +
          '" aria-pressed="' +
          (state.day === i) +
          '" aria-label="' +
          day(i) +
          ', high ' +
          p.highs[i] +
          ' degrees" data-day="' +
          i +
          '"><span class="small">' +
          day(i).slice(0, 3) +
          '</span><span class="mono">' +
          v.slice(-2) +
          '</span><b>' +
          p.highs[i] +
          '°</b><span class="mono">' +
          pct(d[i].p_wet) +
          '</span></button>',
      )
      .join('');
    el('detail').innerHTML =
      '<div><h3>' +
      day(state.day) +
      ' · ' +
      p.highs[state.day] +
      '°F</h3><p>' +
      esc(p.days[state.day]) +
      '</p></div><div><b>' +
      num(a.tmax.p10) +
      '–' +
      num(a.tmax.p90) +
      '°F</b> middle 80% of highs<br><b>' +
      pct(a.p_wet) +
      '</b> chance of precipitation</div>';
    for (const item of el('days').children)
      item.onclick = () => {
        state.day = Number(item.dataset.day);
        daily();
        el('days').children[state.day].focus({ preventScroll: true });
      };
  }
  function compare(site) {
    const list = Object.values(site.models)
      .filter((v) => v.snow)
      .sort((a, b) => b.snow[1] - a.snow[1]);
    if (!snow || !list.length) {
      const high = site.days.map((d) => d.tmax);
      const low = Math.min(...high.map((v) => v.p10)) - 1,
        max = Math.max(...high.map((v) => v.p90)) + 1;
      el('compare').innerHTML =
        '<h3>How much could highs vary?</h3><p class="small">Middle 80% of ensemble daytime temperatures in °F</p>' +
        high
          .map(
            (t, i) =>
              '<div class="plotrow"><span>' +
              day(i).slice(0, 3) +
              '</span><div class="track"><div class="bar" style="margin-left:' +
              (100 * (t.p10 - low)) / (max - low) +
              '%;width:' +
              (100 * (t.p90 - t.p10)) / (max - low) +
              '%"></div></div><b class="mono">' +
              num(t.p10) +
              '–' +
              num(t.p90) +
              '°</b></div>',
          )
          .join('');
      return;
    }
    const split =
      [...Array(15)]
        .map((_, i) => i + 1)
        .filter((i) => list.every((v) => Number.isFinite(v.snowSeries[i])))
        .sort(
          (a, b) =>
            Math.abs(list[0].snowSeries[a] - list[0].snow[1] / 2) -
            Math.abs(list[0].snowSeries[b] - list[0].snow[1] / 2),
        )[0] || 8;
    const max = Math.max(0.1, ...list.map((v) => v.snow[1])) * 1.05;
    const rows = list.map((v) => [v.name, v.snowSeries[split], v.snow[1]]);
    el('compare').innerHTML =
      '<h3>How much falls by ' +
      hour(data.times[split]) +
      '?</h3><p class="small muted">Model snowfall in inches · ' +
      valid(0) +
      ' to ' +
      valid(16) +
      '</p><div class="key"><span><i class="swatch bar"></i>By ' +
      valid(split) +
      '</span><span><i class="swatch later"></i>Later</span></div>' +
      rows
        .map(
          ([name, a, b]) =>
            '<div class="plotrow"><span>' +
            esc(name) +
            '</span><div class="track"><div class="bar" style="width:' +
            (a * 100) / max +
            '%"></div><div class="later" style="width:' +
            ((b - a) * 100) / max +
            '%"></div></div><b class="mono">' +
            b.toFixed(2) +
            '″</b></div>',
        )
        .join('') +
      '<details><summary>Compare exact accumulations</summary><table style="width:100%;margin-top:10px;text-align:right" class="small"><thead><tr><th style="text-align:left">Model</th><th>Early</th><th>Later</th><th>Total</th></tr></thead><tbody>' +
      rows
        .map(
          ([name, a, b]) =>
            '<tr><td style="text-align:left">' +
            esc(name) +
            '</td><td>' +
            a.toFixed(2) +
            '″</td><td>' +
            (b - a).toFixed(2) +
            '″</td><td>' +
            b.toFixed(2) +
            '″</td></tr>',
        )
        .join('') +
      '</tbody></table></details>';
  }
  function render() {
    const key = state.site,
      city = loc[key],
      site = sites[key],
      p = s[key],
      obs = site.obs;
    for (const b of document.querySelectorAll('[data-site]'))
      b.setAttribute('aria-pressed', b.dataset.site === key);
    const d = site.days[data.focus];
    el('stats').innerHTML =
      '<div><span>' +
      city +
      (obs ? ' · ' + fmt({ hour: 'numeric', minute: '2-digit' }, obs.valid) : '') +
      '</span><b>' +
      (Number.isFinite(obs?.t) ? num(obs.t) + '°<i>F</i>' : '—') +
      '</b></div><div><span>' +
      day(data.focus).slice(0, 3) +
      ' daytime</span><b>' +
      p.highs[data.focus] +
      '°<i>F</i></b></div><div>' +
      (snow
        ? '<span>48-hour snow</span><b>' + p.snow.toFixed(1) + '<i>in</i></b>'
        : '<span>Precip · ' + day(data.focus).slice(0, 3) + '</span><b>' + pct(d.p_wet) + '</b>') +
      '</div>';
    el('snowTitle').textContent =
      city +
      ' · ' +
      (snow
        ? p.snow.toFixed(1) + ' inches'
        : p.highs[data.focus] + '°F ' + day(data.focus).slice(0, 3));
    el('lead').textContent = p.lead;
    el('rationale').textContent = p.rationale;
    el('oddsLabel').textContent =
      day(data.focus) + (snow ? ' snowfall' : ' liquid precipitation') + ' odds · ensemble guidance';
    el('odds').innerHTML = (
      snow
        ? [
            [1, d.p_snow_1],
            [3, d.p_snow_3],
          ]
        : [
            ['0.01', d.p_wet],
            ['0.10', d.p_qpf_01],
          ]
    )
      .map(
        ([n, a]) =>
          '<div><strong>' +
          pct(a) +
          '</strong> <span class="small">at least ' +
          n +
          '″</span><div class="track"><div class="bar" style="width:' +
          pct(a || 0) +
          '"></div></div></div>',
      )
      .join('');
    el('runs').textContent =
      'Point guidance (UTC). ' +
      Object.values(site.models)
        .map((v) => v.name + ' ' + runLabel(v.run))
        .join(' · ') +
      '.';
    drawMap();
    chart();
    compare(site);
    daily();
    state.updateStatus();
    window.wxHours(key);
  }
  for (const group of document.querySelectorAll('.location'))
    for (const [id, name] of Object.entries(loc)) {
      const b = document.createElement('button');
      b.dataset.site = id;
      b.textContent = name;
      b.onclick = () => {
        state.site = id;
        try {
          localStorage.setItem('wxFcCity', id);
        } catch {}
        render();
      };
      group.appendChild(b);
    }
  for (const b of document.querySelectorAll('[data-chart]'))
    b.onclick = () => {
      state.chart = b.dataset.chart;
      for (const v of b.parentElement.children) v.setAttribute('aria-pressed', b === v);
      chart();
    };
  for (const btn of document.querySelectorAll('[data-layer]'))
    btn.setAttribute('aria-pressed', btn.dataset.layer === state.layer);
  stop();
  render();
  el('loading').hidden = true;
  el('edition').hidden = false;
}
