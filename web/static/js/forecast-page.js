/* WX Viewer — Forecast front page.
   Adds a "Forecast" tab in front of the map app (the old Home tab becomes "Map") and renders
   the AI forecast discussion published by the Nebraska desk to /static/forecast/forecast.json.
   The map remains mounted behind Forecast. Notify the active viewer when visibility changes. */
(() => {
  'use strict';
  const DATA = (window.WX_FORECAST_BASE || '/static/forecast/').replace(/\/?$/, '/');
  const REFRESH_MS = 5 * 60 * 1000;
  const STALE_MIN = 75;
  const CT = 'America/Chicago';
  const fmt = (o) => new Intl.DateTimeFormat('en-US', { timeZone: CT, ...o });
  const fTime = fmt({ hour: 'numeric', minute: '2-digit' });
  const fWhen = fmt({ weekday: 'short', hour: 'numeric', minute: '2-digit' });
  const fWd = fmt({ weekday: 'short' });
  const fMd = fmt({ month: 'short', day: 'numeric' });
  const fDay = fmt({ weekday: 'long' });
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  const round = (v) => (v == null || !Number.isFinite(+v) ? '--' : String(Math.round(v)));
  const tOf = (iso) => Date.parse(iso);
  const DIRS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  const SKY = { CLR: 'Clear', SKC: 'Clear', FEW: 'Mostly clear', SCT: 'Partly cloudy', BKN: 'Mostly cloudy', OVC: 'Overcast', VV: 'Obscured' };
  const WX = [['TS', 'Thunderstorm'], ['FZRA', 'Freezing rain'], ['FZDZ', 'Freezing drizzle'], ['PL', 'Sleet'], ['SN', 'Snow'], ['RA', 'Rain'], ['DZ', 'Drizzle'], ['FG', 'Fog'], ['BR', 'Mist'], ['HZ', 'Haze']];
  // Match the city hubs in the Mac wx-desk publisher (app/config.py).
  const CITY_LL = { LNK: [40.8136, -96.7026], OMA: [41.2565, -95.9345] };
  const TILE_KEY = 'key=cb1_2l3n_1_eb188b07acba78da03ca3c9c'; // same Carto key the map app uses
  const VIEWS = ['home', 'models', 'satellite', 'radar', 'surface'];  // map views that a shared link can open

  const S = {
    data: null,
    city: (() => { try { return localStorage.getItem('wxFcCity') === 'OMA' ? 'OMA' : 'LNK'; } catch { return 'LNK'; } })(),
    active: false,
    discussionStamp:null, day:null, trend:"high", window:7, mobile: false, title: document.title, players: [],
  };

  const fHour = fmt({ hour: 'numeric', hourCycle: 'h23' });
  function kindOf(o) {
    const w = String(o?.wx || '');
    if (/TS/.test(w)) return 'storm';
    if (/SN|PL|FZ|GS/.test(w)) return 'snow';
    if (/RA|DZ|SH/.test(w)) return 'rain';
    if (/FG|BR|HZ/.test(w)) return 'fog';

    if (o?.sky === 'OVC' || o?.sky === 'VV' || o?.sky === 'BKN') return 'cloud';
    if (o?.sky === 'SCT') return 'partly';
    if (!['CLR','SKC','FEW'].includes(o?.sky)) return 'unknown';
    return daylight(Date.now()) ? 'sun' : 'moon';
  }
  const CLOUD = '<path d="M7 18.5h10.2a4.3 4.3 0 0 0 .5-8.6 6.2 6.2 0 0 0-12 1.5A3.6 3.6 0 0 0 7 18.5z"/>';
  const CLOUD_HI = '<path d="M7 15h10.2a4 4 0 0 0 .5-8 6 6 0 0 0-11.6 1.4A3.3 3.3 0 0 0 7 15z"/>';
  const ICONS = {
    down: '<path d="M6 9l6 6 6-6"/>',
    pin: '<path d="M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 0 1 16 0z"/><circle cx="12" cy="10" r="3"/>',
    dry: '<path d="M14 13a5 5 0 1 1-6 0V5a3 3 0 1 1 6 0zM11 9v8m6-12h3m-3 4h2"/>',
    sun: '<circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/>',
    moon: '<path d="M19.5 14.6A7.8 7.8 0 1 1 9.4 4.5a6.2 6.2 0 0 0 10.1 10.1z"/>',
    partly: '<path d="M8.5 2.8v1.6M3.1 8.2h1.6M4.7 4.4l1.1 1.1M12.3 4.4l-1.1 1.1"/><path d="M5.4 11.2a3.6 3.6 0 0 1 6.3-3.6"/><path d="M8.6 20h8.7a3.8 3.8 0 0 0 .4-7.6 5.3 5.3 0 0 0-10.2 1.3A3.2 3.2 0 0 0 8.6 20z"/>',
    cloud: CLOUD,
    rain: CLOUD_HI + '<path d="M8.5 18l-1 2.5M12.5 18l-1 2.5M16.5 18l-1 2.5"/>',
    snow: CLOUD_HI + '<path d="M8 19.5h.01M12 18.5h.01M16 19.5h.01M10 21.5h.01M14 21.5h.01" stroke-width="2.6"/>',
    storm: CLOUD_HI + '<path d="M12.5 15.5l-2 3.5h3l-2 3.5"/>',
    fog: '<path d="M4 9h16M6 13h12M4 17h16"/>',
    drop: '<path d="M12 3.5s-6 6.6-6 10.6a6 6 0 0 0 12 0c0-4-6-10.6-6-10.6z"/>',
    flake: '<path d="M12 3v18M4.2 7.5l15.6 9M4.2 16.5l15.6-9M9.5 4.5 12 6l2.5-1.5M9.5 19.5 12 18l2.5 1.5"/>',
  };
  const icon = (k, cls = '') => `<svg class="fc-ico ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[k] || ICONS.cloud}</svg>`;

  const sky = (o) => {
    if (o?.wx) { const h = WX.find(([k]) => String(o.wx).includes(k)); if (h) return (String(o.wx).startsWith('-') ? 'Light ' : String(o.wx).startsWith('+') ? 'Heavy ' : '') + (String(o.wx).match(/^[-+]/) ? h[1].toLowerCase() : h[1]); }
    return SKY[o?.sky] || o?.sky || '';
  };
  const wind = (o) => {
    if (o?.wspd == null) return '--';
    const mph = Math.round(o.wspd * 1.15078);
    if (mph < 3) return 'Calm';
    return `${o.wdir == null ? '' : DIRS[Math.round((o.wdir % 360) / 22.5) % 16]} ${mph} mph` + (o.wgst ? `, gusts ${Math.round(o.wgst * 1.15078)}` : '');
  };
  /* ---------- Shell: tab, view, URL handling ---------- */
  const view = document.createElement('div');
  view.id = 'forecastView';
  view.hidden = true;
  view.setAttribute('role', 'tabpanel');
  view.setAttribute('aria-labelledby', 'tabForecast');
  view.innerHTML = `<div class="fc-wrap">
    <div class="fc-alerts" id="fcAlerts" aria-live="polite"></div>
    <div id="wx-evening">
      <div class="mast" id="fcMast">
        <div class="stars" id="fcSky" aria-hidden="true"></div>
        <header>
          <div class="row brand">${icon('pin')}NEBRASKA</div>
          <div class="cities" role="group" aria-label="City">
            <button data-city="LNK">Lincoln</button><button data-city="OMA">Omaha</button>
          </div>
        </header>
        <div class="hero">
          <div class="station" id="fcNow"></div>
          <div id="fcLead"><p>Loading forecast…</p></div>
        </div>
      </div>
      <div id="wx-content">
        <section id="fcWeek" class="fc-section" tabindex="-1">
          <div id="fcOutlook"></div>
          <div id="fcDelta"></div>
          <div id="fcHourly"></div>
        </section>
        <article id="fcDisc" tabindex="-1"></article>
        <section id="fcGuidance" class="fc-section" tabindex="-1">
          <div id="fcAnalysis"></div>
          <details id="fcStats" hidden><summary><span id="wxStatsTitle"></span>${icon('down')}</summary><div id="wxStatsBody" class="inside"></div></details>
        </section>
        <button id="fcReturn">↑ Back to forecast discussion</button>
      </div>
      <footer><p class="fc-credit" id="fcCredit"></p></footer>
    </div>
  </div>
  <dialog class="fc-lightbox" id="fcLightbox" aria-labelledby="fcCaption">
    <div class="fc-zoom-area"><img alt="" /></div>
    <div class="fc-zoom-toolbar"><p id="fcCaption"></p>
      <button id="fcZoom" aria-pressed="false">Zoom in</button>
      <button id="fcClose">Close</button>
    </div>
  </dialog>`;


  const origReplace = history.replaceState.bind(history);
  // While the forecast is showing, keep the current viewer mount path instead of the map's ?view=home&lat=... URL.
  history.replaceState = function (st, title, url) {
    if (S.active && url && /[?&]view=(home|models|satellite|radar|surface)\b/.test(String(url))) return undefined;
    return origReplace(st, title, url);
  };

  function wantForecastOnLoad() {
    const q = new URLSearchParams(location.search);
    if (q.has('capture') || q.has('captureMode')) return false;
    const v = q.get('view'); const h = location.hash.replace('#', '');
    if (v === 'forecast' || h === 'forecast') return true;
    if (VIEWS.includes(v) || VIEWS.includes(h) ||
        (['desktop','mobile'].includes(v) && VIEWS.includes(q.get('source')))) return false;  // ?view=mobile / desktop only pick the page
    return true;
  }

  function setActive(on) {
    S.active = on;
    document.documentElement.classList.toggle('fc-on', on);
    view.hidden = !on;
    const map = document.querySelector(S.mobile ? '#map' : '.main-content');
    if (map) map.inert = on;
    document.dispatchEvent(new CustomEvent('wx:forecast-visibility', { detail: { active: on } }));
    const tab = document.getElementById('tabForecast');
    if (tab) { tab.classList.toggle('active', on); tab.setAttribute('aria-selected', String(on)); }
    if (S.mobile) {
      window.scrollTo(0, 0);
      // The phone map pauses nothing on its own; nudge it to re-measure when it becomes visible again.
      if (!on) setTimeout(() => window.dispatchEvent(new Event('resize')), 60);
    }
    document.querySelectorAll('.source-tabs [role="tab"]').forEach((t) => {
      if (t.id !== 'tabForecast') t.setAttribute('aria-selected', String(!on && t.classList.contains('active')));
    });
    if (on) {
      const keep = new URLSearchParams(location.search).get('view');
      origReplace(null, '', location.pathname + (keep === 'mobile' || keep === 'desktop' ? `?view=${keep}` : ''));
      document.title = S.mobile ? 'WxViewer - Forecast' : 'WX Viewer - Nebraska Forecast Discussion';
      if(S.data) render();
    } else {
      document.title = S.title;
    }
  }

  function install() {
    document.body.appendChild(view);
    bindCity(view);
    $('fcReturn').onclick=()=>{
      $('fcDisc').focus({preventScroll:true});
      $('fcDisc').scrollIntoView({block:'start'});
    };
    new ResizeObserver(()=>view.style.setProperty('--alerts', $('fcAlerts').offsetHeight+'px')).observe($('fcAlerts'));
    const tabs = document.querySelector('.source-tabs');
    const home = document.getElementById('tabHome');
    const bar = document.getElementById('tabBar');
    S.mobile = !tabs && !!bar;
    if (S.mobile) {
      // Phone page: a pill at the front of the tab row. Its own class, so mobile.js never treats it as a map tab.
      document.documentElement.classList.add('fc-mobile');
      const btn = document.createElement('button');
      btn.className = 'fc-mtab';
      btn.id = 'tabForecast';
      btn.type = 'button';
      btn.setAttribute('aria-label', 'Forecast');
      btn.innerHTML = '<span>Forecast</span>';
      bar.insertBefore(btn, bar.firstChild);
      btn.addEventListener('click', () => setActive(true));
      bar.addEventListener('click', (e) => {
        const tab = e.target.closest('.tab, .radar-map-link');
        if (!tab || !S.active) return;
        if (tab.matches('.tab.active')) e.preventDefault(); // Resume the mounted map.
        setActive(false);
      }, true);
      const credit = view.querySelector('#fcCredit');
      credit.insertAdjacentHTML('afterend', '<p class="fc-credit"><a href="?view=desktop" data-desktop-link>Switch to desktop view</a></p>');
    } else {
      if (!tabs || !home) return;
      const btn = document.createElement('button');
      btn.className = 'source-tab';
      btn.id = 'tabForecast';
      btn.type = 'button';
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-controls', 'forecastView');
      btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6h16M4 12h16M4 18h10"/></svg>Forecast';
      tabs.insertBefore(btn, home);
      // The old Home tab is now the map.
      for (const n of home.childNodes) if (n.nodeType === 3 && n.textContent.trim()) n.textContent = ' Map ';
      home.setAttribute('aria-label', 'Map');
      btn.addEventListener('click', () => setActive(true));
      tabs.addEventListener('click', (e) => {
        const t = e.target.closest('.source-tab');
        if (!t || t.id === 'tabForecast' || !S.active) return;
        if (t.classList.contains('active')) e.preventDefault();
        setActive(false);
      }, true);
    }
    const lb = $('fcLightbox');
    $('fcClose').onclick = () => lb.close();
    $('fcZoom').onclick = () => {
      const zoom = lb.classList.toggle('zoomed');
      $('fcZoom').textContent = zoom ? 'Fit image' : 'Zoom in';
      $('fcZoom').setAttribute('aria-pressed', String(zoom));
      const area = lb.querySelector('.fc-zoom-area');
      area.scrollLeft = (area.scrollWidth-area.clientWidth)/2;
      area.scrollTop = (area.scrollHeight-area.clientHeight)/2;
    };
    lb.onclick = ev=>{
      if (ev.target===lb || ev.target.matches('.fc-zoom-area')) lb.close();
      if (ev.target.matches('img')) $('fcZoom').click();
    };
    if (wantForecastOnLoad()) setActive(true);
    load();
    setInterval(load, REFRESH_MS);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
  }

  /* ---------- Data ---------- */
  async function load() {
    try {
      const r = await fetch(`${DATA}forecast.json?t=${Math.floor(Date.now() / 60000)}`, { cache: 'no-store' });
      if (!r.ok) throw new Error(r.status);
      const d = await r.json();
      if(S.data && tOf(d.published)<tOf(S.data.published))return;
      if (S.data && S.data.published === d.published) {
        if (S.active) renderHours();
        renderAlerts();
        renderHeader();
        return;
      }
      S.data = d;
      render();
    } catch (err) {
      console.warn("Forecast update",err); if(S.data)renderAlerts();
      if (!S.data) view.querySelector('#fcLead').innerHTML = '<p class="fc-empty">The forecast discussion is not available right now. The map, radar and models tabs still work.</p>';
    }
  }

  function render() {
    renderAlerts();
    renderHeader();
    renderScores();
    if (S.active) {
      renderHours();
      renderDiscussion();
      renderOutlook();
      renderAnalysis();
    }
    const d = S.data;
    view.querySelector('#fcCredit').innerHTML = `${esc(d.credit || '')}<br>Page updated ${esc(fWhen.format(tOf(d.published)))}${d.next_update ? ` · next update about ${esc(fTime.format(tOf(d.next_update)))}` : ''}`;
  }

  function renderAlerts() {
    const d = S.data; const el = view.querySelector('#fcAlerts');
    const ageMin = (Date.now() - tOf(d.data_updated||d.published)) / 60000;
    const stale = ageMin > STALE_MIN ? `<div class="fc-stale">This forecast was last updated ${esc(fWhen.format(tOf(d.data_updated||d.published)))}. The desk will refresh it when it comes back online. Live warnings are on the Map tab.</div>` : '';
    const alerts = (d.alerts || []).filter(a=>!a.expires || !Number.isFinite(tOf(a.expires)) || tOf(a.expires)>Date.now());
    const urgent=a=>/warning|emergency/i.test(a.event || '');
    el.innerHTML = alerts.sort((a,b)=>Number(urgent(b))-Number(urgent(a))).map((a) => {
      const sev = urgent(a);
      return `<div class="fc-alert${sev ? ' sev' : ''}"><b>${esc(a.event)}</b><span>${esc(String(a.area || '').split(';').slice(0, 4).join(', '))}${a.expires && num(tOf(a.expires)) ? ` · until ${esc(fWhen.format(tOf(a.expires)))}` : ''}</span></div>`;
    }).join('') + stale;
  }

  function bindCity(root) {
    root.querySelectorAll('button[data-city]').forEach((b) => b.addEventListener('click', () => {
      S.city = b.dataset.city;
      try { localStorage.setItem('wxFcCity', S.city); } catch { /* private mode */ }
      S.day=null;
      if(S.data) render();
    }));
  }


  const $ = id => view.querySelector('#' + id);
  const fcCity = () => S.city === 'OMA' ? 'Omaha' : 'Lincoln';
  const num = Number.isFinite;
  const pct = x => !num(x) ? '—' : x > 0 && x < .01 ? '&lt;1%' : x < 1 && x > .99 ? '&gt;99%' : Math.round(x * 100) + '%';
  const temp = x => num(x) ? round(x) + '°' : '—';
  const atDay = date => Date.parse(date + 'T18:00:00Z');
  const dayName = date => fWd.format(atDay(date)) + ' ' + fMd.format(atDay(date));
  const runLabel = r => /^\d{10}$/.test(r) ? +r.slice(4,6)+'/'+ +r.slice(6,8)+' '+r.slice(8)+'Z' : '—';
  const selectedDays = () => S.data.outlook?.[S.city]?.days || [];
  const spread = d => num(d?.tmax?.p90) && num(d?.tmax?.p10) ? d.tmax.p90-d.tmax.p10 : null;
  const amount = x => !num(x) ? '—' : x===0 ? '0″' : x<.01 ? '&lt;.01″' : x.toFixed(2)+'″';
  const row = (l,v) => `<div class="wx-row"><span>${l}</span><b>${v}</b></div>`;

  // Approximate local solar elevation for the decorative sky and hourly symbols.
  function daylight(ms) {
    const [lat,lon] = CITY_LL[S.city], rad = Math.PI/180;
    const day = (ms - Date.UTC(new Date(ms).getUTCFullYear(),0,0))/86400000;
    const decl = -23.44 * rad * Math.cos(2*Math.PI*(day+10)/365.25);
    const hour = ((ms/240000)%360 + lon - 180)*rad;
    return Math.sin(rad*lat)*Math.sin(decl)+Math.cos(rad*lat)*Math.cos(decl)*Math.cos(hour) > -.015;
  }

  function drawSky(obs) {
    const mast = $('fcMast'), day = daylight(Date.now());
    const kind = obs && sky(obs) ? kindOf(obs) : 'unknown';
    mast.dataset.light = day ? 'day' : 'night';
    mast.dataset.sky = kind;
    const stars = day || !['moon','partly'].includes(kind) ? '' :
      Array.from({length:94},(_,i)=>`<i style="left:${i*67.13%100}%;top:${i*i*2.31%100}%;width:${i%4?1:2}px;aspect-ratio:1;opacity:${.18+(i%6)*.09}"></i>`).join('');
    const orb = ['moon','sun','partly'].includes(kind) ? '<div class="moon"></div>' : '';
    const symbol = ['moon','sun','unknown'].includes(kind) ? '' : icon(kind==='partly'?'cloud':kind, 'weather-symbol');
    $('fcSky').innerHTML = stars + orb + symbol;
  }

  function renderHeader() {
    const o = S.data.now?.[S.city]?.obs, now = Date.now();
    const recent = o && now-tOf(o.valid)<5400000;
    drawSky(recent ? o : null);
    view.querySelectorAll('button[data-city]').forEach(b => b.setAttribute('aria-pressed', b.dataset.city === S.city));
    $('fcNow').innerHTML = `<div class="hlabel">${fcCity()}${sky(o)?' · '+esc(sky(o)):''}</div>
      <div class="bigtemp">${temp(o?.t)}</div>
      <div class="small">${o ? esc(wind(o))+' · Observed '+fTime.format(tOf(o.valid))+(recent?'':' · Older observation') : 'No recent observation'}</div>`;
    const days=selectedDays(), e=S.data.discussion;
    if (!days.length) {
      S.day=null;
      $('fcLead').innerHTML=`<h1>${esc(e?.headline||'Forecast pending')}</h1><p>${esc(e?.tldr)}</p>`;
      return;
    }
    const {target,head,lead} = story(days);
    if (!days.some(d=>d.date===S.day)) S.day=target.date;
    const hr=+fHour.format(now), part=hr<5?'overnight':hr<12?'morning':hr<18?'afternoon':'evening';
    const guidance=S.data.outlook[S.city];
    const older = now-tOf(guidance.created)>86400000;
    $('fcLead').innerHTML=`<div class="kicker">${fDay.format(now)} ${part} · ${fMd.format(now)}</div>
      <h1>${recent && sky(o)?esc(sky(o))+' now. ':''}${head}</h1>
      <p>${older?'<b>Older guidance</b> · ':''}${lead}</p><div class="wx-stamp">Forecast updated ${esc(fWhen.format(tOf(guidance.created)))} CT</div>`;
  }

  const localDate = fmt({year:'numeric',month:'2-digit',day:'2-digit'});
  const isToday = d => localDate.format(atDay(d.date)) === localDate.format(Date.now());

  /** A forecast high cannot supersede a warmer observation from the same day. */
  function observedAbove(d) {
    const o = S.data.now?.[S.city]?.obs;
    return num(o?.t) && num(d.tmax.p50) && num(tOf(o.valid))
      && localDate.format(atDay(d.date)) === localDate.format(tOf(o.valid))
      && Math.round(o.t) > Math.round(d.tmax.p50) ? o.t : null;
  }

  function story(days) {
    const maxDay=k=>days.reduce((a,d)=>(d[k]??-1)>(a[k]??-1)?d:a);
    const snowy=maxDay('p_snow_1'), wet=maxDay('p_wet'), first=days[0];
    const snow=snowy.p_snow_1>=.1;
    const target=snow?snowy:wet.p_wet>=.2?wet:first;
    const when=d=>{
      const date=atDay(d.date), day=fDay.format(date);
      return !isToday(d) && day===fDay.format(Date.now()) ? day+', '+fMd.format(date) : day;
    };
    const high=num(observedAbove(first)) ? `${when(first)} reached at least ${temp(observedAbove(first))}.` : `${when(first)}’s high is near ${temp(first.tmax.p50)}.`;
    const head=snow?`Snow possible ${when(target)}.`:wet.p_wet>=.2?`Precipitation possible ${when(target)}.`:high;
    const lead=snow?`${when(target)} has a ${pct(target.p_wet)} chance of precipitation and a ${pct(target.p_snow_1)} chance of at least an inch of snow.`:
      `${when(target)} has a ${pct(target.p_wet)} chance of measurable precipitation.`;
    return {target,head,lead:head===high?(num(target.p_wet)?lead:`Forecast low near ${temp(first.tmin?.p50)}.`):high+' '+lead};
  }

  const detail = (id,title,body) => `<details id="${id}" ${$(id)?.open?'open':''}><summary>${title}${icon('down')}</summary><div class="inside">${body}</div></details>`;
  const line = (label,value) => `<div class="row between"><span>${label}</span><b>${value}</b></div>`;
  const rangeText = values => num(values?.p10)&&num(values?.p90) ? temp(values.p10)+' to '+temp(values.p90) : '—';

  function renderOutlook() {
    const el=$('fcOutlook'), days=selectedDays();
    if(!days.length){$('fcDelta').replaceChildren();el.innerHTML='<p>Ensemble guidance unavailable.</p>';return;}
    const d=days.find(x=>x.date===S.day)||days[0];
    const chosen=days.map(a=>{
      const kind=a.p_snow_1>=.1?'snow':a.p_wet>=.2?'drop':'dry';
      const cold=kind==='dry' && num(a.tmax.p50) && a.tmax.p50<=32;
      const high=observedAbove(a) ?? a.tmax.p50;
      return `<button data-date="${esc(a.date)}" aria-pressed="${a===d}" aria-label="${dayName(a.date)}, ${cold?"cold, ":""}high ${temp(high)}, low ${temp(a.tmin?.p50)}, precipitation ${pct(a.p_wet)}">
        <span>${isToday(a)?'Today':fWd.format(atDay(a.date))}</span>${cold?'<span class="wx-cold">'+icon('dry')+'Cold</span>':icon(kind,'daily-icon')}
        <span class="temps">${temp(high)}<span>${temp(a.tmin?.p50)}</span></span>
        <span class="row pval ${a.p_wet>=.2?'':'zero'}">${icon('drop')}${pct(a.p_wet)}</span></button>`;
    }).join('');
    const delta=Math.round(d.tmax.p50-d.tmax.normal);
    const relative=!num(d.tmax.normal)||!num(d.tmax.p50)?'':Math.abs(delta)<2?', close to normal':`, ${Math.abs(delta)}° ${delta>0?'above':'below'} normal`;
    const width = spread(d);
    const level = width == null ? 0 : width<=6 ? 3 : width<=12 ? 2 : 1;
    const agreement = num(observedAbove(d)) ? '' : ['','Models vary widely on the high.','There’s moderate uncertainty in the high.','Models agree closely on the high.'][level];
    const confidence = level ? `<span class="wx-confidence" data-level="${level}" title="Based on the middle 80% of ensemble highs. Strong within 6°F, moderate within 12°F.">${['','Low','Moderate','Strong'][level]}<i></i><i></i><i></i></span>` : '—';
    const odds=d.p_wet>=.1?'The chance of measurable precipitation is '+pct(d.p_wet)+'.':agreement;
    el.innerHTML=`<div class="row between"><h2>Seven-day forecast · ${fcCity()}</h2><span class="note">High / low °F · Precipitation ≥ 0.01″</span></div>
      <div class="days" role="group" aria-label="Forecast date">${chosen}</div>
      <div class="focus" aria-live="polite">
        <div><h3>${fmt({weekday:'long',month:'long',day:'numeric'}).format(atDay(d.date))}</h3>
        <p>${num(observedAbove(d)) ? `${fcCity()} reached at least ${temp(observedAbove(d))}, above the earlier ${temp(d.tmax.p50)} forecast.` : `${fcCity()}’s forecast high is ${temp(d.tmax.p50)}${relative}.`} ${odds}</p></div>
        <div class="risk">${num(observedAbove(d))?'':line('Agreement on high',confidence)+line('Middle 80% of highs',rangeText(d.tmax))}${line('Precipitation ≥ 0.10″',pct(d.p_qpf_01))}${line('Snow ≥ 1″',pct(d.p_snow_1))}</div>
      </div>`;
    el.querySelectorAll('[data-date]').forEach(b=>b.onclick=()=>{
      S.day=b.dataset.date;
      renderOutlook();
      renderAnalysis();
      el.querySelector('[aria-pressed="true"][data-date]')?.focus({preventScroll:true});
    });
  }

  const HOUR_MS = 3600000;
  let hourlyKey = '';
  let hourlyRequest = 0;

  /** Prefer the newest HRRR run covering the entire window. During rollover,
   * use the run with the most usable hours if the new cycle is still rendering. */
  function selectHourlyRun(runs, start) {
    let best = null, coverage = 0;
    for (const run of runs) {
      const init = tOf(run.init_time);
      if (!/^\d{10}$/.test(run.run_id) || !num(init) || init > start || start-init >= 12*HOUR_MS) continue;
      const count = (run.completed_fxx || []).filter(f => {
        const time = init + Number(f)*HOUR_MS;
        return time > start && time <= start+24*HOUR_MS;
      }).length;
      if (count > coverage || (count && count === coverage && init > tOf(best.init_time))) {
        best = run;
        coverage = count;
      }
    }
    return best;
  }

  /** The Mac and the point API both provide hourly inches ending at valid time.
   * Preserve each published row and fill only missing timestamps from one run. */
  function cityHours(start, published, point) {
    const hours = new Map();
    const inWindow = time => time > start && time <= start+24*HOUR_MS;
    for (const row of published?.rows || []) {
      const time = tOf(row.valid);
      if (inWindow(time)) hours.set(time, {time,t:row.t,p:row.p,run:published.run});
    }
    if (point) {
      const init = tOf(point.init_time);
      const rain = new Map(point.precip_hourly === true ? point.series?.precip || [] : []);
      for (const [f,t] of point.series?.temp_2m || []) {
        const time = init + Number(f)*HOUR_MS;
        if (!inWindow(time) || hours.has(time) || !num(t)) continue;
        const p = rain.get(f);
        hours.set(time,{time,t:Math.round(t*10)/10,p:num(p)?Math.max(0,p):null,run:point.run_id});
      }
    }
    return [...hours.values()].sort((a,b)=>a.time-b.time);
  }

  async function renderHours() {
    const city = S.city;
    const start = Math.floor(Date.now()/HOUR_MS)*HOUR_MS;
    const key = [city,start,S.data.published].join(':');
    if (hourlyKey === key) return;
    hourlyKey = key;
    const request = ++hourlyRequest;
    const target = $('fcHourly');
    const published = S.data.hours?.[city];
    target.setAttribute('aria-busy','true');
    if (target.dataset.city !== city) {
      target.textContent = 'Loading hourly forecast…';
      const initial = cityHours(start,published,null);
      if (initial.length) drawHours(target,initial,true);
    }
    target.dataset.city = city;
    let point;
    try {
      const signal = AbortSignal.timeout(12000);
      const get = async path => {
        const result = await fetch('/api/'+path,{signal});
        if (!result.ok) throw new Error('Hourly forecast unavailable');
        return result.json();
      };
      const run = selectHourlyRun(await get('runs?model=hrrr'),start);
      if (request !== hourlyRequest) return;
      if (run) {
        const [lat,lon] = CITY_LL[city];
        const data = await get(`meteogram/hrrr?lat=${lat}&lon=${lon}&run_id=${run.run_id}&hourly=true`);
        if (data.run_id === run.run_id) point = data;
      }
    } catch { /* Keep the Mac forecast during a model data outage. */ }
    if (request !== hourlyRequest) return;
    const rows = cityHours(start,published,point);
    if (rows.length < 24) hourlyKey = ''; // Retry on the next refresh even if publication is unchanged.
    drawHours(target,rows,false);
    target.setAttribute('aria-busy','false');
  }

  /** Show the published hours immediately while the extended run loads. */
  function drawHours(target,rows,loading) {
    if (!rows.length) { target.textContent = 'Hourly forecast unavailable.'; return; }
    const runs = [...new Set(rows.map(row=>row.run))].map(runLabel).join(' and ');
    const temps = rows.map(r=>r.t).filter(num);
    const low = Math.min(...temps), range = Math.max(1,Math.max(...temps)-low);
    const maxP = Math.max(.1,...rows.map(r=>r.p).filter(num));
    const clock = fmt({hour:'numeric'});
    const scroll = target.querySelector('.wx-hours')?.scrollLeft || 0;
    target.innerHTML = `<div class="row between"><h3>${rows.length === 24 ? 'Next 24 hours' : rows.length + ' of 24 hours'} · ${fcCity()}</h3>
      <div class="wx-hour-nav"><button aria-label="Earlier hours">‹</button><button aria-label="Later hours">›</button></div></div>
      <p class="wx-meta">City center · HRRR ${runs} · Central time · Temperature °F and hourly precipitation in inches${loading?' · Loading more hours…':rows.length<24?' · Partial coverage':''}</p>
      <div class="wx-hours" tabindex="0" role="region" aria-label="Hourly forecast in Central time">${rows.map(r=>`
        <div title="${fWhen.format(r.time)} CT · HRRR ${runLabel(r.run)}" data-valid="${r.time}" data-run="${esc(r.run)}"><span>${clock.format(r.time)}</span>
          <div class="wx-plot">${num(r.t)?`<b style="bottom:${18+42*(r.t-low)/range}px">${temp(r.t)}</b>`:'—'}
          <i style="height:${num(r.p)?Math.round(16*r.p/maxP):0}px"></i></div>
          <span>${amount(r.p)}</span></div>`).join('')}</div>`;
    const strip = target.querySelector('.wx-hours');
    strip.scrollLeft = scroll;
    const [earlier,later] = target.querySelectorAll('.wx-hour-nav button');
    const move = direction => strip.scrollBy({left:direction*Math.max(64,strip.clientWidth-64)});
    earlier.onclick = () => move(-1);
    later.onclick = () => move(1);
    function updateRange() {
      earlier.disabled = strip.scrollLeft <= 1;
      later.disabled = strip.scrollWidth - strip.clientWidth - strip.scrollLeft <= 1;
    }
    strip.onscroll = updateRange;
    updateRange();
  }

  function highRanges() {
    const days=selectedDays().filter(d=>num(d.tmax?.p50)&&spread(d)!=null);
    if (!days.length) return '';
    const bottom=Math.min(...days.map(d=>d.tmax.p10))-3;
    const top=Math.max(...days.map(d=>d.tmax.p90))+3;
    const y=value=>(value-bottom)*100/(top-bottom);
    const freezing=bottom<32 && top>32;
    const columns=days.map(({date,tmax:h})=>`<div>
      <b>${fWd.format(atDay(date))}</b>${temp(h.p90)}
      <span class="wx-scale" role="img" aria-label="Median high ${temp(h.p50)}, middle 80% ${rangeText(h)}">
        ${freezing?`<i class="wx-freeze" style="bottom:${y(32)}%"></i>`:''}
        <i class="wx-band" style="bottom:${y(h.p10)}%;height:${y(h.p90)-y(h.p10)}%"></i>
        <i class="wx-mid" style="bottom:${y(h.p50)}%"></i>
      </span>${temp(h.p10)}
      <b class="ink">${temp(h.p50)}</b></div>`).join('');
    const widest=days.reduce((a,b)=>spread(a)>spread(b)?a:b);
    return detail('fcRanges','High temperature ranges',`<p>Dots show median highs. Bars show the middle 80% of forecasts.${freezing?' The dashed line marks freezing.':''}</p>
      <div class="wx-ranges">${columns}</div>
      <p>${dayName(widest.date)} has the widest range, ${rangeText(widest.tmax)}.</p>`);
  }


  /** Matched valid dates only. Each row contains up to six successive runs. */
  function renderAnalysis() {
    const c=S.data.changes?.[S.city], trends=S.data.trends?.[S.city]||{};
    const changes=[];
    for(const [day,fields] of Object.entries(c?.days||{})){
      for(const [k,[old,v]] of Object.entries(fields)){
        if(!num(old)||!num(v)) continue;
        const prob=['wet','snow'].includes(k);
        const diff=prob?Math.round(100*v)-Math.round(100*old):Math.round(v)-Math.round(old);
        if(!diff)continue;
        const unit=prob?' pts':'°', display=prob?pct:temp;
        const name={high:'High',low:'Low',wet:'Precip ≥ 0.01″',snow:'Snow ≥ 1″'}[k];
        changes.push({day,rank:Math.abs(diff)/(prob?4:1),html:row(`${fWd.format(atDay(day))} · ${name}`,`${display(old)} → ${display(v)} <em>${diff>0?'+':''}${diff}${unit}</em>`)});
      }
    }
    const day=S.day;
    const selected=changes.filter(change=>change.day===day).sort((a,b)=>b.rank-a.rank);
    $('fcDelta').innerHTML = c?.days?.[day] ? `<a href="#fcGuidance"><strong>What changed? ↗</strong>
      <span>${runLabel(c.before)} → ${runLabel(c.after)}</span></a>
      ${selected[0]?.html || '<span>No change at displayed precision.</span>'}` : '';
    const data=trends[day]||{};
    const index=S.trend==='rain'?2:1;
    const measure=index===1?temp:amount;
    const values=Object.values(data).flatMap(r=>r.map(a=>a[index])).filter(num);
    const lo=index===1?Math.min(...values)-1:0,hi=Math.max(...values);
    const lines=Object.entries(data).map(([model,series])=>`<div class="wx-run"><b>${esc(model.toUpperCase())}</b>${series.map(a=>`<div title="${runLabel(a[0])}"><span>${measure(a[index])}</span><i style="height:${num(a[index])?Math.max(0,Math.round(22*(a[index]-lo)/(hi-lo||1))):0}px"></i><small>${runLabel(a[0]).split(' ').join('<br>')}</small></div>`).join('')}</div>`).join('');
    const dates=selectedDays().map(d=>`<option value="${esc(d.date)}" ${d.date===S.day?'selected':''}>${dayName(d.date)}</option>`).join('');
    const controls=`<div class="fc-out-head">
       <select class="pick" id="wxTrendDay" aria-label="Trend date">${dates}</select>
       <div class="fc-seg">${['high','rain'].map(k=>`<button data-trend="${k}" aria-pressed="${k===S.trend}" class="${k===S.trend?'on':''}">${k==='high'?'High':'Precip'}</button>`).join('')}</div></div>
       <p class="wx-meta">${lines?'Oldest to newest · run times in UTC · available forecast hours only':'Choose an earlier day for more model coverage.'}</p>${lines}`;
    $('fcAnalysis').innerHTML=`<article class="fc-card"><h2>What changed in ${fcCity()}?</h2><p class="wx-meta">${c?`Ensemble · ${runLabel(c.before)} → ${runLabel(c.after)}`:'Awaiting comparable runs'}</p>
       ${changes.sort((a,b)=>b.rank-a.rank).slice(0,5).map(x=>x.html).join('')||'<p class="wx-note">No comparable changes to show.</p>'}</article>
       <div class="more">${detail('fcTrends','Model trends',controls)}${highRanges()}</div>`;
    $('wxTrendDay').onchange=e=>{S.day=e.target.value;renderOutlook();renderAnalysis();$('wxTrendDay').focus({preventScroll:true});};
    $('fcAnalysis').querySelectorAll('[data-trend]').forEach(b=>b.onclick=()=>{S.trend=b.dataset.trend;renderAnalysis();});
  }


  function renderScores(){
    const all=S.data.scores?.[S.city],stats=all?.windows?.[S.window];
    const el=$('fcStats');el.hidden=!stats?.highs?.length;if(el.hidden)return;
    const latest=all.latest, labels={ens:'Ensemble',consensus:'Consensus',baseline:'Bias corrected',Qwen:'Qwen'};
    $('wxStatsTitle').textContent='Forecast accuracy';
    const body=stats.highs.map(r=>`<tr><th>${labels[r.model]||esc(r.model.toUpperCase())}</th><td>${r.n}</td><td>${r.mae.toFixed(1)}°</td><td>${r.bias>0?'+':''}${r.bias.toFixed(1)}°</td><td>${temp(latest?.[r.model])}</td></tr>`).join('');
    $('wxStatsBody').innerHTML=`<div class="fc-out-head"><p class="wx-note">${latest?`${dayName(latest.date)} · Observed high <b>${temp(latest.actual)}F</b> · Ensemble ${temp(latest.ens)}F`:''}</p>
     <div class="fc-seg">${[7,30,90].map(n=>`<button data-window="${n}" class="${S.window===n?'on':''}" aria-pressed="${S.window===n}">${n} days</button>`).join('')}</div></div>
     <div class="wx-scoregrid"><div><table><thead><tr><th>Highs</th><th>Days</th><th>Error</th><th>Bias</th><th>Last</th></tr></thead><tbody>${body}</tbody></table>
     <p class="wx-meta">Day-ahead daytime highs in °F. Error is mean absolute error. Positive bias runs warm. Last shows the forecast for the date above. The cutoff is 00 UTC, with six hours allowed for model processing. Coverage varies by model.</p></div>
     <div><h3>Precipitation reliability</h3><p class="wx-note">${stats.n} verified 12-hour periods · Ensemble Brier score ${stats.brier??'—'} (lower is better)</p>
     ${stats.bins.map(([n,f,o])=>row(`${f}% predicted · ${n} periods`,o+'% observed')).join('')}
     <p class="wx-meta">Grouped in 20 percentage point bands. Small samples can be misleading.</p>
     <h3>Snowfall</h3><p class="wx-note">${stats.snow_n?`Ensemble mean absolute error of ${stats.snow}″ across ${stats.snow_n} days, including dry days.`:'Awaiting verified totals.'}</p>
     <h3>Adaptive temperature guidance</h3><p class="wx-note">${all.weights?'Supplemental weights active.':'Testing only.'} ${all.tested} forecast days tested after training.${all.tested?` Weighted error ${all.weighted}° vs. ensemble ${all.reference}°.`:''}</p>
     <p class="wx-meta">The comparison uses ECMWF, GFS and GDPS on shared days. Weights require 14 training days and at least 20 later test days with an improvement over 0.2°F. Qwen appears once a published high can be verified.</p></div></div>`;
    $('wxStatsBody').querySelectorAll('[data-window]').forEach(b=>b.onclick=()=>{S.window=+b.dataset.window;renderScores();});
  }

  function mdBlocks(lines) {
    let html = ''; let list = false;
    for (const raw of lines) {
      const ln = raw.trim();
      if (!ln) { if (list) { html += '</ul>'; list = false; } continue; }
      if (/^[-*] /.test(ln)) { if (!list) { html += '<ul>'; list = true; } html += `<li>${inline(ln.slice(2))}</li>`; continue; }
      if (list) { html += '</ul>'; list = false; }
      html += /^#{3,} /.test(ln) ? `<p><strong>${inline(ln.replace(/^#+ /, ''))}</strong></p>` : `<p>${inline(ln)}</p>`;
    }
    return html + (list ? '</ul>' : '');
  }

  function stormFor(g) {
    const ts = S.data.tracks || [];
    if (!ts.length) return -1;
    const byLabel = ts.findIndex((st) => st.label && String(g.title || '').includes(st.label));
    if (byLabel >= 0) return byLabel;
    const n = String(g.file || '').match(/low_tracks_(\d+)_/);
    const i = n ? +n[1] - 1 : 0;
    return i < ts.length ? i : -1;
  }
  function figureHtml(g) {
    const si = window.L && g.kind === 'low_tracks' ? stormFor(g) : -1;
    if (si >= 0) {
      const st = S.data.tracks[si];
      return `<figure class="fc-fig fc-trk" data-storm="${si}">
        <div class="fc-trk-map" aria-label="Animated surface low tracks for the ${esc(st.label)} system"></div>
        <div class="fc-trk-bar">
          <button type="button" class="fc-trk-play" aria-label="Pause">${ICON_PAUSE}</button>
          <input type="range" min="0" max="1000" value="0" aria-label="Forecast time" />
          <span class="fc-trk-time fc-mono"></span>
        </div>
        <div class="fc-trk-legend"></div>
        <figcaption><b>Surface low tracks — ${esc(st.label)} system</b> · Each model's low, every few hours, with the pressure at its center. Positions between model outputs are smoothed. <a href="#" class="fc-static" data-src="${esc(DATA + g.file)}" data-cap="${esc(g.title)}">Static map</a></figcaption>
      </figure>`;
    }
    return `<figure class="fc-fig" data-src="${esc(DATA + g.file)}" data-cap="${esc(g.title)}" tabindex="0" role="button" aria-label="Enlarge: ${esc(g.title)}"><span class="fc-zoom" aria-hidden="true">Enlarge</span><img src="${esc(DATA + g.file)}" alt="${esc(g.title)}" decoding="async" /><figcaption><b>${esc(g.title)}</b>${g.subtitle ? ' · ' + esc(g.subtitle) : ''}</figcaption></figure>`;
  }

  /* ---------- Animated surface low tracks ---------- */
  const ICON_PLAY = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l13-7.5z"/></svg>';
  const ICON_PAUSE = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M6 4h4.5v16H6zM13.5 4H18v16h-4.5z"/></svg>';
  const fTrk = fmt({ weekday: 'short', hour: 'numeric' });
  const LOOP_MS = 11000;
  const HOLD_MS = 1600;
  const REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Smooth path through the model positions (Catmull-Rom), sampled with interpolated time and pressure.
  function densify(points, per = 14) {
    const P = points.map(([la, lo, mb, t]) => ({ la, lo, mb, t: t * 1000 }));
    const out = [];
    const cr = (a, b, c, d, u) => 0.5 * ((2 * b) + (-a + c) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (-a + 3 * b - 3 * c + d) * u * u * u);
    for (let i = 0; i < P.length - 1; i++) {
      const p0 = P[Math.max(0, i - 1)]; const p1 = P[i]; const p2 = P[i + 1]; const p3 = P[Math.min(P.length - 1, i + 2)];
      for (let k = 0; k < per; k++) {
        const u = k / per;
        out.push({ la: cr(p0.la, p1.la, p2.la, p3.la, u), lo: cr(p0.lo, p1.lo, p2.lo, p3.lo, u), mb: p1.mb + (p2.mb - p1.mb) * u, t: p1.t + (p2.t - p1.t) * u });
      }
    }
    out.push(P.at(-1));
    return out;
  }
  function headAt(d, t) {
    if (t <= d[0].t) return null;
    if (t >= d.at(-1).t) return { ...d.at(-1), done: true, idx: d.length - 1 };
    let i = 1;
    while (i < d.length && d[i].t < t) i++;
    const a = d[i - 1]; const b = d[i]; const u = (t - a.t) / Math.max(1, b.t - a.t);
    return { la: a.la + (b.la - a.la) * u, lo: a.lo + (b.lo - a.lo) * u, mb: a.mb + (b.mb - a.mb) * u, t, idx: i - 1 };
  }

  function trackPlayer(fig, storm) {
    const mapEl = fig.querySelector('.fc-trk-map');
    const btn = fig.querySelector('.fc-trk-play');
    const range = fig.querySelector('input[type=range]');
    const timeEl = fig.querySelector('.fc-trk-time');
    const legend = fig.querySelector('.fc-trk-legend');
    if (!window.L || !storm) return { destroy() {} };
    const map = L.map(mapEl, { zoomControl: false, attributionControl: true, scrollWheelZoom: false, zoomSnap: 0.25, dragging: !S.mobile, tap: false });
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png?' + TILE_KEY, { subdomains: 'abcd', maxZoom: 10, attribution: '© CARTO © OSM' }).addTo(map);
    map.createPane('trkLines'); map.getPane('trkLines').style.zIndex = 380;
    stateLines().then((gj) => {
      L.geoJSON(gj, { pane: 'trkLines', interactive: false, style: { color: '#c3cfdd', weight: 1, opacity: 0.55 } }).addTo(map);
    }).catch(() => {});
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png?' + TILE_KEY, { subdomains: 'abcd', maxZoom: 10, pane: 'trkLines', opacity: 0.5 }).addTo(map);
    for (const [name, ll] of [['Omaha', CITY_LL.OMA], ['Lincoln', CITY_LL.LNK]]) {
      L.circleMarker(ll, { radius: 3.5, color: '#0b1019', weight: 1.5, fillColor: '#ffd166', fillOpacity: 1, interactive: false }).addTo(map);
      if (name === 'Omaha') L.marker(ll, { interactive: false, icon: L.divIcon({ className: '', html: '<span class="fc-trk-city">Omaha</span>', iconSize: [0, 0] }) }).addTo(map);
    }
    const tracks = storm.tracks.map((tr) => {
      const d = densify(tr.points);
      const ghost = L.polyline(d.map((p) => [p.la, p.lo]), { color: tr.color, weight: 1.5, opacity: 0.28, dashArray: '3 5', interactive: false }).addTo(map);
      const halo = L.polyline([], { color: '#05080d', weight: 6, opacity: 0.6, lineCap: 'round', interactive: false }).addTo(map);
      const trail = L.polyline([], { color: tr.color, weight: 3, opacity: 0.95, lineCap: 'round', interactive: false }).addTo(map);
      const dot = L.marker([d[0].la, d[0].lo], { interactive: false, icon: L.divIcon({ className: '', html: '', iconSize: [0, 0] }) });
      return { ...tr, d, ghost, halo, trail, dot, on: true, shown: false, lastHtml: '' };
    });
    const all = tracks.flatMap((tr) => tr.d.map((p) => [p.la, p.lo]));
    map.fitBounds(L.latLngBounds(all).pad(0.12), { padding: [14, 14] });
    const t0 = Math.min(...tracks.map((tr) => tr.d[0].t));
    const t1 = Math.max(...tracks.map((tr) => tr.d.at(-1).t));
    const span = Math.max(3600e3, t1 - t0);

    legend.innerHTML = tracks.map((tr, i) => `<button type="button" class="fc-trk-chip" data-i="${i}" aria-pressed="true"><i style="background:${esc(tr.color)}"></i>${esc(tr.label)}<b class="fc-mono"></b></button>`).join('');
    legend.querySelectorAll('.fc-trk-chip').forEach((c) => c.addEventListener('click', () => {
      const tr = tracks[+c.dataset.i]; tr.on = !tr.on;
      c.setAttribute('aria-pressed', String(tr.on)); c.classList.toggle('off', !tr.on);
      for (const layer of [tr.ghost, tr.halo, tr.trail, tr.dot]) { if (tr.on && layer !== tr.dot) layer.addTo(map); else if (!tr.on) layer.remove(); }
      tr.shown = false; draw();
    }));
    const chips = [...legend.querySelectorAll('.fc-trk-chip b')];

    let t = REDUCED ? Math.min(t1, Math.max(t0, storm.closest_valid * 1000 || t1)) : t0;
    let playing = !REDUCED; let visible = false; let raf = 0; let last = 0; let hold = 0;
    function draw() {
      tracks.forEach((tr, i) => {
        const h = headAt(tr.d, t);
        if (!tr.on) { chips[i].textContent = ''; return; }
        if (!h) {
          tr.trail.setLatLngs([]); tr.halo.setLatLngs([]);
          if (tr.shown) { tr.dot.remove(); tr.shown = false; }
          chips[i].textContent = '';
          return;
        }
        const pts = tr.d.slice(0, h.idx + 1).map((p) => [p.la, p.lo]); pts.push([h.la, h.lo]);
        tr.trail.setLatLngs(pts); tr.halo.setLatLngs(pts);
        const html = `<span class="fc-trk-low${h.done ? ' done' : ''}" style="--c:${esc(tr.color)}"><b>L</b><em class="fc-mono">${Math.round(h.mb)}</em></span>`;
        tr.dot.setLatLng([h.la, h.lo]);
        if (html !== tr.lastHtml) { tr.dot.setIcon(L.divIcon({ className: '', html, iconSize: [0, 0] })); tr.lastHtml = html; }
        if (!tr.shown) { tr.dot.addTo(map); tr.shown = true; }
        chips[i].textContent = `${Math.round(h.mb)} mb`;
      });
      timeEl.textContent = fTrk.format(t);
      range.value = String(Math.round(((t - t0) / span) * 1000));
    }
    function frame(now) {
      raf = 0;
      if (!playing || !visible || !S.active || document.hidden) { last = 0; return; }
      const dtMs = last ? Math.min(100, now - last) : 16; last = now;
      if (t >= t1) { hold += dtMs; if (hold >= HOLD_MS) { hold = 0; t = t0; } }
      else t = Math.min(t1, t + (span / LOOP_MS) * dtMs);
      draw();
      raf = requestAnimationFrame(frame);
    }
    const kick = () => { if (!raf && playing && visible) raf = requestAnimationFrame(frame); };
    const setPlaying = (on) => {
      playing = on;
      btn.innerHTML = on ? ICON_PAUSE : ICON_PLAY;
      btn.setAttribute('aria-label', on ? 'Pause' : 'Play');
      if (on && t >= t1) t = t0;
      kick();
    };
    btn.addEventListener('click', () => setPlaying(!playing));
    range.addEventListener('input', () => { setPlaying(false); t = t0 + (span * +range.value) / 1000; draw(); });
    const io = 'IntersectionObserver' in window ? new IntersectionObserver((ents) => {
      visible = ents.some((e) => e.isIntersecting);
      if (visible) { map.invalidateSize(); kick(); }
    }, { root: view, threshold: 0.15 }) : null;
    if (io) io.observe(fig); else visible = true;
    const onVis = () => kick();
    document.addEventListener('visibilitychange', onVis);
    setPlaying(playing);
    draw();
    return {
      resume: kick,
      destroy() { io?.disconnect(); document.removeEventListener('visibilitychange', onVis); cancelAnimationFrame(raf); map.remove(); },
    };
  }

  // Footnote: the inputs a section relied on most. Bold = a model the section's text names.
  function sourcesHtml(title) {
    const src = S.data.discussion?.sources || {};
    const key = Object.keys(src).find((k) => title.toLowerCase().includes(k));
    const chips = key ? src[key] : [];
    if (!chips?.length) return '';
    return `<p class="fc-src"><span class="fc-src-h">Based on</span> ${chips.map((c) =>
      `<span class="fc-src-c${c.named ? ' named' : ''}"${c.named ? ' title="Named in this section"' : ''}>${esc(c.label)}${c.detail ? ` <em>(${esc(c.detail)})</em>` : ''}</span>`
    ).join('<span class="fc-src-dot" aria-hidden="true"> · </span>')}</p>`;
  }


  function bindGraphics(el) {
    S.players = [...el.querySelectorAll('.fc-trk')].map((f) => trackPlayer(f, S.data.tracks[+f.dataset.storm]));
    function openGraphic(ev) {
      ev.preventDefault();
      const {src,cap} = ev.currentTarget.dataset;
      const lb = $('fcLightbox');
      lb.classList.remove('zoomed');
      $('fcZoom').textContent='Zoom in';
      $('fcZoom').setAttribute('aria-pressed','false');
      lb.querySelector('img').src=src;
      lb.querySelector('img').alt=cap;
      $('fcCaption').textContent=cap;
      lb.showModal();
    }
    el.querySelectorAll('[data-src]').forEach(f=>{
      f.addEventListener('click',openGraphic);
      if(f.tagName==='FIGURE') f.addEventListener('keydown',ev=>{
        if(ev.key==='Enter'||ev.key===' ') openGraphic(ev);
      });
    });
  }

  // Break long paragraphs only at sentence boundaries, keeping Qwen's text intact.
  function readingLines(lines) {
    if (!Intl.Segmenter) return lines;
    const splitter = new Intl.Segmenter('en', {granularity:'sentence'});
    return lines.flatMap(line => {
      if (line.length < 440 || /^[-*#]/.test(line) || line.includes('**')) return [line];
      const out = [];
      let paragraph = '';
      for (const {segment} of splitter.segment(line)) {
        if (paragraph.length >= 260 && line.length - out.join('').length - paragraph.length >= 130) {
          out.push(paragraph);
          paragraph = '';
        }
        paragraph += segment;
      }
      return [...out,paragraph];
    });
  }

  function renderDiscussion() {
    const e = S.data.discussion, el = $('fcDisc');
    // Routine observation updates shouldn't restart a track or interrupt reading.
    const stamp = JSON.stringify([e,S.data.tracks]);
    if (stamp === S.discussionStamp) {
      S.players.forEach(pl=>pl.resume?.());
      return;
    }
    const secs = [];
    for (const ln of String(e?.markdown||'').split('\n')) {
      const m = ln.match(/^##\s+(.*)/);
      if (m) secs.push({title:m[1].trim(),lines:[],figs:[]});
      else {
        if (!secs.length) secs.push({title:'',lines:[],figs:[]});
        secs.at(-1).lines.push(ln);
      }
    }
    const stories = secs.filter(s => s.title || s.lines.join('').trim());
    const seen = new Set(), extra = {title:'Additional model graphics',lines:[],figs:[]};
    for (const [key,figures] of Object.entries(e?.figures||{})) {
      const story = stories.find(s=>s.title.toLowerCase().includes(key.toLowerCase())) || extra;
      for (const g of figures) {
        if (!g.file || seen.has(g.file)) continue;
        story.figs.push(g);
        seen.add(g.file);
      }
    }
    if (extra.figs.length) stories.push(extra);
    const options = stories.map((s,i)=>[`fcStory${i}`,s.title||'Overview']);
    options.push(['fcWeek','Seven-day forecast'],['fcGuidance','Forecast changes and accuracy']);
    const written=tOf(e?.written);
    const byline=num(written)?`Qwen · ${fMd.format(written)} · ${fTime.format(written)} CT${e.minutes?' · Written in '+esc(e.minutes)+' min':''}`:'Nebraska weather desk';
    const articles = stories.map((s,i)=>{
      const lead = i===0 && s!==extra;
      const sources=sourcesHtml(s.title);
      const title=s.title||'Overview';
      const copy = s===extra ? '' : `<div class="fc-copy">
        <div class="fc-title">${lead && e.headline?`<div class="kicker">${esc(title)}</div><h3>${esc(e.headline)}</h3>`:`<h3>${esc(title)}</h3>`}</div>
        ${mdBlocks(readingLines(s.lines))}
        ${lead && e.confidence?`<p class="fc-confidence"><strong>Confidence</strong> ${esc(e.confidence)}</p>`:''}
        ${sources?detail('fcSources'+i,'Sources',sources):''}
      </div>`;
      const figures = s.figs.slice().sort((a,b)=>Number(b.kind==='surface_analysis')-Number(a.kind==='surface_analysis'));
      const visuals = figures.length ? `<div class="fc-visuals">${figures.map(figureHtml).join('')}</div>` : '';
      return `<section class="fc-story${visuals && copy?' paired':''}" id="fcStory${i}" tabindex="-1">
        ${copy||`<h3>${esc(title)}</h3>`}${visuals}
      </section>`;
    }).join('');
    S.players.forEach(pl=>pl.destroy());
    S.players=[];
    el.innerHTML=`<div class="fc-byline">
      <div><h2>Forecast discussion</h2><p class="note">${byline}</p></div>
      <select class="pick" id="fcJump" aria-label="Jump to a section">
        <option value="">Jump to…</option>
        ${options.map(([id,label])=>`<option value="${id}">${esc(label)}</option>`).join('')}
      </select>
    </div>${articles||'<p class="fc-empty">No discussion yet.</p>'}`;
    $('fcJump').onchange=ev=>{
      const target=$(ev.target.value||'fcDisc');
      ev.target.selectedIndex=0;
      target.focus({preventScroll:true});
      target.scrollIntoView({block:'start'});
    };
    bindGraphics(el);
    S.discussionStamp=stamp;
  }


  let statesPromise = null;
  const stateLines = () => (statesPromise ||= fetch('/static/boundaries_states.json').then((r) => r.json()));

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install);
  else install();
})();
