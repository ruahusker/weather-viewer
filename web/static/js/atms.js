'use strict';

/* global ATMSData, L */
(() => {
  const D = ATMSData;
  const el = (id) => document.getElementById(id);
  const put = (id, text) => { el(id).textContent = text; };
  const base = new URL('../rendered/satellite/atms/', document.baseURI);
  const { south, north, west, east } = D.REGION;
  const region = [[south, west], [north, east]];
  const units = new Intl.NumberFormat('en-US');
  const dates = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' });
  const day = (t) => dates.format(t * 1000);
  const clock = (t, exact = false) => new Date(1000 * t).toISOString().slice(11, exact ? 19 : 16);
  const platform = (sat) => D.SATELLITES[sat];
  const coarse = () => window.matchMedia('(pointer:coarse)').matches;
  const mobile = () => window.matchMedia('(max-width:800px)').matches;
  const state = {
    index: null,
    passes: [],
    mode: 'mosaic',
    channel: 18,
    grid: null,
    cache: new Map(),
    version: 0,
    painting: 0,
    overlay: null,
    image: null,
    marker: null,
    selected: null,
    pinned: false,
    refreshing: false,
    incomplete: false,
    offline: false,
    measuredAt: 0,
    timeOffset: 0,
  };

  function now() { return Date.now() / 1000 + state.timeOffset; }

  function elapsed(stamp) {
    const minutes = Math.max(0, Math.floor((now() - stamp) / 60));
    if (minutes < 1) return '<1m ago';
    if (minutes < 60) return minutes + 'm ago';
    return Math.floor(minutes / 60) + 'h ' + String(minutes % 60).padStart(2, '0') + 'm ago';
  }

  function interval(first, last) {
    const rollover = day(first) !== day(last);
    return day(first) + ' ' + clock(first) + ' – ' + (rollover ? day(last) + ' ' : '') + clock(last) + ' UTC';
  }

  function notice(message = '', error = false) {
    el('notice').hidden = !message;
    el('notice').classList.toggle('warn', error);
    put('noteText', message);
    el('retry').hidden = !error;
  }

  const map = L.map('map', {
    zoomControl: false, zoomSnap: 0.25, zoomDelta: 0.75, minZoom: 2, maxZoom: 9,
    maxBounds: [[-10, -192], [74, -30]], maxBoundsViscosity: 0.7,
    preferCanvas: true, scrollWheelZoom: !coarse(),
  });
  map.attributionControl.setPrefix(false);
  for (const [name, z] of [['temperaturePane', 350], ['borderPane', 405], ['placePane', 450]]) {
    const pane = map.createPane(name);
    pane.style.zIndex = z;
    pane.style.pointerEvents = 'none';
  }
  map.getPane('placePane').style.filter = 'brightness(1.95) contrast(1.45) drop-shadow(0 1px 1px #0a121e)';
  const tile = (style) => 'https://{s}.basemaps.cartocdn.com/' + style + '/{z}/{x}/{y}{r}.png?key=cb1_2l3n_1_eb188b07acba78da03ca3c9c';
  L.tileLayer(tile('dark_nolabels'), {
    subdomains: 'abcd', noWrap: true,
    attribution: '&copy; <a href="https://carto.com/">CARTO</a> &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  }).addTo(map);
  L.tileLayer(tile('dark_only_labels'), {
    pane: 'placePane', subdomains: 'abcd', noWrap: true, opacity: 0.92,
  }).addTo(map);

  /** Existing WX Viewer coastlines and state borders remain visible across bright swaths. */
  async function boundaries(name, width) {
    try {
      const response = await fetch('boundaries_' + name + '.json');
      if (!response.ok) return;
      const lines = await response.json();
      const renderer = L.canvas({ pane: 'borderPane', padding: 0.2 });
      for (const style of [
        { color: '#eef8ff', weight: width + 1.1, opacity: 0.38 },
        { color: '#102538', weight: width, opacity: 0.88 },
      ]) L.geoJSON(lines, { style, renderer, interactive: false }).addTo(map);
    } catch (_) { /* The base map can still be used when a boundary file fails. */ }
  }

  function fit(bounds) {
    map.fitBounds(bounds, {
      paddingTopLeft: mobile() ? [6, 54] : [24, 84],
      paddingBottomRight: mobile() ? [6, 78] : [24, 114], animate: false, maxZoom: 6,
    });
  }

  function home() {
    const grid = state.grid;
    if (!grid?.count) { fit(region); return; }
    let minLat = north, maxLat = south, left = east, right = west;
    let found = false;
    for (const { words, meta } of grid.pieces) {
      for (let p = 0; p < words.length; p += 10) {
        if (meta.epoch + words[p + 8] < grid.first) continue;
        const lat = words[p + 1] / 100;
        const lon = (words[p] - 65536) / 100;
        minLat = Math.min(minLat, lat);
        maxLat = Math.max(maxLat, lat);
        left = Math.min(left, lon);
        right = Math.max(right, lon);
        found = true;
      }
    }
    fit(found ? [[minLat, left], [maxLat, right]] : region);
  }

  function viewHours() {
    return state.mode === 'single' ? 24 : Number(el('window').value);
  }

  function describeLegend() {
    const age = el('age').checked;
    const { breaks, colors } = D.palette(age, viewHours());
    put('legendUnit', age ? 'Hours ago' : 'Kelvin (K)');
    put('legendTitle', age ? 'Observation age' : 'Brightness temperature');
    el('gradient').style.background = 'linear-gradient(90deg,' + colors.join(',') + ')';
    el('legendValues').replaceChildren(...breaks.map((value, i) => {
      const tick = document.createElement('span');
      tick.style.left = (i / (breaks.length - 1) * 100) + '%';
      tick.textContent = value;
      return tick;
    }));
    put('frequency', '183.31 ± ' + D.OFFSETS[state.channel - 18].toFixed(1) + ' GHz');
    for (const button of el('channels').querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(!age && Number(button.dataset.band) === state.channel));
    }
  }

  const rows = D.OFFSETS.map((offset, i) => {
    const row = document.createElement('div');
    row.className = 'sample-row';
    const title = document.createElement('span');
    title.textContent = 'Ch ' + (18 + i);
    const bar = document.createElement('div');
    const fill = document.createElement('i');
    const value = document.createElement('span');
    bar.append(fill);
    row.append(title, bar, value);
    el('readings').append(row);
    row.title = '183.31 ± ' + offset.toFixed(1) + ' GHz';
    return { row, bar, fill, value };
  });

  function describeMap(sample) {
    const grid = state.grid;
    const age = el('age').checked;
    const title = age ? 'Observation age' : 'Channel ' + state.channel;
    if (sample && (state.pinned || mobile())) {
      put('productName', platform(sample.satellite) + ' · ' + (age
        ? elapsed(sample.start)
        : 'Ch ' + state.channel + ' · ' + sample.temperatures[state.channel - 18].toFixed(1) + ' K'));
      put('range', day(sample.start) + ' ' + clock(sample.start) + ' UTC · ' + (age
        ? 'Age' : elapsed(sample.start)));
    } else if (state.pinned) {
      put('productName', 'No measurement here');
      put('range', 'Select another location or pass.');
    } else {
      put('productName', 'ATMS · ' + title);
      put('range', grid?.count ? interval(grid.first, grid.last) : 'No samples in this window');
    }
  }

  /** Pin an actual beam center. A pointer in a gap never reads an adjacent swath. */
  function inspect() {
    const center = !state.selected && state.grid?.count && !mobile() && !coarse();
    const pos = center ? map.getCenter() : state.selected;
    const sample = pos && D.reading(state.grid, D.idAt(state.grid, pos.lat, pos.lng));
    const age = el('age').checked;
    el('reading').hidden = !sample;
    el('unpin').hidden = !state.pinned;
    el('legendTick').hidden = !sample;
    put('readTitle', state.pinned ? 'Pinned location' : center ? 'Map center' : 'Point reading');
    describeMap(sample);
    if (!sample) {
      if (state.marker) state.marker.remove();
      state.marker = null;
      put('instruction', pos && !center
        ? 'No measurement at this location in the selected window.'
        : (coarse() ? 'Tap a color to see the time and all five readings.' : 'Hover to inspect a beam. Click to pin a location.'));
      return;
    }
    const where = [sample.lat, sample.lon];
    const icon = L.divIcon({ className: 'beam-hit' + (state.pinned ? ' fixed' : ''), iconSize: [11, 11] });
    if (!state.marker) {
      state.marker = L.marker(where, { icon, interactive: false, keyboard: false }).addTo(map);
    } else {
      state.marker.setLatLng(where);
      if (state.marker.options.icon.options.className !== icon.options.className) state.marker.setIcon(icon);
    }
    const temperature = sample.temperatures[state.channel - 18];
    const hours = Math.max(0, (now() - sample.start) / 3600);
    const { breaks } = D.palette(age, viewHours());
    const offset = D.rampIndex(age ? hours : temperature, breaks) / (breaks.length - 1);
    el('legendTick').style.left = (offset * 100) + '%';
    put('instruction', state.pinned ? 'The location stays fixed as you change passes.' :
      (coarse() ? 'Tap any measurement to pin it.' : 'Click to pin a location across passes.'));
    put('temperature', age ? hours.toFixed(1) : temperature.toFixed(1));
    put('readingUnit', age ? ' h old' : ' K');
    put('platform', platform(sample.satellite));
    put('coordinates', sample.lat.toFixed(2) + '°N  ' + Math.abs(sample.lon).toFixed(2) + '°W');
    put('observed', day(sample.start) + ' · ' + clock(sample.start) + ' UTC');
    el('observed').dateTime = new Date(1000 * sample.start).toISOString();
    put('elapsed', elapsed(sample.start));
    const palette = D.palette(false, 12);
    rows.forEach(({ row, fill, value }, i) => {
      const t = sample.temperatures[i];
      const k = D.rampIndex(t, palette.breaks);
      fill.style.width = (100 * k / (palette.breaks.length - 1)) + '%';
      fill.style.background = palette.colors[Math.round(k)];
      row.classList.toggle('active', !age && i + 18 === state.channel);
      value.textContent = t.toFixed(1) + ' K';
    });
    put('beamInfo', 'Scan ' + clock(sample.start, true) + '–' + clock(sample.end, true)
      + ' UTC · ' + sample.zenith.toFixed(1) + '° view');
  }

  function clearPin() {
    state.pinned = false;
    state.selected = null;
    inspect();
  }

  function pin(position) {
    if (state.pinned && map.latLngToContainerPoint(position)
      .distanceTo(map.latLngToContainerPoint(state.selected)) <= 7) {
      clearPin();
      return;
    }
    state.pinned = true;
    state.selected = position;
    inspect();
  }

  function removeOverlay() {
    state.overlay?.remove();
    if (state.image) URL.revokeObjectURL(state.image);
    state.overlay = null;
    state.image = null;
  }

  function status() {
    const grid = state.grid;
    const outdated = !state.index || now() - state.index.generated > 2700 || state.offline;
    el('mapLabel').classList.toggle('stale', !grid?.count || outdated || state.incomplete);
    if (state.offline) notice('Refresh failed. Check the observation times before using this view.', true);
    else if (outdated) notice('This satellite feed is delayed. Times shown are UTC.', true);
    else if (state.incomplete) notice('Some measurements could not be loaded. Coverage is incomplete.', true);
    else if (!grid?.count) notice('No passes in this window. Choose a longer period or another satellite.');
    else notice();
  }

  /** Only replace the layer when its complete image is decoded. */
  async function paint() {
    const version = ++state.painting;
    const grid = state.grid;
    describeLegend();
    inspect();
    if (!grid?.count) {
      removeOverlay();
      if (grid) status();
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = grid.width;
    canvas.height = grid.height;
    const rgba = D.colorize(grid, state.channel, el('age').checked, viewHours(), now());
    const context = canvas.getContext('2d');
    context.putImageData(new ImageData(rgba, grid.width, grid.height), 0, 0);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (version !== state.painting) return;
    if (!blob) throw new Error('Map rendering failed');
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
    } catch (err) {
      URL.revokeObjectURL(url);
      throw err;
    }
    if (version !== state.painting) { URL.revokeObjectURL(url); return; }
    const layer = L.imageOverlay(image, region, {
      className: 'beam-raster', pane: 'temperaturePane', opacity: 0.94, interactive: false,
    }).addTo(map);
    removeOverlay();
    state.image = url;
    state.overlay = layer;
    status();
  }

  async function request(path, cache) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 25000);
    try {
      const response = await fetch(new URL(path, base), { signal: ctrl.signal, cache });
      if (!response.ok) throw new Error('Observation file unavailable');
      return { data: await response.arrayBuffer(), date: response.headers.get('Date') };
    } finally {
      clearTimeout(timer);
    }
  }

  async function readFile(meta) {
    const { data } = await request(meta.file, 'force-cache');
    if (window.crypto?.subtle) {
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
      const digest = Array.from(hash.slice(0, 8), (v) => v.toString(16).padStart(2, '0')).join('');
      if (meta.digest !== digest) throw new Error('Changed observation data');
    }
    return D.unpack(meta, data);
  }

  function piece(meta) {
    if (!state.cache.has(meta.file)) {
      state.cache.set(meta.file, readFile(meta).catch((e) => { state.cache.delete(meta.file); throw e; }));
    }
    return state.cache.get(meta.file);
  }

  function controls() {
    const single = state.mode === 'single';
    el('mosaic').setAttribute('aria-pressed', String(!single));
    el('single').setAttribute('aria-pressed', String(single));
    el('passRow').hidden = !single;
    el('sourceRow').hidden = single;
    el('newer').disabled = el('pass').selectedIndex <= 0;
    el('older').disabled = el('pass').selectedIndex < 0 || el('pass').selectedIndex >= state.passes.length - 1;
    put('sourceHint', single ? 'Choose a pass by its UTC start time. Arrows move through the last 24 hours.'
      : 'Each location shows its latest pass. Compare times with the age layer.');
    const latest = state.passes.find((r) => single || el('sensor').value === 'both' || el('sensor').value === r.satellite);
    put('latest', latest ? clock(latest.last) + ' UTC · ' + elapsed(latest.last) : 'None in 24 h');
    if (latest) el('latest').dateTime = new Date(1000 * latest.last).toISOString();
  }

  async function display(focus = false) {
    controls();
    if (!state.index) return;
    const version = ++state.version;
    const single = state.mode === 'single';
    const end = Math.floor(now());
    const start = end - viewHours() * 3600;
    const sensor = el('sensor').value;
    const selected = state.passes[el('pass').selectedIndex];
    const records = single ? selected?.records || [] : state.index.records.filter(
      (r) => r.last >= start && (sensor === 'both' || r.satellite === sensor));
    const since = single && selected ? Math.floor(selected.first) : start;
    const signature = [state.mode, sensor, viewHours(), ...records.map((r) => r.file)].join('/');
    const redraw = state.grid?.signature !== signature;
    if (redraw) {
      ++state.painting;
      state.grid = null;
      removeOverlay();
      if (!state.pinned) state.selected = null;
      inspect();
      notice('Loading ' + (single ? 'satellite pass' : 'observations') + '…');
    }
    const pending = await Promise.allSettled(records.map(piece));
    if (version !== state.version) return;
    const valid = pending.filter((p) => p.status === 'fulfilled').map((p) => p.value);
    state.incomplete = valid.length !== records.length;
    const grid = D.mosaic(valid, since, end);
    grid.signature = signature;
    state.grid = grid;
    state.measuredAt = end;
    put('sampleCount', grid.count ? units.format(grid.count) + ' samples' : 'No samples');
    if (focus && grid.count && !state.pinned) home();
    await paint();
  }

  function showError(error) {
    console.error('Microwave data', error.message);
    ++state.painting;
    removeOverlay();
    state.grid = null;
    inspect();
    notice('Could not draw the microwave map. Try refreshing the feed.', true);
  }

  function update() { display(state.mode === 'single').catch(showError); }

  async function refresh() {
    if (state.refreshing) return;
    state.refreshing = true;
    el('refresh').disabled = true;
    try {
      const { data, date } = await request('passes.json?time=' + Math.floor(Date.now() / 60000), 'no-store');
      const srv = Date.parse(date);
      if (Number.isFinite(srv)) state.timeOffset = (srv - Date.now()) / 1000;
      const index = D.inventory(JSON.parse(new TextDecoder().decode(data)));
      if (index.generated > now() + 300) throw new Error('Check observation clock');
      state.index = index;
      state.offline = false;
      const keep = new Set(index.records.map((r) => r.file));
      for (const name of state.cache.keys()) if (!keep.has(name)) state.cache.delete(name);
      const prev = el('pass').value;
      state.passes = D.passes(index.records).filter((r) => r.last > now() - 86400);
      el('pass').replaceChildren(...state.passes.map((r) => new Option(
        platform(r.satellite) + ' · ' + day(r.first) + ' ' + clock(r.first) + 'Z', r.id)));
      if (state.passes.some((r) => r.id === prev)) el('pass').value = prev;
      put('updated', 'Feed updated ' + day(index.generated) + ' · ' + clock(index.generated) + ' UTC');
      await display();
    } catch (_) {
      state.offline = true;
      if (state.index && state.grid) {
        status();
      } else {
        put('range', 'Satellite observations unavailable');
        put('updated', 'Unable to reach the satellite feed');
        notice('No satellite data could be loaded.', true);
      }
    } finally {
      state.refreshing = false;
      el('refresh').disabled = false;
    }
  }

  function changeChannel(event) {
    const button = event.target.closest('button[data-band]');
    if (!button) return;
    state.channel = Number(button.dataset.band);
    el('age').checked = false;
    paint().catch(showError);
  }

  function stepPass(increment) {
    const i = el('pass').selectedIndex + increment;
    if (i < 0 || i >= state.passes.length) return;
    el('pass').selectedIndex = i;
    update();
  }

  el('mosaic').addEventListener('click', function mosaicMode() {
    if (state.mode === 'mosaic') return;
    state.mode = 'mosaic';
    display(true).catch(showError);
  });
  el('single').addEventListener('click', function passMode() { state.mode = 'single'; update(); });
  for (const id of ['sensor', 'window', 'pass']) el(id).addEventListener('change', update);
  el('older').addEventListener('click', function olderPass() { stepPass(1); });
  el('newer').addEventListener('click', function newerPass() { stepPass(-1); });
  el('channels').addEventListener('click', changeChannel);
  el('age').addEventListener('change', function showAge() { paint().catch(showError); });
  el('unpin').addEventListener('click', clearPin);
  el('retry').addEventListener('click', refresh);
  el('refresh').addEventListener('click', refresh);
  el('home').addEventListener('click', home);
  el('zoomIn').addEventListener('click', function zoomIn() { map.zoomIn(); });
  el('zoomOut').addEventListener('click', function zoomOut() { map.zoomOut(); });
  el('guideOpen').addEventListener('click', function openGuide() { el('guide').showModal(); });
  map.on('click', function pinReading(event) { pin(event.latlng); });
  map.on('mousemove', function moveReading(e) {
    if (state.pinned || coarse() || !state.grid) return;
    if (state.selected && D.idAt(state.grid, e.latlng.lat, e.latlng.lng)
      === D.idAt(state.grid, state.selected.lat, state.selected.lng)) return;
    state.selected = e.latlng;
    inspect();
  });
  map.on('mouseout moveend', function leaveMap() { if (!state.pinned) clearPin(); });
  el('map').addEventListener('keydown', function mapKeys(event) {
    if (event.key === 'Enter') { event.preventDefault(); pin(map.getCenter()); }
  });
  document.addEventListener('keydown', function keys(event) {
    if (event.key === 'Escape' && !el('guide').open) clearPin();
  });
  document.addEventListener('visibilitychange', function visible() {
    if (!document.hidden && now() - state.measuredAt > 240) refresh();
  });
  window.setInterval(function refreshWhileVisible() {
    if (document.hidden) return;
    if (now() - state.measuredAt > 280) refresh();
    else {
      controls();
      if (el('age').checked) paint().catch(showError);
      else inspect();
    }
  }, 60000);

  if (document.referrer) {
    const from = new URL(document.referrer);
    if (from.origin === location.origin && /^\/(?:wx\/)?(?:index\.html|mobile\.html)?$/.test(from.pathname)) {
      el('back').href = from.href;
    }
  }
  fit(mobile() ? [[24, -123], [49, -70]] : [[24, -137], [53, -66]]);
  boundaries('coastline', 1.25);
  boundaries('states', 0.85);
  describeLegend();
  refresh();
})();
