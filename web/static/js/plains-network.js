'use strict';

/** Inspect only measurements in the selected run. Use the viewer's local boundary files. */
(() => {
  const el = id => document.getElementById(id);
  const panel = el('network');
  const layer = el('instruments');
  const site = el('station');
  const status = el('stationInfo');
  const button = el('region');
  const state = {map: null, markers: null, record: null, sources: null, points: new Map(), busy: false};
  const themes = {surface: '#84c7ff', balloons: '#f5bf77', radar: '#c9a1fc', velocity: '#83e2eb', roads: '#f897a1', rural: '#7edcaa', coop: '#c3f6ff', buoys: '#82d4ff'};
  const fmt = (value, unit, digits = 0) => Number.isFinite(value) ? value.toFixed(digits) + unit : '—';
  const position = entry => [entry.lat, entry.lon];

  /** Measurements use different units at the surface and 500 mb. */
  function description(entry) {
    if (layer.value === 'buoys') return 'Ocean buoy · ' + fmt(entry.pressure_hpa, ' hPa', 1) +
      ' · hourly average ending ' + fmt(entry.age, ' h before the run');
    if (layer.value === 'coop') return 'Snow depth · ' + fmt(entry.depth_in, ' in', 1) +
      ' · ' + fmt(entry.age, ' h before the run');
    if (layer.value === 'rural') return 'Rural air · ' + fmt(entry.temp_f, '°F', 1) +
      ' · ' + fmt(entry.age, ' min before the run');
    if (layer.value === 'roads') return 'Roadside air · ' + fmt(entry.temp_f, '°F', 1) +
      ' · ' + fmt(entry.age, ' min before the run');
    if (layer.value === 'radar') return 'Base sweep ended ' + entry.end.slice(11, 19) + 'Z';
    if (layer.value === 'velocity') {
      const layers = entry.levels.map(v => v.mb + ' mb · ' + fmt(v.kt, ' kt') +
        (Number.isFinite(v.from) ? ' from ' + v.from + '°' : '') + ' · through +' + v.through + 'h');
      return 'Wind estimate · ' + entry.end.slice(11, 19) + 'Z · ' + layers.join(' / ');
    }
    if (layer.value === 'balloons') {
      return '500 mb · ' + fmt(entry.temp_c, '°C', 1) + ' · Dew point ' + fmt(entry.dew_c, '°C', 1) +
        ' · Wind ' + fmt(entry.wind_kt, ' kt') + ' · Height ' + fmt(entry.height_m, ' m');
    }
    return fmt(entry.temp_f, '°F', 1) + ' · Dew point ' + fmt(entry.dew_f, '°F', 1) +
      ' · Wind ' + fmt(entry.wind_mph, ' mph') + ' · 1 h gauge ' + fmt(entry.gauge_in, ' in', 2);
  }

  function reset() {
    const points = [...state.points.values()];
    const time = layer.value === 'balloons'
      ? state.record.plains.observations.balloon_cycle : state.record.init_time;
    const qualifier = layer.value === 'balloons' ? 'launch cycle' :
      ['roads', 'rural', 'coop', 'buoys'].includes(layer.value) ? 'before' : layer.value === 'surface' ? 'hour ending' : 'sweep cutoff';
    status.textContent = points.length + ' sites · ' + qualifier + ' ' + time.slice(0, 10) + ' ' + time.slice(11, 13) + 'Z';
    state.map.closePopup();
    if (points.length) state.map.fitBounds(points.map(point => position(point.entry)),
      {padding: [14, 14], maxZoom: 5.6, animate: false});
  }

  function selectPoint() {
    const point = state.points.get(site.value);
    if (!point) return reset();
    const entry = point.entry;
    if (!state.map.getBounds().pad(-.08).contains(position(entry)) || state.map.getZoom() < 6) {
      const z = Math.max(6, state.map.getZoom());
      const center = state.map.project(position(entry), z).subtract([0, 24]);
      state.map.setView(state.map.unproject(center, z), z, {animate: false});
    }
    point.marker.openPopup();
    status.textContent = entry.id + ' · ' + description(entry);
  }

  function pick(event) {
    site.value = event.target.options.site;
    selectPoint();
  }

  function focusRegion() {
    site.value = '';
    reset();
    state.map.fitBounds(state.outline.getBounds(), {padding: [12, 12], animate: false});
  }

  function resizePoints() {
    const z = state.map.getZoom();
    const radius = layer.value === 'surface' ? Math.min(5, Math.max(2, z * .75 - .4)) : 5;
    for (const point of state.points.values()) point.marker.setRadius(radius);
  }

  /** Provide a keyboard-accessible duplicate of the marker navigation. */
  function draw() {
    state.markers.clearLayers();
    state.points.clear();
    site.replaceChildren(new Option('All sites', ''));
    const kind = layer.value;
    for (const entry of state.sources[kind]) {
      const name = [entry.id, entry.state?.trim() || entry.country].filter(Boolean).join(' · ');
      const popup = document.createElement('div');
      const title = document.createElement('strong');
      title.textContent = name;
      popup.append(title, document.createElement('br'), description(entry));
      const marker = L.circleMarker(position(entry), {
        site: entry.id, color: '#091522', weight: .9, fillOpacity: .95, bubblingMouseEvents: false,
        fillColor: kind === 'surface' && (state.record.plains.states || ['NE', 'IA', 'KS', 'MO']).includes(entry.state) ? '#72f2c6' : themes[kind]
      }).addTo(state.markers).bindPopup(popup, {minWidth: 120, maxWidth: 185, closeButton: false,
        autoPanPaddingTopLeft: [9, 12], autoPanPaddingBottomRight: [9, 75]});
      marker.on('click', pick);
      state.points.set(entry.id, {entry, marker});
      site.add(new Option(name, entry.id));
    }
    reset();
    resizePoints();
  }

  /** Fit the network only after the disclosure has a measurable size. */
  async function initialize() {
    if (!panel.open || state.busy) return;
    if (state.map) {
      state.map.invalidateSize();
      return;
    }
    state.busy = true;
    layer.disabled = site.disabled = button.disabled = true;
    status.textContent = 'Loading observation record…';
    try {
      const response = await fetch(el('observations').href);
      if (!response.ok) throw new Error('Unavailable run');
      const record = await response.json();
      if (Date.parse(record.cutoff) !== Date.parse(state.record.init_time)) throw new Error('Run mismatch');
      const radar = Object.entries(record.motion.latest?.radar || {}).map(([id, details]) => ({id, ...details}));
      state.sources = {surface: record.network.surface, balloons: record.network.balloons, radar,
        velocity: (record.velocity || []).map(r => ({...r, id:r.site})),
        roads: record.network.roads || [], rural: record.network.rural || [], coop: record.network.coop || [],
        buoys: record.network.buoys || []};
      for (const [key, list] of Object.entries(state.sources)) {
        state.sources[key] = list.filter(row => position(row).every(Number.isFinite))
          .sort((a, b) => a.id.localeCompare(b.id));
        layer.querySelector('option[value="' + key + '"]').disabled = !state.sources[key].length;
      }
      const map = L.map('stationMap', {
        preferCanvas: true, zoomSnap: .1, zoomDelta: .75, minZoom: 1.3, maxZoom: 10,
        scrollWheelZoom: false, attributionControl: false, zoomControl: false, zoomAnimation: false, fadeAnimation: false,
        maxBounds: [[5, -168], [81, -35]], maxBoundsViscosity: 1
      });
      state.map = map;
      L.control.zoom({position: 'bottomright'}).addTo(map);
      map.on('zoomend', resizePoints);
      map.createPane('geography').style.zIndex = 260;
      state.markers = L.layerGroup().addTo(map);
      state.outline = L.geoJSON(record.network.outline, {
        interactive: false, style: {color: '#61dbb0', weight: 1.6, fillOpacity: .10}
      }).addTo(map);
      draw();
      await Promise.all(['states', 'countries', 'coastline', 'lakes'].map(async function boundary(name) {
        const result = await fetch('/static/boundaries_' + name + '.json');
        if (!result.ok) return;
        L.geoJSON(await result.json(), {
          pane: 'geography', interactive: false, style: {
            color: name === 'states' ? '#374958' : '#526778', weight: name === 'states' ? .9 : 1.25,
            fillColor: '#111e2c', fillOpacity: .75
          }
        }).addTo(map);
      }));
    } catch {
      status.textContent = state.map ? 'Some boundaries are unavailable.' : 'Could not load this observation record. Reopen to retry.';
    } finally {
      state.busy = false;
      layer.disabled = site.disabled = button.disabled = !state.map;
    }
  }

  function ready(event) {
    if (!window.L) return;
    state.record = event.detail;
    panel.hidden = false;
    panel.addEventListener('toggle', initialize);
    button.addEventListener('click', focusRegion);
    layer.addEventListener('change', draw);
    site.addEventListener('change', selectPoint);
  }

  document.addEventListener('plains:run', ready, {once: true});
})();
