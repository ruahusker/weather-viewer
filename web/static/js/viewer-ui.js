'use strict';

/** Shared product favorites and readable run labels for both viewer layouts. */
(() => {
  const STORAGE_KEY = 'wx_favorite_products';
  const listeners = new Set();
  const validId = (id) => typeof id === 'string' && /^[a-z0-9_]{1,64}$/.test(id);
  function readFavorites() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
      return new Set(Array.isArray(saved) ? saved.filter(validId) : []);
    } catch { return new Set(); }
  }
  const state = { favorites: readFavorites() };
  const notify = () => listeners.forEach((listener) => listener());
  const favorites = {
    list: () => [...state.favorites],
    has: (id) => state.favorites.has(id),
    toggle(id) {
      if (!validId(id)) return;
      if (state.favorites.has(id)) state.favorites.delete(id);
      else state.favorites.add(id);
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify([...state.favorites])); } catch {}
      notify();
    },
    subscribe(listener) { listeners.add(listener); return () => listeners.delete(listener); },
  };
  window.addEventListener('storage', function syncFavorites(event) {
    if (event.key === STORAGE_KEY || event.key === null) {
      state.favorites = readFavorites();
      notify();
    }
  });
  function runStatus(run, older = false) {
    const progress = run.is_complete ? 'Complete' : run.completed_fxx?.length ? 'Updating' : 'Waiting';
    const grid = run.grid_degrees === 0.1 ? ' · 11 km' : run.grid_degrees === 0.25 ? ' · 0.25°' : '';
    return (older ? `Older · ${progress}` : progress) + grid;
  }
  const satLegendKeys = {
      // Visible/Near-IR
      'vis':           'goes_vis_02',
      'vis_blue':      'goes_vis_blue_01',
      'veggie':        'goes_veggie',
      'cirrus':        'goes_cirrus_04',
      'snow_ice':      'goes_snow_ice_05',
      'cloud_particle': 'goes_cloud_particle_06',
      // IR bands
      'ir':            'goes_ir_13',
      'ir_14':         'goes_ir_14',
      'ir_dirty':      'goes_ir_dirty_15',
      'co2':           'goes_co2_16',
      'cloud_top':     'goes_cloud_top_11',
      'ozone':         'goes_ozone_12',
      'sw_ir':         'goes_sw_ir_07',
      // Water Vapor
      'wv':            'goes_wv_09',
      'upper_wv':      'goes_upper_wv_08',
      'lower_wv':      'goes_lower_wv_10',
      // Derived products
      'pwat':          'goes_pwat',
      'sst':           'goes_sst',
      'rain_rate':     'goes_rain_rate',
      'stability':     'goes_stability',
      'fire':          'goes_fire',
      // Detail products
      'vis_1km':       'goes_vis_1km',
      'ir_native':     'goes_ir_native',
      // Mesoscale sectors reuse the same visible/IR color scales
      'm1_ir_1km':     'goes_m1_ir_1km',
      'm2_ir_1km':     'goes_m2_ir_1km',
      'm1_vis_1km':    'goes_m1_vis_1km',
      'm2_vis_1km':    'goes_m2_vis_1km',
    };
  /** Only use verified copies of the same type. Keep pressure geometry as JSON. */
  function modelExtension(original, availability, param, hour) {
    const frame = 'f' + String(hour).padStart(2, '0');
    const copy = availability?._lossless?.[param]?.[frame];
    if (original === 'png' && copy === 'webp') return copy;
    if (original === 'wind.svg' && copy === 'lossless.svg') return copy;
    return original;
  }

  function originalFrame(src) {
    const url = src.startsWith('blob:') ? src.slice(src.indexOf('#') + 1) : src;
    return url.replace(/(\/f\d+(?:_\d+min)?)\.(webp|lossless\.svg)(?=\?|$)/,
      (_, frame, ext) => frame + (ext === 'webp' ? '.png' : '.wind.svg'));
  }

  /** A missing or undecodable companion can retry once, including from a blob. */
  function retryOriginal(image) {
    if (!/\.(webp|lossless\.svg)(?:\?|$)/.test(image.src)) return false;
    const original = originalFrame(image.src);
    if (!/\.(png|wind\.svg)(?:\?|$)/.test(original)) return false;
    image.src = original;
    return true;
  }

  /** Forecast offsets may include a subhourly suffix, e.g. 01_15min. */
  function forecastMinutes(fxx) {
    const match = String(fxx).match(/^(\d+)(?:_(\d+)min)?$/);
    return match ? Number(match[1]) * 60 + Number(match[2] || 0) : 0;
  }

  /** Match the paused lead time across product cadences, preferring the earlier frame on ties. */
  function pausedForecastIndex(hours, pausedFxx) {
    if (pausedFxx == null) return 0;
    const target = forecastMinutes(pausedFxx);
    let best = 0;
    let distance = Infinity;
    for (const [index, hour] of hours.entries()) {
      const delta = Math.abs(forecastMinutes(hour) - target);
      if (delta < distance) {
        best = index;
        distance = delta;
      }
      if (delta === 0) break;
    }
    return best;
  }

  /** Retain complete, encoded frames for one timeline. Only decode nearby images. */
  function createFrameCache(onProgress) {
    const saved = new Map(), pending = new Map(), warm = new Map(), retries = new Map();
    const recent = new Map();
    let urls = [], active = new Set(), queue = [], index = 0, first = 0, last = 0;
    let counter, slider, waiting, warmTimer;
    const has = url => saved.has(url);
    const accepts = url => active.has(url);
    const source = url => saved.get(url) || url;
    const clamp = i => Math.max(first, Math.min(last, i));
    const next = i => first === last ? null : i >= last ? first : i + 1;

    function progress() {
      // Comparison counts complete groups and warms those images together.
      if (onProgress) return onProgress(has,retries.size > 0);
      // A completed download beyond a hole counts, but cannot unlock the gap.
      first = last = index;
      if (has(urls[index])) {
        while (first > 0 && has(urls[first - 1])) first--;
        while (last + 1 < urls.length && has(urls[last + 1])) last++;
      }
      if (slider) {
        const span = Math.max(1, urls.length - 1);
        slider.disabled = first === last;
        slider.dataset.prefetch = '';
        slider.style.setProperty('--ready-from', 100 * first / span + '%');
        slider.style.setProperty('--ready-to', 100 * last / span + '%');
      }
      if (!counter) return;
      const loaded = saved.size, total = active.size;
      const icon = loaded === total ? '✓' : retries.size ? '↻' : '↓';
      counter.textContent = `${icon} ${loaded}/${total}` + (counter.id === 'frameCounter' ? ' downloaded' : '');
      counter.title = `${loaded} of ${total} frames downloaded` + (retries.size ? ' · Retrying failed downloads' : '');
      counter.setAttribute('aria-label', counter.title);
      counter.classList.toggle('loading', loaded !== total);
    }

    /** Keep recently painted model frames for repeated jumps outside the nearby
     * window. Cap both the count and the estimated decoded RGBA storage. */
    function remember(src, image) {
      if (!src.startsWith('blob:')) return;
      warm.delete(src);
      recent.delete(src);
      recent.set(src, image);
      let bytes = 0;
      for (const img of recent.values()) bytes += img.naturalWidth * img.naturalHeight * 4;
      while (recent.size > 5 || bytes > 48 * 1024 * 1024) {
        const [key, oldest] = recent.entries().next().value;
        bytes -= oldest.naturalWidth * oldest.naturalHeight * 4;
        recent.delete(key);
      }
    }

    function warmImages() {
      const nearby = new Set();
      for (const i of [index, index + 1, index - 1, index + 2, index - 2]) {
        const url = urls[i];
        if (has(url) && /\.(png|webp|svg|jpe?g)(?:\?|$)/i.test(url)) nearby.add(source(url));
      }
      for (const src of warm.keys()) if (!nearby.has(src)) warm.delete(src);
      for (const src of nearby) {
        if (warm.has(src) || recent.has(src)) continue;
        const img = new Image();
        warm.set(src, img);
        img.src = src;
        img.decode?.().catch(() => {});
      }
    }

    function release(url) {
      pending.get(url)?.abort();
      pending.delete(url);
      clearTimeout(retries.get(url)?.timer);
      retries.delete(url);
      if (has(url)) {
        warm.delete(source(url));
        recent.delete(source(url));
        URL.revokeObjectURL(source(url).split('#')[0]);
        saved.delete(url);
      }
    }

    function clear() {
      clearTimeout(warmTimer);
      for (const url of active) release(url);
      urls = [];
      queue = [];
      active.clear();
      warm.clear();
      recent.clear();
      index = first = last = 0;
      if (slider) {
        slider.disabled = true;
        delete slider.dataset.prefetch;
      }
      if (counter) {
        counter.textContent = '—';
        counter.title = '';
        counter.removeAttribute('aria-label');
        counter.classList.remove('loading');
      }
      slider = counter = waiting = null;
    }

    async function download(url, signal) {
      const response = await fetch(url, {
        signal, priority: url === urls[index] ? 'high' : 'low',
        cache: retries.has(url) ? 'reload' : 'force-cache',
      });
      if (!response.ok) throw new Error(`Frame: ${response.status}`);
      const blob = await response.blob();
      if (!blob.size || blob.type === 'text/html') throw new Error('Invalid frame');
      return blob;
    }

    function load(url) {
      if (has(url)) return Promise.resolve(source(url));
      if (pending.has(url)) return pending.get(url).promise;
      if (!accepts(url)) return Promise.reject(new Error('Inactive frame'));
      clearTimeout(retries.get(url)?.timer);
      const controller = new AbortController();
      const {signal} = controller;
      let fetched = url;
      controller.promise = download(url, signal).catch(error => {
        fetched = originalFrame(url);
        if (signal.aborted || fetched === url) throw error;
        return download(fetched, signal);
      }).then(blob => {
        if (signal.aborted) return;
        const src = URL.createObjectURL(blob) + '#' + fetched;
        saved.set(url, src);
        retries.delete(url);
        return src;
      }).catch(error => {
        if (signal.aborted) return;
        const delay = Math.min(30000, (retries.get(url)?.delay || 500) * 2);
        const timer = setTimeout(() => { queue.unshift(url); pump(); }, delay);
        retries.set(url, {delay, timer});
        throw error;
      }).finally(() => {
        if (signal.aborted) return;
        pending.delete(url);
        pump();
        progress();
        if (has(url) && waiting?.url === url) {
          const {draw} = waiting;
          waiting = null;
          draw(source(url));
        }
        if (!onProgress && Math.abs(index - urls.indexOf(url)) <= 2) warmImages();
      });
      pending.set(url, controller);
      return controller.promise;
    }

    function pump() {
      if (document.hidden) return;
      while (queue.length && pending.size < 4) {
        const url = queue.shift();
        if (!has(url) && !pending.has(url)) load(url).catch(() => {});
      }
    }

    /** Load models and satellite in playback order. Live radar prioritizes nearby scans. */
    function plan(list, current, indicator, track, sourceType) {
      if (!list[current]) return clear();
      const keep = new Set(list);
      for (const url of active) if (!keep.has(url)) release(url);
      active = keep;
      urls = list;
      counter = indicator;
      slider = track;
      index = current;
      if (waiting?.url !== urls[index]) waiting = null;
      if (sourceType === 'models' || sourceType === 'satellite') {
        // Start at the selected time and wrap once to cover the full loop.
        queue = urls.slice(index).concat(urls.slice(0, index));
      } else {
        queue = [];
        for (let n = 0; n < urls.length; n++) {
          if (index + n < urls.length) queue.push(urls[index + n]);
          if (n && index >= n) queue.push(urls[index - n]);
        }
      }
      queue = queue.filter(url => !has(url) && !pending.has(url) && !retries.has(url));
      progress();
      pump();
    }

    /** A single pending paint shares the download and cannot outlive selection. */
    function show(i, draw) {
      index = i;
      const url = urls[i];
      waiting = null;
      if (has(url)) draw(source(url));
      else waiting = {url, draw};
      clearTimeout(warmTimer);
      warmTimer = setTimeout(warmImages, 45);
    }
    return { source, has, accepts, load, plan, show, clamp, next, clear, pump, remember,
      image: src => recent.get(src) || warm.get(src) };
  }

  /** Keep Leaflet's transform on one permanent surface. Decode the next image
   * off the map, then swap it into that same surface without resetting bounds. */
  let ModelOverlay;
  function modelOverlay(url, bounds, options) {
    ModelOverlay ||= L.ImageOverlay.extend({
      _initImage() {
        this._image = L.DomUtil.create('div', 'leaflet-image-layer');
        if (this._zoomAnimated) this._image.classList.add('leaflet-zoom-animated');
        this._updateZIndex();
        this.setUrl(this._url);
      },
      getElement() { return this._image?.firstElementChild || this.pendingImage; },
      setUrl(src) {
        // Keep one decode moving even when drag events arrive faster than
        // full-resolution images can paint. Only the latest target follows it.
        this._queuedUrl = null;
        // Comparison owns its decoded images and hands over a complete
        // timestamp at once. Keep those out of the single-map cache.
        const prepared = typeof src !== 'string';
        const ready = prepared ? src : frames.image(src);
        if (prepared) src = ready.src;
        if (src === this._url && this.getElement()) return this;
        if (this.pendingImage && !(ready?.complete && ready.naturalWidth)) {
          this._queuedUrl = src;
          return this;
        }
        this._url = src;
        if (!this._image) return this;
        this.cancelImage();
        const image = this.pendingImage = ready?.complete && ready.naturalWidth ? ready : new Image();
        image.className = 'leaflet-image-layer ' + (this.options.className || '');
        image.style.width = image.style.height = '100%';
        image.fetchPriority = 'high';
        image.draggable = false;
        image.alt = '';
        if (this.options.crossOrigin && image !== ready) image.crossOrigin = 'anonymous';
        this._loading = new Promise(resolve => { this._resolve = resolve; });
        const finish = ok => {
          if (this.pendingImage !== image) return;
          image.onload = image.onerror = null;
          if (ok) {
            this._image.replaceChildren(image);
            if (!prepared) frames.remember(src, image);
          }
          this.pendingImage = null;
          this._resolve();
          this.fire(ok ? 'load' : 'error');
          if (this._queuedUrl) this.setUrl(this._queuedUrl);
        };
        if (image === ready) {
          finish(true);
          return this;
        }
        image.onload = async () => {
          try { await image.decode?.(); } catch { /* Some browsers reject decoded SVGs. */ }
          finish(image.complete && image.naturalWidth > 0);
        };
        image.onerror = () => { if (!retryOriginal(image)) finish(false); };
        image.src = src;
        return this;
      },
      cancelImage() {
        this._queuedUrl = null;
        if (!this.pendingImage) return;
        this.pendingImage.onload = this.pendingImage.onerror = null;
        this.pendingImage.removeAttribute('src');
        this.pendingImage = null;
        this._resolve();
      },
      onRemove(map) {
        this.cancelImage();
        L.ImageOverlay.prototype.onRemove.call(this, map);
      },
    });
    return new ModelOverlay(url, bounds, options);
  }

  /** Keep trace precipitation and low ceilings visible even on narrow screens. */
  function paintLegendBands(ctx, canvas, colors) {
    colors.forEach((color, index) => {
      const left = Math.round(canvas.width * index / colors.length);
      const right = Math.round(canvas.width * (index + 1) / colors.length);
      ctx.fillStyle = color;
      ctx.fillRect(left, 0, right - left, canvas.height);
    });
  }

  /** Position numeric thresholds at boundaries and category labels inside bands. */
  function legendPosition(data, value) {
    if (data.discrete && data.bounds?.length >= 2) {
      const bounds = data.bounds;
      const upper = bounds.findIndex(edge => edge > value);
      if (upper < 0) return 1;
      if (upper === 0) return 0;
      const fraction = (value - bounds[upper - 1]) / (bounds[upper] - bounds[upper - 1]);
      return (upper - 1 + fraction) / (bounds.length - 1);
    }
    return Math.max(0, Math.min(1, (value - data.vmin) / (data.vmax - data.vmin || 1)));
  }

  /** Prefer the exact grid sample. Never infer a vector or contour from artwork. */
  async function modelPoint(base, model, run, hour, param, lat, lon, signal, warmup = false) {
    if (!/^\d+$/.test(String(hour))) return null;
    const path = [model, run, hour, param].map(encodeURIComponent).join('/');
    const query = new URLSearchParams({ lat: lat.toFixed(5), lon: lon.toFixed(5) });
    if (!/^(wind_|max_wind|mslp|psfc|height_)/.test(param)) query.set('estimate', '1');
    const url = `${base}/api/value/${path}?${query}`;
    let response = await fetch(url, { signal });
    // A busy decoder can free up as another layer finishes. Retry a visible
    // probe once, leaving speculative warmups and missing cells alone.
    if (response.status === 503 && !warmup && !signal?.aborted) {
      response = await fetch(url, { signal });
    }
    if (!response.ok) return null;
    const data = await response.json();
    if (!data.text && !Number.isFinite(data.value)) return null;
    const native = data.source === 'grib';
    const digits = data.unit === 'in' || param === 'lightning' ? 2 : 1;
    const number = data.text || `${data.value.toFixed(digits)} ${data.unit || ''}`.trim();
    const value = (native ? '' : '≈') + (param === 'snow_ratio' ? data.value.toFixed(1) + ':1' : number);
    const direction = Number.isFinite(data.direction_deg)
      ? String(data.direction_deg || 360).padStart(3, '0') + '°' : '';
    const provenance = native ? 'Nearest grid cell' : 'Image estimate';
    let label = (data.label || param).replace(/ \([^()]+\)$/, '');
    if (Number.isFinite(data.period_hours)) {
      label = `${data.period_hours}h ${label.replace(/^\d+h(?:r)? /, '')}`;
    }
    if (model === 'ecmwf' && param === 'snow_depth') label = '10:1 snow depth estimate';
    if (param === 'snowfall') label = 'Snowfall water equivalent';
    const gust = param === 'wind_gusts';
    const bearing = direction ? `${gust ? '10 m ' : ''}from ${direction}` : '';
    const context = `${model.toUpperCase()} · ${run.slice(8)}Z · F${String(hour).padStart(2,'0')}`;
    return { ...data, label, value, direction, provenance, context, gust,
      summary: [value, bearing].filter(Boolean).join(' · ') };
  }

  /** Only AIGFS estimates snowfall phase from the thermal profile alone. */
  function experimentalSnowLabel(model, param) {
    const match = model === 'aigfs' && /^(kuchera|snow_10to1)_(6|12)hr$/.exec(param);
    if (!match) return '';
    const ratio = match[1] === 'kuchera' ? 'Kuchera' : '10:1';
    return `${match[2]}h ${ratio} Snow · Experimental`;
  }

  /** Accumulations can have different periods on successive frames. */
  function modelNote(model, param, hour, fallback = '') {
    const lead = Number(hour);
    if (experimentalSnowLabel(model, param)) return 'Freezing profile required at both ends of each 6h period';
    if (param === 'snow_depth' && model === 'ecmwf') return '10:1 estimate from snow water equivalent';
    if (!Number.isFinite(lead)) return fallback;
    if (param === 'precip') {
      if (['ecmwf', 'gdps', 'aifs'].includes(model)) return `Run total · ${lead} h`;
      if (model === 'gfs') return `Precipitation over ${lead && (lead % 6 || 6)} h`;
      return 'Hourly precipitation';
    }
    if (model === 'eps') {
      if (param.startsWith('eps_snow_')) return '24h probability · 10:1 snow · 50 perturbed forecasts';
      if (param.startsWith('eps_precip_')) return '24h precipitation probability';
      const statistic = param.endsWith('_spread') ? 'Standard deviation' : 'Ensemble mean';
      return param.startsWith('temp_2m') ? `${statistic} · 50 perturbed forecasts` : statistic;
    }
    if (model === 'gfs' && param.startsWith('snow_10to1_')) return 'Estimated snow fraction · 10:1';
    if (model === 'gfs' && ['kuchera_6hr', 'kuchera_12hr'].includes(param)) {
      return 'Estimated snow fraction · Kuchera 2 m to 500 mb';
    }
    if (['ecmwf', 'aifs'].includes(model) && ['snow_10to1_6hr', 'snow_10to1_12hr'].includes(param)) {
      return `${model.toUpperCase()} snowfall water equivalent × 10`;
    }
    if (['kuchera_6hr', 'kuchera_12hr', 'snow10_12hr', 'precip_12h'].includes(param)) {
      const period = Math.min(lead, param === 'kuchera_6hr' ? 6 : 12);
      return [`${period} h`, fallback].filter(Boolean).join(' · ');
    }
    return fallback;
  }

  /** Mark the actual native cell, leaving the underlying shading visible. */
  function gridMarker(map, point) {
    if (!map || !Number.isFinite(point?.grid_lat) || !Number.isFinite(point?.grid_lon)) return null;
    return L.circleMarker([point.grid_lat, point.grid_lon], {
      radius: 6, weight: 2, color: '#fff', fillColor: '#091729', fillOpacity: 0.4,
      interactive: false, pane: 'markerPane',
    }).addTo(map);
  }

  /** Keep stations discoverable by name with one tab stop for the marker layer. */
  function stationMarker(marker, site, name, selected) {
    marker.on('add', function labelStation() {
      const icon = marker.getElement();
      icon.setAttribute('aria-label', [site, name].filter(Boolean).join(' – '));
      icon.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight Enter Space');
      icon.tabIndex = selected() === site ? 0 : -1;
      icon.addEventListener('keydown', function stationKey(event) {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          event.stopPropagation();
          marker.fire('click');
        } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
          event.preventDefault();
          event.stopPropagation();
          const stations = [...icon.parentElement.querySelectorAll('.radar-site-icon')];
          const delta = event.key === 'ArrowLeft' ? -1 : 1;
          const next = stations[(stations.indexOf(icon) + delta + stations.length) % stations.length];
          icon.tabIndex = -1;
          next.tabIndex = 0;
          next.focus();
        }
      });
    });
  }

  /** Fit the widest common view inside the curved HRRR/RRFS coverage. */
  function fitModelCoverage(maps) {
    const first = maps[0];
    const nw = first.project([49.35, -123.05], 0);
    const se = first.project([25.45, -71.65], 0);
    const center = first.unproject(nw.add(se).divideBy(2), 0);
    const span = se.subtract(nw);
    // Allow a pixel on each side for Leaflet rounding image positions.
    const zoom = Math.max(...maps.map(map => {
      const size = map.getSize().add([2, 2]);
      return map.getScaleZoom(Math.max(size.x / span.x, size.y / span.y), 0);
    }));
    for (const map of maps) {
      const snap = map.options.zoomSnap;
      map.options.zoomSnap = 0;
      try {
        map.setView(center, zoom, { animate: false, reset: true });
      } finally {
        map.options.zoomSnap = snap;
      }
    }
  }

  const frames = createFrameCache();

  window.ViewerUI = { fitModelCoverage, stationMarker, forecastMinutes, pausedForecastIndex, gridMarker, modelNote, modelPoint, experimentalSnowLabel, paintLegendBands, legendPosition, favorites, runStatus, satLegendKeys, frames, createFrameCache, modelOverlay, modelExtension, retryOriginal };
})();
