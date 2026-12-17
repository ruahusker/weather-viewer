'use strict';

/** Shared map controls. Keep saved places independent of time-limited runs and frames. */
(function installViewerTools() {
  const root = document.documentElement;
  if (root.dataset.ui !== 'v4' || new URLSearchParams(location.search).has('capture') || root.dataset.captureMode === '1') return;
  const mobile = !!document.querySelector('.v4-dock');
  const id = name => document.getElementById(name);
  const forecast = () => root.classList.contains('fc-on');
  const source = () => mobile ? S.tab : state.dataSource;
  const share = () => mobile ? buildMobileShareUrl() : buildShareableDesktopUrl();
  const savedKey = 'wx_saved_maps_v1';
  const read = (key, fallback) => {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  };
  const saved = read(savedKey, []);
  const entries = Array.isArray(saved) ? saved.filter(item => item && typeof item.name === 'string' && item.params) : [];
  const make = (tag, text, className) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (className) el.className = className;
    return el;
  };
  function action(label, handler, className = 'wx-action') {
    const button = make('button', label, className);
    button.type = 'button';
    button.addEventListener('click', handler);
    return button;
  }
  function dialog(title, className = '') {
    const panel = make('dialog', null, 'wx-dialog ' + className);
    panel.setAttribute('aria-label', title);
    const head = make('div', null, 'wx-row');
    const close = action('×', () => panel.close(), 'wx-close');
    close.setAttribute('aria-label', 'Close');
    head.append(make('h2', title), close);
    panel.append(head);
    document.body.append(panel);
    return panel;
  }
  const menu = dialog('Viewer tools');
  const tools = action('Tools', openTools);
  tools.id = 'wxTools';
  tools.setAttribute('aria-haspopup', 'dialog');
  if (mobile) document.querySelector('.top-bar').append(tools);
  else document.querySelector('.topbar-right').prepend(tools);
  root.classList.toggle('wx-simple', read('wx_simple', false) === true);
  const controls = mobile ? document.querySelector('.v4-dock') : id('mapLegend');
  function setFolded(folded) {
    controls.classList.toggle('wx-folded', folded);
    fold.setAttribute('aria-expanded', String(!folded));
    fold.textContent = mobile ? (folded ? 'Expand' : 'Compact') : (folded ? '+' : '−');
  }
  const fold = action(mobile ? 'Compact' : '−', function toggleLegend() {
    setFolded(!controls.classList.contains('wx-folded'));
  });
  fold.setAttribute('aria-label', mobile ? 'Toggle compact controls' : 'Toggle legend');
  fold.setAttribute('aria-expanded', 'true');
  controls.append(fold);
  if (mobile) {
    const landscape = matchMedia('(orientation: landscape) and (max-height: 500px)');
    setFolded(landscape.matches);
    landscape.addEventListener('change', event => setFolded(event.matches));
    new ResizeObserver(function sizeModelMap() {
      if (source() !== 'models' || !controls.offsetHeight) return;
      root.style.setProperty('--wx-mobile-dock', Math.max(0,controls.offsetHeight-18)+'px');
      leafletMap.invalidateSize(false);
    }).observe(controls);
    const key = make('div', null, 'wx-station-key');
    key.innerHTML = '<b>42°</b> Temp (top) · <strong>24°</strong> Dew point (bottom) · °F<br>Barbs show wind. Tap a station for details.';
    controls.prepend(key);
  } else {
    const dock = id('scrubberBar');
    new ResizeObserver(() => {
      controls.style.setProperty('--dock-clearance', (dock.offsetHeight + 19) + 'px');
    }).observe(dock);
    const focus = action('Focus', function toggleFocus() {
      const on = root.classList.toggle('wx-focus');
      focus.textContent = on ? 'Exit focus' : 'Focus';
      focus.setAttribute('aria-pressed', String(on));
      leafletMap.invalidateSize(false);
      if (source() === 'models' && !_modelViewTouched) applyModelDataView();
    });
    focus.id = 'wxFocus';
    focus.title = 'Hide or restore map panels';
    tools.after(focus);
    document.addEventListener('keydown', function exitFocus(e) {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]') && root.classList.contains('wx-focus')) focus.click();
    });
    const narrow = matchMedia('(max-width:1150px)');
    narrow.addEventListener('change', function adaptPanels(event) {
      if (event.matches && !state.homeSidePanelCollapsed && !state.homeLayerPanelCollapsed) {
        state.homeLayerPanelCollapsed = true;
        applyHomeLayerPanelState();
      } else if (!event.matches) {
        state.homeLayerPanelCollapsed = getStoredHomeLayerPanelCollapsed();
        applyHomeLayerPanelState();
      }
    });
  }

  /** Only restore supported weather selections on this origin. */
  function mapParams(locationOnly = false) {
    const params = new URLSearchParams();
    const current = share().searchParams;
    const fields = locationOnly ? ['view','site'] : ['view','site','tilt','product','model','param','satellite','sat_product','sat_region'];
    for (const key of fields) if (current.has(key)) params.set(key, current.get(key));
    const center = leafletMap.getCenter().wrap();
    params.set('lat', center.lat.toFixed(5));
    params.set('lon', center.lng.toFixed(5));
    params.set('z', leafletMap.getZoom().toFixed(2));
    return params;
  }

  function openTools() {
    while (menu.children.length > 1) menu.lastChild.remove();
    const message = make('p');
    message.setAttribute('role','status');
    function write(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); }
      catch { message.textContent = 'Browser storage unavailable. Changes last for this page only.'; }
    }
    const modes = make('div', null, 'wx-row');
    const description = make('p');
    function mode(simple) {
      root.classList.toggle('wx-simple', simple);
      [...modes.children].forEach((button,i) => button.setAttribute('aria-pressed', String(simple === (i===0))));
      description.textContent = simple ? 'Common products and a shorter forecast. Switch to Advanced for all fields and analysis.' : 'All products, model tools and forecast analysis.';
    }
    for (const label of ['Simple','Advanced']) modes.append(action(label, function setMode() {
      mode(label==='Simple');
      write('wx_simple', label==='Simple');
    }));
    mode(root.classList.contains('wx-simple'));
    menu.append(modes, description);
    if (mobile) {
      const shortcuts = make('div', null, 'wx-row');
      const radarLink = make('a','3D radar');
      radarLink.href = document.querySelector('.radar-map-link').href;
      shortcuts.append(radarLink);
      menu.append(shortcuts);
    }
    menu.append(make('h3','Places and saved views'));
    const cities = make('div', null, 'wx-row');
    for (const [name,lat,lon] of [['Lincoln',40.85,-96.76],['Omaha',41.30,-95.89]]) {
      cities.append(action(name, function centerCity() {
        // The desktop auto-fit timers must respect a location picked in Tools.
        if (!mobile && source()==='models') _modelViewTouched = true;
        leafletMap.setView([lat,lon],8);
        menu.close();
      }));
    }
    const list = make('div');
    function populate() {
      list.replaceChildren();
      entries.forEach((entry,i) => {
        const row = make('div', null, 'wx-row');
        const link = make('a', entry.name);
        const params = new URLSearchParams(entry.params);
        if (mobile && params.get('view')==='home') params.set('view','surface');
        if (entry.place && !forecast()) {
          const current = mapParams();
          for (const key of ['view','model','param','satellite','sat_product','sat_region','product','tilt']) {
            if (current.has(key)) params.set(key, current.get(key));
          }
          if (!params.has('site') && current.has('site')) params.set('site',current.get('site'));
        }
        link.href = '?' + params.toString();
        const remove = action('×', function removeSaved() {
          entries.splice(i,1);
          write(savedKey,entries);
          populate();
        }, 'wx-remove');
        remove.setAttribute('aria-label','Remove ' + entry.name);
        row.append(link,remove);
        list.append(row);
      });
    }
    menu.append(cities,list);
    populate();
    if (!forecast() && leafletMap) {
      const name = make('input');
      name.placeholder = 'Name this location or view';
      name.setAttribute('aria-label', name.placeholder);
      name.maxLength = 54;
      name.style.width = '100%';
      const buttons = make('div',null,'wx-row');
      for (const place of [true,false]) buttons.append(action(place?'Save place':'Save map view', function saveMap() {
        const params = mapParams(place);
        const center = leafletMap.getCenter();
        const label = name.value.trim() || (place ? params.get('site') || center.lat.toFixed(2)+', '+center.lng.toFixed(2) :
          ['model','param','site','product','sat_product'].map(k=>params.get(k)).filter(Boolean).join(' ') || source());
        entries.push({name:label, place, params:params.toString()});
        write(savedKey,entries);
        name.value = '';
        populate();
      }));
      menu.append(name,buttons,make('p','Places remember the map center, zoom and radar site. Views also keep your product and model, opening with fresh data.'));
    }
    menu.append(make('p','Saved on this browser.'),message);
    menu.showModal();
  }

  /** At regional scale use collision-checked city labels instead of country names
   * baked into the raster tiles. Keep the detailed tiles for street-level zoom. */
  function regionalLabels(map, comparison = false) {
    const points = [
      ['Lincoln',40.81,-96.70], ['Omaha',41.26,-95.93], ['Kansas City',39.10,-94.58],
      ['Des Moines',41.59,-93.62], ['Sioux Falls',43.55,-96.73], ['Oklahoma City',35.47,-97.52],
      ['Wichita',37.69,-97.34], ['North Platte',41.14,-100.76],
      ...(comparison ? [['St. Louis',38.63,-90.20], ['Springfield',37.21,-93.29],
        ['Dodge City',37.75,-100.02], ['Grand Island',40.93,-98.34], ['Cedar Rapids',41.98,-91.67]] : []),
      ...(mobile ? MOBILE_SATELLITE_REFERENCE_CITIES : MODEL_REFERENCE_CITIES)
    ];
    const group = L.layerGroup().addTo(map);
    const pane = map.getPane('labelsPane');
    function refresh() {
      group.clearLayers();
      const zoom = map.getZoom();
      const visible = [];
      if ((comparison || source()==='models') && zoom >= 3.5 && zoom < 6.5) {
        const bounds = map.getBounds().pad(.08);
        const compact = comparison && map.getSize().x < 300;
        for (const [city,lat,lon] of points) {
          const name = compact && city === 'Kansas City' ? 'KC' : city;
          const position = L.latLng(lat,lon);
          if (!bounds.contains(position)) continue;
          const point = map.latLngToContainerPoint(position);
          const left = name==='Lincoln';
          const width = 15+name.length*(compact ? 6 : 7);
          const x = left ? point.x-width : point.x;
          const y = point.y;
          if (comparison && (x < 0 || x+width > map.getSize().x || y < 44)) continue;
          if (visible.some(p=>Math.abs(y-p.y)<(comparison ? 18 : 26) && x<p.x+p.width+4 && p.x<x+width+4)) continue;
          visible.push({x,y,width});
          L.marker(position,{
            interactive:false, keyboard:false, pane:'labelsPane',
            icon:L.divIcon({className:left?'wx-city wx-left':'wx-city',html:name,iconSize:[width,18],iconAnchor:[left?width-3:3,9]})
          }).addTo(group);
        }
      }
      pane.classList.toggle('wx-city-labels',visible.length>0 || (comparison && zoom < 3.5));
    }
    map.on('moveend',refresh);
    if (!comparison) document.addEventListener('click',function onSource(event) {
      if (event.target.closest('.source-tab,.tab')) refresh();
    });
    refresh();
  }
  document.addEventListener('DOMContentLoaded', function addMapLabels() {
    regionalLabels(leafletMap);
  });

  const compareHour = 3600000;
  const commonLabels = {
    temp_2m:'Temperature (°F)', precip:'Rain / precipitation (in)', precip_12h:'12-hour precipitation (in)',
    kuchera_6hr:'6h Kuchera snowfall (in)', kuchera_12hr:'12h Kuchera snowfall (in)',
    snow_10to1_6hr:'6h snowfall 10:1 (in)', snow_10to1_12hr:'12h snowfall 10:1 (in)',
    snow10_12hr:'12h all-snow scenario · 10:1 (in)', snow_depth:'Snow depth (in)',
    mslp:'Sea-level pressure (mb)', reflectivity:'Reflectivity (dBZ)',
    precip_type:'Precipitation type', dewpoint_2m:'Dew point (°F)',
  };

  /** Join the actual rendered hours, retaining each model's local lead time. */
  function matchFrames(runs, lists, minimum = 0) {
    const start = Date.parse(runs[0].init_time);
    const offsets = runs.map(run => (start - Date.parse(run.init_time)) / compareHour);
    const available = lists.map(list => new Set(list));
    const frames = [];
    for (const f of available[0]) {
      if (!Number.isInteger(f)) continue;
      const hours = offsets.map(offset => f + offset);
      if (hours.every((h,i) => h >= minimum && available[i].has(h))) {
        frames.push({time:start + f * compareHour, hours});
      }
    }
    return frames.sort((a,b) => a.time - b.time);
  }

  /** Rank retained cycles before requesting their much larger image manifests.
   * Prune incompatible branches as soon as they have no overlapping UTC hours. */
  function comparisonRuns(lists, now) {
    const candidates = [];
    function visit(runs, times) {
      if (runs.length === lists.length) {
        const starts = runs.map(run => Date.parse(run.init_time));
        const horizon = Math.max(...times) - now;
        candidates.push({runs, horizon, oldest:Math.min(...starts), same:new Set(starts).size === 1,
          coverage:horizon >= 12 * compareHour ? 2 : horizon >= 0 ? 1 : 0});
        return;
      }
      for (const run of lists[runs.length]) {
        const start = Date.parse(run.init_time);
        if (!/^\d{10}$/.test(run.run_id) || !Number.isFinite(start) ||
            (runs.length && run.palette_version !== runs[0].palette_version)) continue;
        const shared = new Set();
        for (const hour of run.completed_fxx || []) {
          const time = start + hour * compareHour;
          if (!times || times.has(time)) shared.add(time);
        }
        if (shared.size) visit([...runs,run],shared);
      }
    }
    visit([],null);
    return candidates.sort((a,b) => b.coverage-a.coverage || b.same-a.same ||
      b.oldest-a.oldest || b.horizon-a.horizon).map(item => item.runs);
  }

  /** Require full accumulation windows, modern Kuchera renders and a single palette. */
  function sharedProducts(runs, data, scales) {
    const fields = new Map();
    const keys = new Set([...Object.keys(commonLabels), ...Object.keys(data[0].images).sort()]);
    for (const key of keys) {
      if (!(commonLabels[key] || scales[key]?.label) || !data.every(d => d.images[key]?.length)) continue;
      if (key.startsWith('kuchera_') && data.some(d => d.vectors._legacy_snow)) continue;
      const versions = data.map((d,i) => d.vectors._palette_versions?.[key] ?? runs[i].palette_version);
      if (new Set(versions).size > 1) continue;
      const minimum = key === 'precip' ? 1 : Number(key.match(/_(\d+)hr?(?:_|$)/)?.[1] || 0);
      const frames = matchFrames(runs, data.map(d => d.images[key]), minimum);
      if (frames.length) fields.set(key, {frames, palette:versions[0]});
    }
    return fields;
  }

  /** The rendered precipitation is hourly for the regional models, a
   * resetting six-hour bucket for GFS and a run total for ECMWF and GDPS. */
  function rainWindow(model,hour) {
    if (model==='gfs') return hour%6 || 6;
    if (['ecmwf','gdps','aifs'].includes(model)) return hour;
    return 1;
  }

  /** Use equal-width bins for discrete palettes and label their real thresholds. */
  function comparisonScale(scale,legend,ticks) {
    if (scale.contour_only) {
      ticks.textContent = scale.annotation || scale.label;
      return;
    }
    const discrete = scale.discrete && scale.colors?.length && scale.bounds?.length;
    const colors = discrete ? scale.colors.map((color,i,all)=>
      color+' '+i*100/all.length+'% '+(i+1)*100/all.length+'%') :
      scale.stops.map(s=>s.color+' '+s.pos*100+'%');
    legend.style.background = 'linear-gradient(to right,'+colors.join(',')+')';
    legend.hidden = false;
    function tick(value,position) {
      const label = make('span',String(value));
      label.style.left = position*100+'%';
      label.style.transform = 'translateX(-'+(position===0?0:position===1?100:50)+'%)';
      ticks.append(label);
    }
    if (scale.tick_labels?.length && scale.tick_vals?.length) {
      scale.tick_labels.forEach((label,i)=>tick(label,window.ViewerUI.legendPosition(scale,scale.tick_vals[i])));
    } else if (discrete) {
      const n = scale.colors.length;
      const last = Math.min(n,scale.bounds.length-1);
      for (let i=0;i<=last;i++) {
        if (i===0 || i===last || (i%Math.ceil(last/6)===0 && last-i>=Math.ceil(last/10))) {
          tick(scale.bounds[i],i/n);
        }
      }
    } else {
      for (let i=0;i<=4;i++) tick(Number((scale.vmin+(scale.vmax-scale.vmin)*i/4).toFixed(2)),i/4);
    }
  }

  /** Keep one independent Leaflet map per panel. The single viewer stays intact. */
  function comparisonMaps(grid) {
    const panels = [];
    // Use the four-state extent as the baseline for the closer Midwest view.
    const midwest = L.latLngBounds([35.9,-104.2],[43.6,-88.9]);
    let syncing = false, region = 'us', outlines;
    const resize = new ResizeObserver(layout);

    function syncView({target,type}) {
      if (syncing || !panels.length) return;
      syncing = true;
      region = null;
      try {
        const center = target.getCenter();
        const zoom = target.getZoom();
        for (const {map} of panels) {
          if (map === target || (map.getZoom() === zoom && map.getCenter().equals(center))) continue;
          // Leaflet rounds animated pan offsets to whole pixels. Reset any
          // residual offset once at rest, especially for odd-width panels.
          map.setView(center,zoom,{animate:false,reset:type === 'moveend'});
        }
      } finally { syncing = false; }
    }

    function layout() {
      if (!panels.length || !grid.clientWidth) return;
      syncing = true;
      try {
        const first = panels[0].map;
        let center = first.getCenter();
        let zoom = first.getZoom();
        for (const {map} of panels) map.invalidateSize(false);
        if (region === 'us') return ViewerUI.fitModelCoverage(panels.map(panel => panel.map));
        if (region === midwest) {
          const padding = mobile ? [10,32] : [18,48];
          zoom = Math.min(...panels.map(({map}) => map.getBoundsZoom(region,false,padding)));
          zoom += 2 * first.options.zoomDelta;
          center = region.getCenter();
        }
        for (const {map} of panels) map.setView(center,zoom,{animate:false,reset:true});
      } finally { syncing = false; }
    }

    function addPanel() {
      const box = make('div',null,'wx-panel');
      const canvas = make('div',null,'wx-panel-map');
      const label = make('div',null,'wx-panel-title');
      box.append(canvas,label);
      grid.append(box);
      const map = L.map(canvas,{zoomSnap:.25,zoomDelta:.5,zoomAnimation:false,zoomControl:false,
        attributionControl:false,trackResize:false,maxZoom:10});
      if (!panels.length) ViewerUI.fitModelCoverage([map]);
      else map.setView(panels[0].map.getCenter(),panels[0].map.getZoom());
      const base = mobile ? baseTile : baseTileLayer;
      const labels = mobile ? labelsTile : labelTileLayer;
      for (const [layer,pane] of [[base,'tilePane'],[labels,'labelsPane']]) {
        if (pane === 'labelsPane') Object.assign(map.createPane(pane).style,{zIndex:450,pointerEvents:'none'});
        if (layer) L.tileLayer(layer._url,{subdomains:'abcd',pane,maxZoom:19}).addTo(map);
      }
      regionalLabels(map,true);
      Object.assign(map.createPane('comparisonBoundaries').style,{zIndex:440,pointerEvents:'none'});
      outlines ||= fetch('/static/boundaries_states.json').then(response => response.json())
        .catch(() => null);
      outlines.then(data => {
        if (!box.isConnected || !data) return;
        for (const [color,weight,opacity] of [['#fff',2,.4],['#061421',1,.8]]) {
          L.geoJSON(data,{pane:'comparisonBoundaries',interactive:false,
            style:{color,weight,opacity,fill:false}}).addTo(map);
        }
      });
      map.on('move moveend',syncView);
      panels.push({box,map,label});
      resize.observe(canvas);
    }

    function clear() {
      for (const panel of panels) {
        panel.layer?.remove();
        panel.layer = null;
        panel.label.replaceChildren(panel.label.firstChild);
      }
    }

    function setModels(models) {
      clear();
      grid.dataset.count = models.length;
      if (!panels.length) region = 'us';
      while (panels.length > models.length) {
        const {map,box} = panels.pop();
        resize.unobserve(map.getContainer());
        map.off('move moveend',syncView);
        map.remove();
        box.remove();
      }
      while (panels.length < models.length) addPanel();
      panels.forEach(({label,map},i) => {
        label.replaceChildren(make('strong',models[i].toUpperCase()));
        map.getContainer().setAttribute('aria-label',models[i].toUpperCase()+' forecast map');
      });
      layout();
    }

    /** Commit all decoded frames in one turn, so a slow panel never lags behind. */
    function show(sources,details,manifests) {
      panels.forEach((panel,i) => {
        const src = sources[i];
        const pressure = typeof src === 'string';
        if (panel.layer && !!panel.layer.isPressureContours === pressure) {
          panel.layer.setUrl(src);
        } else {
          panel.layer?.remove();
          const b = manifests[i].bounds;
          const layer = pressure ? PressureContours.layer(src) :
            ViewerUI.modelOverlay(src,[[b.south,b.west],[b.north,b.east]],{opacity:.94});
          panel.layer = layer.addTo(panel.map);
        }
        if (!panel.label.lastElementChild.matches('span')) panel.label.append(make('span'));
        panel.label.lastElementChild.textContent = details[i];
      });
    }
    return {
      setModels,clear,show,
      fitMidwest() { region = midwest; layout(); },
      fitUS() { region = 'us'; layout(); },
      zoom(delta) { panels[0]?.map.zoomIn(delta); },
    };
  }

  /** Resolve the exact asset once per panel and valid time, before prefetching. */
  function comparisonUrl(model,run,field,hour,data) {
    const path = '/rendered/'+model+'/'+run.run_id+'/'+field+'/f'+String(hour).padStart(2,'0');
    const vector = data.vectors[field]?.includes(hour);
    if (vector && (field === 'mslp' || field === 'psfc')) return path+'.contours.json';
    const original = vector ? 'wind.svg' : 'png';
    return path+'.'+ViewerUI.modelExtension(original,data.vectors,field,hour);
  }

  /** Reuse the single viewer's encoded downloads. Keep the four panels for
   * each timestamp together during download, decoding, eviction and display. */
  function comparisonTimeline(groups, progress, paint, failed) {
    const cache = ViewerUI.createFrameCache(updateProgress);
    const ready = new Map();
    const warmed = new Set();
    const raster = groups[0].every(url => /\.(?:png|webp)$/.test(url));
    const controller = new AbortController();
    const {signal} = controller;
    let target = -1, shown = -1, direction = 1, foreground, background;
    let capacity = 3;
    const downloaded = index => groups[index].every(cache.has);

    function updateProgress(has, retrying) {
      if (signal.aborted) return;
      progress(groups.filter(group => group.every(has)).length,groups.length,retrying);
      warm();
    }

    async function prepare(url) {
      const src = await cache.load(url);
      signal.throwIfAborted();
      if (PressureContours.isUrl(url)) {
        await PressureContours.load(src);
        return src;
      }
      const image = new Image();
      image.alt = '';
      image.decoding = 'async';
      image.src = src;
      try { await image.decode(); }
      catch (error) {
        if (signal.aborted || !ViewerUI.retryOriginal(image)) throw error;
        await image.decode();
      }
      return image;
    }

    /** Keep the nearest frames, breaking ties in the direction of travel. */
    function nearby(limit) {
      const order = [target];
      for (let step=1;step<groups.length && order.length<limit;step++) {
        for (const index of [target+direction*step,target-direction*step]) {
          if (groups[index] && order.length < limit) order.push(index);
        }
      }
      return order;
    }

    function warm() {
      if (signal.aborted || target < 0 || document.hidden || foreground != null || background != null) return;
      const order = nearby(capacity);
      for (const index of ready.keys()) if (!order.includes(index)) ready.delete(index);
      for (const index of order) {
        if (index !== target && !ready.has(index) && downloaded(index)) {
          start(index,true);
          return;
        }
      }
      // Give the browser a head start on the first sweep, without retaining
      // additional full-resolution images or decoding a long global run.
      if (raster) {
        for (const index of nearby(mobile ? 8 : 20)) {
          if (index !== target && !warmed.has(index) && downloaded(index)) {
            start(index,true);
            return;
          }
        }
      }
    }

    /** A drag may outrun decoding. Let one decode finish, skip superseded
     * requests, and allow any ready timestamp to paint immediately. */
    function display(index) {
      shown = index;
      paint(index,ready.get(index),index === target);
    }

    function start(index, speculative) {
      warmed.add(index);
      if (speculative) background = index;
      else foreground = index;
      Promise.all(groups[index].map(prepare)).then(items => {
        if (signal.aborted) return;
        // Estimate full-resolution RGBA storage across the entire grid.
        const bytes = items.reduce((sum,item) =>
          sum + (typeof item === 'string' ? 0 : item.naturalWidth*item.naturalHeight*4),0);
        const budget = (mobile ? 80 : 192)*1024*1024;
        capacity = bytes ? Math.max(3,Math.min(12,Math.floor(budget/bytes))) : 3;
        ready.set(index,items);
        if (index === target || (!speculative && shown >= 0 && (index-shown)*(target-index)>0)) {
          display(index);
        }
      }).catch(() => {
        if (signal.aborted) return;
        // A failed speculative decode must not start an endless warm loop.
        ready.set(index,null);
        if (target === index) failed();
      }).finally(() => {
        if (signal.aborted) return;
        if (speculative) background = null;
        else foreground = null;
        pump();
      });
    }

    function pump() {
      if (signal.aborted || target < 0) return;
      if (!ready.has(target) && foreground == null && target !== background) start(target,false);
      else warm();
    }

    function seek(index) {
      if (target < 0) {
        cache.plan(groups.flat(),index*groups[0].length,null,null,'models');
      } else if (index !== target) direction = Math.sign(index-target);
      target = index;
      if (ready.get(index)) display(index);
      else ready.delete(index);
      pump();
    }

    return {
      seek,
      resume() { cache.pump(); warm(); },
      clear() {
        controller.abort();
        cache.clear();
        ready.clear();
      },
    };
  }

  /** The same selection and transport drive the sidebar and the phone sheet. */
  function installComparison() {
    const picker = make('section',null,'wx-picker');
    const heading = make('div',null,'wx-picker-head');
    const clear = action('Clear',clearModels,'wx-clear');
    const slots = make('div',null,'wx-slots');
    const hint = make('p',mobile ? 'Tap + to add up to four models.' : 'Drag models here or select + to add.');
    heading.append(make('strong','Model comparison'),clear);
    const productRow = make('label',null,'wx-field');
    const product = make('select');
    product.setAttribute('aria-label','Comparison parameter');
    productRow.append(make('span','Shared parameter'),product);
    picker.append(heading,slots,hint,productRow);

    const workspace = make('section',null,'wx-workspace');
    workspace.setAttribute('aria-label','Model comparison');
    workspace.hidden = true;
    id('map').after(workspace);
    const grid = make('div',null,'wx-grid');
    const maps = comparisonMaps(grid);
    const fourth = make('div',null,'wx-panel wx-empty-panel');
    const dock = make('div',null,'wx-transport');
    const scaleBox = make('div',null,'wx-shared-scale');
    const legend = make('div',null,'wx-scale-strip');
    const ticks = make('div',null,'wx-scale-ticks');
    scaleBox.append(legend,ticks);
    const status = make('output');
    const when = make('time');
    const count = make('span',null,'wx-position');
    const downloads = make('span',null,'wx-downloads');
    const previous = action('‹',function back() { seek(-1); });
    const next = action('›',function forward() { seek(1); });
    const play = action('▶',togglePlayback);
    const range = make('input');
    range.type = 'range';
    range.min = 0;
    range.setAttribute('aria-label','Comparison valid time');
    previous.setAttribute('aria-label','Previous valid time');
    next.setAttribute('aria-label','Next valid time');
    const controls = make('div',null,'wx-steps');
    controls.append(previous,play,next,range,count);
    const info = make('div',null,'wx-when');
    const retry = action('Retry',function retryForecast() { cache.clear(); refresh(); });
    info.append(when,downloads,status,retry);
    dock.append(info,controls,scaleBox);
    const bar = make('div',null,'wx-view-controls');
    const zoomOut = action('−',function zoomOut() { maps.zoom(-.5); });
    const zoomIn = action('+',function zoomIn() { maps.zoom(.5); });
    zoomOut.setAttribute('aria-label','Zoom out all maps');
    zoomIn.setAttribute('aria-label','Zoom in all maps');
    const credits = make('small');
    credits.innerHTML = (mobile ? baseTile : baseTileLayer)?.options.attribution || '';
    bar.append(zoomOut,zoomIn,action('Midwest',maps.fitMidwest),action('Fit U.S.',maps.fitUS));
    info.append(credits);
    workspace.append(grid,dock);
    if (mobile) {
      const top = document.querySelector('.top-bar');
      bar.prepend(action('Edit models',openSheet));
      bar.append(action('Clear',clearModels));
      top.append(bar);
      heading.append(action('Done',closeSheet,'wx-clear'));
    } else {
      picker.append(bar);
    }

    let models = [], runs, manifests, fields, frames = [], selected, preferred;
    let playing = false, timer, pending, loadingTimer, timeline, request = 0, dragging;
    const cache = new Map();
    const dateFormat = new Intl.DateTimeFormat('en-US',{
      weekday:'short',month:'short',day:'numeric',hour:'numeric',timeZoneName:'short'
    });

    function updateSlots() {
      const active = models.length > 0;
      clear.hidden = productRow.hidden = !active;
      hint.hidden = active;
      slots.replaceChildren();
      const chips = picker.previousElementSibling?.querySelectorAll('button[data-model]') || [];
      for (const chip of chips) {
        const included = models.includes(chip.dataset.model);
        chip.classList.toggle('wx-included',included);
        chip.draggable = !included && models.length < 4;
        chip.disabled = included || models.length === 4;
      }
      function modelMenu(label,placeholder) {
        const add = make('select');
        add.setAttribute('aria-label',label);
        const prompt = new Option(placeholder,'',true,true);
        prompt.disabled = true;
        add.add(prompt);
        for (const {dataset:{model:value}} of chips) {
          if (!models.includes(value)) add.add(new Option(value.toUpperCase(),value));
        }
        add.addEventListener('change',function chooseModel() { addModel(add.value); });
        return add;
      }
      if (models.length === 3) {
        fourth.replaceChildren(modelMenu('Add fourth model','+ Add model'));
        grid.append(fourth);
      } else fourth.remove();
      for (let i=0;i<4;i++) {
        const model = models[i];
        if (model) {
          const remove = action(model.toUpperCase()+' ×',function removeModel() {
            applyModels(models.filter(value => value !== model));
          },'wx-member');
          remove.setAttribute('aria-label','Remove '+model.toUpperCase());
          slots.append(remove);
        } else {
          slots.append(modelMenu('Add model to slot '+(i+1),'+'));
        }
      }
    }

    function mountPicker(row) {
      row.after(picker);
      for (const chip of row.querySelectorAll('button[data-model]')) {
        chip.addEventListener('dragstart',function dragModel(event) {
          dragging = chip.dataset.model;
          event.dataTransfer.setData('text/plain',dragging);
          event.dataTransfer.effectAllowed = 'copy';
          picker.classList.add('wx-dragging');
          fourth.classList.add('wx-dragging');
        });
        chip.addEventListener('dragend',endDrag);
        chip.addEventListener('click',function addFromChip(event) {
          if (!models.length) return;
          event.stopImmediatePropagation();
          addModel(chip.dataset.model);
        },true);
      }
      updateSlots();
    }
    function endDrag() {
      dragging = null;
      picker.classList.remove('wx-dragging');
      fourth.classList.remove('wx-dragging');
    }
    function allowModel(event) {
      if (!dragging) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = 'copy';
    }
    function dropModel(event) {
      if (!dragging) return;
      event.preventDefault();
      addModel(dragging);
      endDrag();
    }
    for (const zone of [picker,fourth]) {
      zone.addEventListener('dragover',allowModel);
      zone.addEventListener('drop',dropModel);
    }
    function addModel(model) {
      if (!model || models.includes(model) || models.length === 4) return;
      applyModels([...models,model]);
    }
    function clearModels() { applyModels([]); }

    if (mobile) {
      // The phone rebuilds its sheet every time it opens.
      const sheet = id('sheetContent');
      new MutationObserver(function attachToSheet() {
        const chips = sheet.querySelector('.sheet-chips:has([data-model])');
        if (chips && !sheet.contains(picker)) mountPicker(chips);
      }).observe(sheet,{childList:true});
      new MutationObserver(function moveParameter() {
        if (id('bottomSheet').classList.contains('visible')) picker.append(productRow);
        else dock.prepend(productRow);
      }).observe(id('bottomSheet'),{attributes:true,attributeFilter:['class']});
    } else {
      mountPicker(document.querySelector('#modelSidebar .v4-chip-grid'));
    }

    function applyModels(values) {
      if (!models.length && values.length) {
        pause();
        const current = share().searchParams;
        selected = current.get('param') || 'temp_2m';
        const run = current.get('run');
        preferred = /^\d{10}$/.test(run) && current.has('fxx') ?
          Date.UTC(+run.slice(0,4),+run.slice(4,6)-1,+run.slice(6,8),+run.slice(8)) +
          ViewerUI.forecastMinutes(current.get('fxx'))*60000 : Date.now();
      }
      models = values;
      const active = models.length > 0;
      root.classList.toggle('wx-comparing',active);
      workspace.hidden = !active;
      fourth.remove();
      maps.setModels(models);
      updateSlots();
      refresh();
    }

    function leaveModels() {
      if (models.length && (forecast() || source() !== 'models')) {
        if (mobile) closeSheet();
        clearModels();
      }
    }
    document.addEventListener('wx:forecast-visibility',leaveModels);
    new MutationObserver(leaveModels).observe(mobile ? root : id('modelSidebar'),{
      attributes:true,attributeFilter:[mobile ? 'data-wx-source' : 'class']
    });

    /** Cache manifests within a comparison, with a short lifetime for active runs. */
    function get(path) {
      const entry = cache.get(path);
      if (entry?.expires > Date.now()) return entry.promise;
      const promise = fetch('/api/'+path).then(response => {
        if (!response.ok) throw new Error('Forecast unavailable');
        return response.json();
      }).catch(error => {
        if (cache.get(path)?.promise === promise) cache.delete(path);
        throw error;
      });
      cache.set(path,{promise,expires:Date.now()+30000});
      return promise;
    }

    async function manifest(run,model) {
      const path = model+'/'+run.run_id;
      const [images,vectors,bounds] = await Promise.all([
        get('available/'+path),get('available/'+path+'/vectors?lossless=1'),get('bounds/'+path)
      ]);
      return {images,vectors,bounds};
    }

    function resetFrames() {
      grid.removeAttribute('aria-busy');
      stop();
      clearTimeout(loadingTimer);
      timeline?.clear();
      timeline = null;
      pending = false;
      downloads.textContent = downloads.title = '';
      downloads.removeAttribute('aria-label');
      frames = [];
      maps.clear();
      when.removeAttribute('datetime');
      when.textContent = count.textContent = '';
      range.removeAttribute('aria-valuetext');
      legend.hidden = retry.hidden = true;
      ticks.replaceChildren();
      range.max = range.value = 0;
      previous.disabled = next.disabled = play.disabled = range.disabled = true;
    }

    async function refresh() {
      const seq = ++request;
      resetFrames();
      product.disabled = true;
      product.replaceChildren();
      if (!models.length) {
        cache.clear();
        runs = manifests = fields = null;
        return;
      }
      const current = models;
      status.textContent = 'Finding shared forecast times…';
      try {
        const [scales,...lists] = await Promise.all([get('colorscales'),...current.map(m => get('runs?model='+m))]);
        if (seq !== request) return;
        const candidates = comparisonRuns(lists,Date.now());
        for (const candidate of candidates) {
          const data = await Promise.all(candidate.map((run,i) => manifest(run,current[i])));
          if (seq !== request) return;
          const shared = sharedProducts(candidate,data,scales);
          if (!shared.size) continue;
          runs = candidate;
          manifests = data;
          fields = shared;
          const groups = new Map();
          for (const key of shared.keys()) {
            const group = commonLabels[key] ? 'Popular fields' : /_\d+mb$/.test(key) ? 'Upper air' : 'Other fields';
            if (!groups.has(group)) {
              const section = make('optgroup');
              section.label = group;
              groups.set(group,section);
              product.append(section);
            }
            const label = commonLabels[key] || scales[key].label;
            const experimental = current.some(m => ViewerUI.experimentalSnowLabel(m,key));
            groups.get(group).append(new Option(experimental ? label+' · AIGFS experimental' : label,key));
          }
          if (fields.has(selected)) product.value = selected;
          product.disabled = false;
          changeProduct();
          return;
        }
        status.textContent = 'No shared forecasts. Remove a model or try again later.';
        retry.hidden = false;
      } catch {
        if (seq !== request) return;
        status.textContent = 'Could not load forecast data.';
        retry.hidden = false;
      }
    }

    async function changeProduct() {
      const seq = ++request;
      resetFrames();
      selected = product.value;
      const field = fields.get(selected);
      status.textContent = 'Loading parameter…';
      try {
        const scale = await get('legend/'+selected+'?palette_version='+(field.palette || 1));
        if (seq !== request) return;
        comparisonScale(scale,legend,ticks);
        frames = field.frames;
        const groups = frames.map(frame => models.map((model,i) =>
          comparisonUrl(model,runs[i],selected,frame.hours[i],manifests[i])));
        timeline = comparisonTimeline(groups,downloadProgress,paint,frameFailed);
        range.max = frames.length-1;
        play.disabled = range.disabled = frames.length < 2;
        const index = frames.findIndex(frame => frame.time >= preferred);
        draw(index < 0 ? frames.length-1 : index);
      } catch {
        if (seq !== request) return;
        status.textContent = 'Could not load the color scale.';
        retry.hidden = false;
      }
    }

    function schedule() {
      clearTimeout(timer);
      if (playing && !pending) {
        timer = setTimeout(function advance() {
          draw((Number(range.value)+1) % frames.length);
        },450);
      }
    }
    function stop() {
      playing = false;
      clearTimeout(timer);
      play.textContent = '▶';
      play.setAttribute('aria-label','Play comparison');
    }
    function togglePlayback() {
      if (playing) return stop();
      playing = true;
      play.textContent = 'Ⅱ';
      play.setAttribute('aria-label','Pause comparison');
      schedule();
    }
    function seek(step) {
      if (playing) stop();
      draw(Number(range.value)+step);
    }

    function downloadProgress(loaded,total,retrying) {
      const icon = loaded === total ? '✓' : retrying ? '↻' : '↓';
      const label = icon+' '+loaded+'/'+total;
      downloads.textContent = label+(mobile ? '' : ' downloaded');
      downloads.title = loaded+' of '+total+' shared times downloaded'+(retrying ? ' · Retrying' : '');
      downloads.setAttribute('aria-label',downloads.title);
      downloads.classList.toggle('loading',loaded !== total);
    }

    function draw(index) {
      if (!frames[index]) return;
      preferred = frames[index].time;
      range.value = index;
      range.setAttribute('aria-valuetext',dateFormat.format(preferred));
      previous.disabled = index === 0;
      next.disabled = index === frames.length-1;
      retry.hidden = true;
      if (!pending) {
        pending = true;
        grid.setAttribute('aria-busy','true');
        loadingTimer = setTimeout(function showWait() { status.textContent = 'Loading…'; },180);
      }
      timeline.seek(index);
    }

    function finishDraw() {
      clearTimeout(loadingTimer);
      grid.setAttribute('aria-busy','false');
      pending = false;
      schedule();
    }

    function paint(index,sources,current) {
      const frame = frames[index];
      const periods = models.map((model,i) => rainWindow(model,frame.hours[i]));
      const details = runs.map(({run_id:run},i) => {
        const suffix = ViewerUI.experimentalSnowLabel(models[i],selected) ? ' · Experimental' :
          selected === 'precip' ? ' · '+periods[i]+'h' : '';
        return run.slice(4,6)+'/'+run.slice(6,8)+' '+run.slice(8)+'Z · F'+String(frame.hours[i]).padStart(2,'0')+suffix;
      });
      maps.show(sources,details,manifests);
      when.dateTime = new Date(frame.time).toISOString();
      when.textContent = dateFormat.format(frame.time);
      count.textContent = (index+1)+' / '+frames.length;
      status.textContent = selected === 'precip' && new Set(periods).size > 1 ? 'Periods differ' : '';
      if (current) finishDraw();
    }

    function frameFailed() {
      stop();
      finishDraw();
      status.textContent = 'Frame unavailable. Try another time.';
      retry.hidden = false;
    }

    product.addEventListener('change',changeProduct);
    range.addEventListener('input',function scrub() { seek(0); });
    document.addEventListener('keydown',function comparisonKeys(event) {
      if (!models.length || event.altKey || event.ctrlKey || event.metaKey ||
          event.target.closest('button,input,select,textarea,dialog')) return;
      const target = {' ':play,ArrowLeft:previous,ArrowRight:next,'[':previous,']':next}[event.key];
      if (!target && !['Home','End','/'].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      if (target) target.click();
      else if (event.key === '/') product.focus();
      else {
        stop();
        draw(event.key === 'Home' ? 0 : frames.length-1);
      }
    },true);
    document.addEventListener('visibilitychange',function pauseHidden() {
      if (document.hidden && playing) stop();
      if (!document.hidden) timeline?.resume();
    });
  }
  document.addEventListener('DOMContentLoaded',installComparison);
})();
