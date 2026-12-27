'use strict';

/** Flag old model initialization times without confusing them with valid time. */
function modelRunIsOld(runId, model, now = Date.now()) {
  if (!/^\d{10}$/.test(runId || '')) return false;
  const init = Date.UTC(+runId.slice(0, 4), +runId.slice(4, 6) - 1, +runId.slice(6, 8), +runId.slice(8, 10));
  const limitHours = ['hrrr', 'rap', 'rtma'].includes(model) ? 6 : 24;
  return now - init > limitHours * 3600000;
}


/** Prefer recent complete runs, then fresh partial data, before old archives. */
function prioritizeModelRuns(runs, model) {
  return [...runs.filter((run) => run.is_complete && !modelRunIsOld(run.run_id, model)),
    ...runs.filter((run) => !run.is_complete && !modelRunIsOld(run.run_id, model)),
    ...runs.filter((run) => modelRunIsOld(run.run_id, model))];
}



/* ═══════════════════════════════════════════════════════════════
   WX Viewer — Mobile PWA
   ═══════════════════════════════════════════════════════════════ */

const BASE = (() => {
  const p = window.location.pathname || '';
  if (p.startsWith('/wx/')) return '/wx';
  return '';
})();
const MODEL_IMAGE_VERSION = '20261216-global1';
const URL_PARAMS = new URLSearchParams(window.location.search || '');
const MOBILE_VIEWS = new Set(['radar', 'surface', 'models', 'satellite']);
const MOBILE_MODELS = new Set(['aifs', 'aigfs', 'eps', 'ecmwf', 'gdps', 'gefs', 'gfs', 'hrrr', 'nbm', 'rap', 'refs', 'rrfs', 'rtma']);
const MOBILE_SATELLITES = new Set(['goes18', 'goes19']);
const MOBILE_SHARE_QUERY_KEYS = [
  'view', 'source', 'model', 'run', 'param', 'fxx', 'satellite', 'sat_product',
  'sat_region', 'site', 'product', 'tilt', 'frame', 'lat', 'lon', 'z',
];

function getMobileSharedConfig() {
  const cleanId = (value) => (/^[a-z0-9_]+$/i.test(value || '') ? value : null);
  const rawView = URL_PARAMS.get('view');
  const view = (MOBILE_VIEWS.has(rawView) ? rawView : URL_PARAMS.get('source') || '').toLowerCase();
  const site = (URL_PARAMS.get('site') || '').toUpperCase();
  const product = (URL_PARAMS.get('product') || '').toUpperCase();
  const lat = Number.parseFloat(URL_PARAMS.get('lat') || '');
  const lon = Number.parseFloat(URL_PARAMS.get('lon') || '');
  const zoom = Number.parseFloat(URL_PARAMS.get('z') || '');
  return {
    view: MOBILE_VIEWS.has(view) ? view : 'radar',
    model: MOBILE_MODELS.has(URL_PARAMS.get('model') || '') ? URL_PARAMS.get('model') : null,
    runId: /^\d{10}$/.test(URL_PARAMS.get('run') || '') ? URL_PARAMS.get('run') : null,
    param: cleanId(URL_PARAMS.get('param')),
    fxx: URL_PARAMS.has('fxx') ? URL_PARAMS.get('fxx') : null,
    satellite: MOBILE_SATELLITES.has(URL_PARAMS.get('satellite') || '')
      ? URL_PARAMS.get('satellite')
      : null,
    satProduct: cleanId(URL_PARAMS.get('sat_product')),
    satRegion: cleanId(URL_PARAMS.get('sat_region')) || '',
    radarSite: /^[A-Z0-9]{3,4}$/.test(site) ? site : null,
    radarProduct: /^[A-Z0-9_]{2,12}$/.test(product) ? product : null,
    radarTilt: Number.parseFloat(URL_PARAMS.get('tilt') || ''),
    frame: URL_PARAMS.get('frame') || null,
    mapView: Number.isFinite(lat) && lat >= -90 && lat <= 90
      && Number.isFinite(lon) && lon >= -180 && lon <= 180
      && Number.isFinite(zoom) && zoom >= 0 && zoom <= 20
      ? { lat, lon, zoom }
      : null,
  };
}

// ── State ──────────────────────────────────────────────────────
const S = {
  tab: 'home',

  // Models
  model: 'hrrr',
  runId: null,
  modelRuns: [],  // cached list of available runs
  modelAvailability: {},
  vectorAvailability: {},
  paletteVersion: null,
  param: 'temp_2m',
  modelParamGroupsOpen: {},
  fxx: 0,
  fxxList: [],
  overlayLayer: null,
  overlayBounds: null,
  preloaded: {},
  isPlaying: false,
  playTimer: null,
  speedIdx: 0,  // 0=1x, 1=2x, 2=5x

  // Satellite
  sat: 'goes19',
  satProduct: 'ir',
  satRegion: '',
  satScope: 'national',
  satFrames: [],
  satIdx: 0,
  satAutoFitPending: false,

  // Radar
  radarSite: 'KOAX',
  radarProduct: 'REF',
  radarTilt: 0.5,
  radarFrames: [],
  radarIdx: 0,
  radarTilts: [0.5],  // available tilts for current site
  radarSites: [],  // cached from API

  // Home
  homeRadarFrames: [],
  homeIdx: 0,

  // Surface
  surfaceFrames: [],
  surfaceIdx: 0,

  // Alerts
  alertsOn: true,
  alertsLayer: null,
  spcLayer: null,
  mcdLayer: null,
  spcOn: true,
  chasersOn: false,
  chaserLayer: null,
  featuredChaserLayer: null,

  // Boundaries
  statesLayer: null,
  countyLayers: [],
  coastlineLayers: [],
  satelliteCityLayer: null,

  // Sounding
  soundingOpen: false,
  soundingData: null,
  soundingPoint: null,
  soundingSeq: 0,
};

const MOBILE_SHARED_CONFIG = getMobileSharedConfig();
S.tab = MOBILE_SHARED_CONFIG.view;
if (MOBILE_SHARED_CONFIG.model) S.model = MOBILE_SHARED_CONFIG.model;
if (MOBILE_SHARED_CONFIG.runId) S.runId = MOBILE_SHARED_CONFIG.runId;
if (MOBILE_SHARED_CONFIG.param) S.param = MOBILE_SHARED_CONFIG.param;
if (MOBILE_SHARED_CONFIG.fxx !== null) {
  S.fxx = /^\d+$/.test(MOBILE_SHARED_CONFIG.fxx)
    ? Number.parseInt(MOBILE_SHARED_CONFIG.fxx, 10)
    : MOBILE_SHARED_CONFIG.fxx;
}
if (MOBILE_SHARED_CONFIG.satellite) S.sat = MOBILE_SHARED_CONFIG.satellite;
if (MOBILE_SHARED_CONFIG.satProduct) S.satProduct = MOBILE_SHARED_CONFIG.satProduct;
S.satRegion = MOBILE_SHARED_CONFIG.satRegion;
S.satScope = S.satRegion ? 'regional' : 'national';
if (MOBILE_SHARED_CONFIG.radarSite) S.radarSite = MOBILE_SHARED_CONFIG.radarSite;
if (MOBILE_SHARED_CONFIG.radarProduct) S.radarProduct = MOBILE_SHARED_CONFIG.radarProduct;
if (Number.isFinite(MOBILE_SHARED_CONFIG.radarTilt)) S.radarTilt = MOBILE_SHARED_CONFIG.radarTilt;

let mobileSharedModelPending = MOBILE_SHARED_CONFIG.view === 'models';
let mobileSharedFramePending = MOBILE_SHARED_CONFIG.frame;
let mobileSharedMapPending = MOBILE_SHARED_CONFIG.mapView;
let fitMobileModelOnResize = false;
let mobileUrlSyncTimer = null;
let mobileUrlSyncEnabled = false;

let mobileDataRequestId = 0;
let mobileLegendRequestId = 0;
let mobileSurfaceRequestId = 0;

/** Reset the visible frame before loading a different dataset. */
function beginMobileDataLoad() {
  const requestId = ++mobileDataRequestId;
  ++mobileLegendRequestId;
  ++mobileSurfaceRequestId;
  pause();
  clearOverlay();
  legendBar.classList.add('hidden');
  topInfo.textContent = 'Loading…';
  clearMobilePoint();
  scrubLabel.textContent = 'Loading frames…';
  scrubFrameCount.textContent = '';
  setupScrubber(0, 0);
  return requestId;
}

function isCurrentMobileRequest(requestId, tab) {
  return requestId === mobileDataRequestId && S.tab === tab;
}

function showMobileDataMessage(message) {
  topInfo.textContent = message;
  scrubLabel.textContent = message;
  scrubFrameCount.textContent = '';
}

// Featured chasers — shown as pulsing dots
const FEATURED_CHASERS = ['Steve Blum', 'Chad Alcares', 'Mike Lachendro', 'Daniel Castro'];

// ── DOM refs ───────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const topInfo = $('topInfo');
const topValue = $('topValue');
const pillLabel = $('pillLabel');
const selectorPill = $('selectorPill');
const legendBar = $('legendBar');
const legendCanvas = $('legendCanvas');
const legendTicks = $('legendTicks');
const scrubberWrap = $('scrubber');
const scrubSlider = $('scrubSlider');
const scrubLabel = $('scrubLabel');
const scrubFrameCount = $('scrubFrameCount');
const playBtn = $('playBtn');
const playIcon = $('playIcon');
const pauseIcon = $('pauseIcon');
const shareBtn = $('shareBtn');
const shareSheet = $('shareSheet');
const bottomSheet = $('bottomSheet');
const sheetBackdrop = $('sheetBackdrop');
const sheetContent = $('sheetContent');
const soundingPanel = $('soundingPanel');
const soundingTitle = $('soundingTitle');
const soundingMeta = $('soundingMeta');
const soundingClose = $('soundingClose');
const soundingStatus = $('soundingStatus');
const soundingChartBox = $('soundingChartBox');
const soundingHodoBox = $('soundingHodoBox');
const soundingDiagBox = $('soundingDiagBox');

let leafletMap, baseTile, labelsTile;
const DEFAULT_CENTER = [39, -96];
const DEFAULT_ZOOM = 5;
const DEFAULT_RADAR_CENTER = [41.2565, -95.9345];
const DEFAULT_RADAR_ZOOM = 7;
const SPEEDS = [1, 2, 5].map(speed => ({ label: speed + 'x', ms: 200 / speed }));

function currentMobileFrame() {
  if (S.tab === 'satellite') return S.satFrames[S.satIdx]?.timestamp || null;
  if (S.tab === 'radar') return S.radarFrames[S.radarIdx]?.timestamp || null;
  return null;
}

function buildMobileShareUrl() {
  const url = new URL(window.location.href);
  for (const key of [...MOBILE_SHARE_QUERY_KEYS, 'desktop']) url.searchParams.delete(key);
  if (url.pathname.endsWith('/mobile.html')) url.pathname = `${BASE}/`;
  url.searchParams.set('view', S.tab);

  if (S.tab === 'models') {
    if (S.model) url.searchParams.set('model', S.model);
    if (S.runId) url.searchParams.set('run', S.runId);
    if (S.param) url.searchParams.set('param', S.param);
    if (S.fxx !== null && S.fxx !== undefined) url.searchParams.set('fxx', String(S.fxx));
  } else if (S.tab === 'satellite') {
    if (S.sat) url.searchParams.set('satellite', S.sat);
    if (S.satProduct) url.searchParams.set('sat_product', S.satProduct);
    if (S.satRegion) url.searchParams.set('sat_region', S.satRegion);
  } else if (S.tab === 'radar') {
    if (S.radarSite) url.searchParams.set('site', S.radarSite);
    if (S.radarProduct) url.searchParams.set('product', S.radarProduct);
    if (Number.isFinite(S.radarTilt)) url.searchParams.set('tilt', String(S.radarTilt));
  }

  const frame = currentMobileFrame();
  if (frame) url.searchParams.set('frame', frame);

  if (leafletMap) {
    const center = leafletMap.getCenter();
    const zoom = leafletMap.getZoom();
    if (center && Number.isFinite(zoom)) {
      url.searchParams.set('lat', center.lat.toFixed(4));
      url.searchParams.set('lon', center.wrap().lng.toFixed(4));
      url.searchParams.set('z', Number(zoom.toFixed(2)).toString());
    }
  }
  url.hash = '';
  return url;
}

document.addEventListener('wx:forecast-visibility', function onForecastVisibility(event) {
  if (event.detail.active) pause();
  else syncMobileUrl();
});

function syncMobileUrl() {
  if (!mobileUrlSyncEnabled) return;
  if (mobileUrlSyncTimer) clearTimeout(mobileUrlSyncTimer);
  mobileUrlSyncTimer = setTimeout(() => {
    mobileUrlSyncTimer = null;
    const url = buildMobileShareUrl();
    // Keep installed sessions inside the manifest and worker scope.
    // Links copied from the share sheet still open the canonical viewer.
    const target = `${location.pathname}${url.search}`;
    const current = `${window.location.pathname}${window.location.search}`;
    if (target !== current) history.replaceState(null, '', target);
  }, 120);
}

function restoreMobileSharedMap() {
  if (!leafletMap || !mobileSharedMapPending || MOBILE_SHARED_CONFIG.view !== S.tab) return false;
  const { lat, lon, zoom } = mobileSharedMapPending;
  mobileSharedMapPending = null;
  leafletMap.setView([lat, lon], zoom, { animate: false });
  return true;
}

function setMobileBasemapMode(mode = 'default') {
  const baseEl = baseTile?.getContainer?.();
  const labelsEl = labelsTile?.getContainer?.();
  if (baseEl) baseEl.style.display = '';
  if (labelsEl) labelsEl.style.display = '';
}

// Return the image URL for frame index in the current tab
function frameUrl(idx) {
  if (S.tab === 'models') {
    const f = S.fxxList[idx];
    if (f == null) return null;
    return mobileModelFrameUrl(f);
  }
  if (S.tab === 'satellite') {
    const f = S.satFrames[idx];
    return f ? `${BASE}/rendered/${String(f.png_path||'').replace(/^\//,'')}?palette=${f.palette_version || 1}` : null;
  }
  if (S.tab === 'radar') {
    const f = S.radarFrames[idx];
    return f ? `${BASE}/rendered/${String(f.png_path||'').replace(/^\//,'')}?palette=${f.palette_version || 1}` : null;
  }
  if (S.tab === 'home') {
    const f = S.homeRadarFrames[idx];
    if (!f) return null;
    const p = f.png_path || (f.image ? `home/${f.image}` : '');
    return p ? `${BASE}/rendered/${p.replace(/^\//,'')}` : null;
  }
  if (S.tab === 'surface') {
    return `${BASE}/api/surface/frame/${S.surfaceFrames[idx].generated}`;
  }
  return null;
}

let resumePlaybackWhenVisible = false;
function handlePageVisibility() {
  if (document.hidden) {
    resumePlaybackWhenVisible = S.isPlaying;
    pause();
  } else {
    window.ViewerUI.frames.pump();
    if (resumePlaybackWhenVisible) play();
    resumePlaybackWhenVisible = false;
  }
}
document.addEventListener('visibilitychange', handlePageVisibility);

// ── Config ─────────────────────────────────────────────────────
const MODELS = {
  hrrr:   { label: 'HRRR', maxFxx: 48 },
  rap:    { label: 'RAP', maxFxx: 21 },
  rrfs:   { label: 'RRFS', maxFxx: 84 },
  refs:   { label: 'REFS', maxFxx: 60 },
  gfs:    { label: 'GFS', maxFxx: 120 },
  gefs:   { label: 'GEFS', maxFxx: 384 },
  aigfs:  { label: 'AIGFS', maxFxx: 384 },
  aifs:   { label: 'AIFS', maxFxx: 360 },
  eps:    { label: 'EPS', maxFxx: 360 },
  ecmwf:  { label: 'ECMWF', maxFxx: 360 },
  nbm:    { label: 'NBM', maxFxx: 264 },
  gdps:   { label: 'GDPS', maxFxx: 240 },
  rtma:   { label: 'RTMA', maxFxx: 0 },
};

const PARAMS = [
  { id: 'surface', group: 'Surface', items: [
    {"id": "temp_2m", "label": "Temp 2m", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "rtma", "nbm", "aigfs", "aifs", "eps"]},
    {"id": "dewpoint_2m", "label": "Dewpoint", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "rtma", "nbm", "aifs"]},
    {"id": "rh_2m", "label": "2m RH", "models": ["rtma", "nbm"]},
    {"id": "wind_speed", "label": "Wind", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "rtma", "nbm", "aigfs", "aifs"]},
    {"id": "wind_gusts", "label": "Wind Gusts", "models": ["ecmwf", "gdps", "gefs", "gfs", "hrrr", "rap", "rrfs", "rtma", "nbm"]},
    {"id": "max_wind", "label": "Max 10m Wind", "models": ["hrrr", "rrfs"]},
    {"id": "mslp", "label": "MSLP", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "aigfs", "aifs", "eps"]},
    {"id": "psfc", "label": "Surface Pressure", "models": ["rtma"]},
    {"id": "pwat", "label": "PWAT", "models": ["ecmwf", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "nbm"]},
    {"id": "cloud_cover", "label": "Cloud Cover", "models": ["ecmwf", "gdps", "gefs", "refs", "hrrr", "rap", "rrfs", "rtma", "nbm", "aifs"]},
    {"id": "pbl_height", "label": "PBL Height", "models": ["gfs", "hrrr", "rap", "rrfs"]},
    {"id": "max_temp_1h", "label": "1hr Max Temp", "models": ["rrfs"]},
    {"id": "min_temp_1h", "label": "1hr Min Temp", "models": ["rrfs"]},
    {"id": "llmt", "label": "Low-Level Moisture Transport", "models": ["hrrr"]},
    {"id": "ascent", "label": "Forcing for Ascent", "models": ["hrrr"]},
    {"id": "hp_risk", "label": "Storm Obscuration / HP Risk", "models": ["hrrr"]},
  ]},
  { id: 'precip', group: 'Precipitation', items: [
    {"id": "reflectivity", "label": "Reflectivity", "models": ["gfs", "refs", "hrrr", "rap", "rrfs"]},
    {"id": "refl_1km", "label": "1km Reflectivity", "models": ["rrfs"]},
    {"id": "refl_probability_40dbz", "label": "40dBZ Probability", "models": ["refs"]},
    {"id": "precip", "label": "Precip", "models": ["ecmwf", "gdps", "gfs", "refs", "hrrr", "rap", "rrfs", "nbm", "aifs"]},
    {"id": "precip_12h", "label": "12hr Precip", "models": ["hrrr", "rrfs", "nbm"]},
    {"id": "precip_6h", "label": "6hr Precip", "models": ["gefs", "nbm", "aigfs"]},
    {"id": "precip_probability", "label": "Precip Probability", "models": ["refs"]},
    {"id": "lightning", "label": "Lightning Potential", "models": ["hrrr", "rap", "rrfs"]},
    {"id": "echo_tops", "label": "Echo Tops", "models": ["refs", "hrrr", "rap", "rrfs", "nbm"]},
  ]},
  { id: 'instability', group: 'Instability', items: [
    {"id": "mlcape", "label": "MLCAPE", "models": ["gfs", "hrrr", "rap"]},
    {"id": "mlcin", "label": "MLCIN", "models": ["gfs", "hrrr", "rap"]},
    {"id": "cape_ml", "label": "MLCAPE", "models": ["rrfs"]},
    {"id": "cin_ml", "label": "MLCIN", "models": ["rrfs"]},
    {"id": "mucape", "label": "MUCAPE", "models": ["ecmwf", "gfs", "hrrr", "rap"]},
    {"id": "mucin", "label": "MUCIN", "models": ["gfs", "hrrr", "rap"]},
    {"id": "cape", "label": "SBCAPE", "models": ["gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "nbm"]},
    {"id": "cape_surface", "label": "Surface CAPE", "models": ["gdps"]},
    {"id": "cin", "label": "SBCIN", "models": ["gfs", "refs", "hrrr", "rap", "rrfs"]},
    {"id": "cin_surface", "label": "Surface CIN", "models": ["gdps"]},
    {"id": "cape_probability", "label": "CAPE Probability", "models": ["refs"]},
    {"id": "cape_03km", "label": "0-3km CAPE", "models": ["hrrr", "rap"]},
    {"id": "lifted_index", "label": "Lifted Index", "models": ["gfs", "hrrr", "rap"]},
    {"id": "lcl", "label": "LCL Height", "models": ["hrrr", "rrfs"]},
  ]},
  { id: 'composites', group: 'Composites', items: [
    {"id": "stp", "label": "STP", "models": ["hrrr"]},
    {"id": "scp", "label": "Supercell Comp", "models": ["hrrr"]},
    {"id": "vil", "label": "VIL", "models": ["hrrr", "rrfs", "nbm"]},
    {"id": "uh_25km", "label": "2-5km UH", "models": ["hrrr", "rrfs"]},
    {"id": "uh_25km_probability", "label": "2-5km UH Probability", "models": ["refs"]},
    {"id": "uh_02km", "label": "0-2km UH", "models": ["hrrr"]},
    {"id": "uh_03km", "label": "0-3km UH", "models": ["hrrr"]},
    {"id": "uh_25km_swath", "label": "2-5km UH Swath", "models": ["hrrr", "rrfs"]},
    {"id": "uh_03km_swath", "label": "0-3km UH Swath", "models": ["hrrr"]},
    {"id": "hail", "label": "Max Hail Size", "models": ["hrrr"]},
    {"id": "cti", "label": "Chase Target", "models": ["hrrr"]},
    {"id": "msi", "label": "Meso Strength", "models": ["hrrr"]},
    {"id": "smi", "label": "Storm Mode", "models": ["hrrr"]},
    {"id": "ship", "label": "Sig Hail", "models": ["hrrr"]},
    {"id": "dcp", "label": "Derecho Comp", "models": ["hrrr"]},
    {"id": "citi", "label": "CI Timing", "models": ["hrrr"]},
    {"id": "cvi", "label": "Chase Visibility", "models": ["hrrr"]},
  ]},
  { id: 'kinematics', group: 'Kinematics', items: [
    {"id": "srh_01km", "label": "0-1km SRH", "models": ["hrrr", "rap", "rrfs"]},
    {"id": "srh_03km", "label": "0-3km SRH", "models": ["hrrr", "rap", "gfs", "refs", "rrfs"]},
    {"id": "efhl", "label": "Eff. Helicity", "models": ["hrrr"]},
    {"id": "shear_06km", "label": "0-6km Shear", "models": ["hrrr", "rap", "rrfs"]},
    {"id": "shear_01km", "label": "0-1km Shear", "models": ["hrrr", "rrfs"]},
  ]},
  { id: 'winter', group: 'Winter', items: [
    {"id": "precip_type", "label": "Precip Type", "models": ["gfs", "hrrr", "rap"]},
    {"id": "visibility", "label": "Visibility", "models": ["gfs", "refs", "hrrr", "rap", "rrfs", "rtma", "nbm"]},
    {"id": "ceil", "label": "Ceiling Height", "models": ["rrfs", "nbm"]},
    {"id": "snow_depth", "label": "Snow Depth", "models": ["ecmwf", "gdps", "gfs", "hrrr", "rap", "rrfs", "nbm"]},
    {"id": "snowfall", "label": "Snowfall Water Eq.", "models": ["ecmwf", "aifs"]},
    {"id": "weasd", "label": "Snow Water Eq.", "models": ["gfs", "hrrr", "rap", "rrfs"]},
    {"id": "frozen_pct", "label": "Frozen Precip %", "models": ["hrrr", "rrfs"]},
    {"id": "frzlvl", "label": "Freezing Level", "models": ["gfs", "hrrr", "rap", "rrfs"]},
    {"id": "snow_1h", "label": "1h Snowfall", "models": ["nbm"]},
    {"id": "snow_6h", "label": "6h Snowfall", "models": ["nbm"]},
    {"id": "snow_12h", "label": "12h Snowfall", "models": ["nbm"]},
    {"id": "snow_ratio", "label": "Snow-to-Liquid Ratio", "models": ["nbm"]},
    {"id": "snow_level", "label": "Snow Level MSL", "models": ["nbm"]},
    {"id": "kuchera_6hr", "label": "6h Kuchera Snow", "models": ["hrrr", "rrfs", "gfs", "ecmwf", "aifs", "aigfs"]},
    {"id": "kuchera_12hr", "label": "12h Kuchera Snow", "models": ["hrrr", "rrfs", "gfs", "ecmwf", "aifs", "aigfs"]},
    {"id": "snow_10to1_6hr", "label": "6h Snowfall 10:1", "models": ["gfs", "ecmwf", "aifs", "aigfs"]},
    {"id": "snow_10to1_12hr", "label": "12h Snowfall 10:1", "models": ["gfs", "ecmwf", "aifs", "aigfs"]},
    {"id": "snow10_12hr", "label": "12h All-Snow 10:1", "models": ["hrrr", "rrfs"]},
  ]},
  { id: 'nbm-fields', group: 'Blend guidance', items: [
    {"id": "apparent_temp", "label": "Apparent Temp", "models": ["nbm"]},
    {"id": "max_refl_1km", "label": "1h Max Reflectivity · 1 km", "models": ["nbm"]},
  ]},
  { id: 'nbm-prob', group: 'Probabilities', items: [
    {"id": "pop_1h", "label": "1h Precip > 0.01 in", "models": ["nbm"]},
    {"id": "pop_6h", "label": "6h Precip > 0.01 in", "models": ["nbm"]},
    {"id": "pop_24h", "label": "24h precip ≥0.01 in", "models": ["plains"]},
    {"id": "pop_12h", "label": "12h Precip > 0.01 in", "models": ["nbm"]},
    {"id": "rain_6h_gt1", "label": "6h Precip > 1 in", "models": ["nbm"]},
    {"id": "thunder_1h", "label": "1h Thunderstorms", "models": ["nbm"]},
    {"id": "thunder_6h", "label": "6h Thunderstorms", "models": ["nbm"]},
    {"id": "snow_6h_gt1", "label": "6h Snow > 1 in", "models": ["nbm"]},
    {"id": "snow_6h_gt4", "label": "6h Snow > 4 in", "models": ["nbm"]},
    {"id": "ice_6h_gt025", "label": "6h Ice > 0.25 in", "models": ["nbm"]},
    {"id": "ceiling_lt1000", "label": "Ceiling < 1,000 ft", "models": ["nbm"]},
    {"id": "visibility_lt3", "label": "Visibility < 3 mi", "models": ["nbm"]},
  ]},
  { id: 'nbm-percentiles', group: 'Percentiles', items: [
    {"id": "temp_2m_p10", "label": "2 m Temperature · P10", "models": ["nbm"]},
    {"id": "temp_2m_p50", "label": "2 m Temperature · P50", "models": ["nbm"]},
    {"id": "temp_2m_p90", "label": "2 m Temperature · P90", "models": ["nbm"]},
    {"id": "wind_gusts_p10", "label": "10 m Gust · P10", "models": ["nbm"]},
    {"id": "wind_gusts_p50", "label": "10 m Gust · P50", "models": ["nbm"]},
    {"id": "wind_gusts_p90", "label": "10 m Gust · P90", "models": ["nbm"]},
    {"id": "precip_6h_p10", "label": "6h Precip · P10", "models": ["nbm"]},
    {"id": "precip_6h_p50", "label": "6h Precip · P50", "models": ["nbm"]},
    {"id": "precip_6h_p90", "label": "6h Precip · P90", "models": ["nbm"]},
    {"id": "snow_6h_p10", "label": "6h Snow · P10", "models": ["nbm"]},
    {"id": "snow_6h_p50", "label": "6h Snow · P50", "models": ["nbm"]},
    {"id": "snow_6h_p90", "label": "6h Snow · P90", "models": ["nbm"]},
    {"id": "cape_p10", "label": "SBCAPE · P10", "models": ["nbm"]},
    {"id": "cape_p50", "label": "SBCAPE · P50", "models": ["nbm"]},
    {"id": "cape_p90", "label": "SBCAPE · P90", "models": ["nbm"]},
  ]},
  { id: 'pressure', group: 'Pressure Levels', items: [
    {"id": "temp_925mb", "label": "925mb Temp", "models": ["gefs", "gfs", "hrrr", "rap", "rrfs"]},
    {"id": "wind_925mb", "label": "925mb Wind", "models": ["gefs", "rrfs"]},
    {"id": "temp_850mb", "label": "850mb Heights / Temp", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "aigfs", "aifs", "eps"]},
    {"id": "dewpoint_850mb", "label": "850mb Heights / Dewpoint", "models": ["hrrr"]},
    {"id": "rh_850mb", "label": "850mb Heights / RH", "models": ["ecmwf", "gdps", "gefs", "gfs", "hrrr", "rap", "rrfs"]},
    {"id": "wind_850mb", "label": "850mb Heights / Wind", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "aigfs", "aifs"]},
    {"id": "temp_700mb", "label": "700mb Heights / Temp", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "aigfs", "aifs"]},
    {"id": "rh_700mb", "label": "700mb Heights / RH", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs"]},
    {"id": "omega_700mb", "label": "700mb Heights / Vert Vel", "models": ["ecmwf", "gdps", "gfs", "hrrr", "rap", "rrfs", "aigfs", "aifs"]},
    {"id": "wind_700mb", "label": "700mb Heights / Wind", "models": ["gdps", "gefs", "refs", "hrrr", "rrfs"]},
    {"id": "temp_500mb", "label": "500mb Heights / Temp", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "aigfs", "aifs", "eps"]},
    {"id": "rh_500mb", "label": "500mb Heights / RH", "models": ["gefs", "rrfs"]},
    {"id": "vort_500mb", "label": "500mb Heights / Vorticity", "models": ["gdps", "gfs", "hrrr", "rap", "rrfs"]},
    {"id": "wind_500mb", "label": "500mb Heights / Wind", "models": ["ecmwf", "gdps", "gefs", "gfs", "refs", "hrrr", "rap", "rrfs", "aigfs", "aifs"]},
    {"id": "temp_300mb", "label": "300mb Heights / Temp", "models": ["rrfs"]},
    {"id": "wind_300mb", "label": "300mb Heights / Wind", "models": ["ecmwf", "gdps", "gefs", "gfs", "hrrr", "rap", "rrfs", "aigfs", "aifs"]},
    {"id": "temp_250mb", "label": "250mb Heights / Temp", "models": ["gefs", "rrfs"]},
    {"id": "wind_250mb", "label": "250mb Heights / Wind", "models": ["gefs", "gfs", "hrrr", "rap", "rrfs"]},
    {"id": "temp_200mb", "label": "200mb Heights / Temp", "models": ["gefs"]},
    {"id": "wind_200mb", "label": "200mb Heights / Wind", "models": ["gefs"]},
  ]},
  { id: 'ensemble', group: 'Ensemble', items: [
    {"id": "gh_500mb_spread", "label": "500mb Hgt Spread", "models": ["gefs", "eps"]},
    {"id": "temp_2m_spread", "label": "2m Temp Spread", "models": ["eps"]},
    {"id": "temp_850mb_spread", "label": "850mb Temp Spread", "models": ["eps"]},
    {"id": "eps_snow_24h_1in", "label": "24h Snow ≥ 1 in (%)", "models": ["eps"]},
    {"id": "eps_snow_24h_3in", "label": "24h Snow ≥ 3 in (%)", "models": ["eps"]},
    {"id": "eps_snow_24h_6in", "label": "24h Snow ≥ 6 in (%)", "models": ["eps"]},
    {"id": "eps_snow_24h_12in", "label": "24h Snow ≥ 12 in (%)", "models": ["eps"]},
    {"id": "eps_snow_24h_18in", "label": "24h Snow ≥ 18 in (%)", "models": ["eps"]},
    {"id": "eps_precip_24h_1mm", "label": "24h Precip ≥ 1 mm (%)", "models": ["eps"]},
    {"id": "eps_precip_24h_10mm", "label": "24h Precip ≥ 10 mm (%)", "models": ["eps"]},
    {"id": "eps_precip_24h_25mm", "label": "24h Precip ≥ 25 mm (%)", "models": ["eps"]},
    {"id": "eps_precip_24h_50mm", "label": "24h Precip ≥ 50 mm (%)", "models": ["eps"]},
  ]},
];

const SAT_PRODUCTS = [
  { group: 'Visible/Near-IR', items: [
    { id: 'vis_1km', label: 'Visible 1km', detail: 'Band 2 CMIP' },
    { id: 'vis', label: 'Visible Red', detail: 'Band 2 enhanced' },
    { id: 'vis_blue', label: 'Visible Blue', detail: 'Band 1 enhanced' },
    { id: 'veggie', label: 'Veggie', detail: 'Band 3 near-IR' },
    { id: 'cirrus', label: 'Cirrus', detail: 'Band 4' },
    { id: 'snow_ice', label: 'Snow/Ice', detail: 'Band 5' },
    { id: 'cloud_particle', label: 'Cloud Particle', detail: 'Band 6 shortwave IR' },
  ]},
  { group: 'Infrared', items: [
    { id: 'ir_native', label: 'Clean IR Native', detail: 'Band 13 CMIP' },
    { id: 'ir', label: 'Clean IR', detail: 'Band 13 enhanced' },
    { id: 'ir_14', label: 'IR Band 14', detail: 'Longwave IR' },
    { id: 'ir_dirty', label: 'Dirty IR', detail: 'Band 15' },
    { id: 'co2', label: 'CO2', detail: 'Band 16 absorption' },
    { id: 'cloud_top', label: 'Cloud Top', detail: 'Band 11' },
    { id: 'ozone', label: 'Ozone', detail: 'Band 12' },
    { id: 'sw_ir', label: 'Shortwave IR', detail: 'Band 7 fire/fog' },
  ]},
  { group: 'Water Vapor', items: [
    { id: 'upper_wv', label: 'Upper WV', detail: 'Band 8' },
    { id: 'wv', label: 'Mid-Level WV', detail: 'Band 9' },
    { id: 'lower_wv', label: 'Lower WV', detail: 'Band 10' },
  ]},
  { group: 'RGB Composites', items: [
    { id: 'natural_color', label: 'Natural Color', detail: 'RGB composite' },
    { id: 'day_cloud_phase', label: 'Day Cloud Phase', detail: 'RGB composite' },
  ]},
  { group: 'Derived', items: [
    { id: 'pwat', label: 'PWAT', detail: 'Total precipitable water' },
    { id: 'sst', label: 'Sea Surface Temp', detail: 'Derived product' },
    { id: 'rain_rate', label: 'Rainfall Rate', detail: 'QPE estimate' },
    { id: 'stability', label: 'Stability', detail: 'Lifted index' },
    { id: 'fire', label: 'Fire/Hot Spot', detail: 'Thermal anomalies' },
  ]},
];

const SATELLITE_REGION_NAMES = {
  central_plains: 'Central Plains',
  northern_plains: 'Northern Plains',
  upper_midwest: 'Upper Midwest',
  southern_plains: 'Southern Plains',
  southeast: 'Southeast',
  northeast: 'Northeast',
  southwest: 'Southwest',
  west_coast: 'West Coast',
};

const SATELLITE_REGION_SOURCES = {
  central_plains: 'goes19',
  northern_plains: 'goes19',
  upper_midwest: 'goes19',
  southern_plains: 'goes19',
  southeast: 'goes19',
  northeast: 'goes19',
  southwest: 'goes18',
  west_coast: 'goes18',
};

const SATELLITE_SCOPE_DEFAULTS = {
  national: { product: 'ir', region: '' },
  regional: { product: 'vis_1km', region: 'central_plains' },
};

const MOBILE_SATELLITE_REFERENCE_CITIES = [
  ['Seattle', 47.6062, -122.3321],
  ['Portland', 45.5152, -122.6784],
  ['San Francisco', 37.7749, -122.4194],
  ['Los Angeles', 34.0522, -118.2437],
  ['San Diego', 32.7157, -117.1611],
  ['Las Vegas', 36.1699, -115.1398],
  ['Phoenix', 33.4484, -112.0740],
  ['Denver', 39.7392, -104.9903],
  ['Dallas', 32.7767, -96.7970],
  ['Houston', 29.7604, -95.3698],
  ['Minneapolis', 44.9778, -93.2650],
  ['Chicago', 41.8781, -87.6298],
  ['St. Louis', 38.6270, -90.1994],
  ['Atlanta', 33.7490, -84.3880],
  ['Miami', 25.7617, -80.1918],
  ['Washington', 38.9072, -77.0369],
  ['New York', 40.7128, -74.0060],
  ['Philadelphia', 39.9526, -75.1652],
  ['Boston', 42.3601, -71.0589],
];

const SAT_REGIONAL_PRODUCTS = [
  { id: 'vis_1km', label: 'Visible 1km', detail: 'Band 2 CMIP' },
  { id: 'ir_native', label: 'Clean IR Native', detail: 'Band 13 CMIP' },
  { id: 'ir_14', label: 'IR Band 14', detail: 'Longwave IR' },
  { id: 'veggie', label: 'Veggie', detail: 'Band 3 Near-IR' },
  { id: 'cloud_particle', label: 'Cloud Particle', detail: 'Band 6 Shortwave IR' },
];

const SAT_REGIONAL_PRODUCT_IDS = new Set(SAT_REGIONAL_PRODUCTS.map((product) => product.id));

const RADAR_PRODUCTS = [
  // Base moments
  { id: 'REF',  label: 'Reflectivity', legend: 'radar_reflectivity' },
  { id: 'VEL',  label: 'Velocity', legend: 'radar_velocity' },
  { id: 'SRM',  label: 'Storm-Rel Vel', legend: 'radar_srm' },
  { id: 'PTYPE', label: 'Precip Type', legend: 'radar_ptype' },
  // Dual-pol
  { id: 'CC',   label: 'Corr. Coeff.', legend: 'radar_cc' },
  { id: 'ZDR',  label: 'Diff. Refl.', legend: 'radar_zdr' },
  { id: 'KDP',  label: 'Spec. Phase', legend: 'radar_kdp' },
  // Derived
  { id: 'AZS',  label: 'Az. Shear', legend: 'radar_azs' },
  { id: 'DIV',  label: 'Divergence', legend: 'radar_div' },
  { id: 'CREF', label: 'Composite Refl', legend: 'radar_cref' },
  { id: 'ETOP', label: 'Echo Tops', legend: 'radar_etop' },
  { id: 'VIL',  label: 'VIL', legend: 'radar_vil' },
  { id: 'HAIL', label: 'Hail Prob.', legend: 'radar_hail' },
  { id: 'RAIN', label: 'Rainfall Rate', legend: 'radar_rain' },
  { id: 'SW',   label: 'Spectrum Width', legend: 'radar_sw' },
  { id: 'TDS',  label: 'Debris Sig.', legend: 'radar_tds' },
];

const MOBILE_PREFERRED_RADAR_TILTS = [0.5, 0.9, 1.3, 1.8, 2.4, 3.4];

// Radar site → city, state lookup for search
const ST = {AL:'Alabama',AK:'Alaska',AZ:'Arizona',AR:'Arkansas',CA:'California',CO:'Colorado',CT:'Connecticut',DE:'Delaware',FL:'Florida',GA:'Georgia',HI:'Hawaii',ID:'Idaho',IL:'Illinois',IN:'Indiana',IA:'Iowa',KS:'Kansas',KY:'Kentucky',LA:'Louisiana',ME:'Maine',MD:'Maryland',MA:'Massachusetts',MI:'Michigan',MN:'Minnesota',MS:'Mississippi',MO:'Missouri',MT:'Montana',NE:'Nebraska',NV:'Nevada',NH:'New Hampshire',NJ:'New Jersey',NM:'New Mexico',NY:'New York',NC:'North Carolina',ND:'North Dakota',OH:'Ohio',OK:'Oklahoma',OR:'Oregon',PA:'Pennsylvania',PR:'Puerto Rico',SC:'South Carolina',SD:'South Dakota',TN:'Tennessee',TX:'Texas',UT:'Utah',VT:'Vermont',VA:'Virginia',WA:'Washington',WV:'West Virginia',WI:'Wisconsin',WY:'Wyoming'};
const RADAR_CITIES = {
  KABR:'Aberdeen, SD',KABX:'Albuquerque, NM',KAKQ:'Wakefield, VA',KAMA:'Amarillo, TX',
  KAMX:'Miami, FL',KAPX:'Gaylord, MI',KARX:'La Crosse, WI',KATX:'Seattle, WA',
  KBBX:'Beale AFB, CA',KBGM:'Binghamton, NY',KBHX:'Eureka, CA',KBIS:'Bismarck, ND',
  KBLX:'Billings, MT',KBMX:'Birmingham, AL',KBOX:'Boston, MA',KBRO:'Brownsville, TX',
  KBUF:'Buffalo, NY',KBYX:'Key West, FL',KCAE:'Columbia, SC',KCBW:'Caribou, ME',
  KCBX:'Boise, ID',KCCX:'State College, PA',KCLE:'Cleveland, OH',KCLX:'Charleston, SC',
  KCRP:'Corpus Christi, TX',KCXX:'Burlington, VT',KCYS:'Cheyenne, WY',KDAX:'Sacramento, CA',
  KDDC:'Dodge City, KS',KDFX:'Laughlin AFB, TX',KDGX:'Jackson, MS',KDIX:'Philadelphia, PA',
  KDLH:'Duluth, MN',KDMX:'Des Moines, IA',KDOX:'Dover AFB, DE',KDTX:'Detroit, MI',
  KDVN:'Davenport, IA',KDYX:'Dyess AFB, TX',KEAX:'Kansas City, MO',KEMX:'Tucson, AZ',
  KENX:'Albany, NY',KEOX:'Fort Rucker, AL',KEPZ:'El Paso, TX',KESX:'Las Vegas, NV',
  KEVX:'Eglin AFB, FL',KEWX:'Austin/San Antonio, TX',KEYX:'Edwards AFB, CA',
  KFCX:'Roanoke, VA',KFDR:'Frederick, OK',KFFC:'Atlanta, GA',KFSD:'Sioux Falls, SD',
  KFSX:'Flagstaff, AZ',KFTG:'Denver, CO',KFWS:'Dallas/Fort Worth, TX',KGGW:'Glasgow, MT',
  KGJX:'Grand Junction, CO',KGLD:'Goodland, KS',KGRB:'Green Bay, WI',KGRK:'Central Texas, TX',
  KGRR:'Grand Rapids, MI',KGSP:'Greenville/Spartanburg, SC',KGWX:'Columbus AFB, MS',
  KGYX:'Portland, ME',KHDX:'Holloman AFB, NM',KHGX:'Houston, TX',KHNX:'Hanford, CA',
  KHPX:'Fort Campbell, KY',KHTX:'Huntsville, AL',KICT:'Wichita, KS',KICX:'Cedar City, UT',
  KILN:'Wilmington, OH',KILX:'Lincoln, IL',KIND:'Indianapolis, IN',KINX:'Tulsa, OK',
  KIWA:'Phoenix, AZ',KIWX:'Fort Wayne, IN',KJAX:'Jacksonville, FL',KJGX:'Robins AFB, GA',
  KJKL:'Jackson, KY',KLBB:'Lubbock, TX',KLCH:'Lake Charles, LA',KHDC:'New Orleans, LA',
  KLNX:'North Platte, NE',KLOT:'Chicago, IL',KLRX:'Elko, NV',KLSX:'St. Louis, MO',
  KLTX:'Wilmington, NC',KLVX:'Louisville, KY',KLWX:'Sterling, VA',KLZK:'Little Rock, AR',
  KMAF:'Midland/Odessa, TX',KMAX:'Medford, OR',KMBX:'Minot AFB, ND',KMHX:'Morehead City, NC',
  KMKX:'Milwaukee, WI',KMLB:'Melbourne, FL',KMOB:'Mobile, AL',KMPX:'Minneapolis, MN',
  KMQT:'Marquette, MI',KMRX:'Knoxville, TN',KMSX:'Missoula, MT',KMTX:'Salt Lake City, UT',
  KMUX:'San Francisco, CA',KMVX:'Grand Forks, ND',KMXX:'Maxwell AFB, AL',
  KNKX:'San Diego, CA',KNQA:'Memphis, TN',KOAX:'Omaha, NE',KOHX:'Nashville, TN',
  KOKX:'New York City, NY',KOTX:'Spokane, WA',KPAH:'Paducah, KY',KPBZ:'Pittsburgh, PA',
  KPDT:'Pendleton, OR',KPOE:'Fort Polk, LA',KPUX:'Pueblo, CO',KRAX:'Raleigh, NC',
  KRGX:'Reno, NV',KRIW:'Riverton, WY',KRLX:'Charleston, WV',KRMX:'Griffiss AFB, NY',
  KRNK:'Blacksburg, VA',KRTX:'Portland, OR',KSFX:'Pocatello, ID',KSGF:'Springfield, MO',
  KSHV:'Shreveport, LA',KSJT:'San Angelo, TX',KSOX:'Santa Ana Mountains, CA',
  KSRX:'Fort Smith, AR',KTBW:'Tampa, FL',KTFX:'Great Falls, MT',KTLH:'Tallahassee, FL',
  KTLX:'Oklahoma City, OK',KTWX:'Topeka, KS',KTYX:'Montague, NY',KUDX:'Rapid City, SD',
  KUEX:'Hastings, NE',KVAX:'Moody AFB, GA',KVBX:'Vandenberg AFB, CA',KVNX:'Vance AFB, OK',
  KVTX:'Los Angeles, CA',KVWX:'Evansville, IN',KYUX:'Yuma, AZ',
  PABC:'Bethel, AK',PACG:'Juneau, AK',PAEC:'Nome, AK',PAHG:'Anchorage, AK',
  PAIH:'Middleton Island, AK',PAKC:'King Salmon, AK',PAPD:'Fairbanks, AK',
  PGUA:'Guam',PHKI:'South Kauai, HI',PHKM:'Kohala, HI',PHMO:'Molokai, HI',PHWA:'South Shore, HI',
  TJUA:'San Juan, PR',
};

// ═══════════════════════════════════════════════════════════════
// Init
// ═══════════════════════════════════════════════════════════════

async function init() {
  initMap();
  initEvents();
  initServiceWorker();

  const initialTabLoad = switchTab(S.tab, { syncUrl: false });

  // Load alerts on startup (on by default)
  $('spcToggle').classList.add('on');
  S.spcOn = true;
  S.alertsOn = true;
  void loadAlerts();
  void loadSPC();
  void loadMCDs();
  await initialTabLoad;
  mobileUrlSyncEnabled = true;
  syncMobileUrl();
}

function initMap() {
  leafletMap = L.map('map', {
    center: [39, -98],
    zoom: 5,
    zoomControl: false,
    attributionControl: true,
    zoomSnap: 0.5,
    maxBounds: [[12, -150], [60, -45]],
    maxBoundsViscosity: 1.0,
  });

  baseTile = L.tileLayer(
    'https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png?key=cb1_2l3n_1_eb188b07acba78da03ca3c9c',
    { subdomains: 'abcd', maxZoom: 19, crossOrigin: true,
      attribution: '&copy; CARTO &copy; OSM' }
  ).addTo(leafletMap);

  // Custom panes — ordered bottom to top
  leafletMap.createPane('wxOverlay').style.zIndex = 420;       // weather data images
  leafletMap.createPane('boundaryPane').style.zIndex = 445;    // state/country lines
  leafletMap.getPane('boundaryPane').style.pointerEvents = 'none';
  leafletMap.createPane('spcPane').style.zIndex = 450;         // SPC outlooks
  const chaserPane = leafletMap.createPane('chaserPane');
  chaserPane.style.zIndex = 452;
  chaserPane.style.pointerEvents = 'auto';
  const featChaserPane = leafletMap.createPane('featuredChaserPane');
  featChaserPane.style.zIndex = 453;
  featChaserPane.style.pointerEvents = 'auto';
  leafletMap.createPane('alertsPane').style.zIndex = 455;      // warnings
  leafletMap.createPane('labelsPane').style.zIndex = 460;      // city/road labels on top
  leafletMap.getPane('labelsPane').style.pointerEvents = 'none';
  const radarSitePane = leafletMap.createPane('radarSitePane');  // clickable NEXRAD dots
  radarSitePane.style.zIndex = 465;
  radarSitePane.style.pointerEvents = 'auto';
  const locPane = leafletMap.createPane('locationPane');        // GPS dot — above everything
  locPane.style.zIndex = 470;
  locPane.style.pointerEvents = 'none';

  // Labels tile on top of data + boundaries
  labelsTile = L.tileLayer(
    'https://{s}.basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png?key=cb1_2l3n_1_eb188b07acba78da03ca3c9c',
    { subdomains: 'abcd', maxZoom: 19, crossOrigin: true, pane: 'labelsPane' }
  ).addTo(leafletMap);

  if (typeof SurfaceObs !== 'undefined') {
    SurfaceObs.init(leafletMap, BASE);
  }

  // Load state boundaries
  loadBoundaries();

  leafletMap.on('click', onMapTap);
  leafletMap.on('zoomend', _updateCountyVisibility);
  leafletMap.on('moveend', syncMobileUrl);
  leafletMap.on('movestart', function preserveChosenView() {
    fitMobileModelOnResize = false;
  });
  leafletMap.on('resize', function refitMobileModel() {
    if (S.tab === 'models' && fitMobileModelOnResize) fitMobileModel();
  });

  // Long-press on map → open sounding (models tab only)
  {
    let _lpTimer = null;
    const mapContainer = leafletMap.getContainer();
    mapContainer.addEventListener('touchstart', (e) => {
      clearTimeout(_lpTimer);
      if (S.tab !== 'models' || !S.runId || ['nbm', 'eps'].includes(S.model)) return;
      const t = e.touches[0];
      const startX = t.clientX, startY = t.clientY;
      const onMove = (ev) => {
        const dx = ev.touches[0].clientX - startX, dy = ev.touches[0].clientY - startY;
        if (Math.hypot(dx, dy) > 10) cleanup();
      };
      const cleanup = () => {
        clearTimeout(_lpTimer);
        mapContainer.removeEventListener('touchmove', onMove);
        mapContainer.removeEventListener('touchend', cleanup);
        mapContainer.removeEventListener('touchcancel', cleanup);
      };
      mapContainer.addEventListener('touchmove', onMove, { passive: true });
      mapContainer.addEventListener('touchend', cleanup, { once: true });
      mapContainer.addEventListener('touchcancel', cleanup, { once: true });
      _lpTimer = setTimeout(() => {
        cleanup();
        const rect = mapContainer.getBoundingClientRect();
        const pt = leafletMap.containerPointToLatLng([startX - rect.left, startY - rect.top]);
        loadMobileSounding(pt.lat, pt.lng);
      }, 600);
    }, { passive: true });
  }
}

function buildMobileSatelliteCityLayer() {
  return L.layerGroup(
    MOBILE_SATELLITE_REFERENCE_CITIES.flatMap(([name, lat, lon]) => {
      const dot = L.circleMarker([lat, lon], {
        pane: 'labelsPane',
        interactive: false,
        radius: 2.3,
        weight: 0.9,
        color: 'rgba(6, 10, 16, 0.92)',
        fillColor: 'rgba(244, 247, 251, 0.95)',
        fillOpacity: 1,
      });
      dot.bindTooltip(name, {
        permanent: true,
        direction: 'right',
        offset: [7, 0],
        opacity: 1,
        className: 'mobile-sat-city-tooltip',
      });
      return [dot];
    })
  );
}

function updateMobileReferenceLayers() {
  const satelliteMode = S.tab === 'satellite';
  S.coastlineLayers.forEach((layer) => {
    if (satelliteMode) {
      if (!leafletMap.hasLayer(layer)) leafletMap.addLayer(layer);
    } else if (leafletMap.hasLayer(layer)) {
      leafletMap.removeLayer(layer);
    }
  });
  if (S.satelliteCityLayer) {
    // The tile label pane already supplies city names at the correct zoom.
    if (leafletMap.hasLayer(S.satelliteCityLayer)) {
      leafletMap.removeLayer(S.satelliteCityLayer);
    }
  }
}

async function loadBoundaries() {
  try {
    const [statesResp, countriesResp, coastlineResp] = await Promise.all([
      fetch(`${BASE}/static/boundaries_states.json`),
      fetch(`${BASE}/static/boundaries_countries.json`),
      fetch(`${BASE}/static/boundaries_coastline.json`),
    ]);
    // Counties (2.5MB) load lazily on first zoom past COUNTY_MIN_ZOOM —
    // see _loadCountyData().
    // States — drawn on top of counties
    if (statesResp.ok) {
      const statesData = await statesResp.json();
      L.geoJSON(statesData, {
        pane: 'boundaryPane',
        style: { color: '#000', weight: 3.5, fillOpacity: 0, opacity: 0.6, interactive: false },
      }).addTo(leafletMap);
      S.statesLayer = L.geoJSON(statesData, {
        pane: 'boundaryPane',
        style: { color: '#fff', weight: 1.2, fillOpacity: 0, opacity: 0.8, interactive: false },
      }).addTo(leafletMap);
    }
    // Countries — on top of everything
    if (countriesResp.ok) {
      const countriesData = await countriesResp.json();
      L.geoJSON(countriesData, {
        pane: 'boundaryPane',
        style: { color: '#000', weight: 4, fillOpacity: 0, opacity: 0.6, interactive: false },
      }).addTo(leafletMap);
      L.geoJSON(countriesData, {
        pane: 'boundaryPane',
        style: { color: '#fff', weight: 1.5, fillOpacity: 0, opacity: 0.8, interactive: false },
      }).addTo(leafletMap);
    }
    if (coastlineResp.ok) {
      const coastlineData = await coastlineResp.json();
      const coastOutline = L.geoJSON(coastlineData, {
        pane: 'boundaryPane',
        style: { color: '#05080d', weight: 2.2, fillOpacity: 0, opacity: 0.34, interactive: false },
      });
      const coastLine = L.geoJSON(coastlineData, {
        pane: 'boundaryPane',
        style: { color: '#f4f7fb', weight: 1.0, fillOpacity: 0, opacity: 0.62, interactive: false },
      });
      S.coastlineLayers = [coastOutline, coastLine];
    }
    S.satelliteCityLayer = buildMobileSatelliteCityLayer();
    updateMobileReferenceLayers();
  } catch {}
}

function initEvents() {
  // Tabs
  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', function onTabClick(event) {
      if (!event.defaultPrevented) switchTab(btn.dataset.tab);
    });
  });

  // Selector pill
  selectorPill.addEventListener('click', openSheet);
  sheetBackdrop.addEventListener('click', closeSheet);

  // Alerts toggle
  $('spcToggle').addEventListener('click', toggleSPC);
  $('chaserToggle').addEventListener('click', toggleChasers);

  // Scrubber
  playBtn.addEventListener('click', togglePlay);
  scrubSlider.addEventListener('input', onScrub);
  $('speedBtn').addEventListener('click', cycleSpeed);
  const stepMobileFrame = (delta) => {
    pause();
    const max = parseInt(scrubSlider.max, 10) || 0;
    const cur = parseInt(scrubSlider.value, 10) || 0;
    const next = Math.max(0, Math.min(max, cur + delta));
    if (next !== cur) {
      scrubSlider.value = String(next);
      onScrub();
    }
  };
  $('prevBtn')?.addEventListener('click', () => stepMobileFrame(-1));
  $('nextBtn')?.addEventListener('click', () => stepMobileFrame(1));

  // Screenshot button — capture map to clipboard with camera flash
  $('screenshotBtn').addEventListener('click', async () => {
    const btn = $('screenshotBtn');

    // Camera flash effect
    const flash = document.createElement('div');
    flash.className = 'screen-flash';
    document.body.appendChild(flash);

    let cleanupPressureCapture = null;
    try {
      if (S.overlayLayer?.isPressureContours) {
        await S.overlayLayer._loading;
        cleanupPressureCapture = S.overlayLayer.prepareCapture();
      }
      // Build a composite canvas manually from the map
      const mapEl = document.getElementById('map');
      const w = mapEl.offsetWidth * 2;  // 2x for retina
      const h = mapEl.offsetHeight * 2;
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      ctx.scale(2, 2);
      const captureMetadata = S.tab === 'models'
        ? window.MapCaptureMetadata.model({ model: S.model, product: paramLabel(S.param), runId: S.runId, fxx: S.fxx })
        : [topInfo.textContent, scrubLabel.textContent].filter(Boolean).join('\n');
      const captionHeight = window.MapCaptureMetadata.height(ctx, captureMetadata, mapEl.offsetWidth);

      // Draw background
      ctx.fillStyle = '#08090e';
      ctx.fillRect(0, 0, mapEl.offsetWidth, mapEl.offsetHeight);

      // Collect all visible images/canvases from the map in z-order
      // Note: Leaflet puts class "leaflet-image-layer" ON the <img>, not a wrapper
      const layers = [...mapEl.querySelectorAll('.leaflet-tile, img.leaflet-image-layer, canvas')];
      // Sort by z-index (pane order) so overlays draw on top of base tiles
      const mapRect = mapEl.getBoundingClientRect();
      layers.sort((a, b) => {
        const za = (a.closest('.leaflet-pane') || a).style.zIndex || 0;
        const zb = (b.closest('.leaflet-pane') || b).style.zIndex || 0;
        return (parseInt(za) || 0) - (parseInt(zb) || 0);
      });
      for (const el of layers) {
        if (!el.offsetParent && el.tagName !== 'CANVAS') continue;
        try {
          const rect = el.getBoundingClientRect();
          const x = rect.left - mapRect.left;
          const y = rect.top - mapRect.top;
          ctx.drawImage(el, x, y, rect.width, rect.height);
        } catch { /* cross-origin tile, skip */ }
      }

      // Draw surface obs markers via SurfaceObs.drawToCanvas() —
      // avoids foreignObject (taints iOS canvas) and DOM querying fragility.
      if (typeof SurfaceObs !== 'undefined' && SurfaceObs.isVisible()) {
        await SurfaceObs.drawToCanvas(ctx);
      }

      // WXViewer logo — top left
      ctx.save();
      ctx.shadowColor = 'rgba(0,0,0,0.6)';
      ctx.shadowBlur = 8;
      ctx.shadowOffsetX = 2;
      ctx.shadowOffsetY = 2;
      ctx.font = 'bold 28px -apple-system, "SF Pro Display", "Helvetica Neue", sans-serif';
      ctx.fillStyle = 'rgba(220,225,234,0.92)';
      ctx.textAlign = 'left';
      ctx.fillText('WX', 16, 38);
      const wxW = ctx.measureText('WX').width;
      ctx.fillStyle = 'rgba(123,159,206,0.85)';
      ctx.fillText('VIEWER', 16 + wxW, 38);
      ctx.restore();

      // Legend bar
      const legEl = $('legendBar');
      const legCanvas = $('legendCanvas');
      const legTicks = $('legendTicks');
      if (legEl && !legEl.classList.contains('hidden')) {
        const lw = 200, lh = 14, lpad = 10, ltickH = 14;
        const lx = mapEl.offsetWidth - lw - lpad - 16;
        const ly = mapEl.offsetHeight - captionHeight - 16 - ltickH - lh - 20;
        // Background pill
        ctx.fillStyle = 'rgba(8,9,14,0.82)';
        ctx.beginPath();
        ctx.roundRect(lx - 10, ly - 8, lw + 20, lh + ltickH + 18, 8);
        ctx.fill();
        // Draw gradient from legend canvas
        try { ctx.drawImage(legCanvas, lx, ly, lw, lh); } catch {}
        // Tick labels
        const ticks = legTicks.querySelectorAll('span');
        if (ticks.length) {
          ctx.fillStyle = 'rgba(69,75,92,0.9)';
          ctx.font = '9px "SF Mono", Menlo, Consolas, monospace';
          ctx.textAlign = 'center';
          ticks.forEach((t, i) => {
            const tx = lx + (lw * i / (ticks.length - 1));
            ctx.fillText(t.textContent, tx, ly + lh + ltickH - 2);
          });
        }
      }

      window.MapCaptureMetadata.stamp(canvas, captureMetadata, { scale: 2 });

      // Try clipboard first, fall back to share, then download
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
      let saved = false;

      // Try clipboard (works on some browsers)
      if (navigator.clipboard && typeof ClipboardItem !== 'undefined') {
        try {
          await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
          saved = true;
        } catch {}
      }

      // Try native share (iOS)
      if (!saved && navigator.canShare) {
        const file = new File([blob], 'wxviewer.png', { type: 'image/png' });
        if (navigator.canShare({ files: [file] })) {
          try {
            await navigator.share({ files: [file], title: 'WxViewer' });
            saved = true;
          } catch {}
        }
      }

      // Final fallback: download
      if (!saved) {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'wxviewer.png';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      }

      // Show confirmation
      btn.classList.add('flash');
      setTimeout(() => btn.classList.remove('flash'), 400);

    } catch (err) {
      console.error('Screenshot failed:', err);
    } finally {
      cleanupPressureCapture?.();
    }

    // Remove flash
    setTimeout(() => flash.remove(), 350);
  });

  // Share button
  document.querySelectorAll('[data-desktop-link]').forEach((link) => {
    link.addEventListener('click', () => {
      const url = buildMobileShareUrl();
      url.searchParams.set('source', S.tab);
      url.searchParams.set('view', 'desktop');
      url.searchParams.set('desktop', '1');
      link.href = url.href;
    });
  });
  $('shareNative').hidden = !navigator.share;
  shareBtn.addEventListener('click', () => shareSheet.classList.remove('hidden'));
  $('shareCancel').addEventListener('click', () => shareSheet.classList.add('hidden'));
  shareSheet.addEventListener('click', (e) => { if (e.target === shareSheet) shareSheet.classList.add('hidden'); });
  $('shareCopyLink').addEventListener('click', () => {
    navigator.clipboard.writeText(buildMobileShareUrl().href).then(() => {
      $('shareCopyLink').textContent = 'Copied!';
      setTimeout(() => { $('shareCopyLink').textContent = 'Copy Link'; shareSheet.classList.add('hidden'); }, 1000);
    }).catch(() => {});
  });
  $('shareNative').addEventListener('click', () => {
    if (navigator.share) {
      navigator.share({ title: 'WxViewer', url: buildMobileShareUrl().href }).catch(() => {});
    }
    shareSheet.classList.add('hidden');
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') { closeSheet(); shareSheet.classList.add('hidden'); closeSounding(); }
  });

  // Sounding close
  if (soundingClose) soundingClose.addEventListener('click', closeSounding);

  // Swipe-to-dismiss sheet
  let startY = 0;
  bottomSheet.querySelector('.sheet-handle').addEventListener('touchstart', (e) => { startY = e.touches[0].clientY; });
  bottomSheet.querySelector('.sheet-handle').addEventListener('touchend', (e) => {
    const dy = e.changedTouches[0].clientY - startY;
    if (dy > 80) closeSheet();
  });
}

function initServiceWorker() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('/static/sw.js', { scope: '/static/' }).catch(() => {});
  }
}

// ═══════════════════════════════════════════════════════════════
// API helper
// ═══════════════════════════════════════════════════════════════

async function api(path, { timeoutMs = 15_000, ...options } = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const r = await fetch(`${BASE}${path}`, { ...options, signal: controller.signal });
    if (!r.ok) throw new Error(r.status);
    return await r.json();
  } finally {
    clearTimeout(timeoutId);
  }
}

// ═══════════════════════════════════════════════════════════════
// GPS location
// ═══════════════════════════════════════════════════════════════

let _geoWatchId  = null;
let _locMarker   = null;
let _locRing     = null;

function startLocationWatch() {
  if (!('geolocation' in navigator)) return;
  if (_geoWatchId !== null) return;
  _geoWatchId = navigator.geolocation.watchPosition(
    (pos) => _updateLocMarker(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy),
    () => {},
    { enableHighAccuracy: true, maximumAge: 10000, timeout: 30000 }
  );
}

function stopLocationWatch() {
  if (_geoWatchId !== null) {
    navigator.geolocation.clearWatch(_geoWatchId);
    _geoWatchId = null;
  }
  if (_locMarker)  { leafletMap.removeLayer(_locMarker);  _locMarker  = null; }
  if (_locRing)    { leafletMap.removeLayer(_locRing);    _locRing    = null; }
}

function _updateLocMarker(lat, lng, accuracy) {
  const ll = [lat, lng];
  if (!_locMarker) {
    const icon = L.divIcon({
      className: '',
      html: '<div class="loc-dot"></div>',
      iconSize: [16, 16],
      iconAnchor: [8, 8],
    });
    _locRing = L.circle(ll, {
      radius: accuracy,
      pane: 'locationPane',
      color: '#4a9ede', fillColor: '#4a9ede',
      fillOpacity: 0.12, weight: 1.5, opacity: 0.5,
      interactive: false,
    }).addTo(leafletMap);
    _locMarker = L.marker(ll, {
      icon, pane: 'locationPane', interactive: false,
    }).addTo(leafletMap);
  } else {
    _locMarker.setLatLng(ll);
    _locRing.setLatLng(ll);
    _locRing.setRadius(accuracy);
  }
}

// ═══════════════════════════════════════════════════════════════
// Tab switching
// ═══════════════════════════════════════════════════════════════

async function switchTab(tab, { syncUrl = true } = {}) {
  ++mobileDataRequestId;
  ++mobileLegendRequestId;
  ++mobileSurfaceRequestId;
  closeSheet();
  pause();
  stopRadarAutoRefresh();
  clearOverlay();
  if (typeof SurfaceObs !== 'undefined') {
    SurfaceObs.hide();
  }
  if (!S.alertsOn) clearAlerts();
  if (tab !== 'radar') stopLocationWatch();
  S.tab = tab;
  document.documentElement.dataset.wxSource = tab;
  leafletMap.invalidateSize(false);
  try { localStorage.setItem('wx_mobile_tab', tab); } catch {}

  document.querySelectorAll('.tab').forEach((b) =>
    { b.classList.toggle('active', b.dataset.tab === tab);
      b.setAttribute('aria-current', b.dataset.tab === tab ? 'page' : 'false'); }
  );

  clearMobilePoint();
  setMobileBasemapMode(tab === 'satellite' ? 'satellite' : 'default');
  updateMobileReferenceLayers();

  let loadPromise = Promise.resolve();
  if (tab === 'home') loadPromise = initHome();
  else if (tab === 'models') loadPromise = initModels();
  else if (tab === 'satellite') loadPromise = initSatellite();
  else if (tab === 'radar') loadPromise = initRadar();
  else if (tab === 'surface') loadPromise = initSurface();

  // Show radar site markers only on radar tab
  if (tab === 'radar') {
    _radarSiteBuildPromise = buildRadarSiteMarkers().then(showRadarSiteMarkers);
  } else {
    hideRadarSiteMarkers();
  }
  await loadPromise;
  if (S.tab !== tab) return;
  restoreMobileSharedMap();
  if (syncUrl) syncMobileUrl();
}

// ═══════════════════════════════════════════════════════════════
// HOME — uses local radar composite (same as desktop)
// ═══════════════════════════════════════════════════════════════

async function initHome() {
  const requestId = beginMobileDataLoad();
  selectorPill.classList.add('hidden');
  legendBar.classList.add('hidden');
  scrubberWrap?.classList.remove('hidden');
  topInfo.textContent = '';
  showCounties(true);

  // Fit full CONUS in view
  leafletMap.setView(DEFAULT_CENTER, DEFAULT_ZOOM, { animate: true });

  try {
    // Fetch composite frames JSON (same source as desktop)
    const resp = await fetch(`${BASE}/rendered/home/radar_composite_frames.json?_=${Date.now()}`, { cache: 'no-store' });
    let frames = [];
    if (resp.ok) {
      const data = await resp.json();
      if (Array.isArray(data)) frames = data;
    }

    if (!frames.length) {
      // Fallback: try latest single frame
      const metaResp = await fetch(`${BASE}/rendered/home/radar_composite_latest.json?_=${Date.now()}`, { cache: 'no-store' });
      if (metaResp.ok) {
        const meta = await metaResp.json();
        if (meta.image) frames = [meta];
      }
    }

    if (!isCurrentMobileRequest(requestId, 'home')) return;
    if (frames.length) {
      S.homeRadarFrames = frames;
      S.homeIdx = frames.length - 1;
      setupScrubber(frames.length, S.homeIdx);
      showHomeFrame();
    } else {
      topInfo.textContent = 'No radar data';
    }
  } catch {
    if (!isCurrentMobileRequest(requestId, 'home')) return;
    topInfo.textContent = 'Load error';
  }

  loadAlerts();
  loadSPC();
}

function showHomeFrame() {
  const f = S.homeRadarFrames[S.homeIdx];
  if (!f) return;
  const b = f.bounds;
  const bounds = b ? [[b.south, b.west], [b.north, b.east]] : [[23, -129], [53, -66]];
  window.ViewerUI.frames.show(S.homeIdx, src => setImageOverlay(src, bounds));
  topInfo.textContent = `Radar ${formatTs(f.timestamp)}`;
  scrubLabel.textContent = formatTs(f.timestamp);
}

function toggleAlerts() {
  S.alertsOn = !S.alertsOn;
  $('alertsToggle').classList.toggle('on', S.alertsOn);
  if (S.alertsOn) {
    loadAlerts();
  } else {
    if (S.alertsLayer) { leafletMap.removeLayer(S.alertsLayer); S.alertsLayer = null; }
  }
}

const ALERT_TYPES = [
  'Tornado Warning', 'Tornado Watch', 'Tornado Emergency',
  'Severe Thunderstorm Warning', 'Severe Thunderstorm Watch',
];
const ALERT_COLORS = {
  'Tornado Warning': '#ff0040',
  'Tornado Emergency': '#ff00ff',
  'Tornado Watch': '#ffff00',
  'Severe Thunderstorm Warning': '#ff8c00',
  'Severe Thunderstorm Watch': '#4682b4',
};

async function loadAlerts() {
  if (document.hidden) return;
  try {
    const types = encodeURIComponent(ALERT_TYPES.join(','));
    const data = await api(`/api/alerts?types=${types}`);
    if (S.alertsLayer) { leafletMap.removeLayer(S.alertsLayer); S.alertsLayer = null; }
    if (!data.features || !data.features.length) return;

    // Filter to only severe/tornado types
    const filtered = {
      ...data,
      features: data.features.filter((f) => {
        const ev = f.properties.event || '';
        return ALERT_TYPES.some((t) => ev.includes(t) || t.includes(ev));
      }),
    };
    if (!filtered.features.length) return;

    S.alertsLayer = L.geoJSON(filtered, {
      pane: 'alertsPane',
      style: (f) => {
        const ev = f.properties.event || '';
        const color = ALERT_COLORS[ev] || '#ff8c00';
        const isWatch = ev.includes('Watch');
        return { color, weight: isWatch ? 1.5 : 2.5, fillOpacity: isWatch ? 0.08 : 0.18, opacity: 0.9 };
      },
      onEachFeature: (f, layer) => {
        layer.bindPopup(`<b>${f.properties.event}</b><br>${f.properties.headline || ''}`,
          { maxWidth: 260 });
      },
    }).addTo(leafletMap);
  } catch {}
}

async function loadSPC() {
  try {
    const data = await api('/api/spc/day1_cat');
    if (S.spcLayer) { leafletMap.removeLayer(S.spcLayer); S.spcLayer = null; }
    if (!data.features || !data.features.length) return;
    S.spcLayer = L.geoJSON(data, {
      pane: 'spcPane',
      style: (f) => {
        // Use built-in style from API if available
        const s = f.properties.style;
        if (s) return { color: s.color, fillColor: s.fillColor, weight: s.weight || 1.5, fillOpacity: s.fillOpacity ?? 0.18, opacity: 0.8 };
        return { color: '#888', weight: 1.5, fillOpacity: 0.10, opacity: 0.7 };
      },
      onEachFeature: (f, layer) => {
        const lbl = f.properties.label || '';
        if (lbl) layer.bindPopup(`<b>SPC Day 1</b><br>${lbl}`, { maxWidth: 240 });
      },
    }).addTo(leafletMap);
  } catch {}
}

async function loadMCDs() {
  try {
    const mcdData = await api('/api/spc/mcds?limit=25');
    if (S.mcdLayer) { leafletMap.removeLayer(S.mcdLayer); S.mcdLayer = null; }
    if (!mcdData.features || !mcdData.features.length) return;
    S.mcdLayer = L.geoJSON(mcdData, {
      pane: 'alertsPane',
      style: () => ({ color: '#66ccff', weight: 2, fillOpacity: 0.10, opacity: 0.8, dashArray: '6 4' }),
      onEachFeature: (f, layer) => {
        const title = f.properties.title || f.properties.name || 'MCD';
        layer.bindPopup(`<b>${title}</b>`, { maxWidth: 260 });
      },
    }).addTo(leafletMap);
  } catch {}
}

// ═══════════════════════════════════════════════════════════════
// MODELS
// ═══════════════════════════════════════════════════════════════

/** Refit as the phone dock settles, until the user or a shared link moves the map. */
function fitMobileModel() {
  ViewerUI.fitModelCoverage([leafletMap]);
  fitMobileModelOnResize = true;
}

async function initModels() {
  S.param = firstSupportedModelParam(S.model, S.param);
  ensureActiveModelGroupOpen();
  selectorPill.classList.remove('hidden');
  scrubberWrap?.classList.remove('hidden');
  updatePill(`${MODELS[S.model]?.label || S.model} / ${paramLabel(S.param)}`);
  clearOverlay();
  showCounties(true);
  fitMobileModel();
  await loadRun(mobileSharedModelPending ? MOBILE_SHARED_CONFIG.runId : undefined);
}

async function loadRun(explicitRunId, pausedFxx = null) {
  const requestId = beginMobileDataLoad();
  const model = S.model;
  const param = S.param;
  const isCurrent = () => isCurrentMobileRequest(requestId, 'models');
  S.fxxList = [];
  S.modelAvailability = {};
  S.vectorAvailability = {};
  S.overlayBounds = null;
  try {
    const runs = await api(`/api/runs?model=${model}`);
    if (!isCurrent()) return;
    S.modelRuns = runs;
    S.runId = null;
    if (!runs.length) { showMobileDataMessage('No runs available'); return; }

    let selectedRun = runs.find((run) => run.run_id === explicitRunId);
    let avail = null;
    if (selectedRun) {
      avail = await api(`/api/available/${model}/${selectedRun.run_id}`);
    } else {
      // Prefer a complete run that actually contains the requested product.
      const candidates = prioritizeModelRuns(runs, model);
      for (const run of candidates) {
        const candidate = await api(`/api/available/${model}/${run.run_id}`);
        if (!isCurrent()) return;
        if (candidate[param]?.length) { selectedRun = run; avail = candidate; break; }
      }
    }
    if (!isCurrent()) return;
    if (!selectedRun || !avail?.[param]?.length) {
      showMobileDataMessage('No frames for this product');
      return;
    }
    const [bounds, vectors] = await Promise.all([
      api(`/api/bounds/${model}/${selectedRun.run_id}`),
      api(`/api/available/${model}/${selectedRun.run_id}/vectors?lossless=1`).catch(() => ({})),
    ]);
    if (!isCurrent()) return;
    S.runId = selectedRun.run_id;
    S.paletteVersion = vectors._palette_versions?.[param] || selectedRun.palette_version || 1;
    S.modelAvailability = avail;
    S.vectorAvailability = vectors;
    S.fxxList = [...avail[param]].sort((a, b) => window.ViewerUI.forecastMinutes(a) - window.ViewerUI.forecastMinutes(b));
    S.overlayBounds = [[bounds.south, bounds.west], [bounds.north, bounds.east]];
    const fxxIndex = mobileSharedModelPending
      ? Math.max(0, S.fxxList.findIndex(value => String(value) === String(MOBILE_SHARED_CONFIG.fxx)))
      : window.ViewerUI.pausedForecastIndex(S.fxxList, S.runId === explicitRunId ? pausedFxx : null);
    S.fxx = S.fxxList[fxxIndex];
    setupScrubber(S.fxxList.length, fxxIndex);
    showModelFrame();
    updateLegend(param);
  } catch (e) {
    if (isCurrent()) showMobileDataMessage('Unable to load. Select a product to retry.');
  } finally {
    if (isCurrent()) mobileSharedModelPending = false;
  }
}

/** Choose vector pressure/wind frames when available; older frames use PNG. */
function mobileModelFrameUrl(fxx) {
  const vector = window.PressureContours && S.vectorAvailability?.[S.param]?.some((frame) => String(frame) === String(fxx));
  const original = vector ? (S.param.startsWith('wind_') || S.param === 'max_wind' ? 'wind.svg' : 'contours.json') : 'png';
  const extension = window.ViewerUI?.modelExtension?.(original, S.vectorAvailability, S.param, fxx) || original;
  return `${BASE}/rendered/${S.model}/${S.runId}/${S.param}/f${String(fxx).padStart(2,'0')}.${extension}?v=${MODEL_IMAGE_VERSION}`;
}

function showModelFrame() {
  clearMobilePoint();
  if (!S.runId || !S.fxxList.length || !S.overlayBounds) return;
  const note = $('legendNote');
  if (note) note.textContent = window.ViewerUI.modelNote(S.model, S.param, S.fxx, note.dataset.annotation);
  const url = mobileModelFrameUrl(S.fxx);
  window.ViewerUI.frames.show(S.fxxList.indexOf(S.fxx), () => setImageOverlay(url, S.overlayBounds));

  const run = S.runId;
  const minutes = window.ViewerUI.forecastMinutes(S.fxx);
  const init = Date.UTC(+run.slice(0,4), +run.slice(4,6)-1, +run.slice(6,8), +run.slice(8));
  const valid = new Date(init + minutes * 60000);
  topInfo.textContent = MODELS[S.model]?.label || S.model;
  const local = valid.toLocaleString('en-US', {
    weekday:'short', month:'short', day:'numeric', hour:'numeric',
    minute:valid.getMinutes() ? '2-digit' : undefined, timeZoneName:'short',
  });
  const lead = Math.floor(minutes/60) + (minutes%60 ? ':' + String(minutes%60).padStart(2,'0') : '');
  const meta = document.createElement('small');
  meta.textContent = ` ${+run.slice(4,6)}/${+run.slice(6,8)} ${run.slice(8)}Z run · F+${lead}${modelRunIsOld(run,S.model)?' · Older run':''}`;
  scrubLabel.textContent = local;
  scrubLabel.append(meta);

  updatePill(`${MODELS[S.model]?.label || S.model} / ${paramLabel(S.param)}`);
  syncMobileUrl();

}


// ═══════════════════════════════════════════════════════════════
// SATELLITE
// ═══════════════════════════════════════════════════════════════

async function initSatellite() {
  syncSatelliteSelection();
  selectorPill.classList.remove('hidden');
  scrubberWrap?.classList.remove('hidden');
  updatePill(satPillLabel());
  legendBar.classList.add('hidden');
  clearOverlay();
  showCounties(false);
  if (S.satScope === 'national') {
    leafletMap.setView(DEFAULT_CENTER, DEFAULT_ZOOM, { animate: true });
  } else {
    S.satAutoFitPending = true;
  }
  await loadSatFrames();
}

async function loadSatFrames() {
  const requestId = beginMobileDataLoad();
  S.satFrames = [];
  try {
    // API returns a bare array of frame objects
    const regionQuery = S.satRegion ? `?region=${encodeURIComponent(S.satRegion)}` : '';
    const frames = await api(`/api/satellite/frames/${S.sat}/${S.satProduct}${regionQuery}`);
    if (!isCurrentMobileRequest(requestId, 'satellite')) return;
    S.satFrames = Array.isArray(frames) ? frames : (frames.frames || []);
    if (!S.satFrames.length) { showMobileDataMessage('No satellite frames available'); return; }
    S.satIdx = 0;
    if (mobileSharedFramePending && MOBILE_SHARED_CONFIG.view === 'satellite') {
      const sharedIdx = S.satFrames.findIndex((frame) => String(frame.timestamp) === mobileSharedFramePending);
      if (sharedIdx >= 0) S.satIdx = sharedIdx;
      mobileSharedFramePending = null;
    }
    const scale = window.ViewerUI.satLegendKeys[S.satProduct];
    if (scale) updateLegend(scale);
    setupScrubber(S.satFrames.length, S.satIdx);
    showSatFrame();
  } catch {
    if (isCurrentMobileRequest(requestId, 'satellite')) showMobileDataMessage('Unable to load satellite imagery');
  }
}

function showSatFrame() {
  const f = S.satFrames[S.satIdx];
  if (!f) return;
  const b = f.bounds;
  const bounds = b ? [[b.south, b.west], [b.north, b.east]] : [[15, -145], [58, -50]];
  window.ViewerUI.frames.show(S.satIdx, src => setImageOverlay(src, bounds));
  topInfo.textContent = document.documentElement.dataset.ui === 'v4' ? S.sat.toUpperCase() : satTopInfo();
  scrubLabel.textContent = formatTs(f.timestamp);
  if (S.satAutoFitPending && b) {
    S.satAutoFitPending = false;
    leafletMap.flyToBounds(bounds, {
      paddingTopLeft: [18, 72],
      paddingBottomRight: [18, 128],
      duration: 0.9,
      maxZoom: 6.5,
    });
  }
  syncMobileUrl();
}

// ═══════════════════════════════════════════════════════════════
// RADAR
// ═══════════════════════════════════════════════════════════════

async function initRadar() {
  selectorPill.classList.remove('hidden');
  scrubberWrap?.classList.remove('hidden');
  updatePill(`${S.radarSite} / ${radarLabel(S.radarProduct)}`);
  clearOverlay();
  showCounties(true);
  startLocationWatch();
  const requestId = beginMobileDataLoad();
  const site = S.radarSite;
  await fetchRadarTilts(site);
  if (!isCurrentMobileRequest(requestId, 'radar') || site !== S.radarSite) return;
  await loadRadarFrames();
  if (S.tab !== 'radar') return;

}

function initSurface() {
  selectorPill.classList.add('hidden');
  legendBar.classList.add('hidden');
  scrubberWrap?.classList.remove('hidden');
  clearOverlay();
  showCounties(true);
  leafletMap.setView(DEFAULT_RADAR_CENTER, DEFAULT_RADAR_ZOOM, { animate: true });
  topInfo.textContent = 'Surface';
  return loadSurfaceHistory();
}

async function loadSurfaceHistory() {
  const requestId = beginMobileDataLoad();
  S.surfaceFrames = [];
  try {
    const data = await api('/api/surface/history?hours=3');
    if (!isCurrentMobileRequest(requestId, 'surface')) return;
    S.surfaceFrames = Array.isArray(data.frames) ? data.frames : [];
    if (!S.surfaceFrames.length) {
      topInfo.textContent = 'No surface history';
      scrubLabel.textContent = '--';
      scrubFrameCount.textContent = '';
      return;
    }
    S.surfaceIdx = S.surfaceFrames.length - 1;
    setupScrubber(S.surfaceFrames.length, S.surfaceIdx);
    if (typeof SurfaceObs !== 'undefined') {
      SurfaceObs.show({ autoRefresh: false });
    }
    showSurfaceFrame(S.surfaceIdx);
  } catch {
    if (isCurrentMobileRequest(requestId, 'surface')) showMobileDataMessage('Unable to load surface observations');
  }
}

function showSurfaceFrame(idx) {
  const frame = S.surfaceFrames[idx];
  if (!frame?.generated) return;
  const requestId = ++mobileSurfaceRequestId;
  window.ViewerUI.frames.show(idx, async src => {
    try {
      const payload = await (await fetch(src)).json();
      if (S.tab !== 'surface' || requestId !== mobileSurfaceRequestId) return;
      S.surfaceIdx = idx;
      if (typeof SurfaceObs !== 'undefined') SurfaceObs.setPayload(payload);
      topInfo.textContent = 'Surface';
      scrubLabel.textContent = formatTs(new Date(frame.generated * 1000).toISOString());
      syncMobileUrl();
    } catch {
      if (S.tab === 'surface' && requestId === mobileSurfaceRequestId) {
        pause();
        showMobileDataMessage('Unable to load this observation frame');
      }
    }
  });
}

async function fetchRadarTilts(site) {
  try {
    const data = await api(`/api/radar/tilts/${site}`);
    if (S.tab !== 'radar' || site !== S.radarSite) return;
    const rawTilts = Array.isArray(data) ? data : data?.tilts;
    if (Array.isArray(rawTilts) && rawTilts.length) {
      const available = rawTilts
        .map(Number)
        .filter((t) => Number.isFinite(t) && t >= 0.3)
        .sort((a, b) => a - b);
      if (!available.length) return;
      const selected = [];
      const seen = new Set();
      for (const target of MOBILE_PREFERRED_RADAR_TILTS) {
        let best = null;
        let bestDiff = Infinity;
        for (const tilt of available) {
          const diff = Math.abs(tilt - target);
          if (diff < bestDiff) {
            best = tilt;
            bestDiff = diff;
          }
        }
        if (best != null && !seen.has(best)) {
          seen.add(best);
          selected.push(best);
        }
      }
      if (!seen.has(available[0])) {
        selected.unshift(available[0]);
      }
      S.radarTilts = selected.sort((a, b) => a - b);
      // Reset to 0.5 if current tilt isn't available
      if (!S.radarTilts.includes(S.radarTilt)) {
        S.radarTilt = S.radarTilts[0];
      }
      if (S.tab === 'radar' && !bottomSheet.classList.contains('hidden')) {
        buildRadarSheet();
      }
    }
  } catch { if (S.tab === 'radar' && site === S.radarSite) S.radarTilts = [0.5]; }
}

let _radarAutoRefreshTimer = null;

function useRenderedRadarTilt(frame) {
  if (!frame?.png_path || !Number.isFinite(frame.tilt)) return;
  S.radarTilt = frame.tilt;
  if (!S.radarTilts.includes(frame.tilt)) S.radarTilts.push(frame.tilt);
  S.radarTilts.sort((a, b) => a - b);
  if (!bottomSheet.classList.contains('hidden')) buildRadarSheet();
}

async function loadRadarFrames() {
  const requestId = beginMobileDataLoad();
  const { radarSite: site, radarProduct: product, radarTilt: tilt } = S;
  const isCurrent = () => isCurrentMobileRequest(requestId, 'radar');
  S.radarFrames = [];
  try {
    let frames = await api(`/api/radar/frames/${site}/${product}?tilt=${tilt}`);
    if (!isCurrent()) return;
    frames = Array.isArray(frames) ? frames : (frames.frames || []);
    if (!frames.length || tilt > 0.65) {
      const frame = await api(`/api/radar/render/${site}/${product}/${tilt}`, { timeoutMs: 60_000 });
      if (!isCurrent()) return;
      useRenderedRadarTilt(frame);
      frames = frame?.png_path ? [frame] : [];
    }
    S.radarFrames = frames;
    if (!frames.length) { showMobileDataMessage('No radar frames available'); return; }
    S.radarIdx = frames.length - 1;
    const latestFrameTilt = Number(frames[S.radarIdx]?.tilt);
    if (tilt <= 0.65 && Number.isFinite(latestFrameTilt)) {
      S.radarTilt = latestFrameTilt;
      if (!bottomSheet.classList.contains('hidden')) buildRadarSheet();
    }
    if (mobileSharedFramePending && MOBILE_SHARED_CONFIG.view === 'radar') {
      const sharedIdx = frames.findIndex((frame) => String(frame.timestamp) === mobileSharedFramePending);
      if (sharedIdx >= 0) S.radarIdx = sharedIdx;
      mobileSharedFramePending = null;
    }
    setupScrubber(frames.length, S.radarIdx);
    showRadarFrame(!mobileSharedMapPending);
    startRadarAutoRefresh();
    const legend = RADAR_PRODUCTS.find((p) => p.id === product)?.legend;
    if (legend) updateLegend(legend);
  } catch {
    if (isCurrent()) showMobileDataMessage('No radar data available. Select a product to retry.');
  }
}

function startRadarAutoRefresh() {
  stopRadarAutoRefresh();
  _radarAutoRefreshTimer = setInterval(refreshRadarFrames, 30_000);
}

function stopRadarAutoRefresh() {
  if (_radarAutoRefreshTimer) { clearInterval(_radarAutoRefreshTimer); _radarAutoRefreshTimer = null; }
}

async function refreshRadarFrames() {
  if (document.hidden) return;
  if (S.tab !== 'radar') { stopRadarAutoRefresh(); return; }
  const requestId = mobileDataRequestId;
  try {
    const frames = await api(`/api/radar/frames/${S.radarSite}/${S.radarProduct}?tilt=${S.radarTilt}`);
    if (!isCurrentMobileRequest(requestId, 'radar')) return;
    let newFrames = Array.isArray(frames) ? frames : (frames.frames || []);
    if (S.radarTilt > 0.65) {
      const frame = await api(`/api/radar/render/${S.radarSite}/${S.radarProduct}/${S.radarTilt}`, { timeoutMs: 60_000 });
      if (!isCurrentMobileRequest(requestId, 'radar')) return;
      useRenderedRadarTilt(frame);
      newFrames = frame?.png_path ? [frame] : [];
    }
    if (!newFrames.length) return;

    const wasAtEnd = S.radarIdx >= S.radarFrames.length - 1;
    const oldLatest = S.radarFrames.length ? S.radarFrames[S.radarFrames.length - 1]?.timestamp : null;
    const newLatest = newFrames[newFrames.length - 1]?.timestamp;

    if (newLatest === oldLatest && newFrames.length === S.radarFrames.length) return;

    const selectedTimestamp = S.radarFrames[S.radarIdx]?.timestamp;
    S.radarFrames = newFrames;
    S.radarIdx = wasAtEnd ? newFrames.length - 1 : Math.max(0, newFrames.findIndex((frame) => frame.timestamp === selectedTimestamp));
    setupScrubber(newFrames.length, S.radarIdx);
    showRadarFrame(false);
  } catch {}
}

let radarLegendPaletteVersion = null;

function showRadarFrame(fitBounds) {
  const f = S.radarFrames[S.radarIdx];
  if (!f) return;
  if (radarLegendPaletteVersion !== (f.palette_version || 1)) {
    radarLegendPaletteVersion = f.palette_version || 1;
    const product = RADAR_PRODUCTS.find(p => p.id === S.radarProduct);
    if (product) updateLegend(product.legend);
  }
  const b = f.bounds;
  const bounds = b ? [[b.south, b.west], [b.north, b.east]] : [[20, -130], [55, -65]];
  window.ViewerUI.frames.show(S.radarIdx, src => setImageOverlay(src, bounds));
  topInfo.textContent = document.documentElement.dataset.ui === 'v4' ? S.radarSite : `${S.radarSite} ${radarLabel(S.radarProduct)}`;
  scrubLabel.textContent = formatTs(f.timestamp);

  // Fly to radar site center
  if (fitBounds && b) {
    leafletMap.flyTo([b.center_lat, b.center_lon], 7, { duration: 1 });
  }
  syncMobileUrl();
}

// ═══════════════════════════════════════════════════════════════
// Shared overlay & scrubber
// ═══════════════════════════════════════════════════════════════

function overlayBoundsMatch(layer, bounds) {
  if (!layer || !bounds) return false;
  const toCoords = (b) => {
    if (!b) return null;
    if (typeof b.getSouth === 'function') return [b.getSouth(), b.getWest(), b.getNorth(), b.getEast()];
    if (Array.isArray(b) && b.length === 2 && Array.isArray(b[0]) && Array.isArray(b[1])) {
      return [Number(b[0][0]), Number(b[0][1]), Number(b[1][0]), Number(b[1][1])];
    }
    return null;
  };
  const current = toCoords(layer.getBounds?.() || layer._bounds);
  const next = toCoords(bounds);
  if (!current || !next) return false;
  return current.every((val, idx) => Number.isFinite(val) && Number.isFinite(next[idx]) && Math.abs(val - next[idx]) <= 1e-6);
}

function setImageOverlay(url, bounds) {
  if (!bounds) return;
  const vector = !!window.PressureContours?.isUrl(url);
  if (!vector) url = window.ViewerUI.frames.source(url);
  if (S.overlayLayer && !!S.overlayLayer.isPressureContours !== vector) {
    leafletMap.removeLayer(S.overlayLayer);
    S.overlayLayer = null;
  }
  if (S.overlayLayer) {
    S.overlayLayer.setUrl(url);
    if (!overlayBoundsMatch(S.overlayLayer, bounds)) S.overlayLayer.setBounds(bounds);
  } else if (vector) {
    S.overlayLayer = window.PressureContours.layer(url).addTo(leafletMap);
  } else {
    const create = S.tab === 'models' ? window.ViewerUI.modelOverlay : L.imageOverlay;
    S.overlayLayer = create(url, bounds, {
      opacity: 1, pane: 'wxOverlay', crossOrigin: true,
    }).addTo(leafletMap);
  }
  // Hide broken-image icon if the file doesn't exist; show again on success
  const el = S.overlayLayer.getElement?.();
  if (el && !vector && S.tab !== 'models') {
    el.classList.toggle('radar-overlay', S.tab === 'radar');
    el.onerror = () => { el.style.visibility = 'hidden'; };
    el.onload  = () => { el.style.visibility = ''; };
  }
}

let _countiesEnabled = true;
const COUNTY_MIN_ZOOM = 6;

function showCounties(enable) {
  _countiesEnabled = enable;
  _updateCountyVisibility();
}

let _countiesLoadStarted = false;

async function _loadCountyData() {
  _countiesLoadStarted = true;
  try {
    const resp = await fetch(`${BASE}/static/boundaries_counties.json`);
    if (!resp.ok) return;
    const countiesData = await resp.json();
    const cOutline = L.geoJSON(countiesData, {
      pane: 'boundaryPane',
      style: { color: '#000', weight: 0.85, fillOpacity: 0, opacity: 0.14, interactive: false },
    });
    const cLine = L.geoJSON(countiesData, {
      pane: 'boundaryPane',
      style: { color: '#fff', weight: 0.22, fillOpacity: 0, opacity: 0.16, interactive: false },
    });
    S.countyLayers = [cOutline, cLine];
    _updateCountyVisibility();
  } catch {}
}

function _updateCountyVisibility() {
  const show = _countiesEnabled && leafletMap.getZoom() >= COUNTY_MIN_ZOOM;
  if (show && !_countiesLoadStarted) _loadCountyData();
  S.countyLayers.forEach((l) => {
    if (show) { if (!leafletMap.hasLayer(l)) leafletMap.addLayer(l); }
    else { if (leafletMap.hasLayer(l)) leafletMap.removeLayer(l); }
  });
}

function clearOverlay() {
  window.ViewerUI?.frames?.clear();
  if (S.overlayLayer) { leafletMap.removeLayer(S.overlayLayer); S.overlayLayer = null; }
}

function clearAlerts() {
  if (S.alertsLayer) { leafletMap.removeLayer(S.alertsLayer); S.alertsLayer = null; }
  if (S.spcLayer) { leafletMap.removeLayer(S.spcLayer); S.spcLayer = null; }
  if (S.mcdLayer) { leafletMap.removeLayer(S.mcdLayer); S.mcdLayer = null; }
}

function toggleSPC() {
  S.spcOn = !S.spcOn;
  S.alertsOn = S.spcOn;
  $('spcToggle').classList.toggle('on', S.spcOn);
  if (S.spcOn) {
    loadAlerts();
    loadSPC();
    loadMCDs();
  } else {
    if (S.alertsLayer) { leafletMap.removeLayer(S.alertsLayer); S.alertsLayer = null; }
    if (S.spcLayer) { leafletMap.removeLayer(S.spcLayer); S.spcLayer = null; }
    if (S.mcdLayer) { leafletMap.removeLayer(S.mcdLayer); S.mcdLayer = null; }
  }
}

function toggleChasers() {
  S.chasersOn = !S.chasersOn;
  $('chaserToggle').classList.toggle('on', S.chasersOn);
  if (S.chasersOn) {
    loadChasers();
  } else {
    clearChasers();
  }
}

async function loadChasers() {
  if (document.hidden) return;
  try {
    const data = await api('/api/spotters?max_age_min=1440&moving_only=false');
    if (S.chaserLayer) { leafletMap.removeLayer(S.chaserLayer); S.chaserLayer = null; }
    if (S.featuredChaserLayer) { leafletMap.removeLayer(S.featuredChaserLayer); S.featuredChaserLayer = null; }
    if (!data.features || !data.features.length) return;

    // Separate featured from regular
    const namesLower = FEATURED_CHASERS.map(n => n.toLowerCase());
    const featured = [];
    const regular = [];
    for (const f of data.features) {
      const name = (f.properties?.name || '').toLowerCase();
      if (namesLower.some(n => name.includes(n))) {
        featured.push(f);
      } else {
        regular.push(f);
      }
    }

    // Regular chasers — small red dots
    if (regular.length) {
      S.chaserLayer = L.geoJSON({ type: 'FeatureCollection', features: regular }, {
        pane: 'chaserPane',
        interactive: true,
        pointToLayer: (feature, latlng) => L.circleMarker(latlng, {
          radius: 3,
          color: '#ff4444',
          weight: 1,
          fillColor: '#cc0000',
          fillOpacity: 0.85,
          interactive: true,
        }),
        onEachFeature: (f, layer) => {
          const p = f.properties || {};
          layer.bindPopup('<b>' + (p.name || 'Spotter') + '</b>' + (p.status ? '<br>' + p.status : ''), { maxWidth: 240 });
        },
      }).addTo(leafletMap);
    }

    // Featured chasers — pulsing cyan dots
    if (featured.length) {
      S.featuredChaserLayer = L.geoJSON({ type: 'FeatureCollection', features: featured }, {
        pane: 'featuredChaserPane',
        interactive: true,
        pointToLayer: (feature, latlng) => {
          return L.marker(latlng, {
            pane: 'featuredChaserPane',
            icon: L.divIcon({
              className: 'featured-chaser-icon',
              html: '<div class="featured-chaser-pulse"></div><div class="featured-chaser-dot"></div>',
              iconSize: [14, 14],
              iconAnchor: [7, 7],
            }),
          });
        },
        onEachFeature: (f, layer) => {
          const p = f.properties || {};
          layer.bindPopup('<b style="color:var(--accent);">' + (p.name || 'Chaser') + '</b>' + (p.status ? '<br>' + p.status : ''), { maxWidth: 240 });
        },
      }).addTo(leafletMap);
    }
  } catch (e) {
    console.error('Failed to load chasers:', e);
  }
}

function clearChasers() {
  if (S.chaserLayer) { leafletMap.removeLayer(S.chaserLayer); S.chaserLayer = null; }
  if (S.featuredChaserLayer) { leafletMap.removeLayer(S.featuredChaserLayer); S.featuredChaserLayer = null; }
}

function setupScrubber(count, idx) {
  scrubSlider.max = Math.max(0, count - 1);
  scrubSlider.value = idx;
  scrubSlider.disabled = count < 2;
  playBtn.disabled = count < 2;
  if (count) {
    const urls = Array.from({length: count}, (_, i) => frameUrl(i));
    window.ViewerUI.frames.plan(urls, idx, scrubFrameCount, scrubSlider, S.tab);
  }
}

function onScrub(event) {
  if (event && S.isPlaying) pause();
  const idx = window.ViewerUI.frames.clamp(Number(scrubSlider.value));
  scrubSlider.value = idx;
  if (S.tab === 'home')       { S.homeIdx = idx; showHomeFrame(); }
  else if (S.tab === 'models') {
    S.fxx = S.fxxList[idx] ?? 0;
    showModelFrame();
  }
  else if (S.tab === 'satellite') { S.satIdx = idx; showSatFrame(); }
  else if (S.tab === 'radar')     { S.radarIdx = idx; showRadarFrame(false); }
  else if (S.tab === 'surface')   { showSurfaceFrame(idx); }
  syncMobileUrl();
}

function togglePlay() {
  S.isPlaying ? pause() : play();
}

function play() {
  if (playBtn.disabled || S.isPlaying) return;
  playBtn.setAttribute('aria-label', 'Pause animation');
  S.isPlaying = true;
  playIcon.classList.add('hidden');
  pauseIcon.classList.remove('hidden');
  advance();
}

function pause() {
  playBtn.setAttribute('aria-label', 'Play animation');
  S.isPlaying = false;
  playIcon.classList.remove('hidden');
  pauseIcon.classList.add('hidden');
  if (S.playTimer) { clearTimeout(S.playTimer); S.playTimer = null; }
}

function advance() {
  if (!S.isPlaying) return;
  const idx = window.ViewerUI.frames.next(Number(scrubSlider.value));
  if (idx === null) {
    S.playTimer = setTimeout(advance, 50);
    return;
  }
  const frameDelay = SPEEDS[S.speedIdx].ms * (S.tab === 'surface' ? 3 : 1);
  const delay = idx === Number(scrubSlider.max) ? Math.max(1000, frameDelay * 1.75) : frameDelay;
  scrubSlider.value = idx;
  onScrub();
  S.playTimer = setTimeout(advance, delay);
}

function cycleSpeed() {
  S.speedIdx = (S.speedIdx + 1) % SPEEDS.length;
  const btn = $('speedBtn');
  btn.textContent = SPEEDS[S.speedIdx].label;
  btn.classList.toggle('fast', S.speedIdx > 0);
}

// ═══════════════════════════════════════════════════════════════
// Legend
// ═══════════════════════════════════════════════════════════════

async function updateLegend(param) {
  const requestId = ++mobileLegendRequestId;
  const paletteQuery = S.tab === 'radar' ? `?radar_palette_version=${S.radarFrames[S.radarIdx]?.palette_version || 1}`
    : S.tab === 'home' ? '?radar_palette_version=1'
    : S.tab === 'models' && S.paletteVersion ? `?palette_version=${S.paletteVersion}` : '';
  try {
    const legacy = S.tab === 'models' && S.vectorAvailability?._legacy_snow && param.startsWith('kuchera_');
    const legacyQuery = legacy ? (paletteQuery ? '&' : '?') + 'legacy_snow=1' : '';
    const data = await api(`/api/legend/${param}${paletteQuery}${legacyQuery}`);
    if (requestId !== mobileLegendRequestId) return;
    const title = (S.tab === 'models' && window.ViewerUI.experimentalSnowLabel(S.model, param))
      || data.label || paramLabel(param);
    $('legendLabel').textContent = `${title}${data.unit && data.unit !== ':1' && !title.includes(data.unit) ? ` · ${data.unit}` : ''}`;
    const note = $('legendNote');
    note.dataset.annotation = data.annotation || '';
    note.textContent = S.tab === 'models'
      ? window.ViewerUI.modelNote(S.model, param, S.fxx, note.dataset.annotation)
      : note.dataset.annotation;
    legendCanvas.hidden = Boolean(data.contour_only);
    legendTicks.hidden = Boolean(data.contour_only);
    if ((!data.stops || !data.stops.length) && !data.contour_only) { legendBar.classList.add('hidden'); return; }
    legendBar.classList.remove('hidden');

    const ctx = legendCanvas.getContext('2d');
    ctx.clearRect(0, 0, legendCanvas.width, legendCanvas.height);
    if (data.discrete && data.bounds?.length > 1 && data.colors?.length) {
      window.ViewerUI.paintLegendBands(ctx, legendCanvas, data.colors);
    } else {
      const grad = ctx.createLinearGradient(0, 0, legendCanvas.width, 0);
      for (const stop of data.stops) grad.addColorStop(stop.pos, stop.color);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, legendCanvas.width, legendCanvas.height);
    }

    legendTicks.innerHTML = '';
    // Category names sit mid-band, so none of them is pinned to a bar edge.
    legendTicks.classList.toggle('centered', Boolean(data.categories?.length));
    legendTicks.style.minHeight = '';
    const ticks = data.tick_vals?.length ? data.tick_vals
      : Array.from({length: 5}, (_, i) => data.vmin + (data.vmax - data.vmin) * i / 4);
    ticks.forEach((v, i) => {
      const sp = document.createElement('span');
      sp.style.left = `${window.ViewerUI.legendPosition(data, v) * 100}%`;
      sp.textContent = data.tick_labels?.[i] ?? Number(v.toFixed(data.discrete || Math.abs(data.vmax - data.vmin) < 5 ? 2 : 0));
      legendTicks.appendChild(sp);
    });
    keepCenteredTicksInside(legendTicks);
  } catch { if (requestId === mobileLegendRequestId) legendBar.classList.add('hidden'); }
}

/**
 * Keep centred category labels inside the bar and apart: a label that would
 * crowd its neighbour wraps within its own band, and one that would run past
 * either end of the bar is nudged back inside it.
 */
function keepCenteredTicksInside(container) {
  if (!container.classList.contains('centered')) return;
  const box = container.getBoundingClientRect();
  if (!box.width) return;
  const band = box.width / container.children.length;
  let prevRight = -Infinity;
  const inside = (r) => (r.right > box.right ? box.right - r.right : r.left < box.left ? box.left - r.left : 0);
  for (const span of container.children) {
    let r = span.getBoundingClientRect();
    let shift = inside(r);
    if (r.left + shift < prevRight + 8) {
      span.style.whiteSpace = 'normal';
      span.style.width = `${band - 8}px`;
      span.style.textAlign = 'center';
      r = span.getBoundingClientRect();
      shift = inside(r);
      // Labels are absolutely positioned, so make room for the extra line.
      container.style.minHeight = `${Math.ceil(r.bottom - box.top)}px`;
    }
    if (shift) span.style.transform = `translateX(calc(-50% + ${shift}px))`;
    prevRight = r.right + shift;
  }
}

// ═══════════════════════════════════════════════════════════════
// Map tap → value query (models only)
// ═══════════════════════════════════════════════════════════════

let _valueAbort = null;
let _gridMarker = null;

function clearMobilePoint() {
  _valueAbort?.abort();
  _gridMarker?.remove();
  _gridMarker = null;
  topValue.textContent = '';
  topValue.title = '';
  if (topValue.dataset) delete topValue.dataset.cell;
}

async function onMapTap(e) {
  if (S.tab !== 'models' || !S.runId || S.fxx == null) return;
  clearMobilePoint();
  const { model, runId, fxx, param } = S;
  const { lat, lng } = e.latlng;
  const controller = _valueAbort = new AbortController();
  topValue.textContent = '…';
  const point = await window.ViewerUI.modelPoint(BASE, model, runId, fxx, param,
    lat, lng, controller.signal).catch(() => null);
  if (controller.signal.aborted || S.tab !== 'models' || model !== S.model ||
      runId !== S.runId || fxx !== S.fxx || param !== S.param) return;
  topValue.textContent = point?.summary || 'No grid value';
  topValue.title = point ? `${point.label} · ${point.provenance}` : '';
  _gridMarker = window.ViewerUI.gridMarker(leafletMap, point);
  if (point) {
    topValue.dataset.cell = point.source === 'grib'
      ? `Grid ${point.grid_lat.toFixed(2)}°, ${point.grid_lon.toFixed(2)}° · ${point.valid_time.slice(11)}`
      : point.provenance;
  }
}

// ═══════════════════════════════════════════════════════════════
// Bottom sheet
// ═══════════════════════════════════════════════════════════════

let sheetCloseTimer = null;

function openSheet() {
  clearTimeout(sheetCloseTimer);
  selectorPill.setAttribute('aria-expanded', 'true');
  if (S.tab === 'models')         buildModelSheet();
  else if (S.tab === 'satellite') buildSatSheet();
  else if (S.tab === 'radar')     buildRadarSheet();
  else if (S.tab === 'home')      return;

  sheetBackdrop.classList.remove('hidden');
  bottomSheet.classList.remove('hidden');
  requestAnimationFrame(() => {
    sheetBackdrop.classList.add('visible');
    bottomSheet.classList.add('visible');
  });
}

function closeSheet() {
  clearTimeout(sheetCloseTimer);
  selectorPill.setAttribute('aria-expanded', 'false');
  bottomSheet.classList.remove('visible');
  sheetBackdrop.classList.remove('visible');
  sheetCloseTimer = setTimeout(() => {
    bottomSheet.classList.add('hidden');
    sheetBackdrop.classList.add('hidden');
  }, 300);
}

function formatMobileRunId(runId) {
  if (runId && runId.length === 10) {
    const mm = runId.slice(4,6), dd = runId.slice(6,8), hh = runId.slice(8,10);
    return `${mm}/${dd} ${hh}Z`;
  }
  return runId || '';
}

function modelSupportsParam(model, param) {
  return !param?.models?.length || param.models.includes(model);
}

function paramGroupFor(id) {
  return PARAMS.find((group) => group.items.some((item) => item.id === id)) || null;
}

function modelGroupIsOpen(groupId) {
  if (Object.prototype.hasOwnProperty.call(S.modelParamGroupsOpen, groupId)) {
    return !!S.modelParamGroupsOpen[groupId];
  }
  const activeGroup = paramGroupFor(S.param);
  return groupId === 'surface' || groupId === 'precip' || activeGroup?.id === groupId;
}

function ensureActiveModelGroupOpen() {
  const activeGroup = paramGroupFor(S.param);
  if (activeGroup) S.modelParamGroupsOpen[activeGroup.id] = true;
}

const MOBILE_PARAM_EQUIVALENTS = {
  mlcape: ['cape_ml', 'mucape', 'cape', 'cape_surface'],
  cape_ml: ['mlcape', 'mucape', 'cape', 'cape_surface'],
  cape: ['cape_surface', 'mlcape', 'cape_ml', 'mucape'],
  cape_surface: ['cape', 'mlcape', 'cape_ml', 'mucape'],
  mucape: ['mlcape', 'cape_ml', 'cape', 'cape_surface'],
  mlcin: ['cin_ml', 'mucin', 'cin', 'cin_surface'],
  cin_ml: ['mlcin', 'mucin', 'cin', 'cin_surface'],
  cin: ['cin_surface', 'mlcin', 'cin_ml', 'mucin'],
  cin_surface: ['cin', 'mlcin', 'cin_ml', 'mucin'],
  mucin: ['mlcin', 'cin_ml', 'cin', 'cin_surface'],
  precip: ['precip_6h', 'precip_12h'],
  precip_6h: ['precip', 'precip_12h'],
  mslp: ['psfc'],
  psfc: ['mslp'],
  snowfall: ['kuchera_12hr', 'snow_depth'],
  kuchera_12hr: ['snowfall', 'snow_depth'],
};

function firstSupportedModelParam(model, preferred) {
  const flatItems = PARAMS.flatMap((group) => group.items);
  if (preferred) {
    const preferredDef = flatItems.find((item) => item.id === preferred);
    if (preferredDef && modelSupportsParam(model, preferredDef)) return preferred;
    for (const alt of (MOBILE_PARAM_EQUIVALENTS[preferred] || [])) {
      const altDef = flatItems.find((item) => item.id === alt);
      if (altDef && modelSupportsParam(model, altDef)) return alt;
    }
  }
  for (const group of PARAMS) {
    const match = group.items.find((item) => modelSupportsParam(model, item));
    if (match) return match.id;
  }
  return 'temp_2m';
}

function buildModelSheet() {
  let html = '<div class="sheet-section"><div class="sheet-section-title">Model</div><div class="sheet-chips">';
  for (const [id, m] of Object.entries(MODELS)) {
    html += `<button type="button" class="chip${S.model===id?' active':''}" data-model="${id}">${m.label}</button>`;
  }
  html += '</div></div>';

  // Run selector
  if (S.modelRuns.length > 0) {
    html += '<div class="sheet-section"><label class="sheet-section-title" for="mobileRunSelect">Run (UTC)</label><select id="mobileRunSelect" class="sheet-run-select">';
    for (const r of S.modelRuns) {
      const rid = r.run_id || r;
      const isActive = rid === S.runId;
      const status = window.ViewerUI.runStatus(r, modelRunIsOld(rid, S.model));
      html += `<option value="${rid}"${isActive ? ' selected' : ''}>${formatMobileRunId(rid)} · ${status}</option>`;
    }
    html += '</select></div>';
  }

  // QMD may arrive later than the rest of a new blend.
  const blendReady = S.model === 'nbm' && S.runId && Object.keys(S.modelAvailability).length;
  const available = (item) => modelSupportsParam(S.model, item)
    && (!blendReady || S.modelAvailability[item.id]?.length);
  const favoriteItems = PARAMS.flatMap((group) => group.items).filter((item) => available(item) && window.ViewerUI.favorites.has(item.id));
  if (favoriteItems.length) {
    html += '<div class="sheet-section sheet-favorites"><div class="sheet-section-title">Favorites</div><div class="sheet-list">';
    for (const item of favoriteItems) html += mobileProductRow(item);
    html += '</div></div>';
  }

  html += '<label class="sheet-search-label" for="modelProductSearch">Find a product</label><input id="modelProductSearch" class="sheet-search" type="search" placeholder="Temperature, snow, helicity…" autocomplete="off">';
  for (const g of PARAMS) {
    const items = g.items.filter(available);
    if (!items.length) continue;
    const isOpen = modelGroupIsOpen(g.id);
    html += `<div class="sheet-accordion${isOpen ? ' open' : ''}" data-model-group="${g.id}">
      <button class="sheet-accordion-toggle" data-model-group-toggle="${g.id}" aria-expanded="${isOpen ? 'true' : 'false'}">
        <span>${g.group}</span>
        <svg class="sheet-accordion-chevron" width="14" height="14" viewBox="0 0 12 12" fill="none"><path d="M3.5 2.5l3 3-3 3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </button>
      <div class="sheet-accordion-body">
        <div class="sheet-list">`;
    for (const p of items) {
      html += mobileProductRow(p);
    }
    html += `</div>
      </div>
    </div>`;
  }
  sheetContent.innerHTML = html;

  $('modelProductSearch').addEventListener('input', filterMobileProducts);
  sheetContent.querySelectorAll('[data-favorite-toggle]').forEach((button) => {
    button.addEventListener('click', toggleMobileFavorite);
  });
  sheetContent.querySelectorAll('.chip[data-model]').forEach((el) => {
    el.addEventListener('click', () => {
      S.model = el.dataset.model;
      S.runId = null;
      S.modelRuns = [];
      S.modelAvailability = {};
      S.param = firstSupportedModelParam(S.model, S.param);
      ensureActiveModelGroupOpen();
      closeSheet();
      initModels();
    });
  });
  $('mobileRunSelect')?.addEventListener('change', function changeMobileRun(event) {
      closeSheet();
      loadRun(event.target.value);
  });
  sheetContent.querySelectorAll('[data-model-group-toggle]').forEach((el) => {
    el.addEventListener('click', () => {
      const groupId = el.dataset.modelGroupToggle;
      S.modelParamGroupsOpen[groupId] = !modelGroupIsOpen(groupId);
      buildModelSheet();
    });
  });
  sheetContent.querySelectorAll('.sheet-item[data-param]').forEach((el) => {
    el.addEventListener('click', () => {
      S.param = el.dataset.param;
      ensureActiveModelGroupOpen();
      closeSheet();
      updatePill(`${MODELS[S.model]?.label || S.model} / ${paramLabel(S.param)}`);
      loadRun(S.runId, S.isPlaying ? null : S.fxx);
    });
  });
}

/** Separate the product action and favorite action into two touch targets. */
function mobileProductRow(product) {
  const saved = window.ViewerUI.favorites.has(product.id);
  return `<div class="sheet-product-row"><button type="button" class="sheet-item${S.param===product.id?' active':''}" data-param="${product.id}">${paramLabel(product.id)}</button><button type="button" class="favorite-star" data-favorite-toggle="${product.id}" aria-pressed="${saved}" aria-label="${saved ? 'Remove' : 'Save'} ${paramLabel(product.id)} ${saved ? 'from' : 'to'} favorites">${saved ? '★' : '☆'}</button></div>`;
}

function toggleMobileFavorite(event) {
  const scroll = sheetContent.scrollTop;
  const query = $('modelProductSearch').value;
  window.ViewerUI.favorites.toggle(event.currentTarget.dataset.favoriteToggle);
  buildModelSheet();
  $('modelProductSearch').value = query;
  filterMobileProducts();
  sheetContent.scrollTop = scroll;
}

/** Filter product groups while preserving their original expanded state. */
function filterMobileProducts() {
  const query = $('modelProductSearch').value.trim().toLowerCase();
  sheetContent.querySelectorAll('[data-model-group]').forEach((group) => {
    let matches = 0;
    group.querySelectorAll('[data-param]').forEach((button) => {
      const visible = !query || button.textContent.toLowerCase().includes(query) || button.dataset.param.includes(query);
      button.hidden = !visible;
      const row = button.closest('.sheet-product-row');
      if (row) row.hidden = !visible;
      if (visible) matches++;
    });
    group.hidden = matches === 0;
    const open = query ? matches > 0 : modelGroupIsOpen(group.dataset.modelGroup);
    group.classList.toggle('open', open);
    group.querySelector('[aria-expanded]').setAttribute('aria-expanded', String(open));
  });
  const favorites = sheetContent.querySelector('.sheet-favorites');
  if (favorites) {
    favorites.querySelectorAll('.sheet-product-row').forEach((row) => {
      const button = row.querySelector('[data-param]');
      row.hidden = !!query && !button.textContent.toLowerCase().includes(query) && !button.dataset.param.includes(query);
    });
  }
}

function buildSatSheet() {
  const regional = S.satScope === 'regional';
  const regionLabel = SATELLITE_REGION_NAMES[S.satRegion] || 'Auto';
  const sourceLabel = satelliteSourceLabel(S.sat);

  let html = `<div class="sheet-note">
    <div class="sheet-note-title">Satellite View</div>
    <div class="sheet-note-text">${regional ? `${regionLabel} imagery auto-uses ${sourceLabel}.` : `${sourceLabel} national imagery with recent products from the desktop site.`}</div>
  </div>`;

  html += '<a class="atms-entry" href="/wx/static/atms.html" target="_blank" rel="noopener" aria-label="Microwave satellite, NOAA-20 and NOAA-21 ATMS. Opens in a new tab."><span><strong>Microwave satellite</strong><small>NOAA-20 &amp; NOAA-21 · ATMS</small></span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 17 17 7M7 7h10v10"/></svg></a>';
  html += '<div class="sheet-section"><div class="sheet-section-title">Coverage</div><div class="sheet-chips">';
  html += `<button type="button" class="chip${regional ? '' : ' active'}" data-sat-scope="national">National</button>`;
  html += `<button type="button" class="chip${regional ? ' active' : ''}" data-sat-scope="regional">Regional</button>`;
  html += '</div></div>';

  if (regional) {
    html += '<div class="sheet-section"><div class="sheet-section-title">Region</div><div class="sheet-chip-grid">';
    for (const [id, label] of Object.entries(SATELLITE_REGION_NAMES)) {
      html += `<button type="button" class="chip chip--grid${S.satRegion===id?' active':''}" data-sat-region="${id}">${label}</button>`;
    }
    html += '</div></div>';

    html += '<div class="sheet-section"><div class="sheet-section-title">Regional Product</div><div class="sheet-list">';
    for (const p of SAT_REGIONAL_PRODUCTS) {
      html += satSheetItem(p, S.satProduct === p.id, 'data-sat');
    }
    html += '</div></div>';
  } else {
    for (const g of SAT_PRODUCTS) {
      html += `<div class="sheet-section"><div class="sheet-section-title">${g.group}</div><div class="sheet-list">`;
      for (const p of g.items) {
        html += satSheetItem(p, S.satProduct === p.id, 'data-sat');
      }
      html += '</div></div>';
    }
  }
  sheetContent.innerHTML = html;

  sheetContent.querySelectorAll('.chip[data-sat-scope]').forEach((el) => {
    el.addEventListener('click', () => {
      const nextScope = el.dataset.satScope === 'regional' ? 'regional' : 'national';
      if (nextScope === S.satScope) return;
      S.satScope = nextScope;
      if (nextScope === 'regional') {
        S.satRegion = S.satRegion || SATELLITE_SCOPE_DEFAULTS.regional.region;
        if (!SAT_REGIONAL_PRODUCT_IDS.has(S.satProduct)) {
          S.satProduct = SATELLITE_SCOPE_DEFAULTS.regional.product;
        }
      } else {
        S.satRegion = '';
        if (!S.satProduct) S.satProduct = SATELLITE_SCOPE_DEFAULTS.national.product;
      }
      syncSatelliteSelection();
      buildSatSheet();
    });
  });

  sheetContent.querySelectorAll('.chip[data-sat-region]').forEach((el) => {
    el.addEventListener('click', () => {
      S.satRegion = el.dataset.satRegion || SATELLITE_SCOPE_DEFAULTS.regional.region;
      syncSatelliteSelection();
      buildSatSheet();
    });
  });

  sheetContent.querySelectorAll('.sheet-item[data-sat]').forEach((el) => {
    el.addEventListener('click', () => {
      S.satProduct = el.dataset.sat;
      syncSatelliteSelection();
      closeSheet();
      initSatellite();
    });
  });
}

function buildRadarSheet() {
  // Product chips first — always visible at top
  let html = '<div class="sheet-section"><div class="sheet-section-title">Product</div><div class="sheet-chips">';
  for (const p of RADAR_PRODUCTS) {
    html += `<button type="button" class="chip${S.radarProduct===p.id?' active':''}" data-rprod="${p.id}">${p.label}</button>`;
  }
  html += '</div></div>';

  // Tilt selector
  const tilts = S.radarTilts || [0.5];
  html += '<div class="sheet-section"><div class="sheet-section-title">Elevation Tilt</div><div class="sheet-chips">';
  for (const t of tilts) {
    html += `<button type="button" class="chip${S.radarTilt===t?' active':''}" data-tilt="${t}">${t.toFixed(1)}\u00B0</button>`;
  }
  html += '</div></div>';

  // Current site indicator + search below
  const cityName = RADAR_CITIES[S.radarSite] || S.radarSite;
  html += `<div class="sheet-section">
    <div class="sheet-section-title">Radar Site — ${S.radarSite} (${cityName})</div>
    <input class="sheet-search" type="text" placeholder="Search city, state, or radar ID..." id="radarSearch" autocomplete="off" autocorrect="off" autocapitalize="off">
    <div id="radarResults" class="sheet-list"></div>
  </div>`;
  sheetContent.innerHTML = html;

  const searchInput = $('radarSearch');
  const resultsDiv = $('radarResults');

  // Don't show full list by default — only when user types
  searchInput.addEventListener('input', () => {
    const q = searchInput.value.trim();
    if (q.length > 0) {
      showRadarSiteResults(resultsDiv, q);
    } else {
      resultsDiv.innerHTML = '';
    }
  });

  // Focus shows all sites
  searchInput.addEventListener('focus', () => {
    if (searchInput.value.trim().length === 0) {
      showRadarSiteResults(resultsDiv, '');
    }
  });

  // Handle direct 3-4 char radar ID entry
  searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      const v = searchInput.value.trim().toUpperCase();
      if (v.length >= 3 && v.length <= 4) {
        selectRadarSite(v.length === 3 ? 'K' + v : v);
      }
    }
  });

  sheetContent.querySelectorAll('.chip[data-rprod]').forEach((el) => {
    el.addEventListener('click', () => {
      S.radarProduct = el.dataset.rprod;
      closeSheet();
      initRadar();
    });
  });
  sheetContent.querySelectorAll('.chip[data-tilt]').forEach((el) => {
    el.addEventListener('click', () => {
      S.radarTilt = parseFloat(el.dataset.tilt);
      closeSheet();
      initRadar();
    });
  });
}

function showRadarSiteResults(container, query) {
  const q = query.toLowerCase();
  let matches = [];

  if (q.length === 0) {
    // Show all sites sorted by ID
    matches = Object.entries(RADAR_CITIES).map(([id, city]) => ({ id, city }));
  } else {
    // Search by site ID, city name, or full state name
    for (const [id, city] of Object.entries(RADAR_CITIES)) {
      const idMatch = id.toLowerCase().includes(q);
      const cityMatch = city.toLowerCase().includes(q);
      // Extract state abbrev from "City, ST" and resolve to full name
      const stAbbr = city.split(', ').pop();
      const fullState = ST[stAbbr] || '';
      const stateMatch = fullState && fullState.toLowerCase().includes(q);
      if (idMatch || cityMatch || stateMatch) {
        matches.push({ id, city, score: idMatch && cityMatch ? 0 : (idMatch ? 1 : (cityMatch ? 2 : 3)) });
      }
    }
    matches.sort((a, b) => (a.score - b.score) || a.city.localeCompare(b.city));
  }

  // Limit displayed results
  const show = matches.slice(0, 20);
  container.innerHTML = show.map((m) =>
    `<div class="sheet-item${S.radarSite===m.id?' active':''}" data-site="${m.id}">
      <span>${m.city}</span>
      <span class="item-sub">${m.id}</span>
    </div>`
  ).join('');

  container.querySelectorAll('.sheet-item[data-site]').forEach((el) => {
    el.addEventListener('click', () => selectRadarSite(el.dataset.site));
  });
}

function selectRadarSite(site) {
  S.radarSite = site;
  localStorage.setItem('wx_radar_site', site);
  closeSheet();
  initRadar();
}

// ═══════════════════════════════════════════════════════════════
// Radar site marker dots (clickable NEXRAD station locations)
// ═══════════════════════════════════════════════════════════════
let _radarSiteMarkerLayer = null;
let _radarSiteLocationsCache = null;
let _radarSiteBuildPromise = null;

async function buildRadarSiteMarkers() {
  if (_radarSiteMarkerLayer) return;
  if (!_radarSiteLocationsCache) {
    try {
      const resp = await fetch(`${BASE}/api/radar/sites`);
      if (resp.ok) {
        const data = await resp.json();
        _radarSiteLocationsCache = data.sites || {};
      }
    } catch (e) {
      console.log('Failed to fetch radar site locations:', e);
      return;
    }
  }
  if (!_radarSiteLocationsCache) return;

  _radarSiteMarkerLayer = L.layerGroup();
  for (const [siteId, info] of Object.entries(_radarSiteLocationsCache)) {
    if (!info.lat || !info.lon) continue;
    const radarIconSvg = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="10"/>
      <path d="M12 12l-7-7"/>
      <path d="M12 12a3 3 0 0 0-3-3"/>
      <path d="M12 12a7 7 0 0 0-7-7"/>
    </svg>`;
    const marker = L.marker([info.lat, info.lon], {
      icon: L.divIcon({
        html: radarIconSvg,
        className: 'radar-site-icon',
        iconSize: [18, 18],
        iconAnchor: [9, 9],
      }),
      interactive: true,
      pane: 'radarSitePane',
    });
    window.ViewerUI.stationMarker(marker, siteId, info.name, () => S.radarSite);
    marker.bindTooltip(`${siteId} – ${info.name || ''}`, {
      direction: 'top',
      offset: [0, -12],
      className: 'radar-site-tooltip',
    });
    marker.on('click', () => {
      selectRadarSite(siteId);
    });
    _radarSiteMarkerLayer.addLayer(marker);
  }
}

function showRadarSiteMarkers() {
  const pane = leafletMap?.getPane('radarSitePane');
  if (pane) pane.style.display = '';
  if (!leafletMap || !_radarSiteMarkerLayer) return;
  if (!leafletMap.hasLayer(_radarSiteMarkerLayer)) {
    _radarSiteMarkerLayer.addTo(leafletMap);
  }
}

function hideRadarSiteMarkers() {
  const pane = leafletMap?.getPane('radarSitePane');
  if (pane) pane.style.display = 'none';
}

// ═══════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════

function updatePill(text) { pillLabel.textContent = text; }

function satSheetItem(product, active, attrName) {
  const detail = product.detail ? `<span class="item-sub">${product.detail}</span>` : '';
  return `<button type="button" class="sheet-item${active ? ' active' : ''}" ${attrName}="${product.id}"><span>${product.label}</span>${detail}</button>`;
}

function paramLabel(id) {
  const experimental = window.ViewerUI?.experimentalSnowLabel?.(S.model, id);
  if (experimental) return experimental;
  if (S.vectorAvailability?._legacy_snow && id?.startsWith('kuchera_')) {
    return (id === 'kuchera_6hr' ? '6h' : '12h') + ' Variable-Ratio Snow';
  }
  for (const g of PARAMS) for (const p of g.items) if (p.id === id) return p.label;
  return id;
}

function satLabel(id) {
  for (const g of SAT_PRODUCTS) for (const p of g.items) if (p.id === id) return p.label;
  for (const p of SAT_REGIONAL_PRODUCTS) if (p.id === id) return p.label;
  return id;
}

function satelliteSourceLabel(id) {
  if (id === 'goes18') return 'GOES-18 West';
  return 'GOES-19 East';
}

function satPillLabel() {
  const region = S.satRegion ? ` / ${SATELLITE_REGION_NAMES[S.satRegion] || S.satRegion}` : '';
  return `${satelliteSourceLabel(S.sat)}${region} / ${satLabel(S.satProduct)}`;
}

function satTopInfo() {
  const region = S.satRegion ? ` • ${SATELLITE_REGION_NAMES[S.satRegion] || S.satRegion}` : '';
  return `${satelliteSourceLabel(S.sat)}${region}`;
}

function syncSatelliteSelection() {
  if (S.satScope === 'regional') {
    S.satRegion = S.satRegion || SATELLITE_SCOPE_DEFAULTS.regional.region;
    S.sat = SATELLITE_REGION_SOURCES[S.satRegion] || 'goes19';
    if (!SAT_REGIONAL_PRODUCT_IDS.has(S.satProduct)) {
      S.satProduct = SATELLITE_SCOPE_DEFAULTS.regional.product;
    }
    return;
  }
  S.satRegion = '';
  S.sat = 'goes19';
  if (!S.satProduct) {
    S.satProduct = SATELLITE_SCOPE_DEFAULTS.national.product;
  }
}

function radarLabel(id) {
  const p = RADAR_PRODUCTS.find((r) => r.id === id);
  return p ? p.label : id;
}

function formatTs(ts) {
  if (!ts) return '';
  try {
    ts = ts.replace(/^(\d{4})-(\d{3})T/, (_, year, day) => {
      return new Date(Date.UTC(Number(year), 0, Number(day))).toISOString().slice(0, 10) + 'T';
    });
    // Handle formats: "2026-03-17T00-36-18.2Z" or "20260317_003400"
    let d;
    if (ts.includes('T')) {
      // ISO-ish format — replace dashes in time portion
      d = new Date(ts.replace(/(\d{2})-(\d{2})-(\d{2}(?:\.\d+)?)Z?$/, '$1:$2:$3Z'));
    } else if (/^\d{8}_\d{6}$/.test(ts)) {
      // YYYYMMDD_HHMMSS
      const y = ts.slice(0,4), mo = ts.slice(4,6), dy = ts.slice(6,8);
      const h = ts.slice(9,11), mi = ts.slice(11,13), s = ts.slice(13,15);
      d = new Date(`${y}-${mo}-${dy}T${h}:${mi}:${s}Z`);
    } else {
      return ts;
    }
    if (isNaN(d)) return ts;
    return d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', hour12: true, timeZoneName: 'short' });
  } catch { return ts; }
}

// ═══════════════════════════════════════════════════════════════
// Sounding
// ═══════════════════════════════════════════════════════════════

async function loadMobileSounding(lat, lng) {
  if (!S.runId || S.fxx == null) return;
  S.soundingOpen = true;
  S.soundingPoint = { lat, lng };
  S.soundingData = null;
  const seq = ++S.soundingSeq;

  // Show panel with loading state
  if (soundingTitle) soundingTitle.textContent = `${lat.toFixed(3)}, ${lng.toFixed(3)}`;
  if (soundingMeta) soundingMeta.textContent = `${S.model.toUpperCase()} ${formatMobileRunId(S.runId)} F${String(S.fxx).padStart(2, '0')}`;
  if (soundingStatus) { soundingStatus.textContent = 'Loading sounding…'; soundingStatus.classList.remove('hidden', 'warn'); }
  if (soundingChartBox) soundingChartBox.innerHTML = '';
  if (soundingHodoBox) soundingHodoBox.innerHTML = '';
  if (soundingDiagBox) soundingDiagBox.innerHTML = '';
  if (soundingPanel) soundingPanel.classList.remove('hidden');

  try {
    const data = await api(`/api/sounding/${encodeURIComponent(S.model)}/${encodeURIComponent(S.runId)}/${S.fxx}?lat=${lat}&lon=${lng}`);
    if (seq !== S.soundingSeq) return;
    S.soundingData = data;
    if (soundingStatus) soundingStatus.classList.add('hidden');
    if (data.quality === 'sparse' && soundingStatus) {
      soundingStatus.textContent = 'Sparse profile — some standard levels missing.';
      soundingStatus.classList.remove('hidden');
      soundingStatus.classList.add('warn');
    }
    if (typeof renderMobileSkewT === 'function') renderMobileSkewT(soundingChartBox, data);
    if (typeof renderMobileHodograph === 'function') renderMobileHodograph(soundingHodoBox, data);
    if (typeof renderMobileSoundingDiag === 'function') renderMobileSoundingDiag(soundingDiagBox, data);
  } catch (err) {
    if (seq !== S.soundingSeq) return;
    if (soundingStatus) {
      soundingStatus.textContent = 'No sounding data available for this location/frame.';
      soundingStatus.classList.remove('hidden');
      soundingStatus.classList.add('warn');
    }
  }
}

function closeSounding() {
  S.soundingOpen = false;
  S.soundingSeq++;
  if (soundingPanel) soundingPanel.classList.add('hidden');
}

// ═══════════════════════════════════════════════════════════════
// Boot
// ═══════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', init);
