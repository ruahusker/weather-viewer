"""Overlay renderer — produces data-only WebP overlays for Leaflet.

V3: Native-resolution rendering. Geographic features (boundaries, roads,
    mask, labels) are handled by Leaflet tile layers instead of being
    baked into the raster. Output is RGBA with transparency outside the
    data domain.

Backup of V2 (pre-rasterized overlay): renderer_v2_overlay.py
"""
from collections import OrderedDict
import hashlib
from io import BytesIO
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from PIL import Image, ImageFilter
from PIL import ImageDraw
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    maximum_filter,
    minimum_filter,
)
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .config import COLOR_SCALES, RENDER_DPI, CURRENT_PALETTE_VERSION, WIND_FILL_GAMMA, RENDER_UNDER_VMIN, model_scale
from .render_geometry import shared_arrays
from .model_webp import wind_svg
from .raster import publish, write_frame

# ---------------------------------------------------------------------------
# Disk-persisted regrid cache directory
# ---------------------------------------------------------------------------
_REGRID_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "regrid_cache"
_REGRID_CACHE_DIR.mkdir(parents=True, exist_ok=True)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)


_STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"
_REGRID_LOCK_WAIT_SECONDS = 120

_HEIGHT_CONTOUR_CONFIG = {
    # Heights are contoured in meters.
    # 200–300 mb: every 120 m, 500 mb: every 60 m
    # 700/850 mb: every 30 m
    "gh_925mb": {"interval": 15, "label_every": 30, "smooth_sigma": 0.7},
    "gh_250mb": {"interval": 120, "label_every": 240, "smooth_sigma": 0.8, "label_fontsize": 6.2},
    "gh_300mb": {"interval": 120, "label_every": 240, "smooth_sigma": 0.8, "label_fontsize": 6.0},
    "gh_200mb": {"interval": 120, "label_every": 240, "smooth_sigma": 0.9, "label_fontsize": 5.8},
    "gh_500mb": {"interval": 60, "label_every": 60, "smooth_sigma": 0.8, "label_fontsize": 6.1},
    "gh_700mb": {"interval": 30, "label_every": 30, "smooth_sigma": 0.7},
    "gh_850mb": {"interval": 30, "label_every": 30, "smooth_sigma": 0.7},
}

_HEIGHT_CONTOUR_PARAMS = set(_HEIGHT_CONTOUR_CONFIG)

_SCALAR_HEIGHT_OVERLAYS = {
    "temp_925mb": "gh_925mb",
    "rh_925mb": "gh_925mb",
    "wind_925mb": "gh_925mb",
    "temp_850mb": "gh_850mb",
    "dewpoint_850mb": "gh_850mb",
    "rh_850mb": "gh_850mb",
    "wind_850mb": "gh_850mb",
    "temp_700mb": "gh_700mb",
    "rh_700mb": "gh_700mb",
    "omega_700mb": "gh_700mb",
    "wind_700mb": "gh_700mb",
    "temp_500mb": "gh_500mb",
    "rh_500mb": "gh_500mb",
    "vort_500mb": "gh_500mb",
    "wind_500mb": "gh_500mb",
    "temp_300mb": "gh_300mb",
    "wind_300mb": "gh_300mb",
    "temp_250mb": "gh_250mb",
    "wind_250mb": "gh_250mb",
    "temp_200mb": "gh_200mb",
    "wind_200mb": "gh_200mb",
}

# ---------------------------------------------------------------------------
# Mercator helpers
# ---------------------------------------------------------------------------

def _grid_fingerprint(lon, lat) -> tuple:
    """Corner coordinates that tell apart grids with the same dimensions."""
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    return tuple(round(float(v), 3) for v in (lon.flat[0], lon.flat[-1], lat.flat[0], lat.flat[-1]))


def _lat_to_merc(lat):
    """Convert latitude (degrees) to Web Mercator Y (degrees)."""
    lat_rad = np.radians(np.clip(lat, -85, 85))
    return np.degrees(np.log(np.tan(np.pi / 4 + lat_rad / 2)))


# ---------------------------------------------------------------------------
# Domain bounds — CONUS extent (matches HRRR coverage)
# Leaflet EPSG:3857 stretches ImageOverlay linearly in Mercator pixel space,
# so the pixel grid must use Mercator Y-spacing for correct alignment.
# ---------------------------------------------------------------------------

DATA_SOUTH, DATA_NORTH = 15.0, 58.0
DATA_WEST, DATA_EAST = -145.0, -50.0

_FIXED_CONUS_BOUNDS_MODELS = {
    "nbm",
    "hrrr",
    "rap",
    "nam",
    "nam12km",
    "nam3km",
    "gfs",
    "gefs",
    "gdps",
    "ecmwf",
    "aifs",
    "aigfs",
    "eps",
    "ifs",
    "rtma",
    "href",
    "refs",
    "rrfs",
}

MERC_SOUTH = float(_lat_to_merc(DATA_SOUTH))
MERC_NORTH = float(_lat_to_merc(DATA_NORTH))

# Minimum output width for matplotlib params (contours/barbs need decent res)
_MPL_MIN_WIDTH = 1800

# Surface wind products: shading and barb components arrive in mph.
_SURFACE_WIND_PARAMS = {"wind_speed", "wind_gusts", "max_wind"}

_WIND_BARB_STYLE = {
    "barb_color": "#edf6ff",
    "barb_lw": 0.55,
    "barb_outline_color": "#101b29",
    "barb_outline_lw": 0.65,
    "barb_outline_alpha": 0.95,
}

_BOUNDARY_GEOJSON_CACHE: dict[str, dict] = {}


def _load_boundary_geojson(name: str) -> dict | None:
    """Load a cached boundary GeoJSON file from web/static."""
    if name in _BOUNDARY_GEOJSON_CACHE:
        return _BOUNDARY_GEOJSON_CACHE[name]
    path = _STATIC_DIR / name
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Failed to load boundary asset %s: %s", name, exc)
        return None
    _BOUNDARY_GEOJSON_CACHE[name] = data
    return data


def _project_boundary_point(coord: list[float], bounds: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float]:
    """Project a lon/lat point onto the rendered image in Mercator Y-space."""
    south, north, west, east = bounds
    merc_south = float(_lat_to_merc(south))
    merc_north = float(_lat_to_merc(north))
    lon, lat = float(coord[0]), float(coord[1])
    x = ((lon - west) / max(east - west, 1e-6)) * width
    y = ((merc_north - float(_lat_to_merc(lat))) / max(merc_north - merc_south, 1e-6)) * height
    return x, y


def _boundary_geometry_parts(geometry: dict) -> list[list[list[float]]]:
    """Flatten common GeoJSON geometry types into coordinate parts."""
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "LineString":
        return [coords]
    if gtype == "MultiLineString":
        return list(coords)
    if gtype == "Polygon":
        return list(coords)
    if gtype == "MultiPolygon":
        return [ring for poly in coords for ring in poly]
    return []


# ---------------------------------------------------------------------------
# NWS Composite Reflectivity colormap — from the shared versioned palette
# registry so model reflectivity matches the Level II radar products exactly.
# ---------------------------------------------------------------------------
from pipeline.palettes import reflectivity_table as _reflectivity_table

_NWS_REFL_BOUNDS, _NWS_REFL_COLORS = _reflectivity_table()
_NWS_REFL_CMAP = ListedColormap(_NWS_REFL_COLORS)
_NWS_REFL_NORM = BoundaryNorm(_NWS_REFL_BOUNDS, _NWS_REFL_CMAP.N)

# Params that need matplotlib (vector drawing: contours, wind analysis)
_MPL_PARAMS = {"mslp", "psfc", "wind_speed"}


# Module-level colormap/norm cache — shared across all OverlayRenderer instances.
# Safe because each entry is a fully-configured (cmap_copy, norm) pair that is
# never mutated after insertion.
_cmap_norm_cache: dict = {}
_CMAP_CACHE_MAX = 60  # More than enough for all params

_REGRID_CACHE_MAX = 10  # Cap per-instance regrid caches
_TARGET_GRID_CACHE_MAX = 5


class OverlayRenderer:
    """Renders weather data as RGBA WebP overlays at native model resolution.

    Fill params use numpy colormap + PIL (fast path).
    MSLP and wind use matplotlib (vector drawing needed).
    Geographic features (boundaries, roads, labels) handled by Leaflet.
    """

    def __init__(self):
        # Regrid caches: keyed by (source_shape, bounds, target_w, target_h)
        self._regrid_cache = {}
        # Target grids: keyed by (bounds, target_w, target_h) -> {lon, lat}
        self._target_grids = OrderedDict()
        # EDT cache: keyed by (grid_h, grid_w, nan_mask_hash) -> {distances, outside_mask}
        # Only derived numeric height grids are shared between overlays.
        # Source arrays stay referenced until the next forecast hour.
        self._height_grid_cache = OrderedDict()
        self._height_grid_cache_bytes = 0
        self._height_grid_cache_limit = int(os.getenv("MODEL_HEIGHT_CACHE_MB", "128")) * 1024**2
        self._palette_version = CURRENT_PALETTE_VERSION
        self._current_model_name = ""
        self._last_render_bounds: tuple[float, float, float, float] | None = None
        self.last_render_costs = {}
        self.geometry_cache_hits = 0
        self.geometry_cache_misses = 0
        self._geometry_cache_limit = int(os.getenv("MODEL_GEOMETRY_CACHE_MB", "256")) * 1024**2

    def clear_caches(self):
        """Release cached regrid indices and target grids."""
        self._regrid_cache.clear()
        self._target_grids.clear()
        self._height_grid_cache.clear()
        self._height_grid_cache_bytes = 0

    def _draw_boundary_lines(self, image: Image.Image, bounds: tuple[float, float, float, float]) -> Image.Image:
        """Overlay state and coastline lines onto a rendered RGBA image."""
        draw = ImageDraw.Draw(image, "RGBA")
        size = image.size
        layers = [
            ("boundaries_states.json", (56, 56, 56, 180), 1),
            ("boundaries_coastline.json", (5, 8, 13, 110), 3),
            ("boundaries_coastline.json", (243, 246, 251, 195), 1),
        ]
        for asset_name, color, width_px in layers:
            geojson = _load_boundary_geojson(asset_name)
            if not geojson:
                continue
            for feature in geojson.get("features", []):
                for part in _boundary_geometry_parts(feature.get("geometry", {})):
                    if len(part) < 2:
                        continue
                    pts = [_project_boundary_point(coord, bounds, *size) for coord in part]
                    draw.line(pts, fill=color, width=width_px, joint="curve")
        return image

    def clear_hour_cache(self):
        """Release hour-specific fields while retaining reusable geometry."""
        self._height_grid_cache.clear()
        self._height_grid_cache_bytes = 0

    def _timed_render(self, param, render, *args, **kwargs):
        started = time.process_time()
        result = render(*args, **kwargs)
        if result:
            self.last_render_costs[param] = max(.000001, time.process_time() - started)
        return result

    def prepare_shared_heights(self, processed, chunks, model_name):
        """Compute repeated height grids once before forking render children."""
        self.clear_hour_cache()
        self._current_model_name = (model_name or "").lower()
        requests = {}
        try:
            for index, chunk in enumerate(chunks):
                for param in chunk:
                    contour = param if param in _HEIGHT_CONTOUR_PARAMS else _SCALAR_HEIGHT_OVERLAYS.get(param)
                    if contour not in processed or param not in processed:
                        continue
                    field, height = processed[param], processed[contour]
                    bounds = self.get_data_bounds(field["lat"], field["lon"])
                    w, h = self._get_mpl_resolution(height["lon"], height["lat"], height["data"], bounds)
                    if param.startswith("wind_"):
                        w, h = self._get_mpl_resolution(field["lon"], field["lat"], field["data"], bounds)
                        scale = float(self._get_wind_style(param).get("resolution_scale", 1.0))
                        w, h = int(round(w * scale)), int(round(h * scale))
                    elif param != contour:
                        fw, fh = self._estimate_resolution(field["lon"], field["lat"], field["data"], bounds)
                        w, h = max(w, fw), max(h, fh)
                    requests.setdefault((contour, bounds, w, h), set()).add(index)
            for (contour, bounds, w, h), users in requests.items():
                if len(users) > 1:
                    self._height_contour_grid(contour, processed[contour], bounds, w, h,
                                              _HEIGHT_CONTOUR_CONFIG[contour])
        finally:
            self._current_model_name = ""

    # ------------------------------------------------------------------
    # Target grid management
    # ------------------------------------------------------------------

    def _get_target_grid(self, bounds, w, h):
        """Get or create target grid arrays for given output dimensions.

        Uses Mercator Y-spacing to match Leaflet's EPSG:3857 projection,
        which stretches ImageOverlay linearly in Mercator pixel space.
        """
        south, north, west, east = bounds
        merc_south = float(_lat_to_merc(south))
        merc_north = float(_lat_to_merc(north))
        key = (bounds, w, h)
        if key not in self._target_grids:
            def build():
                lon_1d = np.linspace(west, east, w, dtype=np.float32)
                merc_1d = np.linspace(merc_north, merc_south, h, dtype=np.float32)
                lat_1d = np.degrees(2 * np.arctan(np.exp(np.radians(merc_1d))) - np.pi / 2).astype(np.float32)
                target_lon, target_lat = np.meshgrid(lon_1d, lat_1d)
                return {'lon': target_lon, 'lat': target_lat, 'merc_lat': _lat_to_merc(target_lat)}
            grid, hit = shared_arrays(_REGRID_CACHE_DIR, key, (h, w),
                                      ("lon", "lat", "merc_lat"), build)
            self._target_grids[key] = grid
            self.geometry_cache_hits += int(hit)
            self.geometry_cache_misses += int(not hit)
        else:
            self.geometry_cache_hits += 1
        grid = self._target_grids[key]
        self._target_grids.move_to_end(key)
        self._trim_target_grids()
        return grid

    def _trim_target_grids(self):
        """Bound reusable projection geometry, retaining one complete grid."""
        while self._target_grids and (
            len(self._target_grids) > 5 or
            sum(array.nbytes for grid in self._target_grids.values()
                for array in grid.values() if isinstance(array, np.ndarray)) > self._geometry_cache_limit
        ):
            self._target_grids.popitem(last=False)

    @staticmethod
    def _mercator_grid(grid):
        """Lazily support grids supplied by callers as well as cached grids."""
        if "merc_lat" not in grid:
            grid["merc_lat"] = _lat_to_merc(grid["lat"])
        return grid["merc_lat"]

    def _estimate_resolution(self, lon, lat, data, bounds):
        """Estimate output dimensions, upsampling coarse meteorological grids smoothly."""
        south, north, west, east = bounds
        merc_w = east - west
        merc_h = float(_lat_to_merc(north) - _lat_to_merc(south))

        if lon.ndim == 1:
            # Regular grid (GFS, ECMWF, GEFS, GDPS)
            dlon = abs(float(lon[1] - lon[0])) if len(lon) > 1 else 0.25
            w = int(merc_w / dlon)
            h = int(w * merc_h / merc_w)
            source_cols = len(lon)
        else:
            # Irregular grid (HRRR, RRFS, RAP Lambert Conformal)
            data_w = data.shape[-1]
            w = data_w
            h = int(data_w * merc_h / merc_w)
            source_cols = data_w

        # Enlarge coarse forecast grids (0.5 deg ~190 cols, 0.25 deg ~380 cols,
        # RAP 13 km ~451 cols) so bilinear/smoothed overlays render without
        # visible staircase pixelation, while preserving Mercator aspect ratio.
        min_w, min_h = (1440, 800) if source_cols >= 32 else (200, 150)
        if 0 < w < min_w or 0 < h < min_h:
            scale = max(min_w / max(w, 1), min_h / max(h, 1))
            w, h = int(round(w * scale)), int(round(h * scale))
        w = max(200, min(w, 2400))
        h = max(150, min(h, 1600))
        return w, h

    # ------------------------------------------------------------------
    # Regridding (cached KDTree for irregular, bilinear/NN for regular)
    # ------------------------------------------------------------------

    def _regrid(self, lon, lat, data, bounds, target_w, target_h, interp="bilinear"):
        """Regrid data to target dimensions in Web Mercator space."""
        while data.ndim > 2 and data.shape[0] <= 2:
            data = data[0]

        if lon.ndim == 1 and lat.ndim == 1:
            return self._regrid_regular(lon, lat, data, bounds, target_w, target_h, interp=interp)
        return self._regrid_irregular(lon, lat, data, bounds, target_w, target_h)

    def _regrid_irregular(self, lon, lat, data, bounds, target_w, target_h):
        """Regrid from 2D irregular grid using cached nearest-neighbor map."""
        if lon.shape != data.shape:
            try:
                lon = np.broadcast_to(lon, data.shape)
                lat = np.broadcast_to(lat, data.shape)
            except ValueError:
                logger.error("Cannot broadcast lat/lon to data shape, skipping")
                return np.full((target_h, target_w), np.nan, dtype=np.float32)

        cache_key = (data.shape, _grid_fingerprint(lon, lat), bounds, target_w, target_h)
        if cache_key not in self._regrid_cache:
            self._build_regrid_map(lon, lat, bounds, cache_key, target_w, target_h)

        cached = self._regrid_cache[cache_key]
        indices = cached['indices']
        dist_mask = cached['dist_mask']
        result = data.ravel()[indices].reshape(target_h, target_w)
        result[dist_mask] = np.nan
        return result

    @staticmethod
    def _regrid_disk_key(*parts) -> str:
        """Deterministic filename for a regrid cache entry."""
        raw = "_".join(str(p) for p in parts)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _np_scalar(value, cast=None):
        """Extract a Python scalar from either a NumPy scalar or 1-element array."""
        scalar = np.asarray(value).reshape(-1)[0].item()
        return cast(scalar) if cast is not None else scalar

    def _load_regrid_from_disk(self, cache_key):
        """Load an irregular map with shared, read-only memory mapping."""
        disk_key = self._regrid_disk_key(*cache_key)
        index_path = _REGRID_CACHE_DIR / f"{disk_key}.indices.npy"
        mask_path = _REGRID_CACHE_DIR / f"{disk_key}.mask.npy"
        target_w, target_h = int(cache_key[-2]), int(cache_key[-1])
        expected_size = target_w * target_h
        if index_path.exists() and mask_path.exists():
            try:
                indices = np.load(index_path, mmap_mode='r')
                dist_mask = np.load(mask_path, mmap_mode='r')
                if (indices.size != expected_size or dist_mask.shape != (target_h, target_w)
                        or indices.dtype != np.int32 or dist_mask.dtype != np.bool_):
                    raise ValueError("invalid irregular regrid map shape or dtype")
                self._regrid_cache[cache_key] = {
                    'indices': indices,
                    'dist_mask': dist_mask,
                }
                return True
            except Exception as exc:
                logger.warning("Failed to load memory-mapped regrid cache %s: %s", disk_key, exc)
                index_path.unlink(missing_ok=True)
                mask_path.unlink(missing_ok=True)

        # Migrate older .npz entries on first use. The new files are written
        # atomically, and the legacy entry is removed only after both succeed.
        path = _REGRID_CACHE_DIR / f"{disk_key}.npz"
        if not path.exists():
            return False
        try:
            with np.load(path) as data:
                indices = data['indices']
                dist_mask = data['dist_mask']
            if indices.size != expected_size or dist_mask.shape != (target_h, target_w):
                raise ValueError("invalid legacy irregular regrid map shape")
            self._regrid_cache[cache_key] = {
                'indices': indices,
                'dist_mask': dist_mask,
            }
            if self._save_regrid_to_disk(cache_key, indices, dist_mask):
                path.unlink(missing_ok=True)
            logger.info("Loaded regrid cache from disk: %s (%dx%d)",
                        cache_key[0], target_w, target_h)
            return True
        except Exception as exc:
            logger.warning("Failed to load regrid cache %s: %s", path, exc)
            path.unlink(missing_ok=True)
            return False

    def _save_regrid_to_disk(self, cache_key, indices, dist_mask):
        """Persist irregular lookup arrays for memory-mapped reuse."""
        disk_key = self._regrid_disk_key(*cache_key)
        for suffix, values in (("indices", indices), ("mask", dist_mask)):
            path = _REGRID_CACHE_DIR / f"{disk_key}.{suffix}.npy"
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=_REGRID_CACHE_DIR,
                    prefix=f"{disk_key}_",
                    suffix=".npy",
                    delete=False,
                ) as tmp_f:
                    tmp_path = Path(tmp_f.name)
                np.save(tmp_path, values)
                tmp_path.replace(path)
            except Exception as exc:
                logger.warning("Failed to save regrid cache %s: %s", path, exc)
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                return False
        logger.info("Saved memory-mapped regrid cache: %s", disk_key)
        return True

    def _wait_for_regular_cache(self, cache_key, timeout_s=_REGRID_LOCK_WAIT_SECONDS):
        """Wait for another worker to finish building a regular cache."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._load_regular_from_disk(cache_key):
                return True
            time.sleep(0.25)
        return False

    def _build_regrid_map(self, lon, lat, bounds, cache_key, target_w, target_h):
        """Build nearest-neighbor index map from source grid to target grid.

        Checks disk cache first to avoid expensive KDTree rebuild.
        """
        # Try disk cache first
        if self._load_regrid_from_disk(cache_key):
            return

        logger.info("Building regrid map for %s -> %dx%d (one-time, will persist to disk)",
                    cache_key[0], target_w, target_h)
        # Use float32 for KDTree construction to save memory
        lon_flat = np.where(lon > 180, lon - 360, lon).astype(np.float32).ravel()
        lat_flat = lat.astype(np.float32).ravel()
        source_pts = np.column_stack([lon_flat, lat_flat])

        tg = self._get_target_grid(bounds, target_w, target_h)
        target_pts = np.column_stack([
            tg['lon'].ravel().astype(np.float32), 
            tg['lat'].ravel().astype(np.float32)
        ])

        tree = cKDTree(source_pts)
        dists, indices = tree.query(target_pts)

        # Estimate grid spacing from source data (~0.03° for HRRR)
        # Mask pixels farther than 3x grid spacing — outside data domain
        grid_spacing = np.median(np.diff(lon_flat[:100]))
        max_dist = abs(grid_spacing) * 3
        dist_mask = dists.reshape(target_h, target_w) > max_dist
        logger.info("  Grid spacing ~%.3f°, max dist %.3f°, masked %d/%d pixels",
                    grid_spacing, max_dist, dist_mask.sum(), dist_mask.size)

        indices_i32 = indices.astype(np.int32)
        self._regrid_cache[cache_key] = {
            'indices': indices_i32,
            'dist_mask': dist_mask,
        }

        # Persist to disk
        self._save_regrid_to_disk(cache_key, indices_i32, dist_mask)
        
        # Aggressive cleanup of large locals
        del tree, source_pts, target_pts, dists, indices, lon_flat, lat_flat
        import gc
        gc.collect()

    def _load_regular_from_disk(self, cache_key):
        """Try to load a regular regrid cache from disk. Returns True on success."""
        disk_key = self._regrid_disk_key(*cache_key)
        path = _REGRID_CACHE_DIR / f"reg2_{disk_key}.npz"
        if not path.exists():
            return False
        try:
            with np.load(path) as data:
                lon_idx = data['lon_idx']
                lat_idx = data['lat_idx']
                lon_idx_left = data['lon_idx_left']
                lat_idx_left = data['lat_idx_left']
                lon_w = data['lon_w']
                lat_w = data['lat_w']
                lat_descending = self._np_scalar(data['lat_descending'], bool)
                lon_wrap = self._np_scalar(data['lon_wrap'], bool)
                wrap_idx = self._np_scalar(data['wrap_idx'], int)
            self._regrid_cache[cache_key] = {
                'lon_idx': lon_idx,
                'lat_idx': lat_idx,
                'lon_idx_left': lon_idx_left,
                'lat_idx_left': lat_idx_left,
                'lon_w': lon_w,
                'lat_w': lat_w,
                'lat_descending': lat_descending,
                'lon_wrap': lon_wrap,
                'wrap_idx': wrap_idx,
            }
            logger.info("Loaded regular regrid cache from disk: %s", path.name)
            return True
        except Exception as exc:
            logger.warning("Failed to load regular regrid cache %s: %s", path, exc)
            path.unlink(missing_ok=True)
            return False

    def _build_regular_cache(self, lon_1d, lat_1d, bounds, cache_key, target_w, target_h):
        """Build and cache separable bilinear + NN axes for regular lat/lon grids."""
        if self._load_regular_from_disk(cache_key):
            return

        disk_key = self._regrid_disk_key(*cache_key)
        lock_path = _REGRID_CACHE_DIR / f"reg2_{disk_key}.lock"
        lock_fd = None
        try:
            try:
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self._wait_for_regular_cache(cache_key):
                    return
                try:
                    lock_path.unlink(missing_ok=True)
                    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    if self._wait_for_regular_cache(cache_key):
                        return
                    logger.warning("Proceeding without regular-cache lock for %s", cache_key)

            if lock_fd is not None and self._load_regular_from_disk(cache_key):
                return

            logger.info("Building regular regrid cache for %s -> %dx%d (one-time, will persist to disk)",
                        cache_key, target_w, target_h)

            south, north, west, east = bounds
            target_lon = np.linspace(west, east, target_w, dtype=np.float32)
            merc = np.linspace(
                float(_lat_to_merc(north)), float(_lat_to_merc(south)),
                target_h, dtype=np.float32,
            )
            target_lat = np.degrees(
                2 * np.arctan(np.exp(np.radians(merc))) - np.pi / 2
            ).astype(np.float32)

            # Convert lon to -180..180 if needed
            lon_1d = np.where(lon_1d > 180, lon_1d - 360, lon_1d)

            lat_descending = bool(lat_1d[0] > lat_1d[-1])
            lon_wrap = bool(lon_1d[0] > lon_1d[-1])
            wrap_idx = 0

            # Make lat ascending for searchsorted
            if lat_descending:
                lat_1d = lat_1d[::-1]
            if lon_wrap:
                wrap_idx = int(np.argmin(lon_1d))
                lon_1d = np.roll(lon_1d, -wrap_idx)

            max_lon_left = max(0, len(lon_1d) - 2)
            max_lat_left = max(0, len(lat_1d) - 2)
            lon_idx_left = np.clip(np.searchsorted(lon_1d, target_lon, side='right') - 1, 0, max_lon_left).astype(np.int32)
            lat_idx_left = np.clip(np.searchsorted(lat_1d, target_lat, side='right') - 1, 0, max_lat_left).astype(np.int32)

            lon_idx_right = np.minimum(lon_idx_left + 1, len(lon_1d) - 1)
            lat_idx_right = np.minimum(lat_idx_left + 1, len(lat_1d) - 1)

            dlon = np.maximum(lon_1d[lon_idx_right] - lon_1d[lon_idx_left], 1e-6)
            dlat = np.maximum(lat_1d[lat_idx_right] - lat_1d[lat_idx_left], 1e-6)
            lon_w = np.clip((target_lon - lon_1d[lon_idx_left]) / dlon, 0.0, 1.0).astype(np.float32)
            lat_w = np.clip((target_lat - lat_1d[lat_idx_left]) / dlat, 0.0, 1.0).astype(np.float32)

            lon_idx_i32 = np.where(lon_w >= 0.5, lon_idx_right, lon_idx_left).astype(np.int32)
            lat_idx_i32 = np.where(lat_w >= 0.5, lat_idx_right, lat_idx_left).astype(np.int32)

            self._regrid_cache[cache_key] = {
                'lon_idx': lon_idx_i32,
                'lat_idx': lat_idx_i32,
                'lon_idx_left': lon_idx_left,
                'lat_idx_left': lat_idx_left,
                'lon_w': lon_w,
                'lat_w': lat_w,
                'lat_descending': lat_descending,
                'lon_wrap': lon_wrap,
                'wrap_idx': wrap_idx,
            }

            self._save_regular_to_disk(cache_key, self._regrid_cache[cache_key])
        finally:
            if lock_fd is not None:
                try:
                    os.close(lock_fd)
                except Exception:
                    pass
                try:
                    lock_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def _save_regular_to_disk(self, cache_key, cached):
        """Atomically persist the compact regular-grid lookup axes."""
        disk_key = self._regrid_disk_key(*cache_key)
        path = _REGRID_CACHE_DIR / f"reg2_{disk_key}.npz"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=_REGRID_CACHE_DIR,
                prefix=f"reg2_{disk_key}_",
                suffix=".npz",
                delete=False,
            ) as tmp_f:
                tmp_path = Path(tmp_f.name)
            np.savez(
                tmp_path,
                lon_idx=cached['lon_idx'],
                lat_idx=cached['lat_idx'],
                lon_idx_left=cached['lon_idx_left'],
                lat_idx_left=cached['lat_idx_left'],
                lon_w=cached['lon_w'],
                lat_w=cached['lat_w'],
                lat_descending=np.array(cached['lat_descending'], dtype=np.bool_),
                lon_wrap=np.array(cached['lon_wrap'], dtype=np.bool_),
                wrap_idx=np.array(cached['wrap_idx'], dtype=np.int32),
            )
            tmp_path.replace(path)
            logger.info("Saved regular regrid cache to disk: %s", path.name)
        except Exception as exc:
            logger.warning("Failed to save regular regrid cache: %s", exc)
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _regrid_regular(self, lon_1d, lat_1d, data, bounds, target_w, target_h, interp="bilinear"):
        """Regrid from regular lat/lon grid using separable bilinear or NN sampling."""
        # Grid size alone is not unique: GFS (0..360) and ECMWF (-180..180) are
        # both 1440x721, and sharing one lookup drew ECMWF 180 degrees off.
        cache_key = (len(lon_1d), len(lat_1d), _grid_fingerprint(lon_1d, lat_1d),
                     bounds, target_w, target_h)

        if cache_key not in self._regrid_cache:
            self._build_regular_cache(lon_1d, lat_1d, bounds, cache_key,
                                      target_w, target_h)
            # Evict oldest if cache too large
            while len(self._regrid_cache) > _REGRID_CACHE_MAX:
                self._regrid_cache.pop(next(iter(self._regrid_cache)))

        c = self._regrid_cache[cache_key]

        if c['lat_descending']:
            data = data[::-1, :] if data.ndim > 1 else data
        if c['lon_wrap']:
            data = np.roll(data, -c['wrap_idx'], axis=1) if data.ndim > 1 else data

        if interp == "nearest" or 'lon_idx_left' not in c or data.ndim < 2:
            if c['lon_idx'].ndim == c['lat_idx'].ndim == 1:
                result = data[c['lat_idx'][:, None], c['lon_idx'][None, :]]
            else:
                result = data[c['lat_idx'], c['lon_idx']]
            return result.astype(np.float32, copy=False)

        li0 = c['lat_idx_left']
        lj0 = c['lon_idx_left']
        li1 = np.minimum(li0 + 1, data.shape[0] - 1)
        lj1 = np.minimum(lj0 + 1, data.shape[1] - 1)
        wx = c['lon_w'][None, :]
        wy = c['lat_w'][:, None]

        v00 = data[li0[:, None], lj0[None, :]].astype(np.float32, copy=False)
        v01 = data[li0[:, None], lj1[None, :]].astype(np.float32, copy=False)
        v10 = data[li1[:, None], lj0[None, :]].astype(np.float32, copy=False)
        v11 = data[li1[:, None], lj1[None, :]].astype(np.float32, copy=False)

        top = v00 + (v01 - v00) * wx
        bot = v10 + (v11 - v10) * wx
        out = top + (bot - top) * wy

        # Preserve sharp coastlines / bitmap masks without shrinking valid cells
        if np.any(np.isnan(out)):
            nn = data[c['lat_idx'][:, None], c['lon_idx'][None, :]].astype(np.float32, copy=False)
            out = np.where(np.isnan(out), nn, out)
        return out.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # Colormap + norm
    # ------------------------------------------------------------------

    @staticmethod
    def _boost_cmap_lut(cmap, param: str):
        """Pre-bake saturation (1.35x) and contrast (1.08x) into colormap LUT.

        This eliminates per-pixel float math during rendering. The LUT is
        only 256 entries so the cost is negligible at cache-build time.
        """
        _SKIP_BOOST = {
            "cloud_cover", "cloud_cover_low",
            "cloud_cover_mid", "cloud_cover_high",
        }
        if param in _SKIP_BOOST:
            return cmap

        # Sample 256-entry LUT as float RGBA
        lut = cmap(np.linspace(0, 1, 256))  # (256, 4)
        rgb = lut[:, :3].copy() * 255.0
        alpha = lut[:, 3:4].copy()

        # Saturation boost 1.35x
        gray = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, np.newaxis]
        rgb = gray * (1.0 - 1.35) + rgb * 1.35

        # Contrast boost 1.08x
        mean_val = float(rgb.mean())
        rgb = mean_val * (1.0 - 1.08) + rgb * 1.08

        np.clip(rgb, 0, 255, out=rgb)
        rgb /= 255.0

        boosted_lut = np.concatenate([rgb, alpha], axis=1)
        boosted = ListedColormap(boosted_lut, name=f"{cmap.name}_boosted")

        # Preserve under/over/bad colors from original
        boosted.set_under(cmap.get_under())
        boosted.set_over(cmap.get_over())
        boosted.set_bad(cmap.get_bad())
        return boosted

    def _make_cmap_norm(self, param: str):
        param = COLOR_SCALES.get(param, {}).get("style_param", param)
        version = getattr(self, "_palette_version", CURRENT_PALETTE_VERSION)
        key = (param, version)
        if key in _cmap_norm_cache:
            return _cmap_norm_cache[key]

        cfg = model_scale(param, version)
        cmap_name = cfg.get("cmap")
        vmin = cfg.get("vmin", 0)
        vmax = cfg.get("vmax", 100)

        if cfg.get("bounds") and cfg.get("colors"):
            colors = list(cfg["colors"])
            bounds = list(cfg["bounds"])
            cmap = ListedColormap(colors)
            cmap.set_under((0, 0, 0, 0))
            cmap.set_bad((0, 0, 0, 0))
            cmap.set_over(colors[-1])
            result = (cmap, BoundaryNorm(bounds, cmap.N, clip=False))
            _cmap_norm_cache[key] = result
            return result

        if param in WIND_FILL_GAMMA:
            cmap = plt.get_cmap(cmap_name).copy()
            cmap.set_under((0, 0, 0, 0))
            cmap.set_bad((0, 0, 0, 0))
            norm = mcolors.PowerNorm(WIND_FILL_GAMMA[param], vmin=vmin, vmax=vmax)
            _cmap_norm_cache[key] = (cmap, norm)
            return cmap, norm

        if cmap_name == "nws_refl":
            cmap = _NWS_REFL_CMAP.copy()
            cmap.set_under((0, 0, 0, 0))
            cmap.set_bad((0, 0, 0, 0))
            result = (cmap, _NWS_REFL_NORM)
            _cmap_norm_cache[key] = result
            return result

        cmap = plt.get_cmap(cmap_name).copy() if cmap_name else None
        if cmap:
            # Check for reverse colormap option
            if cfg.get("reverse"):
                cmap = cmap.reversed()
            if param in RENDER_UNDER_VMIN:
                cmap.set_under((0, 0, 0, 0))
                vmin = RENDER_UNDER_VMIN[param]
            cmap.set_bad((0, 0, 0, 0))
            # Pre-bake saturation/contrast into the colormap LUT
            if cfg.get("boost", True):
                cmap = self._boost_cmap_lut(cmap, param)
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax) if cmap else None
        result = (cmap, norm)
        _cmap_norm_cache[key] = result
        return result

    @staticmethod
    def _prepare_scalar_data(param, data, version=CURRENT_PALETTE_VERSION):
        """Apply display-domain filtering before fill or contour rendering."""
        if param in {"cin", "mlcin", "mucin", "cin_ml", "cin_surface"}:
            # Weak/no inhibition is meteorologically uninteresting — mask it
            # so quiet areas don't fill the whole map (CIN is negative).
            return np.where(data <= -10.0, np.clip(data, -300.0, 0.0), np.nan)
        if param == "omega_700mb":
            # Near-zero vertical velocity covers most of the domain; only
            # meaningful ascent/subsidence should render.
            return np.where(np.abs(data) >= 0.5, data, np.nan)
        if param in {"cape", "mlcape", "mucape", "cape_03km", "cape_ml", "cape_surface"}:
            return np.maximum(data, 0.0)
        if param in {"uh_02km", "uh_03km", "uh_25km"}:
            return np.where(data >= 25.0, data, np.nan)
        if param == "vort_500mb":
            return np.where(data >= model_scale(param, version)["vmin"], data, np.nan)
        if param in {"reflectivity", "refl_1km"}:
            return np.where(data >= 5.0, data, np.nan)
        if param in {"srh_01km", "srh_03km"}:
            # SPC-style: only operationally significant helicity renders.
            return np.where(data >= 25.0, np.minimum(data, 500.0), np.nan)
        if param in {"shear_06km", "shear_01km"}:
            return np.maximum(data, 0.0)
        if param == "lifted_index":
            return np.clip(data, -12.0, 12.0)
        if param == "lcl":
            return np.maximum(data, 0.0)
        if param in {"stp", "scp"}:
            return np.maximum(data, 0.0)
        if param == "efhl":
            return np.where(data >= 25.0, data, np.nan)
        if param == "max_wind":
            return np.maximum(data, 0.0)
        if param == "hail":
            return np.where(data >= 0.25, data, np.nan)
        if param == "echo_tops":
            return np.where(data >= 20000.0, data, np.nan)
        if param == "pbl_height":
            return np.maximum(data, 0.0)
        if param in {"snowfall", "weasd"}:
            return np.where(data >= 0.01, data, np.nan)
        if param in {
            "snow_depth", "snowfall_6h", "snow_10to1_6hr", "snow_10to1_12hr",
            "kuchera_6hr", "kuchera_12hr", "snow10_12hr",
        }:
            return np.where(data >= 0.1, data, np.nan)
        if param == "visibility":
            return np.clip(data, 0.0, 10.0)
        if param == "frozen_pct":
            return np.clip(data, 0.0, 100.0)
        if param == "frzlvl":
            return np.maximum(data, 0.0)
        return data

    # ------------------------------------------------------------------
    # Fast PIL rendering for fill params
    # ------------------------------------------------------------------

    def _render_fill(self, param, data_dict, output_path):
        """Render a fill param: colormap at native res -> RGBA raster."""
        fill_result = self._build_fill_rgba(param, data_dict)
        if not fill_result:
            return False
        rgba, bounds = fill_result
        output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        self._last_render_bounds = bounds
        image = Image.fromarray(rgba, 'RGBA')
        write_frame(image, output_path)
        return True

    def _build_fill_rgba(self, param, data_dict):
        """Return an RGBA array and bounds for a scalar fill overlay."""
        data = data_dict["data"]
        lat = data_dict["lat"]
        lon = data_dict["lon"]
        bounds = self.get_data_bounds(lat, lon)

        cmap, norm = self._make_cmap_norm(param)
        if cmap is None:
            return False

        target_w, target_h = self._estimate_resolution(lon, lat, data, bounds)
        interp = "nearest" if param == "precip_type" else "bilinear"
        grid_data = self._regrid(lon, lat, data, bounds, target_w, target_h, interp=interp)
        if np.ndim(lon) == 2 and data.shape[-1] < 900 and param != "precip_type":
            upsample = target_w / max(data.shape[-1], 1)
            if upsample > 1.35:
                grid_data = self._smooth_field(grid_data, min(2.0, upsample * 0.45))
        grid_data = self._prepare_scalar_data(param, grid_data, self._palette_version)

        # Apply colormap -> RGBA uint8
        normalized = norm(grid_data)
        rgba = cmap(normalized, bytes=True)

        # Ensure NaN/masked pixels are fully transparent
        nan_mask = np.isnan(grid_data)
        # A missing grid cell is never a forecast. Leave even the nearest
        # cell outside a limited-area model transparent, including LCL.
        rgba[nan_mask] = 0
        if param.endswith("_probability") or param.startswith("eps_") or param in {
            "refl_probability_40dbz", "frozen_pct", "ascent", "llmt", "hp_risk",
        }:
            # Preserve small positive signals without painting a solid sheet
            # across the map where the model explicitly reports zero.
            rgba[grid_data <= 0] = 0
        return rgba, bounds

    # ------------------------------------------------------------------
    # Matplotlib rendering for MSLP and wind (vector drawing needed)
    # ------------------------------------------------------------------

    def _make_fig_ax(self, bounds, target_w, target_h):
        """Create a figure and axes in Mercator Y-space with transparent bg."""
        south, north, west, east = bounds
        self._last_render_bounds = bounds
        merc_south = float(_lat_to_merc(south))
        merc_north = float(_lat_to_merc(north))
        fig_w = target_w / RENDER_DPI
        fig_h = target_h / RENDER_DPI

        fig = plt.figure(figsize=(fig_w, fig_h), dpi=RENDER_DPI)
        fig.patch.set_alpha(0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.patch.set_alpha(0)
        ax.set_xlim(west, east)
        ax.set_ylim(merc_south, merc_north)
        return fig, ax

    def _mpl_to_pil(self, fig, output_path):
        """Render matplotlib figure to RGBA raster."""
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        buf = (np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
               .reshape(h_px, w_px, 4).copy())
        plt.close(fig)

        output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        image = Image.fromarray(buf, 'RGBA')
        write_frame(image, output_path)
        return True

    def _get_mpl_resolution(self, lon, lat, data, bounds):
        """Get resolution for matplotlib params (minimum _MPL_MIN_WIDTH)."""
        w, h = self._estimate_resolution(lon, lat, data, bounds)
        if w < _MPL_MIN_WIDTH:
            scale = _MPL_MIN_WIDTH / w
            w = _MPL_MIN_WIDTH
            h = int(h * scale)
        return w, h

    def _render_mslp(self, data_dict, output_path, param="mslp"):
        """Contour-only pressure field using matplotlib on transparent background."""
        data = data_dict["data"]
        lat = data_dict["lat"]
        lon = data_dict["lon"]
        lon_n = np.where(lon > 180, lon - 360, lon)
        bounds = self.get_data_bounds(lat, lon)

        target_w, target_h = self._get_mpl_resolution(lon, lat, data, bounds)
        fig, ax = self._make_fig_ax(bounds, target_w, target_h)

        tg = self._get_target_grid(bounds, target_w, target_h)
        lon_grid = tg["lon"]
        lat_merc_grid = self._mercator_grid(tg)
        gridded = self._regrid(lon_n, lat, data.astype(np.float32), bounds, target_w, target_h)

        # Scale smoothing for coarse grids (same logic as height contours)
        mslp_sigma = 0.8
        if lon.ndim == 1 and len(lon) > 1:
            dlon = abs(float(lon[1] - lon[0]))
            native_cols = max(1, int((bounds[3] - bounds[2]) / dlon))
            upsample = target_w / native_cols
            if upsample > 2.0:
                mslp_sigma = 0.8 * upsample * 0.55
        contour_data = gaussian_filter(gridded, sigma=mslp_sigma)

        # WDTD surface analysis uses isobars every 4 mb from 1000.
        # Station pressure spans a much wider range over terrain.
        vector_features = []
        if param == "psfc":
            bold_levels = np.arange(500, 1064, 20)
            bold_alpha = 0.60
            cs_thin = ax.contour(
                lon_grid, lat_merc_grid, contour_data,
                levels=np.setdiff1d(np.arange(500, 1064, 10), bold_levels),
                colors="white", linewidths=0.10, alpha=0.26,
            )
            vector_features.extend(self._pressure_line_features(cs_thin, major=False, opacity=0.26))
        else:
            bold_levels = np.arange(860, 1100, 4)
            bold_alpha = 0.65

        cs_bold = ax.contour(
            lon_grid,
            lat_merc_grid,
            contour_data,
            levels=bold_levels,
            colors="white",
            linewidths=0.35,
            alpha=bold_alpha,
        )
        vector_features.extend(self._pressure_line_features(cs_bold, major=True, opacity=bold_alpha))
        labels = ax.clabel(
            cs_bold,
            levels=bold_levels,
            inline=True,
            fontsize=5.0,
            fmt="%d",
            colors="white",
        )
        for label in labels:
            x, y = label.get_position()
            vector_features.append(self._pressure_point_feature(
                x, y, {"kind": "label", "value": int(label.get_text()),
                       "rotation": -float(label.get_rotation())},
            ))

        if param == "psfc":
            self._write_pressure_vectors(output_path, vector_features)
            return self._mpl_to_pil(fig, output_path)

        # --- H/L pressure center detection on gaussian-filtered data (handles NaN) ---
        # Inner window ~50km, mid window ~200km (rejects hillside wiggles),
        # outer window ~400km (synoptic prominence)
        inner = max(7, int(target_w * 0.008) | 1)
        mid = max(25, int(target_w * 0.045) | 1)
        outer = max(45, int(target_w * 0.085) | 1)
        if contour_data.shape[0] < outer or contour_data.shape[1] < outer:
            inner, mid, outer = 7, 15, 21

        local_min = minimum_filter(contour_data, size=inner)
        local_max = maximum_filter(contour_data, size=inner)
        mid_min = minimum_filter(contour_data, size=mid)
        mid_max = maximum_filter(contour_data, size=mid)
        outer_min = minimum_filter(contour_data, size=outer)
        outer_max = maximum_filter(contour_data, size=outer)

        # Require genuine regional extrema (within 0.35 mb of mid-scale window)
        # AND meteorologically plausible sea-level pressure regimes so weak
        # saddle dimples inside a 1035 mb high are never labeled "L 1032".
        local_range = local_max - local_min
        is_low = (
            (contour_data == local_min)
            & (contour_data <= mid_min + 0.35)
            & (local_range > 0.1)
            & (contour_data <= 1015.0)
        )
        is_high = (
            (contour_data == local_max)
            & (contour_data >= mid_max - 0.35)
            & (local_range > 0.1)
            & (contour_data >= 1014.0)
        )
        low_prom = outer_max - local_min
        high_prom = local_max - outer_min

        min_prom = 5.0  # minimum 5mb prominence for significant systems
        low_mask = is_low & (low_prom >= min_prom)
        high_mask = is_high & (high_prom >= min_prom)

        # Suppression radius ~400km so synoptic systems do not double-label
        suppression_radius = max(24, int(target_w * 0.08))
        low_centers, high_centers = [], []
        kept = np.full(contour_data.shape, False, dtype=bool)

        for cur_mask, centers_list, sign in [(low_mask, low_centers, -1), (high_mask, high_centers, 1)]:
            ys, xs = np.where(cur_mask)
            if len(xs) == 0:
                continue
            # Defensive: ensure indices are within bounds
            valid = (ys >= 0) & (ys < contour_data.shape[0]) & (xs >= 0) & (xs < contour_data.shape[1])
            ys, xs = ys[valid], xs[valid]
            vals = contour_data[cur_mask][valid]
            order = np.argsort(vals) if sign < 0 else np.argsort(vals)[::-1]
            for oi in order:
                y, x = int(ys[oi]), int(xs[oi])
                if kept[y, x]:
                    continue
                kept[y, x] = True
                y1 = max(0, y - suppression_radius)
                y2 = min(contour_data.shape[0], y + suppression_radius)
                x1 = max(0, x - suppression_radius)
                x2 = min(contour_data.shape[1], x + suppression_radius)
                kept[y1:y2, x1:x2] = True
                px = lon_grid[y, x]
                py = lat_merc_grid[y, x]
                centers_list.append((contour_data[y, x], px, py))

        self._annotate_pressure_centers(ax, low_centers, "L", "#ff6666")
        self._annotate_pressure_centers(ax, high_centers, "H", "#66ff66")

        for symbol, centers in (("L", low_centers), ("H", high_centers)):
            for pressure, x, y in centers:
                vector_features.append(self._pressure_point_feature(
                    x, y, {"kind": "center", "symbol": symbol,
                           "value": int(round(float(pressure)))},
                ))
        self._write_pressure_vectors(output_path, vector_features)

        return self._mpl_to_pil(fig, output_path)

    @staticmethod
    def _pressure_point_feature(x: float, y: float, properties: dict) -> dict:
        """Convert a pressure annotation from Mercator coordinates to GeoJSON."""
        latitude = np.degrees(2 * np.arctan(np.exp(np.radians(y))) - np.pi / 2)
        return {"type": "Feature", "properties": properties,
                "geometry": {"type": "Point", "coordinates": [round(float(x), 5), round(float(latitude), 5)]}}

    @staticmethod
    def _pressure_line_features(contours, *, major: bool, opacity: float) -> list[dict]:
        """Export the same smoothed isobars as geographic vector paths."""
        features = []
        for level, segments in zip(contours.levels, contours.allsegs):
            lines = []
            for segment in segments:
                if len(segment) < 2 or not np.isfinite(segment).all():
                    continue
                # Subpixel tolerance at the desktop's maximum zoom. Simplify
                # in Mercator space so horizontal and vertical errors match.
                points = np.asarray(LineString(segment).simplify(0.001).coords)
                latitudes = np.degrees(2 * np.arctan(np.exp(np.radians(points[:, 1]))) - np.pi / 2)
                coordinates = np.round(np.column_stack((points[:, 0], latitudes)), 5).tolist()
                if len(coordinates) >= 2 and coordinates[0] != coordinates[1]:
                    lines.append(coordinates)
            if lines:
                features.append({"type": "Feature",
                    "properties": {"kind": "isobar", "value": float(level), "major": major, "opacity": opacity},
                    "geometry": {"type": "MultiLineString", "coordinates": lines}})
        return features

    @staticmethod
    def _write_pressure_vectors(output_path: Path, features: list[dict]) -> None:
        """Publish complete vector sidecars atomically alongside the raster."""
        destination = output_path.with_suffix(".contours.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent,
                                             prefix=f".{destination.stem}-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({"type": "FeatureCollection", "features": features}, handle,
                          separators=(",", ":"), allow_nan=False)
            temporary.chmod(0o644)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _height_contour_grid(self, contour_param, contour_dict, bounds, target_w, target_h, cfg):
        """Reuse identical smoothed heights within one forecast hour."""
        data = contour_dict["data"]
        lat = contour_dict["lat"]
        lon = contour_dict["lon"]
        lon_n = np.where(lon > 180, lon - 360, lon)

        # Scale smoothing sigma with output pixel density and coarse-grid upsampling
        # so synoptic height contours stay smooth instead of tracing 3km gravity waves.
        base_sigma = cfg.get("smooth_sigma", 0.8) * max(1.0, target_w / 1350.0)
        if lon.ndim == 1 and len(lon) > 1:
            south, north, west, east = bounds
            dlon = abs(float(lon[1] - lon[0]))
            native_cols = max(1, int((east - west) / dlon))
            upsample = target_w / native_cols
            if upsample > 2.0:
                base_sigma = max(base_sigma, cfg.get("smooth_sigma", 0.8) * upsample * 0.42)
        key = (contour_param, id(data), id(lon), id(lat), bounds, target_w, target_h, base_sigma)
        if key in self._height_grid_cache:
            self._height_grid_cache.move_to_end(key)
            return self._height_grid_cache[key][0]
        gridded = self._regrid(lon_n, lat, data.astype(np.float32), bounds, target_w, target_h)
        contour_data = gaussian_filter(gridded, sigma=base_sigma)
        size = contour_data.nbytes
        if size <= self._height_grid_cache_limit:
            while self._height_grid_cache and self._height_grid_cache_bytes + size > self._height_grid_cache_limit:
                _, (old_grid, *_) = self._height_grid_cache.popitem(last=False)
                self._height_grid_cache_bytes -= old_grid.nbytes
            self._height_grid_cache[key] = (contour_data, data, lon, lat)
            self._height_grid_cache_bytes += size
        return contour_data


    def _draw_height_contours(
        self,
        ax,
        contour_param,
        contour_dict,
        bounds,
        target_w,
        target_h,
        *,
        zorder=5,
        alpha_scale=1.0,
    ):
        """Draw geopotential height contours for upper-air overlays."""
        cfg = _HEIGHT_CONTOUR_CONFIG.get(contour_param)
        if not cfg:
            return

        tg = self._get_target_grid(bounds, target_w, target_h)
        lon_grid = tg["lon"]
        lat_merc_grid = self._mercator_grid(tg)
        contour_data = self._height_contour_grid(
            contour_param, contour_dict, bounds, target_w, target_h, cfg,
        )

        if not np.isfinite(contour_data).any():
            return
        vmin, vmax = float(np.nanmin(contour_data)), float(np.nanmax(contour_data))
        interval = float(cfg["interval"])
        label_every = float(cfg["label_every"])
        start = np.floor(vmin / interval) * interval
        end = np.ceil(vmax / interval) * interval + interval
        levels = np.arange(start, end, interval)
        label_levels = np.arange(np.floor(vmin / label_every) * label_every, end, label_every)
        line_color = cfg.get("color", "#f1f5f9")
        label_color = cfg.get("label_color", line_color)
        # At 200 dpi this gives a one-pixel line with a faint keyline.
        # The larger wind canvas needs the same weight at a given map scale.
        scale = max(1.0, target_w / _MPL_MIN_WIDTH)
        linewidth = 0.38 * scale
        line_alpha = 0.78 * alpha_scale
        outline = cfg.get("stroke_color", "#0b1220")
        stroke = [
            pe.Stroke(linewidth=0.70 * scale, foreground=mcolors.to_rgba(outline, 0.46 * alpha_scale)),
            pe.Normal(),
        ]

        cs = ax.contour(
            lon_grid,
            lat_merc_grid,
            contour_data,
            levels=levels,
            colors=line_color,
            linewidths=linewidth,
            alpha=line_alpha,
            zorder=zorder,
        )
        cs.set_path_effects(stroke)

        label_levels = [float(level) for level in label_levels if np.any(np.isclose(levels, level))]
        if label_levels:
            label_texts = ax.clabel(
                cs,
                levels=label_levels,
                inline=True,
                fontsize=cfg.get("label_fontsize", 5.5),
                inline_spacing=2,
                fmt="%d",
                colors=label_color,
                zorder=zorder + 0.1,
            )
            # Keep numbers legible independently of the fine contour lines.
            label_stroke = [
                pe.Stroke(linewidth=1.6, foreground=mcolors.to_rgba(outline, 0.78 * alpha_scale)),
                pe.Normal(),
            ]
            for txt in label_texts:
                txt.set_alpha(0.92 * alpha_scale)
                txt.set_path_effects(label_stroke)

    @staticmethod
    def _contour_label_format(levels, fmt):
        if callable(fmt):
            return fmt
        if isinstance(fmt, str):
            if fmt == "celsius":
                return {float(level): f"{(level - 32) * 5 / 9:.0f}°C" for level in levels}
            if "%" in fmt:
                return fmt
            return {float(level): fmt for level in levels}
        return "%g"

    def _draw_scalar_contours(self, ax, param, data_dict, bounds, target_w, target_h, *, zorder=3):
        """Draw product-specific isolines declared in COLOR_SCALES."""
        cfg = model_scale(param, self._palette_version)
        contour_cfg = cfg.get("contours")
        if not contour_cfg:
            return

        contour_cfgs = contour_cfg if isinstance(contour_cfg, list) else [contour_cfg]
        data = self._prepare_scalar_data(param, data_dict["data"]).astype(np.float32)
        lat = data_dict["lat"]
        lon = data_dict["lon"]
        lon_n = np.where(lon > 180, lon - 360, lon)
        tg = self._get_target_grid(bounds, target_w, target_h)
        lon_grid = tg["lon"]
        lat_merc_grid = self._mercator_grid(tg)
        gridded = self._regrid(lon_n, lat, data, bounds, target_w, target_h)

        valid = gridded[np.isfinite(gridded)]
        if valid.size == 0:
            return
        vmin = float(valid.min())
        vmax = float(valid.max())

        for item in contour_cfgs:
            if not isinstance(item, dict):
                continue
            levels = item.get("levels")
            if levels is None:
                interval = item.get("interval")
                if not interval:
                    continue
                start = np.floor(vmin / interval) * interval
                end = np.ceil(vmax / interval) * interval + interval
                levels = np.arange(start, end, interval)
            colors = item.get("colors", "#f8fafc")
            if isinstance(colors, list):
                colors = [color for level, color in zip(levels, colors) if vmin <= level <= vmax]
            levels = [float(level) for level in levels if vmin <= float(level) <= vmax]
            if not levels:
                continue

            sigma = float(item.get("smooth_sigma", 0.0))
            contour_data = self._smooth_field(gridded, sigma) if sigma > 0 else gridded
            try:
                cs = ax.contour(
                    lon_grid,
                    lat_merc_grid,
                    contour_data,
                    levels=levels,
                    colors=colors,
                    linewidths=item.get("linewidths", 0.4),
                    alpha=item.get("alpha", 0.45),
                    linestyles=item.get("linestyles", "solid"),
                    zorder=zorder,
                )
            except Exception as exc:
                logger.debug("%s scalar contour failed: %s", param, exc)
                continue

            stroke = []
            halo_width = float(item.get("halo_width", 0.0))
            halo_alpha = float(item.get("halo_alpha", 0.0))
            if halo_width > 0 and halo_alpha > 0:
                halo_color = mcolors.to_rgba(item.get("halo_color", "#ffffff"), halo_alpha)
                stroke.append(pe.Stroke(linewidth=halo_width, foreground=halo_color))

            stroke_width = float(item.get("stroke_width", 1.0))
            stroke_alpha = float(item.get("stroke_alpha", 0.55))
            if stroke_width > 0 and stroke_alpha > 0:
                stroke_color = mcolors.to_rgba(item.get("stroke_color", "#000000"), stroke_alpha)
                stroke.append(pe.Stroke(linewidth=stroke_width, foreground=stroke_color))

            if stroke:
                stroke.append(pe.Normal())
                cs.set_path_effects(stroke)

            if item.get("labels"):
                label_levels = item.get("label_levels", levels)
                label_levels = [float(level) for level in label_levels if float(level) in levels]
                if label_levels:
                    texts = ax.clabel(
                        cs,
                        levels=label_levels,
                        inline=True,
                        inline_spacing=2,
                        fontsize=item.get("label_fontsize", 5.0),
                        fmt=self._contour_label_format(label_levels, item.get("label_fmt", "%g")),
                        colors=item.get("label_color", item.get("colors", "#f8fafc")),
                        zorder=zorder + 0.1,
                    )
                    for txt in texts:
                        if stroke:
                            txt.set_path_effects(stroke)

    def _render_scalar_contour_only(self, param, data_dict, output_path):
        """Render a scalar product as isolines only."""
        data = data_dict["data"]
        lat = data_dict["lat"]
        lon = data_dict["lon"]
        bounds = self.get_data_bounds(lat, lon)
        target_w, target_h = self._get_mpl_resolution(lon, lat, data, bounds)
        fig, ax = self._make_fig_ax(bounds, target_w, target_h)
        self._draw_scalar_contours(ax, param, data_dict, bounds, target_w, target_h, zorder=3)
        return self._mpl_to_pil(fig, output_path)

    def _render_fill_with_scalar_contours(self, param, data_dict, output_path):
        """Render a scalar fill with its own isolines overlaid."""
        fill_result = self._build_fill_rgba(param, data_dict)
        if not fill_result:
            return False
        rgba, bounds = fill_result
        fill_h, fill_w = rgba.shape[:2]
        target_w, target_h = self._get_mpl_resolution(
            data_dict["lon"], data_dict["lat"], data_dict["data"], bounds,
        )
        target_w = max(fill_w, target_w)
        target_h = max(fill_h, target_h)
        south, north, west, east = bounds
        merc_south = float(_lat_to_merc(south))
        merc_north = float(_lat_to_merc(north))
        fig, ax = self._make_fig_ax(bounds, target_w, target_h)
        ax.imshow(
            rgba,
            extent=(west, east, merc_south, merc_north),
            origin="upper",
            interpolation="nearest" if model_scale(param, self._palette_version).get("bounds") else "bilinear",
            zorder=1,
        )
        self._draw_scalar_contours(ax, param, data_dict, bounds, target_w, target_h, zorder=3)
        return self._mpl_to_pil(fig, output_path)

    def _render_height_field(self, param, data_dict, output_path):
        """Render contour-only geopotential height products."""
        data = data_dict["data"]
        lat = data_dict["lat"]
        lon = data_dict["lon"]
        bounds = self.get_data_bounds(lat, lon)
        target_w, target_h = self._get_mpl_resolution(lon, lat, data, bounds)
        fig, ax = self._make_fig_ax(bounds, target_w, target_h)
        self._draw_height_contours(ax, param, data_dict, bounds, target_w, target_h, zorder=3)
        return self._mpl_to_pil(fig, output_path)

    def _render_fill_with_height_contours(self, param, data_dict, contour_param, contour_dict, output_path):
        """Render a scalar fill product with matching geopotential height contours."""
        fill_result = self._build_fill_rgba(param, data_dict)
        if not fill_result:
            return False
        rgba, bounds = fill_result
        fill_h, fill_w = rgba.shape[:2]
        # Use at least _MPL_MIN_WIDTH so contour lines are crisp on coarse grids
        contour_w, contour_h = self._get_mpl_resolution(
            contour_dict["lon"], contour_dict["lat"],
            contour_dict["data"], bounds,
        )
        target_w = max(fill_w, contour_w)
        target_h = max(fill_h, contour_h)
        south, north, west, east = bounds
        merc_south = float(_lat_to_merc(south))
        merc_north = float(_lat_to_merc(north))
        fig, ax = self._make_fig_ax(bounds, target_w, target_h)
        ax.imshow(
            rgba,
            extent=(west, east, merc_south, merc_north),
            origin="upper",
            interpolation="nearest" if model_scale(param, self._palette_version).get("bounds") else "bilinear",
            zorder=1,
        )
        self._draw_scalar_contours(ax, param, data_dict, bounds, target_w, target_h, zorder=3)
        self._draw_height_contours(ax, contour_param, contour_dict, bounds, target_w, target_h, zorder=4)
        return self._mpl_to_pil(fig, output_path)

    def _annotate_pressure_centers(self, ax, centers, symbol, color):
        """Draw High/Low markers with pressure values beneath them."""
        if not centers:
            return
        y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.012
        stroke = [pe.withStroke(linewidth=1.0, foreground=(0, 0, 0, 0.65))]
        for pressure, x, y in centers:
            ax.text(
                x,
                y,
                symbol,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="normal",
                color=color,
                path_effects=stroke,
                zorder=10,
            )
            ax.text(
                x,
                y - y_offset,
                f"{int(round(pressure))}",
                ha="center",
                va="top",
                fontsize=5,
                fontweight="normal",
                color="white",
                path_effects=stroke,
                zorder=10,
            )

    def _rotate_to_earth_relative(self, lon, lat, tg, grid_u, grid_v):
        """Rotate grid-relative winds using the source grid’s Lambert convergence."""
        if np.ndim(lon) == 2 and np.ndim(lat) == 2:
            lon_grid = tg["lon"]
            rotation = tg.get("source_rotation", (-97.5, np.sin(np.radians(38.5))))
            if rotation is None:
                return grid_u, grid_v
            lon0, parallel_sin = rotation
            if tg.get("cached_rotation") != rotation:
                def build():
                    angle = parallel_sin * np.radians(lon_grid - lon0)
                    return {"wind_cos": np.cos(angle), "wind_sin": np.sin(angle)}
                key = ("wind", rotation, lon_grid.shape, float(lon_grid[0, 0]), float(lon_grid[0, -1]))
                arrays, hit = shared_arrays(_REGRID_CACHE_DIR, key, lon_grid.shape,
                                            ("wind_cos", "wind_sin"), build,
                                            dtype=np.result_type(lon_grid.dtype, np.float64))
                tg["cached_rotation"] = rotation
                tg.update(arrays)
                self.geometry_cache_hits += int(hit)
                self.geometry_cache_misses += int(not hit)
                self._trim_target_grids()
            u_earth = grid_u * tg["wind_cos"] + grid_v * tg["wind_sin"]
            v_earth = -grid_u * tg["wind_sin"] + grid_v * tg["wind_cos"]
            return u_earth, v_earth
        return grid_u, grid_v

    def _get_wind_style(self, param):
        """Use legible ice-white symbols with a dark keyline at every level."""
        return {**self._get_wind_layout(param), **_WIND_BARB_STYLE}

    @staticmethod
    def _write_wind_svg(fig, output_path: Path) -> None:
        """Keep barbs/contours as vectors and embed only the existing fill grid.

        A self-contained SVG works with Leaflet's image overlay, frame cache,
        and canvas exports. It needs no extra map layer or scientific arrays.
        The raster remains available for comparisons and point-value queries.
        """
        destination = output_path.with_suffix(".wind.svg")
        destination.parent.mkdir(parents=True, exist_ok=True)
        stream = BytesIO()
        with matplotlib.rc_context({"svg.image_inline": True, "svg.hashsalt": "wx-wind-v1"}):
            fig.savefig(stream, format="svg", dpi=RENDER_DPI, transparent=True,
                        metadata={"Date": None})
        publish(destination, wind_svg(stream.getvalue()))

    def _get_wind_layout(self, param):
        """Keep the entire wind field visible and separate isotachs from solid heights."""
        surface = param in _SURFACE_WIND_PARAMS
        # Spacing, symbol length, scale, smoothing, isotachs (kt).
        layouts = {
            "wind_925mb": (42, 4.25, 1.45, 1.0, [30, 50, 70]),
            "wind_850mb": (46, 4.25, 1.45, 1.0, [35, 50, 70]),
            "wind_700mb": (44, 4.25, 1.45, 1.0, [30, 50, 70]),
            "wind_500mb": (38, 4.3, 1.5, 0.9, [50, 70, 90]),
        }
        default = (52, 4.2, 1.4, 1.0, []) if surface else (34, 4.4, 1.55, 0.8, [100, 125, 150, 175])
        cols, length, scale, sigma, levels = layouts.get(param, default)
        return {
            "fill_floor": 0.0,
            "barb_floor": 5 * 1.15078 if surface else 10.0,
            "major_contours": levels,
            "target_cols": cols,
            "resolution_scale": scale,
            "barb_length": length,
            "smooth_sigma": sigma,
            "alpha_gamma": 0.8,
            "alpha_min": 174 if surface else 154,
            "alpha_max": 248,
            "major_width": 0.38,
            "major_alpha": 0.84,
            "major_stroke": 0.5,
        }

    def _smooth_field(self, data, sigma):
        """Apply NaN-aware gaussian smoothing for display-only wind fields."""
        if sigma <= 0:
            return data
        valid = np.isfinite(data)
        if not np.any(valid):
            return data
        filled = np.where(valid, data, 0.0).astype(np.float32)
        weights = valid.astype(np.float32)
        smooth_data = gaussian_filter(filled, sigma=sigma, mode="nearest")
        smooth_weights = gaussian_filter(weights, sigma=sigma, mode="nearest")
        result = np.divide(
            smooth_data,
            smooth_weights,
            out=np.full_like(smooth_data, np.nan),
            where=smooth_weights > 1e-3,
        )
        result[~valid & (smooth_weights < 0.05)] = np.nan
        return result

    def _render_barb_product(self, param, speed_dict, u_dict, v_dict, output_path):
        """Shade a scalar wind product and add barbs (BARB_COMPONENTS).

        Wind Gusts take their direction from the 10 m wind and are scaled to the
        gust speed, so a barb reads "gusts to N kt from this direction". Where
        the sustained wind is near calm the direction is undefined and no barb
        is drawn.
        """
        speed = np.asarray(speed_dict["data"])
        if np.shape(u_dict["data"]) != speed.shape or np.shape(v_dict["data"]) != speed.shape:
            logger.warning("%s barbs skipped: component grid differs from speed grid", param)
            return self.render_overlay(param, speed_dict, output_path)
        try:
            if param == "wind_gusts":
                u = np.asarray(u_dict["data"], dtype=np.float32)
                v = np.asarray(v_dict["data"], dtype=np.float32)
                sustained = np.hypot(u, v)
                with np.errstate(divide="ignore", invalid="ignore"):
                    scale = np.where(sustained >= 1.0, speed.astype(np.float32) / sustained, np.nan)
                u_dict = {**u_dict, "data": u * scale}
                v_dict = {**v_dict, "data": v * scale}
            return self._render_wind_overlay(param, speed_dict, u_dict, v_dict, output_path)
        except Exception as exc:
            # Never lose the product over its barbs: fall back to plain shading.
            logger.warning("%s barb overlay failed, rendering shading only: %s", param, exc)
            for leftover in (output_path, output_path.with_suffix(".wind.svg")):
                Path(leftover).unlink(missing_ok=True)
            return self.render_overlay(param, speed_dict, output_path)

    def _render_wind_overlay(self, param, speed_dict, u_dict, v_dict, output_path, contour_param=None, contour_dict=None):
        """Render a professional-style wind analysis overlay."""
        speed = speed_dict["data"]
        u = u_dict["data"]
        v = v_dict["data"]
        lat = speed_dict["lat"]
        lon = speed_dict["lon"]
        lon_n = np.where(lon > 180, lon - 360, lon)
        bounds = self.get_data_bounds(lat, lon)
        south, north, west, east = bounds
        merc_south = float(_lat_to_merc(south))
        merc_north = float(_lat_to_merc(north))

        style = self._get_wind_style(param)
        target_w, target_h = self._get_mpl_resolution(lon, lat, speed, bounds)
        resolution_scale = float(style.get("resolution_scale", 1.0))
        if resolution_scale != 1.0:
            target_w = int(round(target_w * resolution_scale))
            target_h = int(round(target_h * resolution_scale))
        fig, ax = self._make_fig_ax(bounds, target_w, target_h)

        grid_speed = self._regrid(lon_n, lat, speed, bounds, target_w, target_h)
        grid_u = self._regrid(lon_n, lat, u, bounds, target_w, target_h)
        grid_v = self._regrid(lon_n, lat, v, bounds, target_w, target_h)
        tg = self._get_target_grid(bounds, target_w, target_h)

        cfg = COLOR_SCALES.get(param, COLOR_SCALES["wind_speed"])
        valid_domain_mask = np.isfinite(grid_speed)
        grid_speed = self._smooth_field(grid_speed, style["smooth_sigma"])
        grid_speed[~valid_domain_mask] = np.nan
        grid_u = self._smooth_field(grid_u, style["smooth_sigma"])
        grid_v = self._smooth_field(grid_v, style["smooth_sigma"])
        cmap, norm = self._make_cmap_norm(param)
        shaded = np.where(grid_speed >= style["fill_floor"], grid_speed, np.nan)
        normalized = norm(shaded)
        rgba = cmap(normalized, bytes=True)
        nan_mask = np.isnan(shaded)
        rgba[nan_mask] = 0
        alpha = np.clip(
            (np.nan_to_num(grid_speed, nan=0.0) - style["fill_floor"]) /
            max(cfg["vmax"] - style["fill_floor"], 1.0),
            0, 1,
        )
        if style["alpha_gamma"] != 1.0:
            alpha = np.power(alpha, style["alpha_gamma"])
        base_alpha = np.where(
            nan_mask,
            0.0,
            style["alpha_min"] +
            alpha * (style["alpha_max"] - style["alpha_min"]),
        )

        # Feather the inner edge of the data domain so fill doesn't end
        # abruptly where the model grid stops.
        if np.ndim(lon) == 2 and np.any(~valid_domain_mask):
            edge_dist = distance_transform_edt(valid_domain_mask).astype(np.float32)
            feather_px = max(8, int(min(rgba.shape[:2]) * 0.025))
            edge_fade = np.clip(edge_dist / feather_px, 0, 1)
            base_alpha = base_alpha * edge_fade

        rgba[:, :, 3] = np.clip(base_alpha, 0, 255).astype(np.uint8)

        # Outside the model grid there is no forecast. Extending edge colors
        # here produced a bright ring that looked like additional wind data.
        rgba[~valid_domain_mask, 3] = 0

        ax.imshow(
            rgba,
            extent=(west, east, merc_south, merc_north),
            origin="upper",
            interpolation="bilinear",
            zorder=1,
        )

        if contour_param and contour_dict:
            self._draw_height_contours(ax, contour_param, contour_dict, bounds, target_w, target_h, zorder=1.7, alpha_scale=0.9)

        lon_grid = tg["lon"]
        lat_merc_grid = self._mercator_grid(tg)

        # -- Isotach contours (major only — no minor clutter) ---------------
        major_levels = [
            float(level) for level in style["major_contours"]
            if cfg["vmin"] < level < cfg["vmax"]
        ]
        if major_levels:
            m_color = style.get("major_color", "#ffffff")
            m_width = style.get("major_width", 0.7)
            m_alpha = style.get("major_alpha", 0.45)
            m_stroke = style.get("major_stroke", 0.15)
            cs_major = ax.contour(
                lon_grid, lat_merc_grid, grid_speed,
                levels=major_levels,
                colors=m_color,
                linewidths=m_width,
                linestyles="dashed",
                alpha=m_alpha,
                zorder=2,
            )
            cs_major.set_path_effects([
                    pe.Stroke(
                        linewidth=m_width + 0.5,
                        foreground=(0, 0, 0, m_stroke),
                    ),
                    pe.Normal(),
            ])
            labels = ax.clabel(cs_major, inline=True, fontsize=4.5,
                               fmt=lambda value: f"{value:.0f} kt")
            for label in labels:
                label.set_color("#f4f7fb")
                label.set_path_effects([pe.withStroke(linewidth=1.1, foreground="#111827")])

        # -- Wind barbs with outline for contrast on any background --------
        # Surface shading uses mph, while meteorological barbs use knots.
        barb_u = grid_u / 1.15078 if param in _SURFACE_WIND_PARAMS else grid_u
        barb_v = grid_v / 1.15078 if param in _SURFACE_WIND_PARAMS else grid_v
        tg["source_rotation"] = u_dict.get("wind_rotation")
        u_earth, v_earth = self._rotate_to_earth_relative(lon, lat, tg, barb_u, barb_v)

        target_cols = style.get("target_cols", 24)
        skip = max(1, grid_speed.shape[1] // target_cols)

        slc = (slice(None, None, skip), slice(None, None, skip))
        b_lon = lon_grid[slc]
        b_lat = lat_merc_grid[slc]
        b_u = u_earth[slc]
        b_v = v_earth[slc]
        b_spd = grid_speed[slc]

        valid = (b_spd >= style["barb_floor"]) & np.isfinite(b_u) & np.isfinite(b_v)
        if np.any(valid):
            barb_color = style["barb_color"]
            barb_lw = style["barb_lw"]
            outline_color = style["barb_outline_color"]
            outline_lw = style["barb_outline_lw"]
            outline_alpha = style["barb_outline_alpha"]

            # Dark keyline keeps the pale symbols legible over bright wind fill.
            ax.barbs(
                b_lon[valid], b_lat[valid], b_u[valid], b_v[valid],
                length=style["barb_length"],
                linewidth=barb_lw + outline_lw,
                color=outline_color,
                alpha=outline_alpha,
                antialiased=True,
                zorder=3,
            )
            # Crisp primary barb on top.
            ax.barbs(
                b_lon[valid], b_lat[valid], b_u[valid], b_v[valid],
                length=style["barb_length"],
                linewidth=barb_lw,
                color=barb_color,
                antialiased=True,
                zorder=4,
            )

        self._write_wind_svg(fig, output_path)
        return self._mpl_to_pil(fig, output_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render_overlay(self, param, data_dict, output_path):
        """Render a single parameter as an RGBA raster overlay."""
        if param in ("mslp", "psfc"):
            return self._render_mslp(data_dict, output_path, param=param)
        if param in _HEIGHT_CONTOUR_PARAMS:
            return self._render_height_field(param, data_dict, output_path)
        scale_cfg = model_scale(param, self._palette_version)
        if scale_cfg.get("render") == "contour":
            return self._render_scalar_contour_only(param, data_dict, output_path)
        if scale_cfg.get("contours"):
            return self._render_fill_with_scalar_contours(param, data_dict, output_path)
        return self._render_fill(param, data_dict, output_path)

    def get_data_bounds(self, lat, lon):
        """Return image bounds for Leaflet ImageOverlay."""
        if self._current_model_name in _FIXED_CONUS_BOUNDS_MODELS:
            return DATA_SOUTH, DATA_NORTH, DATA_WEST, DATA_EAST
        lon_n = np.where(lon > 180, lon - 360, lon)
        south = float(np.nanmin(lat))
        north = float(np.nanmax(lat))
        west = float(np.nanmin(lon_n))
        east = float(np.nanmax(lon_n))
        return south, north, west, east

    def build_ptype_grid(self, processed, width: int = 2400):
        """Surface precip-type codes on a Web Mercator grid, for radar coloring.

        Codes: 0 rain, 1 snow, 2 sleet, 3 freezing rain, 255 outside the model.
        Uses the model's categorical type where it flags one (precip_type) and
        2 m temperature elsewhere (<= 33 F snow, else rain), so radar echoes the
        model missed still get a type. Returns (codes uint8, bounds) or None.
        """
        from .config import PTYPE_BINS

        ptype, temp = processed.get("precip_type"), processed.get("temp_2m")
        if ptype is None or temp is None:
            return None
        lat, lon = ptype["lat"], ptype["lon"]
        kind = np.floor(np.asarray(ptype["data"], dtype=np.float32) / PTYPE_BINS)
        t2m = np.asarray(temp["data"], dtype=np.float32)
        codes = np.where(np.isfinite(kind), kind, np.where(t2m <= 33.0, 1.0, 0.0)).astype(np.float32)
        codes[~np.isfinite(kind) & ~np.isfinite(t2m)] = np.nan
        bounds = self.get_data_bounds(lat, lon)
        south, north, west, east = bounds
        height = int(round(width * (float(_lat_to_merc(north)) - float(_lat_to_merc(south)))
                           / (east - west)))
        grid = self._regrid(lon, lat, codes, bounds, width, height, interp="nearest")   # nearest neighbour
        return np.where(np.isfinite(grid), grid, 255).astype(np.uint8), bounds

    def render_all_params(self, processed, output_dir, fxx,
                          run_time=None, model_name: str = "",
                          selected_params: set[str] | None = None,
                          shared_height_cache: bool = False):
        """Render all available parameters as overlays.

        Returns list of successfully rendered param names.
        """
        if not shared_height_cache:
            self.clear_hour_cache()
        self.last_render_costs = {}
        rendered = []
        selected = set(selected_params) if selected_params is not None else None
        fxx_str = f"f{fxx:02d}"
        self._current_model_name = (model_name or "").lower()

        self._palette_version = CURRENT_PALETTE_VERSION
        meta_path = output_dir / "run_meta.json"
        if meta_path.exists():
            self._palette_version = int(json.loads(meta_path.read_text()).get("palette_version", 1))

        from .processor import BARB_COMPONENTS
        from .processor import DERIVED_PARAMS as ALL_DERIVED

        wind_vector_params = {
            param for param, (u_key, v_key) in ALL_DERIVED.items()
            if param.startswith("wind_") and v_key is not None
        }
        vector_component_params = {
            key for pair in ALL_DERIVED.values() for key in pair if key is not None
        }
        barb_component_params = {key for pair in BARB_COMPONENTS.values() for key in pair}
        _SKIP_PARAMS = {
            *wind_vector_params,
            *vector_component_params,
            *barb_component_params,
            "ushear_06km", "vshear_06km", "ushear_01km", "vshear_01km",
        }

        # Save bounds metadata on first render (before param loop so
        # it is written even if a later render step raises an exception)
        bounds_file = output_dir / "bounds.json"
        if processed:
            first = next(iter(processed.values()))
            s, n, w, e = self.get_data_bounds(first["lat"], first["lon"])
            bounds_file.write_text(json.dumps({
                "south": s, "north": n, "west": w, "east": e,
            }))

        # Build set of params still needed by later render phases (wind
        # overlays, derived scalars) so we can free everything else early.
        _needed_later = set()
        for _wp, (_uk, _vk) in ALL_DERIVED.items():
            if _vk is not None and {_wp, _uk, _vk} <= set(processed):
                _needed_later.update((_wp, _uk, _vk))
                _cp = _SCALAR_HEIGHT_OVERLAYS.get(_wp)
                if _cp and _cp in processed:
                    _needed_later.add(_cp)
            elif not _wp.startswith("wind_") and _wp in processed:
                _needed_later.add(_wp)
        # Barb products need their direction components until they render.
        for _bp, _comps in BARB_COMPONENTS.items():
            if _bp in processed and set(_comps) <= set(processed):
                _needed_later.update(_comps)
        # Height contour params used by scalar fills are also needed later
        for _p in list(processed):
            _cp = _SCALAR_HEIGHT_OVERLAYS.get(_p)
            if _cp and _cp in processed:
                _needed_later.add(_cp)

        run_version = self._palette_version
        for param in list(processed):
            field = processed[param]
            if selected is not None and param not in selected:
                continue
            # A wind product published only as speed (HREF 10 m WIND) has no
            # components for the vector overlay below; shade it as a scalar.
            speed_only = param in wind_vector_params and param not in _needed_later
            if param in _SKIP_PARAMS and not speed_only:
                if param not in _needed_later:
                    del processed[param]
                continue
            out_path = output_dir / param / f"{fxx_str}.webp"
            if out_path.exists() or out_path.with_suffix(".png").exists():
                rendered.append(param)
                if param not in _needed_later:
                    del processed[param]
                continue
            # Rebuilding one product does not change any other archived palette.
            self._palette_version = run_version
            if param == "frzlvl" and run_version < 7 and (out_path.parent / ".palette7").is_file():
                self._palette_version = 7
            contour_param = _SCALAR_HEIGHT_OVERLAYS.get(param)
            barb_components = BARB_COMPONENTS.get(param)
            if barb_components and set(barb_components) <= set(processed):
                u_key, v_key = barb_components
                ok = self._timed_render(param, self._render_barb_product,
                    param, field, processed[u_key], processed[v_key], out_path)
            elif contour_param and contour_param in processed:
                ok = self._timed_render(param, self._render_fill_with_height_contours,
                    param,
                    field,
                    contour_param,
                    processed[contour_param],
                    out_path,
                )
            else:
                ok = self._timed_render(param, self.render_overlay, param, field, out_path)
            if ok:
                if param in ("kuchera_6hr", "kuchera_12hr"):
                    (output_dir / ".kuchera-v1").touch(exist_ok=True)
                rendered.append(param)
            if param not in _needed_later:
                del processed[param]

        self._palette_version = run_version
        for wind_param, (u_key, v_key) in ALL_DERIVED.items():
            if not wind_param.startswith("wind_") or v_key is None:
                continue
            if selected is not None and wind_param not in selected:
                continue
            if {wind_param, u_key, v_key} <= set(processed):
                out_path = output_dir / wind_param / f"{fxx_str}.webp"
                if not (out_path.exists() or out_path.with_suffix(".png").exists()):
                    try:
                        contour_param = _SCALAR_HEIGHT_OVERLAYS.get(wind_param)
                        ok = self._timed_render(wind_param, self._render_wind_overlay,
                            wind_param,
                            processed[wind_param],
                            processed[u_key],
                            processed[v_key],
                            out_path,
                            contour_param=contour_param,
                            contour_dict=processed.get(contour_param) if contour_param else None,
                        )
                        if ok:
                            rendered.append(wind_param)
                    except Exception as exc:
                        logger.warning("%s wind overlay failed: %s", wind_param, exc)
                else:
                    rendered.append(wind_param)
            # Free wind components after use
            for _k in (wind_param, u_key, v_key):
                processed.pop(_k, None)

        # Derived scalar magnitudes (shear, etc.) that still use fill rendering.
        for derived, (u_key, v_key) in ALL_DERIVED.items():
            if derived.startswith("wind_"):
                continue
            if selected is not None and derived not in selected:
                continue
            if derived in processed:
                out_path = output_dir / derived / f"{fxx_str}.webp"
                if not (out_path.exists() or out_path.with_suffix(".png").exists()):
                    ok = self._timed_render(derived, self.render_overlay,
                                            derived, processed[derived], out_path)
                    if ok:
                        rendered.append(derived)
                else:
                    rendered.append(derived)
                del processed[derived]

        self._height_grid_cache.clear()
        self._height_grid_cache_bytes = 0
        self._current_model_name = ""
        self._palette_version = CURRENT_PALETTE_VERSION
        return rendered
