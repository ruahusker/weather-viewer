"""Tiled full-CONUS CPU inference for StormUNet-v1 + bounded-advection-v2.

Runs exclusively on pre-issue NEXRAD scans, optical flow derived from those
scans, pre-issue GOES ABI C13/C09 imagery (when available), and FART's own
atmospheric forecast. Zero HRRR/NWP inputs enter live inference.

Reuses the single full-CONUS optical-flow advection already computed by
RadarHistory per lead, tiles only active radar footprints with raised-cosine
overlap blending, and uses a scoped torch thread count restored immediately
after inference so the rest of publish.py remains strictly single-threaded.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from .domain import grid, mask
from .sensors import CORE, PAD, domestic_coverage
from .storm_features import ECHO_KEYS, STEPS, STORM_LEADS, RadarHistory, atmosphere, projection
from .storm_model import BINS, HEADS, map_intensity
from .storm_track import Tracked, restore
from .storm_unet import (
    ENV_KEEP,
    SPATIAL_CHANNELS,
    TILE,
    _norm_abi,
    _norm_dbz,
    load_checkpoint,
    probs_from_logits,
    time_features,
)

if TYPE_CHECKING:
    from .motion import Nowcast
    from .radar_columns import RadarColumns

LOG = logging.getLogger(__name__)
DEFAULT_STRIDE = 104  # 24-cell overlap across 128x128 tiles
DEFAULT_BATCH = 4
DEFAULT_THREADS = 3


@contextmanager
def _scoped_torch_threads(n: int) -> Iterator[None]:
    prev = torch.get_num_threads()
    if n > 0 and prev != n:
        torch.set_num_threads(n)
    try:
        yield
    finally:
        if torch.get_num_threads() != prev:
            torch.set_num_threads(prev)


def tile_origins(height: int, width: int, tile: int = TILE, stride: int = DEFAULT_STRIDE) -> tuple[list[int], list[int]]:
    """Sorted unique top-left origins guaranteeing full coverage of (height, width)."""
    def _axis(size: int) -> list[int]:
        if size <= tile:
            return [0]
        pts = list(range(0, size - tile, stride))
        pts.append(size - tile)
        return sorted(set(pts))

    return _axis(height), _axis(width)


def blend_window(tile: int = TILE, floor: float = 0.05) -> np.ndarray:
    """Separable raised-cosine overlap weight window (strictly positive everywhere)."""
    t = np.linspace(0.0, np.pi, tile, dtype=np.float32)
    w = floor + (1.0 - floor) * np.sin(t) ** 2
    return np.outer(w, w).astype(np.float32)


def assemble_tile_from_adv(
    base_prev: np.ndarray,
    base_curr: np.ndarray,
    init_comp: np.ndarray,
    init_1km: np.ndarray,
    adv: np.ndarray,
    flow: np.ndarray,
    km_grid: np.ndarray,
    tile_valid: np.ndarray,
    abi_tile: np.ndarray | None = None,
) -> np.ndarray:
    """Exact 31-channel spatial input matching storm_unet.assemble_tile without re-running flow."""
    b0_ok = np.isfinite(base_prev).astype(np.float32)
    b1_ok = np.isfinite(base_curr).astype(np.float32)
    b0 = np.nan_to_num(base_prev, nan=0.0).clip(0.0, 75.0)
    b1 = np.nan_to_num(base_curr, nan=0.0).clip(0.0, 75.0)
    b_tend = np.where((b0_ok > 0) & (b1_ok > 0), (b1 - b0).clip(-40.0, 40.0) / 20.0, 0.0).astype(np.float32)

    c_ok = np.isfinite(init_comp).astype(np.float32)
    k_ok = np.isfinite(init_1km).astype(np.float32)
    c0 = np.nan_to_num(init_comp, nan=0.0).clip(0.0, 75.0)
    k0 = np.nan_to_num(init_1km, nan=0.0).clip(0.0, 75.0)
    depth_cb = np.where((c_ok > 0) & (b1_ok > 0), (c0 - b1).clip(-20.0, 50.0) / 25.0, 0.0).astype(np.float32)
    depth_ck = np.where((c_ok > 0) & (k_ok > 0), (c0 - k0).clip(-20.0, 50.0) / 25.0, 0.0).astype(np.float32)

    adv_ok = np.isfinite(adv[0]).astype(np.float32)
    adv_b_ok = np.isfinite(adv[2]).astype(np.float32)
    flow_mag = np.hypot(flow[..., 0], flow[..., 1]) / 12.0

    c_mean9 = cv2.blur(c0 / 35.0, (3, 3), borderType=cv2.BORDER_CONSTANT)
    c_f20 = cv2.blur((c0 >= 20.0).astype(np.float32), (11, 11), borderType=cv2.BORDER_CONSTANT)
    c_f35 = cv2.blur((c0 >= 35.0).astype(np.float32), (11, 11), borderType=cv2.BORDER_CONSTANT)

    if abi_tile is not None and abi_tile.shape == (4, TILE, TILE):
        ir1, wv1, ir0, wv0 = abi_tile.astype(np.float32)
        abi_ok = (np.isfinite(ir1) & np.isfinite(wv1)).astype(np.float32)
        ir_cool_ok = (np.isfinite(ir0) & np.isfinite(ir1)).astype(np.float32)
        wv_cool_ok = (np.isfinite(wv0) & np.isfinite(wv1)).astype(np.float32)
        ch_ir0 = _norm_abi(ir0, -20.0, 25.0) * np.isfinite(ir0)
        ch_ir1 = _norm_abi(ir1, -20.0, 25.0) * np.isfinite(ir1)
        ch_irc = (np.nan_to_num(ir0 - ir1, nan=0.0).clip(-30.0, 30.0) / 10.0) * ir_cool_ok
        ch_wv1 = _norm_abi(wv1, -45.0, 15.0) * np.isfinite(wv1)
        ch_wvc = (np.nan_to_num(wv0 - wv1, nan=0.0).clip(-20.0, 20.0) / 8.0) * wv_cool_ok
    else:
        z = np.zeros((TILE, TILE), dtype=np.float32)
        ch_ir0 = ch_ir1 = ch_irc = ch_wv1 = ch_wvc = abi_ok = z

    inner = ((km_grid >= 15.1) & (km_grid <= 143.9)).astype(np.float32)
    spatial = [
        _norm_dbz(b0),
        _norm_dbz(b1),
        b_tend,
        b0_ok,
        b1_ok,
        _norm_dbz(c0),
        _norm_dbz(k0),
        _norm_dbz(b1),
        depth_cb,
        depth_ck,
        c_ok,
        k_ok,
        _norm_dbz(adv[0]),
        _norm_dbz(adv[1]),
        _norm_dbz(adv[2]),
        adv_ok,
        adv_b_ok,
        (flow[..., 0] / 12.0).clip(-2.0, 2.0),
        (flow[..., 1] / 12.0).clip(-2.0, 2.0),
        flow_mag.clip(0.0, 2.0),
        (np.nan_to_num(km_grid, nan=180.0) / 150.0).clip(0.0, 1.5),
        c_mean9,
        c_f20,
        c_f35,
        ch_ir0,
        ch_ir1,
        ch_irc,
        ch_wv1,
        ch_wvc,
        abi_ok,
        inner * tile_valid.astype(np.float32),
    ]
    assert len(spatial) == SPATIAL_CHANNELS
    return np.stack(spatial, axis=0).astype(np.float32)


def _nearest_radar_km(lon_grid: np.ndarray, lat_grid: np.ndarray) -> np.ndarray:
    """Approximate range in km from nearest NEXRAD site across the CONUS mosaic."""
    loc_file = Path(__file__).with_name("nexrad_locations.json")
    if not loc_file.is_file():
        return np.full(lon_grid.shape, 80.0, dtype=np.float32)
    sites = json.loads(loc_file.read_text())
    r_lon = np.array([float(v[0]) for v in sites.values()], dtype=np.float32)
    r_lat = np.array([float(v[1]) for v in sites.values()], dtype=np.float32)
    # Local equirectangular scaling accurate within ~1-2% across CONUS radar ranges.
    cos_lat = np.cos(np.radians(38.0))
    pts_r = np.column_stack((r_lon * 111.32 * cos_lat, r_lat * 110.57))
    tree = cKDTree(pts_r)
    flat = np.column_stack((lon_grid.ravel() * 111.32 * cos_lat, lat_grid.ravel() * 110.57))
    km, _ = tree.query(flat, k=1)
    return km.reshape(lon_grid.shape).astype(np.float32)


def _changes(initial: np.ndarray, moved: np.ndarray, issued: np.ndarray) -> dict[str, int]:
    ok = np.isfinite(initial) & np.isfinite(moved) & np.isfinite(issued)
    return {
        "matched": int(ok.sum()),
        "formation": int((ok & (initial < 5) & (moved < 5) & (issued >= 20)).sum()),
        "decay": int((ok & (initial >= 20) & (moved >= 20) & (issued < 20)).sum()),
        "growth_10dbz": int((ok & (moved >= 5) & (issued >= moved + 10)).sum()),
        "weakening_10dbz": int((ok & (moved >= 15) & (issued <= moved - 10)).sum()),
    }


def _abi_stack_from_motion(motion: Nowcast) -> np.ndarray | None:
    """Extract [C13_t0, C09_t0, C13_t-20, C09_t-20] on the CORE grid if both scans exist."""
    try:
        a, b = motion.previous, motion.latest
        if a is None or b is None or getattr(a, "abi", None) is None or getattr(b, "abi", None) is None:
            return None
        abi_prev = a.abi  # (2, H_pad, W_pad) -> C13, C09
        abi_curr = b.abi
        if abi_prev.shape[0] < 2 or abi_curr.shape[0] < 2:
            return None
        return np.stack(
            (abi_curr[0][CORE], abi_curr[1][CORE], abi_prev[0][CORE], abi_prev[1][CORE]),
            axis=0,
        ).astype(np.float32)
    except Exception:
        return None


def predict_tiled(
    models: list,
    base_prev: np.ndarray,
    base_curr: np.ndarray,
    init_comp: np.ndarray,
    init_1km: np.ndarray,
    adv: np.ndarray,
    flow: np.ndarray,
    km_grid: np.ndarray,
    valid_mask: np.ndarray,
    env_tile_fn,
    tfeat: np.ndarray,
    abi_stack: np.ndarray | None = None,
    *,
    stride: int = DEFAULT_STRIDE,
    batch_size: int = DEFAULT_BATCH,
    threads: int = DEFAULT_THREADS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run tiled 2-member StormUNet inference over active cells only.

    Returns ``(probs, weight_sum, n_tiles)`` where ``probs`` has shape
    ``(HEADS, BINS-1, H, W)`` float32 averaged across overlapping raised-cosine tiles.
    """
    h, w = base_curr.shape
    ys, xs = tile_origins(h, w, TILE, stride)
    win = blend_window(TILE)
    p_sum = np.zeros((HEADS, BINS - 1, h, w), dtype=np.float32)
    w_sum = np.zeros((h, w), dtype=np.float32)

    active: list[tuple[int, int]] = []
    for y0 in ys:
        for x0 in xs:
            if valid_mask[y0 : y0 + TILE, x0 : x0 + TILE].any():
                active.append((y0, x0))
    if not active:
        return p_sum, w_sum, 0

    def _pad_crop(arr: np.ndarray, y0: int, x0: int, fill: float = np.nan) -> np.ndarray:
        th, tw = min(TILE, h - y0), min(TILE, w - x0)
        if th == TILE and tw == TILE:
            return arr[y0 : y0 + TILE, x0 : x0 + TILE]
        out = np.full((TILE, TILE), fill, dtype=arr.dtype)
        out[:th, :tw] = arr[y0 : y0 + th, x0 : x0 + tw]
        return out

    with _scoped_torch_threads(threads), torch.inference_mode():
        for i in range(0, len(active), batch_size):
            batch_coords = active[i : i + batch_size]
            xb_list, eb_list = [], []
            for y0, x0 in batch_coords:
                bp = _pad_crop(base_prev, y0, x0)
                bc = _pad_crop(base_curr, y0, x0)
                ic = _pad_crop(init_comp, y0, x0)
                ik = _pad_crop(init_1km, y0, x0)
                a0 = _pad_crop(adv[0], y0, x0)
                a1 = _pad_crop(adv[1], y0, x0)
                a2 = _pad_crop(adv[2], y0, x0)
                tv = _pad_crop(valid_mask, y0, x0, fill=False)
                km = _pad_crop(km_grid, y0, x0, fill=180.0)
                fl = np.zeros((TILE, TILE, 2), dtype=np.float32)
                th, tw = min(TILE, h - y0), min(TILE, w - x0)
                fl[:th, :tw] = flow[y0 : y0 + th, x0 : x0 + tw]
                abi_t = None
                if abi_stack is not None:
                    abi_t = np.full((4, TILE, TILE), np.nan, dtype=np.float32)
                    abi_t[:, :th, :tw] = abi_stack[:, y0 : y0 + th, x0 : x0 + tw]
                xb_list.append(
                    assemble_tile_from_adv(bp, bc, ic, ik, np.stack((a0, a1, a2)), fl, km, tv, abi_t)
                )
                eb_list.append(env_tile_fn(y0, x0))
            xb = torch.from_numpy(np.stack(xb_list))
            eb = torch.from_numpy(np.stack(eb_list))
            tb = torch.from_numpy(np.broadcast_to(tfeat[None], (len(batch_coords), len(tfeat))).copy())
            pb = (sum(probs_from_logits(m(xb, eb, tb)) for m in models) / len(models)).numpy()
            for j, (y0, x0) in enumerate(batch_coords):
                th, tw = min(TILE, h - y0), min(TILE, w - x0)
                ww = win[:th, :tw]
                p_sum[:, :, y0 : y0 + th, x0 : x0 + tw] += pb[j, :, :th, :tw] * ww[None, None]
                w_sum[y0 : y0 + th, x0 : x0 + tw] += ww

    nz = w_sum > 0
    if nz.any():
        p_sum[:, :, nz] /= w_sum[None, None, nz]
    return p_sum, w_sum, len(active)


class UNetEvolution:
    """Drop-in replacement for storm_live.Evolution using tiled StormUNet-v1 + Tracked."""

    @classmethod
    def create(
        cls,
        folder: Path,
        motion: Nowcast,
        columns: RadarColumns,
        now: int,
        points: np.ndarray,
        local: np.ndarray,
        initial: np.ndarray,
    ) -> UNetEvolution | None:
        if motion.radar is None or not columns.data:
            return None
        valid = np.isfinite(motion.previous.dbz[CORE]) & np.isfinite(motion.latest.dbz[CORE])
        selection = valid[mask()]
        for name in ECHO_KEYS:
            cells = selection if name == "base_echo" else selection & np.isfinite(columns.data[name])
            fraction = domestic_coverage(np.where(cells, 1.0, np.nan))
            if fraction < (0.60 if name == "base_echo" else 0.20):
                return None
        use = np.flatnonzero(selection)
        y, x = np.nonzero(mask() & valid)
        if not len(use) or len(y) != len(use):
            raise ValueError("Unknown radar coverage")
        gridded = np.full((*mask().shape, 2), np.nan, np.float32)
        for index, key in enumerate(ECHO_KEYS[:2]):
            gridded[y, x, index] = columns.data[key][use]
        scene = RadarHistory(
            motion.previous.dbz[CORE],
            motion.latest.dbz[CORE],
            motion.radar[CORE],
            gridded[..., 0],
            gridded[..., 1],
        )
        base_prev = motion.previous.dbz[CORE].astype(np.float32, copy=False)
        abi_stack = _abi_stack_from_motion(motion)
        return cls(folder, scene, base_prev, now, points, local, initial, use, y, x, valid, abi_stack)

    def __init__(
        self,
        folder: Path,
        scene: RadarHistory,
        base_prev: np.ndarray,
        now: int,
        points: np.ndarray,
        local: np.ndarray,
        initial: np.ndarray,
        use: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
        valid_mask: np.ndarray,
        abi_stack: np.ndarray | None = None,
    ) -> None:
        self.models = [load_checkpoint(folder / f"network-{i}.pt", "cpu")[0] for i in (1, 2)]
        self.cuts = np.load(folder / "cutoffs.npy", allow_pickle=False)
        ver = json.loads((folder / "verification.json").read_text())
        self.detail: Tracked | None = restore(ver["detail"]) if ver.get("detail") is not None else None
        self.scene, self.now = scene, now
        self.cells = len(points)
        self.sites = points[local]
        self.first = initial
        self.use = use
        self.y = y.astype("i4")
        self.x = x.astype("i4")
        self.valid_mask = valid_mask
        self.abi_stack = abi_stack
        self.launch = scene.initial[y, x]
        self.stats: dict[str, dict] = {}
        self.last_tiles = 0

        lon_g, lat_g = grid()
        self.lon_g = lon_g.astype(np.float32)
        self.lat_g = lat_g.astype(np.float32)
        self.km_grid = _nearest_radar_km(self.lon_g, self.lat_g)
        self.base_prev = base_prev.astype(np.float32, copy=False)
        self.base_curr = scene.initial[..., 2].astype(np.float32, copy=False)
        self.init_comp = scene.initial[..., 0].astype(np.float32, copy=False)
        self.init_1km = scene.initial[..., 1].astype(np.float32, copy=False)
        self.flow = scene.flow.astype(np.float32, copy=False)

        # Precompute projection weights for every tile center once.
        ys, xs = tile_origins(*self.base_curr.shape, TILE, DEFAULT_STRIDE)
        centers = []
        keys = []
        h, w = self.base_curr.shape
        for y0 in ys:
            for x0 in xs:
                cy = min(h - 1, y0 + TILE // 2)
                cx = min(w - 1, x0 + TILE // 2)
                centers.append([float(self.lon_g[cy, cx]), float(self.lat_g[cy, cx]), 0.0])
                keys.append((y0, x0))
        proj = projection(self.sites, np.array(centers, dtype=np.float32))
        self._tile_proj = {k: proj[i] for i, k in enumerate(keys)}

    def fields(
        self,
        h: int,
        core: np.ndarray,
        upper: np.ndarray,
        *,
        background: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
        contrast: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        if h not in STORM_LEADS or h != self.scene.lead + 1:
            raise ValueError("Unexpected radar lead")
        moved = self.scene.advance(h)
        env_sites = atmosphere(self.now, h, self.first, core, upper, self.sites)
        adv_chw = moved.transpose(2, 0, 1).astype(np.float32, copy=False)
        tfeat = time_features(self.now, h)

        def _env_tile(y0: int, x0: int) -> np.ndarray:
            vec = (self._tile_proj[(y0, x0)] @ env_sites).astype(np.float32)
            return vec[list(ENV_KEEP)]

        probs_grid, _, n_tiles = predict_tiled(
            self.models,
            self.base_prev,
            self.base_curr,
            self.init_comp,
            self.init_1km,
            adv_chw,
            self.flow,
            self.km_grid,
            self.valid_mask,
            _env_tile,
            tfeat,
            self.abi_stack,
        )
        self.last_tiles = n_tiles

        p_pts = probs_grid[:, :, self.y, self.x].transpose(2, 0, 1)  # (N_use, HEADS, BINS-1)
        out = map_intensity(p_pts, self.cuts[h - 1]).astype(np.float32)
        out[~np.isfinite(self.launch)] = np.nan
        both = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1])
        out[both, 1] = np.minimum(out[both, 1], out[both, 0])
        np.rint(out * 100.0, out=out)
        out /= 100.0

        if self.detail is not None:
            displacement = (self.scene.pos[self.y, self.x] - self.scene.origin[self.y, self.x]) / (h * STEPS)
            out = self.detail.apply(self.y, self.x, displacement, h, self.launch, moved[self.y, self.x], out)
        if not np.array_equal(np.isfinite(out), np.isfinite(self.launch)):
            raise ValueError("StormUNet forecast changed radar data coverage")

        if background is not None:
            from .echo_blend import combine

            if (
                background.shape != (self.cells, len(ECHO_KEYS))
                or confidence is None
                or contrast is None
                or contrast.shape != (self.cells,)
            ):
                raise ValueError("Missing continental echo context")
            out = combine(out, background[self.use], confidence, h, contrast[self.use])

        diagnostics = {}
        result = {}
        for k, name in enumerate(ECHO_KEYS):
            diagnostics[name] = _changes(self.launch[:, k], moved[self.y, self.x, k], out[:, k])
            field = np.full(self.cells, np.nan, np.float32) if background is None else background[:, k].copy()
            field[self.use] = out[:, k]
            result[name] = field
        diagnostics["unet_tiles"] = n_tiles
        self.stats[str(h)] = diagnostics
        return result
