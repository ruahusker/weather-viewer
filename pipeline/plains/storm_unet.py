"""2D spatiotemporal multi-scale U-Net for radar reflectivity evolution (F01-F12).

Replaces pixel-wise reflectivity MLPs with a compact residual U-Net operating
on full 3 km radar-centered 2D tiles (128 x 128 cells). Predicts monotonic
exceedance probabilities across 11 dBZ thresholds (5..55 dBZ) plus a clear-air
class for all three reflectivity layers (composite, 1 km AGL, base sweep).

Observation-only boundary: inputs contain exclusively NEXRAD Level II/III
measurements, optical-flow advection derived from the two pre-issue base sweeps,
GOES ABI infrared/water-vapor imagery at or before issue time, static range
geometry, time, and FART's own atmospheric forecasts. No site identifiers,
absolute coordinates, future observations, or NWP products enter the model.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .motion import STEP_MINUTES, project, velocity
from .storm_features import ECHO_KEYS, STEPS, STORM_LEADS, WEATHER_CHANNELS
from .storm_model import BINS, HEADS, LEVELS, chances, map_intensity

TILE = 128
# Spatial channels (all normalized, finite, zero-filled outside valid masks):
#  0..2  : base(t-20m), base(t0), base tendency (t0 - t-20m)
#  3..4  : base(t-20m) valid, base(t0) valid
#  5..7  : initial composite, initial 1 km, initial base (from volume/sweep)
#  8..9  : vertical depth (comp - base), low-level depth (comp - 1km)
# 10..11 : initial comp/1km valid mask
# 12..14 : optical-flow advected composite, 1 km, base at lead h
# 15..16 : advected validity mask, advection flow (u, v) -> 15..17
# 18..19 : flow speed, radial range / 150 km
# 20..22 : comp local 9 km mean, comp >=20 dBZ 33 km frac, comp >=35 dBZ 33 km frac
# 23..28 : GOES ABI C13(t-20m), C13(t0), C13 cooling, C09(t0), C09 cooling, ABI valid
# 29..30 : inner-range mask (15.1..143.9 km), tile-valid mask
# Plus 20 summary weather channels broadcast spatially? Better: pass the full
# WEATHER_CHANNELS (40) through a FiLM/broadcast head AND 12 key mesoscale
# environment maps (spatialized or tile-averaged) so the spatial trunk stays lean.
SPATIAL_CHANNELS = 31
# Exclude site lat/lon (indices 34..35 in storm_features.atmosphere) from shortcuts.
ENV_KEEP = tuple(i for i in range(WEATHER_CHANNELS) if i not in (34, 35))
ENV_CHANNELS = len(ENV_KEEP)  # 38 pure physical/time features
TIME_CHANNELS = 7  # lead/12, log1p(lead)/3, exp(-lead/3), sin/cos hour, sin/cos doy
TOTAL_IN = SPATIAL_CHANNELS + 8  # compact spatial input to stem (core env via FiLM!)

VERSION = 1
ABI_MISSING = -128
# Selected weather indices from storm_features.atmosphere for spatial tiling:
# ts, td, spread, u, v, mslp, pop, thunder, lapse(850-500), 0-6km shear, dq(low), delta_p
SPATIAL_ENV_IDX = (0, 1, 2, 3, 4, 7, 11, 14, 22, 33, 23, 20)
TILE_CHANNELS = SPATIAL_CHANNELS + len(SPATIAL_ENV_IDX)  # 43 (31 spatial + 12 broadcast in forward)
ENV_FULL_DIM = WEATHER_CHANNELS  # keep all 40 in cache; drop lat/lon (34, 35) before FiLM
# Indices into ENV_KEEP for the 12 broadcast channels (adjusted for removing 34, 35):
ENV_KEEP_POS = tuple(ENV_KEEP.index(i) for i in SPATIAL_ENV_IDX)


def _norm_dbz(a: np.ndarray) -> np.ndarray:
    return (np.nan_to_num(a, nan=0.0).clip(0.0, 75.0) / 35.0).astype(np.float32)


def _norm_abi(a: np.ndarray, center: float, scale: float) -> np.ndarray:
    return ((np.nan_to_num(a, nan=center).clip(-110.0, 60.0) - center) / scale).astype(np.float32)


def _safe_group_norm(channels: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class FiLMResBlock(nn.Module):
    """Residual 3x3 conv block modulated by lead time and FART environment."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = _safe_group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = _safe_group_norm(out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class StormUNet(nn.Module):
    """Compact 4-stage 2D residual U-Net with FiLM environment conditioning.

    Input:
      x    : (B, TILE_CHANNELS, H, W) radar, advection, ABI, range, local env
      env  : (B, ENV_CHANNELS) FART tile-mean atmosphere (no lat/lon/site ID)
      time : (B, TIME_CHANNELS) lead and cyclic clock/season features
    Output:
      logits : (B, HEADS, BINS, H, W) for composite, 1 km AGL, and base sweep
    """

    def __init__(
        self,
        in_channels: int = TILE_CHANNELS,
        env_channels: int = ENV_CHANNELS,
        time_channels: int = TIME_CHANNELS,
        base_width: int = 32,
        dropout: float = 0.06,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.env_channels = env_channels
        self.time_channels = time_channels
        self.base_width = base_width
        self.dropout = dropout
        w1, w2, w3, w4 = base_width, base_width * 2, base_width * 3, base_width * 4
        cond_dim = w2 * 2

        self.register_buffer("env_center", torch.zeros(env_channels))
        self.register_buffer("env_scale", torch.ones(env_channels))
        self.cond_mlp = nn.Sequential(
            nn.Linear(env_channels + time_channels, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Encoder (128 -> 64 -> 32 -> 16)
        self.enc1 = FiLMResBlock(in_channels, w1, cond_dim, dropout=0.0)
        self.enc2 = FiLMResBlock(w1, w2, cond_dim, dropout=dropout * 0.5)
        self.enc3 = FiLMResBlock(w2, w3, cond_dim, dropout=dropout)
        self.bot = FiLMResBlock(w3, w4, cond_dim, dropout=dropout)
        self.pool = nn.AvgPool2d(2)

        # Decoder (16 -> 32 -> 64 -> 128)
        self.dec3 = FiLMResBlock(w4 + w3, w3, cond_dim, dropout=dropout)
        self.dec2 = FiLMResBlock(w3 + w2, w2, cond_dim, dropout=dropout * 0.5)
        self.dec1 = FiLMResBlock(w2 + w1, w1, cond_dim, dropout=0.0)

        self.head = nn.Sequential(
            nn.Conv2d(w1, w1, 3, padding=1, bias=False),
            _safe_group_norm(w1),
            nn.SiLU(inplace=True),
            nn.Conv2d(w1, HEADS * BINS, 1),
        )
        # Initialize bias favoring clear air (~85% clear cells) for stable warmup.
        with torch.no_grad():
            bias = torch.zeros(HEADS, BINS)
            bias[:, 0] = 2.5
            bias[:, 1:] = torch.linspace(-0.2, -3.5, BINS - 1)
            self.head[-1].bias.copy_(bias.reshape(-1))

    def forward(self, x: Tensor, env: Tensor, tfeat: Tensor) -> Tensor:
        env_n = ((env - self.env_center) * self.env_scale).clamp(-5.0, 5.0)
        if self.training:
            # Prevent thousands of neighboring cells from using weather as a case ID.
            env_n = env_n + 0.08 * torch.randn_like(env_n)
        cond = self.cond_mlp(torch.cat((env_n, tfeat), dim=-1))

        # Allow callers to pass either SPATIAL_CHANNELS (31) or full TILE_CHANNELS (43).
        if x.size(1) == SPATIAL_CHANNELS:
            b_env = env_n[:, list(ENV_KEEP_POS), None, None].expand(-1, -1, x.size(2), x.size(3))
            x = torch.cat((x, b_env), dim=1)

        e1 = self.enc1(x, cond)
        e2 = self.enc2(self.pool(e1), cond)
        e3 = self.enc3(self.pool(e2), cond)
        b = self.bot(self.pool(e3), cond)

        d3 = self.dec3(torch.cat((F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3), dim=1), cond)
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), dim=1), cond)
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), dim=1), cond)
        return self.head(d1).reshape(x.size(0), HEADS, BINS, x.size(2), x.size(3))


def time_features(issue_hour: int, lead: int) -> np.ndarray:
    """Deterministic issue/valid cyclic time features (no observations)."""
    valid_h = issue_hour + lead
    diurnal = (valid_h % 24) * (2.0 * math.pi / 24.0)
    season = valid_h * (2.0 * math.pi / (24.0 * 365.2425))
    return np.array(
        [
            lead / 12.0,
            math.log1p(lead) / 3.0,
            math.exp(-lead / 3.0),
            math.sin(diurnal),
            math.cos(diurnal),
            math.sin(season),
            math.cos(season),
        ],
        dtype=np.float32,
    )


def center_tile_coords(rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Place radar tile pixels inside a centered TILE x TILE canvas."""
    r0 = int(round(0.5 * (int(rows.min()) + int(rows.max())) - TILE * 0.5))
    c0 = int(round(0.5 * (int(cols.min()) + int(cols.max())) - TILE * 0.5))
    y = rows.astype(np.int32) - r0
    x = cols.astype(np.int32) - c0
    if y.min() < 0 or x.min() < 0 or y.max() >= TILE or x.max() >= TILE:
        raise ValueError(
            f"Radar footprint exceeds {TILE}x{TILE} tile: y=[{y.min()},{y.max()}], x=[{x.min()},{x.max()}]"
        )
    return y, x, r0, c0


def advect_tile(base_prev: np.ndarray, base_curr: np.ndarray, init_stack: np.ndarray, lead: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute backward optical flow strictly from pre-issue base sweeps and advect."""
    flow = velocity(base_prev, base_curr, radar=True, minutes=STEP_MINUTES)
    h, w = base_curr.shape
    origin = np.stack(
        np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), axis=-1
    )
    pos = origin.copy()
    for _ in range(lead * STEPS):
        pos = pos + cv2.remap(
            flow, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    advected = np.stack([project(init_stack[k], pos, True) for k in range(3)], axis=0)
    delta = (pos - origin) / max(1.0, float(lead * STEPS))
    return advected.astype(np.float32), delta.astype(np.float32), flow.astype(np.float32)


def assemble_tile(
    base_prev: np.ndarray,
    base_curr: np.ndarray,
    init_comp: np.ndarray,
    init_1km: np.ndarray,
    km_grid: np.ndarray,
    tile_valid: np.ndarray,
    env_vec: np.ndarray,
    lead: int,
    abi_tile: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (TILE_CHANNELS, TILE, TILE) input tensor and (3, TILE, TILE) motion baseline.

    All arrays must already be aligned onto the (TILE, TILE) grid.
    ``abi_tile`` if provided has shape (4, TILE, TILE): [C13_t0, C09_t0, C13_t-20, C09_t-20]
    in degrees Celsius with NaN for missing cells.
    """
    init_stack = np.stack((init_comp, init_1km, base_curr), axis=0).astype(np.float32)
    adv, _, flow = advect_tile(base_prev, base_curr, init_stack, lead)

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
    env_clean = np.asarray(env_vec, dtype=np.float32)
    if env_clean.shape != (WEATHER_CHANNELS,) or not np.isfinite(env_clean).all():
        raise ValueError("Invalid FART tile environment vector")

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
    x = np.stack(spatial, axis=0).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite StormUNet tile feature")
    return x, adv


def probs_from_logits(logits: Tensor) -> Tensor:
    """Monotonic exceedance probabilities shape (B, HEADS, BINS-1, H, W)."""
    return chances(logits.permute(0, 3, 4, 1, 2)).permute(0, 3, 4, 1, 2)


def tile_exceedance_loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Multi-threshold ordinal BCE + soft Dice/FSS at 20 and 35 dBZ on valid cells.

    logits: (B, HEADS, BINS, H, W)
    target: (B, HEADS, H, W) in dBZ (clear <= 0 or -32)
    valid : (B, HEADS, H, W) bool/float mask
    """
    mask = valid.float()
    denom = mask.sum().clamp_min(1.0)
    t_clean = torch.nan_to_num(target, nan=-32.0)

    # 1. Cross-entropy over discrete reflectivity bins (0=clear, 1..11 = 5..55 dBZ).
    edges = torch.tensor(LEVELS, device=logits.device, dtype=t_clean.dtype)
    cls_idx = (t_clean.unsqueeze(-1) >= edges).sum(dim=-1).long().clamp(0, BINS - 1)
    # Weight heavier echoes moderately so clear air doesn't drown convective cores.
    cls_w = 1.0 + 0.15 * cls_idx.float()
    ce = F.cross_entropy(logits.permute(0, 2, 1, 3, 4), cls_idx, reduction="none")
    ce_loss = (ce * mask * cls_w).sum() / (mask * cls_w).sum().clamp_min(1.0)

    # 2. Monotonic exceedance BCE at all 11 thresholds (5..55 dBZ).
    p_exc = probs_from_logits(logits).clamp(1.0e-6, 1.0 - 1.0e-6)  # (B, H, 11, Y, X)
    y_exc = (t_clean.unsqueeze(2) >= edges[None, None, :, None, None]).float()
    w_exc = mask.unsqueeze(2)
    # Extra emphasis on 20 dBZ (idx 3), 35 dBZ (idx 6), and 45 dBZ (idx 8).
    thr_w = torch.ones((1, 1, BINS - 1, 1, 1), device=logits.device)
    thr_w[:, :, 3] = 2.0
    thr_w[:, :, 6] = 3.0
    thr_w[:, :, 8] = 2.0
    bce = F.binary_cross_entropy(p_exc, y_exc, reduction="none")
    bce_loss = (bce * w_exc * thr_w).sum() / (w_exc * thr_w).sum().clamp_min(1.0)

    # 3. Soft neighborhood/Dice loss at 20 dBZ and 35 dBZ for spatial sharpness.
    dice_total = logits.new_tensor(0.0)
    for thr_idx, weight in ((3, 0.5), (6, 0.5)):
        pr = p_exc[:, :, thr_idx] * mask
        gt = y_exc[:, :, thr_idx] * mask
        inter = (pr * gt).sum(dim=(-2, -1))
        union = pr.sum(dim=(-2, -1)) + gt.sum(dim=(-2, -1))
        active = gt.sum(dim=(-2, -1)) > 5.0
        if active.any():
            dice = 1.0 - (2.0 * inter[active] + 1.0) / (union[active] + 1.0)
            dice_total = dice_total + weight * dice.mean()
    return ce_loss + 1.6 * bce_loss + 0.35 * dice_total


def save_checkpoint(model: StormUNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "version": VERSION,
            "tile": TILE,
            "in_channels": model.in_channels,
            "env_channels": model.env_channels,
            "time_channels": model.time_channels,
            "base_width": model.base_width,
            "dropout": model.dropout,
            "state": state,
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[StormUNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["version"] != VERSION or obj["tile"] != TILE:
        raise ValueError("Incompatible StormUNet checkpoint")
    model = StormUNet(
        in_channels=obj["in_channels"],
        env_channels=obj["env_channels"],
        time_channels=obj["time_channels"],
        base_width=obj["base_width"],
        dropout=obj["dropout"],
    )
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


@torch.inference_mode()
def predict_tile_probs(
    models: list[StormUNet], x: np.ndarray, env: np.ndarray, tfeat: np.ndarray
) -> np.ndarray:
    """Return averaged exceedance probabilities (HEADS, BINS-1, TILE, TILE)."""
    xt = torch.from_numpy(x[None]).float()
    et = torch.from_numpy(env[None]).float()
    tt = torch.from_numpy(tfeat[None]).float()
    out = None
    for m in models:
        p = probs_from_logits(m(xt, et, tt))[0].numpy()
        out = p if out is None else out + p
    return out / len(models)


def decode_tile(probs: np.ndarray, cutoffs: np.ndarray, initial_valid: np.ndarray) -> np.ndarray:
    """Convert (HEADS, BINS-1, TILE, TILE) probabilities to dBZ with exact masks."""
    flat = probs.transpose(2, 3, 0, 1).reshape(-1, HEADS, BINS - 1)
    dbz = map_intensity(flat, cutoffs).reshape(TILE, TILE, HEADS).transpose(2, 0, 1)
    dbz[~initial_valid] = np.nan
    both = np.isfinite(dbz[0]) & np.isfinite(dbz[1])
    dbz[1, both] = np.minimum(dbz[1, both], dbz[0, both])
    np.rint(dbz * 100.0, out=dbz)
    return dbz / 100.0
