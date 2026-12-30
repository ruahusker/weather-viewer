"""Wave 2: 100% observation-only 21 km multi-sensor dual-rate 3D core (`NeuralAtmosV3Core`).

Addresses every bottleneck discovered in `NeuralAtmos-v2` vs `NeuralAtmos-v1`:
  1. 5-level DS-FiLM U-Net on 384x240 (`384 -> 192 -> 96 -> 48 -> 24x15` global
     Pacific-to-Atlantic synoptic bottleneck) with wider `c1=64` stem for 101 inputs.
  2. Native Wave 2 multi-sensor decoders matching our exact observation archives:
     - `decode_goes_ctx` (7 ch): GOES-East/West raw `C08/C09/C10/C12/C13/C15` + mask
     - `decode_f00_refl_ctx` (2 ch): F00 NEXRAD mosaic (`f00_refl_v2`) + domain mask
     - `decode_atms_ctx` (7 ch): NOAA-20/21 ATMS 183 GHz Ch 18-22 + pass age + mask
  3. Dual-rate continuous-time stepping: `1h` steps across `F00-F18` for crisp
     diurnal/frontal/convective timing, seamlessly transitioning to `3h` steps
     through `F60` (or `F120`), with physical semi-Lagrangian advection distance
     and residual tendency scaled cleanly by `dt_hours`.
  4. `warm_start_from_v2(v3_model, v2_ckpt)` preserving `NeuralAtmos-v2`'s trained
     weights while zero-initializing only newly added capacity slices & 5th level.
  5. Rebalanced surface/precip loss weights (`REBALANCED_V3_LOSS_WEIGHTS`) restoring
     surface T2m/Td2m/MSLP/wet gradient share to ~32% while preserving 925/250 hPa.

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .neural_atmos import (
    GRAV,
    HPA_TO_Z1000,
    KT_TO_MS,
    OMEGA,
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    _DSFiLMResBlock,
    magnus_rh,
    sample_sites,
)
from .neural_atmos_v2 import (
    ATMOS_V2_CTX_CH,
    ATMOS_V2_DIAG_CH,
    ATMOS_V2_STATE_CH,
    NeuralAtmosV2Analyzer,
    NeuralAtmosV2Grid,
    STATE_V2_SCALE,
    STEP_V2_LIMIT,
    T925_OFF,
    TD925_OFF,
    decode_goes_ctx,
)

V3_VERSION = "neural-atmos-v3-21km-multisensor-1h3h"

# F00 NEXRAD uint8 archive decoding constants (matches scripts/build_f00_refl_v2_archive.py)
REFL_DBZ_MIN = 5.0
REFL_DBZ_MAX = 75.0
REFL_DBZ_STEP = (REFL_DBZ_MAX - REFL_DBZ_MIN) / 254.0

# ATMS 183 GHz uint8 archive decoding constants (matches scripts/build_atms_v2_archive.py)
ATMS_BT_MIN = 150.0
ATMS_BT_MAX = 310.0
ATMS_BT_STEP = (ATMS_BT_MAX - ATMS_BT_MIN) / 254.0
ATMS_BT_MEAN = np.array([250.0, 255.0, 260.0, 265.0, 272.0], dtype=np.float32)  # bt18..bt22
ATMS_BT_STD = np.array([14.0, 13.0, 12.0, 12.0, 12.0], dtype=np.float32)
ATMS_AGE_MAX_H = 8.0
ATMS_AGE_STEP = ATMS_AGE_MAX_H / 254.0

# Restores surface & precip gradient share (~32%, matching v1) while retaining 925/250 hPa skill
REBALANCED_V3_LOSS_WEIGHTS = {
    "mslp": 2.00,
    "t2": 1.40,
    "td2": 1.10,
    "w10": 0.80,
    "wet_st": 0.40,
    "z9": 0.35,
    "t9": 0.30,
    "td9": 0.30,
    "uv9": 0.25,
    "z8": 0.65,
    "t8": 0.45,
    "td8": 0.45,
    "uv8": 0.40,
    "z7": 0.65,
    "t7": 0.50,
    "td7": 0.70,
    "uv7": 0.40,
    "z5": 1.10,
    "uv5": 0.65,
    "z2": 0.45,
    "uv2": 0.35,
    "grad": 0.45,
    "wet_bce": 0.70,
    "sat_bce": 0.55,
}


def decode_f00_refl_ctx(u8_2: np.ndarray | Tensor) -> np.ndarray | Tensor:
    """Decode `f00_refl_v2` uint8 `(B, 2, NY, NX)` into normalized `(B, 2, NY, NX)` `[refl_norm, refl_mask]`."""
    if isinstance(u8_2, Tensor):
        code = u8_2[:, 0:1]
        mask = (u8_2[:, 1:2] != 0).float()
        echo = (code != 0) & (u8_2[:, 1:2] != 0)
        dbz = REFL_DBZ_MIN + (code.float() - 1.0) * REFL_DBZ_STEP
        refl = torch.where(echo, (dbz / 60.0).clamp(0.0, 1.3), torch.zeros_like(dbz))
        return torch.cat((refl, mask), dim=1)
    code = u8_2[:, 0:1]
    mask = (u8_2[:, 1:2] != 0).astype(np.float32)
    echo = (code != 0) & (u8_2[:, 1:2] != 0)
    dbz = REFL_DBZ_MIN + (code.astype(np.float32) - 1.0) * REFL_DBZ_STEP
    refl = np.where(echo, np.clip(dbz / 60.0, 0.0, 1.3), 0.0).astype(np.float32)
    return np.concatenate((refl, mask), axis=1)


def decode_atms_ctx(u8_6: np.ndarray | Tensor) -> np.ndarray | Tensor:
    """Decode `atms_v2` uint8 `(B, 6[bt18..22, age], NY, NX)` into `(B, 7, NY, NX)` `[bt18..22_n, age_n, mask]`."""
    if isinstance(u8_6, Tensor):
        bt_u8 = u8_6[:, :5]
        age_u8 = u8_6[:, 5:6]
        valid_age = age_u8 != 0
        valid_bt = (bt_u8 != 0) & valid_age
        bt_k = ATMS_BT_MIN + (bt_u8.float() - 1.0) * ATMS_BT_STEP
        mean = torch.as_tensor(ATMS_BT_MEAN, device=u8_6.device, dtype=torch.float32).view(1, 5, 1, 1)
        std = torch.as_tensor(ATMS_BT_STD, device=u8_6.device, dtype=torch.float32).view(1, 5, 1, 1)
        bt_n = torch.where(valid_bt, ((bt_k - mean) / std).clamp(-4.0, 4.0), torch.zeros_like(bt_k))
        age_h = age_u8.float() * ATMS_AGE_STEP
        age_n = torch.where(valid_age, (age_h / ATMS_AGE_MAX_H).clamp(0.0, 1.0), torch.zeros_like(age_h))
        mask = valid_age.float()
        return torch.cat((bt_n, age_n, mask), dim=1)
    bt_u8 = u8_6[:, :5]
    age_u8 = u8_6[:, 5:6]
    valid_age = age_u8 != 0
    valid_bt = (bt_u8 != 0) & valid_age
    bt_k = ATMS_BT_MIN + (bt_u8.astype(np.float32) - 1.0) * ATMS_BT_STEP
    bt_n = np.where(
        valid_bt,
        np.clip((bt_k - ATMS_BT_MEAN[None, :, None, None]) / ATMS_BT_STD[None, :, None, None], -4.0, 4.0),
        0.0,
    ).astype(np.float32)
    age_h = age_u8.astype(np.float32) * ATMS_AGE_STEP
    age_n = np.where(valid_age, np.clip(age_h / ATMS_AGE_MAX_H, 0.0, 1.0), 0.0).astype(np.float32)
    mask = valid_age.astype(np.float32)
    return np.concatenate((bt_n, age_n, mask), axis=1)


class NeuralAtmosV3Core(nn.Module):
    """5-level global-reach 21 km multi-sensor dual-rate (1h/3h) 3D atmospheric core."""

    def __init__(
        self,
        grid: NeuralAtmosV2Grid | None = None,
        widths: tuple[int, int, int, int, int] = (64, 96, 128, 160, 192),
        cond_dim: int = 64,
        dropout: float = 0.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.grid = grid or NeuralAtmosV2Grid()
        self.widths = tuple(int(w) for w in widths)
        self.use_checkpoint = bool(use_checkpoint)
        c1, c2, c3, c4, c5 = self.widths

        lat, _ = self.grid.latlon()
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.register_buffer("f_field", torch.from_numpy(f_lat.astype(np.float32))[None, None])
        self.register_buffer("scale", torch.from_numpy(STATE_V2_SCALE)[None, :, None, None])
        self.register_buffer("limit", torch.from_numpy(STEP_V2_LIMIT)[None, :, None, None])

        gx = torch.linspace(-1.0, 1.0, self.grid.nx)
        gy = torch.linspace(-1.0, 1.0, self.grid.ny)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self.register_buffer("base_grid", torch.stack((xx, yy), dim=-1)[None])

        self._adv_250_raw = nn.Parameter(torch.tensor(0.2))
        self._adv_500_raw = nn.Parameter(torch.tensor(0.2))
        self._adv_700_raw = nn.Parameter(torch.tensor(0.2))
        self._adv_low_raw = nn.Parameter(torch.tensor(0.1))
        self._hydro_raw = nn.Parameter(torch.tensor(-1.1))

        # 6 conditioning scalars: sin(hr), cos(hr), sin(doy), cos(doy), lead/60, dt_hours/3
        self.cond_mlp = nn.Sequential(
            nn.Linear(6, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        in_ch = ATMOS_V2_STATE_CH * 2 + ATMOS_V2_DIAG_CH + ATMOS_V2_CTX_CH
        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1, padding_mode="replicate")
        self.e1 = _DSFiLMResBlock(c1, cond_dim, dropout=dropout)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, padding_mode="replicate")
        self.e2 = _DSFiLMResBlock(c2, cond_dim, dropout=dropout)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, padding_mode="replicate")
        self.e3 = _DSFiLMResBlock(c3, cond_dim, dropout=dropout)
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, padding_mode="replicate")
        self.e4 = _DSFiLMResBlock(c4, cond_dim, dropout=dropout)

        # New 5th level -> 24x15 global synoptic bottleneck, residual-gated from zero for clean v2 warm-start
        self.d4 = nn.Conv2d(c4, c5, 3, stride=2, padding=1, padding_mode="replicate")
        self.mid1 = _DSFiLMResBlock(c5, cond_dim, dropout=dropout)
        self.mid2 = _DSFiLMResBlock(c5, cond_dim, dropout=dropout)
        self.u4_gate = nn.Conv2d(c5, c4, 1)
        nn.init.zeros_(self.u4_gate.weight)
        nn.init.zeros_(self.u4_gate.bias)

        self.e4_mid = _DSFiLMResBlock(c4, cond_dim, dropout=dropout)
        self.u3_proj = nn.Conv2d(c4 + c3, c3, 1)
        self.u3 = _DSFiLMResBlock(c3, cond_dim, dropout=dropout)
        self.u2_proj = nn.Conv2d(c3 + c2, c2, 1)
        self.u2 = _DSFiLMResBlock(c2, cond_dim, dropout=dropout)
        self.u1_proj = nn.Conv2d(c2 + c1, c1, 1)
        self.u1 = _DSFiLMResBlock(c1, cond_dim, dropout=dropout)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, ATMOS_V2_STATE_CH, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.wet_logit_head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.wet_logit_head.weight)
        nn.init.constant_(self.wet_logit_head.bias, -2.2)

        self.sat700_logit_head = nn.Conv2d(c1, 2, 1)
        nn.init.zeros_(self.sat700_logit_head.weight)
        with torch.no_grad():
            self.sat700_logit_head.bias.copy_(torch.tensor([-1.7, -2.2]))

    def _grad(self, f: Tensor) -> tuple[Tensor, Tensor]:
        dx2 = 2.0 * self.grid.dx_m
        dy2 = 2.0 * self.grid.dy_m
        dfdx = torch.empty_like(f)
        dfdy = torch.empty_like(f)
        dfdx[..., 1:-1] = (f[..., 2:] - f[..., :-2]) / dx2
        dfdx[..., 0] = (f[..., 1] - f[..., 0]) / self.grid.dx_m
        dfdx[..., -1] = (f[..., -1] - f[..., -2]) / self.grid.dx_m
        dfdy[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / dy2
        dfdy[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / self.grid.dy_m
        dfdy[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / self.grid.dy_m
        return dfdx, dfdy

    def _advect(self, field: Tensor, u_ms: Tensor, v_ms: Tensor, dt_seconds: float) -> Tensor:
        """Pure-tensor differentiable bilinear backward advection scaled by `dt_seconds` (100% native MPS)."""
        bsz, ch, ny, nx = field.shape
        x_back = (self.base_grid[..., 0] + 1.0) * (0.5 * (nx - 1)) - (u_ms.squeeze(1) * dt_seconds) / self.grid.dx_m
        y_back = (self.base_grid[..., 1] + 1.0) * (0.5 * (ny - 1)) - (v_ms.squeeze(1) * dt_seconds) / self.grid.dy_m
        xc = x_back.clamp(0.0, float(nx - 1))
        yc = y_back.clamp(0.0, float(ny - 1))
        x0 = xc.floor().long().clamp(0, nx - 1)
        y0 = yc.floor().long().clamp(0, ny - 1)
        x1 = (x0 + 1).clamp_max(nx - 1)
        y1 = (y0 + 1).clamp_max(ny - 1)
        wx = (xc - x0.float()).unsqueeze(1)
        wy = (yc - y0.float()).unsqueeze(1)
        flat = field.reshape(bsz, ch, ny * nx)
        i00 = (y0 * nx + x0).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        i10 = (y0 * nx + x1).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        i01 = (y1 * nx + x0).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        i11 = (y1 * nx + x1).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        v00 = torch.gather(flat, 2, i00).reshape(bsz, ch, ny, nx)
        v10 = torch.gather(flat, 2, i10).reshape(bsz, ch, ny, nx)
        v01 = torch.gather(flat, 2, i01).reshape(bsz, ch, ny, nx)
        v11 = torch.gather(flat, 2, i11).reshape(bsz, ch, ny, nx)
        return (
            v00 * ((1.0 - wx) * (1.0 - wy))
            + v10 * (wx * (1.0 - wy))
            + v01 * ((1.0 - wx) * wy)
            + v11 * (wx * wy)
        )

    def _physics_diagnostics(self, state: Tensor, ctx: Tensor):
        mslp_a = state[:, 0:1]
        u10, v10 = state[:, 3:4], state[:, 4:5]
        t9_a, td9_a, u9, v9 = state[:, 7:8], state[:, 8:9], state[:, 9:10], state[:, 10:11]
        t8_a, td8_a, u8, v8 = state[:, 12:13], state[:, 13:14], state[:, 14:15], state[:, 15:16]
        t7_a, td7_a, u7, v7 = state[:, 17:18], state[:, 18:19], state[:, 19:20], state[:, 20:21]
        z5_a, u5, v5 = state[:, 21:22], state[:, 22:23], state[:, 23:24]
        u2, v2 = state[:, 25:26], state[:, 26:27]

        dz5_dx, dz5_dy = self._grad(z5_a)
        dp_dx, dp_dy = self._grad(mslp_a)
        inv_f = GRAV / self.f_field
        u_g5 = 65.0 * torch.tanh((-inv_f * dz5_dy) / 65.0)
        v_g5 = 65.0 * torch.tanh((inv_f * dz5_dx) / 65.0)
        u_gs = 45.0 * torch.tanh((-inv_f * HPA_TO_Z1000 * dp_dy) / 45.0)
        v_gs = 45.0 * torch.tanh((inv_f * HPA_TO_Z1000 * dp_dx) / 45.0)

        u_250, v_250 = u2, v2
        u_500 = 0.5 * u5 + 0.5 * u_g5
        v_500 = 0.5 * v5 + 0.5 * v_g5
        u_700 = 0.7 * u7 + 0.3 * u_g5
        v_700 = 0.7 * v7 + 0.3 * v_g5
        u_low = 0.45 * u8 + 0.25 * u9 + 0.30 * u_gs
        v_low = 0.45 * v8 + 0.25 * v9 + 0.30 * v_gs

        with torch.no_grad():
            u2d, v2d = u_250.detach(), v_250.detach()
            u5d, v5d = u_500.detach(), v_500.detach()
            u7d, v7d = u_700.detach(), v_700.detach()
            u8d, v8d = u8.detach(), v8.detach()
            u9d, v9d = u9.detach(), v9.detach()
            t8d, td8d = t8_a.detach(), td8_a.detach()
            t9d, td9d = t9_a.detach(), td9_a.detach()
            t7d, td7d = t7_a.detach(), td7_a.detach()
            u10d, v10d = u10.detach(), v10.detach()

            du5_dx, du5_dy = self._grad(u5d)
            dv5_dx, dv5_dy = self._grad(v5d)
            vort5 = 5e-4 * torch.tanh((dv5_dx - du5_dy) / 5e-4)
            dvor_dx, dvor_dy = self._grad(vort5)
            vort_adv = torch.tanh((-(u5d * dvor_dx + v5d * dvor_dy)) / 2e-9)

            jet_spd = torch.sqrt(u2d * u2d + v2d * v2d + 1e-6) / 40.0
            du2_dx, _ = self._grad(u2d)
            _, dv2_dy = self._grad(v2d)
            div_250 = torch.tanh((du2_dx + dv2_dy) / 1.5e-4)

            dt8_dx, dt8_dy = self._grad(t8d)
            t_adv_850 = torch.tanh((-(u7d * dt8_dx + v7d * dt8_dy)) / 2e-3)
            du8_dx, du8_dy = self._grad(u8d)
            dv8_dx, dv8_dy = self._grad(v8d)
            grad_t_mag = torch.sqrt(dt8_dx * dt8_dx + dt8_dy * dt8_dy + 1e-10)
            fronto_num = -(
                dt8_dx * dt8_dx * du8_dx
                + dt8_dy * dt8_dy * dv8_dy
                + dt8_dx * dt8_dy * (du8_dy + dv8_dx)
            )
            fronto_850 = torch.tanh((fronto_num / grad_t_mag) / 2e-9)
            td8_c = (td8d + TD850_OFF).clamp(-65.0, 35.0)
            es8 = 6.112 * torch.exp((17.67 * td8_c) / (td8_c + 243.5))
            q850 = (0.622 * es8 / (850.0 - 0.378 * es8)).clamp(0.0, 0.03)
            dqu8_dx, _ = self._grad(q850 * u8d)
            _, dqv8_dy = self._grad(q850 * v8d)
            mfc_850 = torch.tanh((-(dqu8_dx + dqv8_dy)) / 1e-6)

            dt9_dx, dt9_dy = self._grad(t9d)
            t_adv_925 = torch.tanh((-(u9d * dt9_dx + v9d * dt9_dy)) / 2e-3)
            td9_c = (td9d + TD925_OFF).clamp(-65.0, 38.0)
            es9 = 6.112 * torch.exp((17.67 * td9_c) / (td9_c + 243.5))
            q925 = (0.622 * es9 / (925.0 - 0.378 * es9)).clamp(0.0, 0.035)
            dqu9_dx, _ = self._grad(q925 * u9d)
            _, dqv9_dy = self._grad(q925 * v9d)
            mfc_925 = torch.tanh((-(dqu9_dx + dqv9_dy)) / 1.2e-6)

            shear_mag = torch.sqrt((u5d - u9d) ** 2 + (v5d - v9d) ** 2 + 1e-6) / 20.0
            du10_dx, _ = self._grad(u10d)
            _, dv10_dy = self._grad(v10d)
            div_10 = torch.tanh((-(du10_dx + dv10_dy)) / 1.5e-4)
            orog_lift = torch.tanh((u10d * ctx[:, 4:5] + v10d * ctx[:, 5:6]) / 5.0)
            lapse_850_700 = ((t8d + T850_OFF) - (t7d + T700_OFF)).clamp(-10.0, 25.0) / 10.0
            dd_700 = (((t7d + T700_OFF) - (td7d + TD700_OFF)).clamp(0.0, 45.0)) / 15.0

            diag = torch.cat((
                u_g5.detach() / 20.0, v_g5.detach() / 20.0, u_gs.detach() / 15.0, v_gs.detach() / 15.0,
                vort_adv, jet_spd, div_250,
                t_adv_850, fronto_850, mfc_850,
                t_adv_925, mfc_925, shear_mag,
                div_10, orog_lift, lapse_850_700, dd_700,
            ), dim=1)
        return diag, u_250, v_250, u_500, v_500, u_700, v_700, u_low, v_low

    def _unet_forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h1 = self.e1(F.silu(self.stem(x)), cond)
        h2 = self.e2(self.d1(h1), cond)
        h3 = self.e3(self.d2(h2), cond)
        h4 = self.e4(self.d3(h3), cond)
        h5 = self.mid2(self.mid1(self.d4(h4), cond), cond)
        g4 = self.u4_gate(F.interpolate(h5, size=h4.shape[-2:], mode="bilinear", align_corners=False))
        hm = self.e4_mid(h4 + g4, cond)
        u3 = F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.u3(self.u3_proj(torch.cat((u3, h3), dim=1)), cond)
        u2 = F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.u2(self.u2_proj(torch.cat((u2, h2), dim=1)), cond)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.u1(self.u1_proj(torch.cat((u1, h1), dim=1)), cond)
        return F.silu(self.head_norm(u1))

    def step(
        self,
        state: Tensor,
        ctx: Tensor,
        valid_hour: Tensor,
        lead_hours: float,
        dt_hours: float = 3.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        dt_s = float(dt_hours) * 3600.0
        dt_scale = float(dt_hours) / 3.0
        diag, u_250, v_250, u_500, v_500, u_700, v_700, u_low, v_low = self._physics_diagnostics(state, ctx)

        c2 = 1.2 * torch.sigmoid(self._adv_250_raw)
        c5 = 1.2 * torch.sigmoid(self._adv_500_raw)
        c7 = 1.2 * torch.sigmoid(self._adv_700_raw)
        cl = 1.2 * torch.sigmoid(self._adv_low_raw)
        adv_low = self._advect(state[:, :16], cl * u_low.detach(), cl * v_low.detach(), dt_s)
        adv_700 = self._advect(state[:, 16:21], c7 * u_700.detach(), c7 * v_700.detach(), dt_s)
        adv_500 = self._advect(state[:, 21:24], c5 * u_500.detach(), c5 * v_500.detach(), dt_s)
        adv_250 = self._advect(state[:, 24:27], c2 * u_250.detach(), c2 * v_250.detach(), dt_s)
        state_adv = torch.cat((adv_low, adv_700, adv_500, adv_250), dim=1)

        hr = (valid_hour.float() % 24.0) * (2.0 * math.pi / 24.0)
        doy = (valid_hour.float() / 24.0) * (2.0 * math.pi / 365.2425)
        lead_f = torch.full_like(hr, float(lead_hours) / 60.0)
        dt_f = torch.full_like(hr, (float(dt_hours) - 3.0) / 3.0)
        cond = self.cond_mlp(torch.stack((torch.sin(hr), torch.cos(hr), torch.sin(doy), torch.cos(doy), lead_f, dt_f), dim=1))

        x = torch.cat((state_adv / self.scale, state / self.scale, diag, ctx), dim=1)
        if self.use_checkpoint and self.training:
            feat = grad_ckpt(self._unet_forward, x, cond, use_reentrant=False)
        else:
            feat = self._unet_forward(x, cond)

        delta = torch.tanh(self.head(feat)) * (self.limit * dt_scale)
        nxt = state_adv + delta

        td2 = torch.minimum(nxt[:, 2:3], nxt[:, 1:2] + (T2M_OFF - TD2M_OFF))
        td9 = torch.minimum(nxt[:, 8:9], nxt[:, 7:8] + (T925_OFF - TD925_OFF))
        td8 = torch.minimum(nxt[:, 13:14], nxt[:, 12:13] + (T850_OFF - TD850_OFF))
        td7 = torch.minimum(nxt[:, 18:19], nxt[:, 17:18] + (T700_OFF - TD700_OFF))
        wet = nxt[:, 5:6].clamp(0.0, 4.5)

        w_h = 0.25 * torch.sigmoid(self._hydro_raw) * dt_scale
        z_est_500 = nxt[:, 16:17] + (nxt[:, 16:17] - nxt[:, 11:12]) * 1.45
        z5_new = (1.0 - w_h) * nxt[:, 21:22] + w_h * (0.5 * z_est_500 + 0.5 * (HPA_TO_Z1000 * nxt[:, 0:1] + nxt[:, 21:22]))

        nxt = torch.cat((
            nxt[:, 0:2], td2, nxt[:, 3:5], wet,
            nxt[:, 6:8], td9, nxt[:, 9:13], td8, nxt[:, 14:18], td7, nxt[:, 19:21], z5_new, nxt[:, 22:27],
        ), dim=1)
        return nxt, self.wet_logit_head(feat), self.sat700_logit_head(feat)

    def forward(
        self,
        state0: Tensor,
        ctx: Tensor,
        issue_hour: Tensor,
        leads: Sequence[int] | np.ndarray,
        *,
        short_1h_until: int = 18,
        return_aux: bool = False,
    ):
        """Dual-rate rollout: 1h steps up to `short_1h_until` (default F18), 3h steps thereafter."""
        lead_list = [int(h) for h in leads]
        max_h = max(lead_list)
        if any(h < 0 for h in lead_list):
            raise ValueError(f"Negative leads not supported: {lead_list}")
        if any(h > short_1h_until and (h - short_1h_until) % 3 != 0 for h in lead_list):
            raise ValueError(f"Leads past short_1h_until={short_1h_until} must be multiples of 3h: {lead_list}")

        snaps: dict[int, Tensor] = {0: state0}
        wet_snaps: dict[int, Tensor] = {0: torch.zeros_like(state0[:, 0:1])}
        sat_snaps: dict[int, Tensor] = {0: torch.zeros_like(state0[:, 0:2])}
        curr = state0
        h = 0
        while h < max_h:
            dt = 1 if h < short_1h_until else 3
            h += dt
            curr, wl, sl = self.step(curr, ctx, issue_hour + h, float(h), dt_hours=float(dt))
            snaps[h] = curr
            if return_aux:
                wet_snaps[h] = wl
                sat_snaps[h] = sl
        out = torch.stack([snaps[ld] for ld in lead_list], dim=1)
        if not return_aux:
            return out
        return out, {
            "wet_logit": torch.stack([wet_snaps[ld] for ld in lead_list], dim=1),
            "sat700_logit": torch.stack([sat_snaps[ld] for ld in lead_list], dim=1),
        }


def _group_channel_map(c_src: int, c_dst: int, groups: int = 8) -> torch.Tensor:
    """Group-aligned channel indices mapping `c_src` -> `c_dst` preserving GroupNorm groups."""
    if c_src > c_dst:
        raise ValueError(f"Cannot widen {c_src} -> {c_dst}")
    if c_src == c_dst:
        return torch.arange(c_src, dtype=torch.long)
    if c_src % groups == 0 and c_dst % groups == 0:
        gs, gd = c_src // groups, c_dst // groups
        idx = [g * gd + r for g in range(groups) for r in range(gs)]
        return torch.tensor(idx, dtype=torch.long)
    return torch.arange(c_src, dtype=torch.long)


def _copy_block_from_v2(
    dst_blk: _DSFiLMResBlock,
    src_sd: dict[str, Tensor],
    src_prefix: str,
    m: torch.Tensor,
) -> tuple[int, int]:
    """Copy a `_DSFiLMResBlock` preserving GroupNorm groups, depthwise channels, and FiLM (g, b) halves."""
    c_src = int(len(m))
    c_dst = int(dst_blk.n1.num_channels)
    exact = sliced = 0
    extra_mask = torch.ones(c_dst, dtype=torch.bool)
    extra_mask[m] = False
    with torch.no_grad():
        for name in ("n1", "n2"):
            gn = getattr(dst_blk, name)
            sw = src_sd[f"{src_prefix}.{name}.weight"].to(dtype=gn.weight.dtype)
            sb = src_sd[f"{src_prefix}.{name}.bias"].to(dtype=gn.bias.dtype)
            if c_src == c_dst:
                gn.weight.copy_(sw)
                gn.bias.copy_(sb)
                exact += 2
            else:
                gn.weight.fill_(1.0)
                gn.bias.zero_()
                gn.weight[m] = sw
                gn.bias[m] = sb
                sliced += 2
        for name in ("dw1", "dw2"):
            conv = getattr(dst_blk, name)
            sw = src_sd[f"{src_prefix}.{name}.weight"].to(dtype=conv.weight.dtype)
            if c_src == c_dst:
                conv.weight.copy_(sw)
                exact += 1
            else:
                conv.weight.mul_(0.05)
                conv.weight[m] = sw
                sliced += 1
        for name, zero_out_to_existing in (("pw1", False), ("pw2", True)):
            conv = getattr(dst_blk, name)
            sw = src_sd[f"{src_prefix}.{name}.weight"].to(dtype=conv.weight.dtype)
            if c_src == c_dst:
                conv.weight.copy_(sw)
                exact += 1
            else:
                conv.weight.mul_(0.05)
                if zero_out_to_existing:
                    # Ensure new channels don't perturb existing residual streams at step 0
                    conv.weight[m] = 0.0
                conv.weight[m.unsqueeze(1), m.unsqueeze(0)] = sw
                sliced += 1
        # FiLM output is concatenated [g (0..c), b (c..2c)]!
        sf_w = src_sd[f"{src_prefix}.film.weight"].to(dtype=dst_blk.film.weight.dtype)
        sf_b = src_sd[f"{src_prefix}.film.bias"].to(dtype=dst_blk.film.bias.dtype)
        if c_src == c_dst:
            dst_blk.film.weight.copy_(sf_w)
            dst_blk.film.bias.copy_(sf_b)
            exact += 2
        else:
            dst_blk.film.weight.zero_()
            dst_blk.film.bias.zero_()
            dst_blk.film.weight[m] = sf_w[:c_src]
            dst_blk.film.weight[m + c_dst] = sf_w[c_src:]
            dst_blk.film.bias[m] = sf_b[:c_src]
            dst_blk.film.bias[m + c_dst] = sf_b[c_src:]
            sliced += 2
    return exact, sliced


def warm_start_from_v2(v3_model: NeuralAtmosV3Core, v2_ckpt_path: Path) -> dict[str, int]:
    """Warm-start `NeuralAtmosV3Core` from a trained `NeuralAtmosV2Core` checkpoint.

    - Exact bit-for-bit function preservation when `v3.widths[:4] == v2.widths`
      (because `dt_f=0` at `dt=3h` and the 5th-level `u4_gate` starts at zero).
    - Exact group-aligned channel mapping + exact FiLM `(g, b)` split + exact
      `u*_proj` `(up, skip)` split when widening channels (`c1=64, c2=96`),
      keeping small non-zero init on new branches so all added channels train cleanly.
    """
    dev = next(v3_model.parameters()).device
    ck = torch.load(v2_ckpt_path, map_location="cpu", weights_only=False)
    raw_src = ck["state"] if "state" in ck else ck
    src = {k: (v.to(dev) if isinstance(v, Tensor) else v) for k, v in raw_src.items()}
    src_c1 = int(src["stem.weight"].shape[0])
    src_c2 = int(src["d1.weight"].shape[0])
    src_c3 = int(src["d2.weight"].shape[0])
    src_c4 = int(src["d3.weight"].shape[0])
    c1, c2, c3, c4, _ = v3_model.widths

    m1 = _group_channel_map(src_c1, c1, groups=8).to(dev)
    m2 = _group_channel_map(src_c2, c2, groups=8).to(dev)
    m3 = _group_channel_map(src_c3, c3, groups=8).to(dev)
    m4 = _group_channel_map(src_c4, c4, groups=8).to(dev)

    exact = sliced = 0
    with torch.no_grad():
        # Physics scalars & buffers
        for k in ("_adv_250_raw", "_adv_500_raw", "_adv_700_raw", "_adv_low_raw", "_hydro_raw"):
            if k in src:
                getattr(v3_model, k).copy_(src[k])
                exact += 1

        # cond_mlp: Linear(5 -> cond_dim) padded with zero dt_f column to Linear(6 -> cond_dim)
        w0 = src["cond_mlp.0.weight"].to(dtype=v3_model.cond_mlp[0].weight.dtype)
        b0 = src["cond_mlp.0.bias"].to(dtype=v3_model.cond_mlp[0].bias.dtype)
        v3_model.cond_mlp[0].weight.zero_()
        v3_model.cond_mlp[0].weight[:, : w0.shape[1]].copy_(w0)
        v3_model.cond_mlp[0].bias.copy_(b0)
        sliced += 1
        exact += 1
        v3_model.cond_mlp[2].weight.copy_(src["cond_mlp.2.weight"])
        v3_model.cond_mlp[2].bias.copy_(src["cond_mlp.2.bias"])
        exact += 2

        # Stem: (c1, in_ch, 3, 3)
        if src_c1 == c1:
            v3_model.stem.weight.copy_(src["stem.weight"])
            v3_model.stem.bias.copy_(src["stem.bias"])
            exact += 2
        else:
            v3_model.stem.weight.mul_(0.05)
            v3_model.stem.bias.zero_()
            v3_model.stem.weight[m1] = src["stem.weight"]
            v3_model.stem.bias[m1] = src["stem.bias"]
            sliced += 2

        # Downsampling convs d1, d2, d3
        for name, m_in, m_out in (("d1", m1, m2), ("d2", m2, m3), ("d3", m3, m4)):
            conv = getattr(v3_model, name)
            sw, sb = src[f"{name}.weight"], src[f"{name}.bias"]
            if conv.weight.shape == sw.shape:
                conv.weight.copy_(sw)
                conv.bias.copy_(sb)
                exact += 2
            else:
                conv.weight.mul_(0.05)
                conv.weight[m_out] = 0.0
                conv.weight[m_out.unsqueeze(1), m_in.unsqueeze(0)] = sw
                conv.bias.zero_()
                conv.bias[m_out] = sb
                sliced += 2

        # Residual blocks (v2 mid1/mid2 map directly to v3 e4/e4_mid around the zero-gated 5th level)
        block_pairs = (
            ("e1", "e1", m1),
            ("e2", "e2", m2),
            ("e3", "e3", m3),
            ("e4", "mid1", m4),
            ("e4_mid", "mid2", m4),
            ("u3", "u3", m3),
            ("u2", "u2", m2),
            ("u1", "u1", m1),
        )
        for dst_name, src_name, mm in block_pairs:
            ex, sl = _copy_block_from_v2(getattr(v3_model, dst_name), src, src_name, mm)
            exact += ex
            sliced += sl

        # Skip merge projections u3_proj, u2_proj, u1_proj: input is cat([up, skip], dim=1)!
        proj_specs = (
            ("u3_proj", m4, c4, src_c4, m3, m3),
            ("u2_proj", m3, c3, src_c3, m2, m2),
            ("u1_proj", m2, c2, src_c2, m1, m1),
        )
        for name, m_up, c_up_dst, c_up_src, m_skip, m_out in proj_specs:
            conv = getattr(v3_model, name)
            sw, sb = src[f"{name}.weight"], src[f"{name}.bias"]
            if conv.weight.shape == sw.shape:
                conv.weight.copy_(sw)
                conv.bias.copy_(sb)
                exact += 2
            else:
                conv.weight.mul_(0.05)
                conv.weight[m_out] = 0.0
                m_in_cat = torch.cat((m_up, m_skip + c_up_dst), dim=0)
                conv.weight[m_out.unsqueeze(1), m_in_cat.unsqueeze(0)] = sw
                conv.bias.zero_()
                conv.bias[m_out] = sb
                sliced += 2

        # head_norm & output heads (zero outgoing weight from added channels so step 0 stays clean)
        if src_c1 == c1:
            v3_model.head_norm.weight.copy_(src["head_norm.weight"])
            v3_model.head_norm.bias.copy_(src["head_norm.bias"])
            exact += 2
        else:
            v3_model.head_norm.weight.fill_(1.0)
            v3_model.head_norm.bias.zero_()
            v3_model.head_norm.weight[m1] = src["head_norm.weight"]
            v3_model.head_norm.bias[m1] = src["head_norm.bias"]
            sliced += 2

        for hname in ("head", "wet_logit_head", "sat700_logit_head"):
            head = getattr(v3_model, hname)
            sw, sb = src[f"{hname}.weight"], src[f"{hname}.bias"]
            if head.weight.shape == sw.shape:
                head.weight.copy_(sw)
                head.bias.copy_(sb)
                exact += 2
            else:
                head.weight.zero_()
                head.weight[:, m1] = sw
                head.bias.copy_(sb)
                sliced += 1
                exact += 1

        # Guarantee 5th-level residual gate starts strictly at zero
        v3_model.u4_gate.weight.zero_()
        v3_model.u4_gate.bias.zero_()

    total_params = len(v3_model.state_dict())
    return {"exact": exact, "sliced": sliced, "new_or_buf": max(0, total_params - exact - sliced)}


def _masked_l1(pred: Tensor, tgt: Tensor, scale: float) -> Tensor:
    ok = torch.isfinite(tgt)
    if not ok.any():
        return pred.sum() * 0.0
    return torch.abs(pred[ok] - tgt[ok]).mean() / scale


def _masked_bce(logits: Tensor, tgt: Tensor) -> Tensor:
    ok = torch.isfinite(tgt)
    if not ok.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[ok], tgt[ok])


def _grad_l1(pred: Tensor, tgt: Tensor, pi: Tensor, pj: Tensor, scale: float) -> Tensor:
    dp = pred[..., pi] - pred[..., pj]
    dt = tgt[..., pi] - tgt[..., pj]
    ok = torch.isfinite(dt)
    if not ok.any():
        return pred.sum() * 0.0
    return torch.abs(dp[ok] - dt[ok]).mean() / scale


def compute_loss_v3(
    out: Tensor,
    aux: dict[str, Tensor],
    tg: dict[str, np.ndarray],
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r_t: tuple[Tensor, ...],
    pi_t: Tensor,
    pj_t: Tensor,
    device: torch.device,
    weights: dict[str, float] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Rebalanced Wave 2 loss restoring surface/precip gradient share (~32%) alongside 925/250 hPa."""
    w = REBALANCED_V3_LOSS_WEIGHTS if weights is None else weights
    z9_bg, z8_bg, z7_bg, z5_bg, z2_bg = bg_r_t
    ps = sample_sites(out[:, :, :6], s_cfg)
    pr = sample_sites(out[:, :, 6:], r_cfg)
    wl = sample_sites(aux["wet_logit"], s_cfg).squeeze(2)
    sl = sample_sites(aux["sat700_logit"], r_cfg)

    def _to(a: np.ndarray) -> Tensor:
        return torch.from_numpy(a).to(device)

    mslp_t = _to(tg["mslp_a"])
    t2_t, td2_t = _to(tg["t2m_a"]), _to(tg["td2m_a"])
    u10_t, v10_t = _to(tg["u10_ms"]), _to(tg["v10_ms"])
    wet_l_t, wet_b_t = _to(tg["wet_log"]), _to(tg["wet_bin"])
    up_t = _to(tg["up_t"])

    terms = {
        "mslp": _masked_l1(ps[:, :, 0], mslp_t, 4.0),
        "t2": _masked_l1(ps[:, :, 1], t2_t, 4.0),
        "td2": _masked_l1(ps[:, :, 2], td2_t, 4.5),
        "w10": 0.5 * (_masked_l1(ps[:, :, 3], u10_t, 4.0) + _masked_l1(ps[:, :, 4], v10_t, 4.0)),
        "wet_st": _masked_l1(ps[:, :, 5], wet_l_t, 1.0),
        "z9": _masked_l1(pr[:, :, 0], up_t[..., 0, 4] - z9_bg[None, None], 28.0),
        "t9": _masked_l1(pr[:, :, 1], up_t[..., 0, 0] - T925_OFF, 4.0),
        "td9": _masked_l1(pr[:, :, 2], up_t[..., 0, 1] - TD925_OFF, 5.5),
        "uv9": 0.5 * (_masked_l1(pr[:, :, 3], up_t[..., 0, 2] * KT_TO_MS, 6.5) + _masked_l1(pr[:, :, 4], up_t[..., 0, 3] * KT_TO_MS, 6.5)),
        "z8": _masked_l1(pr[:, :, 5], up_t[..., 1, 4] - z8_bg[None, None], 30.0),
        "t8": _masked_l1(pr[:, :, 6], up_t[..., 1, 0] - T850_OFF, 4.0),
        "td8": _masked_l1(pr[:, :, 7], up_t[..., 1, 1] - TD850_OFF, 6.0),
        "uv8": 0.5 * (_masked_l1(pr[:, :, 8], up_t[..., 1, 2] * KT_TO_MS, 7.0) + _masked_l1(pr[:, :, 9], up_t[..., 1, 3] * KT_TO_MS, 7.0)),
        "z7": _masked_l1(pr[:, :, 10], up_t[..., 2, 4] - z7_bg[None, None], 35.0),
        "t7": _masked_l1(pr[:, :, 11], up_t[..., 2, 0] - T700_OFF, 4.0),
        "td7": _masked_l1(pr[:, :, 12], up_t[..., 2, 1] - TD700_OFF, 7.0),
        "uv7": 0.5 * (_masked_l1(pr[:, :, 13], up_t[..., 2, 2] * KT_TO_MS, 8.0) + _masked_l1(pr[:, :, 14], up_t[..., 2, 3] * KT_TO_MS, 8.0)),
        "z5": _masked_l1(pr[:, :, 15], up_t[..., 3, 4] - z5_bg[None, None], 45.0),
        "uv5": 0.5 * (_masked_l1(pr[:, :, 16], up_t[..., 3, 2] * KT_TO_MS, 9.0) + _masked_l1(pr[:, :, 17], up_t[..., 3, 3] * KT_TO_MS, 9.0)),
        "z2": _masked_l1(pr[:, :, 18], up_t[..., 4, 4] - z2_bg[None, None], 70.0),
        "uv2": 0.5 * (_masked_l1(pr[:, :, 19], up_t[..., 4, 2] * KT_TO_MS, 13.0) + _masked_l1(pr[:, :, 20], up_t[..., 4, 3] * KT_TO_MS, 13.0)),
        "grad": (
            _grad_l1(ps[:, :, 0], mslp_t, pi_t, pj_t, 2.5)
            + _grad_l1(ps[:, :, 1], t2_t, pi_t, pj_t, 3.0)
            + _grad_l1(ps[:, :, 2], td2_t, pi_t, pj_t, 3.5)
        ) / 3.0,
        "wet_bce": _masked_bce(wl, wet_b_t),
    }
    rh700 = magnus_rh(up_t[..., 2, 0], up_t[..., 2, 1])
    ok_rh = torch.isfinite(up_t[..., 2, 0]) & torch.isfinite(up_t[..., 2, 1])
    y85 = torch.where(ok_rh, (rh700 >= 0.85).float(), torch.full_like(rh700, float("nan")))
    y90 = torch.where(ok_rh, (rh700 >= 0.90).float(), torch.full_like(rh700, float("nan")))
    terms["sat_bce"] = 0.5 * (_masked_bce(sl[:, :, 0], y85) + _masked_bce(sl[:, :, 1], y90))

    total = sum(w[k] * v for k, v in terms.items())
    parts = {
        "mslp": float(terms["mslp"].item() * 4.0),
        "t2_f": float(terms["t2"].item() * 4.0 * 1.8),
        "z500": float(terms["z5"].item() * 45.0),
        "td700": float(terms["td7"].item() * 7.0),
        "wet_bce": float(terms["wet_bce"].item()),
        "sat_bce": float(terms["sat_bce"].item()),
    }
    return total, parts


__all__ = [
    "NeuralAtmosV2Analyzer",
    "NeuralAtmosV2Grid",
    "NeuralAtmosV3Core",
    "REBALANCED_V3_LOSS_WEIGHTS",
    "V3_VERSION",
    "compute_loss_v3",
    "decode_atms_ctx",
    "decode_f00_refl_ctx",
    "decode_goes_ctx",
    "warm_start_from_v2",
]
