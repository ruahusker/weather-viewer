"""Two-stage full-domain autoregressive + 3 km detail reflectivity model (`ReflFlow-v4`).

Eliminates independent tile break-up and offshore spin washout by coupling:
  - Stage 1 (`SynopticReflRolloutV4`): Full-domain `384x240` (`21 km`) autoregressive
    `3h` semi-Lagrangian wind-advected reflectivity & latent storm-core rollout
    (`F00 -> F60`, 20 steps), driven by `NeuralAtmos-v3` 3D physics + winds AND
    100% observation-only `goes_flow_v1` multi-band optical-flow winds, vorticity,
    and divergence (so Pacific/Atlantic comma cyclones physically spin and march inland).
  - Stage 2 (`ReflDetailNetV4`): Warm-started `3 km` storm-scale detail synthesizer
    extending `ReflSharpNetV2` (`COND_V4_CH = 31` = 27 v2 channels + 4 synoptic
    rollout channels `r_syn, p20, p35, syn_grad`) with zero-initialized new stem
    weights so step 0 reproduces live `ReflSharpNetV2` exactly.

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .neural_atmos_v2 import DX_KM_V2, DY_KM_V2, NX_V2, NY_V2

# Match `goes_flow_v1` quantization & grid constants without importing live netCDF4/S3 reader.
DX_M_V2 = float(DX_KM_V2 * 1000.0)
DY_M_V2 = float(DY_KM_V2 * 1000.0)
UV_MAX_MS = 85.0
UV_STEP = (2.0 * UV_MAX_MS) / 254.0
from .refl_gen import (
    CLEAR_DBZ,
    CLEAR_VAL,
    DBZ_SCALE,
    MAX_DBZ,
    MIN_DBZ,
    TILE,
    AdvectedNoise,
    DSFiLMBlock,
    _gn,
    _hann2d,
    despeckle_output_dbz,
    norm_to_dbz,
    smooth_prior_from_env,
)
from .refl_gen_v2 import (
    ATMOS_PHYS_KEYS,
    COND_V2_CH,
    SCALAR_V2_DIM,
    advect_f00_radar,
    apply_dry_guardrail_v2,
    build_cond_channels_v2,
    continuous_anchor_v2,
    continuous_support_v2,
    extract_atmos_v2_physics,
    make_scalar_cond_v2,
    radar_decay_weight,
)

VERSION_V4 = "refl-flow-v4"
ADVECT_LEADS_V4: tuple[int, ...] = tuple(range(0, 61, 3))  # K=21 (F00..F60 every 3h)
DT_STEP_S = 3.0 * 3600.0
SYN_DRIVER_CH = 18  # 14 ATMOS_PHYS_KEYS + (u700, v700, u850, v850) m/s
GOES_FLOW_CTX_CH = 17  # 4 bands x (u/35, v/35, vort*1e4/2, div*1e4/2) + conf
SYN_OUT_CH = 3  # (r_syn_norm [0..1], p20_logit, p35_logit)
SYN_EXTRA_CH = 4  # (r_syn_norm, p_echo20, p_echo35, syn_grad)
COND_V4_CH = COND_V2_CH + SYN_EXTRA_CH  # 31

# NeuralAtmosV2Core prognostic state wind indices (m/s)
_IDX_U850, _IDX_V850 = 14, 15
_IDX_U700, _IDX_V700 = 19, 20


def semi_lagrangian_advect(
    x: Tensor,
    u_ms: Tensor,
    v_ms: Tensor,
    dt_s: float = DT_STEP_S,
    dx_m: float = DX_M_V2,
    dy_m: float = DY_M_V2,
) -> Tensor:
    """Backward semi-Lagrangian advection via MPS-safe differentiable bilinear gather.

    Grid convention matches `NeuralAtmosV2Grid`: col increases eastward (`+u`),
    row increases northward (`+v`).
    """
    bsz, _, ny, nx = x.shape
    dtype = x.dtype
    dev = x.device

    cols = torch.arange(nx, device=dev, dtype=torch.float32)
    rows = torch.arange(ny, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    xx = xx.unsqueeze(0).expand(bsz, -1, -1)
    yy = yy.unsqueeze(0).expand(bsz, -1, -1)

    u = u_ms.squeeze(1).float() if u_ms.ndim == 4 else u_ms.float()
    v = v_ms.squeeze(1).float() if v_ms.ndim == 4 else v_ms.float()
    src_x = (xx - u * (float(dt_s) / float(dx_m))).clamp(0.0, float(nx - 1) - 1.0e-4)
    src_y = (yy - v * (float(dt_s) / float(dy_m))).clamp(0.0, float(ny - 1) - 1.0e-4)

    # Pure-PyTorch bilinear gather: exact `align_corners=True` border-clamped match to
    # `F.grid_sample`, and fully differentiable w.r.t. x, u, v natively on MPS (no CPU fallback).
    x0 = torch.floor(src_x).long()
    y0 = torch.floor(src_y).long()
    x1 = (x0 + 1).clamp_max(nx - 1)
    y1 = (y0 + 1).clamp_max(ny - 1)
    wx = (src_x - x0.float()).to(dtype=dtype).unsqueeze(1)
    wy = (src_y - y0.float()).to(dtype=dtype).unsqueeze(1)

    flat = x.reshape(bsz, x.shape[1], ny * nx)
    i00 = (y0 * nx + x0).reshape(bsz, 1, ny * nx).expand(-1, x.shape[1], -1)
    i10 = (y0 * nx + x1).reshape(bsz, 1, ny * nx).expand(-1, x.shape[1], -1)
    i01 = (y1 * nx + x0).reshape(bsz, 1, ny * nx).expand(-1, x.shape[1], -1)
    i11 = (y1 * nx + x1).reshape(bsz, 1, ny * nx).expand(-1, x.shape[1], -1)

    v00 = torch.gather(flat, 2, i00).reshape(bsz, x.shape[1], ny, nx)
    v10 = torch.gather(flat, 2, i10).reshape(bsz, x.shape[1], ny, nx)
    v01 = torch.gather(flat, 2, i01).reshape(bsz, x.shape[1], ny, nx)
    v11 = torch.gather(flat, 2, i11).reshape(bsz, x.shape[1], ny, nx)
    return (
        v00 * ((1.0 - wx) * (1.0 - wy))
        + v10 * (wx * (1.0 - wy))
        + v01 * ((1.0 - wx) * wy)
        + v11 * (wx * wy)
    )


def decode_goes_flow_ctx(
    flow_u8: Tensor | np.ndarray | None,
    *,
    bsz: int = 1,
    ny: int = NY_V2,
    nx: int = NX_V2,
    device: torch.device | str | None = None,
) -> Tensor:
    """Convert `goes_flow_v1` uint8 `(B, 9, NY, NX)` into normalized `(B, 17, NY, NX)`.

    Channels per band (4 bands: C08, C09, C10, C13):
      `[u/35, v/35, vort*1e4/2, div*1e4/2]` clamped to `[-4, 4]`, plus final `conf` in `[0, 1]`.
    Missing (`0`) uint8 pixels map cleanly to `0.0`; invalid neighbors zero vorticity/divergence.
    """
    dev = torch.device(device) if device is not None else (
        flow_u8.device if isinstance(flow_u8, Tensor) else torch.device("cpu")
    )
    if flow_u8 is None:
        return torch.zeros((bsz, GOES_FLOW_CTX_CH, ny, nx), device=dev, dtype=torch.float32)

    t_u8 = flow_u8 if isinstance(flow_u8, Tensor) else torch.as_tensor(flow_u8)
    t_u8 = t_u8.to(device=dev)
    if t_u8.ndim == 3:
        t_u8 = t_u8.unsqueeze(0)
    b, _, h, w = t_u8.shape

    inv_2dx = 0.5 / float(DX_M_V2)
    inv_2dy = 0.5 / float(DY_M_V2)
    chans: list[Tensor] = []
    for bi in range(4):
        uc = t_u8[:, 2 * bi]
        vc = t_u8[:, 2 * bi + 1]
        ok = (uc != 0) & (vc != 0)
        u = torch.where(ok, -UV_MAX_MS + (uc.float() - 1.0) * UV_STEP, torch.zeros_like(uc, dtype=torch.float32))
        v = torch.where(ok, -UV_MAX_MS + (vc.float() - 1.0) * UV_STEP, torch.zeros_like(vc, dtype=torch.float32))

        ok_f = ok.float()
        du_dx = torch.zeros_like(u)
        dv_dx = torch.zeros_like(v)
        du_dy = torch.zeros_like(u)
        dv_dy = torch.zeros_like(v)

        mx = (ok_f[:, :, 2:] > 0.5) & (ok_f[:, :, :-2] > 0.5)
        my = (ok_f[:, 2:, :] > 0.5) & (ok_f[:, :-2, :] > 0.5)
        du_dx[:, :, 1:-1] = torch.where(mx, (u[:, :, 2:] - u[:, :, :-2]) * inv_2dx, torch.zeros_like(u[:, :, 1:-1]))
        dv_dx[:, :, 1:-1] = torch.where(mx, (v[:, :, 2:] - v[:, :, :-2]) * inv_2dx, torch.zeros_like(v[:, :, 1:-1]))
        du_dy[:, 1:-1, :] = torch.where(my, (u[:, 2:, :] - u[:, :-2, :]) * inv_2dy, torch.zeros_like(u[:, 1:-1, :]))
        dv_dy[:, 1:-1, :] = torch.where(my, (v[:, 2:, :] - v[:, :-2, :]) * inv_2dy, torch.zeros_like(v[:, 1:-1, :]))

        vort = (dv_dx - du_dy) * 1.0e4 / 2.0
        div = (du_dx + dv_dy) * 1.0e4 / 2.0
        chans.extend((
            (u / 35.0).clamp(-4.0, 4.0).unsqueeze(1),
            (v / 35.0).clamp(-4.0, 4.0).unsqueeze(1),
            vort.clamp(-4.0, 4.0).unsqueeze(1),
            div.clamp(-4.0, 4.0).unsqueeze(1),
        ))

    conf_c = t_u8[:, 8]
    conf = torch.where(conf_c != 0, (conf_c.float() - 1.0) / 254.0, torch.zeros_like(conf_c, dtype=torch.float32))
    chans.append(conf.clamp(0.0, 1.0).unsqueeze(1))
    return torch.cat(chans, dim=1)


@torch.no_grad()
def extract_synoptic_refl_driver(
    na3_core,
    traj_k: Tensor,
    ctx_out: Tensor,
    wet_logit_k: Tensor,
    sat700_logit_k: Tensor,
) -> Tensor:
    """Build `(B, K, 18, NY, NX)` driver (`14` `ATMOS_PHYS_KEYS` + `u700, v700, u850, v850` m/s)."""
    bsz, k_len = traj_k.shape[:2]
    steps = []
    for ki in range(k_len):
        st = traj_k[:, ki]
        phys14 = extract_atmos_v2_physics(
            na3_core, st, ctx_out, wet_logit_k[:, ki], sat700_logit_k[:, ki]
        )
        winds4 = torch.cat(
            (st[:, _IDX_U700 : _IDX_U700 + 1], st[:, _IDX_V700 : _IDX_V700 + 1],
             st[:, _IDX_U850 : _IDX_U850 + 1], st[:, _IDX_V850 : _IDX_V850 + 1]),
            dim=1,
        )
        steps.append(torch.cat((phys14, winds4), dim=1))
    return torch.stack(steps, dim=1)


def _issue_scalar_cond(issue_hour: Tensor, lead_h: float, dtype: torch.dtype) -> Tensor:
    h_val = (issue_hour.float() + float(lead_h))
    hr_a = 2.0 * math.pi * (torch.remainder(h_val, 24.0) / 24.0)
    dy_a = 2.0 * math.pi * (torch.remainder(h_val / 24.0, 365.25) / 365.25)
    ld = torch.full_like(h_val, float(lead_h) / 60.0)
    return torch.stack((torch.sin(hr_a), torch.cos(hr_a), torch.sin(dy_a), torch.cos(dy_a), ld), dim=-1).to(dtype=dtype)


class SynopticReflRolloutV4(nn.Module):
    """Full-domain `384x240` (`21 km`) autoregressive `3h` advected reflectivity rollout."""

    def __init__(
        self,
        widths: tuple[int, int, int, int] = (32, 48, 64, 96),
        latent_ch: int = 16,
        cond_dim: int = 64,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.widths = widths
        self.latent_ch = int(latent_ch)
        self.cond_dim = int(cond_dim)
        self.use_checkpoint = bool(use_checkpoint)

        self.init_h = nn.Conv2d(2 + 14 + GOES_FLOW_CTX_CH, self.latent_ch, 1)
        self.vel_head = nn.Conv2d(self.latent_ch, 2, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

        self.cond_mlp = nn.Sequential(
            nn.Linear(5, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        # [R_adv(1), H_adv(latent), phys_14_next(14), u_steer/25(1), v_steer/25(1), goes_flow(17)]
        in_ch = 1 + self.latent_ch + 14 + 2 + GOES_FLOW_CTX_CH
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, padding_mode="replicate", bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
        )
        self.e1 = DSFiLMBlock(c1, c1, cond_dim)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, padding_mode="replicate", bias=False)
        self.e2 = DSFiLMBlock(c2, c2, cond_dim)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, padding_mode="replicate", bias=False)
        self.e3 = DSFiLMBlock(c3, c3, cond_dim)
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, padding_mode="replicate", bias=False)
        self.mid = DSFiLMBlock(c4, c4, cond_dim)
        self.u3 = DSFiLMBlock(c4 + c3, c3, cond_dim)
        self.u2 = DSFiLMBlock(c3 + c2, c2, cond_dim)
        self.u1 = DSFiLMBlock(c2 + c1, c1, cond_dim)
        self.head = nn.Conv2d(c1, self.latent_ch + SYN_OUT_CH, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[self.latent_ch + 1] = -3.5  # ~3% initial p20 prior
            self.head.bias[self.latent_ch + 2] = -5.5  # ~0.4% initial p35 prior

    def _unet(self, x: Tensor, c: Tensor) -> Tensor:
        h1 = self.e1(self.stem(x), c)
        h2 = self.e2(self.d1(h1), c)
        h3 = self.e3(self.d2(h2), c)
        hm = self.mid(self.d3(h3), c)
        u3 = self.u3(torch.cat((F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False), h3), dim=1), c)
        u2 = self.u2(torch.cat((F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2), dim=1), c)
        u1 = self.u1(torch.cat((F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1), dim=1), c)
        return self.head(u1)

    def step(
        self,
        r_prev: Tensor,
        h_prev: Tensor,
        drv_prev: Tensor,
        drv_next: Tensor,
        goes_flow_ctx: Tensor,
        issue_hour: Tensor,
        lead_next: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mid = 0.5 * (drv_prev + drv_next)
        u_base = 0.6 * mid[:, 14:15] + 0.4 * mid[:, 16:17]
        v_base = 0.6 * mid[:, 15:16] + 0.4 * mid[:, 17:18]
        duv = 10.0 * torch.tanh(self.vel_head(h_prev))
        u_steer = u_base + duv[:, 0:1]
        v_steer = v_base + duv[:, 1:2]

        adv = semi_lagrangian_advect(torch.cat((r_prev, h_prev), dim=1), u_steer, v_steer, dt_s=DT_STEP_S)
        r_adv = adv[:, 0:1]
        h_adv = adv[:, 1:]

        phys_next = drv_next[:, :14]
        w_gf = math.exp(-float(lead_next) / 18.0)
        gf = goes_flow_ctx * w_gf
        x_in = torch.cat((r_adv, h_adv, phys_next, (u_steer / 25.0).clamp(-3.0, 3.0), (v_steer / 25.0).clamp(-3.0, 3.0), gf), dim=1)
        c = self.cond_mlp(_issue_scalar_cond(issue_hour, lead_next, r_prev.dtype))

        if self.use_checkpoint and self.training and x_in.requires_grad:
            out = grad_ckpt(self._unet, x_in, c, use_reentrant=False)
        else:
            out = self._unet(x_in, c)

        dh = out[:, : self.latent_ch]
        dr = out[:, self.latent_ch : self.latent_ch + 1]
        p20_logit = out[:, self.latent_ch + 1 : self.latent_ch + 2]
        p35_logit = out[:, self.latent_ch + 2 : self.latent_ch + 3]

        h_next = h_adv + dh
        r_next = (r_adv + dr).clamp(0.0, 1.0)
        return r_next, h_next, p20_logit, p35_logit

    def forward(
        self,
        r0: Tensor,
        mask0: Tensor,
        driver_k: Tensor,
        goes_flow_ctx: Tensor,
        issue_hour: Tensor,
        knot_leads: Sequence[int] = ADVECT_LEADS_V4,
    ) -> dict[str, Tensor]:
        """Autoregressively roll `F00 -> F60` returning predictions for `knot_leads[1:]`."""
        r_cur = r0.clamp(0.0, 1.0)
        h_cur = self.init_h(torch.cat((r_cur, mask0, driver_k[:, 0, :14], goes_flow_ctx), dim=1))
        rs, p20s, p35s = [], [], []
        for k in range(len(knot_leads) - 1):
            r_cur, h_cur, p20, p35 = self.step(
                r_cur, h_cur, driver_k[:, k], driver_k[:, k + 1],
                goes_flow_ctx, issue_hour, float(knot_leads[k + 1]),
            )
            rs.append(r_cur)
            p20s.append(p20)
            p35s.append(p35)
        return {
            "r_syn": torch.stack(rs, dim=1),
            "p20_logit": torch.stack(p20s, dim=1),
            "p35_logit": torch.stack(p35s, dim=1),
        }


def build_synoptic_tile_features(
    r_syn: np.ndarray,
    p20_logit: np.ndarray,
    p35_logit: np.ndarray,
) -> np.ndarray:
    """Build 4 normalized synoptic tile channels `(r_syn, p_echo20, p_echo35, syn_grad)`."""
    r = np.clip(np.nan_to_num(r_syn, nan=0.0), 0.0, 1.0).astype(np.float32)
    p20 = (1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(p20_logit, nan=-8.0), -18.0, 18.0)))).astype(np.float32)
    p35 = (1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(p35_logit, nan=-8.0), -18.0, 18.0)))).astype(np.float32)
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.clip(np.hypot(gx, gy), 0.0, 2.0).astype(np.float32)
    return np.stack((r, p20, p35, grad), axis=0)


class ReflDetailNetV4(nn.Module):
    """Single-step continuous F01-F60 3 km detail network conditioned on `SynopticReflRolloutV4`.

    Input stem receives `torch.cat((x0, anchor, cond_v4), dim=1)` (`2 + 31 = 33` ch),
    where `cond_v4[:, :27]` matches `ReflSharpNetV2` exactly and `cond_v4[:, 27:31]`
    holds `(r_syn, p_echo20, p_echo35, syn_grad)`.
    """

    def __init__(
        self,
        in_ch: int = 2 + COND_V4_CH,
        scalar_dim: int = SCALAR_V2_DIM,
        widths: tuple[int, int, int, int] = (28, 56, 84, 112),
        padding_mode: str = "replicate",
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.widths = widths
        cond_dim = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(scalar_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
        )
        self.e1 = DSFiLMBlock(c1, c1, cond_dim)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.e2 = DSFiLMBlock(c2, c2, cond_dim)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.e3 = DSFiLMBlock(c3, c3, cond_dim)
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False)
        self.mid = DSFiLMBlock(c4, c4, cond_dim)
        self.u3 = DSFiLMBlock(c4 + c3, c3, cond_dim)
        self.u2 = DSFiLMBlock(c3 + c2, c2, cond_dim)
        self.u1 = DSFiLMBlock(c2 + c1, c1, cond_dim)
        self.head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.padding_mode = str(padding_mode)
        if self.padding_mode != "zeros":
            for mod in self.modules():
                if isinstance(mod, nn.Conv2d) and any(p > 0 for p in mod.padding):
                    mod.padding_mode = self.padding_mode

    def warm_start_from_v2(self, v2_state_dict: dict[str, Tensor]) -> None:
        """Exact warm-start from `ReflSharpNetV2`: zero-init the 4 new synoptic stem channels."""
        own = self.state_dict()
        for k, v in v2_state_dict.items():
            if k == "stem.0.weight":
                dst = own[k].clone()
                v2_in = v.shape[1]
                if v2_in != 2 + COND_V2_CH:
                    raise ValueError(f"Expected v2 stem in_ch={2 + COND_V2_CH}, got {v2_in}")
                dst[:, :v2_in].copy_(v)
                dst[:, v2_in:].zero_()
                own[k] = dst
            elif k in own and own[k].shape == v.shape:
                own[k] = v.clone()
            else:
                raise KeyError(f"Unexpected or mismatched v2 key: {k} ({tuple(v.shape)})")
        self.load_state_dict(own, strict=True)

    @staticmethod
    def _base_anchor(cond: Tensor) -> Tensor:
        return continuous_anchor_v2(cond[:, :COND_V2_CH])

    def forward(self, z0: Tensor, cond: Tensor, scalar: Tensor, noise_scale: float = 0.60) -> Tensor:
        anchor = self._base_anchor(cond)
        x0 = anchor + noise_scale * z0
        c = self.cond_mlp(scalar)
        h1 = self.e1(self.stem(torch.cat((x0, anchor, cond), dim=1)), c)
        h2 = self.e2(self.d1(h1), c)
        h3 = self.e3(self.d2(h2), c)
        hm = self.mid(self.d3(h3), c)
        u3 = self.u3(torch.cat((F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False), h3), dim=1), c)
        u2 = self.u2(torch.cat((F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2), dim=1), c)
        u1 = self.u1(torch.cat((F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1), dim=1), c)
        return anchor + self.head(u1)

    @torch.inference_mode()
    def sample(
        self,
        cond: Tensor,
        scalar: Tensor,
        z0: Tensor | None = None,
        noise_scale: float = 0.60,
        *,
        support: Tensor | None = None,
    ) -> Tensor:
        if z0 is None:
            z0 = torch.randn((cond.size(0), 1, cond.size(2), cond.size(3)), device=cond.device, dtype=cond.dtype)
        cond_v2 = cond[:, :COND_V2_CH]
        if support is None:
            support = continuous_support_v2(cond_v2)
        return apply_dry_guardrail_v2(self.forward(z0, cond, scalar, noise_scale=noise_scale), cond_v2, support)


@dataclass
class TileRunV4Stats:
    total_tiles: int = 0
    active_tiles: int = 0


def tile_workers(
    requested: int,
    unit: Path = Path("/sys/fs/cgroup/system.slice/weather-plains.service"),
    meminfo: Path = Path("/proc/meminfo"),
) -> int:
    """Reserve the extra CPU worker for a single-threaded, unconstrained tile pass."""
    if requested != 2 or torch.get_num_threads() != 1:
        return 1
    try:
        high = int((unit / "memory.high").read_text())
        stats = dict(row.split() for row in (unit / "memory.stat").read_text().splitlines())
        used = sum(int(stats[key]) for key in ("anon", "shmem", "kernel"))
        host = next(row for row in meminfo.read_text().splitlines() if row.startswith("MemAvailable:"))
        available = int(host.split()[1]) * 1024
    except (OSError, ValueError, KeyError, IndexError, StopIteration):
        return 1
    # At this point the padded inputs and the single-worker activations are
    # still to come. Keep two GiB for both batches and a four GiB host reserve.
    return 2 if high - used >= 2 << 30 and available >= 6 << 30 else 1


def run_conus_tiles_v4(
    model: ReflDetailNetV4,
    cond_full: np.ndarray,
    scalar: np.ndarray,
    z0_full: np.ndarray,
    *,
    tile: int = TILE,
    halo: int = 0,
    stride: int = 96,
    batch_size: int = 12,
    noise_scale: float = 0.60,
    device: str | torch.device = "cpu",
    region: np.ndarray | None = None,
    batch_workers: int = 1,
) -> tuple[np.ndarray, TileRunV4Stats]:
    """Run overlapping `3 km` detail tiles seamlessly over full CONUS grid.

    When `halo > 0`, evaluates `tile x tile` patches (`core = tile - 2 * halo`),
    crops the outer `halo` ring from each prediction, and Hann-blends `core x core`
    interiors at `stride` to eliminate all tile-border artifacts.
    """
    if batch_size < 1 or batch_workers not in (1, 2):
        raise ValueError("Expected one or two workers and a positive tile batch")
    if batch_workers == 2 and (torch.device(device).type != "cpu" or torch.get_num_threads() != 1):
        raise ValueError("Paired tile batches require single-thread CPU inference")
    if halo < 0 or 2 * halo >= tile:
        raise ValueError(f"Invalid tile={tile}, halo={halo}")
    core = tile - 2 * halo
    _, h, w = cond_full.shape
    if region is not None and region.shape != (h, w):
        raise ValueError("Mismatched V4 tile region")
    pad_h = max(0, (math.ceil(max(0, h - core) / stride) * stride + core) - h)
    pad_w = max(0, (math.ceil(max(0, w - core) / stride) * stride + core) - w)
    hc, wc = h + pad_h, w + pad_w

    sup_v2 = continuous_support_v2(torch.from_numpy(cond_full[:COND_V2_CH])[None])[0, 0].numpy()
    # Allow coherent synoptic storm echoes from Stage 1 rollout only where ambient moisture supports clouds
    syn_sup = np.clip((cond_full[COND_V2_CH + 1] - 0.45) / 0.30, 0.0, 1.0) * (cond_full[14] >= 0.20).astype(np.float32)
    support = np.maximum(sup_v2, syn_sup).astype(np.float32)

    support_p = np.pad(support, ((halo, pad_h + halo), (halo, pad_w + halo)), mode="edge")
    cond_p = np.pad(cond_full, ((0, 0), (halo, pad_h + halo), (halo, pad_w + halo)), mode="edge")
    z0_p = np.pad(z0_full, ((halo, pad_h + halo), (halo, pad_w + halo)), mode="wrap")

    win = _hann2d(core)
    acc = np.zeros((hc, wc), dtype=np.float32)
    wacc = np.zeros((hc, wc), dtype=np.float32)
    stats = TileRunV4Stats()

    coords = []
    for y in range(0, hc - core + 1, stride):
        for x in range(0, wc - core + 1, stride):
            stats.total_tiles += 1
            if region is not None and not region[y:y + core, x:x + core].any():
                continue
            if not (support_p[y : y + tile, x : x + tile] > 1.0e-4).any():
                continue
            coords.append((y, x))
    stats.active_tiles = len(coords)

    if coords:
        model.eval()
        sc_t = torch.from_numpy(scalar.astype(np.float32)).to(device)

        def evaluate(i: int) -> np.ndarray:
            batch_xy = coords[i : i + batch_size]
            cb = torch.from_numpy(np.stack([cond_p[:, y : y + tile, x : x + tile] for y, x in batch_xy])).to(device)
            zb = torch.from_numpy(np.stack([z0_p[y : y + tile, x : x + tile][None] for y, x in batch_xy])).to(device)
            wb = torch.from_numpy(np.stack([support_p[y : y + tile, x : x + tile] for y, x in batch_xy]))[:, None].to(device)
            sb = sc_t.unsqueeze(0).expand(len(batch_xy), -1)
            return model.sample(cb, sb, z0=zb, noise_scale=noise_scale, support=wb).squeeze(1).cpu().numpy()

        def merge(i: int, out_np: np.ndarray) -> None:
            batch_xy = coords[i : i + batch_size]
            for (y, x), patch in zip(batch_xy, out_np, strict=True):
                inner = patch[halo : halo + core, halo : halo + core] if halo > 0 else patch
                acc[y : y + core, x : x + core] += inner * win
                wacc[y : y + core, x : x + core] += win

        if batch_workers == 1 or len(coords) <= batch_size:
            for i in range(0, len(coords), batch_size):
                merge(i, evaluate(i))
        else:
            # The frozen CPU network only reads the prepared inputs, including
            # explicit noise for every cell. Keep batch shapes and the order of
            # floating-point sums fixed. The main thread alone writes the map.
            # Join the one auxiliary worker before a subsequent render fork.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="echo") as pool:
                for i in range(0, len(coords), 2 * batch_size):
                    j = i + batch_size
                    pending = pool.submit(evaluate, j) if j < len(coords) else None
                    merge(i, evaluate(i))
                    if pending is not None:
                        merge(j, pending.result())

    out_norm = np.where(wacc > 1.0e-5, acc / np.maximum(wacc, 1.0e-5), CLEAR_VAL)[:h, :w]
    return norm_to_dbz(out_norm), stats


class ReflFlowV4Companion:
    """Two-stage full-domain autoregressive + 3 km detail F01-F60 live companion."""

    FIRST = 1
    LAST = 60
    batch_workers = 1

    def __init__(self, folder: Path | str, info: dict, report: dict, *, seed: int) -> None:
        import json

        from .domain import mask as domain_mask
        from .observations import LEVELS

        self.folder = Path(folder)
        self.info = info
        self.report = report
        cfg = json.loads((self.folder / "config.json").read_text())
        widths = tuple(int(v) for v in cfg.get("widths", (28, 56, 84, 112)))
        padding_mode = str(cfg.get("padding_mode", "replicate"))
        self.noise_scale = float(cfg.get("noise_scale", 0.60))
        self.rho = float(cfg.get("rho", 0.88))
        self.tile = int(cfg.get("tile", 160))
        self.halo = int(cfg.get("halo", 16))
        self.stride = int(cfg.get("stride", 96))
        self.batch_size = int(cfg.get("batch_size", 12))
        self.batch_workers = int(os.environ.get("WX_PLAINS_REFL_BATCH_WORKERS", "1"))
        if self.batch_workers not in (1, 2):
            raise ValueError("Unexpected reflectivity batch concurrency")

        self.model = ReflDetailNetV4(widths=widths, padding_mode=padding_mode)
        ckpt = torch.load(self.folder / "detail_v4_best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):
            raise ValueError("Non-finite ReflDetailNetV4 checkpoint")
        self.model.eval().to(memory_format=torch.channels_last).requires_grad_(False)

        self.syn_widths = tuple(int(v) for v in cfg.get("syn_widths", (32, 48, 64, 96)))
        self.syn_latent_ch = int(cfg.get("syn_latent_ch", 16))
        self._syn_ckpt_path = self.folder / "synoptic_v4_best.pt"
        syn_ckpt = torch.load(self._syn_ckpt_path, map_location="cpu", weights_only=True)
        if not all(torch.isfinite(v).all() for v in syn_ckpt["model"].values()):
            raise ValueError("Non-finite SynopticReflRolloutV4 checkpoint")
        del syn_ckpt

        self.mask = domain_mask()
        self.my, self.mx = np.nonzero(self.mask)
        self.height, self.width = self.mask.shape
        self.noise = AdvectedNoise(seed=int(seed), height=self.height, width=self.width)
        self.i700 = LEVELS.index(700)
        self._f00_adv_dbz: np.ndarray | None = None
        self._na2_phys_traj: np.ndarray | None = None
        self._na_phys_knot_leads: tuple[int, ...] | None = None
        self._na2_mx: np.ndarray | None = None
        self._na2_my: np.ndarray | None = None
        self._syn_r_traj: np.ndarray | None = None
        self._syn_p20_traj: np.ndarray | None = None
        self._syn_p35_traj: np.ndarray | None = None
        self._syn_mx: np.ndarray | None = None
        self._syn_my: np.ndarray | None = None
        self.stats: dict[str, dict] = {}

    def set_na2_physics(self, phys_traj: np.ndarray, na_grid) -> None:
        from .domain import grid as domain_grid

        lon_2d, lat_2d = domain_grid()
        col, row = na_grid.project(lon_2d, lat_2d)
        self._na2_mx = np.clip(col, 0.0, float(na_grid.nx - 1)).astype(np.float32)
        self._na2_my = np.clip(row, 0.0, float(na_grid.ny - 1)).astype(np.float32)
        self._na2_phys_traj = np.asarray(phys_traj, dtype=np.float16)
        self._na_phys_knot_leads = None

    def set_na3_physics(
        self, phys_traj: np.ndarray, na_grid, knot_leads: Sequence[int] | None = None
    ) -> None:
        from .domain import grid as domain_grid

        lon_2d, lat_2d = domain_grid()
        col, row = na_grid.project(lon_2d, lat_2d)
        self._na2_mx = np.clip(col, 0.0, float(na_grid.nx - 1)).astype(np.float32)
        self._na2_my = np.clip(row, 0.0, float(na_grid.ny - 1)).astype(np.float32)
        self._na2_phys_traj = np.asarray(phys_traj, dtype=np.float16)
        self._na_phys_knot_leads = (
            tuple(int(x) for x in knot_leads) if knot_leads is not None else None
        )

    def run_synoptic_from_driver(
        self,
        driver_k: np.ndarray,
        f00_refl_u8: np.ndarray | None,
        goes_flow_u8: np.ndarray | None,
        issue_hour: int,
        na_grid,
        *,
        knot_leads: Sequence[int] = ADVECT_LEADS_V4,
    ) -> dict:
        """Load `SynopticReflRolloutV4` on demand, roll `F00->F60` once, register, and free."""
        import time

        from .neural_atmos_v3 import REFL_DBZ_MIN, REFL_DBZ_STEP

        t0 = time.monotonic()
        ny, nx = int(na_grid.ny), int(na_grid.nx)
        drv_arr = np.asarray(driver_k, dtype=np.float32)
        if drv_arr.ndim == 4:
            drv_arr = drv_arr[None]

        if tuple(knot_leads) != tuple(ADVECT_LEADS_V4[:len(knot_leads)]) or len(knot_leads) < 2:
            raise ValueError("Expected the 3-hour synoptic lead sequence or a prefix")
        if drv_arr.shape[1] != len(knot_leads):
            raise ValueError("Driver time dimension must match synoptic lead count")

        f00_cov_pct = 0.0
        if f00_refl_u8 is not None:
            r_in = np.asarray(f00_refl_u8)
            if r_in.ndim == 3:
                r_in = r_in[None]
            r_u8 = r_in[:, 0:1]
            m_u8 = r_in[:, 1:2]
            m0_np = (m_u8 != 0).astype(np.float32)
            echo = (r_u8 != 0) & (m_u8 != 0)
            dbz = np.where(echo, REFL_DBZ_MIN + (r_u8.astype(np.float32) - 1.0) * REFL_DBZ_STEP, 0.0)
            r0_np = np.where(echo & (dbz >= MIN_DBZ), np.clip(dbz, 0.0, 65.0) / DBZ_SCALE, 0.0).astype(np.float32)
            f00_cov_pct = round(float(m0_np.mean() * 100.0), 2)
        else:
            r0_np = np.zeros((1, 1, ny, nx), dtype=np.float32)
            m0_np = np.zeros((1, 1, ny, nx), dtype=np.float32)

        gf_cov_pct = 0.0
        if goes_flow_u8 is not None:
            gf_in = np.asarray(goes_flow_u8, dtype=np.uint8)
            if gf_in.ndim == 3:
                gf_in = gf_in[None]
            gf_cov_pct = round(float((gf_in[:, 8] != 0).mean() * 100.0), 2)
            gf_ctx = decode_goes_flow_ctx(gf_in, bsz=1, ny=ny, nx=nx, device="cpu")
        else:
            gf_ctx = decode_goes_flow_ctx(None, bsz=1, ny=ny, nx=nx, device="cpu")

        syn_model = SynopticReflRolloutV4(widths=self.syn_widths, latent_ch=self.syn_latent_ch)
        syn_ckpt = torch.load(self._syn_ckpt_path, map_location="cpu", weights_only=True)
        syn_model.load_state_dict(syn_ckpt["model"], strict=True)
        syn_model.eval().requires_grad_(False)
        del syn_ckpt

        with torch.inference_mode():
            out = syn_model(
                torch.from_numpy(r0_np),
                torch.from_numpy(m0_np),
                torch.from_numpy(drv_arr),
                gf_ctx,
                torch.tensor([int(issue_hour)], dtype=torch.long),
                knot_leads=knot_leads,
            )
            r_syn = out["r_syn"][0, :, 0].cpu().numpy()
            p20 = out["p20_logit"][0, :, 0].cpu().numpy()
            p35 = out["p35_logit"][0, :, 0].cpu().numpy()
        del syn_model, out

        if not (np.isfinite(r_syn).all() and np.isfinite(p20).all() and np.isfinite(p35).all()):
            raise ValueError("Non-finite SynopticReflRolloutV4 rollout output")
        self.set_synoptic_rollout(r_syn, p20, p35, na_grid)
        return {
            "elapsed_s": round(time.monotonic() - t0, 2),
            "goes_flow_cov_pct": gf_cov_pct,
            "f00_refl_cov_pct": f00_cov_pct,
        }

    def set_synoptic_rollout(
        self,
        r_syn_traj: np.ndarray,
        p20_traj: np.ndarray,
        p35_traj: np.ndarray,
        na_grid,
    ) -> None:
        """Register `(K-1, NY, NX)` 3h `SynopticReflRolloutV4` outputs (`F03..F60`)."""
        from .domain import grid as domain_grid

        lon_2d, lat_2d = domain_grid()
        col, row = na_grid.project(lon_2d, lat_2d)
        self._syn_mx = np.clip(col, 0.0, float(na_grid.nx - 1)).astype(np.float32)
        self._syn_my = np.clip(row, 0.0, float(na_grid.ny - 1)).astype(np.float32)
        self._syn_r_traj = np.asarray(r_syn_traj, dtype=np.float16)
        self._syn_p20_traj = np.asarray(p20_traj, dtype=np.float16)
        self._syn_p35_traj = np.asarray(p35_traj, dtype=np.float16)

    def seed_f00_radar(self, f00_dbz_vec: np.ndarray) -> None:
        arr = np.full((self.height, self.width), CLEAR_DBZ, dtype=np.float32)
        arr[self.my, self.mx] = np.nan_to_num(f00_dbz_vec, nan=CLEAR_DBZ).astype(np.float32, copy=False)
        self._f00_adv_dbz = arr

    def _interp_syn_4(self, h: int) -> np.ndarray:
        if (
            self._syn_r_traj is None
            or self._syn_p20_traj is None
            or self._syn_p35_traj is None
            or self._syn_mx is None
            or self._syn_my is None
        ):
            return np.zeros((SYN_EXTRA_CH, self.height, self.width), dtype=np.float32)
        n_k = len(self._syn_r_traj)
        pos = max(0.0, min((float(h) - 3.0) / 3.0, float(n_k - 1)))
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, n_k - 1)
        w_i = pos - float(i0)

        def _remap_interp(traj: np.ndarray) -> np.ndarray:
            arr = (1.0 - w_i) * traj[i0].astype(np.float32) + w_i * traj[i1].astype(np.float32)
            return cv2.remap(
                np.ascontiguousarray(arr, dtype=np.float32),
                self._syn_mx, self._syn_my,
                interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )

        return build_synoptic_tile_features(
            _remap_interp(self._syn_r_traj),
            _remap_interp(self._syn_p20_traj),
            _remap_interp(self._syn_p35_traj),
        )

    def apply(
        self,
        h: int,
        now: int,
        weather: np.ndarray,
        upper: np.ndarray,
        atmos_phys_vec: dict[str, np.ndarray] | None = None,
        *,
        precip_rate: np.ndarray | None = None,
        control_surface: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        from .observations import instant

        if not self.FIRST <= h <= self.LAST:
            raise ValueError(f"Unsupported ReflFlowV4 lead hour: {h}")
        shape = (self.height, self.width)

        def _scatter(vals: np.ndarray, fill: float = 0.0) -> np.ndarray:
            arr = np.full(shape, fill, dtype=np.float32)
            arr[self.my, self.mx] = np.nan_to_num(vals, nan=fill).astype(np.float32, copy=False)
            return arr

        t_f = _scatter(weather[:, 0], 55.0)
        td_f = _scatter(weather[:, 1], 45.0)
        u10 = _scatter(weather[:, 2], 0.0)
        v10 = _scatter(weather[:, 3], 0.0)
        # The surface vector stores hPa minus 1000. Match the absolute hPa
        # used by the training tiles before channel 12 normalizes pressure.
        mslp = _scatter(weather[:, 6] + 1000.0, 1013.25)
        # Keep the original national calculation independent of Pacific increments.
        if control_surface is not None:
            iy, ix, original = control_surface
            u10[iy, ix], v10[iy, ix] = original[:, 0], original[:, 1]
            mslp[iy, ix] = original[:, 2] + 1000.
        pop = _scatter(np.clip(weather[:, 10], 0.0, 1.0), 0.0)
        rate_vec = weather[:, 10] * weather[:, 11] if precip_rate is None else precip_rate
        rate = _scatter(np.clip(rate_vec, 0.0, 8.0), 0.0)
        th = _scatter(np.clip(weather[:, 13], 0.0, 1.0), 0.0)

        u700_kt = _scatter(upper[:, self.i700, 2], 10.0)
        v700_kt = _scatter(upper[:, self.i700, 3], 0.0)
        u_cells = np.clip(u700_kt * (1.852 / 3.0), -12.0, 12.0)
        v_cells = np.clip(-v700_kt * (1.852 / 3.0), -12.0, 12.0)

        if self._f00_adv_dbz is None:
            self._f00_adv_dbz = smooth_prior_from_env(pop, rate, th)
        else:
            self._f00_adv_dbz = advect_f00_radar(self._f00_adv_dbz, u_cells, v_cells)

        z_field = self.noise.step(u_cells, v_cells, rho=self.rho)
        if atmos_phys_vec is not None:
            atmos_2d = {k: _scatter(v, 0.0) for k, v in atmos_phys_vec.items() if k in ATMOS_PHYS_KEYS}
        elif self._na2_phys_traj is not None and self._na2_mx is not None and self._na2_my is not None:
            if self._na_phys_knot_leads is not None and len(self._na_phys_knot_leads) == len(self._na2_phys_traj):
                kl = self._na_phys_knot_leads
                hf = max(float(kl[0]), min(float(h), float(kl[-1])))
                i1 = 1
                while i1 < len(kl) - 1 and float(kl[i1]) < hf:
                    i1 += 1
                i0 = i1 - 1
                span = max(1.0e-6, float(kl[i1] - kl[i0]))
                w_i = max(0.0, min(1.0, (hf - float(kl[i0])) / span))
            else:
                pos = max(0.0, min(float(h) / 3.0, float(len(self._na2_phys_traj) - 1) - 1.0e-4))
                i0 = int(math.floor(pos))
                i1 = min(i0 + 1, len(self._na2_phys_traj) - 1)
                w_i = pos - float(i0)
            p_interp = (1.0 - w_i) * self._na2_phys_traj[i0].astype(np.float32) + w_i * self._na2_phys_traj[i1].astype(np.float32)
            atmos_2d = {
                key: cv2.remap(
                    np.ascontiguousarray(p_interp[ci], dtype=np.float32),
                    self._na2_mx, self._na2_my,
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                for ci, key in enumerate(ATMOS_PHYS_KEYS)
            }
        else:
            atmos_2d = {}

        dt = instant(int(now) + int(h))
        sc = make_scalar_cond_v2(h, float(dt.hour), float(dt.timetuple().tm_yday))
        cond_v2 = build_cond_channels_v2(
            self._f00_adv_dbz, h, pop, rate, th, t_f, td_f, u10, v10, mslp, atmos_2d,
        )
        syn_4 = self._interp_syn_4(h)
        cond_v4 = np.concatenate((cond_v2, syn_4), axis=0)
        workers = tile_workers(self.batch_workers)
        out_2d, run_stats = run_conus_tiles_v4(
            self.model, cond_v4, sc, z_field,
            tile=self.tile, halo=self.halo, stride=self.stride, batch_size=self.batch_size,
            noise_scale=self.noise_scale, device="cpu",
            batch_workers=workers,
        )
        out_2d = despeckle_output_dbz(out_2d, min_area=12, keep_peak_dbz=22.0)
        out = np.around(out_2d[self.my, self.mx], 2).astype(np.float32)
        out = np.where(out >= MIN_DBZ, np.clip(out, MIN_DBZ, MAX_DBZ), CLEAR_DBZ).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError(f"Non-finite ReflFlowV4 output at F{h:02d}")
        self.stats[str(h)] = {
            "active_tiles": int(run_stats.active_tiles),
            "batch_workers": workers,
            "total_tiles": int(run_stats.total_tiles),
            "w_adv": round(radar_decay_weight(h), 4),
            "ge20": int((out >= 20.0).sum()),
            "ge35": int((out >= 35.0).sum()),
            "ge45": int((out >= 45.0).sum()),
        }
        return out

    def summary(self) -> dict:
        if not self.stats:
            return {}
        return {
            "version": VERSION_V4,
            "hours": len(self.stats),
            "has_synoptic": self._syn_r_traj is not None,
            "avg_active_tiles": round(float(np.mean([v["active_tiles"] for v in self.stats.values()])), 1),
            "paired_batch_hours": sum(v.get("batch_workers") == 2 for v in self.stats.values()),
            "max_ge35": int(max(v["ge35"] for v in self.stats.values())),
            "max_ge45": int(max(v["ge45"] for v in self.stats.values())),
        }


__all__ = [
    "ADVECT_LEADS_V4",
    "COND_V4_CH",
    "GOES_FLOW_CTX_CH",
    "SYN_DRIVER_CH",
    "SYN_EXTRA_CH",
    "SYN_OUT_CH",
    "VERSION_V4",
    "ReflDetailNetV4",
    "ReflFlowV4Companion",
    "SynopticReflRolloutV4",
    "build_synoptic_tile_features",
    "decode_goes_flow_ctx",
    "extract_synoptic_refl_driver",
    "run_conus_tiles_v4",
    "semi_lagrangian_advect",
]
