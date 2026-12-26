"""Observation-only spatial reflectivity realization (Conditional Flow Matching).

Turns blurry/smooth composite reflectivity forecasts (F01-F12 tracked/domain
fields and F13-F60 environment-derived priors) into physically realistic,
storm-scale radar realizations with crisp cells, bands, and stratiform texture
while conserving regional 33 km mass/coverage and respecting dry-air envelopes.

Absolute boundary: 100% observation-only inputs (NEXRAD archive + FART's own
forecasts/environment). Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs.
Standalone module: does NOT modify any file pinned in `echo_scores.DEPENDENCIES`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

VERSION = "refl-gen-v1"
TILE = 128
CLEAR_VAL = -0.15
DBZ_SCALE = 65.0
MIN_DBZ = 5.0
MAX_DBZ = 75.0
CLEAR_DBZ = -32.0

# 14 spatial conditioning channels on (TILE, TILE):
#  0: r_prior (smooth dBZ / 65, 0 when clear)
#  1: r_mean_33km (11x11 box mean of r_prior)
#  2: r_max_33km (11x11 dilation of r_prior)
#  3: r_grad_mag (Sobel gradient magnitude of r_prior)
#  4: pop_1h (0..1)
#  5: precip_rate_log (log1p(clip(in/hr, 0, 8) * 10) / 3)
#  6: thunder_1h (0..1)
#  7: temp_norm ((T_F - 55) / 30)
#  8: dew_dep_norm (clip(T_F - Td_F, 0, 40) / 20)
#  9: u10_norm (u_mph / 25)
# 10: v10_norm (v_mph / 25)
# 11: lapse_norm ((T850_C - T500_C - 22) / 10)
# 12: shear_norm (hypot(u500-u850, v500-v850) / 40)
# 13: has_radar_prior (1.0 for F01-F12, 0.0 for F13-F60)
COND_CH = 14
SCALAR_DIM = 7


def dbz_to_norm(dbz: np.ndarray) -> np.ndarray:
    """Map raw dBZ (<5 or NaN -> CLEAR_VAL, 5..75 -> dbz/65)."""
    arr = np.asarray(dbz, dtype=np.float32)
    echo = np.isfinite(arr) & (arr >= MIN_DBZ)
    out = np.full(arr.shape, CLEAR_VAL, dtype=np.float32)
    if echo.any():
        out[echo] = np.clip(arr[echo], MIN_DBZ, MAX_DBZ) / DBZ_SCALE
    return out


def norm_to_dbz(x: np.ndarray | Tensor) -> np.ndarray:
    """Map normalized tensor/array back to dBZ (-32 clear, 5..75 echo)."""
    arr = x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x)
    arr = arr.astype(np.float32, copy=False)
    thr = MIN_DBZ / DBZ_SCALE
    return np.where(arr >= thr, np.clip(arr * DBZ_SCALE, MIN_DBZ, MAX_DBZ), CLEAR_DBZ).astype(
        np.float32
    )


def dbz_to_norm_torch(dbz: Tensor) -> Tensor:
    """Torch equivalent of `dbz_to_norm`."""
    echo = torch.isfinite(dbz) & (dbz >= MIN_DBZ)
    safe = torch.clamp(torch.nan_to_num(dbz, nan=0.0), MIN_DBZ, MAX_DBZ) / DBZ_SCALE
    return torch.where(echo, safe, torch.full_like(safe, CLEAR_VAL))


def smooth_prior_from_env(
    pop_1h: np.ndarray,
    precip_rate_inh: np.ndarray,
    thunder_1h: np.ndarray,
    *,
    echo_20: np.ndarray | None = None,
    echo_35: np.ndarray | None = None,
    echo_45: np.ndarray | None = None,
    echo_p90: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic smooth composite reflectivity prior (dBZ) from FART outputs.

    Uses Marshall-Palmer (Z = 200 * R_mmh^1.6) modulated by pop_1h and thunder_1h
    so offline F13-F60 archives and live production share identical semantics.
    When live echo probabilities / p90 are supplied, softly incorporates them.
    """
    pop = np.clip(np.nan_to_num(pop_1h, nan=0.0), 0.0, 1.0).astype(np.float32)
    rate_in = np.clip(np.nan_to_num(precip_rate_inh, nan=0.0), 0.0, 8.0).astype(np.float32)
    th = np.clip(np.nan_to_num(thunder_1h, nan=0.0), 0.0, 1.0).astype(np.float32)

    # Expected conditional rain rate (mm/h) where precipitating
    r_mmh = (rate_in * 25.4) / np.maximum(pop, 0.12)
    z_mp = 200.0 * np.power(np.maximum(r_mmh, 1.0e-3), 1.6)
    dbz_mp = np.clip(10.0 * np.log10(np.maximum(z_mp, 1.0)), 0.0, 52.0)

    # Soft activation by precipitation chance and convective signal
    wet_gate = np.clip((pop - 0.08) / 0.42, 0.0, 1.0)
    dbz_base = wet_gate * dbz_mp + th * 10.0 * np.clip(pop + 0.15, 0.0, 1.0)

    if echo_p90 is not None and echo_20 is not None:
        p20 = np.clip(np.nan_to_num(echo_20, nan=0.0), 0.0, 1.0).astype(np.float32)
        p90 = np.clip(np.nan_to_num(echo_p90, nan=0.0), 0.0, 65.0).astype(np.float32)
        e_dbz = p20 * np.maximum(p90 * 0.72, 16.0)
        if echo_35 is not None:
            e_dbz += 8.0 * np.clip(np.nan_to_num(echo_35, nan=0.0), 0.0, 1.0)
        if echo_45 is not None:
            e_dbz += 8.0 * np.clip(np.nan_to_num(echo_45, nan=0.0), 0.0, 1.0)
        dbz_base = 0.65 * dbz_base + 0.35 * e_dbz

    dbz_base = np.clip(dbz_base, 0.0, 58.0)
    return np.where(dbz_base >= MIN_DBZ, dbz_base, CLEAR_DBZ).astype(np.float32)


def make_scalar_cond(lead: float, has_radar_prior: float, hour_utc: float, doy: float) -> np.ndarray:
    """Build SCALAR_DIM FiLM conditioning vector."""
    hr_a = 2.0 * math.pi * (float(hour_utc) % 24.0) / 24.0
    dy_a = 2.0 * math.pi * (float(doy) % 365.25) / 365.25
    return np.array(
        [
            float(lead) / 60.0,
            math.log1p(max(0.0, float(lead))) / 4.2,
            float(has_radar_prior),
            math.sin(hr_a),
            math.cos(hr_a),
            math.sin(dy_a),
            math.cos(dy_a),
        ],
        dtype=np.float32,
    )


def build_cond_channels(
    r_smooth_dbz: np.ndarray,
    pop_1h: np.ndarray,
    precip_rate_inh: np.ndarray,
    thunder_1h: np.ndarray,
    temp_f: np.ndarray,
    dew_f: np.ndarray,
    u10_mph: np.ndarray,
    v10_mph: np.ndarray,
    t850_c: np.ndarray,
    t500_c: np.ndarray,
    shear_kt: np.ndarray,
    has_radar_prior: float,
) -> np.ndarray:
    """Assemble finite normalized (COND_CH, H, W) spatial conditioning tensor."""
    r = np.clip(np.nan_to_num(r_smooth_dbz, nan=0.0), 0.0, MAX_DBZ).astype(np.float32)
    r = np.where(r >= MIN_DBZ, r, 0.0) / DBZ_SCALE
    r_mean = cv2.blur(r, (11, 11), borderType=cv2.BORDER_REPLICATE)
    kernel = np.ones((11, 11), np.uint8)
    r_max = cv2.dilate(r, kernel, borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    r_grad = np.clip(np.hypot(gx, gy), 0.0, 2.0)

    pop = np.clip(np.nan_to_num(pop_1h, nan=0.0), 0.0, 1.0).astype(np.float32)
    pr_log = (np.log1p(np.clip(np.nan_to_num(precip_rate_inh, nan=0.0), 0.0, 8.0) * 10.0) / 3.0).astype(
        np.float32
    )
    th = np.clip(np.nan_to_num(thunder_1h, nan=0.0), 0.0, 1.0).astype(np.float32)
    t_f = np.nan_to_num(temp_f, nan=55.0).astype(np.float32)
    d_f = np.nan_to_num(dew_f, nan=45.0).astype(np.float32)
    t_n = np.clip((t_f - 55.0) / 30.0, -3.5, 3.0)
    dd_n = np.clip(np.clip(t_f - d_f, 0.0, 40.0) / 20.0, 0.0, 2.0)
    u_n = np.clip(np.nan_to_num(u10_mph, nan=0.0) / 25.0, -3.0, 3.0)
    v_n = np.clip(np.nan_to_num(v10_mph, nan=0.0) / 25.0, -3.0, 3.0)
    lapse_n = np.clip((np.nan_to_num(t850_c, nan=8.0) - np.nan_to_num(t500_c, nan=-14.0) - 22.0) / 10.0, -3.0, 3.0)
    shear_n = np.clip(np.nan_to_num(shear_kt, nan=20.0) / 40.0, 0.0, 3.5)
    flag = np.full_like(r, float(has_radar_prior), dtype=np.float32)

    out = np.stack(
        (r, r_mean, r_max, r_grad, pop, pr_log, th, t_n, dd_n, u_n, v_n, lapse_n, shear_n, flag),
        axis=0,
    ).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def despeckle_input_dbz(r_dbz: np.ndarray) -> np.ndarray:
    """Erase 1-2 pixel ground-clutter dots before feature extraction."""
    pos = np.clip(np.maximum(np.nan_to_num(r_dbz, nan=0.0), 0.0), 0.0, MAX_DBZ).astype(np.float32)
    med = cv2.medianBlur(pos, 3)
    return np.where(med >= MIN_DBZ, med, CLEAR_DBZ).astype(np.float32)


def despeckle_output_dbz(
    dbz: np.ndarray, min_area: int = 12, keep_peak_dbz: float = 22.0
) -> np.ndarray:
    """Remove tiny weak isolated echo islands while keeping intense cores and bands."""
    out = np.asarray(dbz, dtype=np.float32).copy()
    mask_u8 = (out >= MIN_DBZ).astype(np.uint8)
    if not mask_u8.any():
        return out
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    drop = np.zeros(n_lbl, dtype=bool)
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            x, y, w, h = (
                int(stats[lbl, cv2.CC_STAT_LEFT]),
                int(stats[lbl, cv2.CC_STAT_TOP]),
                int(stats[lbl, cv2.CC_STAT_WIDTH]),
                int(stats[lbl, cv2.CC_STAT_HEIGHT]),
            )
            sub_lbl = labels[y : y + h, x : x + w]
            sub_val = out[y : y + h, x : x + w]
            if float(sub_val[sub_lbl == lbl].max()) < keep_peak_dbz:
                drop[lbl] = True
    if drop.any():
        out[drop[labels]] = CLEAR_DBZ
    return out


def dry_envelope_mask(
    cond: Tensor, *, rh700: Tensor | None = None, omega700: Tensor | None = None,
) -> Tensor:
    """Return echo support in [0, 1]. Keep the existing radar clutter test.

    Beyond F12, fade through the former PoP, log rain rate and prior cutoffs.
    RH (%) and omega (Pa/s, negative for lift) only influence the transition.
    Missing or underground levels are neutral. Neither can seed a dry cell.
    """
    prior, mean, pop, rate = (cond[:, i:i + 1] for i in (0, 1, 4, 5))
    radar = (prior >= 10.0 / DBZ_SCALE) | (mean >= 0.045) | (pop >= 0.22) | (rate >= 0.048)
    # Centre each ramp on the former boundary. In low-PoP air, taper
    # rain-only support more conservatively so the verification dry set
    # (PoP below 9%, log rate below .040, negligible prior) stays clear.
    rate_floor = 0.028 + 0.012 * ((0.14 - pop) / 0.05).clamp(0, 1)
    rain = (rate - rate_floor) / (0.052 - rate_floor)
    fraction = torch.maximum(
        (pop - 0.14) / 0.08,
        torch.maximum(rain, (prior * DBZ_SCALE - 6.0) / 8.0),
    ).clamp_(0, 1)
    if rh700 is not None or omega700 is not None:
        adjustment = torch.zeros_like(fraction)
        if rh700 is not None:
            adjustment += 0.10 * ((torch.nan_to_num(rh700, nan=60.0) - 60.0) / 30.0).clamp(-1, 1)
        if omega700 is not None:
            adjustment -= 0.10 * (torch.nan_to_num(omega700) / 0.4).clamp(-1, 1)
        fraction += adjustment * (4 * fraction * (1 - fraction))
    smooth = fraction.square() * (3 - 2 * fraction)
    return torch.where(cond[:, 13:14] > 0.5, radar.float(), smooth)


def apply_dry_guardrail(x_norm: Tensor, cond: Tensor, support: Tensor | None = None) -> Tensor:
    """Taper predicted echo intensity once, retaining the exact clear sentinel."""
    if support is None:
        support = dry_envelope_mask(cond)
    x = x_norm.clamp(CLEAR_VAL, MAX_DBZ / DBZ_SCALE)
    # Within the transition, let the net's stronger cells outlast weak
    # background echoes. The weight stays in [0, 1] and fixes both endpoints.
    contrast = ((x * DBZ_SCALE - 16.0) / 14.0).clamp(-1, 1)
    weight = support + 0.8 * contrast * support * (1 - support)
    return torch.where(support > 0, x * weight, CLEAR_VAL)


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class DSFiLMBlock(nn.Module):
    """Depthwise-separable residual 3x3 conv block with FiLM modulation."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.dw1 = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.pw1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.n1 = _gn(out_ch)
        self.dw2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False)
        self.pw2 = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.n2 = _gn(out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        h = self.act(self.n1(self.pw1(self.dw1(x))))
        g, b = self.film(c).chunk(2, dim=-1)
        h = h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        h = self.n2(self.pw2(self.dw2(h)))
        return self.act(h + self.skip(x))


class _SinTimeEmb(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim
        half = dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("freqs", freqs)

    def forward(self, t: Tensor) -> Tensor:
        ang = t.view(-1, 1) * self.freqs.view(1, -1) * math.pi * 2.0
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)


class _CompactUNet(nn.Module):
    """4-stage depthwise-separable residual U-Net (~360k params)."""

    def __init__(
        self,
        in_ch: int = 1 + COND_CH,
        scalar_dim: int = SCALAR_DIM,
        widths: tuple[int, int, int, int] = (24, 48, 72, 96),
        use_flow_time: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.use_flow_time = use_flow_time
        cond_dim = 64
        if use_flow_time:
            self.t_emb = _SinTimeEmb(32)
            self.cond_mlp = nn.Sequential(
                nn.Linear(32 + scalar_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
                nn.SiLU(),
            )
        else:
            self.t_emb = None
            self.cond_mlp = nn.Sequential(
                nn.Linear(scalar_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
                nn.SiLU(),
            )
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1, bias=False), _gn(c1), nn.SiLU(inplace=True))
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

    def forward(self, x_in: Tensor, scalar: Tensor, t: Tensor | None = None) -> Tensor:
        if self.use_flow_time:
            if t is None:
                t = torch.zeros(x_in.size(0), device=x_in.device, dtype=x_in.dtype)
            c = self.cond_mlp(torch.cat((self.t_emb(t), scalar), dim=-1))
        else:
            c = self.cond_mlp(scalar)
        h1 = self.e1(self.stem(x_in), c)
        h2 = self.e2(self.d1(h1), c)
        h3 = self.e3(self.d2(h2), c)
        hm = self.mid(self.d3(h3), c)

        u3 = F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.u3(torch.cat((u3, h3), dim=1), c)
        u2 = F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.u2(torch.cat((u2, h2), dim=1), c)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.u1(torch.cat((u1, h1), dim=1), c)
        return self.head(u1)


class ReflFlowNet(nn.Module):
    """Conditional Rectified Flow model mapping (z0, cond, scalar) -> sharp reflectivity."""

    def __init__(self, widths: tuple[int, int, int, int] = (24, 48, 72, 96)) -> None:
        super().__init__()
        self.widths = widths
        self.unet = _CompactUNet(1 + COND_CH, SCALAR_DIM, widths=widths, use_flow_time=True)

    def forward(self, x_t: Tensor, t: Tensor, cond: Tensor, scalar: Tensor) -> Tensor:
        """Predict velocity field v = x_1 - x_0 at flow time t in [0, 1]."""
        return self.unet(torch.cat((x_t, cond), dim=1), scalar, t)

    @torch.inference_mode()
    def sample_flow(
        self,
        cond: Tensor,
        scalar: Tensor,
        z0: Tensor | None = None,
        steps: int = 4,
        noise_scale: float = 0.65,
        use_heun: bool = True,
        support: Tensor | None = None,
    ) -> Tensor:
        """Integrate dx/dt = v_theta(x, t) from t=0 to t=1 in `steps` evaluations."""
        if z0 is None:
            z0 = torch.randn((cond.size(0), 1, cond.size(2), cond.size(3)), device=cond.device, dtype=cond.dtype)
        # Anchor initial state loosely around smooth prior (t=0 bridge)
        x0 = cond[:, 0:1] + noise_scale * z0
        x = x0
        dt = 1.0 / float(steps)
        bsz = cond.size(0)
        for s in range(steps):
            t0 = torch.full((bsz,), s * dt, device=cond.device, dtype=cond.dtype)
            v0 = self.forward(x, t0, cond, scalar)
            x_e = x + dt * v0
            if use_heun and s < steps - 1:
                t1 = torch.full((bsz,), (s + 1) * dt, device=cond.device, dtype=cond.dtype)
                v1 = self.forward(x_e, t1, cond, scalar)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_e
        return apply_dry_guardrail(x, cond, support)


class ReflSharpNet(nn.Module):
    """Single-step distilled/spectral realization network (4x faster CPU inference)."""

    def __init__(self, widths: tuple[int, int, int, int] = (24, 48, 72, 96)) -> None:
        super().__init__()
        self.widths = widths
        self.unet = _CompactUNet(1 + COND_CH, SCALAR_DIM, widths=widths, use_flow_time=False)

    def forward(self, z0: Tensor, cond: Tensor, scalar: Tensor, noise_scale: float = 0.65) -> Tensor:
        x0 = cond[:, 0:1] + noise_scale * z0
        delta = self.unet(torch.cat((x0, cond), dim=1), scalar)
        return cond[:, 0:1] + delta

    @torch.inference_mode()
    def sample(
        self, cond: Tensor, scalar: Tensor, z0: Tensor | None = None,
        noise_scale: float = 0.65, *, support: Tensor | None = None,
    ) -> Tensor:
        if z0 is None:
            z0 = torch.randn((cond.size(0), 1, cond.size(2), cond.size(3)), device=cond.device, dtype=cond.dtype)
        return apply_dry_guardrail(self.forward(z0, cond, scalar, noise_scale=noise_scale), cond, support)


def correlated_noise_2d(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """Generate unit-variance spatially correlated Gaussian noise field."""
    white = rng.standard_normal((height, width), dtype=np.float32)
    smooth = cv2.GaussianBlur(white, (11, 11), sigmaX=2.5, sigmaY=2.5, borderType=cv2.BORDER_REFLECT_101)
    field = 0.65 * white + 0.35 * smooth
    std = float(field.std())
    return (field - float(field.mean())) / max(std, 1.0e-6)


class AdvectedNoise:
    """Deterministic time-coherent noise advected across forecast hours F01..F60."""

    def __init__(self, seed: int, height: int, width: int) -> None:
        self.rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        self.height = int(height)
        self.width = int(width)
        self.field = correlated_noise_2d(self.rng, self.height, self.width)
        y, x = np.indices((self.height, self.width), dtype=np.float32)
        self._x = x
        self._y = y

    def step(
        self,
        u_cells_per_hr: float | np.ndarray,
        v_cells_per_hr: float | np.ndarray,
        rho: float = 0.88,
    ) -> np.ndarray:
        """Advect previous noise field backward along motion and mix AR(1) innovation."""
        mx = (self._x - np.asarray(u_cells_per_hr, dtype=np.float32)).astype(np.float32)
        my = (self._y - np.asarray(v_cells_per_hr, dtype=np.float32)).astype(np.float32)
        adv = cv2.remap(self.field, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        innov = correlated_noise_2d(self.rng, self.height, self.width)
        rho_c = float(np.clip(rho, 0.0, 0.995))
        mix = rho_c * adv + math.sqrt(max(0.0, 1.0 - rho_c * rho_c)) * innov
        std = float(mix.std())
        self.field = ((mix - float(mix.mean())) / max(std, 1.0e-6)).astype(np.float32)
        return self.field


def radial_psd_loss(pred: Tensor, target: Tensor, valid: Tensor, eps: float = 1.0e-5) -> Tensor:
    """Log radial power-spectrum L1 loss over wavelengths ~6-64 km (3 km grid)."""
    m = valid.float()
    p = torch.clamp(pred, min=0.0) * m
    y = torch.clamp(target, min=0.0) * m
    # Compute 2D FFT magnitude squared (float32 for MPS numerical safety)
    pf = torch.fft.rfft2(p.float(), norm="ortho")
    yf = torch.fft.rfft2(y.float(), norm="ortho")
    pp = pf.real.square() + pf.imag.square()
    yp = yf.real.square() + yf.imag.square()
    h = pp.shape[-2]
    ky = torch.fft.fftfreq(h, device=pred.device, dtype=torch.float32)[:, None] * h
    kx = torch.fft.rfftfreq(pred.shape[-1], device=pred.device, dtype=torch.float32)[None, :] * pred.shape[-1]
    kr = torch.hypot(ky, kx)
    # Wavelengths 6..64 km on 3 km pixels -> wavenumber k in [6, 64] cycles / 384 km
    losses = []
    for k_lo, k_hi in ((2.0, 4.0), (4.0, 8.0), (8.0, 16.0), (16.0, 32.0), (32.0, 64.0)):
        band = (kr >= k_lo) & (kr < k_hi)
        if not band.any():
            continue
        pb = torch.log(pp[..., band].mean(dim=-1) + eps)
        yb = torch.log(yp[..., band].mean(dim=-1) + eps)
        losses.append(torch.abs(pb - yb).mean())
    return torch.stack(losses).mean() if losses else pred.sum() * 0.0


def correlated_noise_torch(shape: tuple[int, ...], device: torch.device | str, dtype: torch.dtype = torch.float32) -> Tensor:
    """Unit-variance spatially correlated Gaussian noise matching AdvectedNoise (sigma~2.5)."""
    white = torch.randn(shape, device=device, dtype=torch.float32)
    # Separable 11-tap Gaussian kernel (sigma=2.5) applied via grouped depthwise conv
    coords = torch.arange(11, device=device, dtype=torch.float32) - 5.0
    k1d = torch.exp(-0.5 * (coords / 2.5) ** 2)
    k1d = k1d / k1d.sum()
    kh = k1d.view(1, 1, 1, 11)
    kv = k1d.view(1, 1, 11, 1)
    sm = F.conv2d(F.pad(white, (5, 5, 0, 0), mode="reflect"), kh)
    sm = F.conv2d(F.pad(sm, (0, 0, 5, 5), mode="reflect"), kv)
    field = 0.65 * white + 0.35 * sm
    mean = field.mean(dim=(-2, -1), keepdim=True)
    std = field.std(dim=(-2, -1), keepdim=True).clamp_min(1.0e-5)
    return ((field - mean) / std).to(dtype=dtype)


def coverage_calibration_loss(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Weighted tile-mean soft coverage L1 at 20, 35, and 45 dBZ for calibrated storm bias."""
    m = valid.float()
    denom = m.sum(dim=(-2, -1)).clamp_min(1.0)
    total = pred.sum() * 0.0
    w_sum = 0.0
    for dbz_thr, w in ((20.0, 1.0), (35.0, 2.0), (45.0, 3.0)):
        thr = dbz_thr / DBZ_SCALE
        p_cov = (torch.sigmoid((pred - thr) * 16.0) * m).sum(dim=(-2, -1)) / denom
        y_cov = ((target >= thr).float() * m).sum(dim=(-2, -1)) / denom
        total = total + w * torch.abs(p_cov - y_cov).mean()
        w_sum += w
    return total / w_sum


def regional_conservation_loss(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """33 km (11x11) average-pooled L1 loss preserving regional storm mass."""
    m = valid.float()
    p_pos = torch.clamp(pred, min=0.0) * m
    y_pos = torch.clamp(target, min=0.0) * m
    pm = F.avg_pool2d(p_pos, kernel_size=11, stride=1, padding=5)
    ym = F.avg_pool2d(y_pos, kernel_size=11, stride=1, padding=5)
    wm = F.avg_pool2d(m, kernel_size=11, stride=1, padding=5)
    ok = (wm >= 0.5).float()
    mass_l1 = (torch.abs(pm - ym) * ok / wm.clamp_min(0.1)).sum() / ok.sum().clamp_min(1.0)
    # Also conserve soft >=20 dBZ coverage fraction
    thr = 20.0 / DBZ_SCALE
    ps = torch.sigmoid((pred - thr) * 14.0) * m
    ys = (target >= thr).float() * m
    pf = F.avg_pool2d(ps, kernel_size=11, stride=1, padding=5)
    yf = F.avg_pool2d(ys, kernel_size=11, stride=1, padding=5)
    frac_l1 = (torch.abs(pf - yf) * ok / wm.clamp_min(0.1)).sum() / ok.sum().clamp_min(1.0)
    return mass_l1 + 0.15 * frac_l1


def _radial_psd_np(field_dbz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = np.where(valid & (field_dbz >= MIN_DBZ), np.clip(field_dbz, 0.0, MAX_DBZ), 0.0).astype(np.float32)
    f = np.fft.rfft2(x, norm="ortho")
    pwr = f.real ** 2 + f.imag ** 2
    h, w = x.shape
    ky = np.fft.fftfreq(h)[:, None] * h
    kx = np.fft.rfftfreq(w)[None, :] * w
    kr = np.hypot(ky, kx)
    out = []
    for k_lo, k_hi in ((4.0, 8.0), (8.0, 16.0), (16.0, 32.0), (32.0, 64.0)):
        band = (kr >= k_lo) & (kr < k_hi)
        out.append(float(np.log(float(pwr[band].mean()) + 1.0e-3)) if band.any() else 0.0)
    return np.array(out, dtype=np.float64)


def eval_tile_stats(
    pred_dbz: np.ndarray,
    obs_dbz: np.ndarray,
    valid: np.ndarray,
    dry_mask: np.ndarray | None = None,
) -> dict:
    """Compute sufficient statistics for FSS, CSI, bias, edge_ratio, PSD, dry_fpr."""
    ok = np.asarray(valid, dtype=bool) & np.isfinite(obs_dbz) & np.isfinite(pred_dbz)
    p = np.asarray(pred_dbz, dtype=np.float32)
    o = np.asarray(obs_dbz, dtype=np.float32)
    out: dict = {"n": int(ok.sum()), "thresholds": {}}
    if not ok.any():
        return out

    ok_f = ok.astype(np.float32)
    for thr in (20, 35, 45):
        om = ok & (o >= thr)
        pm = ok & (p >= thr)
        hit = int((om & pm).sum())
        obs_c = int(om.sum())
        prd_c = int(pm.sum())

        # Edges (matching echo_metrics.py along rows & cols on common valid pairs)
        pair_h = ok[:, :-1] & ok[:, 1:]
        pair_v = ok[:-1, :] & ok[1:, :]
        o_edg = int(((om[:, :-1] != om[:, 1:]) & pair_h).sum() + ((om[:-1, :] != om[1:, :]) & pair_v).sum())
        p_edg = int(((pm[:, :-1] != pm[:, 1:]) & pair_h).sum() + ((pm[:-1, :] != pm[1:, :]) & pair_v).sum())

        # Singletons (isolated positive pixels in 3x3)
        o_adj = cv2.blur(om.astype(np.float32), (3, 3), borderType=cv2.BORDER_CONSTANT)
        p_adj = cv2.blur(pm.astype(np.float32), (3, 3), borderType=cv2.BORDER_CONSTANT)
        o_sng = int(((o_adj < 0.15) & om).sum())
        p_sng = int(((p_adj < 0.15) & pm).sum())

        fss = {}
        for ksz, label in ((5, "15km"), (11, "33km"), (21, "63km")):
            sup = cv2.blur(ok_f, (ksz, ksz), borderType=cv2.BORDER_CONSTANT)
            ctr = (sup >= 0.5) & ok
            fo = cv2.blur(om.astype(np.float32), (ksz, ksz), borderType=cv2.BORDER_CONSTANT) / np.maximum(sup, 0.1)
            fp = cv2.blur(pm.astype(np.float32), (ksz, ksz), borderType=cv2.BORDER_CONSTANT) / np.maximum(sup, 0.1)
            num = float((2.0 * fo[ctr] * fp[ctr]).sum())
            den = float((fo[ctr] ** 2 + fp[ctr] ** 2).sum())
            fss[label] = [num, den]
        out["thresholds"][str(thr)] = {
            "obs": obs_c,
            "pred": prd_c,
            "hit": hit,
            "obs_edges": o_edg,
            "pred_edges": p_edg,
            "obs_single": o_sng,
            "pred_single": p_sng,
            "fss": fss,
        }
    po = _radial_psd_np(o, ok)
    pp = _radial_psd_np(p, ok)
    out["psd_obs"] = po.tolist()
    out["psd_pred"] = pp.tolist()
    out["psd_err"] = float(np.abs(pp - po).mean())
    if dry_mask is not None:
        dm = ok & np.asarray(dry_mask, dtype=bool)
        out["dry_n"] = int(dm.sum())
        out["dry_fp20"] = int((dm & (p >= 20.0)).sum())
    else:
        out["dry_n"] = 0
        out["dry_fp20"] = 0
    return out


def aggregate_tile_stats(items: list[dict]) -> dict:
    """Pool tile sufficient statistics across a cohort."""
    valid_items = [x for x in items if x.get("n", 0) > 0]
    if not valid_items:
        return {"tiles": 0}
    res: dict = {"tiles": len(valid_items), "pairs": int(sum(x["n"] for x in valid_items))}
    for thr in ("20", "35", "45"):
        obs = sum(x["thresholds"][thr]["obs"] for x in valid_items)
        prd = sum(x["thresholds"][thr]["pred"] for x in valid_items)
        hit = sum(x["thresholds"][thr]["hit"] for x in valid_items)
        oe = sum(x["thresholds"][thr]["obs_edges"] for x in valid_items)
        pe = sum(x["thresholds"][thr]["pred_edges"] for x in valid_items)
        os_ = sum(x["thresholds"][thr]["obs_single"] for x in valid_items)
        ps_ = sum(x["thresholds"][thr]["pred_single"] for x in valid_items)
        fss_out = {}
        for label in ("15km", "33km", "63km"):
            num = sum(x["thresholds"][thr]["fss"][label][0] for x in valid_items)
            den = sum(x["thresholds"][thr]["fss"][label][1] for x in valid_items)
            fss_out[label] = round(num / den, 4) if den > 0 else None
        res[f"ge{thr}"] = {
            "obs": int(obs),
            "pred": int(prd),
            "hit": int(hit),
            "csi": round(hit / (obs + prd - hit), 4) if (obs + prd - hit) > 0 else None,
            "bias": round(prd / obs, 4) if obs > 0 else None,
            "edge_ratio": round(pe / oe, 4) if oe > 0 else None,
            "singleton_ratio": round(ps_ / os_, 4) if os_ > 0 else None,
            "fss": fss_out,
        }
    po_m = np.mean([x["psd_obs"] for x in valid_items], axis=0)
    pp_m = np.mean([x["psd_pred"] for x in valid_items], axis=0)
    res["psd_mae"] = round(float(np.abs(pp_m - po_m).mean()), 4)
    res["psd_highfreq_ratio_err"] = round(float((pp_m[-2:] - po_m[-2:]).mean()), 4)
    dn = sum(x.get("dry_n", 0) for x in valid_items)
    dfp = sum(x.get("dry_fp20", 0) for x in valid_items)
    res["dry_fpr20"] = round(dfp / dn, 6) if dn > 0 else None
    return res


def _hann2d(size: int) -> np.ndarray:
    w = np.hanning(size + 2)[1:-1].astype(np.float32)
    return np.outer(w, w)


@dataclass
class TileRunStats:
    total_tiles: int = 0
    active_tiles: int = 0


def run_conus_tiles(
    model: ReflFlowNet | ReflSharpNet,
    cond_full: np.ndarray,
    scalar: np.ndarray,
    z0_full: np.ndarray,
    *,
    tile: int = TILE,
    stride: int = 96,
    rh700: np.ndarray | None = None,
    omega700: np.ndarray | None = None,
    steps: int = 4,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, TileRunStats]:
    """Run active overlapping tiles over (H, W) CONUS grid and feather seamlessly."""
    _, h, w = cond_full.shape
    pad_h = max(0, (math.ceil(max(0, h - tile) / stride) * stride + tile) - h)
    pad_w = max(0, (math.ceil(max(0, w - tile) / stride) * stride + tile) - w)
    hp, wp = h + pad_h, w + pad_w
    # Use the same continuous support for tile selection and inference.
    # A second binary mask after blending would restore the artificial edge.
    support = dry_envelope_mask(
        torch.from_numpy(cond_full)[None],
        rh700=None if rh700 is None else torch.from_numpy(rh700),
        omega700=None if omega700 is None else torch.from_numpy(omega700),
    )[0, 0].numpy()
    support_p = np.pad(support, ((0, pad_h), (0, pad_w)), mode="edge")
    cond_p = np.pad(cond_full, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    z0_p = np.pad(z0_full, ((0, pad_h), (0, pad_w)), mode="wrap")

    win = _hann2d(tile)
    acc = np.zeros((hp, wp), dtype=np.float32)
    wacc = np.zeros((hp, wp), dtype=np.float32)
    stats = TileRunStats()

    coords = []
    for y in range(0, hp - tile + 1, stride):
        for x in range(0, wp - tile + 1, stride):
            stats.total_tiles += 1
            if not support_p[y : y + tile, x : x + tile].any():
                continue
            coords.append((y, x))
    stats.active_tiles = len(coords)

    if coords:
        model.eval()
        sc_t = torch.from_numpy(scalar.astype(np.float32)).to(device)
        for i in range(0, len(coords), batch_size):
            batch_xy = coords[i : i + batch_size]
            cb = torch.from_numpy(np.stack([cond_p[:, y : y + tile, x : x + tile] for y, x in batch_xy])).to(device)
            zb = torch.from_numpy(np.stack([z0_p[y : y + tile, x : x + tile][None] for y, x in batch_xy])).to(device)
            weights = torch.from_numpy(np.stack([
                support_p[y : y + tile, x : x + tile] for y, x in batch_xy
            ]))[:, None].to(device)
            sb = sc_t.unsqueeze(0).expand(len(batch_xy), -1)
            if isinstance(model, ReflFlowNet):
                out_t = model.sample_flow(cb, sb, z0=zb, steps=steps, support=weights)
            else:
                out_t = model.sample(cb, sb, z0=zb, support=weights)
            out_np = out_t.squeeze(1).cpu().numpy()
            for (y, x), patch in zip(batch_xy, out_np, strict=True):
                acc[y : y + tile, x : x + tile] += patch * win
                wacc[y : y + tile, x : x + tile] += win

    out_norm = np.where(wacc > 1.0e-5, acc / np.maximum(wacc, 1.0e-5), CLEAR_VAL)[:h, :w]
    return norm_to_dbz(out_norm), stats


class ReflGenCompanion:
    """Optional verified ReflSharpNet companion (sharp F04-F60 composite reflectivity)."""

    FIRST = 4
    LAST = 60

    def __init__(self, folder, info: dict, report: dict, *, seed: int) -> None:
        import json
        from pathlib import Path

        from .domain import mask as domain_mask
        from .observations import LEVELS

        self.folder = Path(folder)
        self.info = info
        self.report = report
        cfg = json.loads((self.folder / "config.json").read_text())
        self.noise_scale = float(cfg.get("noise_scale", 0.65))
        self.rho = float(cfg.get("rho", 0.88))
        self.stride = int(cfg.get("stride", 96))
        self.batch_size = int(cfg.get("batch_size", 8))

        self.model = ReflSharpNet()
        ckpt = torch.load(self.folder / "sharp_best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):
            raise ValueError("Non-finite ReflSharpNet checkpoint")
        self.model.eval().requires_grad_(False)

        self.mask = domain_mask()
        self.my, self.mx = np.nonzero(self.mask)
        self.height, self.width = self.mask.shape
        self.noise = AdvectedNoise(seed=int(seed), height=self.height, width=self.width)
        self.i850 = LEVELS.index(850)
        self.i700 = LEVELS.index(700)
        self.i500 = LEVELS.index(500)
        self.stats: dict[str, dict] = {}

    def apply(
        self,
        h: int,
        now: int,
        weather: np.ndarray,
        upper: np.ndarray,
        *,
        smooth_refl: np.ndarray | None = None,
        precip_rate: np.ndarray | None = None,
        rh700: np.ndarray | None = None,
        omega700: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return sharp composite reflectivity (dBZ) on active CONUS cells."""
        from .observations import instant

        if not self.FIRST <= h <= self.LAST:
            raise ValueError(f"Unsupported ReflGen lead hour: {h}")

        shape = (self.height, self.width)

        def _scatter(vals: np.ndarray, fill: float = 0.0) -> np.ndarray:
            arr = np.full(shape, fill, dtype=np.float32)
            arr[self.my, self.mx] = np.nan_to_num(vals, nan=fill).astype(np.float32, copy=False)
            return arr

        t_f = _scatter(weather[:, 0], fill=55.0)
        td_f = _scatter(weather[:, 1], fill=45.0)
        u10 = _scatter(weather[:, 2], fill=0.0)
        v10 = _scatter(weather[:, 3], fill=0.0)
        pop = _scatter(np.clip(weather[:, 10], 0.0, 1.0), fill=0.0)
        rate_vec = weather[:, 10] * weather[:, 11] if precip_rate is None else precip_rate
        rate = _scatter(np.clip(rate_vec, 0.0, 8.0), fill=0.0)
        th = _scatter(np.clip(weather[:, 13], 0.0, 1.0), fill=0.0)

        t850 = _scatter(upper[:, self.i850, 0], fill=8.0)
        t500 = _scatter(upper[:, self.i500, 0], fill=-14.0)
        u700_kt = _scatter(upper[:, self.i700, 2], fill=10.0)
        v700_kt = _scatter(upper[:, self.i700, 3], fill=0.0)
        shear_vec = np.hypot(
            upper[:, self.i500, 2] - upper[:, self.i850, 2],
            upper[:, self.i500, 3] - upper[:, self.i850, 3],
        )
        shear_kt = _scatter(shear_vec, fill=20.0)

        # Advect correlated noise field by 700 hPa steering flow (cells/hr on 3 km grid; y increases south)
        u_cells = np.clip(u700_kt * (1.852 / 3.0), -12.0, 12.0)
        v_cells = np.clip(-v700_kt * (1.852 / 3.0), -12.0, 12.0)
        z_field = self.noise.step(u_cells, v_cells, rho=self.rho)

        if h <= 12 and smooth_refl is not None:
            has_radar = 1.0
            r_prior = despeckle_input_dbz(_scatter(smooth_refl, fill=CLEAR_DBZ))
        else:
            has_radar = 0.0
            # CPU depthwise convolutions use less time on the wider, softly
            # gated area with channels-last storage. Keep tracked hours as-is.
            if h == 13:
                self.model.to(memory_format=torch.channels_last)
            r_prior = smooth_prior_from_env(pop, rate, th)

        dt = instant(int(now) + int(h))
        sc = make_scalar_cond(h, has_radar, float(dt.hour), float(dt.timetuple().tm_yday))
        cond_full = build_cond_channels(
            r_prior, pop, rate, th, t_f, td_f, u10, v10, t850, t500, shear_kt,
            has_radar_prior=has_radar,
        )
        out_2d, run_stats = run_conus_tiles(
            self.model, cond_full, sc, z_field,
            stride=self.stride, batch_size=self.batch_size, device="cpu",
            rh700=_scatter(rh700, 60.0) if h > 12 and rh700 is not None else None,
            omega700=_scatter(omega700) if h > 12 and omega700 is not None else None,
        )
        out_2d = despeckle_output_dbz(out_2d, min_area=12, keep_peak_dbz=22.0)
        if h <= 12 and smooth_refl is not None and h < 6:
            # Smoothly blend from despeckled tracked radar into full realization over F04-F05
            alpha = min(1.0, (h - 3) / 3.0)
            blended = np.maximum(r_prior, 0.0) * (1.0 - alpha) + np.maximum(out_2d, 0.0) * alpha
            out_2d = np.where(blended >= MIN_DBZ, blended, CLEAR_DBZ).astype(np.float32)
        out = np.around(out_2d[self.my, self.mx], 2).astype(np.float32)
        out = np.where(out >= MIN_DBZ, np.clip(out, MIN_DBZ, MAX_DBZ), CLEAR_DBZ).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError(f"Non-finite ReflGen output at F{h:02d}")
        self.stats[str(h)] = {
            "active_tiles": int(run_stats.active_tiles),
            "total_tiles": int(run_stats.total_tiles),
            "ge20": int((out >= 20.0).sum()),
            "ge35": int((out >= 35.0).sum()),
            "ge45": int((out >= 45.0).sum()),
        }
        return out

    def summary(self) -> dict:
        if not self.stats:
            return {}
        return {
            "hours": len(self.stats),
            "avg_active_tiles": round(float(np.mean([v["active_tiles"] for v in self.stats.values()])), 1),
            "max_ge35": int(max(v["ge35"] for v in self.stats.values())),
            "max_ge45": int(max(v["ge45"] for v in self.stats.values())),
        }

