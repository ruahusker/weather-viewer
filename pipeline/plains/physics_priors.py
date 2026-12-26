"""Observation-only atmospheric physics priors, adapters, and training losses.

100% observation-only: uses only station measurements, static coordinates,
lead time, and laws of physics (geostrophic/thermal wind, hypsometric balance,
semi-Lagrangian advection, and moisture/vector consistency). Zero HRRR, GFS,
ERA5, NWP, reanalysis, or USCRN inputs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F

from .buoy_graft import VERSION as GRAFT_VERSION, BuoyGraftedPlainsNet
from .network import Batch, PlainsNet
from .observations import LEVELS
from .records import LAGS
from .training import build

V35_VERSION = "plains-v35-phys-bf-1"

R_D = 287.05            # J / (kg K)
GRAV = 9.80665          # m / s^2
HYPSO_CONST = R_D / GRAV  # 29.271 m / K
OMEGA = 7.292115e-5     # rad / s
RHO_SURF = 1.225        # kg / m^3
MS_TO_MPH = 2.23693629
MS_TO_KT = 1.94384449
MPH_TO_KMH = 1.609344

LAG_3H = int(np.where(LAGS == 3)[0][0])
LAG_6H = int(np.where(LAGS == 6)[0][0])

PHYS_DIM = 19
ADV_DIM = 6


def _virtual_temp_k(tc: Tensor, tdc: Tensor, p_hpa: Tensor) -> Tensor:
    """Compute virtual temperature in Kelvin with safe clamping for stability."""
    t_c = tc.clamp(-100.0, 60.0)
    td_c = tdc.clamp(-100.0, 45.0)
    # Bolton saturation vapor pressure in hPa, capped at 25% of total pressure.
    es = 6.112 * torch.exp(17.67 * td_c / (td_c + 243.5))
    es = torch.minimum(es, p_hpa * 0.25)
    q = (0.622 * es / p_hpa.clamp_min(50.0)).clamp(0.0, 0.04)
    return (t_c + 273.15) * (1.0 + 0.61 * q)


def hydrostatic_hypsometric_loss(ua_pred: Tensor) -> Tensor:
    """Soft hypsometric thickness consistency loss across all adjacent pressure layers.

    ua_pred: (..., len(LEVELS), 5) with channels (tc, tdc, u_kt, v_kt, z_m).
    Zero cost at inference; returns ~0 on an exact hydrostatic atmosphere.
    """
    p = ua_pred.new_tensor(LEVELS, dtype=torch.float32)  # (8,)
    tc = ua_pred[..., 0]
    tdc = ua_pred[..., 1]
    z = ua_pred[..., 4]
    tv = _virtual_temp_k(tc, tdc, p)
    dlnp = torch.log(p[:-1] / p[1:])  # positive, shape (7,)
    dz_hypso = HYPSO_CONST * 0.5 * (tv[..., :-1] + tv[..., 1:]) * dlnp
    dz_pred = z[..., 1:] - z[..., :-1]
    ref_dlnp = math.log(850.0 / 700.0)
    scale = (25.0 * dlnp / ref_dlnp).clamp_min(10.0)
    r = ((dz_pred - dz_hypso) / scale).clamp(-20.0, 20.0)
    return (torch.sqrt(r.square() + 0.25) - 0.5).mean()


def build_radiosonde_pairs(
    radios: np.ndarray,
    max_km: float = 900.0,
    min_km: float = 50.0,
    k: int = 4,
) -> dict[str, np.ndarray]:
    """Precompute directed neighbor pairs (i, j) for horizontal thermal-wind balance."""
    lon = radios[:, 0].astype(np.float64)
    lat = radios[:, 1].astype(np.float64)
    # Local equirectangular coords in km for pair lookup only.
    x_km = (lon - lon.mean()) * np.cos(np.radians(lat.mean())) * 111.2
    y_km = (lat - lat.mean()) * 111.2
    xy_km = np.column_stack((x_km, y_km))
    tree = cKDTree(xy_km)
    dists, nbrs = tree.query(xy_km, k=min(k + 1, len(radios)))
    ii, jj, dx_m, dy_m, dist_m, f_cor = [], [], [], [], [], []
    seen: set[tuple[int, int]] = set()
    for i in range(len(radios)):
        for m in range(1, nbrs.shape[1]):
            j = int(nbrs[i, m])
            if j == i:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            lat_mid = 0.5 * (lat[i] + lat[j])
            if abs(lat_mid) < 15.0:
                continue
            dlon = (lon[j] - lon[i]) * np.cos(np.radians(lat_mid)) * 111200.0
            dlat = (lat[j] - lat[i]) * 111200.0
            d = float(math.hypot(dlon, dlat))
            if min_km * 1000.0 <= d <= max_km * 1000.0:
                seen.add(key)
                ii.append(i)
                jj.append(j)
                dx_m.append(dlon)
                dy_m.append(dlat)
                dist_m.append(d)
                f_cor.append(2.0 * OMEGA * math.sin(math.radians(lat_mid)))
    return {
        "i": np.asarray(ii, dtype=np.int64),
        "j": np.asarray(jj, dtype=np.int64),
        "dx_m": np.asarray(dx_m, dtype=np.float32),
        "dy_m": np.asarray(dy_m, dtype=np.float32),
        "dist_m": np.asarray(dist_m, dtype=np.float32),
        "f_cor": np.asarray(f_cor, dtype=np.float32),
    }


def thermal_wind_loss(
    f: Tensor,
    y: Tensor,
    pairs: dict[str, Tensor],
    layer_pairs: tuple[tuple[int, int], ...] = ((1, 3), (2, 5)),
) -> Tensor:
    """Compare predicted vs observed ageostrophic thermal-wind departures across radiosonde pairs.

    Preserves real ageostrophic flow while penalizing unphysical baroclinic inconsistencies.
    f, y: (B, T, N_raob, 8, 5) with channels (tc, tdc, u_kt, v_kt, z_m).
    """
    idx_i = pairs["i"]
    idx_j = pairs["j"]
    if idx_i.numel() == 0:
        return f.new_zeros(())
    dist = pairs["dist_m"]  # (P,)
    ex = pairs["dx_m"] / dist
    ey = pairs["dy_m"] / dist
    # Left-normal unit vector: dv_n = +(R_d/f) * ln(p_lo/p_hi) * (Tv_j - Tv_i) / dist
    nx = -ey
    ny = ex
    f_cor = pairs["f_cor"]  # (P,)

    total = f.new_zeros(())
    count = 0
    for l_lo, l_hi in layer_pairs:
        p_lo = float(LEVELS[l_lo])
        p_hi = float(LEVELS[l_hi])
        dlnp = math.log(p_lo / p_hi)
        coeff = ((R_D / f_cor) * dlnp / dist * MS_TO_KT)  # kt / K, shape (P,)

        # Predicted virtual temperatures and wind shears
        tv_lo_p = _virtual_temp_k(f[..., l_lo, 0], f[..., l_lo, 1], f.new_tensor(p_lo))
        tv_hi_p = _virtual_temp_k(f[..., l_hi, 0], f[..., l_hi, 1], f.new_tensor(p_hi))
        tv_bar_p = 0.5 * (tv_lo_p + tv_hi_p)
        du_p = 0.5 * ((f[..., idx_i, l_hi, 2] - f[..., idx_i, l_lo, 2]) + (f[..., idx_j, l_hi, 2] - f[..., idx_j, l_lo, 2]))
        dv_p = 0.5 * ((f[..., idx_i, l_hi, 3] - f[..., idx_i, l_lo, 3]) + (f[..., idx_j, l_hi, 3] - f[..., idx_j, l_lo, 3]))
        dv_n_p = du_p * nx + dv_p * ny
        dv_tw_p = coeff * (tv_bar_p[..., idx_j] - tv_bar_p[..., idx_i])

        # Observed values (strictly masked where all needed channels are finite)
        y_ok = (
            torch.isfinite(y[..., l_lo, :4]).all(dim=-1)
            & torch.isfinite(y[..., l_hi, :4]).all(dim=-1)
        )
        valid = y_ok[..., idx_i] & y_ok[..., idx_j]
        if not valid.any():
            continue
        yn = y.nan_to_num(0.0)
        tv_lo_o = _virtual_temp_k(yn[..., l_lo, 0], yn[..., l_lo, 1], f.new_tensor(p_lo))
        tv_hi_o = _virtual_temp_k(yn[..., l_hi, 0], yn[..., l_hi, 1], f.new_tensor(p_hi))
        tv_bar_o = 0.5 * (tv_lo_o + tv_hi_o)
        du_o = 0.5 * ((yn[..., idx_i, l_hi, 2] - yn[..., idx_i, l_lo, 2]) + (yn[..., idx_j, l_hi, 2] - yn[..., idx_j, l_lo, 2]))
        dv_o = 0.5 * ((yn[..., idx_i, l_hi, 3] - yn[..., idx_i, l_lo, 3]) + (yn[..., idx_j, l_hi, 3] - yn[..., idx_j, l_lo, 3]))
        dv_n_o = du_o * nx + dv_o * ny
        dv_tw_o = coeff * (tv_bar_o[..., idx_j] - tv_bar_o[..., idx_i])

        # Compare predicted vs observed thermal-wind residual (departures from balance).
        err = (((dv_n_p - dv_tw_p) - (dv_n_o - dv_tw_o)) / 10.0).clamp(-15.0, 15.0)
        huber = (torch.sqrt(err.square() + 0.16) - 0.4) * valid.float()
        total = total + huber.sum() / valid.float().sum().clamp_min(1.0)
        count += 1
    return total / max(1, count)


def surface_consistency_loss(surf_pred: Tensor) -> Tensor:
    """Soft physical constraints on surface output: Td <= T and hypot(u, v) ~= speed."""
    t = surf_pred[..., 0]
    td = surf_pred[..., 1]
    u = surf_pred[..., 2]
    v = surf_pred[..., 3]
    spd = surf_pred[..., 4]
    supersat = (F.relu(td - t) / 5.0).square().mean()
    mag_err = (torch.hypot(u, v + 1e-6) - spd) / 5.0
    wind_cons = (torch.sqrt(mag_err.square() + 0.16) - 0.4).mean()
    return supersat + 0.5 * wind_cons


def _build_local_plane_ops(coords: np.ndarray, k: int = 16, ridge: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build dense float32 smoothing and ridge-regularized gradient operators (1 / 100 km)."""
    lon = coords[:, 0].astype(np.float64)
    lat = coords[:, 1].astype(np.float64)
    lon0, lat0 = float(lon.mean()), float(lat.mean())
    x_km = (lon - lon0) * np.cos(np.radians(lat0)) * 111.2
    y_km = (lat - lat0) * 111.2
    xy = np.column_stack((x_km, y_km))
    n = len(coords)
    k_eff = min(k, n)
    tree = cKDTree(xy)
    dists, nbrs = tree.query(xy, k=k_eff)

    w_smooth = np.zeros((n, n), dtype=np.float32)
    g_x = np.zeros((n, n), dtype=np.float32)
    g_y = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        idx = nbrs[i]
        d = dists[i]
        # Scale in 100 km units for well-conditioned least squares.
        scale_km = max(float(d[-1]), 40.0)
        sigma_km = max(0.55 * scale_km, 45.0)
        wt = np.exp(-0.5 * (d / sigma_km) ** 2)
        wt /= max(wt.sum(), 1e-12)
        w_smooth[i, idx] = wt.astype(np.float32)

        dx = (xy[idx, 0] - xy[i, 0]) / 100.0
        dy = (xy[idx, 1] - xy[i, 1]) / 100.0
        A = np.column_stack((np.ones(k_eff), dx, dy))  # (k, 3)
        AW = A.T * wt[None, :]  # (3, k)
        ATA = AW @ A + np.diag([0.0, ridge, ridge])
        try:
            C = np.linalg.solve(ATA, AW)  # (3, k): rows are [val, d/dx, d/dy] in 1/100km
        except np.linalg.LinAlgError:
            C = np.zeros((3, k_eff))
        # Clamp extreme coastal weights for robustness against single bad sensors.
        g_x[i, idx] = np.clip(C[1], -1.5, 1.5).astype(np.float32)
        g_y[i, idx] = np.clip(C[2], -1.5, 1.5).astype(np.float32)

    return w_smooth, g_x, g_y, xy.astype(np.float32)


def _build_adv_neighbors(xy_km: np.ndarray, k_adv: int = 32) -> np.ndarray:
    """Nearest K_ADV station indices around each station for fast back-trajectory advection."""
    k_eff = min(k_adv, len(xy_km))
    _, nbrs = cKDTree(xy_km).query(xy_km, k=k_eff)
    return nbrs.astype(np.int64)


class PhysicsPriorAdapter(nn.Module):
    """Zero-initialized adapter injecting F00 synoptic physics + semi-Lagrangian advection."""

    def __init__(
        self,
        coords: np.ndarray,
        out_dim: int = 128,
        hidden: int = 64,
        k_grad: int = 16,
        k_adv: int = 32,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        w_sm, g_x, g_y, xy_km = _build_local_plane_ops(coords, k=k_grad, ridge=0.05)
        adv_nbrs = _build_adv_neighbors(xy_km, k_adv=k_adv)
        lat_rad = np.radians(coords[:, 1].astype(np.float32))
        f_cor = np.maximum(2.0 * OMEGA * np.sin(lat_rad), 5.0e-5).astype(np.float32)

        self.register_buffer("w_smooth", torch.from_numpy(w_sm), persistent=False)
        self.register_buffer("g_x", torch.from_numpy(g_x), persistent=False)
        self.register_buffer("g_y", torch.from_numpy(g_y), persistent=False)
        self.register_buffer("xy_km", torch.from_numpy(xy_km), persistent=False)
        self.register_buffer("adv_nbrs", torch.from_numpy(adv_nbrs), persistent=False)
        self.register_buffer("f_cor", torch.from_numpy(f_cor), persistent=False)

        in_dim = PHYS_DIM + ADV_DIM + 3
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        # Strictly zero-initialized output -> exact BuoyGraftedPlainsNet parity at step 0!
        self.out = nn.Linear(hidden, out_dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def _smooth_fill(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """NaN-safe spatial interpolation using W_smooth. x: (B, N)."""
        ok = torch.isfinite(x)
        x0 = torch.nan_to_num(x, nan=0.0)
        num = x0 @ self.w_smooth.T
        den = ok.float() @ self.w_smooth.T
        avg = num / den.clamp_min(1e-3)
        filled = torch.where(ok, x0, avg)
        # Confidence reflects whether either the station or neighbors reported.
        conf = torch.where(ok, torch.ones_like(den), den.clamp(0.0, 1.0))
        return filled, conf

    def compute_f00_physics(self, surf_hist: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute regularized F00 gradients, geostrophic/ageostrophic winds, advection & tendencies.

        Returns (f00_phys[B, N, 18], f00_filled[B, N, 5], u_steer_kmh[B, N], v_steer_kmh[B, N]).
        """
        s0 = surf_hist[:, 0]  # (B, N, NS)
        t_raw, td_raw, u_raw, v_raw, p_raw = (
            s0[..., 0], s0[..., 1], s0[..., 2], s0[..., 3], s0[..., 6]
        )
        t, ct = self._smooth_fill(t_raw)
        td, ctd = self._smooth_fill(td_raw)
        u, cu = self._smooth_fill(u_raw)
        v, cv = self._smooth_fill(v_raw)
        p, cp = self._smooth_fill(p_raw)

        # Horizontal gradients in units per 100 km
        dpx, dpy = p @ self.g_x.T, p @ self.g_y.T
        dtx, dty = t @ self.g_x.T, t @ self.g_y.T
        dtdx, dtdy = td @ self.g_x.T, td @ self.g_y.T
        dux, duy = u @ self.g_x.T, u @ self.g_y.T
        dvx, dvy = v @ self.g_x.T, v @ self.g_y.T

        # Geostrophic wind: 1 hPa / 100 km = 1e-3 Pa / m
        inv_rf = (1.0e-3 / (RHO_SURF * self.f_cor)) * MS_TO_MPH  # mph per (hPa/100km)
        ug = (-inv_rf * dpy).clamp(-60.0, 60.0)
        vg = (inv_rf * dpx).clamp(-60.0, 60.0)
        uag = (u - ug).clamp(-45.0, 45.0)
        vag = (v - vg).clamp(-45.0, 45.0)

        # Advection (deg F / h, using mph -> 100km factor ~0.01609)
        adv_scale = MPH_TO_KMH / 100.0
        adv_t = -(u * dtx + v * dty) * adv_scale
        adv_tg = -(ug * dtx + vg * dty) * adv_scale
        adv_td = -(u * dtdx + v * dtdy) * adv_scale

        div = dux + dvy
        vort = dvx - duy

        # Observation tendencies (-3h and -6h)
        def _tend(col: int, lag_idx: int) -> Tensor:
            cur = surf_hist[:, 0, :, col]
            prv = surf_hist[:, lag_idx, :, col]
            ok = torch.isfinite(cur) & torch.isfinite(prv)
            return torch.where(ok, (cur - prv).nan_to_num(0.0), torch.zeros_like(cur))

        dp3 = _tend(6, LAG_3H)
        dp6 = _tend(6, LAG_6H)
        dt3 = _tend(0, LAG_3H)
        dtd3 = _tend(1, LAG_3H)

        phys = torch.stack(
            (
                dpx / 4.0,
                dpy / 4.0,
                dtx / 8.0,
                dty / 8.0,
                dtdx / 8.0,
                dtdy / 8.0,
                ug / 25.0,
                vg / 25.0,
                uag / 15.0,
                vag / 15.0,
                adv_t / 3.0,
                adv_tg / 3.0,
                adv_td / 3.0,
                div / 8.0,
                vort / 8.0,
                dp3 / 4.0,
                dp6 / 6.0,
                dt3 / 10.0,
                dtd3 / 10.0,
            ),
            dim=-1,
        ).clamp(-5.0, 5.0)
        phys = phys.nan_to_num(0.0)
        f00_vals = torch.stack((t, td, p, u, v), dim=-1)
        f00_conf = (ct + ctd + cp + cu + cv) / 5.0
        f00_vals = f00_vals * 1.0 + 0.0 * f00_conf.unsqueeze(-1)
        u_steer = ((0.65 * u + 0.35 * ug) * MPH_TO_KMH).clamp(-90.0, 90.0)
        v_steer = ((0.65 * v + 0.35 * vg) * MPH_TO_KMH).clamp(-90.0, 90.0)
        return phys, f00_vals, u_steer, v_steer

    def compute_advected_priors(
        self,
        f00_vals: Tensor,
        f00_mask: Tensor,
        u_steer_kmh: Tensor,
        v_steer_kmh: Tensor,
        leads: Tensor,
        q: Tensor,
    ) -> Tensor:
        """Semi-Lagrangian back-trajectory advection of F00 (T, Td, P, u, v) deltas.

        Returns (B, L, N_q, 6): normalized deltas + advection confidence.
        """
        b, n_l = leads.shape
        nbrs = self.adv_nbrs.index_select(0, q)  # (N_q, K)
        n_q, k = nbrs.shape
        nbr_xy = self.xy_km[nbrs]  # (N_q, K, 2)
        q_xy = self.xy_km.index_select(0, q)  # (N_q, 2)

        # Gather neighbor F00 values (B, N_q, K, 5) and mask (B, N_q, K)
        flat = nbrs.reshape(-1)
        n_vals = f00_vals.index_select(1, flat).view(b, n_q, k, 5)
        n_ok = f00_mask.index_select(1, flat).view(b, n_q, k)
        q_vals = f00_vals.index_select(1, q)  # (B, N_q, 5)

        u_q = u_steer_kmh.index_select(1, q)  # (B, N_q)
        v_q = v_steer_kmh.index_select(1, q)  # (B, N_q)
        h = leads.float()  # (B, L)
        h_eff = h * torch.exp(-h / 36.0)  # peaks around ~13h, smooth to F60
        sigma = 110.0 + 6.5 * h  # (B, L)

        # Compute per-lead to bound peak memory cleanly on MPS and CPU.
        outs = []
        for li in range(n_l):
            he = h_eff[:, li : li + 1]  # (B, 1)
            sig = sigma[:, li : li + 1].unsqueeze(-1)  # (B, 1, 1)
            xb = q_xy[None, :, 0] - u_q * he  # (B, N_q)
            yb = q_xy[None, :, 1] - v_q * he  # (B, N_q)
            dx = nbr_xy[None, :, :, 0] - xb.unsqueeze(-1)  # (B, N_q, K)
            dy = nbr_xy[None, :, :, 1] - yb.unsqueeze(-1)
            dist2 = dx * dx + dy * dy
            wt = torch.exp(-0.5 * dist2 / (sig * sig)) * n_ok.float()
            wsum = wt.sum(dim=-1, keepdim=True)  # (B, N_q, 1)
            adv = torch.einsum("bqk,bqkc->bqc", wt, n_vals) / wsum.clamp_min(1e-4)
            conf = (wsum.squeeze(-1) / 3.0).clamp(0.0, 1.0)
            delta = adv - q_vals
            feat = torch.stack(
                (
                    delta[..., 0] / 15.0,
                    delta[..., 1] / 15.0,
                    delta[..., 2] / 8.0,
                    delta[..., 3] / 15.0,
                    delta[..., 4] / 15.0,
                    conf,
                ),
                dim=-1,
            ).clamp(-5.0, 5.0)
            feat = torch.where(conf.unsqueeze(-1) > 0.05, feat, feat.new_zeros(feat.shape))
            outs.append(feat)
        return torch.stack(outs, dim=1)  # (B, L, N_q, 6)

    def forward(self, surf_hist: Tensor, leads: Tensor, q: Tensor) -> Tensor:
        phys, f00_vals, u_steer, v_steer = self.compute_f00_physics(surf_hist)
        f00_mask = torch.isfinite(surf_hist[:, 0, :, 0]) & torch.isfinite(surf_hist[:, 0, :, 6])
        adv = self.compute_advected_priors(f00_vals, f00_mask, u_steer, v_steer, leads, q)
        p_q = phys.index_select(1, q).unsqueeze(1).expand(-1, leads.size(1), -1, -1)
        lt = leads.float().unsqueeze(-1)
        lfeat = torch.cat(
            (lt / 60.0, torch.log1p(lt.clamp_min(0.0)) / 4.0, torch.exp(-lt / 12.0)), dim=-1
        ).unsqueeze(2).expand(-1, -1, q.numel(), -1)
        x = torch.cat((p_q, adv, lfeat), dim=-1)
        return self.out(self.net(x))


class PhysicsPlainsNet(nn.Module):
    """BuoyGraftedPlainsNet augmented with zero-initialized F00 synoptic & advection priors."""

    def __init__(
        self,
        base: PlainsNet,
        coords: np.ndarray,
        radios: np.ndarray,
        buoy_dropout: float = 0.15,
        bias_free: bool = True,
    ) -> None:
        super().__init__()
        self.graft = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=buoy_dropout, bias_free=bias_free)
        self.physics = PhysicsPriorAdapter(coords, out_dim=128)

    def forward(self, data: Batch, buoy_seq: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
        b_net = self.graft.base
        code, base, aloft, profile, hubs = b_net.inputs(data, q)
        extra = b_net.upstream(code, hubs, data.leads, q) if b_net.upstream is not None else None
        if b_net.daylight is not None:
            extra = extra + b_net.daylight(data.future, q)
        evolving_air = None
        if b_net.evolution is not None:
            dynamic, evolving_air = b_net.evolution(
                hubs, data.evolution_times, data.leads, data.balloon_leads, q
            )
            extra = dynamic if extra is None else extra + dynamic

        buoy_surf, buoy_air = self.graft.adapter(hubs, buoy_seq, data.leads, data.balloon_leads, q)
        extra = buoy_surf if extra is None else extra + buoy_surf
        evolving_air = buoy_air if evolving_air is None else evolving_air + buoy_air

        phys_surf = self.physics(data.surface, data.leads, q)
        extra = extra + phys_surf

        raw = b_net.surface_head(code, data.future, data.leads, extra)
        h = data.leads.float()[:, :, None, None]
        quick = torch.exp(-h / 8)
        slow = torch.exp(-h / 42)
        growth = torch.sqrt(h / (h + 10) + 0.035)
        td = b_net.normal(data.future, q) + base[:, None, :, :2] * slow + raw[..., :2] * growth * 12
        wind = b_net.s0[2:6] + base[:, None, :, 2:6] * quick + raw[..., 2:6] * growth * 10
        p = 15 + base[:, None, :, 6:7] * slow + raw[..., 6:7] * growth * 9
        sky = raw[..., 7:8].sigmoid() * 100
        vis = raw[..., 8:9].sigmoid() * 10
        spread = growth * F.softplus(raw[..., 9:10]) * 10 + 0.35
        prob = raw[..., 10:11].sigmoid()
        amount = 0.01 + 0.075 * F.softplus(raw[..., 11:12])
        surface = torch.cat(
            (td, wind, p, sky, vis, spread, prob, amount, raw[..., 12:].sigmoid()),
            dim=-1,
        )
        ua = b_net.balloon_head(aloft, data.balloon_times, data.balloon_leads, evolving_air)
        from .observations import UPPER

        weight = torch.exp(-data.balloon_leads.float() / 30)[:, :, None, None, None]
        prediction = ua.unflatten(-1, (len(LEVELS), len(UPPER))) + profile[:, None] * weight
        return surface, b_net.a0 + b_net.ad * prediction


def save_v35_checkpoint(model: PhysicsPlainsNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V35_VERSION,
            "graft_version": GRAFT_VERSION,
            "bias_free": True,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_v35_checkpoint(
    path: Path, normals: np.ndarray, coords: np.ndarray, radios: np.ndarray, device: str | torch.device = "cpu"
) -> tuple[PhysicsPlainsNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("version") != V35_VERSION:
        raise ValueError(f"Unexpected v3.5 checkpoint version: {obj.get('version')}")
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    model = PhysicsPlainsNet(base, coords, radios, buoy_dropout=0.0, bias_free=True)
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), meta
