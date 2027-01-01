"""Supply measured ground cover and specialized precipitation fields to each run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import ground, ground_response, phase, precip, snowpack
from .observations import instant

if TYPE_CHECKING:
    from concurrent.futures import Future, ThreadPoolExecutor

    from .release import Release
    from .snow_fast import SnowFast


class QPFCompanion:
    """Optional verified QPFDistNet-v1.3c ensemble predicting calibrated hourly precip."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json
        import torch

        from .qpf_dist import load_checkpoint

        self.folder = folder
        self.info = info
        self.report = report
        cal = json.loads((folder / "calibration_v13c.json").read_text())
        self.soft_lo = float(cal["soft_lo"])
        self.soft_hi = float(cal["soft_hi"])
        self.scale_factor = float(cal["scale_factor"])
        self._torch = torch
        self.models = [load_checkpoint(folder / f"qpf-{i}.pt", "cpu")[0] for i in (1, 2)]

    def predict(self, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
        from .qpf_dist import reconstruct_amount_v2

        torch = self._torch
        out = np.empty(len(x), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(x), 32768):
                sl = slice(i, min(i + 32768, len(x)))
                xb = torch.from_numpy(np.ascontiguousarray(x[sl], dtype=np.float32))
                pb = torch.from_numpy(np.ascontiguousarray(prior[sl], dtype=np.float32))
                pa = ra = None
                for m in self.models:
                    lg, rt = m(xb, pb)
                    pe = lg.softmax(dim=-1)[:, 1:].flip(-1).cumsum(-1).flip(-1)
                    pa = pe if pa is None else pa + pe
                    ra = rt if ra is None else ra + rt
                p_exc = (pa / len(self.models)).numpy()
                c_rate = (ra / len(self.models)).numpy()
                out[sl] = reconstruct_amount_v2(
                    p_exc,
                    c_rate,
                    soft_lo=self.soft_lo,
                    soft_hi=self.soft_hi,
                    scale_factor=self.scale_factor,
                )
        return np.where(np.isfinite(out), np.clip(out, 0.0, 8.0), 0.0).astype(np.float32)


class GustCompanion:
    """Optional verified GustResNet-v2.1 lead-aware blend + tail-calibrated peak wind."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json
        import torch

        from .train_gusts_v2 import _load_member

        self.folder = folder
        self.info = info
        self.report = report
        cal = json.loads((folder / "calibration_v21.json").read_text())
        self.weights_by_band: dict[str, float] = {k: float(v) for k, v in cal["weights_by_band"].items()}
        self.tails_by_band: dict[str, list] = cal["tails_by_band"]
        self._device = torch.device("cpu")
        self.models = [_load_member(folder / f"gust-{i}.pt", self._device)[0] for i in (1, 2, 3)]

    def predict(self, x: np.ndarray, base_gusts) -> np.ndarray:
        from .calibrate_gusts_v21 import LEAD_BANDS, predict_v2a_pdf
        from .gusts import IDENTITY, PRODUCTS, fields, redistribute
        from .train_gusts_v2 import _ensemble_pdf

        leads = np.rint(x[:, 25]).astype(np.int64)
        out = np.empty((len(x), len(PRODUCTS)), dtype=np.float32)
        covered = np.zeros(len(x), dtype=bool)
        for name, lo, hi in LEAD_BANDS:
            m = (leads >= lo) & (leads <= hi)
            if not m.any():
                continue
            covered |= m
            xm = x[m]
            w = self.weights_by_band[name]
            co = np.asarray(self.tails_by_band[name], dtype=np.float32)
            if w <= 0.0:
                pdf = predict_v2a_pdf(base_gusts, xm)
            elif w >= 1.0:
                pdf = _ensemble_pdf(self.models, xm, self._device)
            else:
                p2 = _ensemble_pdf(self.models, xm, self._device)
                pa = predict_v2a_pdf(base_gusts, xm)
                pdf = w * p2 + (1.0 - w) * pa
                pdf = pdf / pdf.sum(axis=1, keepdims=True).clip(1e-20)
            if not np.array_equal(co, IDENTITY):
                pdf = redistribute(pdf, co)
            out[m] = fields(pdf)
        if not covered.all():
            out[~covered] = base_gusts.predict(x[~covered])
        if not np.isfinite(out).all():
            raise ValueError("Invalid forecast from GustCompanion")
        return out

    def maps(self, x: np.ndarray, base_gusts) -> dict[str, np.ndarray]:
        from .gusts import PRODUCTS

        values = self.predict(x, base_gusts)
        values[:, 2:] *= 100
        return {key: values[:, i] for i, key in enumerate(PRODUCTS) if key in base_gusts.info["products"]}


class SurfaceResponseCompanion:
    """Optional verified SurfaceResNet-v2 3-seed ensemble adjusting core surface fields."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import torch

        from .coverage import HORIZON
        from .surface_response import CAP
        from .train_response_v2 import _load_member

        self.folder = folder
        self.info = info
        self.report = report
        gain = np.load(folder / "gain.npy", allow_pickle=False).astype(np.float32)
        if (
            gain.shape != (HORIZON + 1, len(CAP))
            or gain[0].any()
            or not np.all((gain >= 0) & (gain <= 1))
            or not np.array_equal(gain[:, 2], gain[:, 3])
        ):
            raise ValueError("Invalid SurfaceResponseCompanion gain array")
        self.gain = gain
        self._device = torch.device("cpu")
        self.models = [_load_member(folder / f"resp-{i}.pt", self._device)[0] for i in (1, 2, 3)]

    def apply(self, h: int, base: np.ndarray, x: np.ndarray) -> np.ndarray:
        from .forecast import constrain
        from .surface_response import CAP
        from .train_response_v2 import _ensemble_delta

        if base.shape != (len(x), 18) or not np.array_equal(x[:, 25], np.broadcast_to(h, (len(x),))):
            raise ValueError("Mismatched surface forecast cases")
        gain = self.gain[h]
        if not gain.any():
            return base
        output = base.copy()
        output[:, : len(CAP)] += gain * _ensemble_delta(self.models, x, self._device)
        return constrain(output)


class CeilingCompanion:
    """Optional verified CeilingResNet-v2 3-seed ensemble predicting median ceiling."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import torch

        from .train_ceiling_v2 import _load_member

        self.folder = folder
        self.info = info
        self.report = report
        self._device = torch.device("cpu")
        self.models = [_load_member(folder / f"ceil-{i}.pt", self._device)[0] for i in (1, 2, 3)]

    def forecast(
        self, valid: int, h: int, weather: np.ndarray, elevation: np.ndarray
    ) -> np.ndarray:
        from .ceiling import CAP, features, median
        from .train_ceiling_v2 import _ensemble_probs

        result = np.empty(len(weather), np.float32)
        for j in range(0, len(weather), 32768):
            sl = slice(j, j + 32768)
            x = features(valid, h, weather[sl], elevation[sl])
            result[sl] = median(_ensemble_probs(self.models, x, self._device))
        if not np.isfinite(result).all() or np.any((result < 0) | (result > CAP)):
            raise ValueError("Invalid forecast from CeilingCompanion")
        return result


class RangesCompanion:
    """Optional verified RangesResNet-v2 3-seed ensemble predicting central 80% intervals."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import torch

        from .train_ranges_v2 import _load_member

        self.folder = folder
        self.info = info
        self.report = report
        gain = np.load(folder / "gain.npy", allow_pickle=False).astype(np.float32)
        if gain.shape != (3,) or not np.isfinite(gain).all() or np.any((gain < 0.5) | (gain > 1.5)):
            raise ValueError("Invalid RangesCompanion gain array")
        self.gain = gain
        self._torch = torch
        self._device = torch.device("cpu")
        self.models = [_load_member(folder / f"ranges-{i}.pt", self._device)[0] for i in (1, 2, 3)]

    def predict(
        self, valid: np.ndarray, lead: np.ndarray, points: np.ndarray, early: np.ndarray, base: np.ndarray
    ) -> np.ndarray:
        from .ranges import features, scale

        torch = self._torch
        result = np.empty((len(base), 2, 3), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(base), 16384):
                s = slice(i, min(i + 16384, len(base)))
                x = features(valid[s], lead[s], points[s], early[s], base[s])
                xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
                acc = np.zeros((len(x), 6), dtype=np.float64)
                for m in self.models:
                    acc += m(xt).numpy()
                mult = (acc / len(self.models)).astype(np.float32).reshape(-1, 2, 3)
                result[s] = scale(base[s], lead[s])[:, None, :] * mult * self.gain[None, None, :]
        return result

    def fields(
        self,
        valid: int,
        lead: int,
        points: np.ndarray,
        early: np.ndarray,
        base: np.ndarray,
        weather: np.ndarray,
        products: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        from .coverage import HORIZON
        from .ranges import FIELDS, limits

        if not 1 <= lead <= HORIZON:
            raise ValueError("Ranges require a forecast lead")
        d = self.predict(np.full(len(base), valid), np.full(len(base), lead), points, early, base)
        bounds = limits(weather, d)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("Invalid forecast from RangesCompanion")
        return {
            f"{name}_p{quantile}": bounds[:, qi, j]
            for j, name in enumerate(FIELDS)
            for qi, quantile in enumerate((10, 90))
            if products is None or f"{name}_p{quantile}" in products
        }


def blend_core_series(
    base_series: np.ndarray, v3_series: np.ndarray, lead_weights: np.ndarray
) -> np.ndarray:
    """Exact Forecaster-equivalent blend preserving F00 analysis identically."""
    from .forecast import constrain

    fa = base_series.astype(np.float32, copy=True)
    fb = v3_series.astype(np.float32, copy=True)
    for f in (fa, fb):
        f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
        f[..., 11] *= f[..., 10]
    w = np.asarray(lead_weights, dtype=np.float32)[None, :, None, None]
    out = (1.0 - w) * fa + w * fb
    out[..., 9] = np.sqrt(np.maximum(0.0, out[..., 9] - out[..., 0] ** 2))
    out[..., 11] /= np.maximum(1.0e-9, out[..., 10])
    out = constrain(out)
    # Preserve F00 analysis from base_series untouched.
    out[:, 0] = base_series[:, 0]
    return out


class CoreEnsembleCompanion:
    """Optional verified 6- or 9-member core ensemble adding bias-free 11yr v3 members."""

    BANDS = (
        ("1-3", 1, 3),
        ("4-12", 4, 12),
        ("13-24", 13, 24),
        ("25-36", 25, 36),
        ("37-48", 37, 48),
        ("49-60", 49, 60),
    )

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json
        import torch

        from .archive import catalog
        from .physics_priors import V35_VERSION, load_v35_checkpoint
        from .plains_v5 import V5_VERSION, load_v5_checkpoint
        from .records import FORECAST_HOURS, coordinates, target_ids
        from .train_plains_v32 import load_v32_checkpoint

        self.folder = folder
        self.info = info
        self.report = report
        blend_cfg = json.loads((folder / "blend.json").read_text())
        w_map = {k: float(v) for k, v in blend_cfg["weights_by_band"].items()}
        self.weights_by_band = w_map
        self.anchor_weight = float(blend_cfg.get("anchor_weight", sum(w_map.values()) / len(w_map)))
        lw = np.zeros(len(FORECAST_HOURS), dtype=np.float32)
        for name, lo, hi in self.BANDS:
            m = (FORECAST_HOURS >= lo) & (FORECAST_HOURS <= hi)
            lw[m] = w_map[name]
        lw[0] = 0.0
        self.lead_weights = lw

        sites = catalog()
        coords = coordinates(sites["surface"])
        radios = coordinates(sites["balloons"])
        q_ids = target_ids(sites["surface"])
        normals = np.load(folder / "normals.npy", allow_pickle=False)
        self.coords = coords
        self.radios = radios
        self.q_ids_np = q_ids
        self.q = torch.from_numpy(q_ids)
        self._torch = torch
        self.has_v5 = info["kind"] in ("core9_v5", "core12_v5", "core15_v6", "core18_v7", "core21_v8", "core24_v9")
        self.has_v6 = info["kind"] in ("core15_v6", "core18_v7", "core21_v8", "core24_v9")
        self.has_v7 = info["kind"] in ("core18_v7", "core21_v8", "core24_v9")
        self.has_v8 = info["kind"] in ("core21_v8", "core24_v9")
        self.has_v9 = info["kind"] == "core24_v9"
        self.as_coords = None
        self.ar_coords = None
        self.nqg = None
        self.analyzer_v2 = None
        self.s_cfg_q = None
        self.r_cfg = None
        self.na_core = None
        self.na_analyzer = None
        self.na_s_cfg_q = None
        self.na_r_cfg = None
        self.na2_core = None
        self.na2_grid = None
        self.na3_grid = None
        self.na2_analyzer = None
        self.na2_s_cfg_q = None
        self.na2_r_cfg = None
        self.na3_core = None
        self.na3_meta = None
        self.na3_analyzer = None
        self.na3_s_cfg_q = None
        self.na3_r_cfg = None
        self.nest_core = None
        self.nest_meta = None
        self.nest_analyzer = None
        self.nest_s_cfg_q = None
        self.nest_r_cfg = None
        self.nest_s_in_mask = None
        self.nest_r_in_mask = None
        self.last_na2_phys = None
        self.last_na3_phys = None
        self.last_na3_knot_leads = None
        self.last_na3_refl_driver = None
        self.last_f00_refl_u8 = None
        mslp_normals = alt_a = alt_b = None
        if self.has_v5:
            from . import arctic, buoys
            from .mslp_specialist import load_nqg_core
            from .neural_qg import NeuralQGAnalyzer

            mslp_normals = np.load(folder / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
            with np.load(folder / "alt_cal.npz", allow_pickle=False) as z:
                alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)
            a_meta = arctic.load_stations()
            self.as_coords = np.array(
                [[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32
            )
            self.ar_coords = np.array(
                [[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32
            )
            b_ll = np.array([[lon, lat] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
            self.nqg, _ = load_nqg_core(folder / "nqg_v2.pt", device="cpu")
            self.analyzer_v2 = NeuralQGAnalyzer(
                np.concatenate((coords[:, :2], self.as_coords[:, :2]), axis=0),
                np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                buoy_lonlat=b_ll,
                grid=self.nqg.grid,
            )
            self.s_cfg_q = {k: torch.from_numpy(v) for k, v in self.analyzer_v2.make_extra_sample(coords[q_ids, :2]).items()}
            self.r_cfg = {k: torch.from_numpy(v) for k, v in self.analyzer_v2.make_extra_sample(radios[:, :2]).items()}
            if self.has_v6:
                from .archive import ROOT
                from .neural_atmos import NeuralAtmosAnalyzer
                from .plains_v6 import load_neural_atmos_core

                self.na_core, _ = load_neural_atmos_core(folder / "neural_atmos_v1.pt", device="cpu")
                topo_p = ROOT / "topography.tif"
                self.na_analyzer = NeuralAtmosAnalyzer(
                    np.concatenate((coords[q_ids, :2], self.as_coords[:, :2]), axis=0),
                    np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                    buoy_lonlat=b_ll,
                    grid=self.na_core.grid,
                    topo_path=topo_p if topo_p.is_file() else None,
                )
                self.na_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.na_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                self.na_r_cfg = {k: torch.from_numpy(v) for k, v in self.na_analyzer.make_extra_sample(radios[:, :2]).items()}
            if self.has_v7:
                from .archive import ROOT
                from .neural_atmos_v2 import NeuralAtmosV2Analyzer
                from .plains_v7 import load_neural_atmos_v2_core

                self.na2_core, _ = load_neural_atmos_v2_core(folder / "neural_atmos_v2.pt", device="cpu")
                self.na2_grid = self.na2_core.grid
                topo_p = ROOT / "topography.tif"
                self.na2_analyzer = NeuralAtmosV2Analyzer(
                    np.concatenate((coords[q_ids, :2], self.as_coords[:, :2]), axis=0),
                    np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                    buoy_lonlat=b_ll,
                    grid=self.na2_core.grid,
                    topo_path=topo_p if topo_p.is_file() else None,
                )
                self.na2_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.na2_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                self.na2_r_cfg = {k: torch.from_numpy(v) for k, v in self.na2_analyzer.make_extra_sample(radios[:, :2]).items()}
            if self.has_v8:
                from . import atlantic_buoys
                from .archive import ROOT
                from .neural_atmos_v2 import NeuralAtmosV2Analyzer
                from .plains_v8 import load_neural_atmos_v3_core

                self.na3_core, self.na3_meta = load_neural_atmos_v3_core(folder / "neural_atmos_v3.pt", device="cpu")
                self.na3_grid = self.na3_core.grid
                b_ll_atl = np.array([[lon, lat] for lat, lon in atlantic_buoys.STATIONS.values()], dtype=np.float32)
                b_ll_38 = np.concatenate((b_ll, b_ll_atl), axis=0)
                topo_p = ROOT / "topography.tif"
                self.na3_analyzer = NeuralAtmosV2Analyzer(
                    np.concatenate((coords[q_ids, :2], self.as_coords[:, :2]), axis=0),
                    np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                    buoy_lonlat=b_ll_38,
                    grid=self.na3_core.grid,
                    topo_path=topo_p if topo_p.is_file() else None,
                )
                self.na3_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.na3_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                self.na3_r_cfg = {k: torch.from_numpy(v) for k, v in self.na3_analyzer.make_extra_sample(radios[:, :2]).items()}
                if self.has_v9:
                    from .neural_atmos_nest import NeuralAtmosNestAnalyzer
                    from .plains_v9 import load_neural_atmos_nest_core

                    self.nest_core, self.nest_meta = load_neural_atmos_nest_core(
                        folder / "neural_atmos_v4_nest.pt", device="cpu", outer_grid=self.na3_core.grid
                    )
                    self.nest_analyzer = NeuralAtmosNestAnalyzer(
                        coords[q_ids, :2],
                        buoy_lonlat=b_ll_38,
                        grid=self.nest_core.grid,
                        outer_grid=self.na3_core.grid,
                        topo_path=topo_p if topo_p.is_file() else None,
                    )
                    self.nest_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.nest_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                    self.nest_r_cfg = {k: torch.from_numpy(v) for k, v in self.nest_analyzer.make_extra_sample(radios[:, :2]).items()}
                    self.nest_s_in_mask = self.nest_analyzer.interior_mask(coords[q_ids, :2])
                    self.nest_r_in_mask = self.nest_analyzer.interior_mask(radios[:, :2])

        def _load_core_member(path: Path):
            ver = torch.load(path, map_location="cpu", weights_only=True).get("version")
            if self.has_v9:
                from .plains_v9 import V9_VERSION, load_v9_checkpoint

                if ver == V9_VERSION:
                    return load_v9_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v9"
            if self.has_v8:
                from .plains_v8 import V8_VERSION, load_v8_checkpoint

                if ver == V8_VERSION:
                    return load_v8_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v8"
            if self.has_v7:
                from .plains_v7 import V7_VERSION, load_v7_checkpoint

                if ver == V7_VERSION:
                    return load_v7_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v7"
            if self.has_v6:
                from .plains_v6 import V6_VERSION, load_v6_checkpoint

                if ver == V6_VERSION:
                    return load_v6_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v6"
            if ver == V5_VERSION:
                return load_v5_checkpoint(
                    path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                    self.as_coords, self.ar_coords, "cpu",
                )[0], "v5"
            if ver == V35_VERSION:
                return load_v35_checkpoint(path, normals, coords, radios, "cpu")[0], "std"
            return load_v32_checkpoint(path, normals, coords, radios, "cpu")[0], "std"

        n_extra = (
            21 if info["kind"] == "core24_v9"
            else (18 if info["kind"] == "core21_v8"
            else (15 if info["kind"] == "core18_v7"
            else (12 if info["kind"] == "core15_v6"
            else (9 if info["kind"] == "core12_v5"
            else (6 if info["kind"] in ("core9", "core9_v5") else 3)))))
        )
        loaded = [_load_core_member(folder / f"member-{k}.pt") for k in range(1, n_extra + 1)]
        self.models = [m for m, _ in loaded]
        self.member_kind = [flag for _, flag in loaded]

    def blend(
        self,
        window,
        base_series: np.ndarray,
        anchors: np.ndarray,
        now: int,
        *,
        refresh: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        from . import buoys
        from .network import batch
        from .records import FORECAST_HOURS
        from .synoptic_net import extract_buoy_windows
        from .train_buoy_graft import _combine_ensemble

        torch = self._torch
        n_live_buoys = 0
        self.last_raw_buoys: np.ndarray | None = None
        if refresh:
            try:
                raw_b, live_meta = buoys.recent(now)
                self.last_raw_buoys = raw_b
                b_win = extract_buoy_windows(raw_b, now - buoys.SPAN, np.array([now]))
                n_live_buoys = len(live_meta)
            except Exception:
                b_win = np.full((len(window.hours), len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), np.nan, np.float32)
        else:
            b_win = np.full((len(window.hours), len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), np.nan, np.float32)

        sk_t = rk_t = as_t = ar_t = None
        arctic_info = {}
        if self.has_v5:
            from . import arctic
            from .mslp_specialist import build_arctic_features
            from .neural_qg import sample_sites
            from .observations import LEVELS
            from .plains_v5 import KNOT_LEADS_V5

            if refresh:
                try:
                    a_surf, a_raob, arctic_info = arctic.recent(now)
                except Exception as exc:
                    import logging

                    logging.getLogger(__name__).warning("CoreEnsemble Arctic live fetch failed: %s", exc)
                    a_surf = np.full((arctic.SPAN, len(self.as_coords), len(arctic.SURF_CHANNELS)), np.nan, np.float32)
                    a_raob = np.full((3, len(self.ar_coords), len(arctic.RAOB_LEVELS), len(arctic.RAOB_CHANNELS)), np.nan, np.float32)
                    arctic_info = {"surface_sites": len(self.as_coords), "surface_live": 0, "raob_sites": len(self.ar_coords), "raob_live": 0}
            else:
                a_surf = np.full((arctic.SPAN, len(self.as_coords), len(arctic.SURF_CHANNELS)), np.nan, np.float32)
                a_raob = np.full((3, len(self.ar_coords), len(arctic.RAOB_LEVELS), len(arctic.RAOB_CHANNELS)), np.nan, np.float32)
                arctic_info = {"surface_sites": len(self.as_coords), "surface_live": 0, "raob_sites": len(self.ar_coords), "raob_live": 0}
            issues = np.asarray(window.hours, dtype=np.int64)
            _m = lambda m, a: np.where(np.isfinite(m), m, a).astype(np.float32)
            _cat = lambda c, a: np.concatenate((c.astype(np.float32), a.astype(np.float32)), axis=1)
            def _as_lag(lag_h: int) -> np.ndarray:
                row = a_surf[-1 - lag_h]
                return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
            a0, a3, a6, a12, a24 = _as_lag(0), _as_lag(3), _as_lag(6), _as_lag(12), _as_lag(24)
            ar0 = np.broadcast_to(a_raob[0][None], (len(issues), *a_raob[0].shape)).copy()
            ar1 = np.broadcast_to(a_raob[1][None], (len(issues), *a_raob[1].shape)).copy()
            as_np, ar_np = build_arctic_features(np.stack((a0, a6, a12, a24), axis=1), np.stack((ar0, ar1), axis=1))
            as_t, ar_t = torch.from_numpy(as_np), torch.from_numpy(ar_np)

            s0_h = window.surface[:, 0].astype(np.float32)
            sm3 = window.surface[:, 2].astype(np.float32)
            sm6 = window.surface[:, 3].astype(np.float32)
            i500, i850 = LEVELS.index(500), LEVELS.index(850)
            u0, um1 = window.upper[:, 0].astype(np.float32), window.upper[:, 1].astype(np.float32)
            def _raw_b_lag(lag_h: int) -> np.ndarray:
                if self.last_raw_buoys is not None and len(self.last_raw_buoys) > lag_h:
                    row = self.last_raw_buoys[-1 - lag_h].astype(np.float32)
                    return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
                return np.full((len(issues), buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)
            b0, bm3, bm6 = _raw_b_lag(0), _raw_b_lag(3), _raw_b_lag(6)
            s0_g, ctx_g = self.analyzer_v2.build_inputs(
                _cat(_m(s0_h[:, :, 6] + 1000.0, s0_h[:, :, 7] + 1000.0), _m(a0[:, :, 0], a0[:, :, 1])),
                _cat(_m(sm3[:, :, 6] + 1000.0, sm3[:, :, 7] + 1000.0), _m(a3[:, :, 0], a3[:, :, 1])),
                _cat(_m(sm6[:, :, 6] + 1000.0, sm6[:, :, 7] + 1000.0), _m(a6[:, :, 0], a6[:, :, 1])),
                _cat(s0_h[:, :, 0], a0[:, :, 2]), _cat(sm3[:, :, 0], a3[:, :, 2]), _cat(s0_h[:, :, 1], a0[:, :, 3]),
                _cat(u0[:, :, i500, 4], ar0[:, :, 0, 0]), _cat(um1[:, :, i500, 4], ar1[:, :, 0, 0]),
                _cat(u0[:, :, i850, 4], ar0[:, :, 1, 0]), _cat(um1[:, :, i850, 4], ar1[:, :, 1, 0]),
                _cat(u0[:, :, i500, 2], ar0[:, :, 0, 1]), _cat(u0[:, :, i500, 3], ar0[:, :, 0, 2]),
                buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
                buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
            )
            with torch.inference_mode():
                traj = self.nqg(torch.from_numpy(s0_g), torch.from_numpy(ctx_g), torch.from_numpy(issues), KNOT_LEADS_V5)
                sk_t = sample_sites(traj, self.s_cfg_q).permute(0, 1, 3, 2).contiguous()
                rk_t = sample_sites(traj, self.r_cfg).permute(0, 1, 3, 2).contiguous()
            na_sk_t = na_rk_t = None
            na2_sk_t = na2_rk_t = None
            na3_sk_t = na3_rk_t = None
            goes_info: dict = {}
            atl_info: dict = {}
            refl_info: dict = {}
            atms_info: dict = {}
            if self.has_v6:
                from .plains_v6 import KNOT_LEADS_V6, build_na_inputs_from_arrays, rollout_na_knots

                sm1 = window.surface[:, 1].astype(np.float32)
                sm2_nan = np.full_like(sm1[:, self.q_ids_np], np.nan, dtype=np.float32)
                na_s0, na_ctx = build_na_inputs_from_arrays(
                    self.na_analyzer,
                    s0=s0_h[:, self.q_ids_np],
                    sm1=sm1[:, self.q_ids_np],
                    sm2=sm2_nan,
                    sm3=sm3[:, self.q_ids_np],
                    sm6=sm6[:, self.q_ids_np],
                    u0=u0, um1=um1,
                    a0=a0, a3=a3, a6=a6,
                    ar0=ar0, ar1=ar1,
                    b0=b0, bm3=bm3, bm6=bm6,
                    device="cpu",
                )
                with torch.inference_mode():
                    na_sk_t, na_rk_t = rollout_na_knots(
                        self.na_core, self.na_s_cfg_q, self.na_r_cfg,
                        na_s0, na_ctx, torch.from_numpy(issues), KNOT_LEADS_V6,
                    )
            if self.has_v7:
                import time

                from .observations import instant
                from .plains_v7 import KNOT_LEADS_V7, build_na_v2_inputs_from_arrays, rollout_na_v2_knots

                goes_u8_batch = None
                if refresh:
                    try:
                        from .goes_v2_live import fetch_live_goes_u8

                        t_g = time.monotonic()
                        g_u8 = fetch_live_goes_u8(instant(now))
                        dt_g = time.monotonic() - t_g
                        has_goes = bool((g_u8[4] != 0).any())
                        cov_pct = round(100.0 * float((g_u8[4] != 0).mean()), 1)
                        if has_goes:
                            goes_u8_batch = np.broadcast_to(g_u8[None], (len(issues), *g_u8.shape)).copy()
                        goes_info = {"live": has_goes, "cov_pct": cov_pct, "elapsed_s": round(dt_g, 2)}
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble live GOES fetch failed (continuing obs-only): %s", exc)
                        goes_info = {"live": False, "error": str(exc)}
                else:
                    goes_info = {"live": False, "skipped": "refresh=False"}
                na2_s0, na2_ctx = build_na_v2_inputs_from_arrays(
                    self.na2_analyzer,
                    s0=s0_h[:, self.q_ids_np],
                    sm1=sm1[:, self.q_ids_np],
                    sm2=sm2_nan,
                    sm3=sm3[:, self.q_ids_np],
                    sm6=sm6[:, self.q_ids_np],
                    u0=u0, um1=um1,
                    a0=a0, a3=a3, a6=a6,
                    ar0=ar0, ar1=ar1,
                    b0=b0, bm3=bm3, bm6=bm6,
                    goes_u8=goes_u8_batch,
                    device="cpu",
                )
                with torch.inference_mode():
                    na2_sk_t, na2_rk_t, na2_phys = rollout_na_v2_knots(
                        self.na2_core, self.na2_s_cfg_q, self.na2_r_cfg,
                        na2_s0, na2_ctx, torch.from_numpy(issues), KNOT_LEADS_V7,
                        return_phys=True,
                    )
                self.last_na2_phys = na2_phys
            if self.has_v8:
                from . import atlantic_buoys
                from .plains_v8 import KNOT_LEADS_V8, build_na_v3_inputs_from_arrays, rollout_na_v3_knots

                raw_atl = None
                refl_u8_batch = None
                atms_u8_batch = None
                if refresh:
                    try:
                        raw_atl, atl_meta = atlantic_buoys.recent(now)
                        atl_info = {"live": True, "buoys_live": len(atl_meta), "stations": atlantic_buoys.SITES}
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble Atlantic buoy fetch failed: %s", exc)
                        atl_info = {"live": False, "error": str(exc)}
                    try:
                        from .f00_refl_v2_live import fetch_live_f00_refl_u8

                        r_u8, r_meta = fetch_live_f00_refl_u8(instant(now), timeout_s=10.0)
                        if r_u8 is not None:
                            refl_u8_batch = np.broadcast_to(r_u8[None], (len(issues), *r_u8.shape)).copy()
                        refl_info = r_meta
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble live F00 NEXRAD fetch failed: %s", exc)
                        refl_info = {"live": False, "error": str(exc)}
                    try:
                        from .atms_v2_live import fetch_live_atms_u8

                        a_u8, a_meta = fetch_live_atms_u8(instant(now), timeout_s=18.0)
                        if a_u8 is not None:
                            atms_u8_batch = np.broadcast_to(a_u8[None], (len(issues), *a_u8.shape)).copy()
                        atms_info = a_meta
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble live ATMS fetch failed: %s", exc)
                        atms_info = {"live": False, "error": str(exc)}
                else:
                    atl_info = {"live": False, "skipped": "refresh=False"}
                    refl_info = {"live": False, "skipped": "refresh=False"}
                    atms_info = {"live": False, "skipped": "refresh=False"}

                def _raw_atl_lag(lag_h: int) -> np.ndarray:
                    if raw_atl is not None and len(raw_atl) > lag_h:
                        row = raw_atl[-1 - lag_h].astype(np.float32)
                        return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
                    return np.full((len(issues), atlantic_buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)

                b0_38 = np.concatenate((b0, _raw_atl_lag(0)), axis=1)
                bm3_38 = np.concatenate((bm3, _raw_atl_lag(3)), axis=1)
                bm6_38 = np.concatenate((bm6, _raw_atl_lag(6)), axis=1)
                na3_s0, na3_ctx = build_na_v3_inputs_from_arrays(
                    self.na3_analyzer,
                    s0=s0_h[:, self.q_ids_np],
                    sm1=sm1[:, self.q_ids_np],
                    sm2=sm2_nan,
                    sm3=sm3[:, self.q_ids_np],
                    sm6=sm6[:, self.q_ids_np],
                    u0=u0, um1=um1,
                    a0=a0, a3=a3, a6=a6,
                    ar0=ar0, ar1=ar1,
                    b0=b0_38, bm3=bm3_38, bm6=bm6_38,
                    goes_u8=goes_u8_batch,
                    refl_u8=refl_u8_batch,
                    atms_u8=atms_u8_batch,
                    device="cpu",
                )
                from .refl_gen_v3 import KNOT_LEADS_PHYS_V3

                na4_sk_t = None
                na4_rk_t = None
                if self.has_v9:
                    from .neural_atmos import sample_sites
                    from .plains_v6 import _buoy_uv_ms, _merge_p, _precip_3h_log
                    from .plains_v7 import MPH_TO_MS
                    from .plains_v9 import KNOT_LEADS_V9
                    from .refl_flow_v4 import ADVECT_LEADS_V4, extract_synoptic_refl_driver
                    from .refl_gen_v2 import extract_atmos_v2_physics

                    short_1h = int(self.na3_meta.get("short_1h_until", 18))
                    ih_t = torch.from_numpy(issues)
                    s0_q = s0_h[:, self.q_ids_np]
                    sm1_q = sm1[:, self.q_ids_np]
                    sm3_q = sm3[:, self.q_ids_np]
                    sm6_q = sm6[:, self.q_ids_np]
                    p0_m = _merge_p(s0_q[..., 6] + 1000.0, s0_q[..., 7] + 1000.0)
                    pm3_m = _merge_p(sm3_q[..., 6] + 1000.0, sm3_q[..., 7] + 1000.0)
                    pm6_m = _merge_p(sm6_q[..., 6] + 1000.0, sm6_q[..., 7] + 1000.0)
                    wet0_m = _precip_3h_log(s0_q[..., 8], sm1_q[..., 8], sm2_nan[..., 8])
                    bu0_m, bv0_m = _buoy_uv_ms(b0_38)
                    with torch.inference_mode():
                        # Run NeuralAtmos-v3 ONCE for v8, v9, QPF-NA3-v2, Gust-NA3-v3, NeuralAtmos-v4-Nest, and ReflFlow-v4
                        outer_traj, outer_aux = self.na3_core(
                            na3_s0, na3_ctx, ih_t, KNOT_LEADS_PHYS_V3,
                            short_1h_until=short_1h, return_aux=True,
                        )
                        k23 = [KNOT_LEADS_PHYS_V3.index(h) for h in KNOT_LEADS_V8]
                        k_v4 = [KNOT_LEADS_PHYS_V3.index(h) for h in ADVECT_LEADS_V4]
                        self.last_na3_refl_driver = extract_synoptic_refl_driver(
                            self.na3_core, outer_traj[:, k_v4], na3_ctx,
                            outer_aux["wet_logit"][:, k_v4], outer_aux["sat700_logit"][:, k_v4],
                        )[0].cpu().numpy().astype(np.float16)
                        self.last_f00_refl_u8 = refl_u8_batch
                        full_35 = torch.cat((outer_traj, outer_aux["wet_logit"], outer_aux["sat700_logit"]), dim=2)
                        full_23 = full_35[:, k23]
                        na3_sk_t = sample_sites(full_23, self.na3_s_cfg_q).permute(0, 1, 3, 2).contiguous()
                        na3_rk_t = sample_sites(full_23, self.na3_r_cfg).permute(0, 1, 3, 2).contiguous()
                        na3_phys = np.stack(
                            [
                                extract_atmos_v2_physics(
                                    self.na3_core, outer_traj[:, ki], na3_ctx,
                                    outer_aux["wet_logit"][:, ki], outer_aux["sat700_logit"][:, ki],
                                )[0].cpu().numpy().astype(np.float16)
                                for ki in range(len(KNOT_LEADS_PHYS_V3))
                            ],
                            axis=0,
                        )

                        def _tf(arr: np.ndarray):
                            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

                        d0_n, ctx_n = self.nest_analyzer.build_nest_inputs_torch(
                            outer_state0=na3_s0, outer_ctx=na3_ctx,
                            surf_mslp=_tf(p0_m), surf_mslp_m3=_tf(pm3_m), surf_mslp_m6=_tf(pm6_m),
                            surf_t_f=_tf(s0_q[..., 0]), surf_t_m3_f=_tf(sm3_q[..., 0]), surf_td_f=_tf(s0_q[..., 1]),
                            surf_u_ms=_tf(s0_q[..., 2] * MPH_TO_MS), surf_v_ms=_tf(s0_q[..., 3] * MPH_TO_MS),
                            surf_wet3h=_tf(wet0_m),
                            buoy_mslp=_tf(b0_38[..., 0]), buoy_mslp_m3=_tf(bm3_38[..., 0]), buoy_mslp_m6=_tf(bm6_38[..., 0]),
                            buoy_t_c=_tf(b0_38[..., 1]), buoy_td_c=_tf(b0_38[..., 2]),
                            buoy_u_ms=_tf(bu0_m), buoy_v_ms=_tf(bv0_m),
                        )
                        _, nest_aux = self.nest_core(
                            d0_n, outer_traj, KNOT_LEADS_PHYS_V3, ctx_n, ih_t, KNOT_LEADS_V9,
                            short_1h_until=short_1h, return_aux=True,
                        )
                        owet_k = outer_aux["wet_logit"][:, k23]
                        bsz_n, k_n = owet_k.shape[:2]
                        owet_proj = self.nest_core._project_outer(
                            owet_k.reshape(bsz_n * k_n, 1, outer_traj.shape[-2], outer_traj.shape[-1])
                        ).reshape(bsz_n, k_n, 1, ctx_n.shape[-2], ctx_n.shape[-1])
                        dwet = nest_aux["wet_logit"] - owet_proj
                        delta_17 = torch.cat((nest_aux["delta"], dwet), dim=2)
                        sk_n = sample_sites(delta_17, self.nest_s_cfg_q).permute(0, 1, 3, 2).contiguous()
                        rk_n = sample_sites(delta_17, self.nest_r_cfg).permute(0, 1, 3, 2).contiguous()
                        sm_t = torch.as_tensor(self.nest_s_in_mask, dtype=sk_n.dtype).view(1, 1, -1, 1)
                        rm_t = torch.as_tensor(self.nest_r_in_mask, dtype=rk_n.dtype).view(1, 1, -1, 1)
                        na4_sk_t = torch.cat((na3_sk_t, sk_n * sm_t), dim=-1)
                        na4_rk_t = torch.cat((na3_rk_t, rk_n * rm_t), dim=-1)
                else:
                    with torch.inference_mode():
                        na3_sk_35, na3_rk_35, na3_phys = rollout_na_v3_knots(
                            self.na3_core, self.na3_s_cfg_q, self.na3_r_cfg,
                            na3_s0, na3_ctx, torch.from_numpy(issues), KNOT_LEADS_PHYS_V3,
                            short_1h_until=int(self.na3_meta.get("short_1h_until", 18)),
                            return_phys=True,
                        )
                    k23 = [KNOT_LEADS_PHYS_V3.index(h) for h in KNOT_LEADS_V8]
                    na3_sk_t = na3_sk_35[:, k23].contiguous()
                    na3_rk_t = na3_rk_35[:, k23].contiguous()
                self.last_na3_phys = na3_phys
                self.last_na3_knot_leads = KNOT_LEADS_PHYS_V3

        bat = batch(window, FORECAST_HOURS)
        b_t = torch.from_numpy(b_win.astype(np.float32))
        with torch.inference_mode():
            f_preds, a_preds = [], []
            for m, mkind in zip(self.models, self.member_kind):
                if mkind == "v9":
                    sf, af = m(bat, b_t, self.q, na4_sk_t, na4_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v8":
                    sf, af = m(bat, b_t, self.q, na3_sk_t, na3_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v7":
                    sf, af = m(bat, b_t, self.q, na2_sk_t, na2_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v6":
                    sf, af = m(bat, b_t, self.q, na_sk_t, na_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v5":
                    sf, af = m(bat, b_t, self.q, sk_t, rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                else:
                    sf, af = m(bat, b_t, self.q)
                f_preds.append(sf.numpy())
                a_preds.append(af.numpy())
        v3_surface = _combine_ensemble(f_preds)
        v3_anchors = np.mean(a_preds, axis=0).astype(np.float32)
        blended_base = blend_core_series(base_series, v3_surface, self.lead_weights)
        w_a = np.float32(self.anchor_weight)
        blended_anchors = ((1.0 - w_a) * anchors + w_a * v3_anchors).astype(np.float32)
        if not np.isfinite(blended_base).all() or not np.isfinite(blended_anchors).all():
            raise ValueError("Non-finite output from CoreEnsembleCompanion")
        meta = {
            "version": self.info["version"],
            "kind": self.info["kind"],
            "members": len(self.models),
            "buoys_live": n_live_buoys,
            "arctic": arctic_info,
            "goes": goes_info if self.has_v7 else None,
            "atlantic_buoys": atl_info if self.has_v8 else None,
            "f00_refl": refl_info if self.has_v8 else None,
            "atms": atms_info if self.has_v8 else None,
            "weights_by_band": self.weights_by_band,
        }
        return blended_base, blended_anchors, meta


class QPFFastCompanion:
    """Zero-PyTorch pure-NumPy distilled QPFDistNet-v1.3c (~42x faster than PyTorch fp32)."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json

        from .distill_qpf_fast import QPFStudentNumPy

        self.folder = folder
        self.info = info
        self.report = report
        cal = json.loads((folder / "calibration_fast_v1.json").read_text())
        self.soft_lo = float(cal["soft_lo"])
        self.soft_hi = float(cal["soft_hi"])
        self.scale_factor = float(cal["scale_factor"])
        self.student = QPFStudentNumPy.load(folder / "qpf_student.npz")

    def predict(self, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
        return self.student.predict(
            x, prior, soft_lo=self.soft_lo, soft_hi=self.soft_hi, scale_factor=self.scale_factor
        )

    def distribution(self, x: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute public QPF and three inputs for the wet-day fit in one network pass."""
        from .qpf_dist import reconstruct_amount_v2

        dist, depth = self.student.predict_dist(x, prior)
        original = reconstruct_amount_v2(dist, depth, self.soft_lo, self.soft_hi, self.scale_factor)
        rate = np.where(np.isfinite(original), np.clip(original, 0.0, 8.0), 0.0).astype(np.float32)
        lower = reconstruct_amount_v2(dist, depth, 0.0, 0.0, 1.0)
        return rate, np.column_stack((dist[:, 3], dist[:, 6], lower))


class QPFNA3FastCompanion:
    """Zero-PyTorch pure-NumPy distilled QPFDistNet-v2 fed by `NeuralAtmos-v3` 3D physics."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json

        from .qpf_na3 import NA3_PHYS_DIM, QPFNA3StudentNumPy

        self.folder = folder
        self.info = info
        self.report = report
        self.phys_dim = NA3_PHYS_DIM
        cal = json.loads((folder / "calibration_na3_v2.json").read_text())
        self.soft_lo = float(cal["soft_lo"])
        self.soft_hi = float(cal["soft_hi"])
        self.scale_factor = float(cal["scale_factor"])
        self.student = QPFNA3StudentNumPy.load(folder / "qpf_na3_student.npz")

    def _concat_phys(self, x: np.ndarray, phys: np.ndarray | None) -> np.ndarray:
        xf = np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        if phys is None:
            xp = np.zeros((len(xf), self.phys_dim), dtype=np.float32)
        else:
            xp = np.nan_to_num(phys.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        return np.concatenate((xf, xp), axis=1)

    def predict(self, x: np.ndarray, prior: np.ndarray, phys: np.ndarray | None = None) -> np.ndarray:
        xp = np.zeros((len(x), self.phys_dim), dtype=np.float32) if phys is None else phys
        return self.student.predict(
            x, prior, soft_lo=self.soft_lo, soft_hi=self.soft_hi, scale_factor=self.scale_factor, phys=xp,
        )

    def distribution(
        self, x: np.ndarray, prior: np.ndarray, phys: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute public QPF and three inputs for the wet-day fit in one NumPy pass."""
        from .qpf_dist import reconstruct_amount_v2

        xp = np.zeros((len(x), self.phys_dim), dtype=np.float32) if phys is None else phys
        dist, depth = self.student.predict_dist(x, prior, phys=xp)
        original = reconstruct_amount_v2(dist, depth, self.soft_lo, self.soft_hi, self.scale_factor)
        rate = np.where(np.isfinite(original), np.clip(original, 0.0, 8.0), 0.0).astype(np.float32)
        lower = reconstruct_amount_v2(dist, depth, 0.0, 0.0, 1.0)
        return rate, np.column_stack((dist[:, 3], dist[:, 6], lower))


class GustNA3FastCompanion:
    """Zero-PyTorch pure-NumPy distilled GustResNet-v3 fed by `NeuralAtmos-v3` 3D physics."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json

        from .distill_specialists_fast import FastMLPNumPy
        from .train_gusts_na3 import NA3_PHYS_DIM

        self.folder = folder
        self.info = info
        self.report = report
        self.phys_dim = NA3_PHYS_DIM
        cal = json.loads((folder / "calibration_na3_v3.json").read_text())
        self.tails_by_band: dict[str, list] = cal["tails_by_band"]
        self.student = FastMLPNumPy.load(folder / "gust_na3_student.npz")

    def predict(self, x: np.ndarray, base_gusts=None, phys: np.ndarray | None = None) -> np.ndarray:
        from .calibrate_gusts_v21 import LEAD_BANDS
        from .distill_specialists_fast import _gust_prior_np, _softmax_np
        from .gusts import IDENTITY, PRODUCTS, fields, redistribute
        from .train_gusts_na3 import augment_with_phys

        leads = np.rint(x[:, 25]).astype(np.int64)
        out = np.empty((len(x), len(PRODUCTS)), dtype=np.float32)
        covered = np.zeros(len(x), dtype=bool)
        for name, lo, hi in LEAD_BANDS:
            m = (leads >= lo) & (leads <= hi)
            if not m.any():
                continue
            covered |= m
            rx = np.ascontiguousarray(x[m], dtype=np.float32)
            pm = (
                np.zeros((len(rx), self.phys_dim), dtype=np.float32)
                if phys is None
                else phys[m]
            )
            pdf = _softmax_np(self.student.forward_raw(augment_with_phys(rx, pm)) + _gust_prior_np(rx))
            co = np.asarray(self.tails_by_band[name], dtype=np.float32)
            if not np.array_equal(co, IDENTITY):
                pdf = redistribute(pdf, co)
            out[m] = fields(pdf)
        if not covered.all():
            if base_gusts is None:
                raise ValueError("Uncovered leads in GustNA3FastCompanion without base_gusts")
            out[~covered] = base_gusts.predict(x[~covered])
        if not np.isfinite(out).all():
            raise ValueError("Invalid forecast from GustNA3FastCompanion")
        return out

    def maps(self, x: np.ndarray, base_gusts=None, phys: np.ndarray | None = None) -> dict[str, np.ndarray]:
        from .gusts import PRODUCTS

        values = self.predict(x, base_gusts, phys=phys)
        values[:, 2:] *= 100
        wanted = base_gusts.info["products"] if base_gusts is not None else PRODUCTS
        return {key: values[:, i] for i, key in enumerate(PRODUCTS) if key in wanted}


class GustFastCompanion:
    """Zero-PyTorch pure-NumPy distilled GustNet-v2.1 across all leads F1-F60."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json

        from .distill_specialists_fast import FastMLPNumPy

        self.folder = folder
        self.info = info
        self.report = report
        cal = json.loads((folder / "calibration_fast_v1.json").read_text())
        self.tails_by_band: dict[str, list] = cal["tails_by_band"]
        self.student = FastMLPNumPy.load(folder / "gust_student.npz")

    def predict(self, x: np.ndarray, base_gusts=None) -> np.ndarray:
        from .calibrate_gusts_v21 import LEAD_BANDS
        from .distill_specialists_fast import _gust_prior_np, _softmax_np
        from .gusts import IDENTITY, PRODUCTS, fields, redistribute
        from .train_gusts_v2 import augment_features

        leads = np.rint(x[:, 25]).astype(np.int64)
        out = np.empty((len(x), len(PRODUCTS)), dtype=np.float32)
        covered = np.zeros(len(x), dtype=bool)
        for name, lo, hi in LEAD_BANDS:
            m = (leads >= lo) & (leads <= hi)
            if not m.any():
                continue
            covered |= m
            rx = np.ascontiguousarray(x[m], dtype=np.float32)
            pdf = _softmax_np(self.student.forward_raw(augment_features(rx)) + _gust_prior_np(rx))
            co = np.asarray(self.tails_by_band[name], dtype=np.float32)
            if not np.array_equal(co, IDENTITY):
                pdf = redistribute(pdf, co)
            out[m] = fields(pdf)
        if not covered.all():
            if base_gusts is None:
                raise ValueError("Uncovered leads in GustFastCompanion without base_gusts")
            out[~covered] = base_gusts.predict(x[~covered])
        if not np.isfinite(out).all():
            raise ValueError("Invalid forecast from GustFastCompanion")
        return out

    def maps(self, x: np.ndarray, base_gusts=None) -> dict[str, np.ndarray]:
        from .gusts import PRODUCTS

        values = self.predict(x, base_gusts)
        values[:, 2:] *= 100
        wanted = base_gusts.info["products"] if base_gusts is not None else PRODUCTS
        return {key: values[:, i] for i, key in enumerate(PRODUCTS) if key in wanted}


class SurfaceResponseFastCompanion:
    """Zero-PyTorch pure-NumPy distilled SurfaceResponse-v2."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        from .coverage import HORIZON
        from .distill_specialists_fast import FastMLPNumPy
        from .surface_response import CAP

        self.folder = folder
        self.info = info
        self.report = report
        gain = np.load(folder / "gain.npy", allow_pickle=False).astype(np.float32)
        if (
            gain.shape != (HORIZON + 1, len(CAP))
            or gain[0].any()
            or not np.all((gain >= 0) & (gain <= 1))
            or not np.array_equal(gain[:, 2], gain[:, 3])
        ):
            raise ValueError("Invalid SurfaceResponseFastCompanion gain array")
        self.gain = gain
        self.student = FastMLPNumPy.load(folder / "resp_student.npz")

    def apply(self, h: int, base: np.ndarray, x: np.ndarray) -> np.ndarray:
        from .forecast import constrain
        from .surface_response import CAP
        from .train_response_v2 import aug_features

        if base.shape != (len(x), 18) or not np.array_equal(x[:, 25], np.broadcast_to(h, (len(x),))):
            raise ValueError("Mismatched surface forecast cases")
        gain = self.gain[h]
        if not gain.any():
            return base
        cap = CAP.astype(np.float32)
        delta = np.tanh(self.student.forward_raw(aug_features(x)) / cap) * cap
        output = base.copy()
        output[:, : len(CAP)] += gain * delta
        return constrain(output)


class CeilingFastCompanion:
    """Zero-PyTorch pure-NumPy distilled CeilingNet-v2."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        from .distill_specialists_fast import FastMLPNumPy

        self.folder = folder
        self.info = info
        self.report = report
        self.student = FastMLPNumPy.load(folder / "ceil_student.npz")

    def forecast(
        self, valid: int, h: int, weather: np.ndarray, elevation: np.ndarray
    ) -> np.ndarray:
        from .ceiling import CAP, features, median
        from .distill_specialists_fast import _softmax_np

        result = np.empty(len(weather), np.float32)
        for j in range(0, len(weather), 32768):
            sl = slice(j, j + 32768)
            x = features(valid, h, weather[sl], elevation[sl])
            result[sl] = median(_softmax_np(self.student.forward_raw(x)))
        if not np.isfinite(result).all() or np.any((result < 0) | (result > CAP)):
            raise ValueError("Invalid forecast from CeilingFastCompanion")
        return result


class RangesFastCompanion:
    """Zero-PyTorch pure-NumPy distilled RangesNet-v2."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        from .distill_specialists_fast import FastMLPNumPy

        self.folder = folder
        self.info = info
        self.report = report
        gain = np.load(folder / "gain.npy", allow_pickle=False).astype(np.float32)
        if gain.shape != (3,) or not np.isfinite(gain).all() or np.any((gain < 0.5) | (gain > 1.5)):
            raise ValueError("Invalid RangesFastCompanion gain array")
        self.gain = gain
        self.student = FastMLPNumPy.load(folder / "ranges_student.npz")

    def predict(
        self, valid: np.ndarray, lead: np.ndarray, points: np.ndarray, early: np.ndarray, base: np.ndarray
    ) -> np.ndarray:
        from .ranges import features, scale

        result = np.empty((len(base), 2, 3), dtype=np.float32)
        for i in range(0, len(base), 16384):
            s = slice(i, min(i + 16384, len(base)))
            x = features(valid[s], lead[s], points[s], early[s], base[s])
            mult = np.exp(1.1 * np.tanh(self.student.forward_raw(x))).reshape(-1, 2, 3)
            result[s] = scale(base[s], lead[s])[:, None, :] * mult * self.gain[None, None, :]
        return result

    def fields(
        self,
        valid: int,
        lead: int,
        points: np.ndarray,
        early: np.ndarray,
        base: np.ndarray,
        weather: np.ndarray,
        products: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        from .coverage import HORIZON
        from .ranges import FIELDS, limits

        if not 1 <= lead <= HORIZON:
            raise ValueError("Ranges require a forecast lead")
        d = self.predict(np.full(len(base), valid), np.full(len(base), lead), points, early, base)
        bounds = limits(weather, d)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("Invalid forecast from RangesFastCompanion")
        return {
            f"{name}_p{quantile}": bounds[:, qi, j]
            for j, name in enumerate(FIELDS)
            for qi, quantile in enumerate((10, 90))
            if products is None or f"{name}_p{quantile}" in products
        }


def blend_core_series(
    base_series: np.ndarray, v3_series: np.ndarray, lead_weights: np.ndarray
) -> np.ndarray:
    """Exact Forecaster-equivalent blend preserving F00 analysis identically."""
    from .forecast import constrain

    fa = base_series.astype(np.float32, copy=True)
    fb = v3_series.astype(np.float32, copy=True)
    for f in (fa, fb):
        f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
        f[..., 11] *= f[..., 10]
    w = np.asarray(lead_weights, dtype=np.float32)[None, :, None, None]
    out = (1.0 - w) * fa + w * fb
    out[..., 9] = np.sqrt(np.maximum(0.0, out[..., 9] - out[..., 0] ** 2))
    out[..., 11] /= np.maximum(1.0e-9, out[..., 10])
    out = constrain(out)
    # Preserve F00 analysis from base_series untouched.
    out[:, 0] = base_series[:, 0]
    return out


class CoreEnsembleCompanion:
    """Optional verified 6- or 9-member core ensemble adding bias-free 11yr v3 members."""

    BANDS = (
        ("1-3", 1, 3),
        ("4-12", 4, 12),
        ("13-24", 13, 24),
        ("25-36", 25, 36),
        ("37-48", 37, 48),
        ("49-60", 49, 60),
    )

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json
        import torch

        from .archive import catalog
        from .physics_priors import V35_VERSION, load_v35_checkpoint
        from .plains_v5 import V5_VERSION, load_v5_checkpoint
        from .records import FORECAST_HOURS, coordinates, target_ids
        from .train_plains_v32 import load_v32_checkpoint

        self.folder = folder
        self.info = info
        self.report = report
        blend_cfg = json.loads((folder / "blend.json").read_text())
        w_map = {k: float(v) for k, v in blend_cfg["weights_by_band"].items()}
        self.weights_by_band = w_map
        self.anchor_weight = float(blend_cfg.get("anchor_weight", sum(w_map.values()) / len(w_map)))
        lw = np.zeros(len(FORECAST_HOURS), dtype=np.float32)
        for name, lo, hi in self.BANDS:
            m = (FORECAST_HOURS >= lo) & (FORECAST_HOURS <= hi)
            lw[m] = w_map[name]
        lw[0] = 0.0
        self.lead_weights = lw

        sites = catalog()
        coords = coordinates(sites["surface"])
        radios = coordinates(sites["balloons"])
        q_ids = target_ids(sites["surface"])
        normals = np.load(folder / "normals.npy", allow_pickle=False)
        self.coords = coords
        self.radios = radios
        self.q_ids_np = q_ids
        self.q = torch.from_numpy(q_ids)
        self._torch = torch
        self.has_v5 = info["kind"] in ("core9_v5", "core12_v5", "core15_v6", "core18_v7", "core21_v8", "core24_v9")
        self.has_v6 = info["kind"] in ("core15_v6", "core18_v7", "core21_v8", "core24_v9")
        self.has_v7 = info["kind"] in ("core18_v7", "core21_v8", "core24_v9")
        self.has_v8 = info["kind"] in ("core21_v8", "core24_v9")
        self.has_v9 = info["kind"] == "core24_v9"
        self.as_coords = None
        self.ar_coords = None
        self.nqg = None
        self.analyzer_v2 = None
        self.s_cfg_q = None
        self.r_cfg = None
        self.na_core = None
        self.na_analyzer = None
        self.na_s_cfg_q = None
        self.na_r_cfg = None
        self.na2_core = None
        self.na2_grid = None
        self.na3_grid = None
        self.na2_analyzer = None
        self.na2_s_cfg_q = None
        self.na2_r_cfg = None
        self.na3_core = None
        self.na3_meta = None
        self.na3_analyzer = None
        self.na3_s_cfg_q = None
        self.na3_r_cfg = None
        self.nest_core = None
        self.nest_meta = None
        self.nest_analyzer = None
        self.nest_s_cfg_q = None
        self.nest_r_cfg = None
        self.nest_s_in_mask = None
        self.nest_r_in_mask = None
        self.last_na2_phys = None
        self.last_na3_phys = None
        self.last_na3_knot_leads = None
        self.last_na3_refl_driver = None
        self.last_f00_refl_u8 = None
        mslp_normals = alt_a = alt_b = None
        if self.has_v5:
            from . import arctic, buoys
            from .mslp_specialist import load_nqg_core
            from .neural_qg import NeuralQGAnalyzer

            mslp_normals = np.load(folder / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
            with np.load(folder / "alt_cal.npz", allow_pickle=False) as z:
                alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)
            a_meta = arctic.load_stations()
            self.as_coords = np.array(
                [[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32
            )
            self.ar_coords = np.array(
                [[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32
            )
            b_ll = np.array([[lon, lat] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
            self.nqg, _ = load_nqg_core(folder / "nqg_v2.pt", device="cpu")
            self.analyzer_v2 = NeuralQGAnalyzer(
                np.concatenate((coords[:, :2], self.as_coords[:, :2]), axis=0),
                np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                buoy_lonlat=b_ll,
                grid=self.nqg.grid,
            )
            self.s_cfg_q = {k: torch.from_numpy(v) for k, v in self.analyzer_v2.make_extra_sample(coords[q_ids, :2]).items()}
            self.r_cfg = {k: torch.from_numpy(v) for k, v in self.analyzer_v2.make_extra_sample(radios[:, :2]).items()}
            if self.has_v6:
                from .archive import ROOT
                from .neural_atmos import NeuralAtmosAnalyzer
                from .plains_v6 import load_neural_atmos_core

                self.na_core, _ = load_neural_atmos_core(folder / "neural_atmos_v1.pt", device="cpu")
                topo_p = ROOT / "topography.tif"
                self.na_analyzer = NeuralAtmosAnalyzer(
                    np.concatenate((coords[q_ids, :2], self.as_coords[:, :2]), axis=0),
                    np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                    buoy_lonlat=b_ll,
                    grid=self.na_core.grid,
                    topo_path=topo_p if topo_p.is_file() else None,
                )
                self.na_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.na_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                self.na_r_cfg = {k: torch.from_numpy(v) for k, v in self.na_analyzer.make_extra_sample(radios[:, :2]).items()}
            if self.has_v7:
                from .archive import ROOT
                from .neural_atmos_v2 import NeuralAtmosV2Analyzer
                from .plains_v7 import load_neural_atmos_v2_core

                self.na2_core, _ = load_neural_atmos_v2_core(folder / "neural_atmos_v2.pt", device="cpu")
                self.na2_grid = self.na2_core.grid
                topo_p = ROOT / "topography.tif"
                self.na2_analyzer = NeuralAtmosV2Analyzer(
                    np.concatenate((coords[q_ids, :2], self.as_coords[:, :2]), axis=0),
                    np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                    buoy_lonlat=b_ll,
                    grid=self.na2_core.grid,
                    topo_path=topo_p if topo_p.is_file() else None,
                )
                self.na2_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.na2_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                self.na2_r_cfg = {k: torch.from_numpy(v) for k, v in self.na2_analyzer.make_extra_sample(radios[:, :2]).items()}
            if self.has_v8:
                from . import atlantic_buoys
                from .archive import ROOT
                from .neural_atmos_v2 import NeuralAtmosV2Analyzer
                from .plains_v8 import load_neural_atmos_v3_core

                self.na3_core, self.na3_meta = load_neural_atmos_v3_core(folder / "neural_atmos_v3.pt", device="cpu")
                self.na3_grid = self.na3_core.grid
                b_ll_atl = np.array([[lon, lat] for lat, lon in atlantic_buoys.STATIONS.values()], dtype=np.float32)
                b_ll_38 = np.concatenate((b_ll, b_ll_atl), axis=0)
                topo_p = ROOT / "topography.tif"
                self.na3_analyzer = NeuralAtmosV2Analyzer(
                    np.concatenate((coords[q_ids, :2], self.as_coords[:, :2]), axis=0),
                    np.concatenate((radios[:, :2], self.ar_coords[:, :2]), axis=0),
                    buoy_lonlat=b_ll_38,
                    grid=self.na3_core.grid,
                    topo_path=topo_p if topo_p.is_file() else None,
                )
                self.na3_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.na3_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                self.na3_r_cfg = {k: torch.from_numpy(v) for k, v in self.na3_analyzer.make_extra_sample(radios[:, :2]).items()}
                if self.has_v9:
                    from .neural_atmos_nest import NeuralAtmosNestAnalyzer
                    from .plains_v9 import load_neural_atmos_nest_core

                    self.nest_core, self.nest_meta = load_neural_atmos_nest_core(
                        folder / "neural_atmos_v4_nest.pt", device="cpu", outer_grid=self.na3_core.grid
                    )
                    self.nest_analyzer = NeuralAtmosNestAnalyzer(
                        coords[q_ids, :2],
                        buoy_lonlat=b_ll_38,
                        grid=self.nest_core.grid,
                        outer_grid=self.na3_core.grid,
                        topo_path=topo_p if topo_p.is_file() else None,
                    )
                    self.nest_s_cfg_q = {k: torch.from_numpy(v) for k, v in self.nest_analyzer.make_extra_sample(coords[q_ids, :2]).items()}
                    self.nest_r_cfg = {k: torch.from_numpy(v) for k, v in self.nest_analyzer.make_extra_sample(radios[:, :2]).items()}
                    self.nest_s_in_mask = self.nest_analyzer.interior_mask(coords[q_ids, :2])
                    self.nest_r_in_mask = self.nest_analyzer.interior_mask(radios[:, :2])

        def _load_core_member(path: Path):
            ver = torch.load(path, map_location="cpu", weights_only=True).get("version")
            if self.has_v9:
                from .plains_v9 import V9_VERSION, load_v9_checkpoint

                if ver == V9_VERSION:
                    return load_v9_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v9"
            if self.has_v8:
                from .plains_v8 import V8_VERSION, load_v8_checkpoint

                if ver == V8_VERSION:
                    return load_v8_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v8"
            if self.has_v7:
                from .plains_v7 import V7_VERSION, load_v7_checkpoint

                if ver == V7_VERSION:
                    return load_v7_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v7"
            if self.has_v6:
                from .plains_v6 import V6_VERSION, load_v6_checkpoint

                if ver == V6_VERSION:
                    return load_v6_checkpoint(
                        path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                        self.as_coords, self.ar_coords, "cpu",
                    )[0], "v6"
            if ver == V5_VERSION:
                return load_v5_checkpoint(
                    path, normals, coords, radios, mslp_normals, alt_a, alt_b,
                    self.as_coords, self.ar_coords, "cpu",
                )[0], "v5"
            if ver == V35_VERSION:
                return load_v35_checkpoint(path, normals, coords, radios, "cpu")[0], "std"
            return load_v32_checkpoint(path, normals, coords, radios, "cpu")[0], "std"

        n_extra = (
            21 if info["kind"] == "core24_v9"
            else (18 if info["kind"] == "core21_v8"
            else (15 if info["kind"] == "core18_v7"
            else (12 if info["kind"] == "core15_v6"
            else (9 if info["kind"] == "core12_v5"
            else (6 if info["kind"] in ("core9", "core9_v5") else 3)))))
        )
        loaded = [_load_core_member(folder / f"member-{k}.pt") for k in range(1, n_extra + 1)]
        self.models = [m for m, _ in loaded]
        self.member_kind = [flag for _, flag in loaded]

    def blend(
        self,
        window,
        base_series: np.ndarray,
        anchors: np.ndarray,
        now: int,
        *,
        refresh: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        from . import buoys
        from .network import batch
        from .records import FORECAST_HOURS
        from .synoptic_net import extract_buoy_windows
        from .train_buoy_graft import _combine_ensemble

        torch = self._torch
        n_live_buoys = 0
        self.last_raw_buoys: np.ndarray | None = None
        if refresh:
            try:
                pacific = getattr(self, "pacific", None)
                raw_b, live_meta = pacific.buoys.result() if pacific is not None else buoys.recent(now)
                self.last_raw_buoys = raw_b
                b_win = extract_buoy_windows(raw_b, now - buoys.SPAN, np.array([now]))
                n_live_buoys = len(live_meta)
            except Exception:
                b_win = np.full((len(window.hours), len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), np.nan, np.float32)
        else:
            b_win = np.full((len(window.hours), len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), np.nan, np.float32)

        sk_t = rk_t = as_t = ar_t = None
        arctic_info = {}
        if self.has_v5:
            from . import arctic
            from .mslp_specialist import build_arctic_features
            from .neural_qg import sample_sites
            from .observations import LEVELS
            from .plains_v5 import KNOT_LEADS_V5

            if refresh:
                try:
                    pacific = getattr(self, "pacific", None)
                    a_surf, a_raob, arctic_info = pacific.arctic.result() if pacific is not None else arctic.recent(now)
                except Exception as exc:
                    import logging

                    logging.getLogger(__name__).warning("CoreEnsemble Arctic live fetch failed: %s", exc)
                    a_surf = np.full((arctic.SPAN, len(self.as_coords), len(arctic.SURF_CHANNELS)), np.nan, np.float32)
                    a_raob = np.full((3, len(self.ar_coords), len(arctic.RAOB_LEVELS), len(arctic.RAOB_CHANNELS)), np.nan, np.float32)
                    arctic_info = {"surface_sites": len(self.as_coords), "surface_live": 0, "raob_sites": len(self.ar_coords), "raob_live": 0}
            else:
                a_surf = np.full((arctic.SPAN, len(self.as_coords), len(arctic.SURF_CHANNELS)), np.nan, np.float32)
                a_raob = np.full((3, len(self.ar_coords), len(arctic.RAOB_LEVELS), len(arctic.RAOB_CHANNELS)), np.nan, np.float32)
                arctic_info = {"surface_sites": len(self.as_coords), "surface_live": 0, "raob_sites": len(self.ar_coords), "raob_live": 0}
            issues = np.asarray(window.hours, dtype=np.int64)
            _m = lambda m, a: np.where(np.isfinite(m), m, a).astype(np.float32)
            _cat = lambda c, a: np.concatenate((c.astype(np.float32), a.astype(np.float32)), axis=1)
            def _as_lag(lag_h: int) -> np.ndarray:
                row = a_surf[-1 - lag_h]
                return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
            a0, a3, a6, a12, a24 = _as_lag(0), _as_lag(3), _as_lag(6), _as_lag(12), _as_lag(24)
            ar0 = np.broadcast_to(a_raob[0][None], (len(issues), *a_raob[0].shape)).copy()
            ar1 = np.broadcast_to(a_raob[1][None], (len(issues), *a_raob[1].shape)).copy()
            as_np, ar_np = build_arctic_features(np.stack((a0, a6, a12, a24), axis=1), np.stack((ar0, ar1), axis=1))
            as_t, ar_t = torch.from_numpy(as_np), torch.from_numpy(ar_np)

            s0_h = window.surface[:, 0].astype(np.float32)
            sm3 = window.surface[:, 2].astype(np.float32)
            sm6 = window.surface[:, 3].astype(np.float32)
            i500, i850 = LEVELS.index(500), LEVELS.index(850)
            u0, um1 = window.upper[:, 0].astype(np.float32), window.upper[:, 1].astype(np.float32)
            def _raw_b_lag(lag_h: int) -> np.ndarray:
                if self.last_raw_buoys is not None and len(self.last_raw_buoys) > lag_h:
                    row = self.last_raw_buoys[-1 - lag_h].astype(np.float32)
                    return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
                return np.full((len(issues), buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)
            b0, bm3, bm6 = _raw_b_lag(0), _raw_b_lag(3), _raw_b_lag(6)
            s0_g, ctx_g = self.analyzer_v2.build_inputs(
                _cat(_m(s0_h[:, :, 6] + 1000.0, s0_h[:, :, 7] + 1000.0), _m(a0[:, :, 0], a0[:, :, 1])),
                _cat(_m(sm3[:, :, 6] + 1000.0, sm3[:, :, 7] + 1000.0), _m(a3[:, :, 0], a3[:, :, 1])),
                _cat(_m(sm6[:, :, 6] + 1000.0, sm6[:, :, 7] + 1000.0), _m(a6[:, :, 0], a6[:, :, 1])),
                _cat(s0_h[:, :, 0], a0[:, :, 2]), _cat(sm3[:, :, 0], a3[:, :, 2]), _cat(s0_h[:, :, 1], a0[:, :, 3]),
                _cat(u0[:, :, i500, 4], ar0[:, :, 0, 0]), _cat(um1[:, :, i500, 4], ar1[:, :, 0, 0]),
                _cat(u0[:, :, i850, 4], ar0[:, :, 1, 0]), _cat(um1[:, :, i850, 4], ar1[:, :, 1, 0]),
                _cat(u0[:, :, i500, 2], ar0[:, :, 0, 1]), _cat(u0[:, :, i500, 3], ar0[:, :, 0, 2]),
                buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
                buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
            )
            with torch.inference_mode():
                traj = self.nqg(torch.from_numpy(s0_g), torch.from_numpy(ctx_g), torch.from_numpy(issues), KNOT_LEADS_V5)
                sk_t = sample_sites(traj, self.s_cfg_q).permute(0, 1, 3, 2).contiguous()
                rk_t = sample_sites(traj, self.r_cfg).permute(0, 1, 3, 2).contiguous()
            na_sk_t = na_rk_t = None
            na2_sk_t = na2_rk_t = None
            na3_sk_t = na3_rk_t = None
            goes_info: dict = {}
            atl_info: dict = {}
            refl_info: dict = {}
            atms_info: dict = {}
            if self.has_v6:
                from .plains_v6 import KNOT_LEADS_V6, build_na_inputs_from_arrays, rollout_na_knots

                sm1 = window.surface[:, 1].astype(np.float32)
                sm2_nan = np.full_like(sm1[:, self.q_ids_np], np.nan, dtype=np.float32)
                na_s0, na_ctx = build_na_inputs_from_arrays(
                    self.na_analyzer,
                    s0=s0_h[:, self.q_ids_np],
                    sm1=sm1[:, self.q_ids_np],
                    sm2=sm2_nan,
                    sm3=sm3[:, self.q_ids_np],
                    sm6=sm6[:, self.q_ids_np],
                    u0=u0, um1=um1,
                    a0=a0, a3=a3, a6=a6,
                    ar0=ar0, ar1=ar1,
                    b0=b0, bm3=bm3, bm6=bm6,
                    device="cpu",
                )
                with torch.inference_mode():
                    na_sk_t, na_rk_t = rollout_na_knots(
                        self.na_core, self.na_s_cfg_q, self.na_r_cfg,
                        na_s0, na_ctx, torch.from_numpy(issues), KNOT_LEADS_V6,
                    )
            if self.has_v7:
                import time

                from .observations import instant
                from .plains_v7 import KNOT_LEADS_V7, build_na_v2_inputs_from_arrays, rollout_na_v2_knots

                goes_u8_batch = None
                if refresh:
                    try:
                        from .goes_v2_live import fetch_live_goes_u8

                        t_g = time.monotonic()
                        g_u8 = fetch_live_goes_u8(instant(now))
                        dt_g = time.monotonic() - t_g
                        has_goes = bool((g_u8[4] != 0).any())
                        cov_pct = round(100.0 * float((g_u8[4] != 0).mean()), 1)
                        if has_goes:
                            goes_u8_batch = np.broadcast_to(g_u8[None], (len(issues), *g_u8.shape)).copy()
                        goes_info = {"live": has_goes, "cov_pct": cov_pct, "elapsed_s": round(dt_g, 2)}
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble live GOES fetch failed (continuing obs-only): %s", exc)
                        goes_info = {"live": False, "error": str(exc)}
                else:
                    goes_info = {"live": False, "skipped": "refresh=False"}
                na2_s0, na2_ctx = build_na_v2_inputs_from_arrays(
                    self.na2_analyzer,
                    s0=s0_h[:, self.q_ids_np],
                    sm1=sm1[:, self.q_ids_np],
                    sm2=sm2_nan,
                    sm3=sm3[:, self.q_ids_np],
                    sm6=sm6[:, self.q_ids_np],
                    u0=u0, um1=um1,
                    a0=a0, a3=a3, a6=a6,
                    ar0=ar0, ar1=ar1,
                    b0=b0, bm3=bm3, bm6=bm6,
                    goes_u8=goes_u8_batch,
                    device="cpu",
                )
                with torch.inference_mode():
                    na2_sk_t, na2_rk_t, na2_phys = rollout_na_v2_knots(
                        self.na2_core, self.na2_s_cfg_q, self.na2_r_cfg,
                        na2_s0, na2_ctx, torch.from_numpy(issues), KNOT_LEADS_V7,
                        return_phys=True,
                    )
                self.last_na2_phys = na2_phys
            if self.has_v8:
                from . import atlantic_buoys
                from .plains_v8 import KNOT_LEADS_V8, build_na_v3_inputs_from_arrays, rollout_na_v3_knots

                raw_atl = None
                refl_u8_batch = None
                atms_u8_batch = None
                if refresh:
                    try:
                        raw_atl, atl_meta = pacific.atlantic.result() if pacific is not None else atlantic_buoys.recent(now)
                        atl_info = {"live": True, "buoys_live": len(atl_meta), "stations": atlantic_buoys.SITES}
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble Atlantic buoy fetch failed: %s", exc)
                        atl_info = {"live": False, "error": str(exc)}
                    try:
                        from .f00_refl_v2_live import fetch_live_f00_refl_u8

                        r_u8, r_meta = pacific.radar.result() if pacific is not None else fetch_live_f00_refl_u8(instant(now), timeout_s=10.0)
                        if r_u8 is not None:
                            refl_u8_batch = np.broadcast_to(r_u8[None], (len(issues), *r_u8.shape)).copy()
                        refl_info = r_meta
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble live F00 NEXRAD fetch failed: %s", exc)
                        refl_info = {"live": False, "error": str(exc)}
                    try:
                        from .atms_v2_live import fetch_live_atms_u8

                        a_u8, a_meta = fetch_live_atms_u8(instant(now), timeout_s=18.0)
                        if a_u8 is not None:
                            atms_u8_batch = np.broadcast_to(a_u8[None], (len(issues), *a_u8.shape)).copy()
                        atms_info = a_meta
                    except Exception as exc:
                        import logging

                        logging.getLogger(__name__).warning("CoreEnsemble live ATMS fetch failed: %s", exc)
                        atms_info = {"live": False, "error": str(exc)}
                else:
                    atl_info = {"live": False, "skipped": "refresh=False"}
                    refl_info = {"live": False, "skipped": "refresh=False"}
                    atms_info = {"live": False, "skipped": "refresh=False"}

                def _raw_atl_lag(lag_h: int) -> np.ndarray:
                    if raw_atl is not None and len(raw_atl) > lag_h:
                        row = raw_atl[-1 - lag_h].astype(np.float32)
                        return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
                    return np.full((len(issues), atlantic_buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)

                b0_38 = np.concatenate((b0, _raw_atl_lag(0)), axis=1)
                bm3_38 = np.concatenate((bm3, _raw_atl_lag(3)), axis=1)
                bm6_38 = np.concatenate((bm6, _raw_atl_lag(6)), axis=1)
                na3_inputs = dict(
                    s0=s0_h[:, self.q_ids_np],
                    sm1=sm1[:, self.q_ids_np],
                    sm2=sm2_nan,
                    sm3=sm3[:, self.q_ids_np],
                    sm6=sm6[:, self.q_ids_np],
                    u0=u0, um1=um1,
                    a0=a0, a3=a3, a6=a6,
                    ar0=ar0, ar1=ar1,
                    b0=b0_38, bm3=bm3_38, bm6=bm6_38,
                    goes_u8=goes_u8_batch,
                    refl_u8=refl_u8_batch,
                    atms_u8=atms_u8_batch,
                    device="cpu",
                )
                na3_s0, na3_ctx = build_na_v3_inputs_from_arrays(self.na3_analyzer, **na3_inputs)
                from .refl_gen_v3 import KNOT_LEADS_PHYS_V3

                na4_sk_t = None
                na4_rk_t = None
                if self.has_v9:
                    from .neural_atmos import sample_sites
                    from .plains_v6 import _buoy_uv_ms, _merge_p, _precip_3h_log
                    from .plains_v7 import MPH_TO_MS
                    from .plains_v9 import KNOT_LEADS_V9
                    from .refl_flow_v4 import ADVECT_LEADS_V4, extract_synoptic_refl_driver
                    from .refl_gen_v2 import extract_atmos_v2_physics

                    short_1h = int(self.na3_meta.get("short_1h_until", 18))
                    ih_t = torch.from_numpy(issues)
                    s0_q = s0_h[:, self.q_ids_np]
                    sm1_q = sm1[:, self.q_ids_np]
                    sm3_q = sm3[:, self.q_ids_np]
                    sm6_q = sm6[:, self.q_ids_np]
                    p0_m = _merge_p(s0_q[..., 6] + 1000.0, s0_q[..., 7] + 1000.0)
                    pm3_m = _merge_p(sm3_q[..., 6] + 1000.0, sm3_q[..., 7] + 1000.0)
                    pm6_m = _merge_p(sm6_q[..., 6] + 1000.0, sm6_q[..., 7] + 1000.0)
                    wet0_m = _precip_3h_log(s0_q[..., 8], sm1_q[..., 8], sm2_nan[..., 8])
                    bu0_m, bv0_m = _buoy_uv_ms(b0_38)
                    with torch.inference_mode():
                        # Run NeuralAtmos-v3 ONCE for v8, v9, QPF-NA3-v2, Gust-NA3-v3, NeuralAtmos-v4-Nest, and ReflFlow-v4
                        outer_traj, outer_aux = self.na3_core(
                            na3_s0, na3_ctx, ih_t, KNOT_LEADS_PHYS_V3,
                            short_1h_until=short_1h, return_aux=True,
                        )
                        if refresh and pacific is not None:
                            try:
                                pacific.capture(self, na3_inputs, outer_traj)
                            except Exception:  # noqa: BLE001 - keep the control forecast
                                import logging
                                logging.getLogger(__name__).exception("Pacific r37 analysis skipped")
                        k23 = [KNOT_LEADS_PHYS_V3.index(h) for h in KNOT_LEADS_V8]
                        k_v4 = [KNOT_LEADS_PHYS_V3.index(h) for h in ADVECT_LEADS_V4]
                        self.last_na3_refl_driver = extract_synoptic_refl_driver(
                            self.na3_core, outer_traj[:, k_v4], na3_ctx,
                            outer_aux["wet_logit"][:, k_v4], outer_aux["sat700_logit"][:, k_v4],
                        )[0].cpu().numpy().astype(np.float16)
                        self.last_f00_refl_u8 = refl_u8_batch
                        full_35 = torch.cat((outer_traj, outer_aux["wet_logit"], outer_aux["sat700_logit"]), dim=2)
                        full_23 = full_35[:, k23]
                        na3_sk_t = sample_sites(full_23, self.na3_s_cfg_q).permute(0, 1, 3, 2).contiguous()
                        na3_rk_t = sample_sites(full_23, self.na3_r_cfg).permute(0, 1, 3, 2).contiguous()
                        na3_phys = np.stack(
                            [
                                extract_atmos_v2_physics(
                                    self.na3_core, outer_traj[:, ki], na3_ctx,
                                    outer_aux["wet_logit"][:, ki], outer_aux["sat700_logit"][:, ki],
                                )[0].cpu().numpy().astype(np.float16)
                                for ki in range(len(KNOT_LEADS_PHYS_V3))
                            ],
                            axis=0,
                        )

                        def _tf(arr: np.ndarray):
                            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

                        d0_n, ctx_n = self.nest_analyzer.build_nest_inputs_torch(
                            outer_state0=na3_s0, outer_ctx=na3_ctx,
                            surf_mslp=_tf(p0_m), surf_mslp_m3=_tf(pm3_m), surf_mslp_m6=_tf(pm6_m),
                            surf_t_f=_tf(s0_q[..., 0]), surf_t_m3_f=_tf(sm3_q[..., 0]), surf_td_f=_tf(s0_q[..., 1]),
                            surf_u_ms=_tf(s0_q[..., 2] * MPH_TO_MS), surf_v_ms=_tf(s0_q[..., 3] * MPH_TO_MS),
                            surf_wet3h=_tf(wet0_m),
                            buoy_mslp=_tf(b0_38[..., 0]), buoy_mslp_m3=_tf(bm3_38[..., 0]), buoy_mslp_m6=_tf(bm6_38[..., 0]),
                            buoy_t_c=_tf(b0_38[..., 1]), buoy_td_c=_tf(b0_38[..., 2]),
                            buoy_u_ms=_tf(bu0_m), buoy_v_ms=_tf(bv0_m),
                        )
                        _, nest_aux = self.nest_core(
                            d0_n, outer_traj, KNOT_LEADS_PHYS_V3, ctx_n, ih_t, KNOT_LEADS_V9,
                            short_1h_until=short_1h, return_aux=True,
                        )
                        owet_k = outer_aux["wet_logit"][:, k23]
                        bsz_n, k_n = owet_k.shape[:2]
                        owet_proj = self.nest_core._project_outer(
                            owet_k.reshape(bsz_n * k_n, 1, outer_traj.shape[-2], outer_traj.shape[-1])
                        ).reshape(bsz_n, k_n, 1, ctx_n.shape[-2], ctx_n.shape[-1])
                        dwet = nest_aux["wet_logit"] - owet_proj
                        delta_17 = torch.cat((nest_aux["delta"], dwet), dim=2)
                        sk_n = sample_sites(delta_17, self.nest_s_cfg_q).permute(0, 1, 3, 2).contiguous()
                        rk_n = sample_sites(delta_17, self.nest_r_cfg).permute(0, 1, 3, 2).contiguous()
                        sm_t = torch.as_tensor(self.nest_s_in_mask, dtype=sk_n.dtype).view(1, 1, -1, 1)
                        rm_t = torch.as_tensor(self.nest_r_in_mask, dtype=rk_n.dtype).view(1, 1, -1, 1)
                        na4_sk_t = torch.cat((na3_sk_t, sk_n * sm_t), dim=-1)
                        na4_rk_t = torch.cat((na3_rk_t, rk_n * rm_t), dim=-1)
                else:
                    with torch.inference_mode():
                        na3_sk_35, na3_rk_35, na3_phys = rollout_na_v3_knots(
                            self.na3_core, self.na3_s_cfg_q, self.na3_r_cfg,
                            na3_s0, na3_ctx, torch.from_numpy(issues), KNOT_LEADS_PHYS_V3,
                            short_1h_until=int(self.na3_meta.get("short_1h_until", 18)),
                            return_phys=True,
                        )
                    k23 = [KNOT_LEADS_PHYS_V3.index(h) for h in KNOT_LEADS_V8]
                    na3_sk_t = na3_sk_35[:, k23].contiguous()
                    na3_rk_t = na3_rk_35[:, k23].contiguous()
                self.last_na3_phys = na3_phys
                self.last_na3_knot_leads = KNOT_LEADS_PHYS_V3

        bat = batch(window, FORECAST_HOURS)
        b_t = torch.from_numpy(b_win.astype(np.float32))
        with torch.inference_mode():
            f_preds, a_preds = [], []
            for m, mkind in zip(self.models, self.member_kind):
                if mkind == "v9":
                    sf, af = m(bat, b_t, self.q, na4_sk_t, na4_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v8":
                    sf, af = m(bat, b_t, self.q, na3_sk_t, na3_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v7":
                    sf, af = m(bat, b_t, self.q, na2_sk_t, na2_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v6":
                    sf, af = m(bat, b_t, self.q, na_sk_t, na_rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                elif mkind == "v5":
                    sf, af = m(bat, b_t, self.q, sk_t, rk_t, arctic_surf_x=as_t, arctic_raob_x=ar_t)
                else:
                    sf, af = m(bat, b_t, self.q)
                f_preds.append(sf.numpy())
                a_preds.append(af.numpy())
        v3_surface = _combine_ensemble(f_preds)
        v3_anchors = np.mean(a_preds, axis=0).astype(np.float32)
        blended_base = blend_core_series(base_series, v3_surface, self.lead_weights)
        w_a = np.float32(self.anchor_weight)
        blended_anchors = ((1.0 - w_a) * anchors + w_a * v3_anchors).astype(np.float32)
        if not np.isfinite(blended_base).all() or not np.isfinite(blended_anchors).all():
            raise ValueError("Non-finite output from CoreEnsembleCompanion")
        meta = {
            "version": self.info["version"],
            "kind": self.info["kind"],
            "members": len(self.models),
            "buoys_live": n_live_buoys,
            "arctic": arctic_info,
            "goes": goes_info if self.has_v7 else None,
            "atlantic_buoys": atl_info if self.has_v8 else None,
            "f00_refl": refl_info if self.has_v8 else None,
            "atms": atms_info if self.has_v8 else None,
            "weights_by_band": self.weights_by_band,
        }
        return blended_base, blended_anchors, meta


class AirEnsembleCompanion:
    """Optional verified AirNet ensemble (4-member air_v2 or 8-member air_v3 pool12) blended with v2a/air.pt."""

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json
        import torch

        from .air import VERSION, AirNet
        from .training import site_signature

        self.folder = folder
        self.info = info
        self.report = report
        kind = str(info.get("kind", "air_v2"))
        if kind not in ("air_v2", "air_v3"):
            raise ValueError(f"Unexpected air companion kind: {kind}")
        n_members = 8 if kind == "air_v3" else 4
        b_cfg = json.loads((folder / "blend.json").read_text())
        cw = np.asarray(b_cfg["channel_weights"], dtype=np.float32)
        if cw.shape != (5,) or not np.isfinite(cw).all() or np.any((cw < 0.0) | (cw > 1.0)):
            raise ValueError(f"Invalid {kind} channel_weights")
        self.channel_weights = cw
        self._torch = torch
        sig = site_signature()
        self.models: list[AirNet] = []
        for k in range(1, n_members + 1):
            saved = torch.load(folder / f"member-{k}.pt", map_location="cpu", weights_only=True)
            meta = saved["info"]
            if meta.get("inventory") != sig or meta.get("version") != VERSION:
                raise ValueError(f"Incompatible {kind} member-{k}.pt")
            model = AirNet(
                int(meta["width"]),
                float(meta["dropout"]),
                gradients=bool(meta.get("gradients", True)),
                steering=bool(meta.get("steering", True)),
            )
            model.load_state_dict(saved["weights"])
            self.models.append(model.eval())

    def predict(self, window, original: np.ndarray, base_air) -> np.ndarray:
        from .air import combine, inputs

        with self._torch.inference_mode():
            use_grad = any(m.gradients for m in self.models) or any(m.gradients for m in base_air.models)
            values = inputs(window, gradients=use_grad)
            p_base = np.mean([m(*values).numpy() for m in base_air.models], axis=0).astype(np.float32)
            p_v2 = np.mean([m(*values).numpy() for m in self.models], axis=0).astype(np.float32)
        alternate = (p_base * (1.0 - self.channel_weights) + p_v2 * self.channel_weights).astype(np.float32)
        return combine(original, alternate, window.age, base_air.coef, base_air.gains, base_air.thermal)


class TerrainPhysicsV2bCompanion:
    """Bounded, distance-tapered physical terrain/coastal temperature correction (verified on 2026 USCRN)."""

    def __init__(self, folder: Path, info: dict, report: dict, points: np.ndarray, ids: np.ndarray) -> None:
        from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter
        from scipy.spatial import cKDTree

        from .archive import catalog
        from .domain import mask, terrain
        from .interpolation import xy
        from .national_grid import LEFT, SPACING, TOP, transform
        from .records import coordinates

        self.info = info
        self.report = report
        with np.load(folder / "terrain_physics_v2b.npz", allow_pickle=False) as z:
            self.coef_t = z["coef_t"].astype(np.float32)
            self.clamp_f = float(z["clamp_f"])
            self.d0_km = float(z["d0_km"])
            self.s_km = float(z["s_km"])

        # Precompute distance-to-ASOS taper on active grid points (lon, lat, elev)
        lons = points[:, 0].astype(np.float32)
        lats = points[:, 1].astype(np.float32)
        asos_xy = xy(coordinates(catalog()["surface"])[ids])
        pts_xy = xy(points[:, :3])
        d_asos = cKDTree(asos_xy).query(pts_xy, k=1)[0].astype(np.float32)
        excess = np.maximum(0.0, d_asos - self.d0_km)
        taper = np.exp(-((excess / self.s_km) ** 2)).astype(np.float32)
        keep = np.flatnonzero(taper > 1.0e-4)
        self.keep = keep
        self.taper = taper[keep]
        self.lons = lons[keep]

        # Precompute static terrain & coastal rasters (inlined, exact match to spatial_downscale)
        elev = terrain()
        z32 = np.nan_to_num(elev.astype(np.float32), nan=0.0)
        spacing_m = 3000.0
        tpi_6 = (z32 - gaussian_filter(z32, sigma=max(1.0, 6000.0 / spacing_m), mode="nearest")).astype(np.float32)
        tpi_24 = (z32 - gaussian_filter(z32, sigma=max(2.0, 24000.0 / spacing_m), mode="nearest")).astype(np.float32)
        k9 = max(3, int(round(9000.0 / spacing_m)))
        mu9 = uniform_filter(z32, size=k9, mode="nearest")
        mu9_2 = uniform_filter(z32 * z32, size=k9, mode="nearest")
        rough_9 = np.sqrt(np.maximum(0.0, mu9_2 - mu9 * mu9)).astype(np.float32)
        dy_g, dx_g = np.gradient(z32, spacing_m)
        land = mask().astype(bool)
        coast_km = (distance_transform_edt(land) * 3.0).astype(np.float32)
        h, w = elev.shape
        tr = transform()
        xs, ys = tr.transform(self.lons.astype(np.float64), lats[keep].astype(np.float64))
        cols = np.clip(((xs - LEFT) / SPACING).astype(np.int32), 0, w - 1)
        rows = np.clip(((TOP - ys) / SPACING).astype(np.int32), 0, h - 1)
        self.tpi6 = np.clip(tpi_6[rows, cols], -150.0, 150.0).astype(np.float32) / 100.0
        self.tpi24 = np.clip(tpi_24[rows, cols], -200.0, 200.0).astype(np.float32) / 100.0
        self.rough = np.clip(rough_9[rows, cols], 0.0, 300.0).astype(np.float32) / 150.0
        self.sx = np.clip(dx_g[rows, cols].astype(np.float32), -0.15, 0.15) / 0.10
        self.sy = np.clip(dy_g[rows, cols].astype(np.float32), -0.15, 0.15) / 0.10
        self.coast = np.exp(-np.clip(coast_km[rows, cols], 0.0, 400.0) / 40.0).astype(np.float32)

    def apply(self, fields: np.ndarray, valid_hour: int) -> np.ndarray:
        """Apply bounded temperature-only physical correction in place, preserving Td <= T."""
        import math

        if len(self.keep) == 0:
            return fields
        utc_h = float(valid_hour % 24)
        local_h = np.mod(utc_h + self.lons / 15.0, 24.0).astype(np.float32)
        ang = (2.0 * math.pi / 24.0) * (local_h - 12.0)
        sin_h = np.sin(ang)
        cos_h = np.cos(ang)
        night = np.clip(-cos_h, 0.0, 1.0)
        day = np.clip(cos_h, 0.0, 1.0)

        doy = float((valid_hour / 24.0) % 365.2425)
        cos_d = math.cos(2.0 * math.pi * doy / 365.2425)

        wind = fields[self.keep, 4]
        sky = fields[self.keep, 7]
        clear = np.clip(1.0 - np.nan_to_num(sky, nan=50.0) / 100.0, 0.0, 1.0)
        calm = np.exp(-np.clip(np.nan_to_num(wind, nan=8.0), 0.0, 40.0) / 6.0).astype(np.float32)
        wind_norm = np.clip(np.nan_to_num(wind, nan=8.0) / 12.0, 0.0, 2.0).astype(np.float32)
        rad_calm = clear * calm

        c = self.coef_t
        raw = (
            c[0] * (self.tpi6 * night * rad_calm)
            + c[1] * (self.tpi24 * night * rad_calm)
            + c[2] * (self.tpi6 * night)
            + c[3] * (self.tpi6 * day)
            + c[4] * (self.rough * night * calm)
            + c[5] * (self.rough * day * clear)
            + c[6] * (self.sx * (-sin_h) * clear * day)
            + c[7] * (self.sy * clear * day)
            + c[8] * (self.sy * clear * day * (-cos_d))
            + c[9] * (self.coast * night)
            + c[10] * (self.coast * day)
            + c[11] * (self.coast * day * clear)
            + c[12] * (self.coast * night * cos_d)
            + c[13] * (self.coast * wind_norm * cos_h)
        )
        dt = np.clip(raw * self.taper, -self.clamp_f, self.clamp_f).astype(np.float32)
        fields[self.keep, 0] = np.clip(fields[self.keep, 0] + dt, -85.0, 132.0)
        fields[self.keep, 1] = np.minimum(fields[self.keep, 1], np.minimum(fields[self.keep, 0], 93.0))
        return fields


class MarineV1Companion:
    """Verified Pacific moored-buoy forecast applied strictly offshore (0.0 CONUS land change)."""

    MS_TO_MPH = 2.23693629

    def __init__(
        self, folder: Path, info: dict, report: dict, index: tuple[np.ndarray, np.ndarray],
        *, pacific_shadow: bool = False,
    ) -> None:
        import json
        import torch
        from scipy.ndimage import distance_transform_edt

        from . import buoys, extended_grid
        from .marine_interpolation import pacific_distance
        from .domain import grid, mask
        from .marine_forecast import MarineForecaster

        self.info = info
        self.report = report
        self.pressure_radius_km = float(report["pressure_radius_km"])
        sel = json.loads((folder / "selection.json").read_text())
        self.pac_ids = list(sel["stations"].keys())
        all_keys = list(buoys.STATIONS.keys())
        self.pac_col_idx = [all_keys.index(k) for k in self.pac_ids]
        pac_latlon = np.array([sel["stations"][k] for k in self.pac_ids], dtype=np.float32)

        self.models: list[MarineForecaster] = []
        for seed in ("303", "498"):
            net = MarineForecaster(pac_latlon)
            state = torch.load(folder / f"member-{seed}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(state, strict=True)
            self.models.append(net.eval())
        self._torch = torch

        lon_g, lat_g = grid()
        m_full = mask()
        protected = np.zeros_like(m_full)
        lon_active = lon_g[index].astype(np.float64)
        lat_active = lat_g[index].astype(np.float64)
        if pacific_shadow:
            protected[extended_grid.INNER] = extended_grid.core.mask()
            dist_active = pacific_distance(
                m_full, extended_grid.terrain(), protected, lon_g, lat_g
            )[index]
            off_mask = dist_active > 0
        else:
            # Keep the r36c geometry until the Pacific replay clears verification.
            protected[extended_grid.INNER] = True
            elev = np.load(extended_grid.ELEVATION, allow_pickle=False, mmap_mode="r")
            land = protected | (np.nan_to_num(elev, nan=0.) > 1.)
            dist_active = (distance_transform_edt(~land) * 3.)[index]
            off_mask = (dist_active > 0.) & (lon_active < -120.)
        self.off_idx = np.flatnonzero(off_mask)
        self.dist_km = dist_active[self.off_idx]

        # Equirectangular km around Pacific buoy centroid (matches verify/LOBO geometry)
        lat0 = float(pac_latlon[:, 0].mean())
        lon0 = float(pac_latlon[:, 1].mean())
        cos0 = float(np.cos(np.radians(lat0)))
        self.sites_km = np.column_stack(
            ((pac_latlon[:, 1] - lon0) * 111.2 * cos0, (pac_latlon[:, 0] - lat0) * 111.2)
        ).astype(np.float64)
        self.cells_km = np.column_stack(
            ((lon_active[self.off_idx] - lon0) * 111.2 * cos0, (lat_active[self.off_idx] - lat0) * 111.2)
        ).astype(np.float64)
        self.forecast: np.ndarray | None = None
        self.active_buoys = 0

    def prepare(self, raw_buoys: np.ndarray, now: int) -> int:
        """Forecast F00-F18 at reporting Pacific moorings from the 27h raw NDBC window."""
        from . import marine_forecast as marine

        if len(self.off_idx) == 0 or raw_buoys.shape[0] != marine.HISTORY:
            self.forecast = None
            return 0
        pac = raw_buoys[:, self.pac_col_idx]  # (27, 14, 5): PRES, ATMP, DEWP, u, v
        arr = np.stack((pac[..., 0], pac[..., 3], pac[..., 4], pac[..., 1]), axis=-1)[None].astype(np.float32)
        features, last = marine.history_features(arr, np.array([now], dtype=np.int64))
        self.active_buoys = int(np.isfinite(last[0, :, 0]).sum())
        if self.active_buoys < 3:
            self.forecast = None
            return self.active_buoys
        with self._torch.inference_mode():
            x = self._torch.from_numpy(features)
            delta = self._torch.stack([m(x) for m in self.models]).mean(0).numpy()
        self.forecast = marine.restore(delta, last)[0]  # (19, 14, 3): PRES_hPa, u_ms, v_ms
        return self.active_buoys

    def apply(self, fields: np.ndarray, h: int) -> np.ndarray:
        """Blend offshore Pacific buoy forecast (h in 0..18). CONUS land is untouched (0.0 diff)."""
        from .marine_interpolation import offshore

        if self.forecast is None or not (0 <= h < len(self.forecast)) or len(self.off_idx) == 0:
            return fields
        sub = fields[self.off_idx]
        # Background: FART surface channel 6 is (mslp_hpa - 1000.0)
        bg = np.column_stack(
            (1000.0 + sub[:, 6], sub[:, 2] / self.MS_TO_MPH, sub[:, 3] / self.MS_TO_MPH)
        ).astype(np.float64)
        out = offshore(
            self.sites_km,
            self.forecast[h].astype(np.float64),
            self.cells_km,
            self.dist_km,
            bg,
            pressure_radius_km=self.pressure_radius_km,
        )
        if not np.isfinite(out).all():
            return fields
        fields[self.off_idx, 6] = np.clip(out[:, 0] - 1000.0, -70.0, 75.0).astype(np.float32)
        u_mph = (out[:, 1] * self.MS_TO_MPH).astype(np.float32)
        v_mph = (out[:, 2] * self.MS_TO_MPH).astype(np.float32)
        fields[self.off_idx, 2] = u_mph
        fields[self.off_idx, 3] = v_mph
        spd = np.hypot(u_mph, v_mph)
        fields[self.off_idx, 4] = spd
        fields[self.off_idx, 5] = np.maximum(fields[self.off_idx, 5], spd)
        return fields


class MSLPCompanion:
    """Verified 100% obs-only Synoptic MSLP Specialist modifying ONLY channel 6 (F01..F60)."""

    BANDS = (
        ("1-3", 1, 3),
        ("4-12", 4, 12),
        ("13-24", 13, 24),
        ("25-36", 25, 36),
        ("37-48", 37, 48),
        ("49-60", 49, 60),
    )

    def __init__(self, folder: Path, info: dict, report: dict) -> None:
        import json
        import torch

        from . import buoys
        from .archive import catalog
        from .mslp_specialist import load_mslp_checkpoint, load_nqg_core
        from .neural_qg import NeuralQGAnalyzer
        from .records import FORECAST_HOURS, coordinates, target_ids

        self.folder = folder
        self.info = info
        self.report = report
        self._torch = torch
        blend_cfg = json.loads((folder / "blend.json").read_text())
        self.weights_by_band = {k: float(v) for k, v in blend_cfg["weights_by_band"].items()}
        lw = np.zeros(len(FORECAST_HOURS), dtype=np.float32)
        for name, lo, hi in self.BANDS:
            lw[(FORECAST_HOURS >= lo) & (FORECAST_HOURS <= hi)] = self.weights_by_band[name]
        lw[0] = 0.0
        self.lead_weights = lw

        sites = catalog()
        self.coords = coordinates(sites["surface"])
        self.radios = coordinates(sites["balloons"])
        self.buoy_coords = np.array(
            [[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32
        )
        # Crucial: base_series station axis is in `target_ids` order, NOT raw catalog order!
        self.q_ids = target_ids(sites["surface"])
        self.normals = np.load(folder / "normals.npy", allow_pickle=False).astype(np.float32)
        self.mslp_normals = np.load(folder / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
        with np.load(folder / "alt_cal.npz", allow_pickle=False) as z:
            self.alt_a = z["alt_a"].astype(np.float32)
            self.alt_b = z["alt_b"].astype(np.float32)

        self.nqg, _ = load_nqg_core(folder / "nqg.pt", device="cpu")
        self.use_arctic = info["kind"] == "mslp_v2"
        self.as_coords = None
        self.ar_coords = None
        if self.use_arctic:
            from . import arctic

            a_meta = arctic.load_stations()
            self.as_coords = np.array(
                [[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32
            )
            self.ar_coords = np.array(
                [[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32
            )
            self.analyzer = NeuralQGAnalyzer(
                np.concatenate((self.coords[:, :2], self.as_coords[:, :2]), axis=0),
                np.concatenate((self.radios[:, :2], self.ar_coords[:, :2]), axis=0),
                buoy_lonlat=self.buoy_coords[:, :2],
                grid=self.nqg.grid,
            )
        else:
            self.analyzer = NeuralQGAnalyzer(
                self.coords[:, :2],
                self.radios[:, :2],
                buoy_lonlat=self.buoy_coords[:, :2],
                grid=self.nqg.grid,
            )
        self.sample_q = self.analyzer.make_extra_sample(self.coords[self.q_ids, :2])
        self.models = [
            load_mslp_checkpoint(
                folder / f"member-{k}.pt",
                self.normals,
                self.coords,
                self.radios,
                self.mslp_normals,
                self.alt_a,
                self.alt_b,
                device="cpu",
                arctic_surf_coords=self.as_coords,
                arctic_raob_coords=self.ar_coords,
            )[0]
            for k in (1, 2, 3)
        ]

    def apply(
        self,
        window,
        base_series: np.ndarray,
        raw_buoys: np.ndarray | None,
        now: int,
        *,
        refresh: bool = True,
    ) -> tuple[np.ndarray, dict]:
        from . import buoys
        from .mslp_specialist import build_arctic_features, rollout_nqg_stations
        from .network import batch
        from .observations import LEVELS
        from .records import FORECAST_HOURS
        from .synoptic_net import extract_buoy_windows

        torch = self._torch
        issues = np.asarray(window.hours, dtype=np.int64)
        if raw_buoys is not None:
            b_win = extract_buoy_windows(raw_buoys, now - buoys.SPAN, issues)
            n_buoys = int(np.isfinite(raw_buoys[-3:, :, 0]).any(axis=0).sum())
        else:
            b_win = np.full(
                (len(issues), len(buoys.LAGS), buoys.SITES, buoys.CHANNELS),
                np.nan, dtype=np.float32,
            )
            n_buoys = 0

        # NeuralQGCore 3-hourly rollout from strictly causal F00/past lags (0, -3h, -6h)
        s0_h = window.surface[:, 0].astype(np.float32)
        sm3 = window.surface[:, 2].astype(np.float32)
        sm6 = window.surface[:, 3].astype(np.float32)
        i500, i850 = LEVELS.index(500), LEVELS.index(850)
        u0 = window.upper[:, 0].astype(np.float32)
        um1 = window.upper[:, 1].astype(np.float32)
        b0, bm3, bm6 = b_win[:, 0], b_win[:, 1], b_win[:, 2]

        as_x_t = ar_x_t = None
        arctic_info = {}
        if self.use_arctic:
            from . import arctic

            if refresh:
                pacific = getattr(self, "pacific", None)
                if pacific is not None and pacific.arctic.exception() is None:
                    a_surf, a_raob, arctic_info = pacific.arctic.result()
                else:
                    a_surf, a_raob, arctic_info = arctic.recent(now)
            else:
                a_surf = np.full((arctic.SPAN, len(self.as_coords), len(arctic.SURF_CHANNELS)), np.nan, np.float32)
                a_raob = np.full((3, len(self.ar_coords), len(arctic.RAOB_LEVELS), len(arctic.RAOB_CHANNELS)), np.nan, np.float32)
                arctic_info = {"surface_sites": len(self.as_coords), "surface_live": 0, "raob_sites": len(self.ar_coords), "raob_live": 0}
            # Merge mslp with altimeter for NeuralQGCore-v2 (matches training _merge_mslp_alt)
            _m = lambda m, a: np.where(np.isfinite(m), m, a).astype(np.float32)
            _cat = lambda c, a: np.concatenate((c.astype(np.float32), a.astype(np.float32)), axis=1)
            # Last rows of a_surf are [-1]=now, [-4]=now-3h, [-7]=now-6h, etc.
            def _as_lag(lag_h: int) -> np.ndarray:
                row = a_surf[-1 - lag_h]
                return np.broadcast_to(row[None], (len(issues), *row.shape)).copy()
            a0, a3, a6, a12, a24 = _as_lag(0), _as_lag(3), _as_lag(6), _as_lag(12), _as_lag(24)
            ar0 = np.broadcast_to(a_raob[0][None], (len(issues), *a_raob[0].shape)).copy()
            ar1 = np.broadcast_to(a_raob[1][None], (len(issues), *a_raob[1].shape)).copy()
            as_win = np.stack((a0, a6, a12, a24), axis=1)
            ar_win = np.stack((ar0, ar1), axis=1)
            as_x_np, ar_x_np = build_arctic_features(as_win, ar_win)
            as_x_t = torch.from_numpy(as_x_np)
            ar_x_t = torch.from_numpy(ar_x_np)

            s0_g, ctx_g = self.analyzer.build_inputs(
                _cat(_m(s0_h[:, :, 6] + 1000.0, s0_h[:, :, 7] + 1000.0), _m(a0[:, :, 0], a0[:, :, 1])),
                _cat(_m(sm3[:, :, 6] + 1000.0, sm3[:, :, 7] + 1000.0), _m(a3[:, :, 0], a3[:, :, 1])),
                _cat(_m(sm6[:, :, 6] + 1000.0, sm6[:, :, 7] + 1000.0), _m(a6[:, :, 0], a6[:, :, 1])),
                _cat(s0_h[:, :, 0], a0[:, :, 2]),
                _cat(sm3[:, :, 0], a3[:, :, 2]),
                _cat(s0_h[:, :, 1], a0[:, :, 3]),
                _cat(u0[:, :, i500, 4], ar0[:, :, 0, 0]),
                _cat(um1[:, :, i500, 4], ar1[:, :, 0, 0]),
                _cat(u0[:, :, i850, 4], ar0[:, :, 1, 0]),
                _cat(um1[:, :, i850, 4], ar1[:, :, 1, 0]),
                _cat(u0[:, :, i500, 2], ar0[:, :, 0, 1]),
                _cat(u0[:, :, i500, 3], ar0[:, :, 0, 2]),
                buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
                buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
            )
        else:
            s0_g, ctx_g = self.analyzer.build_inputs(
                s0_h[:, :, 6] + 1000.0, sm3[:, :, 6] + 1000.0, sm6[:, :, 6] + 1000.0,
                s0_h[:, :, 0], sm3[:, :, 0], s0_h[:, :, 1],
                u0[:, :, i500, 4], um1[:, :, i500, 4],
                u0[:, :, i850, 4], um1[:, :, i850, 4],
                u0[:, :, i500, 2], u0[:, :, i500, 3],
                buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
                buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
            )
        knots_q = rollout_nqg_stations(
            self.nqg, self.analyzer, s0_g, ctx_g, issues, torch.device("cpu"),
            sample_cfg=self.sample_q,
        )
        bat = batch(window, FORECAST_HOURS)
        b_t = torch.from_numpy(b_win.astype(np.float32))
        q_t = torch.from_numpy(self.q_ids)
        k_t = torch.from_numpy(knots_q)
        with torch.inference_mode():
            pred_sum = None
            for m in self.models:
                p = m(bat, b_t, q_t, k_t, arctic_surf_x=as_x_t, arctic_raob_x=ar_x_t)[0].numpy()[:, 1:61]
                pred_sum = p if pred_sum is None else pred_sum + p
        spec_q = (pred_sum / len(self.models)).astype(np.float32)
        if not np.isfinite(spec_q).all():
            raise ValueError("Non-finite output from MSLPCompanion")

        out = base_series.copy()
        w = self.lead_weights[1:61][None, :, None]
        blended = (1.0 - w) * out[:, 1:61, :, 6] + w * spec_q
        out[:, 1:61, :, 6] = np.clip(blended, -70.0, 75.0).astype(np.float32)
        meta = {
            "version": self.info["version"],
            "kind": self.info["kind"],
            "members": len(self.models),
            "buoys_live": n_buoys,
            "arctic": arctic_info,
            "weights_by_band": self.weights_by_band,
        }
        return out, meta


def observing_sites(data: np.ndarray, now: int) -> list[dict]:
    """Locate reports at their registered cells and record observation age at launch."""
    reg, points, _ = ground.inventory()
    return [
        {
            "id": reg[j][1],
            "state": reg[j][0],
            "lon": round(float(points[j, 0]), 4),
            "lat": round(float(points[j, 1]), 4),
            "age": int(data[j, 5]) + now % ground.STEP,
            "depth_in": round(float(np.expm1(data[j, 0])), 2),
        }
        for j in np.flatnonzero(np.isfinite(data[:, 0]))
    ]


@dataclass
class Block:
    """One bounded set of cells, including the fitted running snow history."""

    cells: slice
    environment: precip.Environment | None = None
    weather: np.ndarray | None = None
    land: tuple[np.ndarray, ...] | None = None
    path: snowpack.PathFeatures | None = None


class Conditions:
    """Consume the same unmodified core fields as during historical evaluation."""

    def __init__(
        self, release: Release, points: np.ndarray, reference: np.ndarray, elevation: np.ndarray,
        *, block_size: int = 65536, qpf: QPFCompanion | QPFFastCompanion | None = None,
        gusts: GustCompanion | GustFastCompanion | None = None, residual: SurfaceResponseCompanion | None = None,
        snow_fast: SnowFast | None = None,
    ) -> None:
        self.release = release
        self.elev = elevation
        self.points = points
        self.reference = reference
        self.block_size = block_size
        self.qpf = qpf
        self.qpf_rate: np.ndarray | None = None
        self.wet_day_enabled = False
        self.wet_distribution: np.ndarray | None = None
        self.wet_lead: int | None = None
        self.gusts = gusts
        self.residual = residual
        self.snow_fast = snow_fast
        self._na3_phys_traj: np.ndarray | None = None
        self._na3_knot_leads: tuple[int, ...] | None = None
        self._na3_idx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._na3_wts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def set_na3_physics(self, phys_traj: np.ndarray | None, na3_grid, knot_leads=None) -> None:
        """Register precomputed `NeuralAtmos-v3` `(K, 14, NY, NX)` physics for QPF/gust specialists."""
        if phys_traj is None or na3_grid is None or knot_leads is None:
            self.clear_na3_physics()
            return
        nx, ny = int(na3_grid.nx), int(na3_grid.ny)
        col, row = na3_grid.project(self.points[:, 0], self.points[:, 1])
        cx = np.clip(col, 0.0, float(nx - 1)).astype(np.float32)
        cy = np.clip(row, 0.0, float(ny - 1)).astype(np.float32)
        x0 = np.floor(cx).astype(np.int32)
        y0 = np.floor(cy).astype(np.int32)
        x1 = np.minimum(x0 + 1, nx - 1)
        y1 = np.minimum(y0 + 1, ny - 1)
        wx = (cx - x0).astype(np.float32)
        wy = (cy - y0).astype(np.float32)
        self._na3_idx = (y0 * nx + x0, y0 * nx + x1, y1 * nx + x0, y1 * nx + x1)
        self._na3_wts = (
            (1.0 - wx) * (1.0 - wy),
            wx * (1.0 - wy),
            (1.0 - wx) * wy,
            wx * wy,
        )
        self._na3_phys_traj = np.asarray(phys_traj, dtype=np.float16)
        self._na3_knot_leads = tuple(int(k) for k in knot_leads)

    def clear_na3_physics(self) -> None:
        self._na3_phys_traj = None
        self._na3_knot_leads = None
        self._na3_idx = None
        self._na3_wts = None

    def _sample_na3_phys_hour(self, h: int) -> np.ndarray | None:
        if self._na3_phys_traj is None or self._na3_knot_leads is None or self._na3_idx is None or self._na3_wts is None:
            return None
        from .refl_gen_v3 import interp_phys_knots

        p_interp = interp_phys_knots(self._na3_phys_traj, self._na3_knot_leads, float(h))
        n_ch = p_interp.shape[0]
        flat = np.ascontiguousarray(p_interp, dtype=np.float32).reshape(n_ch, -1)
        i00, i10, i01, i11 = self._na3_idx
        w00, w10, w01, w11 = self._na3_wts
        n_pts = len(i00)
        out = np.empty((n_pts, n_ch), dtype=np.float32)
        step = max(int(self.block_size), 65536)
        for start in range(0, n_pts, step):
            end = min(start + step, n_pts)
            sl = slice(start, end)
            out[sl] = (
                flat[:, i00[sl]].T * w00[sl, None]
                + flat[:, i10[sl]].T * w10[sl, None]
                + flat[:, i01[sl]].T * w01[sl, None]
                + flat[:, i11[sl]].T * w11[sl, None]
            )
        return out

    def start(self, now: int, surface: np.ndarray, raw: np.ndarray | None) -> None:
        self.now = now
        self.echo_counts: dict[str, int] = {}
        self.predicted = self.initial = self.qpf_rate = None
        self.wet_distribution = None
        self.wet_lead = None
        self.snow = []
        r = self.release
        self.intensity = r.precip.info["products"] if r.precip else []
        if raw is not None and r.snow:
            self.snow = list(r.snow.info["products"])
            if r.water:
                self.snow.append("weasd")
        self.blocks: list[Block] = []
        use_environment = r.precip or r.gusts or r.residual or r.phase
        if not (use_environment or self.snow or (raw is not None and r.ground)):
            return
        for i in range(0, len(self.points), self.block_size):
            a = slice(i, i + self.block_size)
            b = Block(a)
            if raw is not None:
                if r.snow:
                    # Release the one-use sparse matrices after interpolation.
                    seed = snowpack.Layout(self.points[a]).initial(raw, surface, now)
                    b.path = snowpack.PathFeatures(seed)
                if r.ground:
                    b.land = tuple(x[0] for x in ground_response.project(self.points[a], raw[None]))
            if use_environment:
                env = precip.Environment(self.points, self.reference, selection=a)
                b.weather = env.initial(surface[None, 0])
                del env.local
                b.environment = env
            self.blocks.append(b)

    def apply(
        self, h: int, core: np.ndarray, upper: np.ndarray, *, radar: np.ndarray | None = None,
        history: tuple[ThreadPoolExecutor, Future | None] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Form a background forecast and snow layers before radar and satellite updates."""
        r = self.release
        self.predicted = None
        self.qpf_rate = None
        self.wet_distribution = None
        self.wet_lead = None
        self.phase = None
        if h == 0:
            self.initial = core
        if self.initial is None:
            raise ValueError(f"Missing analysis for {instant(self.now)}")
        if not self.blocks:
            return core, {}
        result = core.copy() if h and (r.precip or r.residual or r.ground) else core
        layers = {}
        n = len(core)
        use_qpf = bool(h and self.qpf is not None and r.precip and self.qpf.FIRST <= h <= self.qpf.LAST)
        need_na3_phys = bool(
            h and (
                (use_qpf and isinstance(self.qpf, QPFNA3FastCompanion))
                or (r.gusts and isinstance(self.gusts, GustNA3FastCompanion))
            )
        )
        phys_h = self._sample_na3_phys_hour(h) if need_na3_phys else None
        if h and r.precip:
            self.predicted = np.empty((n, 8), np.float32)
        if use_qpf:
            self.qpf_rate = np.empty(n, np.float32)
            if self.wet_day_enabled:
                if not isinstance(self.qpf, (QPFFastCompanion, QPFNA3FastCompanion)):
                    raise ValueError("24-hour probabilities need the fast FART precipitation distribution")
                self.wet_distribution = np.empty((n, 3), np.float32)
                self.wet_lead = h
        if h and r.phase:
            predicted = np.empty((n, 3), np.float32)
        if self.snow:
            snow = np.empty((n, 2), np.float32)
        for b in self.blocks:
            a = b.cells
            if b.path is not None:
                features = b.path.append(h, snowpack.weather(core[a], upper[a], self.elev[a]))
                snow[a] = (self.snow_fast or r.snow).predict(features)
                del features
            if not h:
                continue
            adjusted = core[a]
            if b.land is not None:
                adjusted = r.ground.apply(self.now, h, adjusted, self.initial[a], b.land)
            if b.environment is not None:
                x = b.environment.features(
                    np.array([self.now + h]), np.array([h]), core[None], upper[None], b.weather
                )[0]
                # A second slot (None) or a finished history job permits one
                # independent gust block. Copy its inputs and join before
                # advancing the block. The single-slot fallback never queues
                # gust work behind the national history calculation.
                gust_job = None
                if r.gusts:
                    can_overlap = history is not None and (history[1] is None or history[1].done())
                    phys_a = phys_h[a] if phys_h is not None else None
                    if self.gusts is None or not self.gusts.FIRST <= h <= self.gusts.LAST:
                        gust_maps = r.gusts.maps(x)
                    elif isinstance(self.gusts, GustNA3FastCompanion):
                        if can_overlap:
                            gust_job = history[0].submit(self.gusts.maps, x.copy(), r.gusts, phys_a.copy() if phys_a is not None else None)
                        else:
                            gust_maps = self.gusts.maps(x, r.gusts, phys=phys_a)
                    elif can_overlap and isinstance(self.gusts, GustFastCompanion):
                        gust_job = history[0].submit(self.gusts.maps, x.copy(), r.gusts)
                    else:
                        gust_maps = self.gusts.maps(x, r.gusts)
                if r.phase:
                    predicted[a] = r.phase.predict(x)
                if r.residual:
                    adjusted = (
                        self.residual.apply(h, adjusted, x)
                        if self.residual is not None and self.residual.FIRST <= h <= self.residual.LAST
                        else r.residual.apply(h, adjusted, x)
                    )
                if r.precip:
                    prior_a = core[a, precip.PRIOR]
                    self.predicted[a] = r.precip.predict(x, prior_a)
                    if use_qpf and self.qpf_rate is not None and self.qpf is not None:
                        phys_a = phys_h[a] if phys_h is not None else None
                        if self.wet_distribution is not None and isinstance(self.qpf, QPFNA3FastCompanion):
                            self.qpf_rate[a], self.wet_distribution[a] = self.qpf.distribution(x, prior_a, phys=phys_a)
                        elif isinstance(self.qpf, QPFNA3FastCompanion):
                            self.qpf_rate[a] = self.qpf.predict(x, prior_a, phys=phys_a)
                        elif self.wet_distribution is not None and isinstance(self.qpf, QPFFastCompanion):
                            self.qpf_rate[a], self.wet_distribution[a] = self.qpf.distribution(x, prior_a)
                        else:
                            self.qpf_rate[a] = self.qpf.predict(x, prior_a)
                    adjusted, _ = r.precip.update(h, adjusted, self.predicted[a])
                if r.gusts:
                    if gust_job is not None:
                        gust_maps = gust_job.result()
                        del gust_job
                    for key, data in gust_maps.items():
                        if key not in layers:
                            layers[key] = np.empty(n, data.dtype)
                        layers[key][a] = data
                    del gust_maps
                del x
            if result is not core:
                result[a] = adjusted
        if self.snow:
            snow[:, 1] *= 100
            layers.update({key: snow[:, i] for i, key in enumerate(snowpack.PRODUCTS) if key in self.snow})
            if r.water:
                layers["weasd"] = r.water.predict(self.now + h, layers["snow_depth"], self.points)
        if h and r.phase:
            echo = r.phase.echo
            if echo and radar is not None and h <= len(echo.gains):
                self.echo_counts[str(h)] = echo.apply(predicted, h, self.now, core, self.initial, radar)
            self.phase = phase.encode(predicted)
            layers["precip_phase"] = phase.category(self.phase)
        return result, layers

    def probabilities(self, final: np.ndarray) -> dict[str, np.ndarray]:
        """Rainfall thresholds must remain consistent with the final issued forecast."""
        if self.predicted is None or not self.intensity:
            return {}
        p = precip.Precipitation.probabilities(final[:, 10], final[:, 11], self.predicted)
        return {key: p[:, i] * 100 for i, key in enumerate(precip.DIRECT) if key in self.intensity}

    def wet_input(self, h: int, final: np.ndarray) -> np.ndarray:
        """Use final hourly probabilities after all FART-specific surface updates."""
        from .wet_day import water

        if (
            self.wet_lead != h or self.wet_distribution is None
            or self.predicted is None or len(final) != len(self.predicted)
        ):
            raise ValueError("Missing wet-day distribution")
        out = np.empty(len(final), np.float32)
        for i in range(0, len(final), self.block_size):
            a = slice(i, i + self.block_size)
            wet = final[a, 10]
            tails = precip.Precipitation.probabilities(wet, final[a, 11], self.predicted[a])
            out[a] = water(h, wet, tails[:, 1], tails[:, 2], *self.wet_distribution[a].T)
        self.wet_distribution = None
        self.wet_lead = None
        return out
