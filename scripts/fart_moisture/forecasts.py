"""Re-run the frozen national station and upper-air ensembles from causal history.

The grid replay consumes these forecasts. Radar is never read by this module.
The batched path below is checked against the single-issue publication methods.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains import air, arctic, buoys
from pipeline.plains.archive import ROOT
from pipeline.plains.conditions import (
    AirEnsembleCompanion,
    CoreEnsembleCompanion,
    blend_core_series,
)
from pipeline.plains.forecast import Forecaster, constrain
from pipeline.plains.mslp_specialist import build_arctic_features
from pipeline.plains.network import batch
from pipeline.plains.neural_qg import sample_sites
from pipeline.plains.observations import instant
from pipeline.plains.plains_v5 import KNOT_LEADS_V5
from pipeline.plains.records import History, Window
from pipeline.plains.synoptic_net import extract_buoy_windows
from pipeline.plains.train_buoy_graft import _combine_ensemble, _to_device
from pipeline.plains.train_synoptic import _load_buoy_range

LOG = logging.getLogger(__name__)
BASE = ROOT / "releases" / "fart-conus-v2a"
CORE = BASE.parent / "fart-core12-v1"
AIR = BASE.parent / "fart-air-v3"
SHARP = BASE.parent / "fart-refl-gen-v1"
PINS = {
    BASE: "3337194ed3b0501c5163734d33525f615b1de90c05abffa7cbc0e190d6b1fc71",
    CORE: "08b0b9116155e4ccd74cc857b981e3e8fda42dd66f0702ce4c97fb11125ef68d",
    AIR: "377a3977bbcedfe1df10c893ab73f2a20823e85893c35c3fe66cfb4535ce3f59",
    SHARP: "d3ad24690ac30c43cf2027ea09fc125f20fd6c86149476b87e832bd80ee934cf",
}
GRID_PINS = {
    BASE.parent
    / "fart-qpf-fast-v1": "197ac931901809ac8b82d8cf0696bf6813059c711f07d4c0be7e74e718575118",
    BASE.parent
    / "fart-response-fast-v1": "c270e078d5c9efe264dd1aa83807e37e0f05866e5f79d20b9f93418d6b77dcab",
    BASE.parent
    / "fart-terrain-v2b": "e795051edd3eb3deb7772c3bb6fb111c0b958ae78cdf0e2a9dfce25122622a7c",
}


def sha(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check(folder: Path) -> dict:
    path = folder / "manifest.json"
    if sha(path) != (PINS | GRID_PINS)[folder]:
        raise ValueError(f"Wrong manifest for {folder}")
    info = json.loads(path.read_bytes())
    for name, digest in info["files"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Invalid release file {folder / name}")
    return info


class Inputs:
    """Read only the supplied observation years. Never fetch live observations."""

    def __init__(self, lo: int, hi: int) -> None:
        start = ((lo - 72) // 12) * 12
        self.hist = History.load(start, hi)
        self.ar, self.sonde, _ = arctic.history(start, hi + 1)
        self.b, self.first = _load_buoy_range(instant(start).year, instant(hi).year)

    def marine(self, issues: np.ndarray, lag: int) -> np.ndarray:
        i = issues - self.first - 1 - lag
        valid = (i >= 0) & (i < len(self.b))
        return np.where(
            valid[:, None, None], self.b[i.clip(0, len(self.b) - 1)], np.nan
        )

    def windows(self, hours: np.ndarray) -> tuple:
        w = self.hist.inputs(hours)
        i = hours - self.hist.start
        j = (i - 2) // 12
        if i.min() < 48 or j.min() < 2:
            raise ValueError("Missing input observations")
        return (
            w,
            self.ar[i[:, None] - [0, 3, 6, 12, 24]],
            self.sonde[j[:, None] - [0, 1, 2]],
            extract_buoy_windows(self.b, self.first, hours),
        )


def qg_fields(
    data: Inputs,
    w: Window,
    surf: np.ndarray,
    sondes: np.ndarray,
    core: CoreEnsembleCompanion,
) -> tuple:
    """Match the publication pressure analysis, including the reporting lag."""

    def merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(a), a, b).astype(np.float32)

    def cat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.concatenate([a, b], axis=1).astype(np.float32)

    def pressure(s: int, i: int) -> np.ndarray:
        return cat(
            merge(w.surface[:, s, :, 6] + 1000.0, w.surface[:, s, :, 7] + 1000.0),
            merge(surf[:, i, :, 0], surf[:, i, :, 1]),
        )

    b0, b3, b6 = [data.marine(w.hours, lag) for lag in (0, 3, 6)]
    return core.analyzer_v2.build_inputs(
        pressure(0, 0),
        pressure(2, 1),
        pressure(3, 2),
        cat(w.surface[:, 0, :, 0], surf[:, 0, :, 2]),
        cat(w.surface[:, 2, :, 0], surf[:, 1, :, 2]),
        cat(w.surface[:, 0, :, 1], surf[:, 0, :, 3]),
        cat(w.upper[:, 0, :, 3, 4], sondes[:, 0, :, 0, 0]),
        cat(w.upper[:, 1, :, 3, 4], sondes[:, 1, :, 0, 0]),
        cat(w.upper[:, 0, :, 1, 4], sondes[:, 0, :, 1, 0]),
        cat(w.upper[:, 1, :, 1, 4], sondes[:, 1, :, 1, 0]),
        cat(w.upper[:, 0, :, 3, 2], sondes[:, 0, :, 0, 1]),
        cat(w.upper[:, 0, :, 3, 3], sondes[:, 0, :, 0, 2]),
        buoy_mslp=b0[:, :, 0],
        buoy_mslp_m3=b3[:, :, 0],
        buoy_mslp_m6=b6[:, :, 0],
        buoy_t_c=b0[:, :, 1],
        buoy_td_c=b0[:, :, 2],
    )


class Frozen:
    def __init__(self, device: str) -> None:
        self.device = torch.device(device)
        check(BASE)
        self.base = Forecaster([BASE / f"member-{i}.pt" for i in (1, 2, 3)])
        self.core = CoreEnsembleCompanion(CORE, check(CORE), {})
        self.upper = air.AirBlend.load(BASE / "air.pt")
        self.companion = AirEnsembleCompanion(AIR, check(AIR), {})
        self.q = self.core.q.to(self.device)
        for model in (
            self.base.models
            + self.core.models
            + self.upper.models
            + self.companion.models
        ):
            model.to(self.device)
        self.core.nqg.to(self.device)
        for cfg in (self.core.s_cfg_q, self.core.r_cfg):
            for key, value in cfg.items():
                cfg[key] = value.to(self.device)

    @torch.inference_mode()
    def predict(self, data: Inputs, issues: np.ndarray, leads: np.ndarray) -> tuple:
        if not (leads[0] == 0 and np.all(np.diff(leads) > 0) and leads[-1] <= 60):
            raise ValueError("Include F00 and sort the requested hours")
        w, surf, balloons, bw = data.windows(issues)
        core, device = self.core, self.device
        as_np, ar_np = build_arctic_features(surf[:, [0, 2, 3, 4]], balloons[:, :2])
        s0, ctx = qg_fields(data, w, surf, balloons, core)

        def tensor(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(a).to(device)

        traj = core.nqg(tensor(s0), tensor(ctx), tensor(issues), KNOT_LEADS_V5)
        sk = sample_sites(traj, core.s_cfg_q).permute(0, 1, 3, 2).contiguous()
        rk = sample_sites(traj, core.r_cfg).permute(0, 1, 3, 2).contiguous()
        a_s, a_r, b = map(tensor, (as_np, ar_np, bw))
        bat = _to_device(batch(w, leads), device)
        out = [m(bat, self.q) for m in self.base.models]
        for model, flag in zip(core.models, core.is_v5):
            if flag:
                out.append(
                    model(bat, b, self.q, sk, rk, arctic_surf_x=a_s, arctic_raob_x=a_r)
                )
            else:
                out.append(model(bat, b, self.q))
        surface = torch.stack([v[0] for v in out]).cpu().numpy()
        upper = torch.stack([v[1] for v in out]).cpu().numpy()
        base = _combine_ensemble(surface[:3])
        analysis = w.surface[:, 0][:, self.base.ids][:, :, [0, 1, 2, 3, 4, 5, 6, 9, 10]]
        base[:, 0, :, :9] = np.where(np.isfinite(analysis), analysis, base[:, 0, :, :9])
        blended = blend_core_series(
            constrain(base), _combine_ensemble(surface[3:]), core.lead_weights[leads]
        )
        weight = np.float32(core.anchor_weight)
        orig = (1 - weight) * upper[:3].mean(0) + weight * upper[3:].mean(0)
        ax = tuple(t.to(device) for t in air.inputs(w, gradients=True))
        air_models = self.upper.models + self.companion.models
        members = torch.stack([m(*ax) for m in air_models]).cpu().numpy()
        n = len(self.upper.models)
        alpha = self.companion.channel_weights
        alt = members[:n].mean(0) * (1 - alpha) + members[n:].mean(0) * alpha
        profiles = air.combine(
            orig, alt, w.age, self.upper.coef, self.upper.gains, self.upper.thermal
        )
        # Separate within-member disagreement from the mean moisture deficit.
        # The spread is diagnostic. A learned error distribution is fitted later.
        self.spread = np.stack(
            [(u[..., 0] - u[..., 1]).std(0) for u in (upper, members)], axis=-1
        )
        if not np.isfinite(blended).all():
            raise ValueError("Nonfinite fields")
        return blended, orig, profiles

    @torch.inference_mode()
    def reference(self, data: Inputs, hour: int) -> tuple:
        """Direct live blend, substituting observations at the byte-source boundary."""
        if self.device.type != "cpu":
            raise ValueError("Run the reference on CPU")
        issues = np.array([hour])
        w, _, sondes, _ = data.windows(issues)
        i = hour - data.hist.start
        marine = np.stack(
            [data.marine(issues, k)[0] for k in reversed(range(buoys.SPAN))]
        )
        ar = data.ar[i - arctic.SPAN + 1 : i + 1]
        base, anchors = self.base.predict(w)
        with (
            patch.object(buoys, "recent", return_value=(marine, {})),
            patch.object(arctic, "recent", return_value=(ar, sondes[0], {})),
        ):
            fields, orig, _ = self.core.blend(w, base, anchors, hour, refresh=True)
        return fields, orig, self.companion.predict(w, orig, self.upper)


def benchmark(device: str, count: int, steps: int, compare: bool) -> None:
    hours = np.arange(count, dtype=np.int64) * 16 + 485002
    history = Inputs(hours[0].item(), hours[-1].item())
    leads = np.r_[0, np.arange(61 - steps, 61)]
    frozen = Frozen(device)
    for i in range(3):
        start = time.monotonic()
        actual = frozen.predict(history, hours, leads)
        LOG.info(
            "Batch %d %s at %d leads, %.3f s per launch",
            count,
            device,
            steps,
            (time.monotonic() - start) / count,
        )
    if compare:
        cpu = frozen if device == "cpu" else Frozen("cpu")
        for j in {0, count - 1}:
            expected = cpu.reference(history, int(hours[j]))
            for i, (a, b) in enumerate(zip(actual, expected)):
                diff = np.abs(a[j] - (b[0, leads] if i == 0 else b[0]))
                LOG.info(
                    "Reference %d field %d average %.7g max %.7g",
                    j,
                    i,
                    diff.mean(),
                    diff.max(),
                )
                LOG.info("Max at %s", np.unravel_index(diff.argmax(), diff.shape))
                if not np.isfinite(diff).all() or diff.max() > 0.3:
                    raise ValueError("Review reference mismatch")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    benchmark(args.device, args.count, args.steps, args.compare)
