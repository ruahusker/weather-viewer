"""Replay a target-only change using the original development map operators.

Read only prediction-side inputs and signed forecasts. Before issuing, replay
the frozen regional adjustment on the old full-branch map. Screen for changes
in any protected cell or event. Verification is a separate command.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive
from scripts.fart_unified import (
    alternatives,
    dry_diagnosis,
    forecast,
    formation_maps,
    history_maps,
    polar_fit,
    polar_predict,
    portable_model,
    region_maps,
    region_preds,
    trio_maps,
    trio_score,
    verification,
    window_maps,
)

LOG = logging.getLogger(__name__)
REGIONAL = {
    "extra": "d747d90b535422c6c8200fe49000f547e1c21f8c65cb8c4ebfe3ab3835cf2b2f",
    "fit": "6fde3ba9e94cc7fda9519c8bb9edd99c07881d1624e344cc2dd6d0bea4102c71",
    "triplets": "f4d8aa2e1538b22853c110e5a16bfb20122b02eb6bced69db25752d191a00414",
}


def recipe(group: str, model: str, pre: str) -> dict:
    return {
        "module": digest(Path(__file__)),
        "code": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                polar_fit,
                polar_predict,
                forecast,
                formation_maps,
                history_maps,
                portable_model,
                portable_model.motion_amount,
                portable_model.nearby_flow,
                portable_model.motion_maps,
                region_maps,
                region_preds,
                alternatives,
                trio_maps,
                trio_score,
            )
        },
        "region": REGIONAL[group],
        "history": history_maps.PRIOR[group],
        "control_maps": dry_diagnosis.PINS[group],
        "base": alternatives.FULL[group],
        "weights": model,
        "probabilities": pre,
        "name": polar_fit.NAME,
    }


def check(old: np.ndarray, replay: np.ndarray) -> float:
    """Allow float32 library differences only when event masks agree."""
    if (
        old.shape != replay.shape
        or old.dtype != np.float32
        or replay.dtype != np.float32
        or not np.isfinite(old).all()
        or not np.isfinite(replay).all()
    ):
        raise ValueError("Different control geometry")
    peak = float(np.abs(old - replay).max())
    if peak > 0.00002 or any(
        not np.array_equal(old >= cut, replay >= cut) for cut in (5, 20, 35)
    ):
        raise ValueError(f"Control not reproduced {peak}")
    return peak


class Drawing:
    def __init__(self, root: Path, g: str):
        self.region = region_maps.Reader(root, g, REGIONAL[g])
        self.history = history_maps.Forecasts(root, g)
        self.original = alternatives.Full(root, g)
        self.source = (
            formation_maps.Drawing(root, g)
            if g != "triplets"
            else trio_maps.Inputs(root, region_preds.WEATHER)
        )
        self.home = window_maps.folder(root, g, dry_diagnosis.CONTROL)
        self.control = archive.read(self.home / "receipt.json", dry_diagnosis.PINS[g])
        self.issues = self.region.issues
        self.daily = g == "triplets"
        self.idx = region_preds.NAMES.index("scale")
        if self.issues != self.history.issues or self.issues != sorted(
            map(int, self.control["files"])
        ):
            raise ValueError("Different roster of launch hours")

    def setup(self, t: int) -> tuple:
        row, p, q = self.region.get(t)
        history, old = self.history.get(t)
        if not all(
            np.array_equal(getattr(history, k), getattr(row, k))
            for k in ("b", "h", "s", "mask")
        ):
            raise ValueError("Unmatched reference")
        row.m = self.original.get(row)
        z = p[:, self.idx]
        regional = q[:, self.idx]
        frozen = trio_score.additional(self.home, self.control, t, row)
        peak = check(frozen, portable_model.adjust(row, old, z, regional))
        if self.daily:
            launch, mask, w, noise = self.source.load(t)
            if (
                not np.array_equal(mask, row.mask)
                or not np.array_equal(launch.leads, row.h)
                or not np.array_equal(launch.sites, row.s)
            ):
                raise ValueError("Timing snapshots changed")
        else:
            launch = self.source.source.inputs.get(t)
            w, noise = self.source.weather(t, row)
            if not np.array_equal(launch.leads, row.h) or not np.array_equal(
                launch.sites, row.s
            ):
                raise ValueError("Different weather clocks")
        return row, old, z, regional, launch, w, noise, peak


def issue(root: Path, g: str, model: str, pin: str) -> str:
    home = polar_predict.folder(root, g)
    rec = archive.read(home / "receipt.json", pin)
    if archive.read(home / "method.json", rec["method"]) != polar_predict.method(
        g, model
    ):
        raise ValueError("Unexpected probabilities")
    src = Drawing(root, g)
    if src.issues != sorted(map(int, rec["files"])):
        raise ValueError("Missing probabilities")
    models = polar_predict.networks(root, model, False)
    renderer = formation_maps.replay.Generator("mps")
    name = polar_fit.NAME
    writer = window_maps.Writer(root, g, name, recipe(g, model, pin), src.issues)
    peak = 0.0
    for j, t in enumerate(src.issues, 1):
        row, old, z, q, launch, w, noise, drift = src.setup(t)
        peak = max(peak, drift)
        pred, _ = forecast.execute(models, launch, "mps")
        p = pred[:, 0]
        polar_predict.read(home, rec, launch, p)
        row.m = formation_maps.draw(renderer, row, p.astype("f"), launch.data, w, noise)
        v = portable_model.adjust(row, old, z, q)
        writer.save(row, v)
        if j in (1, len(src.issues)) or j % 10 == 0:
            LOG.info(
                "%s paired maps %d/%d, control difference %.9g dBZ",
                g,
                j,
                len(src.issues),
                peak,
            )
    return writer.finish()


def verify(root: Path, g: str, model: str, pre: str, pin: str, workers: int) -> None:
    if g == "triplets":
        raise ValueError("Use the existing paired timing evaluator")
    key = polar_fit.NAME
    home = window_maps.folder(root, g, key)
    expected = {**window_maps.policy(g, key), "recipe": recipe(g, model, pre)}
    locked = verification.lock(root, g, home, pin, expected)
    verification.verify(root, g, {key: locked}, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("g", choices=REGIONAL)
    p.add_argument("model")
    p.add_argument("pre")
    p.add_argument("--verify")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    a = p.parse_args()
    if a.verify:
        verify(a.root, a.g, a.model, a.pre, a.verify, a.workers)
    else:
        LOG.info("Private maps %s", issue(a.root, a.g, a.model, a.pre))
