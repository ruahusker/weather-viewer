"""Measure an exact work reduction on the fixed private 10Z national replay.

The alternate draw contributes only where both positive blend ramps can be
nonzero. Never crop the generator's conditioning, inputs, noise or prior.
Mask only its per-cell output support. Include the neighbors needed to
decide whether a small weak echo survives connected-component cleanup.
Require equality before rounding and check all published-precision digests.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    allocation,
    blend,
)
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_run as run
from scripts.fart_unified import portable_boundaries as reference
from scripts.fart_unified import portable_national as full

LOG = logging.getLogger(__name__)
HALO = 11
# Include the immediate boundary of both ramps and roundoff around it.
EPS = 1e-4


def neighborhood(points: np.ndarray) -> np.ndarray:
    """An eight-connected component of size at least 12 has 12 cells within 11 steps."""
    if points.ndim != 2 or points.dtype != bool:
        raise ValueError("Need a 2D selection")
    return (
        cv2.dilate(
            points.astype("u1"),
            np.ones((2 * HALO + 1,) * 2, "u1"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )


def needed(
    b: np.ndarray, valid: np.ndarray, q: np.ndarray, p: np.ndarray, h: int
) -> np.ndarray:
    """Upper bound. Discounting in tendency.moderate is bounded above by max(q,.13)."""
    mix, limit = allocation.METHODS["fixed"]
    lo = blend.RECIPES["central"][0]
    if (
        not 16 <= h <= 60
        or limit
        or not b.shape == valid.shape == q.shape == p.shape
        or valid.dtype != bool
        or any(not np.isfinite(v).all() for v in (q, p, b))
    ):
        raise ValueError("Only the fixed private F16-60 allocation")
    wide = allocation.regional(p[None], valid[None])[0]
    rank = (1 - mix) * p + mix * wide
    cut = 0.20 + 0.05 * allocation.render.smooth((36.0 - h) / 15.0)
    return (
        valid & (b < 35) & (q >= lo - EPS) & (rank >= cut - allocation.WIDTH / 2 - EPS)
    )


def trimmed(
    sharp: draw.gen.ReflGenCompanion,
    h: int,
    fine: np.ndarray,
    z: np.ndarray,
    raw: np.ndarray,
    wx: np.ndarray,
    b: np.ndarray,
    valid: np.ndarray,
) -> tuple:
    s = ci.EDGE
    if (
        not np.array_equal(valid[s], sharp.mask)
        or z.shape != sharp.mask.shape
        or int(valid.sum()) != int(sharp.mask.sum())
    ):
        raise ValueError("Unexpected footprint")
    values, prob = draw.expanded(raw, valid)
    q, guide = draw.draft.guidance(values)
    del values
    eligible = needed(b, valid, q, prob, h)
    active = 0
    alt = b
    if eligible.any() and guide[0].any():
        end = draw.instant(ci.ISSUE + h)
        sc = draw.gen.make_scalar_cond(h, 0.0, end.hour, end.timetuple().tm_yday)
        prior = draw.gen.smooth_prior_from_env(*np.moveaxis(fine[..., :3], -1, 0))
        _, w = draw.replay.channel(fine, h, prior)
        del _
        tempered = draw.draft.render.temper(tuple(row[s] for row in guide), w[0], 0.56)
        x, field = draw.draft.render.condition(fine, prior, h, tempered)
        weight = np.where(neighborhood(eligible[s]), field[0], 0.0)
        v, active, _ = draw.sample(
            sharp.model, x, sc, z, weight, sharp.stride, sharp.batch_size
        )
        alt = np.full_like(b, draw.gen.CLEAR_DBZ)
        alt[s] = np.where(sharp.mask, draw.clean(v), draw.gen.CLEAR_DBZ)
    return draw.fixed(b, alt, q, prob, wx, valid, h), {
        "active": active,
        "possible": int(eligible.sum()),
    }


def issue(state: run.Replay, h: int, ref: dict, old: dict, history: tuple) -> tuple:
    fine, z = state.inputs(h)
    b = state.original(h)
    if run.fingerprint(b) != old["original"]["sha"]:
        raise ValueError("Changed original forecast")
    if h < 16:
        return b, {}
    valid = state.data.area
    before = time.perf_counter()
    wx = state.data.features(h, state.radar)
    p, q, raw = state.model.predict(wx, valid, h)
    inputs = state.sharp, h, fine, z, raw["full"], wx, b, valid
    now = time.perf_counter()
    row = {"prepare": now - before}
    predictions = {}
    for name in ("full", "sparse") if h % 2 == 0 else ("sparse", "full"):
        cpu = time.process_time()
        timer = time.perf_counter()
        if name == "full":
            v, stats = draw.pair(state.sharp, ci.ISSUE, h, *inputs[2:], False)
        else:
            v, stats = trimmed(*inputs)
        row[name] = {
            "wall": time.perf_counter() - timer,
            "cpu": time.process_time() - cpu,
            "active": stats["active"],
        }
        predictions[name] = v
    a, m = predictions["full"], predictions["sparse"]
    if run.fingerprint(draw.serialized(a, b, valid, h)) != ref["fixed"]["sha"]:
        raise ValueError("Different original generator")
    row["changed"] = int(np.count_nonzero(a != m))
    row["maximum"] = float(np.max(np.abs(a - m)))
    then = time.perf_counter()
    _, _, x = run.cr.refine(b, m, valid, h, p, q)
    new = full.amount.revise(history, b, x, valid, h)
    row["finish"] = time.perf_counter() - then
    row["matched"] = (
        run.fingerprint(draw.serialized(new, b, valid, h)) == old["new"]["sha"]
    )
    row["accepted"] = row["changed"] == 0 and row["matched"]
    return b, row


@torch.inference_mode()
def main(root: Path, issued: Path) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    base = ci.directory(root)
    if run.identity(issued / ci.STAMP) != archive.read(base / "issued.json"):
        raise ValueError("Unrecognized launch")
    prior = archive.read(base / "matched-v3/audit.json", reference.RERUN)
    meta = archive.read(base / "matched-v3/method.json", prior["method"])
    if meta["sensors"] != json.loads(
        json.dumps(full.model.design(), allow_nan=False)
    ) or meta["code"] != digest(Path(full.__file__)):
        raise ValueError("Different model or replay")
    _, _, rows = full.report.load(root, full.PRIOR)
    out = base / "sparse"
    out.mkdir(exist_ok=True)
    sig = freeze(
        out / "method.json",
        {
            "paired": reference.RERUN,
            "original": full.PRIOR,
            "code": digest(Path(__file__)),
            "halo": HALO,
            "margin": EPS,
        },
    )
    state = run.Replay(root, issued)
    full.model.match_sensors(state.model)
    history = []
    stats = {}
    for h in range(run.START, 61):
        if h < 14:
            state.inputs(h)
            continue
        b, v = issue(
            state, h, rows[h]["maps"], prior["hours"][str(h)]["maps"], tuple(history)
        )
        history = [*history[-1:], b]
        if v:
            LOG.info(
                "F%02d full %d %.3fs sparse %d %.3fs, %d changes, hash %s",
                h,
                v["full"]["active"],
                v["full"]["wall"],
                v["sparse"]["active"],
                v["sparse"]["wall"],
                v["changed"],
                v["matched"],
            )
            stats[str(h)] = v
    if len(stats) != 45:
        raise ValueError("Incomplete timing sample")
    return freeze(
        out / "audit.json",
        {
            "method": sig,
            "hours": stats,
            "accepted": all(r["accepted"] for r in stats.values()),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("issued", type=Path)
    LOG.info("Paired timing %s", main(**vars(p.parse_args())))
