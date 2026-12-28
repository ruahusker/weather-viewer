"""Pair private forecast changes with controls rebuilt from the same inputs.

No verifying data. Distinguish rounding at the display threshold, uncertainty
in the reference reconstruction, weather-only placement and the additional
effect of letting the network seed echoes before drawing. Use the same FART
noise, clock, prior trajectory and forecasting methods as the national audit.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_rank as cr
from scripts.fart_unified import continental_report as report
from scripts.fart_unified import continental_run as run

LOG = logging.getLogger(__name__)
PREVIOUS = (34, 35, 58, 59)


def round_public(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Same final threshold and two decimal rounding as ReflGenCompanion.apply."""
    if x.shape != valid.shape or valid.dtype != bool or not np.isfinite(x).all():
        raise ValueError("Invalid generated reference")
    a = np.around(x, 2).astype("f")
    return np.where(
        valid & (a >= draw.gen.MIN_DBZ),
        np.clip(a, draw.gen.MIN_DBZ, draw.gen.MAX_DBZ),
        draw.gen.CLEAR_DBZ,
    ).astype("f")


def changes(x: np.ndarray, y: np.ndarray, m: np.ndarray, cut: int = 20) -> np.ndarray:
    if (
        x.shape != y.shape
        or m.shape != x.shape
        or m.dtype != bool
        or cut not in (5, 20, 35)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Mismatched reference")
    return ((y >= cut).astype("i1") - (x >= cut).astype("i1")) * m


def compare(d: np.ndarray, r: np.ndarray) -> dict:
    if (
        d.shape != r.shape
        or d.dtype != np.int8
        or r.dtype != np.int8
        or np.any(np.abs(d.astype("i")) > 1)
        or np.any(np.abs(r.astype("i")) > 1)
    ):
        raise ValueError("Unknown change categories")
    a, b = d != 0, r != 0
    return {
        "audit_add": int((d > 0).sum()),
        "audit_drop": int((d < 0).sum()),
        "paired_add": int((r > 0).sum()),
        "paired_drop": int((r < 0).sum()),
        "same": int((a & (d == r)).sum()),
        "opposite": int((d * r < 0).sum()),
        "audit_only": int((a & ~b).sum()),
        "paired_only": int((b & ~a).sum()),
    }


def reference(state: run.Replay, h: int, fine: np.ndarray, noise: np.ndarray) -> tuple:
    valid = state.data.area
    now = ci.instant(ci.ISSUE + h)
    sc = draw.gen.make_scalar_cond(h, 0.0, now.hour, now.timetuple().tm_yday)
    prior = draw.gen.smooth_prior_from_env(*np.moveaxis(fine[..., :3], -1, 0))
    before, weight = draw.replay.channel(fine, h, prior)
    sharp = state.sharp
    sample, n, k = draw.sample(
        sharp.model, before, sc, noise, weight[0], sharp.stride, sharp.batch_size
    )
    result = np.full(ci.SIZE, draw.gen.CLEAR_DBZ, dtype="f")
    result[ci.EDGE] = np.where(sharp.mask, draw.clean(sample), draw.gen.CLEAR_DBZ)
    return round_public(result, valid), result, prior, weight[0], sc, n, k


def study(
    state: run.Replay,
    h: int,
    row: dict,
    fine: np.ndarray,
    z: np.ndarray,
    parts: tuple,
    history: list,
) -> dict:
    base, raw, prior, weight, sc, n, k = parts
    valid = state.data.area
    published = state.original(h)
    clipped = draw.serialized(raw, raw, valid, None)
    details = row["details"]
    if (n, k) != (details["control_active"], details["control_tiles"]) or any(
        int(np.count_nonzero(changes(published, clipped, valid, t)))
        != details[f"reconstruction{t}"]
        for t in (5, 20)
    ):
        raise ValueError("Different archive control")
    weather = state.data.features(h, state.radar)
    p, q, r = state.model.predict(weather, valid, h)
    if run.fingerprint(p) != details["rank"] or run.fingerprint(q) != details["area"]:
        raise ValueError("Rebuilt weather or ranking differs from audit")
    values, prob = draw.expanded(r["full"], valid)
    strength, guide = draw.draft.guidance(values)
    del values
    tempered = draw.draft.render.temper(tuple(v[ci.EDGE] for v in guide), weight, 0.56)
    channels, field = draw.draft.render.condition(fine, prior, h, tempered)
    sharp = state.sharp
    v, active, tiles = draw.sample(
        sharp.model, channels, sc, z, field[0], sharp.stride, sharp.batch_size
    )
    alt = np.full_like(base, draw.gen.CLEAR_DBZ)
    alt[ci.EDGE] = np.where(sharp.mask, draw.clean(v), draw.gen.CLEAR_DBZ)
    new = np.zeros_like(valid)
    new[ci.EDGE] = (field[0] > 0) & (weight == 0) & sharp.mask
    if (
        (active, tiles) != (details["active"], details["tiles"])
        or int(new.sum()) != details["new_support"]
        or int((new & (alt >= 20)).sum()) != details["new_wet"]
    ):
        raise ValueError("Seed change differed")
    revisited = {}

    def result(b: np.ndarray, a: np.ndarray, old: tuple, recheck: bool) -> np.ndarray:
        fixed = draw.fixed(b, a, strength, prob, weather, valid, h)
        placement, mild, count = cr.refine(b, fixed, valid, h, p, q)
        half = draw.half(old, b, count, valid, h)
        if recheck:
            for key, arr in zip(
                run.FORECASTS, (b, fixed, placement, mild, count, half), strict=True
            ):
                check = draw.serialized(arr, b, valid, h)
                if run.fingerprint(check) != row["maps"][key]["sha"]:
                    raise ValueError(f"Audit map {key} changed")
        return draw.serialized(half, b, valid, h)

    old = tuple(state.original(t) for t in (h - 2, h - 1))
    prior_maps = tuple(item[1] for item in history)
    if h >= draw.revival.START and tuple(item[0] for item in history) != (h - 2, h - 1):
        raise ValueError("Earlier control missing")
    actual = result(published, alt, old, True)
    paired = result(base, alt, prior_maps, False)
    no_seed = result(base, raw, prior_maps, False)
    inside = np.zeros_like(valid)
    inside[ci.EDGE][ci.grid.INNER] = ci.grid.core.mask()
    for scope, m in [("all", valid), ("inside", inside), ("opened", new)]:
        summary = {}
        for t in (5, 20, 35):
            delta = changes(published, actual, m, t)
            matched = changes(base, paired, m, t)
            added = changes(no_seed, paired, m, t)
            summary[str(t)] = {
                **compare(delta, matched),
                "legacy_rounding": int(np.count_nonzero(changes(base, clipped, m, t))),
                "reference_mismatch": int(
                    np.count_nonzero(changes(published, base, m, t))
                ),
                "seed_add": int((added > 0).sum()),
                "seed_drop": int((added < 0).sum()),
                "without_seed": int(np.count_nonzero(changes(base, no_seed, m, t))),
                "matching_seed_additions": int(((added > 0) & (matched > 0)).sum()),
                "raw_support": int((m & (alt >= t)).sum()),
            }
        revisited[scope] = summary
    return revisited


@torch.inference_mode()
def process(root: Path, pin: str, issued: Path) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder, _, rows = report.load(root, pin)
    report.check_rows(rows)
    expected = json.loads((folder.parent / "issued.json").read_bytes())
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Issued control unavailable")
    spec = freeze(
        folder / "attribution-method.json",
        {
            "audit": pin,
            "code": digest(Path(__file__)),
            "controls": list(run.CONTROL),
            "prior": list(PREVIOUS),
            "reader": digest(Path(report.__file__)),
        },
    )
    state = run.Replay(root, issued)
    history = []
    studies = {}
    for h in range(run.START, 61):
        fine, z = state.inputs(h)
        if h in PREVIOUS or h in run.CONTROL:
            parts = reference(state, h, fine, z)
            if h in run.CONTROL:
                findings = study(state, h, rows[h], fine, z, parts, history)
                studies[str(h)] = findings
                LOG.info("F%02d matched %s", h, findings["all"]["20"])
            history = [*history[-1:], (h, parts[0])]
            del parts
        del fine, z
        if h % 10 == 0:
            LOG.info("Advanced through F%02d", h)
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Issued reference changed")
    return freeze(folder / "attribution.json", {"method": spec, "studies": studies})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--issued", type=Path, default=Path("data/plains/grids"))
    args = parser.parse_args()
    LOG.info("Paired reconstruction %s", process(args.root, args.pin, args.issued))
