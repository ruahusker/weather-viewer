"""Locate losses of new raw echoes through the private continental trial.

Replay the same clock, noise, guide and downstream rules. Only count
individual 3 km cells within the original raw set at the named threshold.
No observations after launch and no alteration of the forecast recipe.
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
from scripts.fart_unified import continental_attribution as att
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_rank as cr
from scripts.fart_unified import continental_report as report
from scripts.fart_unified import continental_run as run

LOG = logging.getLogger(__name__)


def describe(x: np.ndarray) -> list:
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite probabilities")
    return np.quantile(x, [0, 0.25, 0.50, 0.75, 0.95, 1]).tolist() if len(x) else []


def trace(m: np.ndarray, t: int, raw: np.ndarray, gates: dict, stages: dict) -> dict:
    """Count against the same raw cohort, including possible reappearances."""
    if (
        m.dtype != bool
        or t not in (5, 20, 35)
        or not stages
        or raw.shape != m.shape
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Invalid initial mask")
    start = m & (raw >= t)
    old = start
    result = {"raw": int(start.sum())}
    for key, v in gates.items():
        if v.dtype != bool or v.shape != start.shape:
            raise ValueError("Invalid gate")
        result[key] = int((start & v).sum())
    for key, v in stages.items():
        if v.shape != start.shape or not np.isfinite(v).all():
            raise ValueError("Invalid intermediate")
        now = start & (v >= t)
        result[key] = int(now.sum())
        result[key + "_return"] = int((now & ~old).sum())
        old = now
    return result


def study(
    state: run.Replay,
    h: int,
    row: dict,
    fine: np.ndarray,
    z: np.ndarray,
    parts: tuple,
    history: list,
    paired: dict,
) -> dict:
    b, _, prior, weight, sc, _, _ = parts
    valid = state.data.area
    wx = state.data.features(h, state.radar)
    p, q, r = state.model.predict(wx, valid, h)
    if any(
        run.fingerprint(v) != row["details"][k] for k, v in (("rank", p), ("area", q))
    ):
        raise ValueError("Different regional model")
    values, prob = draw.expanded(r["full"], valid)
    strength, guide = draw.draft.guidance(values)
    del values
    tempered = draw.draft.render.temper(tuple(v[ci.EDGE] for v in guide), weight, 0.56)
    channels, field = draw.draft.render.condition(fine, prior, h, tempered)
    sharp = state.sharp
    sample, n, k = draw.sample(
        sharp.model, channels, sc, z, field[0], sharp.stride, sharp.batch_size
    )
    raw = np.full_like(b, draw.gen.CLEAR_DBZ)
    raw[ci.EDGE] = np.where(sharp.mask, draw.clean(sample), draw.gen.CLEAR_DBZ)
    opened = np.zeros_like(valid)
    opened[ci.EDGE] = (field[0] > 0) & (weight == 0) & sharp.mask
    if (int(opened.sum()), n, k) != tuple(
        row["details"][s] for s in ("new_support", "active", "tiles")
    ) or np.any(opened & ~valid):
        raise ValueError("Different candidate set")
    del channels, field, tempered, sample, guide
    step = np.array([h])
    v = valid[None]
    moderated = draw.tendency.moderate(
        strength[None],
        draw.budget.coverage(b[None], v, 5.0),
        draw.support(wx)[None],
        "trend",
    )
    blend = draw.tendency.blend
    blended = blend.interpolate(b[None], raw[None], moderated, v, step, "central")
    wide = draw.allocation.regional(prob[None], v)
    fixed, stats = draw.allocation.resolve(
        b[None], blended, prob[None], wide, v, step, "fixed"
    )
    if not np.array_equal(fixed[0], draw.fixed(b, raw, strength, prob, wx, valid, h)):
        raise ValueError("Divergent trace")
    placement, mild, count = cr.refine(b, fixed[0], valid, h, p, q)
    half = draw.serialized(draw.half(tuple(history), b, count, valid, h), b, valid, h)
    mix = draw.allocation.METHODS["fixed"][0]
    score = (1 - mix) * prob + mix * wide[0]
    floor = float(stats[0][4])
    active = floor - draw.allocation.WIDTH / 2
    lo, hi, _ = blend.RECIPES["central"]
    a = float(blend.ramp(step)[0])
    gates = {
        "above_low": moderated[0] > lo,
        "above_high": moderated[0] >= hi,
        "alloc_possible": score > active,
        "both_possible": (moderated[0] > lo) & (score > active),
    }
    stages = {
        "blended": blended[0],
        "fixed": fixed[0],
        "placement": placement,
        "mild": mild,
        "count": count,
        "half": half,
    }
    core = np.zeros_like(valid)
    core[ci.EDGE][ci.grid.INNER] = ci.grid.core.mask()
    result = {"lead_ramp": a, "floor": floor, "active": active, "blend": [lo, hi]}
    for region, m in (
        ("opened", opened),
        ("core_opened", opened & core),
        ("existing", valid & ~opened & (b < 5)),
    ):
        d = {}
        for t in (5, 20, 35):
            cohort = m & (raw >= t)
            item = trace(m, t, raw, gates, stages)
            item["already"] = int((cohort & (b >= t)).sum())
            item["levels"] = {
                k: describe(x[cohort])
                for k, x in (
                    ("dbz", raw),
                    ("confidence", strength),
                    ("adjusted", moderated[0]),
                    ("local", prob),
                    ("combined", score),
                )
            }
            if region == "opened":
                original = paired["opened"][str(t)]
                if (
                    item["raw"] != original["raw_support"]
                    or int(((half >= t) & m).sum() - int(((b >= t) & m).sum()))
                    != original["paired_add"] - original["paired_drop"]
                ):
                    raise ValueError("Previous attribution differs")
            d[str(t)] = item
        result[region] = d
    return result


@torch.inference_mode()
def process(root: Path, pin: str, attribution: str, issued: Path) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder, _, rows = report.load(root, pin)
    report.check_rows(rows)
    expected = json.loads((folder.parent / "issued.json").read_bytes())
    path = folder / "attribution.json"
    ref = folder / "attribution-method.json"
    if run.identity(issued / ci.STAMP) != expected or digest(path) != attribution:
        raise ValueError("Unknown inputs")
    check = json.loads(path.read_bytes())
    method = json.loads(ref.read_bytes())
    if (
        digest(ref) != check["method"]
        or method["audit"] != pin
        or method["code"] != digest(Path(att.__file__))
    ):
        raise ValueError("Unknown matched method")
    spec = freeze(
        folder / "stages-method.json",
        {
            "audit": pin,
            "code": digest(Path(__file__)),
            "attribution": attribution,
            "quantile": [0, 0.25, 0.50, 0.75, 0.95, 1],
        },
    )
    state = run.Replay(root, issued)
    history = []
    results = {}
    for h in range(run.START, 61):
        fine, z = state.inputs(h)
        if h in att.PREVIOUS or h in run.CONTROL:
            parts = att.reference(state, h, fine, z)
            if h in run.CONTROL:
                outcome = study(
                    state, h, rows[h], fine, z, parts, history, check["studies"][str(h)]
                )
                results[str(h)] = outcome
                LOG.info(
                    "F%02d %s",
                    h,
                    {k: v for k, v in outcome["opened"]["20"].items() if k != "levels"},
                )
            history = [*history[-1:], parts[0]]
            del parts
        del fine, z
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Archive changed")
    return freeze(folder / "stages.json", {"method": spec, "studies": results})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("attribution")
    parser.add_argument("--issued", type=Path, default=Path("data/plains/grids"))
    args = parser.parse_args()
    LOG.info(
        "Stage receipt %s", process(args.root, args.pin, args.attribution, args.issued)
    )
