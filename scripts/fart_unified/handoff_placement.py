"""Separate echo area from F03/F04 ranking on already issued national maps.

Match the same valid time, so F03 uses one hour newer information. These
successive hours sample the same weather repeatedly. This is descriptive
and cannot by itself establish why the forecasts changed.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.plains import grids
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import score_live
from scripts.fart_storm import archive, recount
from scripts.fart_unified import handoff_diagnosis as stages
from scripts.fart_unified import handoff_fields as issued

LOG = logging.getLogger(__name__)
PRIOR = tuple(f"20261227{h:02d}" for h in range(4, 13))
TODAY = tuple("20261228" + str(h) for h in range(14, 21))
LIMITS = (5, 20, 35)
PARAMS = {"reflectivity": "composite", "refl_1km": "km"}


def choose(field: np.ndarray, n: int, priority: np.ndarray) -> np.ndarray:
    """Keep the n strongest cells, sharing a fixed order for exact ties."""
    if (
        field.ndim != 1
        or priority.shape != field.shape
        or not np.isfinite(field).all()
        or not 0 <= n <= field.size
    ):
        raise ValueError("Invalid matched area")
    if not n:
        return np.zeros(len(field), bool)
    boundary = np.partition(field, len(field) - n)[len(field) - n]
    result = field > boundary
    k = n - int(result.sum())
    ties = np.flatnonzero(field == boundary)
    result[ties[np.argsort(priority[ties], kind="stable")[:k]]] = True
    return result


def placement(y: np.ndarray, x: np.ndarray, seed: int) -> dict:
    if y.ndim != 2 or x.shape != (2, *y.shape) or np.isinf(y).any():
        raise ValueError("Mismatched grids")
    ok = np.isfinite(y)
    valid = x[:, ok]
    if not np.isfinite(valid).all() or not ok.any():
        raise ValueError("Unpaired coverage")
    support = recount.windows(ok)
    use = ok & (support >= 109)
    if not use.any():
        raise ValueError("Missing neighborhoods")
    size = support[use]
    order = np.random.default_rng(seed).permutation(valid.shape[1])
    truth = y[ok]
    bins = np.digitize(np.vstack([truth, valid]), LIMITS)
    cube = np.bincount(bins[0] * 16 + bins[1] * 4 + bins[2], minlength=64).reshape(
        4, 4, 4
    )
    results = {"bins": cube.tolist()}
    for level in LIMITS:
        y_mask = ok & (y >= level)
        obs = truth >= level
        f = recount.windows(y_mask)[use] / size
        n = int((valid >= level).sum(axis=1).min())
        summary = []
        for field in valid:

            def score(
                prediction: np.ndarray,
                observed: np.ndarray = obs,
                fraction: np.ndarray = f,
            ) -> list:
                mask = np.zeros_like(ok)
                mask[ok] = prediction
                g = recount.windows(mask)[use] / size
                return [
                    len(observed),
                    int(observed.sum()),
                    int(prediction.sum()),
                    int(np.count_nonzero(prediction & observed)),
                    float(2 * (fraction * g).sum()),
                    float((fraction * fraction + g * g).sum()),
                ]

            summary.append([score(field >= level), score(choose(field, n, order))])
        results[str(level)] = summary
    return results


def earlier(root: Path, t: str, k: str, h: int) -> tuple[np.ndarray, str]:
    folder = root.parent / "short"
    receipt = folder / t / "receipt.json"
    r = archive.read(receipt)
    meta = archive.read(folder / t / "run_meta.json", r["grids"]["run_meta.json"])
    valid = datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=UTC) + timedelta(hours=h)
    rendered = r["rendered"][k][h]
    if (
        r["issued"] != t
        or meta["run_id"] != t
        or not meta["is_complete"]
        or not rendered["before_valid"]
        or datetime.fromisoformat(rendered["render"]) >= valid
        or meta["plains"]["refl_gen"]["first"] != 4
        or any(
            digest(folder / t / name) != r["grids"][name]
            for name in ("index.json", k + ".z16")
        )
    ):
        raise ValueError("Different archived forecast")
    return grids.Reader(folder, t)._row(k, h), digest(receipt)


def matched(root: Path, ids: dict, s: str) -> dict:
    home = issued.folder(root)
    if s not in PRIOR + TODAY:
        raise ValueError("Outside the two described weather periods")
    prior = s in PRIOR
    base = root.parent / "truth" if prior else home / "radar"
    p = base / f"radar-{s}.npz"
    when = datetime.strptime(s, "%Y%m%d%H").replace(tzinfo=UTC)
    result = {"observation": digest(p)}
    with np.load(p, allow_pickle=False) as z:
        sites = json.loads(str(z["sites"]))
        if str(z["stamp"]) != s or len(sites) < 65:
            raise ValueError("Missing radar or wrong date")
        result["radars"] = len(sites)
        for name, field in PARAMS.items():
            y = score_live.image(z[field])
            forecasts = []
            proofs = []
            for lead in (3, 4):
                stamp = (when - timedelta(hours=lead)).strftime("%Y%m%d%H")
                if prior:
                    a, proof = earlier(root, stamp, name, lead)
                else:
                    rec = ids[stamp]["fields"][name]["hours"][str(lead)]
                    if datetime.fromisoformat(rec["render"]) >= when:
                        raise ValueError("Late rendering")
                    a = issued.load(home / "issued", ids, stamp, name, lead)
                    proof = rec["sha"]
                proofs.append(proof)
                forecasts.append(score_live.image(a))
            result[name] = {
                "proof": proofs,
                **placement(y, np.stack(forecasts), int(s)),
            }
    return result


def run(root: Path, last: int = 16, extra: str | None = None) -> str:
    if last not in range(16, 20) or (last > 18 and not extra):
        raise ValueError("Choose an available paired period")
    ids = stages.inputs(root, extra)
    times = PRIOR + TODAY[: last - 13]
    rows = {}
    for s in times:
        rows[s] = matched(root, ids, s)
        LOG.info("Matched %s", s)
    return freeze(
        issued.folder(root) / f"placement-{last}.json",
        {
            "source": digest(Path(__file__)),
            "six": stages.SIX,
            "extra": extra,
            "limits": LIMITS,
            "order": ["F03", "F04"],
            "scores": ["raw", "same-area"],
            "cube": ["observed", "F03", "F04"],
            "records": rows,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--last", type=int, default=16)
    parser.add_argument("--extra")
    LOG.info("Placement %s", run(**vars(parser.parse_args())))
