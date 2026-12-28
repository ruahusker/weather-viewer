"""How useful are the earlier forecasts at their wind-transported positions?

Sign the transported fields before verification. Never count the outside of
a 3 km cutout or a trajectory with missing flow as a forecast of clear air.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import surface_scores
from scripts.fart_storm import archive, cases, displacement
from scripts.fart_unified import (
    daily,
    lagged,
    region_preds,
    satellite,
    timing_paths,
    timing_skill,
    transport,
    window_maps,
)

LOG = logging.getLogger(__name__)
FLOWS = ("static", "advect", "reverse")
UNKNOWN = 2
MEASURES = ("coverage", "wet_coverage", "fss33", "csi", "detection", "false_per_1000")


def move(
    b: np.ndarray, h: np.ndarray, s: np.ndarray, mask: np.ndarray, wx: np.ndarray
) -> np.ndarray:
    if (
        len(h) % 3
        or h.ndim != 1
        or not len(h)
        or s.shape != h.shape
        or np.any(np.diff(h.reshape(-1, 3), axis=1) != 1)
        or np.any(s.reshape(-1, 3) != s[::3, None])
        or b.shape != (len(h), 128, 128)
        or mask.shape != b.shape
        or mask.dtype != bool
        or len(wx) != len(h)
    ):
        raise ValueError("Expected adjacent triplets")
    z = lagged.encode(b, mask).reshape(-1, 3, 128, 128)[:, :2]
    out = []
    for k in FLOWS:
        a = transport.ordered(z, wx[2::3], s[2::3], k)
        out.append(np.where(a == lagged.UNKNOWN, UNKNOWN, a >= 80).astype("u1"))
    return np.stack(out, 1)


def policy(group: str) -> dict:
    if group not in timing_paths.CENTER:
        raise ValueError("Private development only")
    return {
        "group": group,
        "control": timing_paths.CENTER[group],
        "forecasts": region_preds.policy(group)["parent"],
        "source": digest(Path(__file__)),
        "methods": list(FLOWS),
        "dependencies": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                region_preds,
                transport,
                transport.f,
                lagged,
                displacement,
                timing_skill,
                timing_paths,
            )
        },
    }


def issue(root: Path, group: str) -> None:
    home = root / "unified" / "steering" / group
    home.mkdir(parents=True, exist_ok=True)
    method = freeze(home / "method.json", policy(group))
    ref = region_preds.parents(root, group)
    files = {}
    start = time.monotonic()
    for j, t in enumerate(ref.issues, 1):
        x, wx = ref.get(t)
        data = move(x.b, x.h, x.s, x.mask, wx)
        pin = hashlib.sha256(np.ascontiguousarray(x.b)).hexdigest()
        path = home / f"{t}.npz"
        if not path.exists():
            with path.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f, method=method, issue=t, baseline=pin, lead=x.h, codes=data
                )
            path.with_suffix(".part").replace(path)
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["method"]) != method
                or int(z["issue"]) != t
                or str(z["baseline"]) != pin
                or not np.array_equal(z["lead"], x.h)
                or not np.array_equal(data, z["codes"])
            ):
                raise ValueError("Changed steering forecast")
        files[str(t)] = digest(path)
        if j in (1, len(ref.issues)) or j % 80 == 0:
            LOG.info(
                "Transported %d/%d in %.1fs",
                j,
                len(ref.issues),
                time.monotonic() - start,
            )
    LOG.info(
        "Steering %s", freeze(home / "receipt.json", {"method": method, "files": files})
    )


def score(y: np.ndarray, forecast: np.ndarray, codes: np.ndarray) -> np.ndarray:
    if (
        y.shape != (128, 128)
        or forecast.shape != y.shape
        or codes.shape != (3, 2, 128, 128)
        or codes.dtype != np.uint8
        or np.any(codes > UNKNOWN)
        or np.isinf(y).any()
        or not np.isfinite(forecast).all()
    ):
        raise ValueError("Invalid transported forecasts")
    valid = np.isfinite(y)
    event = valid & (y >= 20)
    counts = np.zeros((2, 2, 4, 8), "d")
    for lag in range(2):
        available = codes[:, lag] != UNKNOWN
        for j in range(2):
            keep = valid & available[: 2 + j].all(0)
            fields = [forecast >= 20, *list(codes[: 2 + j, lag] == 1)]
            for k, a in enumerate(fields):
                counts[lag, j, k, :2] = valid.sum(), event.sum()
                counts[lag, j, k, 2:] = displacement.counts(event, a, keep)
    return counts


def rates(v: np.ndarray) -> np.ndarray:
    all_cells, all_wet, n, wet, b, h, c, e = np.moveaxis(v, -1, 0)

    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.full_like(a, np.nan, dtype="d"), where=b > 0)

    return np.stack(
        (
            ratio(n, all_cells),
            ratio(wet, all_wet),
            ratio(c, e),
            ratio(h, b + wet - h),
            ratio(h, wet),
            1000 * ratio(b - h, n - wet),
        ),
        -1,
    )


def summarize(values: np.ndarray, tick: np.ndarray) -> dict:
    if (
        len(values) != len(tick)
        or values.shape[1:] != (2, 2, 4, 8)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Missing flow statistics")
    ids, draw = surface_scores.records(tick, draws=8000)
    out = {"scenes": len(tick), "weeks": draw.shape[1]}
    for i in range(2):
        for j, name in enumerate(("forward", "common")):
            v = values[:, i, j, : 3 + j]
            if not np.all(v[:, :, :4] == v[:, :1, :4]):
                raise ValueError("Inconsistent steering support")
            total = v.sum(0)
            point = rates(total)
            by = np.zeros((draw.shape[1], 3 + j, 8), "d")
            np.add.at(by, ids, v)
            d = rates((draw @ by.reshape(len(by), -1)).reshape(len(draw), 3 + j, 8))
            part = {
                "measured": int(total[0, 0]),
                "wet": int(total[0, 1]),
                "reachable": int(total[0, 2]),
                "reachable_wet": int(total[0, 3]),
            }
            for k, method in enumerate(("current", *FLOWS[: 2 + j])):
                part[method] = {
                    label: float(x) if np.isfinite(x) else None
                    for label, x in zip(MEASURES, point[k], strict=True)
                }
            for k in [1, 3] if j else [1]:
                diff = d[:, 2, 2] - d[:, k, 2]
                delta = point[2, 2] - point[k, 2]
                part["vs_" + FLOWS[k - 1]] = {
                    "change": float(delta) if np.isfinite(delta) else None,
                    "interval": surface_scores.bounds(diff),
                }
            out[f"{i + 1}h_{name}"] = part
    return out


def verify(root: Path, group: str, pin: str) -> None:
    home = root / "unified" / "steering" / group
    rec = archive.read(home / "receipt.json", pin)
    if archive.read(home / "method.json", rec["method"]) != policy(group):
        raise ValueError("Unregistered steering study")
    rows, _ = timing_skill.read(root, group)
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    clocks = []
    values = []
    done = set()
    for t, h, y, b, _ in rows:
        path = home / f"{t}.npz"
        if t in done or rec["files"][str(t)] != digest(path):
            raise ValueError("Unknown steering issue")
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["method"]) != rec["method"]
                or int(z["issue"]) != t
                or str(z["baseline"])
                != hashlib.sha256(np.ascontiguousarray(b)).hexdigest()
                or not np.array_equal(z["lead"], h)
            ):
                raise ValueError("Unmatched steering inputs")
            codes = z["codes"]
        distant = daily.distant(t + h, ref).reshape(-1, 3).all(1)
        for lead, far, obs, original, c in zip(
            h[2::3], distant, y[2::3], b[2::3], codes, strict=True
        ):
            values.append(score(obs, original, c))
            clocks.append((t, int(lead), int(far)))
        done.add(t)
    if set(map(str, done)) != set(rec["files"]):
        raise ValueError("Incomplete verification")
    issue, lead, away = np.array(clocks).T
    ticks = issue + lead if group == "triplets" else issue
    result = {
        "forecast": pin,
        "group": group,
        "reference": timing_paths.CENTER[group],
        "code": digest(Path(__file__)),
    }
    a = np.stack(values)
    for key in ("all", "separated") if group == "triplets" else ("all",):
        k = away.astype(bool) if key == "separated" else np.ones(len(lead), bool)
        result[key] = {}
        for name, select in (("late", lead >= 36), ("earlier", lead < 36)):
            m = k & select
            result[key][name] = summarize(a[m], ticks[m])
    LOG.info("Movement %s", freeze(home / "report.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(window_maps.SOURCE))
    ap.add_argument("--verify")
    arg = ap.parse_args()
    cv2.setNumThreads(1)
    if arg.verify:
        verify(arg.root, arg.group, arg.verify)
    else:
        issue(arg.root, arg.group)
