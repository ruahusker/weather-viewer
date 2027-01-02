"""Matched water-only Pacific verification. Account for unknown observations.

Every additive statistic retains its launch, site and lead. Score *after*
applying the protected coastal blend. Report the usual false-alarm ratio as
well as the historical FART convention that ignores weak observed echoes.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import pacific_echo as echo
from scripts.r38_windows import CENTERS, OBS, Radar, issue_hour, labels, layout

LOG = logging.getLogger(__name__)
ARMS = ("r36c", "r37", "r38")
EVENTS = (5, 20, 35, 45)
BANDS = {"total": (1, 18), "early": (1, 3), "middle": (4, 12), "late": (13, 18)}
FIELDS = (
    "valid",
    "wet",
    "fcst",
    "hit",
    "clear",
    "false_clear",
    "left",
    "trail",
    "start",
    "found",
    "gap",
    "filled",
    "churn",
    "obs_churn",
    "joint",
    "num15",
    "den15",
    "num33",
    "den33",
    "num81",
    "den81",
    "equal_num",
    "equal_den",
    "spatial_cross",
    "spatial_forecast",
    "spatial_observed",
)
INDEX = {k: i for i, k in enumerate(FIELDS)}
SIZES = (5, 11, 27)


@dataclass(frozen=True)
class Match:
    stamp: str
    dbz: np.ndarray
    obs: Radar
    raw: np.ndarray
    water: np.ndarray
    evidence: np.ndarray | None = None


def launch(root: Path, stamp: str, run: str, *, fixed: bool = False) -> Match:
    """Check time alignment. No prediction-dependent selection is allowed."""
    if int(stamp[:4]) <= 2025:
        with np.load(root / "truth" / f"{stamp}.npz") as f:
            if int(f["issue"]) != issue_hour(stamp):
                raise ValueError("Bad radar time")
            radar = Radar(f["dbz"], f["ceiling"], f["distance"], f["times"])
    else:
        full = labels(root, stamp)
        radar = Radar(
            full.dbz[:, :, 16:-16, 16:-16], full.ceiling, full.distance[OBS], full.times
        )
    with np.load(root / "controls" / f"{stamp}.npz") as f:
        if (
            int(f["issue"]) != issue_hour(stamp)
            or tuple(f["arms"]) != ARMS[:2]
            or not np.array_equal(f["t0"], radar.times[0])
        ):
            raise ValueError("Wrong control time")
        dbz = f["dbz"].astype("f") / 100.0
    if fixed:
        with np.load(root / "fixed" / run / f"{stamp}.npz") as f:
            if int(f["issue"]) != issue_hour(stamp) or not np.array_equal(
                f["t0"], radar.times[0]
            ):
                raise ValueError("Wrong fixed decoder time")
            raw = f["dbz"].astype("f") / 100.0
            if raw.shape != dbz[:, 0].shape:
                raise ValueError("Unexpected direct forecasts")
        return Match(stamp, dbz, radar, raw, layout()[6][OBS].astype("f"))
    with np.load(root / "probability" / run / f"{stamp}.npz") as f:
        if int(f["issue"]) != issue_hour(stamp) or not np.array_equal(
            f["start"][1], radar.times[0]
        ):
            raise ValueError("Wrong candidate time")
        raw = f["prob"].astype("f")
        support = f.get("evidence", None)
    return Match(stamp, dbz, radar, raw, layout()[6][OBS].astype("f"), support)


def with_support(
    a: Match,
    strength: float,
    *,
    distribution: bool = False,
    rank: bool = False,
    bandwise: bool = False,
    placement: tuple = (),
) -> np.ndarray:
    if placement:
        from pipeline.plains.pacific_placement import allocate

        if a.evidence is None or not distribution or strength or rank or bandwise:
            raise ValueError("Invalid placement inputs")
        return allocate(a.raw, a.evidence, placement)
    if not strength and not rank and not bandwise:
        return a.raw
    if a.evidence is None:
        raise ValueError("No evidence")
    from pipeline.plains.pacific_structure import localize

    return localize(
        a.raw,
        a.evidence,
        strength,
        distribution=distribution,
        rank=rank,
        bandwise=bandwise,
    )


def candidate(a: Match, settings: echo.Settings) -> np.ndarray:
    raw = with_support(
        a,
        settings.structure,
        distribution=settings.response == "distribution",
        rank=settings.rank,
        bandwise=settings.bandwise,
        placement=settings.placement,
    )
    return np.stack(
        [
            echo.compose(
                i + 1, b[ARMS.index(settings.background)], a.water, p, settings
            )
            for i, (b, p) in enumerate(zip(a.dbz, raw, strict=True))
        ]
    )


def box(x: np.ndarray, size: int) -> np.ndarray:
    """Window sum without crossing a site or time boundary."""
    flat = x.reshape(-1, *x.shape[-2:])
    # Metal hosts include OpenCV 5 builds with a 128-channel ceiling.
    if len(flat) > 128:
        return np.concatenate(
            [box(flat[i : i + 128], size) for i in range(0, len(flat), 128)]
        ).reshape(x.shape)
    batch = np.ascontiguousarray(flat.transpose(1, 2, 0), dtype="f")
    y = cv2.boxFilter(
        batch, -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    return y.reshape(batch.shape).transpose(2, 0, 1).reshape(x.shape)


def gaps(wet: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """Clear pixel flanked by wet returns along any of four axes, 9–60 km.

    A segment can be flanked only by observed returns from its own site.
    Check opposing rays separately, so the two distances may differ.
    """
    gap = np.zeros_like(wet, dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 14 if dy * dx else 20
        ray = np.zeros((2 * n + 1, 2 * n + 1), np.uint8)
        k = np.arange(3, n + 1)
        ray[n + k * dy, n + k * dx] = 1
        x = np.ascontiguousarray(
            wet.reshape(-1, *wet.shape[-2:]).transpose(1, 2, 0), dtype=np.uint8
        )
        pos = cv2.dilate(x, ray, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        neg = cv2.dilate(
            x, ray[::-1, ::-1], borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        gap |= (
            (pos & neg)
            .reshape(x.shape)
            .transpose(2, 0, 1)
            .reshape(wet.shape)
            .astype(bool)
        )
    return gap & clear


def counts(a: np.ndarray) -> np.ndarray:
    return a.sum((-1, -2), dtype=np.float64)


def spatial_terms(f: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> tuple:
    """Center 33 km fractions on each site's observed footprint in each hour.

    This measures association *within* a storm, without giving the forecast
    a target area or breaking ties using the verifying coverage. Both arrays
    are zero off the shared valid centers. Pool sums, not site correlations.
    """
    n = counts(mask).clip(1)
    p = counts(f) / n
    q = counts(obs) / n
    a = (f - p[..., None, None].astype("f")) * mask
    b = (obs - q[..., None, None].astype("f")) * mask
    return counts(a * b), counts(a * a), counts(b * b)


def equal_area(
    forecast: np.ndarray,
    valid: np.ndarray,
    wet: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    size: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagnostic only. Compare ranked placement at equal site-hour coverage.

    Select the highest forecast dBZ over the observed footprint, using the
    observed wet count only. For ties at the cutoff, integrate exactly over
    uniform selections without replacement instead of favoring any location.
    Return the expected FSS numerator and denominator. Dry frames have no
    information about placement here, but count in all ordinary scores.
    """
    shp = valid.shape[:-2]
    fc = forecast.reshape(-1, *valid.shape[-2:])
    ok = valid.reshape(fc.shape)
    need = counts(wet).astype(int).reshape(-1)
    use = np.flatnonzero(need > 0)
    num = np.zeros(len(fc))
    den = num.copy()
    if not len(use):
        return num.reshape(shp), den.reshape(shp)
    values = fc[use]
    mask = ok[use]
    k = need[use]
    cut = np.array(
        [np.partition(x[m], -j)[-j] for x, m, j in zip(values, mask, k, strict=True)]
    )
    high = (values > cut[:, None, None]) & mask
    ties = (values == cut[:, None, None]) & mask
    total = counts(ties)
    frac = ((k - counts(high)) / total)[:, None, None].astype("f")
    total = total[:, None, None].astype("f")
    w = weights.reshape(fc.shape)[use]
    ref = target.reshape(fc.shape)[use]
    local = box(ties, size)
    mean = (box(high, size) + local * frac) * w
    var = local * frac * (1 - frac) * (total - local) / (total - 1).clip(1) * w**2
    num[use] = 2 * counts(mean * ref)
    den[use] = counts(ref**2 + mean**2 + var)
    return num.reshape(shp), den.reshape(shp)


def verify(obs: Radar, predictions: np.ndarray, *, near: bool = False) -> np.ndarray:
    """[hour, site, threshold, model, statistic] sufficient statistics."""
    m = obs.dbz
    if predictions.shape[1:] != m[1:].shape or not np.isfinite(predictions).all():
        raise ValueError("Forecast shape mismatch or invalid forecasts")
    nt, ns = m.shape[0] - 1, m.shape[1]
    out = np.empty((nt, ns, len(EVENTS), len(predictions), len(FIELDS)), float)
    for j, k in enumerate(EVENTS):
        valid = m > -100
        if near:
            valid &= obs.distance[None] <= 90
        if k >= 35:
            top = obs.ceiling[..., None, None]
            valid &= ~((top < k) & (m >= top))
        o = valid & (m >= k)
        v, wet = valid[1:], o[1:]
        clear = v & (m[1:] < 5)
        vacated = o[:-1] & clear
        started = (m[:-1] < 5) & valid[:-1] & wet
        gap = gaps(wet, clear) if k < 35 else np.zeros_like(clear)
        paired = valid[:-1] & v
        obs_churn = paired & (o[:-1] != wet)
        fs = []
        for n in SIZES:
            norm = box(v, n)
            w = ((norm >= n * n * 0.25) & v) / norm.clip(1.0)
            q = box(wet, n) * w
            fs.append((n, w, q))
        for i, pred in enumerate(predictions):
            called = (pred >= k) & v
            previous = np.concatenate([o[:1], called[:-1]])
            stats = [
                counts(v),
                counts(wet),
                counts(called),
                counts(called & wet),
                counts(clear),
                counts(called & clear),
                counts(vacated),
                counts(called & vacated),
                counts(started),
                counts(started & called),
                counts(gap),
                counts(called & gap),
                counts(paired & (previous != called)),
                counts(obs_churn),
                counts(paired),
            ]
            for n, w, q in fs:
                r = box(called, n) * w
                stats.extend([2 * counts(r * q), counts(q * q + r * r)])
                if n == 11:
                    spatial = spatial_terms(r, q, w > 0)
            _, w, q = fs[1]
            stats.extend(equal_area(pred, v, wet, w, q))
            stats.extend(spatial)
            out[:, :, j, i] = np.stack(stats, -1)
    return out


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def compute(stats: np.ndarray) -> dict[str, np.ndarray]:
    v = {k: stats[..., i] for k, i in INDEX.items() if i < stats.shape[-1]}
    spatial = {}
    if "spatial_observed" in v:
        p, q, c = (v["spatial_" + k] for k in ("forecast", "observed", "cross"))
        spatial["centered_fss33"] = ratio(2 * c, p + q)
        spatial["corr33"] = ratio(c, np.sqrt(p * q))
    t = v["hit"]
    n = v["fcst"]
    f = v["false_clear"]
    return {
        "valid": v["valid"],
        "events": v["wet"],
        "hits": t,
        "forecasts": n,
        "detection": ratio(t, v["wet"]),
        "far": ratio(n - t, n),
        "far_clear": ratio(f, t + f),
        "false_per_1000": 1000 * ratio(f, v["clear"]),
        "csi": ratio(t, v["wet"] + n - t),
        "coverage": ratio(n, v["valid"]),
        "frequency": ratio(v["wet"], v["valid"]),
        "trail": ratio(v["trail"], v["left"]),
        "onset": ratio(v["found"], v["start"]),
        "gap_filled": ratio(v["filled"], v["gap"]),
        "gap_cells": v["gap"],
        "churn": ratio(v["churn"], v["joint"]),
        "obs_churn": ratio(v["obs_churn"], v["joint"]),
        "equal_fss33": ratio(v["equal_num"], v["equal_den"]),
        **spatial,
        **{f"fss{s}": ratio(v[f"num{s}"], v[f"den{s}"]) for s in (15, 33, 81)},
    }


def pick(a: np.ndarray, lo: int, hi: int, site: int | None = None) -> np.ndarray:
    y = a[:, lo - 1 : hi]
    if site is not None:
        y = y[:, :, site : site + 1]
    return y.sum((1, 2))


def numbers(arr: np.ndarray) -> list:
    return [round(float(v), 7) if np.isfinite(v) else None for v in arr]


def summary(a: np.ndarray, boot: int = 0) -> dict:
    """a is [initialization, threshold, model, stat], resample whole launches."""
    agg = compute(a.sum(0))
    result = {
        str(k): {name: numbers(v[j]) for name, v in agg.items()}
        for j, k in enumerate(EVENTS)
    }
    if boot:
        rng = np.random.default_rng(380127)
        counts = rng.multinomial(len(a), np.ones(len(a)) / len(a), size=boot)
        samples = compute(np.tensordot(counts, a, axes=1))
        for j, k in enumerate(EVENTS):
            cis = {}
            for name in (
                "fss33",
                "equal_fss33",
                "centered_fss33",
                "corr33",
                "detection",
                "far",
                "far_clear",
                "false_per_1000",
                "trail",
                "gap_filled",
                "onset",
                "csi",
            ):
                if name not in samples:
                    continue
                u = samples[name][:, j]
                paired = []
                for i in range(2):
                    d = u[:, 2] - u[:, i]
                    d = d[np.isfinite(d)]
                    paired.append(
                        numbers(np.quantile(d, [0.025, 0.975]))
                        if len(d)
                        else [None, None]
                    )
                cis[name] = paired
            result[str(k)]["change_ci95"] = cis
    return result


def aggregate(
    rows: list[dict], a: np.ndarray, close: np.ndarray, boot: int = 2000
) -> dict:
    output = {
        "arms": list(ARMS),
        "origins": [row["stamp"] for row in rows],
        "n": len(rows),
        "sites": {},
        "hours": {},
    }
    keep = np.ones(len(rows), bool)
    for name, data, sel in [
        ("all", a, keep),
        ("near", close, keep),
        ("low", a, np.array([r["low"] for r in rows])),
        ("calendar", a, np.array([r["calendar"] for r in rows])),
    ]:
        if not sel.any():
            continue
        sub = {"n": int(sel.sum())}
        for tag, (lo, hi) in BANDS.items():
            sub[tag] = summary(pick(data[sel], lo, hi), boot if name == "all" else 0)
        output[name] = sub
    for i, site in enumerate(CENTERS):
        output["sites"][site] = {
            tag: summary(pick(a, l, h, i)) for tag, (l, h) in BANDS.items()
        }
    for h in range(1, 19):
        output["hours"][str(h)] = summary(pick(a, h, h))
    return output


def results(
    root: Path,
    run: str,
    year: int,
    settings: echo.Settings | None,
    dest: Path,
    boot: int,
    allow_partial: bool = False,
) -> dict:
    source = json.loads((root / "obs" / f"origins-{year}.json").read_text())
    fixed = settings is None
    if not fixed:
        if settings.lifetime or settings.transfer:
            raise ValueError("Final intensity calibration requires native verification")
        meta = json.loads((root / "probability" / run / "models.json").read_text())
        if bool(meta.get("distribution")) != (settings.response == "distribution"):
            raise ValueError("Mismatched verification head and calibration")
        if tuple(map(tuple, meta.get("environment", ()))) != settings.environment:
            raise ValueError("Mismatched environmental calibration")
    rows = []
    miss = {}
    scores = []
    near = []
    starts = time.monotonic()
    for row in source:
        stamp = row["stamp"]
        missing = [
            k
            for k in ("controls", f"fixed/{run}" if fixed else f"probability/{run}")
            if not (root / k / f"{stamp}.npz").exists()
        ]
        if missing:
            miss[stamp] = missing
            if (
                not allow_partial
                and all(
                    (root / a / f"{stamp}.npz").exists()
                    for a in ("atmos", "archive/goes")
                )
                and (root / "ncr" / stamp).is_dir()
            ):
                raise ValueError(f"Incomplete evaluation at {stamp}")
            continue
        a = launch(root, stamp, run, fixed=fixed)
        value = a.raw if fixed else candidate(a, settings)
        y = np.concatenate([a.dbz.transpose(1, 0, 2, 3, 4), value[None]])
        scores.append(verify(a.obs, y))
        near.append(verify(a.obs, y, near=True))
        rows.append(row)
        if len(rows) % 10 == 0:
            LOG.info("scored %d in %.1fs", len(rows), time.monotonic() - starts)
    if not rows:
        raise ValueError("No matched launches")
    dest.mkdir(exist_ok=True, parents=True)
    scores = np.stack(scores)
    near = np.stack(near)
    np.savez_compressed(
        dest / "scores.npz",
        scores=scores,
        near=near,
        fields=FIELDS,
        events=EVENTS,
        stamps=[r["stamp"] for r in rows],
    )
    report = aggregate(rows, scores, near, boot)
    report["missing"] = miss
    if fixed:
        report["arms"][-1] = run
    report["settings"] = (
        {"direct": run}
        if fixed
        else {
            "hours": settings.hours,
            "levels": settings.levels,
            "response": settings.response,
            "structure": settings.structure,
            "background": settings.background,
            "handover": settings.handover,
            "moisture": settings.moisture,
            "rank": settings.rank,
            "bandwise": settings.bandwise,
            "core_only": settings.core_only,
            "placement": settings.placement,
            "environment": settings.environment,
        }
    )
    (dest / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("settings", type=Path, nargs="?")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--name")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--partial", action="store_true")
    opt = p.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dest = opt.root / "scores" / (opt.name or opt.run) / str(opt.year)
    if opt.year >= 2026 and opt.partial:
        raise ValueError("Require complete held-out runs")
    if opt.fixed != (opt.settings is None):
        raise ValueError("Supply either --fixed for direct outputs or decoder settings")
    r = results(
        opt.root,
        opt.run,
        opt.year,
        None if opt.fixed else echo.Settings.read(opt.settings),
        dest,
        opt.boot,
        opt.partial,
    )
    LOG.info("%s %s n=%d", opt.run, opt.year, r["n"])
    for band in BANDS:
        z = r["all"][band]["20"]
        LOG.info(
            "%s %s",
            band,
            " ".join(f"{s}={z[s]}" for s in ("fss33", "hits", "far", "false_per_1000")),
        )


if __name__ == "__main__":
    main()
