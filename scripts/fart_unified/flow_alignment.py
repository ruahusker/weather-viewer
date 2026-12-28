"""Verify the displacement signature of signed forecasts and measured radar.

Within each source compare 33 km wet fractions against its own earlier field.
Use the same known locations across sources and competing trajectories. There
is no estimator, issue path or access to reserve periods in this diagnostic.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision, surface_scores
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    component_effect,
    daily,
    history_maps,
    parcel,
    satellite,
    supply,
    timing_paths,
    timing_skill,
    transport,
    wind_archive,
    wind_rank,
)

LOG = logging.getLogger(__name__)
SOURCES = ("measured", "r29a", "gentle", "mixture")
SCALES = (0.0, 1.0, -1.0, 0.5, 1.5)
LABELS = ("fixed", "nominal", "reverse", "half", "faster")
WIDTH = 11
MIN_VALID = 0.75


def native_tracks(
    wind: np.ndarray, valid: np.ndarray, at: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    """Only past and present same-launch 6 km velocities, in solver coordinates."""
    parcel.centers(at, offset)
    grid = transport.origin()
    native = (grid + (at - 64 - offset)[::-1].astype("f")) / 2
    out = [grid]
    for scale in SCALES[1:]:
        pos, ok = supply.trace(wind * abs(scale), valid, native, 1 if scale < 0 else -1)
        out.append(np.where(ok[..., None], grid + 2 * (pos - native), -2.0))
    return np.stack(out).astype("f")


def pressure_tracks(v: np.ndarray, valid: np.ndarray, lag: int) -> np.ndarray:
    """Match the frozen 700–500 hPa column experiment, including its missing mask."""
    if lag not in (1, 2):
        raise ValueError("Unmeasured lead interval")
    speed, mask = wind_archive.expand(v, valid)
    out = [transport.origin()]
    for scale in SCALES[1:]:
        out.append(transport.departure(speed * abs(scale), mask, scale < 0)[lag - 1])
    return np.stack(out)


def fractions(frames: np.ndarray, domain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Require three quarters of a neighborhood and an observed center."""
    if (
        frames.shape != (128, 128, len(SOURCES))
        or domain.shape != frames.shape[:2]
        or domain.dtype != bool
        or np.isinf(frames).any()
        or not np.isfinite(frames[domain, 1:]).all()
    ):
        raise ValueError("Wrong collection of maps")
    seen = np.isfinite(frames[..., 0]) & domain
    wet = seen[..., None] & (frames >= 20)
    stacked = np.concatenate((seen[..., None], wet), axis=2).astype("f")
    sums = cv2.boxFilter(
        stacked,
        cv2.CV_32F,
        (WIDTH, WIDTH),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    ok = seen & (sums[..., 0] >= WIDTH**2 * MIN_VALID)
    return sums[..., 1:] / np.maximum(sums[..., :1], 1), ok


def moments(
    earlier: tuple, current: tuple, tracks: np.ndarray, count: int
) -> np.ndarray:
    """Pool cross products after subtracting each source's two local means."""
    old, present = earlier
    x, valid = current
    grid = transport.origin()
    if (
        count not in (2, len(SCALES))
        or tracks.shape != (len(SCALES), *grid.shape)
        or tracks.dtype != np.float32
        or not np.isfinite(tracks).all()
        or not np.array_equal(tracks[0], grid)
        or old.shape != x.shape
        or old.shape != (128, 128, len(SOURCES))
        or present.shape != valid.shape
        or valid.shape != grid.shape[:2]
        or valid.dtype != bool
        or present.dtype != bool
        or not np.isfinite(x).all()
        or not np.isfinite(old).all()
    ):
        raise ValueError("Invalid verification fields")
    # Include only trajectories with all nonzero interpolation weights observed.
    mask = valid.copy()
    for pos in tracks[:count]:
        mask &= parcel.sample(present.astype("f"), pos) == 1
    result = np.zeros((count, len(SOURCES), 7), "d")
    result[..., 0] = mask.sum()
    result[..., 1] = valid.sum()
    if not mask.any():
        return result
    a = x[mask].astype("d")
    result[..., 2] = a.sum(0)
    a -= a.mean(0)
    result[..., 4] = np.einsum("ij,ij->j", a, a)
    for k, pos in enumerate(tracks[:count]):
        b = parcel.sample(old, pos)[mask].astype("d")
        result[k, :, 3] = b.sum(0)
        b -= b.mean(0)
        result[k, :, 5] = np.einsum("ij,ij->j", b, b)
        result[k, :, 6] = np.einsum("ij,ij->j", a, b)
    return result


def correlation(totals: np.ndarray) -> np.ndarray:
    den = np.sqrt(totals[..., 4] * totals[..., 5])
    return np.divide(
        totals[..., 6], den, where=den > 0, out=np.full_like(den, np.nan, dtype="d")
    )


def compare(rows: np.ndarray, dates: np.ndarray) -> dict:
    """Report wet-area coverage and differences using paired weeks."""
    if (
        rows.ndim != 4
        or rows.shape[0] != len(dates)
        or rows.shape[1] not in (2, len(SCALES))
        or rows.shape[2:] != (len(SOURCES), 7)
        or not np.isfinite(rows).all()
        or np.any(rows[..., 0] != rows[:, 0:1, 0:1, 0])
        or np.any(rows[..., 1] != rows[:, 0:1, 0:1, 1])
        or np.any(rows[..., 0] > rows[..., 1])
    ):
        raise ValueError("Unpaired scenes")
    groups, boot = surface_scores.records(dates, draws=8000)
    sample = late_decision.combine(rows, groups, boot)
    score = correlation(sample)
    full = sample[0, 0]
    report = {
        "weeks": boot.shape[1],
        "windows": len(dates),
        "with_support": int((rows[:, 0, 0, 0] > 0).sum()),
        "matched": int(full[0, 0]),
        "available": int(full[0, 1]),
    }
    for k, name in enumerate(SOURCES):
        report[name] = {
            "means": (full[k, 2:4] / max(1, full[k, 0])).tolist(),
            "correlations": {
                label: late_decision.number(v)
                for label, v in zip(
                    LABELS[: rows.shape[1]], score[0, :, k], strict=True
                )
            },
            "nominal_vs": {
                LABELS[j]: late_decision.paired(score[:, [j, 1], k])
                for j in range(rows.shape[1])
                if j != 1
            },
        }
    return report


def footprint(mask: np.ndarray) -> np.ndarray:
    """Stored masks have one plane per site and three-hour window."""
    if (
        mask.ndim != 3
        or mask.shape[1:] != (128, 128)
        or mask.dtype != bool
        or not len(mask)
        or len(mask) % 3
        or not np.array_equal(mask[::3], mask[1::3])
        or not np.array_equal(mask[::3], mask[2::3])
    ):
        raise ValueError("Changing geography in a window")
    return mask[::3]


def run(root: Path, g: str, native: bool, pin: str, issuance: str, score: str) -> None:
    if g not in timing_paths.CENTER or (g == "triplets" and native):
        raise ValueError("Unsupported development calendar")
    cv2.setNumThreads(1)
    rows, _ = timing_skill.read(root, g)
    method = "flow6" if native else "level"
    forecast = component_effect.Maps(root, g, method + "-wind", issuance, score)
    source = history_maps.Forecasts(root, g)
    ref = np.array(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    if native:
        plan = satellite.PLANS[g]
        info = source.ref.info
        files = archive.complete(root, info, plan, "physics", pin)
    else:
        winds = wind_archive.Source(root, g, pin, source.issues)
    calendar = []
    output = {q: [] for q in (2, len(SCALES))}
    for j, (t, h, y, b, c) in enumerate(rows, 1):
        x, _ = source.get(t)
        if not all(np.array_equal(r, s) for r, s in ((x.b, b), (x.m, c), (x.h, h))):
            raise ValueError("Mismatched baselines")
        adjusted = forecast.read(t, x.s, h, b, footprint(x.mask))
        if native:
            p, _, key = archive.check(root, info, plan, t, "physics", files[str(t)])
            wind, known, at, offset = wind_rank.prepare(p, key, info, x)
        else:
            ids, u, m = winds.get(x)
            if not np.array_equal(ids, np.flatnonzero(h >= 36)):
                raise ValueError("Incomplete wind sequence")
        for i in range(2, len(h), 3):
            if h[i] < 36:
                continue
            if (
                not np.array_equal(h[i - 2 : i + 1], h[i] + np.arange(-2, 1))
                or (x.s[i - 2 : i + 1] != x.s[i]).any()
            ):
                raise ValueError("Broken moving window")
            far = bool(daily.distant(t + h[i - 2 : i + 1], ref).all())
            window = [
                fractions(np.stack((y[p], b[p], c[p], adjusted[p]), -1), x.mask[p])
                for p in range(i - 2, i + 1)
            ]
            end = window[2]
            for lag in (1, 2):
                idx = i // 3
                if native:
                    tracks = native_tracks(
                        wind[idx, 4 - lag : 5], known[idx], at[idx], offset[idx]
                    )
                else:
                    z = np.searchsorted(ids, i)
                    tracks = pressure_tracks(u[z], m[z], lag)
                prior = window[2 - lag]
                calendar.append((t + int(h[i]), lag, far))
                for q, values in output.items():
                    values.append(moments(prior, end, tracks, q))
        if j == 1 or j % 20 == 0:
            LOG.info("Alignment %s %s %s/%s", method, g, j, len(source.issues))
    if set(source.issues) != forecast.seen:
        raise ValueError("Incomplete forecast audit")
    valid, lag, far = np.asarray(calendar).T
    result = {
        "group": g,
        "maps": issuance,
        "score": score,
        "winds": pin,
        "method": method,
        "reference": timing_paths.CENTER[g],
        "code": digest(Path(__file__)),
        "modules": {
            r.__name__: digest(Path(r.__file__))
            for r in (
                timing_paths,
                timing_skill,
                wind_rank,
                wind_archive,
                component_effect,
                supply,
                parcel,
                transport,
                daily,
                surface_scores,
                late_decision,
            )
        },
        "scales": list(SCALES),
        "width": WIDTH,
        "min_valid": MIN_VALID,
    }
    for title, q in (("forward", 2), ("common", len(SCALES))):
        terms = np.stack(output[q])
        result[title] = {}
        for name, include in (
            ("all", np.ones(len(valid), bool)),
            ("separated", far > 0),
        ):
            if name == "separated" and g != "triplets":
                continue
            result[title][name] = {}
            for k in (1, 2):
                keep = include & (lag == k)
                result[title][name][str(k)] = compare(terms[keep], valid[keep])
    path = root / "unified" / "steering" / g / (method + "-alignment.json")
    LOG.info("Displacement verification %s", freeze(path, result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=timing_paths.CENTER)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--physics")
    arg.add_argument("--pressure")
    parser.add_argument("--maps", required=True)
    parser.add_argument("--report", required=True)
    a = parser.parse_args()
    run(a.root, a.group, bool(a.physics), a.physics or a.pressure, a.maps, a.report)
