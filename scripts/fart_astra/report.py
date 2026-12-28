"""Paired differences on the original 30 launches. No forecast is changed."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_astra import archive
from scripts.fart_astra import runner as r
from scripts.fart_astra import station_compare as station
from scripts.fart_astra import verify as v

LOG = logging.getLogger(__name__)
BANDS = {"all": (13, 60), "early": (13, 35), "late": (36, 60)}
PAIRS = ("auto_vs_r29a", "operator_vs_r29a", "operator_vs_auto")
DRAWS = 8000
SEED = 26301


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=b > 0,
    )


def radar_scores(x: np.ndarray) -> dict:
    n, y, p, h, c, s, c99, s99 = np.moveaxis(x[..., :8], -1, 0)
    return {
        "fss33": ratio(c, s),
        "fss99": ratio(c99, s99),
        "csi": ratio(h, y + p - h),
        "detection": ratio(h, y),
        "far": ratio(p - h, p),
        "false_per_1000": ratio((p - h) * 1000, n - y),
        "bias": ratio(p, y),
    }


def transition_scores(x: np.ndarray) -> dict:
    """Timing at all observed cells and conditional on previous FART hits."""
    a = x[..., :16].reshape((*x.shape[:-1], 4, 4))
    out = {}
    for i, k in enumerate(v.STATES):
        den = a[..., i, :].sum(-1)
        issued = a[..., :, i].sum(-1)
        hit = a[..., i, i]
        out[k + "_detection"] = ratio(hit, den)
        out[k + "_csi"] = ratio(hit, den + issued - hit)
    out["fixed_stale"] = ratio(x[..., 17], x[..., 16])
    out["fixed_kept"] = ratio(x[..., 19], x[..., 18])
    return out


def core_scores(x: np.ndarray) -> dict:
    p, y, h, d, c, e, _ = np.moveaxis(x, -1, 0)
    return {
        "csi": ratio(h, y + p - h),
        "detection": ratio(h, y),
        "far": ratio(p - h, p),
        "matched_km": ratio(d, h),
        "cost_km": ratio(c, e),
    }


def weather(x: np.ndarray, liquid: bool) -> dict:
    n, ae, e, m, y, p, wet, pwet, h, wa, dry = np.moveaxis(x, -1, 0)
    stats = {
        "mae": ratio(ae, n),
        "bias": ratio(e, n),
        "rmse": np.sqrt(ratio(m, n)),
        "observed": ratio(y, n),
        "issued": ratio(p, n),
    }
    if liquid:
        stats.update(
            csi=ratio(h, wet + pwet - h),
            wet_mae=ratio(wa, wet),
            dry_mean=ratio(dry, n - wet),
            detection=ratio(h, wet),
            far=ratio(pwet - h, pwet),
        )
    return stats


def finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def weights(n: int) -> np.ndarray:
    return (
        np.random.default_rng(SEED)
        .multinomial(n, np.full(n, 1 / n), size=DRAWS)
        .astype("d")
    )


def variation(x: np.ndarray) -> list:
    ok = x[np.isfinite(x)]
    return (
        np.quantile(ok, [0.025, 0.975]).tolist()
        if len(ok) >= DRAWS * 0.95
        else [None, None]
    )


def group(values: np.ndarray, stat, compare: bool = True) -> dict:
    """Each row is an entire launch, never one radar site or pixel."""
    if values.ndim != 3 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Three complete matched runs required")
    total = values.sum(0, dtype="d")
    scores = stat(total)
    out = {
        "values": {
            name: {k: finite(vv[j]) for k, vv in scores.items()}
            for j, name in enumerate(v.NAMES)
        }
    }
    if not compare:
        return out
    available = values[:, 0, 0] > 0
    data = values[available].astype("d")
    if not len(data):
        raise ValueError("Empty sample")
    draw = weights(len(data)) @ data.reshape(len(data), -1)
    repeats = stat(draw.reshape(DRAWS, *total.shape))
    specific = stat(data)
    contrasts = {}
    for (a, b), name in zip(v.VERSUS, PAIRS, strict=True):
        gaps = {}
        for k, row in scores.items():
            delta = specific[k][:, b] - specific[k][:, a]
            gaps[k] = {
                "change": finite(row[b] - row[a]),
                "interval": variation(repeats[k][:, b] - repeats[k][:, a]),
                "positive": int((delta > 0).sum()),
                "negative": int((delta < 0).sum()),
                "ties": int((delta == 0).sum()),
            }
        contrasts[name] = gaps
    out.update(contrasts=contrasts, launches=len(data))
    return out


def identical_area(values: np.ndarray, population: np.ndarray) -> dict:
    result = {}
    for j, key in enumerate(PAIRS):
        x = values[:, j]
        x = x[population]
        merged = x.sum(axis=0)
        if not len(x):
            raise ValueError("No frames")
        draws = weights(len(x)) @ x
        left, right = ratio(merged[3:5], merged[5:7])
        gaps = ratio(draws[:, 4], draws[:, 6]) - ratio(draws[:, 3], draws[:, 5])
        result[key] = {
            "common": int(merged[0]),
            "reference": finite(left),
            "other": finite(right),
            "delta": finite(right - left),
            "interval": variation(gaps),
        }
    return result


def launches(
    data: list[dict], start: int, end: int, subset: bool = False, compare: bool = True
) -> dict:
    use = [
        (a["lead"] >= start) & (a["lead"] <= end) & (a["legacy"] if subset else True)
        for a in data
    ]
    total = np.stack([a["totals"][u].sum(0) for a, u in zip(data, use, strict=True)])
    n = int(sum(q.sum() for q in use))
    report = {"frames": n, "first": start, "last": end, "thresholds": {}}
    if not n:
        return report
    if not np.array_equal(total[:, :, 0, :2], np.repeat(total[:, 0:1, 0, :2], 3, 1)):
        raise ValueError("Reference support mismatch")
    for i, t in enumerate((5, 20, 35, 45)):
        x = total[:, :, i]
        base = x.sum(0)
        if np.ptp(base[:, 0]) or np.ptp(base[:, 1]):
            raise ValueError("Measured support mismatch")
        row = group(x, radar_scores, compare)
        row.update(counts=base[:, :4].astype(int).tolist())
        if compare and t == 20:
            for item in row["contrasts"].values():
                item["guard_false_area"] = item["false_per_1000"]["change"] <= 3
                item["guard_false_share"] = item["far"]["change"] <= 0
        report["thresholds"][str(t)] = row
    if not compare:
        return report
    same = np.stack([a["equal"][u].sum(0) for a, u in zip(data, use, strict=True)])
    report["placement"] = {
        str(t): identical_area(same[:, :, j], total[:, 0, 0, 0] > 0)
        for j, t in enumerate((20, 35))
    }
    obj = np.stack([a["objects"][u].sum(0) for a, u in zip(data, use, strict=True)])
    # Include observed cores even if r29a had no forecast peaks that day.
    report["cores"] = group(
        np.concatenate((total[:, :, 0, :1], obj), axis=-1),
        lambda x: core_scores(x[..., 1:]),
    )
    report["cores"]["counts"] = obj.sum(0)[:, :3].astype(int).tolist()
    report["timing"] = {}
    for span in (1, 2):
        filters = [
            (a["lag"] == span)
            & (a["end"] >= start)
            & (a["end"] <= end)
            & (a["pair_legacy"] if subset else True)
            for a in data
        ]
        elapsed = np.stack(
            [a["transition"][u].sum(0) for a, u in zip(data, filters, strict=True)]
        )
        pop = elapsed[:, :, :16].sum(-1, keepdims=True)
        series = np.concatenate((pop, elapsed), axis=-1)
        timed = group(series, lambda x: transition_scores(x[..., 1:]))
        timed["count"] = int(sum(q.sum() for q in filters))
        timed["counts"] = elapsed.sum(0).astype(int).tolist()
        report["timing"][str(span)] = timed
    return report


def sites(root: Path, forecasts: str, pin: str) -> dict:
    rec = r.read(root / "station-counts.json", pin)
    p = root / "station-counts.npz"
    if (
        rec["counts"] != r.sha(p)
        or rec["seal"] != forecasts
        or rec["code"] != r.sha(Path(station.__file__))
        or tuple(rec["fields"]) != station.ORDER
    ):
        raise ValueError("Unmatched station table")
    with np.load(p, allow_pickle=False) as z:
        a = z["values"]
        if tuple(z["dates"]) != archive.CALENDAR or a.shape != (
            30,
            60,
            3,
            8,
            len(station.VARIABLES),
        ):
            raise ValueError("Incomplete surface table")
    times = {}
    for start, end in ((1, 60), (1, 3), (4, 12), (13, 35), (36, 60)):
        key = f"{start}-{end}"
        report = {}
        for i, k in enumerate(station.ORDER):
            x = (
                a[:, start - 1 : end, :, i, :].sum(1)
                if k != "qpf"
                else a[:, end - 1, :, i, :]
            )
            if i == 6 and end < 6:
                continue
            if np.any(np.ptp(x[:, :, 0], axis=1)):
                raise ValueError("Unpaired stations")
            result = group(x, lambda q, i=i: weather(q, i >= 5))
            result["n"] = int(x[:, 0, 0].sum())
            report[k] = result
        times[key] = report
    return times


def evaluate(j: Path, radar: str, stations: str) -> str:
    folder = j / "unified/qc/astra/batch/scores"
    rec = r.read(folder / "receipt.json", radar)
    root, receipt, _ = v.locked(j, rec["forecasts"])
    if (
        rec["scorer"] != r.sha(Path(v.__file__))
        or rec["plan"] != receipt["spec"]
        or tuple(rec["names"]) != v.NAMES
        or rec["prior"] != v.OFFICIAL
    ):
        raise ValueError("Changed pairing")
    data = []
    for t in archive.CALENDAR:
        path = folder / f"{t}.npz"
        if r.sha(path) != rec["files"][str(t)]:
            raise ValueError("Changed results")
        with np.load(path, allow_pickle=False) as z:
            if int(z["issue"]) != t:
                raise ValueError("Wrong observation date")
            data.append(dict(z))
    bands = {k: launches(data, *v1) for k, v1 in BANDS.items()}
    separate = {k: launches(data, *v1, True) for k, v1 in BANDS.items()}
    if (
        bands["all"]["frames"],
        bands["late"]["frames"],
        separate["all"]["frames"],
        separate["late"]["frames"],
    ) != (9783, 5775, 9306, 5511):
        raise ValueError("Original calendar coverage was lost")
    grouped = {str(h): launches(data, h, h, compare=False) for h in range(13, 61)}
    dates = {
        r.stamp(t): launches([a], 13, 60, compare=False)
        for t, a in zip(archive.CALENDAR, data, strict=True)
    }
    surface = sites(root, rec["forecasts"], stations)
    return r.save(
        root / "report.json",
        {
            "code": r.sha(Path(__file__)),
            "radar": radar,
            "stations": stations,
            "order": v.NAMES,
            "pairing": v.VERSUS,
            "forecasts": rec["forecasts"],
            "resamples": DRAWS,
            "seed": SEED,
            "bands": bands,
            "separated": separate,
            "leads": grouped,
            "dates": dates,
            "weather": surface,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("radar")
    p.add_argument("stations")
    LOG.info("Paired comparison %s", evaluate(**vars(p.parse_args())))
