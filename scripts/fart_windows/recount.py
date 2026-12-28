"""Independent Vibe recount of the M5 three-hour station experiment.

Start again from the archived hourly ASOS arrays, original launch times
and unaggregated FART probabilities. Do not import the window estimator,
gauge label builder or verification implementation.
"""

from __future__ import annotations

import argparse
import calendar
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)
REPORT = "a709c212c5f18d0a6b95edbd71e164100ab16faa1a305a949d3331069d7e61f7"
ORIGINAL = "3ed7cb9fe7d49e363f0494873328de6f335c899932a6e4b65ccb850f48f3436b"
BANDS = ((1, 12), (13, 36), (37, 60), (13, 60))


def compare(a: object, b: object) -> float:
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError("Key mismatch")
        return max((compare(v, b[k]) for k, v in a.items()), default=0.0)
    if isinstance(a, list):
        return max((compare(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if a == b:
        return 0.0
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b)
    raise ValueError("Different totals")


def start(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp() / 3600)


def archive(year: int, ids: np.ndarray, good: np.ndarray, expected: str) -> tuple:
    p = Path(f"data/plains/conus/observations/surface-{year}.npy")
    if f.hash_file(p) != expected:
        raise ValueError("Different station observations on Vibe")
    z = np.load(p, mmap_mode="r", allow_pickle=False)
    days = 365 + int(calendar.isleap(year))
    if z.shape[0] != days * 24 + 1:
        raise ValueError("Missing annual endpoint")
    # Decoded amounts store zero for trace and hundredths for all measurable hours.
    value = z[:-1, ids, 8]
    present = np.isfinite(value)
    wet = present & (value >= 0.005)
    valid = np.zeros_like(present)
    block = 0
    for month in range(1, 13):
        stop = block + calendar.monthrange(year, month)[1] * 24
        count = np.count_nonzero(present[block:stop], axis=0)
        thermo = np.isfinite(z[block:stop, ids, 0]).sum(axis=0)
        active = (thermo >= 336) & (count >= np.ceil(0.95 * thermo)) & good
        valid[block:stop] = active & present[block:stop]
        block = stop
    return wet, valid, present


def rolling(x: np.ndarray, valid: np.ndarray) -> tuple:
    """Measure a window ending at each hour by comparing three shifted arrays."""
    ok = valid.copy()
    hits = x.copy()
    for i in (1, 2):
        ok[i:] &= valid[:-i]
        hits[i:] |= x[:-i]
    ok[:2] = False
    return hits & ok, ok


def baseline(meta: dict, ids: np.ndarray, good: np.ndarray) -> tuple:
    y = np.zeros((12, 24, len(ids)), dtype="int64")
    n = np.zeros_like(y)
    for year in range(2015, 2025):
        x, valid, _ = archive(year, ids, good, meta["sources"][str(year)])
        h, r = rolling(x, valid)
        offset = 0
        for i in range(12):
            end = offset + 24 * calendar.monthrange(year, i + 1)[1]
            y[i] += h[offset:end].reshape(-1, 24, len(ids)).sum(0)
            n[i] += r[offset:end].reshape(-1, 24, len(ids)).sum(0)
            offset = end
    counts = np.stack([n, y])
    sy, sn = y.sum(1), n.sum(1)
    ref = sy.sum(1) / sn.sum(1)
    normal = (sy + ref[:, None] * 120) / (sn + 120)
    return (y + normal[:, None] * 60) / (n + 60), counts


def top(y: np.ndarray, p: np.ndarray) -> float:
    ix = y.argmax(axis=1)
    greatest = p.max(axis=1)
    correct = p[np.arange(len(ix)), ix] == greatest
    tie = (p == greatest[:, None]).sum(axis=1)
    return float(np.mean(correct / tie))


def check(root: Path) -> str:
    w = root / "unified/qc/windows"
    report = f.check(w / "report.json", REPORT)
    m5 = f.check(w / "verification.json", ORIGINAL)
    code = m5.pop("code")
    report.pop("code")
    change = compare(m5, report)
    if change > 1e-11:
        raise ValueError("Different results across hosts")
    issued = f.check(w / "issued.json", report["issue"])
    ref = f.check(w / "climate.json", issued["base"])
    scores = f.check(w / "2026/forecasts.json", issued["forecasts"]["2026"])
    source = f.check(w / "2026/labels.json", report["observations"])
    if f.hash_file(w / "2026/forecasts.npz") != scores["file"]:
        raise ValueError("Forecasts changed")
    with np.load(w / "2026/forecasts.npz", allow_pickle=False) as z:
        ids, good, dates, p = z["ids"], z["gauges"], z["issues"], z["prob"].astype("d")
    base, counts = baseline(ref, ids, good)
    with np.load(w / "climate.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["counts"][1], counts)
        np.testing.assert_allclose(z["rate"][1], base, atol=1e-14, rtol=0)
    hit, accepted, seen = archive(2026, ids, good, source["original"])
    wet, ok = rolling(hit, accepted)
    result = {}
    for a, b in BANDS:
        labels = []
        local = []
        guidance = []
        available = []
        for t in range(a, b, 3):
            index = dates - start(2026) + t + 2
            stamp = [
                datetime.fromtimestamp(int(h) * 3600, tz=UTC) for h in dates + t + 2
            ]
            local.append(np.stack([base[q.month - 1, q.hour] for q in stamp]))
            sub = p[:, t - 1 : t + 2]
            l = sub.max(axis=1)
            ind = 1 - (1 - sub[:, 0]) * (1 - sub[:, 1]) * (1 - sub[:, 2])
            wref = "1-12" if t <= 12 else "13-36" if t <= 36 else "37-60"
            alpha = issued["weights"]["3"][wref]["weight"]
            guidance.append(alpha * ind + (1 - alpha) * l)
            labels.append(wet[index])
            available.append(ok[index] & seen[dates - start(2026)])
        z, r, y = (np.stack(arr, -1) for arr in (available, local, labels))
        pred = np.stack(guidance, -1)
        tag = f"{a}-{b}"
        record = report["probability"]["3"][tag]
        if int(z.sum()) != record["n"] or int(y[z].sum()) != record["wet"]:
            raise ValueError("Different number of wet intervals")
        errors = np.mean((pred[z] - y[z]) ** 2)
        benchmark = np.mean((r[z] - y[z]) ** 2)
        full = z.reshape(-1, 4).all(1)
        truth = y.reshape(-1, 4)[full]
        candidate = pred.reshape(-1, 4)[full]
        flat = candidate.mean(1, keepdims=True)
        one = truth.sum(1) == 1
        pick = top(truth[one], candidate[one])
        stats = report["ordering"][tag]
        if (
            full.sum() != stats["complete"]
            or one.sum() != stats["top_slot"]["any"]["single_wet"]
        ):
            raise ValueError("Different 12-hour groups")
        skill = 1 - errors / benchmark
        gain = 1 - np.mean((candidate - truth) ** 2) / np.mean((flat - truth) ** 2)
        np.testing.assert_allclose(
            [errors, benchmark, skill, pick, gain],
            [
                record["arms"]["forecast"]["brier"],
                record["arms"]["climate"]["brier"],
                record["arms"]["forecast"]["skill_vs_climate"]["value"],
                stats["top_slot"]["any"]["top"]["forecast"]["value"],
                stats["timing"]["flat"]["skill"]["value"],
            ],
            rtol=0,
            atol=1e-12,
        )
        result[tag] = {
            "n": int(z.sum()),
            "wet": int(y[z].sum()),
            "single": int(one.sum()),
            "top": pick,
            "skill": float(skill),
            "within": float(gain),
        }
    return f.record(
        w / "recount.json",
        {
            "initial": ORIGINAL,
            "original_code": code,
            "vibe": REPORT,
            "max_change": change,
            "source": f.hash_file(Path(__file__)),
            "baseline_n": int(counts[0].sum()),
            "bands": result,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Station recount %s", check(**vars(parser.parse_args())))
