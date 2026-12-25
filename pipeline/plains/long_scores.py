"""Check the final day of the national forecast on independent dates.

Choose how to join the networks on development dates only. The interval
resamples entire weeks of launches, keeping spatially correlated sites
and repeated valid times together within each week.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .long_range import FIRST, LAST, OVERLAP, offset, transition
from .observations import LEVELS
from .release import digest
from .verify_long_range import PARENT, SKILL_KEYS, STORE, issue_times

LOG = logging.getLogger(__name__)


def error(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    weeks: np.ndarray,
    *,
    squared: bool = False,
) -> dict:
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
    if not ok.any():
        raise ValueError("Missing matched station pairs")

    def totals(v: np.ndarray) -> np.ndarray:
        return np.bincount(weeks, weights=v.reshape(len(v), -1).sum(1, dtype=float))

    n = totals(ok)
    e = np.where(ok, abs(a - y), 0)
    ref = np.where(ok, abs(b - y), 0)
    if squared:
        e, ref = e**2, ref**2
    sample = totals(e)
    daily = totals(ref)
    rng = np.random.default_rng(8461)
    blocks = rng.integers(len(n), size=(1200, len(n)))
    paired = n[blocks].sum(1)
    keep = paired > 0
    diff = (daily - sample)[blocks].sum(1)[keep] / paired[keep]
    return {
        "n": int(n.sum()),
        "forecast": float(sample.sum() / n.sum()),
        "repeat": float(daily.sum() / n.sum()),
        "gain": float((daily - sample).sum() / n.sum()),
        "interval": np.quantile(diff, [0.025, 0.975]).tolist(),
    }


def stage(which: str, limit: int = 0) -> None:
    development = which == "dev"
    folder = STORE
    prefix = "smoke-" if limit else ""
    ref = folder / (prefix + which + "-60")
    new = folder / (prefix + which + "-84")
    r, s = [json.loads((src / "ready.json").read_text()) for src in (ref, new)]
    times = issue_times(development)[2]
    if limit:
        times = times[:limit]
    if (
        r["times"] != times.tolist()
        or r["development"] != development
        or any(
            r[k] != s[k] for k in ("times", "development", "ids", "air_ids", "terrain")
        )
        or r["leads"] != list(range(36, 61))
        or s["leads"] != list(range(60, 85))
    ):
        raise ValueError("Unpaired verification data")
    for desc, path in ((r, PARENT), (s, folder / "bundle")):
        if (
            desc["members"] != [digest(path / f"member-{i}.pt") for i in (1, 2, 3)]
            or desc["calibration"] != digest(path / "calibration.npz")
            or desc["terrain"] != digest(path / "terrain.npy")
        ):
            raise ValueError("Forecast changed after verification")

    def read(src: Path, name: str) -> np.ndarray:
        return np.load(src / f"{name}.npy", mmap_mode="r")

    forecast, baseline = read(new, "weather"), read(ref, "weather")
    valid = read(new, "obs")
    change = offset(baseline[:, -1], forecast[:, 0])
    joined = forecast[:, 1:6].copy()
    for j in range(5):
        transition(joined[:, j], change, FIRST + j)
    choice = folder / (prefix + "join.json")
    if development:

        def diagnostics(x: np.ndarray) -> dict:
            t = x[..., 0]
            return {
                "F61_step": float(abs(t[:, 0] - baseline[:, -1, :, 0]).mean()),
                "F61_65_t": float(np.nanmean(abs(t - valid[:, 1:6, :, 0]))),
                "F61_65_dew": float(np.nanmean(abs(x[..., 1] - valid[:, 1:6, :, 1]))),
                "F61_65_speed": float(np.nanmean(abs(x[..., 4] - valid[:, 1:6, :, 4]))),
            }

        a, b = diagnostics(forecast[:, 1:6]), diagnostics(joined)
        use = b["F61_step"] < a["F61_step"] and all(
            b[k] <= a[k] + 0.025 for k in ("F61_65_t", "F61_65_dew", "F61_65_speed")
        )
        payload = {
            "adjust": use,
            "raw": a,
            "smoothed": b,
            "start": int(times.min()),
            "last_valid": int(times.max()) + LAST,
            "members": s["members"],
            "calibration": s["calibration"],
        }
        choice.write_text(json.dumps(payload, allow_nan=False, indent=2))
        LOG.info("Development check %s", payload)
        return
    join = json.loads(choice.read_text())
    if (
        join["last_valid"] >= int(times.min())
        or join["members"] != s["members"]
        or join["calibration"] != s["calibration"]
    ):
        raise ValueError("Expected a frozen development choice")
    weeks = np.unique(times // 168, return_inverse=True)[1]
    report = {
        "first": FIRST,
        "last": LAST,
        "starts": len(times),
        "first_issue": int(times.min()),
        "last_valid": int(times.max()) + LAST,
        "stations": len(s["ids"]),
        "balloon_sites": len(s["air_ids"]),
        "members": s["members"],
        "terrain": s["terrain"],
        "calibration": s["calibration"],
        "reference_members": r["members"],
        "join": join,
        "by_hour": {},
    }
    for j in range(1, 25):
        x = joined[:, j - 1] if j <= 5 and join["adjust"] else forecast[:, j]
        y = valid[:, j]
        ref = baseline[:, j]
        row = {
            key: error(x[..., k], ref[..., k], y[..., k], weeks)
            for key, k in SKILL_KEYS
        }
        event = np.where(np.isfinite(y[..., 8]), y[..., 8] >= 0.01, np.nan)
        row["wet_brier"] = error(x[..., 10], ref[..., 10], event, weeks, squared=True)
        row["rain_in"] = error(
            x[..., 10] * x[..., 11], ref[..., 10] * ref[..., 11], y[..., 8], weeks
        )
        report["by_hour"][str(j + OVERLAP)] = row
    aggregate = {}
    for key, k in SKILL_KEYS:
        f = forecast[:, 1:, :, k].copy()
        if join["adjust"]:
            f[:, :5] = joined[..., k]
        aggregate[key] = error(f, baseline[:, 1:, :, k], valid[:, 1:, :, k], weeks)
    event = np.where(
        np.isfinite(valid[:, 1:, :, 8]), valid[:, 1:, :, 8] >= 0.01, np.nan
    )
    aggregate["wet_brier"] = error(
        forecast[:, 1:, :, 10], baseline[:, 1:, :, 10], event, weeks, squared=True
    )

    def rain(x: np.ndarray) -> np.ndarray:
        return (x[:, 1:, :, 10] * x[:, 1:, :, 11]).sum(1)

    aggregate["rain_24h_in"] = error(
        rain(forecast), rain(baseline), valid[:, 1:, :, 8].sum(1), weeks
    )
    report["summary"] = aggregate
    obs_air = read(new, "balloons")
    a, b = read(new, "air"), read(folder / (prefix + which + "-60"), "air")
    report["air"] = {
        str(level): {
            name: error(a[..., j, k], b[..., j, k], obs_air[..., j, k], weeks)
            for k, name in enumerate(
                ("temperature_C", "dew_C", "u_kt", "v_kt", "height_m")
            )
        }
        for j, level in enumerate(LEVELS)
    }
    LOG.info("Held-out forecast errors %s", aggregate)
    report["approved"] = bool(
        len(times) >= 180
        and len(s["ids"]) >= 900
        and aggregate["temperature_F"]["interval"][0] > 0
        and aggregate["temperature_F"]["n"] > 2_000_000
        and aggregate["dewpoint_F"]["gain"] > 0
        and aggregate["mslp_hPa"]["gain"] > 0
        and aggregate["wet_brier"]["gain"] >= 0
        and report["air"]["500"]["height_m"]["gain"] > 0
    )
    (folder / (prefix + "verification.json")).write_text(
        json.dumps(report, allow_nan=False, indent=2)
    )
    LOG.info("Extension eligible %s", report["approved"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=("dev", "test"))
    parser.add_argument("--limit", type=int, default=0)
    stage(**vars(parser.parse_args()))
