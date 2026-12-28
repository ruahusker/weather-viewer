"""Historical replay of a flexible daytime choice using original FART timelines."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import (
    choose,
    coherence,
    fit,
    gauges,
    instruments,
    preview,
    verify,
)
from scripts.fart_windows import duration_check as dc
from scripts.fart_windows import duration_rank as dr
from scripts.fart_windows import extra_audit as audit
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import new_observations as obs
from scripts.fart_windows import replay_metrics as rm

LOG = logging.getLogger(__name__)
PRIMARY = "9dcc9896b39e0c5aaad6188fd6365504e9243913ad09c5ff94b8d5565fbacd61"
HOURS = np.arange(20) * 3


def clock_from_header(header: str) -> timezone:
    _, ud, ut, ld, lt, *_ = header.split()
    delta = datetime.strptime(ld + lt, "%Y%m%d%H%M") - datetime.strptime(
        ud + ut, "%Y%m%d%H%M"
    )
    if delta.total_seconds() % 3600 or not -8 <= delta.total_seconds() / 3600 <= -4:
        raise ValueError("Check local standard time")
    return timezone(delta)


def clocks(root: Path, z: dict, m: dict) -> list:
    folder = nd.ex.home(root) / "current"
    issue = f.check(folder / "sample.json", coherence.PREVIEW)
    if (
        issue["sample"] != f.hash_file(folder / "sample.npz")
        or m["external"] != instruments.inventory()
    ):
        raise ValueError("Changed weather stations")
    with np.load(folder / "sample.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(z["ids"], old["ids"])
    zones = [ZoneInfo(t["zone"]) for t in issue["sites"]]
    if len(zones) != nd.ASOS:
        raise ValueError("Mismatched airport counts")
    for row in m["external"]:
        with (instruments.ROOT / "crn_archive" / row["name"]).open() as src:
            zones.append(clock_from_header(src.readline()))
    return zones


def days(stamp: int, zone: tzinfo) -> list[list[int]]:
    """Pick on the forecast clock alone. Outcomes never affect candidate times."""
    start = datetime.fromtimestamp(int(stamp) * 3600, UTC)
    groups = {}
    for i, h in enumerate(HOURS):
        a = (start + timedelta(hours=int(h))).astimezone(zone)
        b = (start + timedelta(hours=int(h) + 3)).astimezone(zone)
        if a.date() == b.date() and 7 <= a.hour and b.hour <= 19:
            if b.hour - a.hour != 3 or a.minute or b.minute:
                raise ValueError("Check local clock")
            groups.setdefault(a.date(), []).append(i)
    return [ix for ix in groups.values() if len(ix) > 1]


def timetable(issues: np.ndarray, zones: list) -> tuple:
    """One row per station decision with a padded last axis."""
    index = []
    for zone in sorted(set(zones), key=str):
        sites = np.flatnonzero([v == zone for v in zones])
        series = [
            [i, len(c), *c, *[0] * (4 - len(c))]
            for i, u in enumerate(issues)
            for c in days(u, zone)
        ]
        if not len(series):
            continue
        clock = np.repeat(np.asarray(series, dtype="i"), len(sites), axis=0)
        index.append(np.column_stack((np.tile(sites, len(series)), clock)))
    data = np.concatenate(index)
    return data[:, 1], data[:, 0], data[:, 2], data[:, 3:]


def risks(y: np.ndarray, levels: dict, active: np.ndarray) -> dict:
    if (
        y.ndim != 2
        or active.shape != y.shape
        or y.shape[1] != 4
        or active.dtype != bool
        or not np.array_equal(active, np.arange(4) < active.sum(1)[:, None])
        or np.any(active.sum(1) < 2)
        or not np.isin(y[active], [0, 1]).all()
    ):
        raise ValueError("Incomplete decision")
    p = levels["display"]
    outcome = {"earliest": y[:, 0], "random": (active * y).sum(1) / active.sum(1)}
    for k, c in levels.items():
        if (
            c.shape != y.shape
            or not np.isfinite(c).all()
            or (c < 0).any()
            or (c > 1).any()
        ):
            raise ValueError("Bad odds")
        v = np.where(active, c, 2)
        selected = v == v.min(1, keepdims=True)
        outcome[k] = (selected * y).sum(1) / selected.sum(1)
        if k == "display":
            outcome["first_tie"] = y[np.arange(len(y)), np.argmax(selected, 1)]
            outcome["min"] = v.min(1)
            outcome["tie"] = selected.sum(1) > 1
    outcome["spread20"] = (
        np.rint((np.where(active, p, -1).max(1) - outcome["min"]) * 100) >= 20
    )
    return outcome


def compare(y: np.ndarray, levels: dict, slot: tuple, boot: np.ndarray) -> dict:
    i, s, n, j = slot
    active = np.arange(4) < n[:, None]
    ix = i[:, None], j, s[:, None]
    target = y[ix]
    ok = (np.isfinite(target) | ~active).all(1)
    first = j[ok, 0] * 3 + 1
    result = risks(
        np.where(active[ok], target[ok], 0),
        {k: v[ix][ok] for k, v in levels.items()},
        active[ok],
    )
    groups = {"all": first > 0, "two": n[ok] == 2, "spread20": result.pop("spread20")}
    groups.update({fit.key(a, b): (first > a) & (first <= b) for a, b in fit.PARTS})
    summary = {}
    for group, subset in groups.items():
        starts = i[ok][subset]
        count = np.bincount(starts, minlength=len(y))
        rows = {
            k: np.bincount(starts, weights=v[subset].astype("d"), minlength=len(y))
            for k, v in result.items()
        }
        summary[group] = {
            "n": int(count.sum()),
            "tie": int(rows.pop("tie").sum()),
            "mean": {k: verify.interval(v, count, boot) for k, v in rows.items()},
            "avoided": {
                k: verify.interval(v - rows["display"], count, boot)
                for k, v in rows.items()
                if k not in ("display", "min")
            },
            "counts": count.tolist(),
            "exposed": {k: v.tolist() for k, v in rows.items()},
        }
    return {"possible": len(i), "excluded": int((~ok).sum()), "groups": summary}


def score(
    root: Path,
    m: dict,
    z: dict,
    three: np.ndarray,
    six: np.ndarray,
    gauge: dict,
    prior: dict,
) -> dict:
    t = z["issues"]
    if t.tolist() != prior["issues"] or set(gauge) != set(rm.NETWORKS):
        raise ValueError("Unpaired hours")
    site_clock = clocks(root, z, m)
    reference = f.check(nd.ex.home(root) / "independent/report.json", choose.cc.CRN)
    idx = np.searchsorted(z["ids"], reference["proxy_ids"])
    np.testing.assert_array_equal(z["ids"][idx], reference["proxy_ids"])
    daily = fit.history(root, z)[gauges.WIDTHS.index(3)]
    climate = np.concatenate([daily, daily[..., idx]], axis=-1)[
        gauges.buckets(fit.closes(t, 3))
    ]
    p, _ = preview.percent(three, six)
    peak = fit.endpoints(z["fields"][:, 5], 3)[0]
    out = {}
    for name, index in rm.NETWORKS.items():
        v = gauge[name]
        y = fit.evaluate_target(v[:, 1:], v[:, 0], 3)
        times = timetable(t, site_clock[index])
        values = {
            "display": p[:, :, index] / 100,
            "climate": climate[:, :, index],
            "peak": peak[:, :, index],
        }
        if any(a.shape != y.shape for a in values.values()):
            raise ValueError("Invalid network or site order")
        out[name] = compare(y, values, times, rm.blocks(t))
        LOG.info("Measured %s for %d launch times", name, len(t))
    return {"times": t.tolist(), "zones": [str(a) for a in site_clock], "results": out}


def study(root: Path, prior: dict) -> dict:
    m, z, data, _ = rm.values(root)
    v = {k: data["wet"][:, :, i] for k, i in rm.NETWORKS.items()}
    x = z["fields"]
    a, s = audit.issuance(root, x[:, 5], x[:, 6])
    return score(root, m, z, a, s, v, prior)


def separate(root: Path, prior: dict) -> dict:
    m, z, p, _ = dc.issued(root)
    _, a, pin = obs.surface(root, z)
    _, c = obs.reference(root, m["external"], z["issues"])
    ref = f.check(dc.dur.replay.location(root) / "scores.json", dr.INITIAL)
    if ref["observations"] != pin or ref["reader"] != f.hash_file(Path(obs.__file__)):
        raise ValueError("Different station observations")
    return score(root, m, z, p["previous"], p["total"], {"asos": a, "crn": c}, prior)


def run(root: Path) -> str:
    base = nd.ex.home(root)
    prev = f.check(base / "choices.json", PRIMARY)
    for module, name in (
        (choose, "choice"),
        (audit, "recount"),
        (preview, "preview"),
        (verify, "scoring"),
        (rm, "sampling"),
    ):
        if f.hash_file(Path(module.__file__)) != prev["sources"][name]:
            raise ValueError("Method changed")
    first = study(root, prev["replay"])
    second = separate(root, prev["separate"])
    if first["zones"] != second["zones"]:
        raise ValueError("Station clocks changed")
    return f.record(
        base / "daytime.json",
        {
            "source": f.hash_file(Path(__file__)),
            "primary": PRIMARY,
            "sites": coherence.PREVIEW,
            "replay": first,
            "separate": second,
            "resamples": verify.N,
            "seed": verify.SEED,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Daytime choices %s", run(parser.parse_args().root))
