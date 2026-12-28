"""Pair archived ASOS and USCRN reports with the M5 forecasts after issue."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import records, verify_reference
from pipeline.plains.archive import ROOT
from scripts.fart_agent import files as f
from scripts.fart_windows import check_instruments as ci
from scripts.fart_windows import (
    coherence,
    consistency_check,
    cooling,
    fit,
    gauges,
    instruments,
    minimum,
    verify,
)
from scripts.fart_windows import new_dates as nd

LOG = logging.getLogger(__name__)
TEMPERATURE = "2b6e239286c9fb5b9ff737043cbcb4e707fab0a6ea949eedf5fc375cea15ea53"
LOW = "59b68666fc69d2f60ca2806347aa11eb2f95d0057128fbc170c494b858c2e080"
LOW_FIT = "54209c344ec5f993364dcf436edd093117f0e514db766e851b7c88be8c6995bb"
PERIODS = consistency_check.LOCK


def provenance(root: Path) -> dict:
    base = nd.folder(root, "separate")
    training = nd.folder(root, "training")
    signed = {}
    for dest, pin, coeff, coef_pin, mod in [
        ("cool", TEMPERATURE, "fit", minimum.FIT, cooling),
        ("low", LOW, "low-fit", LOW_FIT, minimum),
    ]:
        m = f.check(base / f"{dest}.json", pin)
        model = f.check(training / f"{coeff}.json", coef_pin)
        key = "model" if dest == "cool" else "fit"
        if (
            m[key] != coef_pin
            or m["inputs"] != cooling.TEST
            or m["code"] != model["code"]
            or m["code"] != f.hash_file(Path(mod.__file__))
            or m["data"] != f.hash_file(base / f"{dest}.npz")
        ):
            raise ValueError("Forecast lock failed")
        signed[dest] = pin
    w = nd.ex.home(root)
    periods = f.check(w / "aligned/prediction.json", PERIODS)
    rule = f.check(w / "issued.json", verify.ISSUE)
    if (
        periods["archive"] != verify.ISSUE
        or periods["source"] != f.hash_file(Path(coherence.__file__))
        or rule["code"] != f.hash_file(Path(fit.__file__))
    ):
        raise ValueError("Changed rain forecast rule")
    return {**signed, "hourly": cooling.TEST, "precip": PERIODS}


def surface(root: Path, z: dict) -> tuple:
    ids = z["ids"]
    path = records.PROCESSED
    raw = {}
    sig = {}
    for year, pin in [(2025, fit.EARLY), (2026, verify.LABELS)]:
        m = f.check(nd.ex.home(root) / str(year) / "labels.json", pin)
        p = path / f"surface-{year}.npy"
        if f.hash_file(p) != m["original"] or m["qc"] != records.GAUGE_QC:
            raise ValueError("Different ASOS or coverage")
        sig[str(year)] = m["original"]
        raw[year] = np.load(p, mmap_mode="r", allow_pickle=False)
    now = raw[2026]
    t = z["issues"] - gauges.start(2026)
    np.testing.assert_array_equal(now[t[:, None], ids, 0], z["start"][:, :, 0])
    np.testing.assert_array_equal(now[t[:, None], ids, 8], z["start"][:, :, 1])
    future = t[:, None, None] + np.arange(61)[None, :, None]
    if future.min() < 0 or future.max() >= len(now) - 1:
        raise ValueError("Verification times outside year")
    start = np.concatenate([raw[2025][-24:-1, ids, 0], now[:-1, ids, 0]])
    # The last row in an annual station pack duplicates Jan 1 00 UTC.
    temp = start[t[:, None] + np.arange(84)]
    np.testing.assert_array_equal(temp[:, 23], z["start"][:, :, 0])
    p = gauges.wet(now[future, ids, 8])
    qc = records.gauge_targets(now[:-1], gauges.start(2026))
    registered = np.asarray(nd.ex.sites(root)["gauges"])
    valid = qc[future, ids] & registered
    p[:, 1:] = np.where(valid[:, 1:], p[:, 1:], np.nan)
    for year in raw:
        if f.hash_file(path / f"surface-{year}.npy") != sig[str(year)]:
            raise ValueError("Observation source changed during processing")
    return temp.astype("f"), p, sig


def reference(root: Path, sites: list, ts: np.ndarray) -> tuple:
    w = nd.ex.home(root)
    archive = f.check(w / "independent/report.json", consistency_check.CRN)
    if (
        archive["reader"] != f.hash_file(Path(verify_reference.__file__))
        or sites != instruments.inventory()
    ):
        raise ValueError("Independent gauge set changed")
    temp = np.full((len(ts), 84, len(sites)), np.nan, dtype="f")
    rain = np.full_like(temp, np.nan)
    times = ts[:, None] + np.arange(-23, 61)
    for i, loc in enumerate(sites):
        path = ROOT / "crn_archive" / loc["name"]
        sig = archive["sources"][loc["name"]]
        if f.hash_file(path) != sig:
            raise ValueError("Changed independent sensor")
        meta, t, obs = verify_reference.readings(path)
        if (
            meta["wban"] != loc["wban"]
            or f.hash_file(path) != sig
            or (np.diff(t) <= 0).any()
        ):
            raise ValueError("Wrong independent sensor")
        ix = np.minimum(np.searchsorted(t, times), len(t) - 1)
        ok = t[ix] == times
        temp[:, :, i] = np.where(ok, obs[ix, 0], np.nan)
        rain[:, :, i] = np.where(ok, obs[ix, 1], np.nan)
    return temp, ci.wet(rain[:, 23:]).astype("f")


def read(root: Path, pin: str) -> tuple:
    d = nd.folder(root, "separate")
    meta = f.check(d / "observations.json", pin)
    if (
        meta["code"] != f.hash_file(Path(__file__))
        or meta["forecast"] != provenance(root)
        or meta["data"] != f.hash_file(d / "observations.npz")
    ):
        raise ValueError("Changed test data")
    m, z = nd.read(root, "separate", cooling.TEST)
    with np.load(d / "observations.npz", allow_pickle=False) as q:
        if not np.array_equal(z["issues"], q["issues"]):
            raise ValueError("Misaligned forecast and measurements")
        return m, z, dict(q)


def run(root: Path) -> str:
    stamps = provenance(root)
    m, z = nd.read(root, "separate", cooling.TEST)
    a, b, sig = surface(root, z)
    c, d = reference(root, m["external"], z["issues"])
    weather = {
        "issues": z["issues"],
        "temp": np.concatenate([a, c], axis=2),
        "wet": np.concatenate([b, d], axis=2),
    }
    if weather["temp"].shape != (164, 84, 787) or weather["wet"].shape != (
        164,
        61,
        787,
    ):
        raise ValueError("Incompatible networks")
    out = nd.folder(root, "separate")
    h = f.arrays(out / "observations.npz", weather)
    return f.record(
        out / "observations.json",
        {
            "data": h,
            "asos": sig,
            "source_crn": consistency_check.CRN,
            "forecast": stamps,
            "code": f.hash_file(Path(__file__)),
            "hours": {"temperature": [-23, 60], "wet": [0, 60]},
            "count": len(z["issues"]),
            "dates": int(np.unique(z["issues"] // 24).size),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Observations %s", run(parser.parse_args().root))
