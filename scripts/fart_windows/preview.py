"""Build a self-contained research comparison of frozen probabilities and gauge amounts."""

from __future__ import annotations

import argparse
import base64
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains import records
from scripts.fart_agent import files as f
from scripts.fart_windows import (
    coherence,
    consistency_check,
    extract,
    fit,
    gauges,
    verify,
)

LOG = logging.getLogger(__name__)
CHECK = "aaad7d0e371948822a6250d3c052095a23bc4833b6a9a53487247b7631870022"
MISSING = 65535


def percent(three: np.ndarray, six: np.ndarray) -> tuple:
    """Keep subperiod and union odds consistent after rounding to a percentage."""
    coherence.joint(three, six)
    pair = coherence.matrix(three) * 100
    rounded = np.rint(pair).astype("i")
    whole = np.rint(six * 100).astype("i")
    # In a one-point shortfall, increment the half rounded down the most.
    short = whole - rounded.sum(2)
    if (short > 1).any():
        raise ValueError("Large rounding error")
    choose = (pair - rounded).argmax(2)
    for side in (0, 1):
        rounded[:, :, side] += (short > 0) & (choose == side)
    p = rounded.reshape(three.shape)
    coherence.joint(p / 100, whole / 100)
    return p, whole


def amount(hourly: np.ndarray, w: int, *, gauge: bool) -> np.ndarray:
    """Store integer hundredths at gauges and thousandths in forecasts."""
    if (
        np.isinf(hourly).any()
        or (hourly < 0).any()
        or (hourly > 8).any()
        or (not gauge and np.isnan(hourly).any())
    ):
        raise ValueError("Bad liquid amounts")
    x = fit.group(hourly.astype("d"), w)
    depth = np.rint(100 * x).sum(2) if gauge else np.rint(1000 * x.sum(2))
    if (depth >= MISSING).any():
        raise ValueError("Depth encoding overflow")
    return np.where(np.isfinite(depth), depth, MISSING).astype("<u2")


def measurements(root: Path, fc: dict) -> np.ndarray:
    y = fit.verified(root, 2026, verify.LABELS, fc)
    meta = f.check(extract.home(root) / "2026/labels.json", verify.LABELS)
    p = records.PROCESSED / "surface-2026.npy"
    if meta["original"] != f.hash_file(p):
        raise ValueError("Unexpected annual station archive")
    z = np.load(p, mmap_mode="r", allow_pickle=False)
    ix = (
        fc["issues"][:, None, None]
        - gauges.start(2026)
        + np.arange(1, 61)[None, :, None]
    )
    raw = z[ix, fc["ids"][None, None, :], 8].astype("d")
    if meta["original"] != f.hash_file(p):
        raise ValueError("Station archive changed during read")
    clean = np.where(np.isfinite(y), raw, np.nan)
    np.testing.assert_array_equal(gauges.wet(clean), y)
    # Use the same complete launch and target sample as the published scores.
    return np.where(np.isfinite(fc["launch"][:, None]), clean, np.nan)


def encoded(x: np.ndarray) -> str:
    """Contiguous local timelines in issue, site, period order."""
    return base64.b64encode(x.swapaxes(1, 2).tobytes(order="C")).decode("ascii")


def build(root: Path, out: Path) -> str:
    w = extract.home(root)
    pred = consistency_check.predictions(w)
    checks = f.check(w / "aligned/checked.json", CHECK)
    fc = gauges.forecasts(root, 2026)
    sample = f.check(w / "current/sample.json", coherence.PREVIEW)
    sites = sample["sites"]
    if (
        sample["sample"] != f.hash_file(w / "current/sample.npz")
        or checks["input"] != consistency_check.LOCK
        or len({s["site"] for s in sites}) != len(sites)
    ):
        raise ValueError("Different forecast series")
    with np.load(w / "current/sample.npz", allow_pickle=False) as snapshot:
        np.testing.assert_array_equal(snapshot["ids"], fc["ids"])
        np.testing.assert_array_equal([s["gauge"] for s in sites], fc["gauges"])
        qpf = np.concatenate([fc["rate"], snapshot["precip"][None]])
    np.testing.assert_array_equal(pred["dates"], fc["issues"])
    dates = [
        datetime.fromtimestamp(int(t) * 3600, UTC).strftime("%Y%m%d%H")
        for t in pred["dates"]
    ] + [sample["stamp"]]
    if len(dates) != 31 or dates != sorted(set(dates)):
        raise ValueError("Unexpected initialization times")
    measured = measurements(root, fc)
    reported = np.concatenate([measured, np.full_like(measured[:1], np.nan)])
    p3, p6 = percent(
        *(
            np.concatenate([pred["asos" + suffix], pred["sample" + suffix]])
            for suffix in ("", "6")
        )
    )
    payload = {"sites": sites, "dates": dates}
    stats = {}
    original = f.check(w / "report.json", consistency_check.ASOS)
    for width, chance in ((3, p3), (6, p6)):
        forecast = amount(qpf, width, gauge=False)
        gauge = amount(reported, width, gauge=True)
        if (
            chance.shape != forecast.shape
            or chance.shape != gauge.shape
            or (gauge[-1] != MISSING).any()
        ):
            raise ValueError("Misaligned preview")
        series = {}
        for a, b in fit.BANDS:
            key = fit.key(a, b)
            ref = original["probability"][str(width)][key]
            g = gauge[:-1, a // width : b // width]
            ok = g != MISSING
            n, wet = int(ok.sum()), int(((g > 0) & ok).sum())
            if (n, wet) != (ref["n"], ref["wet"]):
                raise ValueError("Different verification sample")
            series[key] = {"windows": n, "wet": wet}
        stats[str(width)] = series
        payload[str(width)] = {
            "prob": encoded(chance.astype("u1")),
            "qpf": encoded(forecast),
            "obs": encoded(gauge),
        }
    template = Path(__file__).with_name("preview.html")
    html = template.read_text()
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    if html.count("%%DATA%%") != 1:
        raise ValueError("Missing data placeholder")
    out.mkdir(exist_ok=True, parents=True)
    path = out / "review.html"
    with path.open("x") as file:
        file.write(html.replace("%%DATA%%", data))
    return f.record(
        out / "review.json",
        {
            "input": consistency_check.LOCK,
            "check": CHECK,
            "dates": dates,
            "sites": len(sites),
            "complete": stats,
            "template": f.hash_file(template),
            "code": f.hash_file(Path(__file__)),
            "output": f.hash_file(path),
            "bytes": path.stat().st_size,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    LOG.info("Review %s", build(**vars(parser.parse_args())))
