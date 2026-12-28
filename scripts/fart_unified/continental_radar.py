"""Assemble pre-launch US NEXRAD Level III signals for one engineering test.

Never request scans after 10Z. This replay has no targets or reserved cases.
Use the existing two-scan extractor and motion diagnostics, then blend the
measurements across radar boundaries at their true grid coordinates.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, render
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import local, sweeps

LOG = logging.getLogger(__name__)
SIDE = ci.f.SIDE


def method() -> dict:
    return {
        "issue": ci.ISSUE,
        "lookback": [1200, 0],
        "sites": sorted(sweeps.ANTENNAS),
        "sources": {
            k.__name__: digest(Path(k.__file__))
            for k in (sweeps, sweeps.radar, local, local.motion)
        },
    }


def collect(root: Path) -> None:
    out = ci.directory(root) / "launch"
    out.mkdir(exist_ok=True)
    sig = freeze(out / "method.json", method())
    ref = {}
    missing = []
    for j, site in enumerate(sorted(sweeps.ANTENNAS), 1):
        fp = out / f"{site}.npz"
        if not fp.exists():
            data = None
            for i in range(3):
                try:
                    data = sweeps.pairs(*sweeps.runtime(), site, ci.instant(ci.ISSUE))
                    break
                except (requests.RequestException, ElementTree.ParseError):
                    if i == 2:
                        raise
                    time.sleep(2**i)
            if data is None:
                missing.append(site)
                continue
            # Both nominal times are pinned and the file has precisely two scans.
            if len(data["times"]) != 2:
                raise ValueError("Unrelated scans")
            with fp.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **data)
            with np.load(fp.with_suffix(".part"), allow_pickle=False) as z:
                sweeps.check(z, ci.ISSUE, site)
            fp.with_suffix(".part").replace(fp)
        with np.load(fp, allow_pickle=False) as z:
            if len(z["times"]) != 2:
                raise ValueError("Unexpected radar archive")
            sweeps.check(z, ci.ISSUE, site)
        ref[site] = digest(fp)
        if j == 1 or j % 20 == 0:
            LOG.info(
                "Read %d of %d radars, %d eligible", j, len(sweeps.ANTENNAS), len(ref)
            )
    if not ref:
        raise ValueError("No supported launch data")
    LOG.info("Launch radars %d, missing %s", len(ref), missing)
    LOG.info(
        "Radar inputs %s",
        freeze(out / "receipt.json", {"files": ref, "method": sig, "missing": missing}),
    )


def weight() -> np.ndarray:
    """Smoothly reduce edge influence and taper within the station's inner blind zone."""
    ix = (np.arange(SIDE, dtype="f") + 0.5 - SIDE / 2) * ci.STEP
    r = np.hypot(ix[:, None], ix[None])
    return render.smooth((62 - r) / 18) * render.smooth((r - 3) / 6)


def add(
    v: np.ndarray, combined: np.ndarray, weights: np.ndarray, origin: tuple[int, int]
) -> None:
    """Blend the local 12 km evidence into national coordinates with no wrap."""
    n = len(local.CHANNELS)
    if (
        v.shape != (SIDE, SIDE, n)
        or combined.shape != (*weights.shape, n)
        or weights.ndim != 2
        or not np.isfinite(v).all()
        or not np.all((v[..., 0] >= 0) & (v[..., 0] <= 1))
    ):
        raise ValueError("Invalid radar scene")
    r, c = origin
    i, j = r // ci.STEP, c // ci.STEP
    dy, dx = r / ci.STEP - i, c / ci.STEP - j
    w = weight() * (v[..., 0] > 0)
    for a, b, coef in [
        (i, j, (1 - dy) * (1 - dx)),
        (i + 1, j, dy * (1 - dx)),
        (i, j + 1, (1 - dy) * dx),
        (i + 1, j + 1, dy * dx),
    ]:
        if coef <= 0:
            continue
        y0, y1 = max(0, a), min(weights.shape[0], a + SIDE)
        x0, x1 = max(0, b), min(weights.shape[1], b + SIDE)
        if x0 >= x1 or y0 >= y1:
            continue
        dest = np.s_[y0:y1, x0:x1]
        src = np.s_[y0 - a : y1 - a, x0 - b : x1 - b]
        part = w[src] * coef
        weights[dest] += part
        combined[dest] += v[src] * part[..., None]


def finish(combined: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if (
        combined.shape != (*weights.shape, len(local.CHANNELS))
        or not np.isfinite(combined).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Bad radar support")
    # Do not renormalize away the taper at the edge of a lone radar.
    z = combined / np.maximum(0.25, weights[..., None])
    z[weights <= 0] = 0
    z[..., 0] = z[..., 0].clip(0, 1)
    return z


def build(root: Path, pin: str) -> tuple:
    out = ci.directory(root) / "launch"
    rec = archive.read(out / "receipt.json", pin)
    if archive.read(out / "method.json", rec["method"]) != method() or sorted(
        [*rec["files"], *rec["missing"]]
    ) != sorted(sweeps.ANTENNAS):
        raise ValueError("Launch radar identity")
    weights = np.zeros(tuple(v // ci.STEP for v in ci.SIZE), "f")
    combined = np.zeros((*weights.shape, len(local.CHANNELS)), "f")
    skips = []
    end = []
    for site, mark in sorted(rec["files"].items()):
        path = out / f"{site}.npz"
        if path.is_symlink() or digest(path) != mark:
            raise ValueError("Changed launch radar")
        dbz, t = local.data_for(path, site, ci.ISSUE)
        minutes = np.diff(t[:, 1:].mean(axis=1))[0] / 60
        if not 5 <= minutes <= 35:
            skips.append(site)
            continue
        # For leads past 12 the projected radar fields and their weight are zero.
        v = local.evidence(dbz, t, 13)
        if not np.array_equal(v, local.evidence(dbz, t, 60)):
            raise ValueError("Lead-sensitive radar")
        origin = tuple(k - ci.f.NATIVE // 2 for k in local.center(site))
        add(v, combined, weights, origin)
        end.append(int(t[1, 2]))
    result = finish(combined, weights)
    if not end or max(end) > 3600 * ci.ISSUE:
        raise ValueError("No eligible radar clocks")
    return result, {
        "usable": len(end),
        "no_pair": rec["missing"],
        "interval": skips,
        "last": max(end),
        "first": min(end),
        "support": int((weights > 0).sum()),
        "overlap": int((weights > 1).sum()),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    collect(args.root)
