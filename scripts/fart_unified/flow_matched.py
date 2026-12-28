"""Control for wet area and initially matched storms when measuring motion.

The radar-conditioned comparisons here are verification only. Inputs are
pinned by the corresponding completed flow_alignment report.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as ld
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    component_effect,
    daily,
    history_maps,
    satellite,
    timing_paths,
    timing_skill,
    wind_archive,
    wind_rank,
)
from scripts.fart_unified import flow_alignment as flow

LOG = logging.getLogger(__name__)


def common_area(frames: np.ndarray, mask: np.ndarray) -> tuple:
    """Count wet cells and keep at most the common strongest k over measured geography."""
    raw = flow.fractions(frames, mask)
    measured = mask & np.isfinite(frames[..., 0])
    n = ((frames >= 20) & measured[..., None]).sum((0, 1))
    k = int(n.min())
    if k == 0:
        return n, raw, None
    area = np.stack(
        [component_effect.trim(a, k, measured) for a in np.moveaxis(frames, -1, 0)], -1
    )
    if not np.all(area.sum((0, 1)) == k):
        raise ValueError("Unmatched storm area")
    balanced = (20 * area).astype("f")
    balanced[~measured, 0] = np.nan
    return n, raw, flow.fractions(balanced, mask)


def paired_hits(
    old: np.ndarray, current: np.ndarray, domain: np.ndarray, tracks: np.ndarray
) -> np.ndarray:
    """On raw fields, condition each path on radar and forecast agreement at origin."""
    if (
        old.shape != (128, 128, len(flow.SOURCES))
        or current.shape != old.shape
        or domain.shape != old.shape[:2]
        or domain.dtype != bool
        or tracks.shape != (len(flow.SCALES), 128, 128, 2)
        or not np.isfinite(tracks[:2]).all()
        or tracks.dtype != np.float32
        or not np.array_equal(tracks[0], flow.transport.origin())
        or any(
            np.isinf(a).any() or not np.isfinite(a[domain, 1:]).all()
            for a in (old, current)
        )
    ):
        raise ValueError("Mismatched storm samples")
    # Integer footprint like the categorical forecast warper, with missing
    # paths always unavailable. Each endpoint gets one vote.
    seen = domain & np.isfinite(old[..., 0])
    common = seen & (old >= 20).all(-1)
    matched = domain & np.isfinite(current[..., 0])
    layers = np.stack((seen, common), -1).astype("u1")
    paths = []
    for pos in tracks[:2]:
        z = cv2.remap(
            layers, pos, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
        )
        matched &= z[..., 0] > 0
        paths.append(z[..., 1] > 0)
    out = np.zeros((2, len(flow.SOURCES), 3), "i8")
    for j, hit in enumerate(paths):
        ok = matched & hit
        yes = current[ok] >= 20
        out[j, :, 0] = len(yes)
        out[j, :, 1] = yes.sum(0)
        out[j, :, 2] = (yes & yes[:, :1]).sum(0)
    return out


def agreement(counts: np.ndarray, dates: np.ndarray) -> dict:
    if (
        counts.shape != (len(dates), 2, len(flow.SOURCES), 3)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts[..., 0] != counts[:, :, 0:1, 0])
        or np.any(counts[..., 2] > counts[:, :, 0:1, 1])
        or np.any(counts[..., 2] > counts[..., 1])
        or np.any(counts[..., 1] > counts[..., 0])
    ):
        raise ValueError("Invalid earlier-hit table")
    out = {}
    for k, key in enumerate(("fixed", "along")):
        group, boot = surface_scores.records(dates, draws=8000)
        total = ld.combine(counts[:, k], group, boot)
        n, positive, caught = total.transpose(2, 0, 1)
        yes = positive[:, 0]
        share = metrics.ratio(positive, n)
        out[key] = {
            "hits": int(n[0, 0]),
            "continued": int(yes[0]),
            "windows": int((counts[:, k, 0, 0] > 0).sum()),
            "weeks": len(np.unique(group[counts[:, k, 0, 0] > 0])),
        }
        for j, name in enumerate(flow.SOURCES[1:], 1):
            out[key][name] = {
                "wet_rate": ld.paired(share[:, [0, j]]),
                "still_wet_after_clearing": ld.number(
                    metrics.ratio(positive[:, j] - caught[:, j], n[:, 0] - yes)[0]
                ),
                "retained": ld.number(metrics.ratio(caught[:, j], yes)[0]),
            }
    return out


def difference(terms: np.ndarray, dates: np.ndarray) -> dict:
    if len(terms) == 0:
        return {"windows": 0}
    if (
        terms.shape != (len(dates), 2, len(flow.SOURCES), 7)
        or (terms[..., 0] != terms[:, 0:1, 0:1, 0]).any()
    ):
        raise ValueError("Unequal footprints")
    group, boot = surface_scores.records(dates, draws=8000)
    r = flow.correlation(ld.combine(terms, group, boot))
    return {
        "windows": len(dates),
        "weeks": boot.shape[1],
        "positions": int(terms[:, 0, 0, 0].sum()),
        "fixed": [ld.number(v) for v in r[0, 0]],
        "along": [ld.number(v) for v in r[0, 1]],
        "excess": {
            name: ld.paired(r[:, 1, [0, j]])
            for j, name in enumerate(flow.SOURCES[1:], 1)
        },
    }


def trial(root: Path, g: str, native: bool, pin: str) -> None:
    if g not in timing_paths.CENTER or (g == "triplets" and native):
        raise ValueError("Development data only")
    cv2.setNumThreads(1)
    key = "flow6" if native else "level"
    folder = root / "unified/steering" / g
    previous = archive.read(folder / (key + "-alignment.json"), pin)
    if (
        previous["group"] != g
        or previous["method"] != key
        or previous["reference"] != timing_paths.CENTER[g]
        or previous["code"] != digest(Path(flow.__file__))
    ):
        raise ValueError("Unregistered alignment")
    rows, _ = timing_skill.read(root, g)
    source = history_maps.Forecasts(root, g)
    forecast = component_effect.Maps(
        root, g, key + "-wind", previous["maps"], previous["score"]
    )
    launches = np.asarray(
        cases.launches(cases.load(root, "fit", satellite.PLANS["fit"]))
    )
    if native:
        plan = satellite.PLANS[g]
        info = source.ref.info
        files = archive.complete(root, info, plan, "physics", previous["winds"])
    else:
        winds = wind_archive.Source(root, g, previous["winds"], source.issues)
    times, checks, raw, equal, hits = [], [], [], [], []
    for j, (t, h, y, b, c) in enumerate(rows, 1):
        x, _ = source.get(t)
        if not all(np.array_equal(r, s) for r, s in ((x.b, b), (x.m, c), (x.h, h))):
            raise ValueError("Mismatched reference")
        m = forecast.read(t, x.s, h, b, flow.footprint(x.mask))
        if native:
            path, _, sig = archive.check(root, info, plan, t, "physics", files[str(t)])
            v, known, at, offset = wind_rank.prepare(path, sig, info, x)
        else:
            ids, u, valid = winds.get(x)
        for i in range(2, len(h), 3):
            if h[i] < 36:
                continue
            if (
                not np.array_equal(h[i - 2 : i + 1], h[i] + np.arange(-2, 1))
                or (x.s[i - 2 : i + 1] != x.s[i]).any()
            ):
                raise ValueError("Broken three-hour window")
            far = bool(daily.distant(t + h[i - 2 : i + 1], launches).all())
            mask = x.mask[i]
            fields = [
                np.stack((y[p], b[p], c[p], m[p]), -1) for p in range(i - 2, i + 1)
            ]
            window = [common_area(a, mask) for a in fields]
            n2, end, e2 = window[2]
            for lag in (1, 2):
                if native:
                    ix = i // 3
                    tracks = flow.native_tracks(
                        v[ix, 4 - lag : 5], known[ix], at[ix], offset[ix]
                    )
                else:
                    z = np.searchsorted(ids, i)
                    if ids[z] != i:
                        raise ValueError("Missing velocity")
                    tracks = flow.pressure_tracks(u[z], valid[z], lag)
                n1, start, e1 = window[2 - lag]
                times.append((t + int(h[i]), lag, far))
                checks.append([n1, n2])
                terms = flow.moments(start, end, tracks, 2)
                raw.append(terms)
                equal.append(
                    flow.moments(e1, e2, tracks, 2)
                    if e1 is not None and e2 is not None
                    else np.zeros_like(terms)
                )
                hits.append(paired_hits(fields[2 - lag], fields[2], mask, tracks))
        if j == 1 or j % 20 == 0:
            LOG.info("Wet area and hits %s %s %s/%s", key, g, j, len(source.issues))
    if set(source.issues) != forecast.seen:
        raise ValueError("Incomplete inventory")
    valid_time, hours, separated = np.asarray(times).T
    sizes = np.stack(checks)
    a, z = np.stack(raw), np.stack(equal)
    out = {
        "alignment": pin,
        "source": digest(Path(__file__)),
        "sources": list(flow.SOURCES),
    }
    for name, group in (
        ("all", np.ones(len(times), bool)),
        ("separated", separated > 0),
    ):
        if name == "separated" and g != "triplets":
            continue
        out[name] = {}
        for lag in (1, 2):
            keep = group & (hours == lag)
            ctrl = previous["forward"][name][str(lag)]
            orig = difference(a[keep], valid_time[keep])
            if (
                orig["windows"] != ctrl["windows"]
                or orig["positions"] != ctrl["matched"]
                or any(
                    not np.isclose(
                        orig["along"][j],
                        ctrl[k]["correlations"]["nominal"],
                        rtol=0,
                        atol=1e-9,
                    )
                    for j, k in enumerate(flow.SOURCES)
                )
            ):
                raise ValueError("Failed to reproduce original alignment")
            common = keep & (sizes.min((1, 2)) > 0) & (a[:, 0, 0, 0] > 0)
            matched = common & (sizes.max(2) <= 2 * sizes.min(2)).all(1)
            out[name][str(lag)] = {
                "all": orig,
                "both_wet": difference(a[common], valid_time[common]),
                "equal": difference(z[common], valid_time[common]),
                "similar": difference(a[matched], valid_time[matched]),
                "starts": agreement(np.stack(hits)[keep], valid_time[keep]),
            }
    LOG.info("Matched evidence %s", freeze(folder / (key + "-matched.json"), out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=timing_paths.CENTER)
    parser.add_argument("pin")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    trial(args.root, args.group, args.native, args.pin)
