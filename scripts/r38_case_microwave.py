"""Independent microwave diagnostics for the 1 January case.

Use cached, measured NOAA-20/21 ATMS radiances after launch. Never produce
model features. This is a humidity/structure cross-check, not precipitation
verification. It cannot assign dBZ, identify a pressure center, or observe
individual cells at the 3 km scale.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from pipeline.atms import decode, file_string, parse
from scripts.r38_case_score import STAMP

LOG = logging.getLogger(__name__)
START = datetime.strptime(STAMP, "%Y%m%d%H").replace(tzinfo=UTC)


def collect(cache: Path, directory: Path) -> None:
    """Read primary SDR and the exact GEO file it references. No forecast access."""
    directory.mkdir(exist_ok=True, parents=True)
    passes = {}
    for sat in ("n20", "n21"):
        inventory = cache / f"{sat}-ATMS-SDR-{START:%Y%m%d}.json"
        for rec in json.loads(inventory.read_bytes()):
            source = parse(sat, rec)
            h = (source.start - START).total_seconds() / 3600
            path = cache / Path(source.path).name
            if not path.is_file() or not 0.5 < h < 18.5:
                continue
            with h5py.File(path, "r") as f:
                geo = cache / Path(file_string(f, "N_GEO_Ref")).name
            if not geo.is_file():
                continue
            pts = decode(path, geo, source)
            if not len(pts):
                continue
            good = (
                (pts[:, 3] >= -129)
                & (pts[:, 3] < -118)
                & (pts[:, 2] >= 30)
                & (pts[:, 2] < 39)
            )
            if np.any(good):
                key = (sat, round(h))
                passes.setdefault(key, []).append(
                    np.c_[np.full(int(good.sum()), h), pts[good]]
                )
    for (sat, h), items in passes.items():
        values = np.concatenate(items)
        np.save(directory / f"microwave-{sat}-F{h:02}.npy", values)
        LOG.info("%s F%02d %d measured footprints", sat, h, len(values))


def sample(folder: Path, points: np.ndarray) -> dict:
    from pipeline.plains import extended_grid as eg

    with np.load(folder / "domain.npz") as a:
        x, y, area = a["x"], a["y"], a["area"]
    lead = int(np.rint(points[0, 0]))
    if not 1 <= lead <= 18 or not np.all(np.rint(points[:, 0]) == lead):
        raise ValueError("Ambiguous overpass hour")
    with np.load(folder / f"f{lead:02}.npz") as a:
        assert int(a["hour"]) == lead
        frames = a["dbz"].astype("f")

    # Approximate a common footprint on the map. Keep only centers at
    # least 90% supported by forecast water and well inside the case box.
    def project(lon, lat):
        return np.column_stack(eg.transform().transform(lon, lat)) / 1000

    xy = project(x, y)
    centers = project(points[:, 4], points[:, 3])
    dist, ix = cKDTree(xy).query(centers, k=250, distance_upper_bound=24)
    ok = np.isfinite(dist)
    ix = ix.clip(max=len(x) - 1)
    wt = np.exp(-0.5 * (dist / 8) ** 2)
    weights = wt.sum(1)
    use = (weights > 0.9 * (2 * np.pi * 8**2 / 9)) & (
        (wt * area[ix]).sum(1) > 0.9 * weights
    )
    use &= ok[:, 0] & (dist[:, 0] < 2.5)
    if use.sum() < 10:
        raise ValueError("Insufficient ocean support")
    wt = wt[use] / weights[use, None]
    # Channel 18 is a water-vapor sounding channel. Lower brightness
    # temperatures can come from several physical causes. No retrieval.
    cold = -points[use, 6]
    at = frames[:, ix[use]]

    def correlation(a: np.ndarray) -> float | None:
        return (
            round(float(spearmanr(a, cold).statistic), 4)
            if np.ptp(a) > 0 and np.ptp(cold) > 0
            else None
        )

    coverage = ((at >= 20) * wt).sum(-1)
    strength = (np.maximum(at, 0) * wt).sum(-1)
    return {
        "lead": lead,
        "footprints": int(use.sum()),
        "minutes_since_issue": np.round(
            np.percentile(60 * points[use, 0], [0, 100]), 2
        ).tolist(),
        "area_fraction_20": coverage.mean(1).round(4).tolist(),
        "cold18_rank_corr_mean_positive_dbz": [correlation(a) for a in strength],
        "cold18_rank_corr_fraction20": [correlation(a) for a in coverage],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case")
    parser.add_argument("--cache", type=Path)
    opt = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    directory = opt.root / "verification"
    if opt.cache:
        collect(opt.cache, directory)
    target = opt.root / "case" / opt.case
    out = {}
    for path in sorted(directory.glob("microwave-n2?-F??.npy")):
        out[path.stem] = sample(target, np.load(path))
        LOG.info("%s %s", path.stem, out[path.stem])
    if not out:
        raise ValueError("No independent passes")
    (target / "pass-diagnostic.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
