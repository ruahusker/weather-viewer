"""Verify the marine correction after interpolation into the evolving column.

This script only opens 2025 verification reports. It compares the coupled
private controls on the same atmospheric lattice, including off-station
tests at the five moorings excluded from the marine update.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_boundary as coast
from pipeline.plains import pacific_mooring as graph
from pipeline.plains import pacific_obs as stations
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from pipeline.plains.pacific_cloud import WEST
from scripts.r38_marine_archive import station_config, station_key, station_signature
from scripts.r38_mooring_score import evaluate
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def sample(
    state: np.ndarray, patch: Path, hour: int, sha: str, xy: np.ndarray
) -> np.ndarray:
    surface = state[1:19, pa.SURFACE].astype("f")
    with np.load(patch) as f:
        if (
            int(f["issue"]) != hour
            or str(f["version"]) != coast.VERSION
            or str(f.get("station_sha", "")) != sha
        ):
            raise ValueError("Mismatched marine reanalysis")
        surface[..., f["mask"]] = f["state"][1:19, pa.SURFACE]
    values = np.array(
        [
            map_coordinates(a, xy, order=1, cval=np.nan)
            for a in surface.reshape(-1, *surface.shape[-2:])
        ]
    )
    return values.reshape(18, 3, -1).transpose(2, 0, 1) + pa.OFFSET


def score(root: Path, models: list[str]) -> dict:
    coords = np.asarray(list(stations.SITES.values()))
    xy = (
        pa.points(NeuralAtmosV2Grid(), *coords.T)
        - np.array([r.start for r in WEST])[:, None]
    )
    groups = [station_key(k) for k in ["", *models]]
    signatures = [station_signature(root, k) for k in ["", *models]]
    with np.load(root / "obs/moorings-2025.npz") as obs:
        if list(obs["stations"]) != list(stations.SITES):
            raise ValueError("Mismatched station order")
        first = int(obs["first"])
        y = obs["obs"]
    predicted, observed, cold, stamps = [], [], [], []
    for file in sorted((root / "marine").glob("2025??????.npz")):
        t = issue_hour(file.stem)
        off = t - first
        if off < 1 or off + 18 >= len(y):
            raise ValueError("Outside verification year")
        with np.load(root / "atmos" / file.name) as z:
            if int(z["issue"]) != t:
                raise ValueError("Mismatched column")
            state = z["state"]
        predicted.append(
            np.stack(
                [
                    sample(state, root / k / file.name, t, sha, xy)
                    for k, sha in zip(groups, signatures, strict=True)
                ]
            )
        )
        stamps.append(file.stem)
        observed.append(y[off + 1 : off + 19].transpose(1, 0, 2))
        cold.append(y[off - 1, :, 0] < 1005)
        if len(stamps) % 20 == 0:
            LOG.info("Verified %d", len(stamps))
    pred = np.stack(predicted, axis=1)
    target = np.stack(observed)
    low = np.stack(cold)
    report = {"stamps": stamps, "arms": groups, "weights": signatures}
    for key, mask in (
        ("all", np.ones(graph.N, bool)),
        ("held", graph.HOLD),
        ("california", (coords[:, 0] >= 31) & (coords[:, 0] < 38)),
    ):
        truth = np.where(mask[None, :, None, None], target, np.nan)
        report[key] = {
            name: evaluate(pred[:, :, :, hours], truth[:, :, hours], low)
            for name, hours in (
                ("total", slice(0, 18)),
                ("early", slice(0, 3)),
                ("middle", slice(3, 12)),
                ("late", slice(12, 18)),
            )
        }
        LOG.info("%s %s", key, report[key]["total"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    report = score(args.root, args.models)
    source, objective = station_config(args.models[-1])
    suffix = "-" + graph.ANALYSIS_VERSION if objective else ""
    path = args.root / "work" / source / f"column-2025{suffix}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
