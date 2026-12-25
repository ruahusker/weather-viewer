"""Paired 3 km evaluation on the previously covered part of each radar tile."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from . import echo_background, echo_metrics, storm_model
from .coverage import EXTENDED, ROOT
from .domain import grid
from .echo_blend import ANCHOR, CORE_WEIGHT, DECAY, RADAR_POWER, combine
from .echo_domain import forecast, smoothstep
from .echo_examples import sources as original_sources
from .echo_scores import FILES, OUT, cases, receipt, save, slices, source_files
from .interpolation import xy
from .local_bias import locations
from .storm_cases import sha
from .storm_track import restore

LOG = logging.getLogger(__name__)
STORM = ROOT / "training" / "echo_track" / "selected"


def paired(split: str, info: dict) -> Iterator[dict]:
    """Replay the two forecast paths at common issue times and locations."""
    if not EXTENDED or split not in {"development", "check", "holdout", "challenge"}:
        raise ValueError("Invalid comparison")
    alternate = split in ("holdout", "challenge")
    if alternate:
        from .echo_holdout_cases import sources

        info["receipt"] = receipt(OUT)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    selected = json.loads((OUT / "selection.json").read_text())
    if (
        selected["pilot"]
        or selected["files"] != {name: sha(OUT / name) for name in FILES}
        or selected["dependencies"] != source_files()
    ):
        raise ValueError("Run calibration before comparing the frozen network")
    local = locations()[1]
    tree = cKDTree(xy(local))
    lon, lat = grid()
    sky = echo_background.read_models(OUT)
    cut = echo_background.read_cuts(OUT)
    response = echo_background.read_response(OUT)
    radar = storm_model.read_models(STORM)
    gates = storm_model.read_cuts(STORM)
    ref = json.loads((STORM / "verification.json").read_text())
    if (
        not ref["approved"]
        or ref["parent"] != selected["parent"]
        or any(sha(STORM / name) != sig for name, sig in ref["files"].items())
    ):
        raise ValueError("Unexpected radar reference")
    tracked = restore(ref["detail"])
    for case in cases(split, info):
        h, day = int(case["h"]), int(case["day"])
        pts = np.column_stack((lon[case["row"], case["col"]], lat[case["row"], case["col"]]))
        km = tree.query(xy(pts), k=[4])[0].astype("f").ravel()
        contrast = np.empty(len(km), np.float32)
        bg = forecast(
            sky,
            cut[:, h - 1],
            case["x"],
            smoothstep((km - 145) / 180),
            response=response[h - 1],
            contrast=contrast,
        )
        products = {}
        paths = sources(day, case["sample"]) if alternate else original_sources(day)
        for path in paths:
            with np.load(path) as z:
                name = str(z["site"])
                if name not in case["sites"]:
                    continue
                if int(z["lead"]) != h or int(z["issue"]) != case["issue"]:
                    raise ValueError("Mismatched radar launch")
                x = z["features"]
                initial, motion = z["initial"].astype("f"), z["motion"].astype("f")
                i, j = z["rows"], z["cols"]
                prob = storm_model.probabilities(radar, x)
                raw = storm_model.forecast(prob, gates[h - 1], initial)
                products[name] = (i, j, tracked.apply(i, j, x[:, -8:-6], h, initial, motion, raw))
        for a, name in zip(slices(case["sizes"]), case["sites"], strict=True):
            i, j, reference = products[name]
            if not (np.array_equal(i, case["row"][a]) and np.array_equal(j, case["col"][a])):
                raise ValueError("Unaligned radar tile")
            yield {
                "issue": int(case["issue"]),
                "day": day,
                "h": h,
                "site": name,
                "i": i,
                "j": j,
                "reference": reference,
                "sky": bg[a],
                "contrast": contrast[a],
                "target": case["y"][a],
            }


def cache_development() -> None:
    """Cache the 2025 paired fields once to compare fusion approaches at low cost."""
    info = {}
    folder = OUT / "development-pairs"
    folder.mkdir(exist_ok=True)
    selected = json.loads((OUT / "selection.json").read_text())
    names = []
    for case in paired("development", info):
        if not 20250101 <= case["day"] < 20260101:
            raise ValueError("Only development dates are eligible")
        path = folder / f"{case['day']}-{case['site']}.npz"
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **case)
        path.with_suffix(".part").replace(path)
        names.append((path.name, sha(path)))
    if info != selected["dev"]:
        raise ValueError("Development schedule changed")
    save(folder / "pairs.json", {"info": info, "files": selected["files"], "names": names})
    LOG.info("Cached %d development site dates", len(names))


def compare(split: str) -> None:
    """Use only valid common points, without weighting the score by radar density."""
    selected = json.loads((OUT / "selection.json").read_text())
    final = split in ("check", "holdout", "challenge")
    info, scores, leads = {}, {}, []
    for pair in paired(split, info):
        h = pair["h"]
        i, j, reference = pair["i"], pair["j"], pair["reference"]
        leads.append(h)
        # The regional confidence falloff is not a valid mask for a cropped tile.
        valid = np.isfinite(reference)
        y = np.where(valid, pair["target"], np.nan)
        forecasts = {
            "reference": reference,
            f"mixed-{DECAY:.2f}": combine(
                reference, pair["sky"], valid.astype("f"), h, pair["contrast"]
            ),
        }
        for key, v in forecasts.items():
            scores.setdefault(key, []).append(echo_metrics.counts(i, j, y, v))
    results = {
        k: echo_metrics.groups(np.stack(v), np.asarray(leads), hourly=final)
        for k, v in scores.items()
    }
    # The tracked forecast has no comparable published probability distribution.
    for method, groups in results.items():
        for fields in groups.values():
            for thresholds in fields.values():
                for row in thresholds.values():
                    row.pop("brier")
        t = groups["1-12"]["reflectivity"]["20"]
        LOG.info(
            "%s CSI %.4f FSS %.4f bias %.4f edges %.4f",
            method,
            t["csi"],
            t["fss_33km"],
            t["bias"],
            t["forecast_edges"],
        )
    save(
        OUT / f"compare-{split}.json",
        {
            "info": info,
            "site_dates": len(leads),
            "reference": sha(STORM / "verification.json"),
            "files": selected["files"],
            "results": results,
            "decay": DECAY,
            "core_weight": CORE_WEIGHT,
            "radar_power": RADAR_POWER,
            "anchor": ANCHOR,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "split", choices=("development", "check", "holdout", "challenge", "prepare")
    )
    action = parser.parse_args().split
    if action == "prepare":
        cache_development()
    else:
        compare(action)
