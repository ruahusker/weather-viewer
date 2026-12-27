"""Replay the archived radar and sky forecasts before sharpening.

Use the production station distances, tracked radar calibration, satellite
networks and the historical point verification geometry. The site archives
have no neighboring radars. As in echo_compare, use full radar confidence
for available points inside each disc, and score the inner portion separately.
This program reads predictors and geography only. Do not read y or target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from pipeline.plains import (
    echo_background,
    echo_domain,
    echo_examples,
    echo_holdout,
    echo_holdout_cases,
    echo_scores,
    storm_model,
    storm_track,
)
from pipeline.plains.domain import grid, mask
from pipeline.plains.echo_blend import combine
from pipeline.plains.interpolation import xy
from pipeline.plains.local_bias import locations
from pipeline.plains.observations import instant
from scripts.fart_moisture.forecasts import BASE, PINS, sha

LOG = logging.getLogger(__name__)
STORM = BASE.parent / "fart-echo-12-track-v1"
SKY = BASE.parent / "fart-echo-domain-v1"
LOCKS = {
    SKY: "bcff35a6ef544857a77d969769876f7fbdd77e04f1159f28aeab0e6a4de3aa8c",
    STORM: "b68376d886743d5642b4c397484c6d1ddd3953d7cd9e410f57fa90ede84261b1",
}
SAMPLES = ("development", "check", "v1", "v2a", "v2b")


def check(folder: Path) -> dict:
    source = folder / "manifest.json"
    if sha(source) != LOCKS[folder]:
        raise ValueError("Change to radar or satellite forecaster")
    data = json.loads(source.read_bytes())
    if data["parent"] != PINS[BASE] or any(
        sha(folder / name) != v for name, v in data["files"].items()
    ):
        raise ValueError("Changed calibration")
    report = json.loads((folder / "verification.json").read_bytes())
    if not report["approved"]:
        raise ValueError("Unapproved archive")
    return report


def inputs(sample: str) -> Iterator[tuple[int, int, int, Path, str]]:
    if sample not in SAMPLES:
        raise ValueError("Unknown archive")
    alternate = sample in SAMPLES[2:]
    if alternate:
        base = echo_holdout.folder(sample)
        context = sha(base / echo_holdout_cases.CONTEXT.name)
        plan = echo_holdout.schedule(sample)
        directory = base / echo_holdout_cases.FEATURES.name
    else:
        context = sha(echo_scores.CONTEXT)
        plan = echo_scores.schedule()
        directory = echo_scores.STORE / sample
    for day, t, h in plan:
        day, t, h = int(day), int(t), int(h)
        path = directory / f"{day}.npz"
        year = 2025 if sample == "development" else 2026
        if 4 <= h <= 12 and day // 10000 == year and path.is_file():
            # storm_dates uses a 24Z launch keyed by the prior selection day.
            selection_hour = t - int(not alternate and t % 24 == 0)
            if int(instant(selection_hour).strftime("%Y%m%d")) != day:
                raise ValueError("Mismatched issue")
            yield day, t, h, path, context


def sources(sample: str, day: int) -> list[Path]:
    return (
        echo_holdout_cases.sources(day, sample)
        if sample in SAMPLES[2:]
        else echo_examples.sources(day)
    )


class Tracking:
    def __init__(self) -> None:
        report = check(SKY)
        info = check(STORM)
        if report["selection"]["dependencies"] != echo_scores.source_files():
            raise ValueError("Replay code differs from verified release")
        self.sky = echo_background.read_models(SKY)
        self.cuts = echo_background.read_cuts(SKY)
        self.response = echo_background.read_response(SKY)
        self.radar = storm_model.read_models(STORM)
        self.gates = storm_model.read_cuts(STORM)
        self.detail = storm_track.restore(info["detail"])
        self.lon, self.lat = grid()
        self.tree = cKDTree(xy(locations()[1]))

    def replay(
        self, sample: str, day: int, t: int, h: int, path: Path, context: str
    ) -> dict:
        with np.load(path, allow_pickle=False) as z:
            if (
                int(z["day"]),
                int(z["issue"]),
                int(z["lead"]),
                str(z["context"]),
                int(z["version"]),
            ) != (day, t, h, context, echo_scores.env.VERSION):
                raise ValueError("Wrong atmospheric context")
            x = z["x"]
            sizes = z["sizes"]
            y0, x0 = z["rows"], z["cols"]
            names = z["sites"].tolist()
            cases = str(z["cases"])
        if (
            len(set(names)) != len(sizes)
            or len(names) != len(sizes)
            or not mask()[y0, x0].all()
            or x.shape != (sum(sizes), echo_scores.env.CHANNELS)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Corrupt inputs")
        points = np.column_stack((self.lon[y0, x0], self.lat[y0, x0]))
        distance = self.tree.query(xy(points), k=[4])[0].astype("f").ravel()
        contrast = np.empty(len(x), "f")
        bg = echo_domain.forecast(
            self.sky,
            self.cuts[:, h - 1],
            x,
            echo_domain.smoothstep((distance - 145) / 180),
            response=self.response[h - 1],
            contrast=contrast,
        )
        radar = np.empty_like(bg)
        idx = 0
        parts = hashlib.sha256()
        blocks = list(echo_scores.slices(sizes))
        for f in sources(sample, day):
            with np.load(f, allow_pickle=False) as data:
                site = str(data["site"])
                if sample == "development" and site in echo_examples.COAST:
                    continue
                if (
                    site != names[idx]
                    or int(data["issue"]) != t
                    or int(data["lead"]) != h
                    or str(data["context"]) != context
                ):
                    raise ValueError("Unmatched radar issue")
                rows, cols = data["rows"], data["cols"]
                features = data["features"]
                a, b = data["initial"].astype("f"), data["motion"].astype("f")
            parts.update(sha(f).encode())
            sl = blocks[idx]
            if not (np.array_equal(y0[sl], rows) and np.array_equal(x0[sl], cols)):
                raise ValueError("Unaligned radar coordinates")
            probs = storm_model.probabilities(self.radar, features)
            raw = storm_model.forecast(probs, self.gates[h - 1], a)
            radar[sl] = self.detail.apply(rows, cols, features[:, -8:-6], h, a, b, raw)
            idx += 1
        if parts.hexdigest() != cases or idx != len(names):
            raise ValueError("Changed radar cases")
        tracked = combine(radar, bg, np.isfinite(radar).astype("f"), h, contrast)
        if not np.isfinite(tracked).all():
            raise ValueError("Nonfinite composite")
        return {
            "sites": names,
            "sizes": sizes,
            "rows": y0,
            "cols": x0,
            "issue": t,
            "day": day,
            "lead": h,
            "composite": tracked[:, :2],
            "radar": radar[:, :2],
            "sky": bg[:, :2],
            "input": sha(path),
        }


def build(root: Path, sample: str, limit: int = 0) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = Tracking()
    start = time.monotonic()
    jobs = list(inputs(sample))
    if not jobs:
        raise ValueError("Empty study")
    directory = root / sample / "tracked"
    directory.mkdir(exist_ok=True, parents=True)
    done = []
    for i, job in enumerate(jobs[: limit or None], 1):
        path = directory / job[3].name
        if not path.exists():
            result = model.replay(sample, *job)
            with path.with_suffix(".part").open("wb") as f:
                np.savez(f, **result)
            path.with_suffix(".part").replace(path)
        done.append([path.name, sha(path)])
        if i % 30 == 0 or i == len(jobs) or i <= 2:
            LOG.info(
                "%s %d/%d in %.1fs", sample, i, len(jobs), time.monotonic() - start
            )
    if len(done) == len(jobs):
        record = json.dumps(
            {
                "cohort": sample,
                "locks": {p.name: v for p, v in LOCKS.items()},
                "files": done,
                "source": sha(Path(__file__)),
            },
            sort_keys=True,
            indent=1,
        )
        index = directory / "forecasts.json"
        if index.exists() and index.read_text() != record:
            raise ValueError("Forecast archive changed")
        index.write_text(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("sample", choices=SAMPLES)
    p.add_argument("--limit", type=int, default=0)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = p.parse_args()
    build(args.root, args.sample, args.limit)
