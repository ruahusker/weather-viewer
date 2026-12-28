"""Project the independent pre-2026 Level II composites for training and development.

Only the supervised data loader and evaluator may use these outcomes. Sampling
older launches for a valid time does not create additional independent storms.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import samples
from scripts.fart_moisture.following_inputs import center
from scripts.fart_storm import archive, cases
from scripts.fart_unified import calendar, satellite

LOG = logging.getLogger(__name__)
PINS = {
    "extra": "72232826323a8b64ffe713d2b342b98ae95ab4022dda623db14049469d88e617",
    "fit": "b51c8e8fa53e8899ab9ea8239ba5643090db1e3837a1308cb968d01d2a0b92d4",
}
GROUPS = ("train", "development", "extra", "fit")


@lru_cache(maxsize=512)
def read(path: Path, site: str, t: int, valid: int) -> tuple[np.ndarray, str, str]:
    """Check each observation against the latest historical launch in its family."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    outcome = meta["outcome"]
    stamp = datetime.fromisoformat(meta["issue"])
    if (
        stamp != instant(t)
        or int(meta["lead"]) != valid - t
        or meta["site"] != site
        or len(outcome["sha256"]) != 64
        or not np.allclose(
            ANTENNAS[site], [outcome["lon"], outcome["lat"]], atol=0.12, rtol=0
        )
    ):
        raise ValueError(f"Unmatched supervised scan {path}")
    inputs = {"valid": valid, "issue": t, "lead": valid - t}
    record = {"path": str(path.resolve()), "site": site, "scan": outcome["sha256"]}
    y = samples.observed(inputs, record, np.array(center(site)))
    if not np.isfinite(y).any() or np.isinf(y).any():
        raise ValueError("Empty training label")
    return y.astype("f2"), outcome["sha256"], digest(path)


def single(rows: list[calendar.Case]) -> tuple:
    arrays, raw, archive_files = [], [], []
    for case in rows:
        t, h = case.t, case.lead
        end = 2024 if case.split == "train" else 2025
        if (
            t > case.source_t
            or instant(t + h).year > end
            or instant(t + h).year != case.day // 10000
        ):
            raise ValueError("Invalid time split")
        y, scan, sha = read(case.path(), case.radar, case.source_t, t + h)
        arrays.append(y)
        raw.append(scan)
        archive_files.append(sha)
    return np.stack(arrays), raw, archive_files


def save(
    folder: Path,
    method: str,
    t: int,
    pairs: list[tuple[str, int]],
    y: np.ndarray,
    signatures: list[str],
) -> str:
    if not pairs or len(pairs) != len(set(pairs)) or y.shape != (len(pairs), 128, 128):
        raise ValueError("Target dimensions")
    dest = folder / f"{t}.npz"
    sites = np.array([s for s, h in pairs])
    leads = np.array([h for s, h in pairs])
    if not dest.is_file():
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f,
                issue=t,
                site=sites,
                lead=leads,
                method=method,
                y=y,
                source=signatures,
            )
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        if (
            int(z["issue"]) != t
            or str(z["method"]) != method
            or not np.array_equal(z["site"], sites)
            or not np.array_equal(z["lead"], leads)
            or not np.array_equal(z["source"], signatures)
            or not np.array_equal(z["y"], y, equal_nan=True)
        ):
            raise ValueError("Changed training observations")
    return digest(dest)


def run(root: Path, group: str) -> None:
    if group not in GROUPS:
        raise ValueError("No reserve outcomes in this study")
    folder = root / "unified" / group / "outcomes"
    folder.mkdir(parents=True, exist_ok=True)
    method = freeze(
        folder / "method.json",
        {
            "group": group,
            "code": digest(Path(__file__)),
            "calendar": digest(Path(calendar.__file__)),
            "projection": digest(Path(samples.__file__)),
            "receipt": PINS.get(group),
            "plan": satellite.PLANS.get(group),
        },
    )
    files = {}
    count = 0
    seen = {}
    started = time.monotonic()
    if group in PINS:
        plan = satellite.PLANS[group]
        info = cases.load(root, group, plan)
        src = root / "storm" / group / "labels"
        receipt = archive.read(src / "receipt.json", PINS[group])
        for t in cases.launches(info):
            f = src / f"{t}.npz"
            if digest(f) != receipt["files"][str(t)]:
                raise ValueError("Label checksum")
            with np.load(f, allow_pickle=False) as z:
                archive.aligned(z, info, t, receipt["method"])
                y = z["y"].reshape(-1, 128, 128)
            pairs = [
                (site, h + k) for site, h in cases.pairs(info, t) for k in range(3)
            ]
            files[str(t)] = save(folder, method, t, pairs, y, [digest(f)])
            count += np.isfinite(y).any((1, 2)).sum()
        if count != receipt["scans"]:
            raise ValueError("Incomplete receipt")
        unique = int(count)
    else:
        for t, rows in calendar.proposals().items():
            if rows[0].split != group:
                continue
            y, raw, signatures = single(rows)
            pairs = [(x.radar, x.lead) for x in rows]
            for (site, h), scan in zip(pairs, raw, strict=True):
                if seen.setdefault(scan, (site, t + h)) != (site, t + h):
                    raise ValueError("One radar volume counted at two times")
            files[str(t)] = save(folder, method, t, pairs, y, signatures)
            count += len(rows)
            if len(files) % 240 == 0:
                LOG.info(
                    "%s %d launches %d labels, %.1fs",
                    group,
                    len(files),
                    count,
                    time.monotonic() - started,
                )
        unique = len(seen)
    LOG.info(
        "%s %d examples %d distinct volumes %s",
        group,
        count,
        unique,
        freeze(
            folder / "receipt.json",
            {"method": method, "files": files, "count": int(count), "unique": unique},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS, nargs="+")
    a = p.parse_args()
    for g in a.group:
        run(a.root, g)
