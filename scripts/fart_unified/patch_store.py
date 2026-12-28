"""Assemble native forcing before training. Restricted to two historical calendars."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, physics
from scripts.fart_unified import patches, satellite

LOG = logging.getLogger(__name__)
GROUPS = ("extra", "fit")


def directory(root: Path, group: str) -> Path:
    if group not in GROUPS:
        raise ValueError("Calibration/development only")
    return root / "unified" / "forcing" / group


def spec(root: Path, info: dict) -> dict:
    group = info["group"]
    pin = satellite.PLANS[group]
    method, _ = archive.index(root, info, pin, "physics")
    return {
        "group": group,
        "driver": method,
        "plan": pin,
        "source": digest(Path(__file__)),
        "sampler": digest(Path(patches.__file__)),
        "arms": list(patches.VARIANTS),
        "variables": list(patches.DRIVERS),
        "thresholds": patches.THRESHOLD.tolist(),
        "hours": [-2, -1, 0, 1, 2],
        "width": patches.WIDTH,
    }


def derive(path: Path) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        site, h, at, offset, x, valid = (
            z["site"],
            z["lead"],
            z["at"],
            z["offset"],
            z["x"],
            z["mask"],
        )
    n = len(h)
    if x.shape != (
        n,
        5,
        physics.SIZE,
        physics.SIZE,
        len(physics.FEATURES),
    ) or not np.all((h >= 13) & (h <= 58)):
        raise ValueError("Incorrect history")
    fields = np.empty((n, 5, len(patches.VARIANTS), 32, 32, patches.WIDTH), "f2")
    seen = np.zeros(3, "i8")
    for i in range(n):
        geom = patches.location(tuple(map(int, at[i])), tuple(map(int, offset[i])))
        fields[i] = geom.summarize(x[i], valid[i])
        region = np.zeros_like(valid[i])
        region[8:72, 8:72] = valid[i, 8:72, 8:72]
        seen[0] += region.sum()
        for j, w in enumerate((geom.point, geom.area), 1):
            selected = np.zeros_like(region)
            selected.ravel()[geom.ids[(w > 0) & geom.valid[..., None]]] = True
            seen[j] += (region & selected).sum()
    return site, h, fields, seen


def process(root: Path, info: dict, method: str, t: int) -> dict:
    g = info["group"]
    path, sha, _ = archive.check(root, info, satellite.PLANS[g], t, "physics")
    dest = directory(root, g) / f"{t}.npz"
    if not dest.exists():
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research capacity")
        s, h, x, seen = derive(path)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f, site=s, lead=h, issue=t, method=method, parent=sha, x=x, seen=seen
            )
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        archive.aligned(z, info, t, method)
        x = z["x"]
        n = len(z["lead"])
        if (
            str(z["parent"]) != sha
            or x.shape != (n, 5, 3, 32, 32, patches.WIDTH)
            or not np.isfinite(x).all()
            or x.dtype != np.float16
        ):
            raise ValueError("Broken summary")
        counts = z["seen"].tolist()
    return {"summary": digest(dest), "source": sha, "counts": counts, "frames": n * 3}


def positions(work: list[int], indices: list[int] | None) -> list[int]:
    if indices is None:
        return work
    if (
        not indices
        or sorted(set(indices)) != sorted(indices)
        or min(indices) < 1
        or max(indices) > len(work)
    ):
        raise ValueError("Invalid subset")
    return [work[i - 1] for i in indices]


def run(root: Path, g: str, subset: list[int] | None, physics_pin: str | None) -> None:
    dest = directory(root, g)
    dest.mkdir(exist_ok=True, parents=True)
    plan = satellite.PLANS[g]
    info = cases.load(root, g, plan)
    ordered = cases.launches(info)
    if bool(physics_pin) == bool(subset):
        raise ValueError("Either prepare selected summaries or verify the full archive")
    known = (
        archive.complete(root, info, plan, "physics", physics_pin)
        if physics_pin
        else None
    )
    tasks = positions(ordered, subset)
    method = freeze(dest / "method.json", spec(root, info))
    files = {}
    start = time.monotonic()
    counts = np.zeros(3, "i8")
    for i, t in enumerate(tasks, 1):
        entry = process(root, info, method, t)
        if known and entry["source"] != known[str(t)]:
            raise ValueError("Different source")
        counts += entry["counts"]
        files[str(t)] = entry
        LOG.info(
            "%s %d/%d issue %d samples %s elapsed %.1fs",
            g,
            i,
            len(tasks),
            t,
            counts.tolist(),
            time.monotonic() - start,
        )
    if known:
        LOG.info(
            "Forcing %s %s",
            g,
            freeze(
                dest / "receipt.json",
                {
                    "physics": physics_pin,
                    "method": method,
                    "files": files,
                    "columns": counts.tolist(),
                },
            ),
        )


class Source:
    def __init__(self, root: Path, g: str, pin: str) -> None:
        self.folder = directory(root, g)
        self.info = cases.load(root, g, satellite.PLANS[g])
        self.rec = archive.read(self.folder / "receipt.json", pin)
        if archive.read(self.folder / "method.json", self.rec["method"]) != spec(
            root, self.info
        ) or sorted(map(int, self.rec["files"])) != sorted(cases.launches(self.info)):
            raise ValueError("Partial or different archive")
        known = archive.complete(
            root, self.info, satellite.PLANS[g], "physics", self.rec["physics"]
        )
        if any(item["source"] != known[t] for t, item in self.rec["files"].items()):
            raise ValueError("Changed solver outputs")

    def read(self, t: int, site: np.ndarray, h: np.ndarray) -> np.ndarray:
        fp = self.folder / f"{t}.npz"
        item = self.rec["files"][str(t)]
        if digest(fp) != item["summary"]:
            raise ValueError("Changed summaries")
        with np.load(fp, allow_pickle=False) as z:
            archive.aligned(z, self.info, t, self.rec["method"])
            if (
                str(z["parent"]) != item["source"]
                or not np.array_equal(np.repeat(z["site"], 3), site)
                or not np.array_equal((z["lead"][:, None] + np.arange(3)).ravel(), h)
            ):
                raise ValueError("Unmatched forcing")
            return z["x"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--positions", type=int, nargs="+")
    mode.add_argument("--physics")
    a = p.parse_args()
    run(a.root, a.group, a.positions, a.physics)
