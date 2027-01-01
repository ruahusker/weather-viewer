"""Prepare cached r38 site predictors on the M5. Keep labels separate.

Training and development labels are written through a separate invocation.
There is no 2026 label mode in this program.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_cloud as cloud
from pipeline.plains import pacific_transport as tr
from scripts.r38_windows import CENTERS, OBS, at_launch, indices, issue_hour, labels

LOG = logging.getLogger(__name__)
N = len(CENTERS)
PIXELS = 128
NF = bands.FINE * PIXELS**2
NC = bands.COARSE * (PIXELS // 4) ** 2


def inputs(directory: Path, year: int) -> list[Path]:
    """Return one path per launch. Compact files and memory maps are exclusive."""
    paths = sorted(directory.glob(f"{year}??????.np[yz]"))
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Duplicate feature pack")
    return paths


def read_pack(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            a = f["x"]
    else:
        a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.dtype != np.int8 or a.shape != (18, N, NF + NC):
        raise ValueError("Wrong scene layout")
    return a


def write_pack(path: Path, x: np.ndarray) -> None:
    """Lossless fast deflate for low-disk hosts. No extra quantization."""
    tmp = path.with_suffix(f".tmp{path.suffix}")
    if path.suffix == ".npz":
        with (
            zipfile.ZipFile(
                tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as f,
            f.open("x.npy", "w") as stream,
        ):
            np.lib.format.write_array(stream, x, allow_pickle=False)
    else:
        np.save(tmp, x, allow_pickle=False)
    tmp.replace(path)


@lru_cache(maxsize=1)
def geometry() -> tuple:
    r, c = indices()
    positions = np.stack([r[:, 0, 0], c[:, 0, 0]], 1)
    target = bands.Target.make(r[OBS].reshape(-1, PIXELS), c[OBS].reshape(-1, PIXELS))
    return positions, target


def initial(root: Path, stamp: str) -> tr.LaunchRadar:
    r = at_launch(root, stamp)
    return tr.LaunchRadar(r.dbz, r.times, geometry()[0])


def packed(
    root: Path,
    stamp: str,
    model: cloud.CloudEvolution,
    raw: tr.LaunchRadar,
    branch: int = 2,
) -> np.ndarray:
    with (
        np.load(root / "atmos" / f"{stamp}.npz") as a,
        np.load(root / "archive/goes" / f"{stamp}.npz") as f,
    ):
        forecast = bands.Scene(issue_hour(stamp), a, f, raw, model, branch=branch)
    return pack_scene(forecast)


def pack_scene(forecast, *, evidence: np.ndarray | None = None) -> np.ndarray:
    target = geometry()[1]
    result = np.empty((18, N, NF + NC), dtype="int8")
    for h in range(1, 19):
        fine, coarse = forecast.features(h, target)
        if evidence is not None:
            evidence[h - 1] = forecast.support(h, target).reshape(N, PIXELS, PIXELS)
        for view, source in (
            (result[h - 1, :, :NF], fine),
            (result[h - 1, :, NF:], coarse),
        ):
            c, _, w = source.shape
            view[:] = source.reshape(c, N, w, w).transpose(1, 0, 2, 3).reshape(N, -1)
    return result


def save_labels(root: Path, stamp: str) -> None:
    if int(stamp[:4]) > 2025:
        raise ValueError("Reserved verification launch")
    obs = labels(root, stamp)
    folder = root / "truth"
    folder.mkdir(exist_ok=True)
    file = folder / f"{stamp}.npz"
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        issue=issue_hour(stamp),
        dbz=obs.dbz[:, :, 16:-16, 16:-16],
        times=obs.times,
        ceiling=obs.ceiling,
        distance=obs.distance[OBS].astype("f"),
    )
    tmp.replace(file)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--labels", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--partial", action="store_true", help="Permit missing radar sites")
    p.add_argument(
        "--shard", nargs=2, type=int, metavar=("INDEX", "COUNT"), default=(0, 1)
    )
    p.add_argument("--branch", type=int, default=2, choices=(0, 1, 2))
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    root = opt.root
    if opt.labels and max(opt.years) > 2025:
        raise ValueError("Locked test")
    model = None if opt.labels else cloud.load(root / "work/cloud.pt")
    dest = root / ("features" if opt.branch == 2 else f"sensitivity{opt.branch}")
    dest.mkdir(exist_ok=True)
    done = 0
    start = time.monotonic()
    for year in opt.years:
        calendar = json.loads((root / "obs" / f"origins-{year}.json").read_text())
        index, parts = opt.shard
        for row in calendar[index::parts]:
            stamp = row["stamp"]
            ncr = root / "ncr" / stamp
            count = sum((ncr / f"{site}.npz").is_file() for site in CENTERS)
            if count < 1 or (count < N and not opt.partial):
                continue
            if opt.labels:
                save_labels(root, stamp)
            else:
                if not all(
                    (root / k / f"{stamp}.npz").is_file()
                    for k in ("atmos", "archive/goes")
                ):
                    continue
                file = dest / f"{stamp}.npy"
                info = dest / f"{stamp}.json"
                raw = initial(root, stamp)
                meta = {
                    "version": bands.VERSION,
                    "issue": issue_hour(stamp),
                    "branch": opt.branch,
                    "start": raw.seconds.tolist(),
                }
                if (
                    info.is_file()
                    and file.is_file()
                    and json.loads(info.read_text()) == meta
                ):
                    continue
                out = packed(root, stamp, model, raw, opt.branch)
                tmp = file.with_suffix(".tmp.npy")
                np.save(tmp, out)
                tmp.replace(file)
                info.write_text(json.dumps(meta))
            done += 1
            if done == 1 or done % 10 == 0:
                LOG.info(
                    "%s %d complete %s %.1fs",
                    stamp,
                    done,
                    "labels" if opt.labels else "predictors",
                    time.monotonic() - start,
                )
            if opt.limit and done >= opt.limit:
                break
        if opt.limit and done >= opt.limit:
            break
    LOG.info("Total %d in %.1fs", done, time.monotonic() - start)


if __name__ == "__main__":
    main()
