"""Collect development-only local weather and adjacent-hour rain transitions.

Predictors use a single forecast frame. Each training target is the joint
state of two observed 20 dBZ indicators. No measured indicator, motion from
future scans, station identifier or case index enters the feature vectors.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import episode_pairs, storm_motion
from scripts.fart_moisture.diagnostics import SUBSET
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
COLUMNS = (
    "p20",
    "p5",
    "p35",
    "q20",
    "q5",
    "q35",
    "anchor20",
    "anchor5",
    "anchor35",
    "near20",
    "near35",
    "pop",
    "amount",
    "thunder",
    "lead",
    "temp",
    "spread",
    "rh700",
    "omega",
    "shear",
    "deficit",
    "saturation",
    "lower",
    "middle",
    "tendency",
    "parcel",
    "import",
    "condense",
    "convergence",
    "depth",
    "vapor",
    "slope",
    "speed",
    "upstream",
    "upwind_wet",
    "downstream",
    "gradient",
    "along",
    "mixing",
    "local",
    "region",
    "contrast",
    "terrain",
)
JOINT = ("dry", "start", "clear", "stay")


def count(image: np.ndarray) -> np.ndarray:
    return cv2.boxFilter(
        image.astype("f"), -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT
    )[SUBSET]


def labels(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Mismatched measurements")
    ok = np.isfinite(a) & np.isfinite(b)
    flags = np.where(a >= 20.0, 2, 0) + np.where(b >= 20.0, 1, 0)
    pairs = np.stack([count(ok & (flags == k)) for k in range(4)], axis=-1)
    if not np.array_equal(pairs.sum(-1), count(ok)):
        raise ValueError("Incorrect movement counts")
    return pairs.astype("u1")


def weather(
    mask: np.ndarray,
    wx: np.ndarray,
    local: np.ndarray,
    near: np.ndarray,
    p: np.ndarray,
    base: np.ndarray,
    col: np.ndarray,
    flow: np.ndarray,
    z: np.ndarray,
    lead: int,
) -> np.ndarray:
    """On the 15 km grid, sample a one-hour steering path in either direction."""
    if (
        mask.dtype != bool
        or p.shape != (*mask.shape, 8)
        or flow.shape != (*mask.shape, 2)
        or col.shape != (*mask.shape, 12)
        or not 13 <= lead <= 60
    ):
        raise ValueError("Unknown forecast coverage")
    a, b, c, _, d, e, f, _ = np.moveaxis(p, -1, 0)
    pop, rate, thunder, rh, w = np.moveaxis(wx, -1, 0)
    temp, dew, _, _, _, _, shear = np.moveaxis(local, -1, 0)
    (
        sat,
        low,
        mid,
        deficit,
        tendency,
        parcel,
        imported,
        excess,
        conv,
        depth,
        vapor,
        slope,
    ) = np.moveaxis(col, -1, 0)
    atmospheric = np.where(
        mask[..., None], np.stack([b, sat, pop, mask], axis=-1), 0.0
    ).astype("f")

    def signed(g: np.ndarray) -> np.ndarray:
        return np.where(
            g[..., 3:4] > 0.85,
            g[..., :3] / g[..., 3:4].clip(0.1) - atmospheric[..., :3],
            0.0,
        )

    incoming = signed(storm_motion.sample(atmospheric, flow))
    outgoing = signed(storm_motion.sample(atmospheric, -flow))
    region = signed(
        cv2.GaussianBlur(atmospheric, (0, 0), 2.2, borderType=cv2.BORDER_CONSTANT)
    )
    nearby = signed(
        cv2.GaussianBlur(atmospheric, (0, 0), 1.0, borderType=cv2.BORDER_CONSTANT)
    )
    values = [
        b,
        a,
        c,
        e,
        d,
        f,
        base[..., 1],
        base[..., 0],
        base[..., 2],
        near[..., 0],
        near[..., 1],
        pop,
        rate,
        thunder,
        np.full_like(pop, (lead - 36.0) / 24.0),
        temp,
        temp - dew,
        np.nan_to_num(rh, nan=60.0),
        np.nan_to_num(w),
        shear,
        deficit,
        sat,
        low,
        mid,
        tendency,
        parcel,
        imported,
        excess,
        conv,
        depth,
        vapor,
        slope,
        np.hypot(flow[..., 0], flow[..., 1]),
        incoming[..., 0],
        incoming[..., 1],
        outgoing[..., 0],
        incoming[..., 0] - outgoing[..., 0],
        incoming[..., 2] - outgoing[..., 2],
        incoming[..., 1] - outgoing[..., 1],
        nearby[..., 0],
        region[..., 0],
        nearby[..., 2],
        z,
    ]
    out = np.stack(values, axis=-1).astype("f")
    out[~mask] = 0.0
    if not np.isfinite(out).all() or out.shape[-1] != len(COLUMNS):
        raise ValueError("Incomplete weather predictors")
    return out


def extract(row: dict) -> np.ndarray:
    flow = storm_motion.Wind.from_patch(row).layer("700", 0.83)[SUBSET] / 5.0
    return weather(
        row["coarse"],
        row["wx"][SUBSET].astype("f"),
        row["surface"].astype("f"),
        row["near"][SUBSET].astype("f"),
        row["forecast"][1].astype("f"),
        row["forecast"][0].astype("f"),
        row["columns"].astype("f"),
        flow,
        row["air"][..., 5].astype("f"),
        int(row["lead"]),
    )


def collect(root: Path, folder: Path, limit: int = 0) -> None:
    t = time.monotonic()
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir()
    info = {
        "forecast": episode_pairs.FORECAST,
        "obs": episode_pairs.OBSERVED,
        "code": sha(Path(__file__)),
        "limit": limit,
        "columns": COLUMNS,
        "joint": JOINT,
        "files": {},
    }
    data = []

    def flush() -> None:
        path = folder / f"b{len(info['files']):04d}.npz"
        archive(path, **{k: np.concatenate([d[k] for d in data]) for k in data[0]})
        data.clear()
        info["files"][path.name] = sha(path)

    for n, (rows, y) in enumerate(episode_pairs.development(root, limit)):
        r = rows[1]
        pairs = labels(*y)
        use = (pairs.sum(-1) >= 20) & r["coarse"]
        input_values = extract(r)
        loc = np.nonzero(use.ravel())[0]
        data.append(
            {
                "x": input_values[use].astype("f2"),
                "y": pairs[use],
                "lead": np.full(len(loc), r["lead"], "u1"),
                "valid": np.full(len(loc), r["valid"], "i4"),
                "pair": np.full(len(loc), n, "i4"),
                "index": loc.astype("i2"),
            }
        )
        if (n + 1) % 200 == 0:
            flush()
            if (n + 1) % 1000 == 0:
                LOG.info(
                    "Saved %s paired frames in %.1f s", n + 1, time.monotonic() - t
                )
    if data:
        flush()
    write(folder / "manifest.json", info)
    LOG.info(
        "Collected %s files, %.1f s, %s",
        len(info["files"]),
        time.monotonic() - t,
        sha(folder / "manifest.json"),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    collect(args.root, args.dest, args.limit)
