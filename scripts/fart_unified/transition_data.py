"""Separate measured state-change targets for the private echo network.

Training examples use 2020–24 launches with same-year endpoints. No previous
verification volume is a model feature. Keep observed and forecast-conditioned
losses separate so a model without earlier radar labels can be compared fairly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture.following_inputs import center
from scripts.fart_moisture.following_verify import observed
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    lagged,
    path_model,
    region_fit,
    region_model,
    transition_archive,
    transport,
)
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_model as net

LOG = logging.getLogger(__name__)
N = 24513


def outcomes(
    folder: Path, meta: dict, frame: src.Frame, short: bool = False
) -> np.ndarray:
    (s, h), y = arrays.read_file(folder, meta, frame.t, "y")
    use = arrays.same_year(frame.t, h) & (h >= 4)
    if short:
        use &= h <= 12
    if (
        not np.array_equal(frame.s, s[use])
        or not np.array_equal(frame.h, h[use])
        or y[use].shape != frame.mask.shape
        or np.isinf(y[use]).any()
    ):
        raise ValueError("Measured endpoints missing or reordered")
    d = np.where(frame.mask, y[use], np.nan)
    if not np.isfinite(d).any((1, 2)).all():
        raise ValueError("Unmeasured endpoint")
    return d


class Earlier:
    def __init__(self, root: Path, pin: str):
        self.path = transition_archive.base(root) / "radar"
        rec = archive.read(self.path / "receipt.json", pin)
        cfg = archive.read(self.path / "method.json", rec["method"])
        if (
            cfg["plan"] != src.PLAN
            or rec["plan"] != src.PLAN
            or cfg["source"] != digest(Path(transition_archive.__file__))
            or cfg["observations"] != digest(Path(transition_archive.radar.__file__))
            or cfg["volume"]
            != digest(Path(transition_archive.radar.storm_archive.__file__))
            or not 0.9 * 19588 <= len(rec["files"]) <= rec["requests"] == 19588
        ):
            raise ValueError("Changing radar inventory")
        self.available = rec["files"]

    def get(self, frame: src.Frame) -> tuple:
        z = np.full((len(frame.h), 2, 128, 128), lagged.UNKNOWN, "u1")
        for i, (site, lead) in enumerate(zip(frame.s, frame.h, strict=True)):
            for j in range(2):
                h = int(lead) - 2 + j
                when = frame.t + h
                key = f"{site}-{when}"
                if key not in self.available:
                    continue
                found = observed(self.path, str(site), when, center(str(site)), h)
                if found is None or found[1] != self.available[key]:
                    raise ValueError("Earlier verification changed")
                a = found[2]
                z[i, j] = lagged.encode(a, np.isfinite(a) & frame.mask[i])
        return tuple(
            transport.ordered(z, frame.wx, frame.s, k) for k in ("static", "advect")
        )


def partition(h: np.ndarray, end: np.ndarray, year: np.ndarray) -> tuple:
    split = region_fit.CHANGE
    if (
        h.shape != end.shape
        or h.shape != year.shape
        or h.ndim != 1
        or np.any((h < 4) | (h > 60) | (year < 2020) | (year > 2024))
    ):
        raise ValueError("Training calendar only")
    fit = np.flatnonzero(year < 2024)
    stop = np.flatnonzero((year == 2024) & (end < split))
    calibrate = np.flatnonzero((year == 2024) & (end - h >= split + 72))
    if (
        min(len(fit), len(stop), len(calibrate)) == 0
        or end[fit].max() >= (end[stop] - h[stop]).min()
        or end[stop].max() + 72 >= (end[calibrate] - h[calibrate]).min()
    ):
        raise ValueError("Split overlaps")
    return fit, stop, calibrate


@dataclass
class Data:
    x: torch.Tensor
    lead: torch.Tensor
    y: torch.Tensor
    c: torch.Tensor
    h: np.ndarray
    year: np.ndarray
    end: np.ndarray

    def split(self) -> tuple:
        a = partition(self.h, self.end, self.year)
        if (
            len(self.h) != N
            or (self.h <= 12).sum() != 7648
            or (self.h[a[0]] > 12).sum() != 13257
            or any(
                np.sum((self.h[idx] >= lo) & (self.h[idx] <= hi)) < 80
                for idx in a
                for _, lo, hi in net.RANGES
            )
        ):
            raise ValueError("Fewer cases than required")
        return a

    def take(self, idx: np.ndarray, device: str = "mps") -> tuple:
        key = torch.from_numpy(idx)
        x, lead, y, c = (
            a.index_select(0, key).to(device=device, dtype=torch.float32)
            for a in (self.x, self.lead, self.y, self.c)
        )
        return x.permute(0, 3, 1, 2), lead, y, c.permute(0, 3, 1, 2)


def load(
    root: Path, pin: str, radar: str | None = None, *, paired: bool = False
) -> Data:
    if paired and not radar:
        raise ValueError("Paired comparison needs the verified earlier radar receipt")
    t0 = time.monotonic()
    srcs = src.Daily(root, "train", pin)
    labels = arrays.receipt(root, "train", "outcomes", arrays.OUTCOMES["train"])
    folder = srcs.source.home / "outcomes"
    earlier = Earlier(root, radar) if radar else None
    channels = path_model.INPUT if paired else src.CHANNELS
    counts = (
        path_model.COUNTS if paired else 2 * ((net.TOTAL if radar else net.PREDICT) - 1)
    )
    x = np.empty((N, 32, 32, channels), "f2")
    y = np.empty((N, 128, 128), "u1")
    c = np.empty((N, 32, 32, counts), "u1")
    h, year, end = np.empty((3, N), "i4")
    i = 0
    for j, t in enumerate(srcs.issues, 1):
        frame = srcs.get(t)
        ix = slice(i, i + len(frame.s))
        past = frame.history()
        x[ix] = path_model.inputs(frame, past) if paired else frame.inputs(past)
        h[ix] = frame.h
        year[ix] = arrays.training_split(t, frame.h)
        end[ix] = t + frame.h.astype("i4")
        y[ix] = region_model.targets(outcomes(folder, labels, frame))
        if paired:
            c[ix] = path_model.counts(y[ix], past, earlier.get(frame))
        else:
            c[ix, :, :, : 2 * net.HISTORY] = net.forecast_counts(y[ix], past)
            if earlier is not None:
                c[ix, :, :, 2 * net.HISTORY :] = net.radar_counts(
                    y[ix], earlier.get(frame), past[0]
                )
        i += len(frame.s)
        if j in (1, 10, len(srcs.issues)) or j % 200 == 0:
            LOG.info(
                "Inputs and training labels %d/%d, %.1fs", i, N, time.monotonic() - t0
            )
    if i != N:
        raise ValueError("Missing transitions")
    data = Data(
        torch.from_numpy(x),
        torch.from_numpy(net.weights(h)),
        torch.from_numpy(y),
        torch.from_numpy(c),
        h,
        year,
        end,
    )
    data.split()
    return data
