"""Independent continuation of FART on its 84-hour forecast time axis.

Use exactly one observation window for both networks. Keep earlier surface
forecasts and every balloon launch prediction. A small decaying offset can smooth
the transition to the new ensemble. The additional day has its own hourly
model output and its own bias and probability calibration.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .calibration import Calibration
from .companions import configured
from .coverage import HORIZON, NATIONAL
from .forecast import Forecaster, constrain, interpolate_profiles
from .interpolation import Analysis
from .records import Window

FIRST = 61
LAST = 84
OVERLAP = FIRST - 1
LEADS = np.arange(OVERLAP, LAST + 1)
MAX_SHIFT = np.array([5, 5, 4, 4, 4, 5, 3, 25, 2], np.float32)


def join_profiles(
    earlier: np.ndarray, later: np.ndarray, now: int
) -> tuple[np.ndarray, tuple[int, int]]:
    """Bridge the two networks inside a single interval between balloon launches.

    The last hour of the specialist and the first of the continuation may
    interpolate from different predictions of the same two launches. Join
    them at the first 00/12 UTC anchor after F60. Where that is only a few
    hours away, start up to five hours earlier to avoid a one-hour jump.
    Columns applies the same weights to the local pressure correction.
    """
    if (
        earlier.ndim != 4
        or earlier.shape[-1] != 5
        or len(earlier) != OVERLAP + 1
        or later.shape != (len(LEADS), *earlier.shape[1:])
    ):
        raise ValueError("Mismatched upper-air forecasts")
    end = OVERLAP + 12 - (int(now) + OVERLAP) % 12
    start = min(OVERLAP, end - 6)
    joined = np.concatenate((earlier, later[1:]))
    for h in range(start + 1, end):
        weight = (h - start) / (end - start)
        joined[h] = joined[start] * (1 - weight) + joined[end] * weight
    return joined, (start, end)


def offset(earlier: np.ndarray, later: np.ndarray) -> np.ndarray:
    """Bound the difference between the two estimates of the same hour."""
    if earlier.shape != later.shape or earlier.shape[-1] < len(MAX_SHIFT):
        raise ValueError("Mismatched overlapping forecasts")
    return np.clip(
        earlier[..., : len(MAX_SHIFT)] - later[..., : len(MAX_SHIFT)],
        -MAX_SHIFT,
        MAX_SHIFT,
    )


def transition(forecast: np.ndarray, change: np.ndarray, h: int) -> np.ndarray:
    """Ease only continuous fields at the start of the extension."""
    if not FIRST <= h <= LAST:
        raise ValueError("Outside the extended forecast")
    if h < OVERLAP + 6:
        forecast[..., : len(MAX_SHIFT)] += change * ((OVERLAP + 6 - h) / 6) ** 2
        constrain(forecast)
    return forecast


def infer(folder: Path, source: Path, target: Path) -> None:
    if HORIZON != LAST or not NATIONAL:
        raise ValueError("Run the continuation in the 84-hour national process")
    with np.load(source) as f:
        window = Window(f["hours"], f["surface"], f["upper"])
    if window.hours.shape != (1,):
        raise ValueError("Expect one initialization")
    model = Forecaster([folder / f"member-{k}.pt" for k in (1, 2, 3)])
    if any(m["end"] > int(window.hours[0]) for m in model.meta):
        raise ValueError("The extension must predate the issue")
    weather, anchors = model.predict(window, LEADS)
    upper = interpolate_profiles(window, anchors)[0, LEADS]
    with target.open("xb") as out:
        np.savez(out, weather=weather[0], aloft=upper, leads=LEADS, hours=window.hours)


@dataclass
class Continuation:
    """A verified extension from the same launch observations as the main run."""

    folder: Path
    manifest: dict
    scores: dict
    calibration: Calibration
    weather: np.ndarray
    upper: np.ndarray
    change: np.ndarray | None = None

    @classmethod
    def load(
        cls,
        parent: Path,
        workspace: Path,
        now: int,
        window: Window,
        base: np.ndarray,
        profiles: np.ndarray,
    ) -> Continuation | None:
        setup = configured("long", parent, now)
        if setup is None:
            return None
        folder, manifest, scores = setup
        calibration = Calibration.load(folder / "calibration.npz", horizon=LAST)
        if calibration.cutoff >= scores["first_issue"]:
            raise ValueError("Extended calibration overlaps independent testing")
        with TemporaryDirectory(dir=workspace) as tmp:
            source, target = Path(tmp) / "observations.npz", Path(tmp) / "tail.npz"
            np.savez(
                source, hours=window.hours, surface=window.surface, upper=window.upper
            )
            # Isolate the extended network's positional encodings and lead
            # normalizations from the existing 60-hour specialist models.
            env = dict(os.environ, WX_PLAINS_CORE_HOURS=str(LAST))
            env.pop("WX_PLAINS_EXTENDED", None)
            subprocess.run(
                [
                    sys.executable,
                    "-um",
                    "pipeline.plains.long_range",
                    folder,
                    source,
                    target,
                ],
                env=env,
                check=True,
                timeout=150,
            )
            with np.load(target) as data:
                weather, upper = data["weather"], data["aloft"]
                if (
                    not np.array_equal(data["hours"], [now])
                    or not np.array_equal(data["leads"], LEADS)
                    or weather.shape != (len(LEADS), *base.shape[1:])
                    or upper.shape != (len(LEADS), *profiles.shape[1:])
                    or not np.isfinite(weather).all()
                    or not np.isfinite(upper).all()
                ):
                    raise ValueError("Incomplete or unaligned forecast extension")
        return cls(folder, manifest, scores, calibration, weather, upper)

    def surface(
        self, analysis: Analysis, terrain: np.ndarray, now: int, h: int
    ) -> np.ndarray:
        if not OVERLAP <= h <= LAST:
            raise ValueError("Invalid continuation lead")
        i = h - OVERLAP
        raw = analysis.surface(self.weather[i : i + 1], np.array([now + h]), terrain)[0]
        fields = self.calibration.apply(constrain(raw), h, now + h, analysis.layout)
        if h > OVERLAP and self.scores["join"]["adjust"] and h < OVERLAP + 6:
            if self.change is None:
                raise ValueError("Missing overlapping forecast")
            transition(fields, self.change, h)
        if not np.isfinite(fields).all():
            raise ValueError(f"Non-finite continuation F{h:02}")
        return fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "source", "target"):
        parser.add_argument(key, type=Path)
    infer(**vars(parser.parse_args()))
