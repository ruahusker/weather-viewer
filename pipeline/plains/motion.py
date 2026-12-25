"""Advect observed NEXRAD base echoes and GOES infrared cloud structure.

This short-range extrapolation uses two time-bounded instrument snapshots.
It does not create new cells or pretend to resolve individual storms at F48.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from .domain import mask
from .sensors import CORE, RADARS, domestic_coverage, snapshot

LOG = logging.getLogger(__name__)
STEP_MINUTES = 20
cv2.setNumThreads(1)


@dataclass
class Scene:
    """Radar and ABI values with provenance of every contributing measurement."""

    dbz: np.ndarray
    abi: np.ndarray
    info: dict

    @classmethod
    def load(cls, path: Path, when: datetime) -> Scene:
        with path.open("rb") as file, np.load(file, allow_pickle=False) as s:
            info = json.loads(str(s["metadata"]))
            base = s["dbz"].astype(np.float32)
            abi = s["abi"].astype(np.float32)
        feeds = list(info["radar"].values()) + ([info["goes"]] if info["goes"] else [])
        if datetime.fromisoformat(info["time"]) != when or any(
            not 0 <= (when - datetime.fromisoformat(f["end"])).total_seconds() <= 1200 for f in feeds
        ):
            raise ValueError("Unusable observation timestamp")
        for name, record in info["radar"].items():
            if (
                name not in RADARS
                or not (19 < record.get("lat", 0) < 55)
                or not (-130 < record.get("lon", 0) < -65)
                or not record.get("file", "").startswith(f"Level2_{name}_")
            ):
                raise ValueError("Missing or invalid radar location")
        if (
            abi.shape != (2, *base.shape)
            or base[CORE].shape != mask().shape
            or np.isinf(abi).any()
            or np.isinf(base).any()
        ):
            raise ValueError("Unexpected sensor grid")
        measured = np.isfinite(base[CORE][mask()]).mean()
        if not np.isclose(info["coverage"], measured, atol=1e-5):
            raise ValueError("Radar coverage does not match observed cells")
        if not np.isclose(info.get("domestic_coverage", measured), domestic_coverage(base[CORE][mask()]), atol=1e-5):
            raise ValueError("Domestic radar coverage does not match observed cells")
        return cls(base, abi, info)

    @property
    def radar_ready(self) -> bool:
        return self.info.get("domestic_coverage", self.info["coverage"]) >= 0.70


def blur(field: np.ndarray, length: float) -> np.ndarray:
    return cv2.GaussianBlur(field, (0, 0), length)


def imagery(field: np.ndarray, radar: bool = True) -> np.ndarray:
    """Suppress sampling noise and emphasize coherent echo or cloud structure."""
    if radar:
        intensity = (np.nan_to_num(field, nan=-32.0).clip(5, 55) - 5) * 5
    else:
        tb = np.nan_to_num(field, nan=-20.0)
        intensity = ((20 - tb) * 2.5 + (blur(tb, 8) - tb) * 4).clip(0, 255)
    return blur(intensity.astype(np.float32), 1.15)


def velocity(
    previous: np.ndarray,
    current: np.ndarray,
    radar: bool = True,
    minutes: float = STEP_MINUTES,
    width: int = 25,
    smoothing: float = 6.0,
) -> np.ndarray:
    """Estimate backward displacements in pixels per 20 minutes on the latest grid."""
    old, new = imagery(previous, radar), imagery(current, radar)
    flow = cv2.calcOpticalFlowFarneback(new, old, None, 0.5, 4, width, 5, 7, 1.5, 0)
    valid = (np.isfinite(current) & np.isfinite(previous)).astype(np.float32)
    strength = np.minimum(1.0, new / 50) if radar else np.ones_like(new)
    weight = valid * strength
    flow = blur(flow * weight[..., None], smoothing) / np.maximum(blur(weight, smoothing)[..., None], 0.008)
    flow *= STEP_MINUTES / max(minutes, 5.0)
    # Reject extreme displacements produced by deformation or radar boundaries.
    flow /= np.maximum(1.0, np.linalg.norm(flow, axis=-1, keepdims=True) / 18.0)
    return flow


def positions(flow: np.ndarray, steps: float, method: str = "semi") -> np.ndarray:
    """Find source pixels for target positions via backward trajectories."""
    h, w = flow.shape[:2]
    origin = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)
    if method == "straight":
        return origin + flow * steps
    pos = origin
    count = max(1, int(np.ceil(steps)))
    for i in range(count):
        delta = cv2.remap(flow, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pos = pos + delta * (steps / count)
    return pos


def project(field: np.ndarray, pos: np.ndarray, radar: bool) -> np.ndarray:
    """Move echo intensities without mixing missing data into weak echoes."""
    if radar:
        # Map no echo to the edge of visible returns during interpolation.
        src = np.where(np.isfinite(field), np.maximum(field, 0.0), np.nan)
    else:
        src = field
    moved = cv2.remap(
        src, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan")
    )
    if radar:
        moved[moved < 5] = -32
    return moved


def projected(
    field: np.ndarray, flow: np.ndarray, hours: float, radar: bool = True, method: str = "semi"
) -> np.ndarray:
    if hours == 0:
        return field
    return project(field, positions(flow, hours * (60 / STEP_MINUTES), method), radar)


_SCENE_ERRORS = (
    RuntimeError,
    OSError,
    KeyError,
    ValueError,
    EOFError,
    TypeError,
    AttributeError,
    BadZipFile,
)


def scenes(when: datetime) -> tuple[Scene | None, Scene | None]:
    """Rebuild an incomplete cache from the original scans at most once."""
    observed = []
    for t in (when - timedelta(minutes=STEP_MINUTES), when):
        try:
            path = snapshot(t)
            try:
                scene = Scene.load(path, t)
            except _SCENE_ERRORS as exc:
                LOG.warning("Rebuilding observation scene at %s: %s", t, exc)
                scene = Scene.load(snapshot(t, rebuild=True), t)
            observed.append(scene)
        except _SCENE_ERRORS as exc:
            LOG.warning("No usable observation scene at %s: %s", t, exc)
            observed.append(None)
    return observed[0], observed[1]


class Nowcast:
    """Optional short-range layers. Do not fill a missing sensor from a model."""

    def __init__(self, earlier: Scene | None, current: Scene | None) -> None:
        self.previous = earlier
        self.latest = current
        self.radar = self.cloud = None
        if earlier is None or current is None:
            return
        if earlier.radar_ready and current.radar_ready:
            self.radar = velocity(earlier.dbz, current.dbz, width=45, smoothing=11.0)
        if earlier.info["goes"] and current.info["goes"]:
            times = [datetime.fromisoformat(s.info["goes"]["end"]) for s in (earlier, current)]
            minutes = (times[1] - times[0]).total_seconds() / 60
            if 10 <= minutes <= 32:
                ir = velocity(earlier.abi[0], current.abi[0], False, minutes, width=39, smoothing=10.0)
                wv = velocity(earlier.abi[1], current.abi[1], False, minutes, width=39, smoothing=10.0)
                # Window imagery has little texture in uniform air masses.
                # Use measured water vapor motion where its structure is better resolved.
                opaque = np.nan_to_num(current.abi[0], nan=0.0)
                texture = blur(np.abs(opaque - blur(opaque, 6)), 7)
                mix = np.clip(0.40 - texture * 0.2, 0.0, 0.40)
                self.cloud = ir + (wv - ir) * mix[..., None]

    def fields(self, h: int) -> dict[str, np.ndarray]:
        result = {}
        if h < 0 or h > 3 or self.latest is None:
            return result
        if self.latest.radar_ready and (h == 0 or self.radar is not None):
            base = self.latest.dbz
            if h:
                base = np.where(np.isfinite(self.previous.dbz), base, np.nan)
            result["base_echo"] = projected(base, self.radar, h)[CORE][mask()]
        if self.latest.info["goes"] and (h == 0 or self.cloud is not None):
            result["cloud_ir"] = projected(self.latest.abi[0], self.cloud, h, False)[CORE][mask()]
        return {name: a for name, a in result.items() if domestic_coverage(a) >= 0.60}

    def audit(self) -> dict:
        return {
            key: scene.info if scene else None
            for key, scene in (("previous", self.previous), ("latest", self.latest))
        }
