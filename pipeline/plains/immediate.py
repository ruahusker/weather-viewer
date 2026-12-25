"""A bounded response to newly observed FART errors.

Only combine past predictions from this release with reports valid at or
before the new start. Learn on errors of the fixed, calibrated surface model.
Its station cells are saved separately so no correction feeds back into itself.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from . import feedback
from .archive import catalog
from .coverage import HORIZON
from .feedback import CAP, LEADS, LINEAR
from .forecast import constrain
from .live import cached
from .observations import SURFACE, instant
from .records import coordinates

LOG = logging.getLogger(__name__)
VERSION = 1
AGES = np.array([0, 1, 3, 6, 12, 24])
HORIZONS = np.array([1, 3, 6, 12, 24])
OFFSETS = np.add.outer(AGES, HORIZONS)
INDEX = np.searchsorted(LEADS, HORIZONS)
KNOTS = LEADS[LEADS <= 24]
END = 27
SCALE = np.array([3.5, 3.5, 3.5, 5.0, 2.5], np.float32)
WIDTH = OFFSETS.size * 2
CHANNELS = len(LINEAR)
HIDDEN = 96
INPUTS = WIDTH * CHANNELS
OUTPUTS = CHANNELS * len(KNOTS)
SHAPES = {
    "linear": (CHANNELS, WIDTH, len(KNOTS)),
    "skip": (INPUTS, OUTPUTS),
    "hidden": (INPUTS, HIDDEN),
    "head": (HIDDEN, OUTPUTS),
    "mix": (len(KNOTS), CHANNELS),
    "gain": (len(KNOTS), CHANNELS),
}


def nearby(ids: np.ndarray) -> np.ndarray:
    """Neighbor context from other stations. Avoid repeating a site's own error."""
    w = feedback.kernel(coordinates(catalog()["surface"])[ids]) / 0.65
    np.fill_diagonal(w, 0)
    return w


def features(error: np.ndarray, weights: np.ndarray, pick: slice | np.ndarray = slice(None)) -> np.ndarray:
    """Inputs ordered by site, variable, observation age, forecast lead and support."""
    m, _, _, n, _ = error.shape
    if error.shape != (m, len(AGES), len(HORIZONS), n, CHANNELS) or weights.shape != (n, n):
        raise ValueError("Mismatched error histories")
    z = np.clip(error / SCALE, -3, 3).transpose(0, 3, 4, 1, 2).reshape(m, n, -1)
    known = np.isfinite(z)
    x = np.where(known, z, 0).astype(np.float32)
    w = weights[pick]
    shared = (w @ x) / (w @ known.astype(np.float32) + 0.11)
    return np.stack((x[:, pick], shared), -1).reshape(m, -1, CHANNELS, WIDTH)


def apply(fields: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Keep the wind direction, enforce the new speed bound and preserve Td <= T."""
    out = fields.copy()
    out[..., LINEAR] += np.clip(delta, -CAP, CAP)
    speed = np.maximum(out[..., 4], 0)
    ratio = np.minimum(1, speed / np.maximum(np.hypot(out[..., 2], out[..., 3]), 1e-4))
    out[..., 2:4] *= ratio[..., None]
    return constrain(out)


def project(shifts: np.ndarray, projection: csr_matrix) -> np.ndarray:
    """Map the predicted increments to pixel centers with the local terrain layout."""
    n = shifts.shape[-2]
    packed = np.moveaxis(shifts, -2, 0).reshape(n, -1)
    table = (projection @ packed).reshape(projection.shape[0], *shifts.shape[:-2], CHANNELS)
    return np.moveaxis(table, 0, -2).clip(-CAP, CAP)


def expand(shifts: np.ndarray, leads: np.ndarray) -> np.ndarray:
    """Linearly interpolate lead knots. The short-term influence ends by hour 27."""
    extended = np.r_[0, KNOTS, END]
    t = np.minimum(leads, END)
    i = np.minimum(np.searchsorted(extended, t, side="right") - 1, len(extended) - 2)
    weight = ((t - extended[i]) / (extended[i + 1] - extended[i])).astype(np.float32)[:, None, None]
    blank = np.zeros_like(shifts[..., :1, :, :])
    a = np.concatenate([blank, shifts, blank], axis=-3)
    return (1 - weight) * a[..., i, :, :] + weight * a[..., i + 1, :, :]


def past(now: int, version: str, ids: np.ndarray, folder: Path) -> tuple[np.ndarray, dict]:
    """Read only earlier issues and only the corresponding verifying observations."""
    expected = (len(LEADS), len(ids), CHANNELS)
    prior = np.full((*OFFSETS.shape, len(ids), CHANNELS), np.nan, np.float32)
    loaded = []
    for age in np.unique(OFFSETS):
        t = now - int(age)
        path = feedback.file_at(t, folder)
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as src:
                if (
                    str(src["version"]) != version
                    or int(src["issue"]) != t
                    or "core" not in src
                    or not np.array_equal(src["leads"], LEADS)
                ):
                    continue
                cells = src["core"]
                if cells.shape != expected or cells.dtype.kind != "f" or not np.isfinite(cells).all():
                    continue
                i, j = np.where(OFFSETS == age)
                prior[i, j] = cells[INDEX[j]]
                loaded.append(int(age))
        except (ValueError, EOFError, KeyError, OSError, TypeError, BadZipFile) as exc:
            LOG.warning("Skipping invalid core predictions %s: %s", path, exc)
    shape = (len(catalog()["surface"]), len(SURFACE))
    for i, age in enumerate(AGES):
        if np.isfinite(prior[i]).any():
            y = cached("surface", now - int(age), shape)[ids][:, LINEAR]
            prior[i] = y - prior[i]
    return prior, {
        "cutoff": instant(now).isoformat(),
        "issues": len(loaded),
        "ages": loaded,
        "pairs": int(np.isfinite(prior[..., 0]).sum()),
        "latest": int(np.isfinite(prior[0, 0, :, 0]).sum()),
    }


@dataclass
class Immediate:
    arrays: dict[str, np.ndarray]
    info: dict

    @property
    def gain(self) -> np.ndarray:
        return self.arrays["gain"]

    def validate(self) -> None:
        for name, shape in SHAPES.items():
            a = self.arrays[name]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid recent error response {name}")
            if name in ("gain", "mix") and (a.min() < 0 or a.max() > 1):
                raise ValueError("Invalid response weights")

    def save(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as out:
            np.savez(out, version=VERSION, info=json.dumps(self.info, allow_nan=False), **self.arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Immediate:
        with np.load(path, allow_pickle=False) as src:
            if int(src["version"]) != VERSION:
                raise ValueError("Wrong recent error model version")
            model = cls({k: src[k] for k in SHAPES}, json.loads(str(src["info"])))
        model.validate()
        return model

    def candidates(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A within-variable ridge regression and a joint gated nonlinear estimate."""
        w = self.arrays
        direct = np.einsum("bncw,cwl->blnc", x, w["linear"], optimize=True)
        flat = x.reshape(-1, INPUTS)
        z = flat @ w["hidden"]
        n = flat @ w["skip"] + (z * expit(z)) @ w["head"]
        joint = n.reshape(len(x), x.shape[1], CHANNELS, -1).transpose(0, 3, 1, 2)
        return (direct * SCALE).clip(-CAP, CAP), CAP * np.tanh(joint * (SCALE / CAP))

    def predict(self, x: np.ndarray) -> np.ndarray:
        a, b = self.candidates(x)
        return (a + (b - a) * self.arrays["mix"][:, None]) * self.gain[:, None]

    def current(
        self, now: int, version: str, ids: np.ndarray, folder: Path
    ) -> tuple[np.ndarray | None, dict]:
        errors, stats = past(now, version, ids, folder)
        stats["applied"] = False
        if not stats["pairs"]:
            return None, stats
        x = features(errors[None], nearby(ids))
        delta = self.predict(x)[0]
        stats["applied"] = True
        stats["max_abs"] = np.abs(delta).max((0, 1)).round(3).tolist()
        return expand(delta, np.arange(HORIZON + 1)), stats
