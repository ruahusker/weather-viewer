"""Read issued weather and forecast history without opening verification fields.

Forecasts within a launch share a clock. For each window only predecessors
from that window and its spinup are eligible. The transition calendar is
defined before fetching radar. The only masks here are geographic or forecast
availability. Endpoints from other forecasts never fill missing cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import environment as env
from scripts.fart_moisture.following_inputs import center
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    choices,
    features,
    lagged,
    lagged_short,
    region_fit,
    region_model,
    region_preds,
    risk_fit,
    transition_archive,
    transport,
)

PLAN = "e5789fbdd035797a057e38b9da8473d50c902e014a17cdddacb705fbc504b948"
SHORT = {
    "train": "cc112c4a210b7f354ddcdf46ce7d647179933b9739ebd0b023aadcd488613542",
    "development": "9b05481a3f6f7dba650b5c6ed4d28a6f102b9fc0b4038dd18066125574745d21",
}
EXTRA = tuple(
    features.WX.index(k)
    for k in (
        "change_thunder",
        "change_temp",
        "change_rh850",
        "change_rh500",
        "change_p20",
        "above850",
        "above700",
        "above500",
    )
)
PREVIOUS = 2 * transport.N
CONTEXT = region_model.CONTEXT + len(EXTRA)
CHANNELS = CONTEXT + 2 * PREVIOUS


@lru_cache(maxsize=256)
def geography(site: str) -> np.ndarray:
    y = env.inside(env.axes(center(site), 128, 1))
    y.flags.writeable = False
    return y


@dataclass
class Frame:
    t: int
    s: np.ndarray
    h: np.ndarray
    wx: np.ndarray
    p: np.ndarray
    mask: np.ndarray
    previous: np.ndarray
    projection: np.ndarray | None = None
    pair: choices.Pair | None = None

    def history(self, movement: str = "advect") -> tuple:
        """Hide both forecast histories for the off control, including local wet cells."""
        fixed = "none" if movement == "none" else "static"
        a = transport.ordered(self.previous, self.wx, self.s, fixed)
        b = transport.ordered(self.previous, self.wx, self.s, movement)
        return a, b

    def inputs(self, history: tuple) -> np.ndarray:
        if (
            len(history) != 2
            or len(self.s) != len(self.h)
            or len(self.wx) != len(self.s)
            or np.any((self.h < 4) | (self.h > 60))
        ):
            raise ValueError("Inconsistent forecast rows")
        context = region_model.weather(self.wx, self.p, self.mask)
        x = np.concatenate(
            [context, self.wx[..., EXTRA], *(transport.summary(a) for a in history)], -1
        )
        if x.shape != (len(self.h), 32, 32, CHANNELS) or not np.isfinite(x).all():
            raise ValueError("Missing transition inputs")
        return x.astype("f2", copy=False)


class Previous:
    def __init__(self, root: Path, group: str, pin: str, short: bool = False) -> None:
        mod = lagged_short if short else lagged
        self.path = mod.home(root, group)
        self.rec = archive.read(self.path / "receipt.json", pin)
        self.sig = self.rec["method"]
        if archive.read(self.path / "method.json", self.sig) != mod.policy(group):
            raise ValueError("Forecast recipe changed")

    def read(self, t: int):
        path = self.path / f"{t}.npz"
        if self.rec["files"].get(str(t)) != digest(path):
            raise ValueError("Previous forecast substituted")
        return np.load(path, allow_pickle=False)

    def rows(
        self, t: int, s: np.ndarray, h: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        idx = h >= 15
        a = np.full((len(h), 2, 128, 128), lagged.UNKNOWN, "u1")
        if idx.any():
            with self.read(t) as z:
                a[idx] = lagged.validate(
                    z, t, self.sig, list(zip(s[idx], h[idx], strict=True)), mask[idx]
                )
        return a


class Daily:
    """F04–12 uses a pre-launch two-scan extrapolation. F15–60 uses the r29a generator."""

    def __init__(self, root: Path, group: str, pin: str | None = None) -> None:
        if group not in SHORT or ((group == "train") != bool(pin)):
            raise ValueError("Need the chosen training or short calendar")
        self.group = group
        self.early = Previous(root, group, SHORT[group], True)
        self.source = arrays.Forecasts(root, group)
        if group == "train":
            self.plan = transition_archive.read(root, PLAN)
            self.issues = sorted(self.plan)
            self.old = Previous(root, group, pin)
            self.refs = choices.Daily(root, group, region_fit.PARENT)
            cfg = archive.read(
                self.refs.folder / "method.json", self.refs.rec["method"]
            )
            if (
                cfg["guidance"] != risk_fit.EXCLUDED
                or self.refs.rec["counts"][0] != 16865
            ):
                raise ValueError("Full excluded-year probabilities required")
        else:
            self.issues = sorted(map(int, self.early.rec["files"]))

    def get(self, t: int) -> Frame:
        a = self.source.get(t)
        ok = arrays.same_year(t, a.leads) & (a.leads >= 4)
        if self.group == "development":
            ok &= a.leads <= 12
        s, h = a.sites[ok], a.leads[ok]
        if self.group == "train" and list(zip(s, h, strict=True)) != [
            (k, j + 2) for k, j in self.plan[t]
        ]:
            raise ValueError("Earlier and current forecasts are not paired")
        mask = np.stack([geography(str(k)) for k in s])
        p = np.empty((len(s), 32, 32, 6), "f")
        previous = np.full((len(s), 2, 128, 128), lagged.UNKNOWN, "u1")
        projected = np.full(mask.shape, lagged.UNKNOWN, "u1")
        early = h <= 12
        if early.any():
            with self.early.read(t) as z:
                p[early], radar = lagged_short.validate(
                    z, t, self.early.sig, s[early], h[early]
                )
            radar = np.where(mask[early, None], radar, lagged.UNKNOWN)
            previous[early] = radar[:, :2]
            projected[early] = radar[:, 2]
        if (~early).any():
            row = self.refs.get(t)
            choices.aligned(a, row)
            if not np.array_equal(row.mask, mask[~early]):
                raise ValueError("Geography changed")
            p[~early] = row.p
            previous[~early] = self.old.rows(t, row.s, row.h, row.mask)
        return Frame(t, s, h, a.data[ok], p, mask, previous, projected)


def sequence(
    s: np.ndarray, h: np.ndarray, first: np.ndarray, issued: np.ndarray
) -> np.ndarray:
    """Each triple can use at most the two previous fields from its own launch."""
    n = len(s) // 3
    if (
        len(s) != 3 * n
        or len(h) != 3 * n
        or first.shape != (n, 2, 128, 128)
        or issued.shape != (3 * n, 128, 128)
        or first.dtype != np.uint8
        or issued.dtype != np.uint8
        or np.any(s.reshape(n, 3) != s[::3, None])
        or np.any(h.reshape(n, 3) != h[::3, None] + np.arange(3))
    ):
        raise ValueError("Consecutive frames required")
    a = np.concatenate((first, issued.reshape(n, 3, 128, 128)), axis=1)
    return np.stack([a[:, j : j + 2] for j in range(3)], axis=1).reshape(
        3 * n, 2, 128, 128
    )


class Windows:
    def __init__(self, root: Path, group: str, pin: str) -> None:
        self.parent = region_preds.parents(root, group)
        self.issues = self.parent.issues
        self.old = Previous(root, group, pin)

    def get(self, t: int) -> Frame:
        x, wx = self.parent.get(t)
        first = self.old.rows(t, x.s[::3], x.h[::3], x.mask[::3])
        z = sequence(x.s, x.h, first, lagged.encode(x.b, x.mask))
        return Frame(t, x.s, x.h, wx, x.p, x.mask, z, pair=x)
