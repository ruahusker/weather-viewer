"""Bounded 500 hPa moisture correction for post-calibration FART columns.

The optional lag-aware ATMS companion supplies one change at each forecast
anchor. Spread it in time using one set of measured passes for the entire
run. Archive those exact increments so offline column reconstruction and
every web reader follow the same path without access to the satellite feed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .observations import LEVELS

K = LEVELS.index(500)
STATIONS = 88
LIMIT = 5.0
KEY = "atms500"
VERSION = 1


def timing(issue: int) -> int:
    return int((-issue - 2) % 12 + 2)


def scale(lead: int) -> np.ndarray:
    if not 2 <= lead <= 13:
        raise ValueError("Invalid first flight")
    begin = max(0, lead - 12)
    end = min(17, lead + 12)
    h = np.arange(18, dtype="f")
    return np.minimum((h - begin) / (lead - begin), (end - h) / (end - lead)).clip(
        0.0, 1.0
    )


def apply(ground: np.ndarray, upper: np.ndarray, shift: np.ndarray) -> None:
    """Change only above-ground dew points. Keep unchanged cells bit-exact."""
    if (
        upper.shape != (len(ground), len(LEVELS), 5)
        or ground.shape != (len(ground), 6)
        or shift.shape != (len(ground),)
        or not np.isfinite(shift).all()
    ):
        raise ValueError("Incompatible moisture projection")
    t = upper[:, K, 0]
    d = upper[:, K, 1]
    ok = (
        (ground[:, 0] > 500.0)
        & (upper[:, K, 4] > ground[:, 5])
        & (d <= t + LIMIT)
        & (shift != 0.0)
    )
    # The spatial weights can have a small negative lobe.
    np.copyto(d, np.minimum(t, d + np.clip(shift, -LIMIT, LIMIT)), where=ok)


@dataclass(frozen=True)
class Correction:
    lead: int
    delta: np.ndarray

    def __post_init__(self) -> None:
        if (
            type(self.lead) is not int
            or not 2 <= self.lead <= 13
            or self.delta.shape != (STATIONS,)
            or self.delta.dtype != np.float32
            or not np.isfinite(self.delta).all()
            or np.max(abs(self.delta)) > LIMIT + 0.001
        ):
            raise ValueError("Invalid ATMS correction")

    def pack(self) -> dict:
        return {"version": VERSION, "lead": self.lead, "delta": self.delta.tolist()}

    @classmethod
    def unpack(cls, payload: dict, issue: int) -> Correction:
        if payload["version"] != VERSION or payload["lead"] != timing(issue):
            raise ValueError("Incorrect moisture cycle")
        return cls(payload["lead"], np.array(payload["delta"], dtype="f"))

    def station(self, h: int) -> np.ndarray | None:
        if not 0 < h < 17:
            return None
        w = scale(self.lead)[h]
        return self.delta * w if w > 0 else None

    def point(self, projection: np.ndarray, start: int, stop: int) -> np.ndarray:
        """Reconstruct the map adjustment for one column and any hour range."""
        out = np.zeros(stop - start, "f")
        n = max(0, min(stop, 17) - start)
        if n:
            idx = projection[:13].astype(int)
            w = scale(self.lead)[start : start + n]
            # Match the order of the 13 terms in the publisher's CSR product.
            # A vectorized reduction can change order on a one-hour request.
            for j, weight in zip(idx, projection[13:], strict=True):
                out[:n] += self.delta[j] * w * weight
        return out
