"""Forecast-only access to the two 2025 candidate parents and verified 2024 controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive
from scripts.fart_unified import choices, region_preds, train, transfer, trio_maps

FULL = {
    "triplets": "e2741a7b785e1e2a25b287ac392e3070f799ffafe7c8b71f550d7f8d05da77f4",
    "fit": "31443889a7295d86726fe6c1499f01f4f9d7aac6b31df4414182491076303bd6",
    "extra": "a37c6dfee5fe1e8c904d0ddeb2cd6d25e11d9d7133653f6b37d7d3109658cda5",
}
FULL_TRAIN = "4e75ddd847c7ccdf9b8a01176e130a403c96c476b20db16516522d636280fc89"


class Full:
    def __init__(self, root: Path, group: str) -> None:
        self.group = group
        self.pin = FULL[group]
        if group == "triplets":
            self.home = train.folder(root, "full") / group
            self.index = archive.read(self.home / "receipt.json", self.pin)
            meta = archive.read(self.home / "method.json", self.index["method"])
            if (
                meta["code"] != digest(Path(trio_maps.__file__))
                or meta["weather"] != region_preds.WEATHER
                or meta["weights"] != FULL_TRAIN
            ):
                raise ValueError("Different three-hour weather")
        else:
            self.maps = transfer.Fixed(root, group, self.pin, "full")

    def get(self, x: choices.Pair) -> np.ndarray:
        if self.group == "triplets":
            path = self.home / f"{x.t}.npz"
            if digest(path) != self.index["files"][str(x.t)]:
                raise ValueError("Changed dense maps")
            with np.load(path, allow_pickle=False) as z:
                pairs = list(zip(x.s[::3], x.h[::3], strict=True))
                row = trio_maps.validate(z, x.t, self.index["method"], pairs)
            s, h, m, b, v = row.s, row.h, row.m, row.b, row.mask
        else:
            s, h, b, m, v = self.maps.get(x.t)
        for a, c in zip((x.s, x.h, x.b, x.mask), (s, h, b, v), strict=True):
            if not np.array_equal(a, c):
                raise ValueError("Different baseline, start or coverage")
        x.validate(m)
        return m
