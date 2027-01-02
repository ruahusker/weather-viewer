"""Private r38 coupling to FART's own pressure and wind analysis over water.

The r37 viewer adds a station-based marine forecast to its surface maps.
Its atmospheric trajectory alone has no such station term. Reconstruct the
same marine adjustment on coarse ocean cells, then apply the r37 increment
once, at its original lead. This never modifies a published surface field.
"""

from __future__ import annotations

import numpy as np
from torch import Tensor

from . import extended_grid as eg
from . import pacific_refl as pac
from .conditions import MarineV1Companion
from .pacific_column import SURFACE

VERSION = "r38-marine-1"


class Boundary:
    def __init__(self, grid, config: tuple) -> None:
        lat, lon = grid.latlon()
        x, y = eg.transform().transform(lon, lat)
        row = np.floor((eg.TOP - y) / eg.SPACING).astype(int)
        col = np.floor((x - eg.LEFT) / eg.SPACING).astype(int)
        ocean = pac.ocean_grid()
        inside = (
            (row >= 0) & (row < ocean.shape[0]) & (col >= 0) & (col < ocean.shape[1])
        )
        w = np.zeros_like(lat, dtype="f")
        w[inside] = ocean[row[inside], col[inside]]
        self.rows, self.cols = np.nonzero(w > 0)
        self.weight = w[self.rows, self.cols]
        ix = row[self.rows, self.cols], col[self.rows, self.cols]
        self.ensemble = MarineV1Companion(*config, ix, pacific_shadow=True)

    def apply(
        self, raw: np.ndarray, issue: int, base: Tensor, adjusted: Tensor
    ) -> Tensor:
        """base is FART's unmodified column, adjusted includes the r37 correction."""
        if adjusted.shape[:3] != (1, 19, 27) or base.shape not in (
            adjusted.shape,
            (1, 19, 3, *adjusted.shape[3:]),
        ):
            raise ValueError("Expected paired 19h atmospheric columns")
        active = self.ensemble.prepare(raw, issue)
        if active < 3:
            return adjusted.clone()
        i, j = self.rows, self.cols
        out = adjusted[:, :, SURFACE].cpu().numpy().copy()
        # The publisher already keeps exactly the three surface variables.
        zero = (base[0] if base.shape[2] == 3 else base[0, :, SURFACE]).cpu().numpy()
        weather = np.zeros((len(i), 7), np.float32)
        scale = self.ensemble.MS_TO_MPH
        for h in range(19):
            p, u, v = zero[h][:, i, j]
            weather[:, 6] = p + 13.25
            weather[:, 2] = u * scale
            weather[:, 3] = v * scale
            changed = self.ensemble.apply(weather, h)
            difference = np.stack(
                [
                    changed[:, 6] - 13.25 - p,
                    changed[:, 2] / scale - u,
                    changed[:, 3] / scale - v,
                ]
            )
            # The kriging operator already includes its range and coastal taper.
            # Only the private outer footprint taper is needed here.
            out[0, h][:, i, j] += np.clip(difference, -20.0, 20.0) * self.weight
        if not np.isfinite(out).all():
            raise ValueError("Non-finite marine adjustment")
        result = adjusted.clone()
        result[:, :, SURFACE] = adjusted.new_tensor(out)
        return result
