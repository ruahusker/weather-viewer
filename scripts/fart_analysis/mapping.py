"""Interpolate a correction without sampling the mountain display extension."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.fart_analysis.background import Mesh


@dataclass
class Stencil:
    pick: np.ndarray
    weight: np.ndarray
    nodes: int

    @classmethod
    def create(cls, mesh: Mesh, at: np.ndarray) -> Stencil:
        if at.ndim != 2 or at.shape[0] != 2 or not np.isfinite(at).all():
            raise ValueError("Expected a finite row and column coordinate")
        rows, cols = mesh.mask.shape
        lookup = np.full(mesh.mask.shape, -1, dtype="i4")
        lookup[mesh.mask] = np.arange(mesh.n)
        first = np.floor(at).astype("i4")
        r, c = at - first
        offsets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        i, j = first[:, :, None] + offsets.T[:, None, :]
        allowed = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
        ix = lookup[i.clip(0, rows - 1), j.clip(0, cols - 1)]
        w = np.stack([(1 - r) * (1 - c), (1 - r) * c, r * (1 - c), r * c], 1)
        return cls(ix.clip(min=0), (w * allowed * (ix >= 0)).astype("f"), mesh.n)

    def coeff(self, mask: np.ndarray) -> np.ndarray:
        if mask.ndim != 2 or mask.shape[0] != self.nodes:
            raise ValueError("Invalid source mask")
        return self.weight[:, :, None] * mask[self.pick]

    def apply(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Taper when less than half of the source cell is atmospheric."""
        if values.ndim != 3 or values.shape[:2] != mask.shape:
            raise ValueError("Invalid correction shape")
        w = self.coeff(mask)
        amount = np.where(w[..., None] > 0, values[self.pick], 0)
        sums = (w[..., None] * amount).sum(axis=1)
        return sums / np.maximum(0.5, w.sum(1))[..., None]


def at_hour(values: np.ndarray, lead: int, step: int) -> np.ndarray:
    if lead < 0 or lead > (len(values) - 1) * step:
        raise ValueError("Outside correction timeline")
    i, j = divmod(lead, step)
    if not j:
        return values[i]
    f = j / step
    return (1 - f) * values[i] + f * values[i + 1]
