"""Constrained coverage and placement for matched FART forecasts, before verification.

Keep each 96 km region's 5 dBZ area and exact strong cores. Only the location
head influences the relative order of its intermediate values. The count head
chooses how many to place on either side of 20 dBZ. No measured support here.
"""

from __future__ import annotations

import numpy as np

from scripts.fart_storm.render import smooth

SIDE = 128
WIDTH = 32
GROUPS = (SIDE // WIDTH) ** 2
SIZE = WIDTH**2
EXTRA = 0.0015
ALLOWED = {
    "equal": (0.0, 4.0),
    "amount": (0.4, 0.0),
    "joint": (0.4, 4.0),
    "broad": (0.8, 4.0),
}


def regions(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3 or x.shape[1:] != (SIDE, SIDE):
        raise ValueError("Required native grid")
    d = SIDE // WIDTH
    return (
        x.reshape(-1, d, WIDTH, d, WIDTH)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, GROUPS, SIZE)
    )


def raster(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3 or x.shape[1:] != (GROUPS, SIZE):
        raise ValueError("Required regional grid")
    d = SIDE // WIDTH
    return (
        x.reshape(-1, d, d, WIDTH, WIDTH)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, SIDE, SIDE)
    )


def quota(
    x: np.ndarray, mask: np.ndarray, h: np.ndarray, q: np.ndarray, strength: float
) -> np.ndarray:
    """Limit net gains per 384 km footprint and assign exact integer counts.

    The guard controls the area of the forecast. Only an independent score
    can measure the realized extra false coverage over radar-clear pixels.
    """
    if (
        x.ndim != 3
        or x.shape[1:] != (GROUPS, SIZE)
        or mask.shape != x.shape
        or mask.dtype != bool
        or h.shape != (len(x),)
        or q.shape != (len(x), 4, 4)
        or not np.all((q >= 0) & (q <= 1))
        or not 0.0 <= strength <= 1.0
    ):
        raise ValueError("Incorrect amount fields")
    wet = (mask & (x >= 20)).sum(-1)
    if strength == 0:
        return wet
    area = mask.sum(-1)
    strong = (mask & (x >= 35)).sum(-1)
    weak = (mask & (x >= 5)).sum(-1)
    p = q.astype("d").reshape(-1, GROUPS)
    target = area * p * smooth((p - 0.055) / 0.095)
    ramp = strength * smooth((h.astype("d") - 15.0) / 6.0)[:, None]
    n = np.rint(wet + ramp * (target - wet)).astype("i4").clip(strong, weak)
    ceiling = wet.sum(1) + np.floor(EXTRA * area.sum(1)).astype("i4")
    # In already wet frames charge new cells against the net budget, retaining
    # all reductions. Largest remainders make the result deterministic.
    for i in np.flatnonzero(n.sum(1) > ceiling):
        need = (n[i] - wet[i]).clip(min=0)
        base = n[i] - need
        take = ceiling[i] - base.sum()
        fractional = need * (take / need.sum())
        whole = np.floor(fractional).astype("i4")
        left = take - whole.sum()
        priority = np.argsort(whole - fractional, kind="stable")[:left]
        whole[priority] += 1
        n[i] = base + whole
    if np.any(n < strong) or np.any(n > weak) or np.any(n.sum(1) > ceiling):
        raise ValueError("Regional budget violated")
    return n


def intensities(dbz: np.ndarray, count: int) -> np.ndarray:
    """Rank-preserving adjustment of the forecast distribution for a new quota."""
    if (
        dbz.ndim != 1
        or np.any((dbz < 5) | (dbz >= 35))
        or not 0 <= count <= len(dbz)
        or np.any(dbz[1:] > dbz[:-1])
    ):
        raise ValueError("Expected decreasing 5 to 35 dBZ forecast bins")
    prior = int(np.count_nonzero(dbz >= 20.0))
    if prior == count:
        return dbz
    # Quantile mapping pins the ends and moves the threshold continuously.
    # When no 20 dBZ echo existed, new ones taper from a modest 22 dBZ.
    left = max(22.0, float(dbz[0])) if count else float(dbz[0])
    right = min(18.0, float(dbz[-1])) if count < len(dbz) else float(dbz[-1])
    axis = np.arange(len(dbz), dtype=float) + 0.5
    wet = np.interp(
        axis[:count] * (prior or 1) / max(count, 1),
        np.r_[0.0, axis[:prior], prior or 1],
        np.r_[left, dbz[:prior], 20.0],
    )
    n = len(dbz) - count
    old = len(dbz) - prior
    weak = np.interp(
        (axis[count:] - count) * (old or 1) / max(n, 1),
        np.r_[0.0, axis[prior:] - prior, old or 1],
        np.r_[19.99, dbz[prior:].clip(max=19.99), right],
    )
    return np.concatenate([wet, weak]).astype("f")


def allocate(
    x: np.ndarray,
    mask: np.ndarray,
    h: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    rule: str,
) -> np.ndarray:
    if (
        rule not in ALLOWED
        or p.shape != x.shape
        or mask.shape != x.shape
        or not np.isfinite(x).all()
        or x.dtype != np.float32
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Invalid decision field")
    amount, weight = ALLOWED[rule]
    z = regions(x)
    ok = regions(mask)
    counts = quota(z, ok, h, q, amount)
    u = regions(p.astype("f")).clip(0.001, 0.999)
    rank = z + weight * smooth((h.astype("f") - 15.0) / 6.0)[:, None, None] * (
        np.log(u) - np.log1p(-u)
    )
    protected = (ok & (z >= 35)).sum(-1)
    k = counts - protected
    active = ok & (z >= 5) & (z < 35) & (h[:, None, None] > 15)
    out = z.copy()
    for i, j in zip(*np.where(active.any(-1)), strict=True):
        where = np.flatnonzero(active[i, j])
        v = z[i, j, where]
        if not k[i, j] and not np.any(v >= 20):
            continue
        order = np.argsort(-rank[i, j, where], kind="stable")
        out[i, j, where[order]] = intensities(np.sort(v)[::-1], int(k[i, j]))
    if (
        not np.array_equal(counts, (ok & (out >= 20)).sum(-1))
        or not np.array_equal(out >= 5, z >= 5)
        or not np.array_equal(out >= 35, z >= 35)
        or not np.array_equal(out[~active], z[~active])
    ):
        raise ValueError("Invalid output distribution")
    return raster(out)


def edge_counts(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Count 20 dBZ binary changes across tile borders versus adjacent interior pairs."""
    if mask.shape != x.shape or mask.dtype != bool:
        raise ValueError("Expected geographic support")
    a = x >= 20
    seam = np.arange(1, SIDE) % WIDTH == 0
    near = np.isin(np.arange(1, SIDE), np.flatnonzero(seam)[:, None] + np.array([0, 2]))
    values = []
    for axis in [1, 2]:
        changes = np.diff(a, axis=axis)
        valid = np.diff(mask, axis=axis) == 0
        valid &= np.take(mask, np.arange(SIDE - 1), axis=axis)
        values.append(
            np.stack(
                [
                    np.compress(k, z, axis=axis).sum((1, 2))
                    for k in (seam, near)
                    for z in (valid, changes & valid)
                ],
                -1,
            )
        )
    return np.sum(values, axis=0)
