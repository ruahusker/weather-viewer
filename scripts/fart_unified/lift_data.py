"""Pre-drawing physics, area support and orographic ascent for the M1.

Use 2024 for fitting and 2025 for development. All inputs are same-issue
FART variables or static geography. Radar is written to separate targets.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, physics
from scripts.fart_unified import (
    arrays,
    compare,
    features,
    formation,
    orography,
    parcel,
    patch_store,
    patches,
    risk,
    satellite,
    transition_inputs,
)

LOG = logging.getLogger(__name__)
PLANS = {
    "extra": (
        2024,
        12,
        "e26ed5e4a9e2cdf454c80e3462ecf0768c82b9867d392c248891eb28dd82d263",
    ),
    "fit": (
        2025,
        24,
        "106a0163b41393f44e383c3f7d63b892598d4933ce8b19ba875edbd2d4cf8045",
    ),
}
CLOCK = 7
WIND = 2
TERRAIN = 5
FORCING = patches.WIDTH + len(patches.DRIVERS)
TOTAL = CLOCK + WIND + 2 * FORCING + 2 * TERRAIN
N = 336
LOW = [physics.FEATURES.index(k) for k in ("low_u", "low_v")]


def folder(root: Path, group: str) -> Path:
    if group not in PLANS:
        raise ValueError("Only the two development calendars")
    return root / "unified" / "native-lift" / group


def method(group: str) -> dict:
    return {
        "calendar": list(PLANS[group]),
        "plan": satellite.PLANS[group],
        "support": compare.CONTROLS[group],
        "outcomes": arrays.OUTCOMES[group],
        "grid": digest(grid.MASK_FILE),
        "ground": digest(grid.ELEVATION),
        "channels": [CLOCK, WIND, FORCING, TERRAIN],
        "dimensions": [N, 32, 32, TOTAL],
        "km": physics.KM,
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                grid,
                physics,
                features,
                formation,
                orography,
                parcel,
                patch_store,
                patches,
                transition_inputs,
                compare,
                risk,
                arrays,
            )
        },
    }


def gradient(elevation: np.ndarray) -> np.ndarray:
    """Return eastward grid-column and increasing-row derivatives at 6 km."""
    if elevation.ndim != 2 or min(elevation.shape) < 3 or np.isinf(elevation).any():
        raise ValueError("Need terrain with halo")
    gx = orography.derivative(elevation, 1)[1:-1]
    gy = orography.derivative(elevation, 0)[:, 1:-1]
    return (np.stack((gx, gy), -1) / (1000 * physics.KM)).astype("f")


@lru_cache(maxsize=144)
def terrain(anchor: tuple[int, int]) -> np.ndarray:
    steps = 2 * np.arange(-1, physics.SIZE + 1)
    r = anchor[0] + steps[:, None]
    c = anchor[1] + steps[None, :]
    ok = (r >= 0) & (c >= 0) & (r < grid.HEIGHT) & (c < grid.WIDTH)
    r, c = r.clip(0, grid.HEIGHT - 1), c.clip(0, grid.WIDTH - 1)
    height = np.where(ok & grid.mask()[r, c], grid.terrain()[r, c], np.nan)
    out = gradient(height)
    out.flags.writeable = False
    return out


def projection(
    wind: np.ndarray,
    slope: np.ndarray,
    valid: np.ndarray,
    clock: np.ndarray,
    rotated: bool,
) -> np.ndarray:
    """Use native low-level winds in m/s. A reversed slope leaves the winds fixed."""
    if (
        wind.ndim != 4
        or wind.shape[-1] != 2
        or slope.shape != wind.shape[1:]
        or valid.shape != wind.shape[1:3]
        or valid.dtype != bool
        or not np.isfinite(slope).all()
        or not np.isfinite(wind).all()
        or clock.shape != wind.shape[:-1] + (2,)
    ):
        raise ValueError("Inconsistent orographic forcing")
    if rotated:
        other = slope[::-1, ::-1]
        slope = np.where((valid & valid[::-1, ::-1])[..., None], other, slope)
    dz = np.where(valid[..., None], slope, 0.0)
    up = np.arcsinh((wind * dz).sum(-1) / 0.08)
    size = np.arcsinh(np.hypot(dz[..., 0], dz[..., 1]) / 0.01)
    return (
        np.stack(
            [
                np.broadcast_to(size, up.shape),
                up,
                up * clock[..., 0],
                up * clock[..., 1],
                np.broadcast_to(valid, up.shape),
            ],
            -1,
        )
        .astype("f")
        .clip(-6, 6)
    )


def lift(
    x: np.ndarray,
    valid: np.ndarray,
    at: np.ndarray,
    offset: np.ndarray,
    site: str,
    solar: np.ndarray,
) -> tuple:
    if (
        x.shape != (3, physics.SIZE, physics.SIZE, 2)
        or valid.shape != x.shape[1:3]
        or valid.dtype != bool
        or solar.shape != (3, 32, 32, 2)
    ):
        raise ValueError("Wrong low wind sequence")
    pos = parcel.centers(at, offset)
    loc = features.tile(site)
    if not np.allclose(pos[..., 0] * 2 + offset[1], loc.col) or not np.allclose(
        pos[..., 1] * 2 + offset[0], loc.row
    ):
        raise ValueError("Spatial offset changed")
    slope = terrain(tuple(map(int, offset)))
    mass = parcel.sample(valid.astype("f"), pos)
    known = mass >= 0.5

    def sample(v: np.ndarray) -> np.ndarray:
        z = parcel.sample(v.astype("f") * valid[..., None], pos)
        return np.where(known[..., None], z / mass.clip(min=0.25)[..., None], 0.0)

    wind = np.stack([sample(row) for row in x])
    dz = sample(slope)
    return (
        np.arcsinh(wind / 8.0).clip(-6, 6),
        *[projection(wind, dz, known, solar, rotate) for rotate in (False, True)],
    )


def background(
    t: int, h: np.ndarray, s: np.ndarray, dry: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Clock and support contain no radar masks."""
    area = risk.pool(mask)
    blocked = risk.pool(dry & mask) / np.maximum(area, 0.01)
    lon = np.stack([features.tile(str(site)).lon for site in s])
    valid = t + h
    date = valid.astype("datetime64[h]").astype("datetime64[Y]")
    a = date.astype("datetime64[h]").astype("i8")
    b = (date + 1).astype("datetime64[h]").astype("i8")
    daily = 2 * np.pi * ((valid % 24)[:, None, None] / 24 + lon / 360)
    year = (2 * np.pi * (valid - a) / (b - a))[:, None, None]
    return np.stack(
        [
            area,
            blocked,
            *np.broadcast_arrays(
                h[:, None, None] / 30 - 1,
                np.sin(year),
                np.cos(year),
                np.sin(daily),
                np.cos(daily),
            ),
        ],
        -1,
    ).astype("f")


def predictors(
    t: int,
    h: np.ndarray,
    s: np.ndarray,
    dry: np.ndarray,
    mask: np.ndarray,
    forcing: np.ndarray,
    physical: Path,
    info: dict,
    sig: str,
) -> np.ndarray:
    base = background(t, h, s, dry, mask)
    channels = formation.change(forcing)
    terms = [base]
    with np.load(physical, allow_pickle=False) as z:
        archive.aligned(z, info, t, sig)
        wind = z["x"][:, 2:, ..., LOW]
        valid, at, offset = z["mask"], z["at"], z["offset"]
    cols = [
        lift(
            wind[i],
            valid[i],
            at[i],
            offset[i],
            str(s[3 * i]),
            base[3 * i : 3 * i + 3, ..., -2:],
        )
        for i in range(len(valid))
    ]
    low, aligned, shifted = (np.concatenate(v) for v in zip(*cols, strict=True))
    terms.append(low)
    for k in ("point", "tail"):
        # Current 5 means, peaks, p90, fractions and coverage plus 2 h changes
        # in 5 means. The same width applies to interpolation and native tails.
        terms.append(channels[:, patches.VARIANTS.index(k), ..., :FORCING])
    terms.extend((aligned, shifted))
    return np.concatenate(terms, -1).astype("f2")


def validate(
    g: str, t: int, s: np.ndarray, h: np.ndarray, data: np.ndarray, targets: bool
) -> None:
    if (
        s.shape != (N,)
        or h.shape != (N,)
        or not np.issubdtype(h.dtype, np.integer)
        or np.any(s.reshape(-1, 3) != s[::3, None])
        or np.any(h.reshape(-1, 3) != h[::3, None] + np.arange(3))
        or not ((h >= 13) & (h <= 60)).all()
        or arrays.training_split(t, h) != PLANS[g][0]
        or data.shape != (N, 32, 32, 6 if targets else TOTAL)
    ):
        raise ValueError("Incorrect weather or dates")
    if targets:
        if (
            data.dtype != np.uint8
            or (data > 16).any()
            or (data[..., ::2] < data[..., 1::2]).any()
            or np.any(data[::3, ..., 2:4])
            or np.any(data[..., 2] > data[..., 0])
            or np.any(data[..., 0] > data[..., 4])
        ):
            raise ValueError("Invalid conditional counts")
    elif (
        data.dtype != np.float16
        or not np.isfinite(data).all()
        or np.any((data[..., :2] < 0) | (data[..., :2] > 1))
    ):
        raise ValueError("Invalid predictors")


def write(
    path: Path,
    t: int,
    site: np.ndarray,
    h: np.ndarray,
    key: str,
    x: np.ndarray,
    sig: str,
) -> str:
    if not path.exists():
        if shutil.disk_usage(path.parent).free < 24 * 2**30:
            raise RuntimeError("Vibe free space")
        with path.with_suffix(".part").open("xb") as f:
            np.savez_compressed(f, issue=t, site=site, lead=h, method=sig, **{key: x})
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        if (
            int(z["issue"]) != t
            or str(z["method"]) != sig
            or not np.array_equal(z["site"], site)
            or not np.array_equal(z["lead"], h)
            or not np.array_equal(z[key], x)
        ):
            raise ValueError("Data changed on disk")
    return digest(path)


def pack(root: Path, g: str) -> None:
    cv2.setNumThreads(1)
    d = folder(root, g)
    d.mkdir(parents=True, exist_ok=True)
    sig = freeze(d / "method.json", method(g))
    ref = compare.Reference(root, g)
    weather = patch_store.Source(root, g, PLANS[g][2])
    pin = weather.rec["physics"]
    files = archive.complete(root, ref.info, satellite.PLANS[g], "physics", pin)
    labels = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
    forecasts, targets = {}, {}
    for j, t in enumerate(cases.launches(ref.info), 1):
        s, h, _, dry = ref.load(t)
        mask = np.stack([transition_inputs.geography(str(site)) for site in s])
        path, _, m = archive.check(
            root, ref.info, satellite.PLANS[g], t, "physics", files[str(t)]
        )
        x = predictors(t, h, s, dry, mask, weather.read(t, s, h), path, ref.info, m)
        validate(g, t, s, h, x, False)
        forecasts[str(t)] = write(d / f"issue-{t}.npz", t, s, h, "x", x, sig)
        del x
        _, y = arrays.read_file(
            root / "unified" / g / "outcomes", labels, t, "y", (s, h)
        )
        counts = formation.supervision(y, dry, mask, h, s)
        validate(g, t, s, h, counts, True)
        targets[str(t)] = write(d / f"outcome-{t}.npz", t, s, h, "counts", counts, sig)
        LOG.info("%s portable %d of %d", g, j, len(files))
    if len(forecasts) != PLANS[g][1] or set(targets) != set(forecasts):
        raise ValueError("Incomplete calendar")
    LOG.info(
        "Native lift %s %s",
        g,
        freeze(
            d / "receipt.json",
            {
                "method": sig,
                "forecasts": forecasts,
                "targets": targets,
            },
        ),
    )


class Reader:
    def __init__(self, root: Path, g: str, pin: str):
        self.group = g
        self.folder = folder(root, g)
        self.meta = archive.read(self.folder / "receipt.json", pin)
        self.issues = sorted(map(int, self.meta["forecasts"]))
        if (
            archive.read(self.folder / "method.json", self.meta["method"]) != method(g)
            or len(self.issues) != PLANS[g][1]
            or set(self.meta["targets"]) != set(self.meta["forecasts"])
        ):
            raise ValueError("Changed native study")

    def read(self, t: int, targets: bool = False) -> tuple:
        if t not in self.issues:
            raise ValueError("Wrong time")
        category, name, key = (
            ("targets", "outcome", "counts") if targets else ("forecasts", "issue", "x")
        )
        fp = self.folder / f"{name}-{t}.npz"
        if fp.is_symlink() or digest(fp) != self.meta[category][str(t)]:
            raise ValueError("Unverified portable data")
        with np.load(fp, allow_pickle=False) as z:
            if (
                set(z.files) != {"issue", "site", "lead", "method", key}
                or int(z["issue"]) != t
                or str(z["method"]) != self.meta["method"]
            ):
                raise ValueError("Incorrect features")
            s, h, x = z["site"], z["lead"], z[key]
        validate(self.group, t, s, h, x, targets)
        return s, h, x


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=PLANS)
    arg = p.parse_args()
    pack(arg.root, arg.group)
