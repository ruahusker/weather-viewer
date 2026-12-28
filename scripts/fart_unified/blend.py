"""Freeze private 3 km forecasts using only issued fields and confidence.

All variants use the same texture, generator, station forecast and clock as
the control. The separate verification module alone can load outcomes.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, product, render
from scripts.fart_unified import compare, draft, forecast, train

LOG = logging.getLogger(__name__)
# Lower and upper probability for the lift ramp, maximum dBZ attenuation.
# Weak existing echoes keep their footprint. Strong cores are immutable.
RECIPES = {
    "fade": (1.0, 1.1, 8.0),
    "tight": (0.165, 0.235, 8.0),
    "central": (0.135, 0.205, 8.0),
    "wide": (0.105, 0.175, 8.0),
    "lift": (0.135, 0.205, 0.0),
}
MEMBERS = ("observed-3", "observed-1", "sky-3", "weather-3")


def ramp(lead: np.ndarray) -> np.ndarray:
    h = lead.astype("f")
    return render.smooth((h - 15.0) / 6.0) * render.smooth((61.0 - h) / 5.0)


def interpolate(
    base: np.ndarray,
    other: np.ndarray,
    confidence: np.ndarray,
    mask: np.ndarray,
    lead: np.ndarray,
    recipe: str,
) -> np.ndarray:
    """Mix in linear reflectivity and attenuate marginal, unsupported echoes."""
    lo, hi, decay = RECIPES[recipe]
    if (
        base.shape != other.shape
        or base.shape != confidence.shape
        or base.shape != mask.shape
        or base.ndim != 3
        or mask.dtype != bool
        or base.dtype != np.float32
        or lead.shape != (len(base),)
        or not np.isfinite(base).all()
        or not np.isfinite(other).all()
        or not np.all((confidence >= 0) & (confidence <= 1))
    ):
        raise ValueError("Invalid fields")
    f = ramp(lead)[:, None, None]
    valid = mask & (f > 0) & (base < 35)
    lift = f * render.smooth((confidence - lo) / (hi - lo))
    taper = render.smooth((35.0 - base) / 9.0)
    loss = decay * f * taper * render.smooth((0.13 - confidence) / 0.07)
    out = base.copy()
    dim = valid & (loss > 0) & (base > 5)
    out[dim] = np.maximum(5.0, base[dim] - loss[dim])
    brighten = valid & (lift > 0) & (other > base) & (other >= 5)
    old, new = base[brighten], other[brighten]
    za = np.where(old >= 5, 10.0 ** (0.1 * old), 0.0)
    zb = 10.0 ** (0.1 * np.minimum(new, 80.0))
    dbz = 10.0 * np.log10(np.maximum(1, za + lift[brighten] * (zb - za)))
    dbz = np.where(dbz <= 30, dbz, 30.0 + 4.0 * np.tanh((dbz - 30.0) / 4.0))
    out[brighten] = np.where(dbz >= 5, np.maximum(dbz, old), old)
    return out


def directory(root: Path, trial: str, group: str, member: str, recipe: str) -> Path:
    if group not in compare.CONTROLS or member not in MEMBERS or recipe not in RECIPES:
        raise ValueError("Development only")
    return train.folder(root, trial) / group / f"map-{member}-{recipe}"


class Issued:
    """Verify frozen, label-free archives including member and site order."""

    def __init__(
        self, root: Path, trial: str, group: str, member: str, pin: str
    ) -> None:
        if group not in compare.CONTROLS or member not in MEMBERS:
            raise ValueError("Development only")
        self.folder = train.folder(root, trial) / group
        self.dest = self.folder / f"draft-{member}"
        self.rec = archive.read(self.dest / "receipt.json", pin)
        spec = archive.read(self.dest / "method.json", self.rec["method"])
        if (
            spec["group"] != group
            or spec["member"] != member
            or spec["release"] != cases.REF
            or spec["control"] != compare.CONTROLS[group]
            or spec["source"] != digest(Path(draft.__file__))
            or spec["weather"] != draft.WEATHER[group]
        ):
            raise ValueError("Alternate release changed")
        self.probability_pin = spec["pin"]
        self.probs, meta = draft.check_forecasts(self.folder, spec["pin"], group)
        self.arm = meta["arms"].index(member)
        self.control = compare.Reference(root, group)
        self.issues = sorted(map(int, self.rec["files"]))
        if (
            not self.rec["files"].keys()
            == self.probs["files"].keys()
            == self.control.meta["files"].keys()
        ):
            raise ValueError("Forecast sample mismatch")

    def load(self, t: int) -> tuple:
        s, h, b, _ = self.control.load(t)
        values = []
        for path, rec, key in (
            (self.folder, self.probs, "p"),
            (self.dest, self.rec, "candidate"),
        ):
            file = path / f"{t}.npz"
            if digest(file) != rec["files"][str(t)]:
                raise ValueError("Unsealed input")
            with np.load(file, allow_pickle=False) as z:
                if (
                    int(z["issue"]) != t
                    or str(z["method"]) != rec["method"]
                    or not np.array_equal(z["lead"], h)
                    or not np.array_equal(z["site"], s)
                ):
                    raise ValueError("Issuance mismatch")
                if key == "p":
                    values.append(z[key][:, self.arm].astype("f"))
                else:
                    values.extend((z[key], z["mask"]))
        p, alt, m = values
        forecast.check(p)
        mask = np.repeat(m, 3, axis=0)
        q = np.stack(
            [
                draft.guidance(draft.expand(row, ok))[0]
                for row, ok in zip(p, mask, strict=True)
            ]
        )
        return s, h, b, alt, q, mask


def run(
    root: Path, trial: str, group: str, member: str, pin: str, recipes: list[str]
) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    batch = Issued(root, trial, group, member, pin)
    if not recipes or len(set(recipes)) != len(recipes):
        raise ValueError("Choose distinct recipes")
    destinations = {}
    files = {k: {} for k in recipes}
    for key in recipes:
        target = directory(root, trial, group, member, key)
        target.mkdir(exist_ok=True)
        method = freeze(
            target / "method.json",
            {
                "group": group,
                "member": member,
                "recipe": key,
                "parameters": RECIPES[key],
                "source": digest(Path(__file__)),
                "modules": {
                    m.__name__: digest(Path(m.__file__))
                    for m in (render, product, compare, draft)
                },
                "control": compare.CONTROLS[group],
                "probabilities": batch.probability_pin,
                "draft": pin,
            },
        )
        destinations[key] = (target, method)
    for i, t in enumerate(batch.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        s, h, b, alt, q, mask = batch.load(t)
        shape = (-1, 3, 128, 128)
        for key, (dest, method) in destinations.items():
            path = dest / f"{t}.npz"
            maps = interpolate(b, alt, q, mask, h, key)
            product.protect(maps.reshape(shape), b.reshape(shape), mask[::3], h[::3])
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if (
                        int(z["issue"]) != t
                        or str(z["method"]) != method
                        or not all(
                            np.array_equal(z[k], v)
                            for k, v in (
                                ("site", s),
                                ("lead", h),
                                ("mask", mask[::3]),
                                ("maps", maps),
                            )
                        )
                    ):
                        raise ValueError("Stored forecast mismatch")
            else:
                with path.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(
                        f,
                        issue=t,
                        method=method,
                        site=s,
                        lead=h,
                        mask=mask[::3],
                        maps=maps,
                    )
                path.with_suffix(".part").replace(path)
            files[key][str(t)] = digest(path)
        if i == 1 or i % 4 == 0:
            LOG.info("%s %d/%d launches frozen", group, i, len(batch.issues))
    for key, (dest, method) in destinations.items():
        LOG.info(
            "%s %s %s",
            group,
            key,
            freeze(dest / "receipt.json", {"method": method, "files": files[key]}),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument("--pin", required=True)
    ap.add_argument("--member", choices=MEMBERS, default=draft.PRIMARY)
    ap.add_argument("--recipes", choices=tuple(RECIPES), nargs="+", required=True)
    a = ap.parse_args()
    run(a.root, a.trial, a.group, a.member, a.pin, a.recipes)
