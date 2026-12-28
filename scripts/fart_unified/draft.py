"""Pass a unified storm forecast to FART's own 3 km echo generator, without labels.

A deterministic alternate realization uses the same launch, fine weather and
moving texture as r29a. The separate confidence blending stage preserves the
early forecast and strong cores. This program never observes verifying radar.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_storm import archive, cases, reference, render, weather
from scripts.fart_unified import compare, forecast, satellite, train

LOG = logging.getLogger(__name__)
WEATHER = {
    "fit": "d76ac3e705c641e8295bac7c5bb761742ca68dfc68fe89337e354c63b7c5ce6f",
    "extra": "e2b4e8c48e36ac11af9f8ca79186ab02c71d50c9a6e8c73edd7b3c6322ca8ce4",
}
PRIMARY = "observed-3"


def expand(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if (
        p.shape != (32, 32, len(forecast.NAMES))
        or mask.shape != (128, 128)
        or mask.dtype != bool
    ):
        raise ValueError("Probability lattice")
    area = mask.reshape(32, 4, 32, 4).mean((1, 3), dtype="f")
    w = compare.enlarge(area)
    values = np.stack(
        [compare.enlarge(v * area) for v in p.astype("f").transpose(2, 0, 1)], -1
    )
    values /= np.maximum(w[..., None], 0.01)
    values[~mask | (w < 0.25)] = 0
    return values


def guidance(v: np.ndarray) -> tuple:
    """Use occurrence and conditional intensity separately when lifting the dry mask."""
    weak, wet, strong, organized = np.moveaxis(v[..., :4], -1, 0)
    # A 36 km organized echo is supporting evidence, not a point guarantee.
    confidence = np.clip(0.90 * wet + 0.045 * organized, 0, 1)
    gain = render.smooth((confidence - 0.055) / 0.14) * render.smooth(
        (weak - 0.10) / 0.22
    )
    conditional = strong / np.maximum(0.02, wet)
    peak = 20 + 14 * np.minimum(1.0, conditional * 1.6)
    occurrence = np.clip(0.245 + 0.65 * wet, 0.245, 0.75)
    mm = np.power(10 ** (0.1 * peak) / 200, 0.625)
    rate = np.minimum(occurrence * mm / 25.4, 0.30)
    return confidence, (
        gain,
        np.zeros_like(gain),
        occurrence,
        rate,
        peak * (0.76 + 0.24 * wet),
    )


def condition(x: np.ndarray, h: int, guide: tuple) -> tuple:
    prior = gen.smooth_prior_from_env(*np.moveaxis(x[..., :3], -1, 0))
    _, support = replay.channel(x, h, prior)
    return render.condition(x, prior, h, render.temper(guide, support[0], 0.56))


def execute(
    model: replay.Generator,
    t: int,
    h: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    noise: np.ndarray,
    valid: np.ndarray,
    base: np.ndarray,
) -> np.ndarray:
    n = len(h)
    if (
        base.shape != (n, 128, 128)
        or noise.shape != base.shape
        or valid.shape != base.shape
        or w.shape != (*base.shape, 14)
    ):
        raise ValueError("Unaligned native inputs")
    result = base.copy()
    for first in range(0, n, reference.BATCH):
        selection, channels, aux, seeds = [], [], [], []
        for i in range(first, min(first + reference.BATCH, n)):
            hour = int(h[i])
            if not 16 <= hour <= 60:
                continue
            _, guide = guidance(expand(p[i], valid[i]))
            if not guide[0].any():
                continue
            stamp = reference.instant(t + hour)
            channels.append(condition(w[i].astype("f"), hour, guide))
            aux.append(
                gen.make_scalar_cond(hour, 0.0, stamp.hour, stamp.timetuple().tm_yday)
            )
            seeds.append(noise[i])
            selection.append(i)
        if selection:
            result[selection] = np.where(
                valid[selection], model.apply(channels, aux, seeds), gen.CLEAR_DBZ
            )
    if not np.isfinite(result).all() or not np.array_equal(
        result[h <= 15], base[h <= 15]
    ):
        raise ValueError("Invalid alternate field")
    return result


def check_forecasts(folder: Path, pin: str, group: str) -> tuple:
    rec = archive.read(folder / "receipt.json", pin)
    meta = archive.read(folder / "method.json", rec["method"])
    if (
        meta["outputs"] != list(forecast.NAMES)
        or meta["group"] != group
        or meta["code"] != digest(Path(forecast.__file__))
    ):
        raise ValueError("Wrong neural forecast")
    return rec, meta


def run(root: Path, trial: str, group: str, pin: str, member: str) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = train.folder(root, trial) / group
    rec, spec = check_forecasts(folder, pin, group)
    ref = compare.Reference(root, group)
    plan = satellite.PLANS[group]
    controls = archive.complete(root, ref.info, plan, "weather", WEATHER[group])
    if (
        rec["files"].keys() != ref.meta["files"].keys()
        or digest(Path(gen.__file__)) != weather.GEN
    ):
        raise ValueError("Wrong release")
    arm = spec["arms"].index(member)
    dest = folder / f"draft-{member}"
    dest.mkdir(exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "group": group,
            "pin": pin,
            "member": member,
            "weather": WEATHER[group],
            "release": cases.REF,
            "control": compare.CONTROLS[group],
            "generator": weather.GEN,
            "source": digest(Path(__file__)),
            "modules": {
                m.__name__: digest(Path(m.__file__))
                for m in (render, reference, replay, compare)
            },
        },
    )
    model = replay.Generator("mps")
    before = time.monotonic()
    files = {}
    for i, t in enumerate(sorted(map(int, rec["files"])), 1):
        sites, h, b, _ = ref.load(t)
        file = folder / f"{t}.npz"
        if digest(file) != rec["files"][str(t)]:
            raise ValueError("Changed guidance")
        with np.load(file, allow_pickle=False) as z:
            if (
                str(z["method"]) != rec["method"]
                or int(z["issue"]) != t
                or not np.array_equal(z["lead"], h)
                or not np.array_equal(z["site"], sites)
            ):
                raise ValueError("Mixed forecasts")
            p = z["p"][:, arm].astype("f")
            forecast.check(p)
        out = dest / f"{t}.npz"
        if not out.is_file():
            if shutil.disk_usage(root).free < 24 * 2**30:
                raise RuntimeError("Research storage budget")
            path, _, _ = archive.check(
                root, ref.info, plan, t, "weather", controls[str(t)]
            )
            with np.load(path, allow_pickle=False) as z:
                w = z["weather"].reshape(*b.shape, 14)
                noise = z["noise"].reshape(b.shape)
                mask = np.repeat(z["mask"], 3, axis=0)
            proposal = execute(model, t, h, p, w, noise, mask, b)
            with out.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    issue=t,
                    method=method,
                    site=sites,
                    lead=h,
                    mask=mask[::3],
                    candidate=proposal,
                )
            out.with_suffix(".part").replace(out)
        with np.load(out, allow_pickle=False) as z:
            if (
                int(z["issue"]) != t
                or str(z["method"]) != method
                or not np.array_equal(z["lead"], h)
                or not np.array_equal(z["site"], sites)
            ):
                raise ValueError("Unexpected alternate forecast")
        files[str(t)] = digest(out)
        if i == 1 or i % 4 == 0 or i == len(rec["files"]):
            LOG.info(
                "%s %d/%d days %.1fs",
                group,
                i,
                len(rec["files"]),
                time.monotonic() - before,
            )
    LOG.info(
        "%s alternate map %s",
        group,
        freeze(dest / "receipt.json", {"method": method, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial")
    parser.add_argument("group", choices=("extra", "fit"))
    parser.add_argument("--pin", required=True)
    parser.add_argument(
        "--member",
        default=PRIMARY,
        choices=(PRIMARY, "observed-1", "weather-3", "sky-3"),
    )
    a = parser.parse_args()
    run(a.root, a.trial, a.group, a.pin, a.member)
