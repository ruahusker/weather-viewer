"""Reconstruct a private national scenario from the completed r29 14Z issue.

Use archived two-decimal composite reflectivity as the control. Reconstruct
the simulated texture and pressure inputs from the same cycle. Published
hourly scalars use less precision than the in-memory weather in the operator.
This is a geometry, handoff and cost study and has no verifying observations.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen
from scripts.fart_lifetime import physics, weather
from scripts.fart_moisture import echo_tables, field_national, spatial_score
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.forecasts import SHARP, check, sha
from scripts.fart_moisture.issued import Columns
from scripts.fart_moisture.national import public_weather, raster

LOG = logging.getLogger(__name__)
STAMP = "2026122714"
ARCHIVE = "3ce5588ca8e2ef2c0cef4c1b0d398ccb26b8ff43831212b8972ee0abaf138da0"


def validate(root: Path) -> None:
    receipt = root / "14z.sha256"
    if sha(receipt) != ARCHIVE or sha(Path(refl_gen.__file__)) != weather.GENERATOR:
        raise ValueError("Unknown national trial or model")
    for line in receipt.read_text().splitlines():
        digest, filename = line.split()
        path = root / "issued" / STAMP / filename
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed {filename}")


def raw(field: field_national.Field, h: int, fine: np.ndarray) -> tuple:
    geo = field.geo
    current = field.history[-1]
    points = np.full((*geo.mask.shape, 14), np.nan, "f")
    points[geo.mask] = fine[field.site].astype("f2").astype("f")
    args = field_national.inputs(
        geo,
        field.lon,
        tuple(field.history[i] for i in (0, 2, 3)),
        points,
        field.init + h,
        h,
    )
    # Only instantaneous channels are used by the auxiliary survival fit.
    profile, _ = air.fields(geo, current, current, current)
    q = air.point(points, field.lon, field.init + h, h, geo.mask)
    data = physics.compute(
        profile.astype("f2").astype("f"), q.astype("f2").astype("f"), geo, field.sample
    )
    return args, data.features


@torch.inference_mode()
def build(folder: Path, device: str, end: int) -> None:
    root = folder / "lifetime/national"
    validate(root)
    if not 13 <= end <= 60:
        raise ValueError("Invalid final hour")
    src = Columns(root / "issued", STAMP)
    field = field_national.Field(folder, src.init)
    sharp = refl_gen.ReflGenCompanion(SHARP, check(SHARP), {}, seed=src.init)
    if not np.array_equal(sharp.mask, field.mask) or src.reader.ready != 84:
        raise ValueError("Publication grid mismatch")
    models = [copy.deepcopy(net).to(device) for net in field.nets]
    directory = root / ("context-" + device)
    directory.mkdir(exist_ok=True)
    code = {
        p.name: sha(p)
        for p in (
            Path(__file__),
            Path(physics.__file__),
            Path(echo_tables.__file__),
            Path(field_national.__file__),
            Path(public_weather.__code__.co_filename),
            Path(air.__file__),
        )
    }
    meta = {
        "archive": ARCHIVE,
        "stamp": STAMP,
        "init": src.init,
        "code": code,
        "device": device,
        "models": field.fits,
        "generator": weather.GENERATOR,
    }
    weather.keyfile(directory / "identity.json", meta)
    receipt = directory / "receipt.json"
    if receipt.exists():
        raise FileExistsError("Already complete")
    start = time.monotonic()
    stats = {}
    for h in range(sharp.FIRST, end + 1):
        before = time.monotonic()
        p, upper = src.profile(h)
        velocity = sharp.noise.step(
            np.clip(raster(upper[:, 2, 2], 10.0) * (1.852 / 3.0), -12, 12),
            np.clip(-raster(upper[:, 2, 3]) * (1.852 / 3.0), -12, 12),
            rho=sharp.rho,
        )
        if h >= 10:
            field.step(h, p, upper)
        if h < 13:
            continue
        path = directory / f"f{h:02d}.npz"
        if path.is_file():
            stats[str(h)] = {"digest": sha(path)}
            continue
        error = src.verify(h, p, upper)
        if error > 0.01:
            raise ValueError("Pressure anchor mismatch")
        fine = public_weather(src.reader, h, p, upper)
        base = src.reader._row("reflectivity", h)
        if not np.isfinite(base).all() or np.any(
            (base < 5) & (base != refl_gen.CLEAR_DBZ)
        ):
            raise ValueError("Invalid public reflectivity")
        del p, upper
        begin = time.monotonic()
        args, features = raw(field, h, fine)
        t0 = time.monotonic()
        pred = spatial_score.probability(models, tuple(a.to(device) for a in args))[0]
        t1 = time.monotonic()
        maxdiff = None
        if h in (13, 24, 36, 48, 60):
            control = spatial_score.probability(field.nets, args)[0]
            maxdiff = float(np.abs(pred - control).max())
            if maxdiff > 0.0001:
                raise ValueError(f"Processor disagreement {maxdiff}")
        if not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
            raise ValueError("Missing spatial estimates")
        pred[~field.geo.mask] = 0
        t2 = time.monotonic()
        wx = fine[:, [0, 1, 2, 10, 11]]
        x = echo_tables.national(field, fine, pred, h)
        if not np.isfinite(x).all() or not np.isfinite(wx[:, :3]).all():
            raise ValueError("Missing conditions")
        payload = {
            "lead": h,
            "base": base,
            "probability": pred.astype("f2"),
            "noise": velocity.astype("f2"),
            "weather": wx.astype("f2"),
            "raw": x.astype("f2"),
            "physics": features.astype("f2"),
        }
        t3 = time.monotonic()
        with path.with_suffix(".part").open("wb") as stream:
            np.savez(stream, **payload)
        path.with_suffix(".part").replace(path)
        stats[str(h)] = {
            "anchor": error,
            "cpu_gpu_diff": maxdiff,
            "digest": sha(path),
            "archive_restore": begin - before,
            "columns": t0 - begin,
            "spatial": t1 - t0,
            "factors": t3 - t2,
        }
        if h == 13 or h % 6 == 0 or h == end:
            LOG.info(
                "F%02d %s %.2fs for spatial fit, max difference %s, %.1fs elapsed",
                h,
                device,
                t1 - t0,
                maxdiff,
                time.monotonic() - start,
            )
    if end == 60:
        weather.keyfile(
            receipt, {"spec": sha(directory / "identity.json"), "results": stats}
        )
        LOG.info("National weather receipt %s", sha(receipt))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--end", type=int, default=60)
    a = cli.parse_args()
    build(a.folder, a.device, a.end)
