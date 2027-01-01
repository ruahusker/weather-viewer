"""Paired 08 UTC Jan 1 case with the frozen r37 warm start and saved forecasts.

Inputs are the launch packets from the original full-grid r37 experiment.
Only geometry is read from the earlier comparison region. The public
publisher, its cycle directory and the two control snapshots are read-only.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as eg
from pipeline.plains import grids, plains_v8
from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_cloud as cloud
from pipeline.plains import pacific_column as column
from pipeline.plains import pacific_cyclone as cyclone
from pipeline.plains import pacific_decoder as decoder
from pipeline.plains import pacific_echo as echo
from pipeline.plains import pacific_refl as pac
from pipeline.plains import refl_flow_v4 as flow
from scripts.r37_pacific_replay import RELEASES, load_array
from scripts.r38_examples import initial
from scripts.r38_windows import issue_hour

STAMP = "2027010108"
LOG = logging.getLogger(__name__)


@torch.inference_mode()
def atmosphere(original: Path, root: Path) -> None:
    """Repeat the same two issues and verify r37's complete atmospheric driver."""
    dest = root / "atmos"
    dest.mkdir(exist_ok=True)
    core, _ = plains_v8.load_neural_atmos_v3_core(
        RELEASES / "fart-core24-v1/neural_atmos_v3.pt", device="cpu"
    )
    core.eval()
    weight = pa.ocean_weights(core.grid)
    reports = np.load(original / "reports30.npy")
    now = issue_hour(STAMP)
    for issue in (now - 1, now):
        with np.load(original / f"candidate{issue % 24}.npz") as a:
            if int(a["hour"]) != issue:
                raise ValueError("Wrong station issue")
            state = a["state"]
            ctx = torch.from_numpy(a["ctx"][None])
        if issue == now:
            state, used = pa.cycle(state, weight, issue, root / "case-cycle")
            if not used:
                raise ValueError("Missing previous F01")
        motion = load_array(original, "goes_flow_v1", issue)
        first = pa.flow_nudge(state, motion, weight)
        first, info = pa.surface_update(first, reports, core.grid, weight, issue * 3600)
        LOG.info("Cold start %s, observations %s", issue != now, info)
        ticks = torch.tensor([issue])
        out, aux = core(
            torch.from_numpy(first[None]),
            ctx,
            ticks,
            column.LEADS if issue == now else (0, 1),
            short_1h_until=18,
            return_aux=True,
        )
        if issue != now:
            pa.save_cycle(root / "case-cycle", issue, out[0, 1].numpy())
    ir = load_array(original, "goes_v2", now)
    with np.load(original / "raw8.npz") as a:
        mw = a["atms"]
    x, anchor = cyclone.realtime_inputs(now, reports, motion, ir, mw)
    low, falling = cyclone.infer(original / "cyclone-low.pt", x, anchor)
    constrained = torch.from_numpy(
        cyclone.constrain_forecast(
            core.grid, out[0].numpy(), weight, low[0], falling[0]
        )[None]
    )
    current = flow.extract_synoptic_refl_driver(
        core, constrained, ctx, aux["wet_logit"], aux["sat700_logit"]
    )[0].numpy()
    with np.load(original / "drivers.npz") as reference:
        if int(reference["issue"]) != now:
            raise ValueError("Wrong atmospheric verification issue")
        baseline = reference["driver"]
        err = np.abs(current.astype(baseline.dtype) - baseline)
        LOG.info(
            "Frozen r37 driver max deviation %.6f MAE %.8f",
            err.max(),
            err.mean(dtype=float),
        )
        np.testing.assert_allclose(
            current.astype(baseline.dtype), baseline, atol=0.032, rtol=0.003
        )
    candidate = column.integrate(core, out, constrained, ctx, ticks, weight)
    evolved = flow.extract_synoptic_refl_driver(
        core, candidate.state, ctx, candidate.wet, candidate.sat
    )[0].numpy()
    with np.load(original / "reference-drivers.npz") as f:
        ref = f["driver"]
    states = candidate.state[0].numpy()

    def crop(a: np.ndarray) -> np.ndarray:
        return a[(..., *cloud.WEST)]

    info = {
        "issue": now,
        "version": column.VERSION,
        "state": crop(states).astype("f2"),
        "driver": np.stack([crop(x) for x in (ref, current, evolved)]).astype("f2"),
        "ir": crop(ir),
        "motion": crop(motion),
        "mw": crop(mw),
    }
    np.savez(dest / f"{STAMP}.npz", **info)
    from pipeline.plains.pacific_boundary import Boundary
    from scripts.r38_reference import args

    with np.load(original / "base8.npz") as base, np.load(original / "raw8.npz") as raw:
        original_state = pa.advance(core, now, base["state"], base["ctx"])
        boundary = Boundary(core.grid, args("marine-v1"))
        matched = boundary.apply(
            raw["b"], now, torch.from_numpy(original_state[None]), constrained
        )
    moved = column.integrate(core, out, matched, ctx, ticks, weight)
    revised = flow.extract_synoptic_refl_driver(
        core, moved.state, ctx, moved.wet, moved.sat
    )[0].numpy()
    variant = info.copy()
    variant["state"] = crop(moved.state[0].numpy()).astype("f2")
    variant["driver"] = info["driver"].copy()
    variant["driver"][2] = crop(revised).astype("f2")
    np.savez(dest / f"{STAMP}-marine.npz", **variant)
    # A complete uncoupled ablation, with the identical diagnosed r37 surface.
    info["state"] = crop(constrained[0].numpy()).astype("f2")
    info["driver"][2] = info["driver"][1]
    np.savez(dest / f"{STAMP}-uncoupled.npz", **info)


def region(original: Path, geometry: Path) -> tuple:
    with np.load(original / "r36c/domain.npz") as f:
        x, y, cells = f["x"], f["y"], f["cells"]
    r, c = np.nonzero(eg.mask())
    rows, cols = r[cells], c[cells]
    lon, lat = eg.grid()
    np.testing.assert_allclose(lon[rows, cols], x, atol=0.0001)
    np.testing.assert_allclose(lat[rows, cols], y, atol=0.0001)
    area = (x > -128) & (x < -115) & (y > 29) & (y < 40)
    with np.load(geometry) as geom:
        np.testing.assert_allclose(geom["x"], x[area])
        np.testing.assert_allclose(geom["y"], y[area])
        area[area] = geom["ocean"].astype(bool)
    area &= (x >= -126) & (x <= -120) & (y >= 31) & (y <= 38)
    if area.sum() != 41320:
        raise ValueError("Different matched comparison region")
    return rows, cols, x, y, area


def run(
    root: Path,
    original: Path,
    geometry: Path,
    name: str,
    nets: list[str],
    settings: Path,
    uncoupled: bool,
    marine: bool = False,
    front: str | None = None,
    spectral: str | None = None,
    growth: bool = True,
    coherent: bool = False,
    wave: bool = False,
    steering: str | None = None,
    balanced: bool = False,
    rain_motion: str | None = None,
    gradient: bool = False,
    coupled: bool = False,
    hydro: str | None = None,
    passive: bool = False,
) -> None:
    dest = root / "case" / name
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    suffix = "-uncoupled" if uncoupled else ("-marine" if marine else "")
    with (
        np.load(root / "atmos" / f"{STAMP}{suffix}.npz") as a,
        np.load(root / "archive/goes" / f"{STAMP}.npz") as goes,
    ):
        scene = bands.Scene(
            issue_hour(STAMP),
            a,
            goes,
            initial(root, STAMP),
            cloud.load(root / "cloud/cloud.pt"),
        )
        if (
            front
            or spectral
            or coherent
            or wave
            or steering
            or balanced
            or rain_motion
            or gradient
            or coupled
        ):
            from pipeline.plains import (
                pacific_front,
                pacific_rain_motion,
                pacific_spectrum,
                pacific_steering,
                pacific_structure,
            )

            flow_net = (
                pacific_front.load(root / "work" / front / "front.pt")
                if front
                else None
            )
            spec_net = (
                pacific_spectrum.load(root / "work" / spectral / "spectral.pt")
                if spectral
                else None
            )
            with np.load(root / "archive/history" / f"{STAMP}.npz") as hist:
                scene = pacific_structure.Structure(
                    scene,
                    goes,
                    hist,
                    flow_net,
                    spec_net,
                    use_growth=growth,
                    coherent=coherent,
                    wave=wave,
                    balanced=balanced,
                    gradient=gradient,
                    coupled=coupled,
                    rain_motion=pacific_rain_motion.open_model(
                        root / "work", rain_motion
                    ),
                    steering=pacific_steering.load(
                        root / "work" / steering / "steer.pt"
                    )
                    if steering
                    else None,
                )
    if hydro:
        from pipeline.plains import pacific_hydro

        scene = pacific_hydro.Hydro(
            scene, pacific_hydro.Options.read(root, hydro, feedback=not passive)
        )
    elif passive:
        raise ValueError("Missing hydrometeor solver")
    water = pac.ocean_grid()
    models = [decoder.load(root / "work" / n / "best.pt") for n in nets]
    model = echo.Forecast(scene, models, echo.Settings.read(settings), water)
    rows, cols, x, y, area = region(original, geometry)
    mask = np.zeros_like(water, dtype=bool)
    mask[rows, cols] = True
    if np.any((water > 0) & ~mask):
        LOG.info(
            "%s Pacific cells not included in the saved r37 regional snapshot",
            int(((water > 0) & ~mask).sum()),
        )
    LOG.info("Initialization %.2fs", time.monotonic() - start)
    report = []
    for h in range(19):
        with (
            np.load(original / f"candidate-f{h:02}.npz") as a,
            np.load(original / f"r36c/f{h:02}.npz") as f,
        ):
            old = a["dbz"]
            pressure = a["p"]
            baseline = grids.unpack("reflectivity", f["reflectivity"])
        bg = np.full(water.shape, -32.0, np.float32)
        bg[rows, cols] = old
        if model.settings.background == "r36c" and h > 0:
            # Skip the additional V4 ocean decoder. The published national
            # solution is also the background at hours after the experiment.
            at_sea = water[rows, cols] > 0
            bg[rows[at_sea], cols[at_sea]] = baseline[at_sea]
        t = time.monotonic()
        out = model.apply(h, bg)
        dt = time.monotonic() - t
        np.testing.assert_array_equal(out[water == 0], bg[water == 0])
        if h == 0:
            np.testing.assert_array_equal(out, bg)
        dbz = np.stack([baseline, old, out[rows, cols]])
        np.savez_compressed(
            dest / f"f{h:02}.npz",
            dbz=dbz.astype("f2"),
            pressure=pressure.astype("f"),
            hour=h,
        )
        info = {"h": h, "seconds": dt}
        for k, z in zip(["r36c", "r37", "r38"], dbz, strict=True):
            info[k] = [
                round(float((z[area] >= level).mean()), 6) for level in (5, 20, 35)
            ]
        report.append(info)
        LOG.info("F%02d %.3fs %s %s %s", h, dt, info["r36c"], info["r37"], info["r38"])
    np.savez_compressed(dest / "domain.npz", x=x, y=y, rows=rows, cols=cols, area=area)
    (dest / "report.json").write_text(json.dumps(report, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument(
        "--geometry",
        type=Path,
        default=Path("data/performance/fart-r36c-20270101/pac07_f05.npz"),
    )
    p.add_argument("--name")
    p.add_argument("--nets", nargs="+")
    p.add_argument("--settings", type=Path)
    p.add_argument("--uncoupled", action="store_true")
    p.add_argument("--marine", action="store_true")
    p.add_argument("--front")
    p.add_argument("--spectral")
    p.add_argument("--no-growth", action="store_true")
    p.add_argument("--coherent", action="store_true")
    p.add_argument("--wave", action="store_true")
    p.add_argument("--steering")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--rain-motion")
    p.add_argument("--gradient", action="store_true")
    p.add_argument("--coupled", action="store_true")
    p.add_argument(
        "--hydro", help="Issued liquid-water regression name, or cold for a dry start"
    )
    p.add_argument(
        "--passive",
        action="store_true",
        help="Disable latent heat and evaporative pressure feedback",
    )
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if opt.prepare:
        atmosphere(opt.original, opt.root)
    if opt.name:
        run(
            opt.root,
            opt.original,
            opt.geometry,
            opt.name,
            opt.nets or [opt.name],
            opt.settings,
            opt.uncoupled,
            opt.marine,
            opt.front,
            opt.spectral,
            not opt.no_growth,
            opt.coherent,
            opt.wave,
            opt.steering,
            opt.balanced,
            opt.rain_motion,
            opt.gradient,
            opt.coupled,
            opt.hydro,
            opt.passive,
        )


if __name__ == "__main__":
    main()
