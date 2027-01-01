"""Run a private F01–18 Pacific replay using frozen FART inputs and packed r36c fields.

The surface background is the archived FART map. Only the Pacific increments,
3-hour synoptic driver, and 3 km reflectivity decoder are re-computed. Never
write this evaluation into a release, public forecast grid or archive.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import conditions, grids, observations, plains_v8
from pipeline.plains import extended_grid as eg
from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_cyclone as cyclone
from pipeline.plains import pacific_refl as pac
from pipeline.plains import refl_flow_v4 as flow

LOG = logging.getLogger(__name__)
RELEASES = Path("data/plains/conus/releases")
LEADS = tuple(range(19))


def load_array(root: Path, prefix: str, issue: int) -> np.ndarray:
    stamp = observations.instant(issue).strftime("%Y%m%d%H")
    return np.load(root / "r36c" / f"{prefix}_live_{stamp}.npy")


@torch.inference_mode()
def prepare(root: Path, hour: int) -> None:
    """Rebuild both backgrounds and the new driver from the saved analysis inputs."""
    core, _ = plains_v8.load_neural_atmos_v3_core(
        RELEASES / "fart-core24-v1/neural_atmos_v3.pt", device="cpu"
    )
    core.eval()
    reports = np.load(root / "reports30.npy")
    with np.load(root / f"base{hour}.npz") as base:
        now = int(base["hour"])
        control = pa.advance(core, now, base["state"], base["ctx"])
    weight = pa.ocean_weights(core.grid)
    diagnostics = []
    for issue in (now - 1, now):
        h = observations.instant(issue).hour
        with np.load(root / f"candidate{h}.npz") as inputs:
            if int(inputs["hour"]) != issue:
                raise ValueError("Wrong issue in analysis packet")
            state, context = inputs["state"], inputs["ctx"]
        motion = load_array(root, "goes_flow_v1", issue)
        first, used = (
            pa.cycle(state, weight, issue, root / "cycle")
            if issue == now
            else (state, False)
        )
        first = pa.flow_nudge(first, motion, weight)
        first, meta = pa.surface_update(first, reports, core.grid, weight, issue * 3600)
        ctx = torch.from_numpy(context[None])
        outer, aux = core(
            torch.from_numpy(first[None]),
            ctx,
            torch.tensor([issue]),
            LEADS if issue == now else (0, 1),
            short_1h_until=18,
            return_aux=True,
        )
        pa.save_cycle(root / "cycle", issue, outer[0, 1].numpy())
        meta.update(issue=issue, previous_f01=used)
        diagnostics.append(meta)
        LOG.info("Surface analysis %s", meta)
    with np.load(root / f"raw{hour}.npz") as raw:
        x, anchor = cyclone.realtime_inputs(
            now, reports, motion, load_array(root, "goes_v2", now), raw["atms"]
        )
    prediction, deepening = cyclone.infer(root / "cyclone-low.pt", x, anchor)
    updated = cyclone.constrain_forecast(
        core.grid, outer[0].numpy(), weight, prediction[0], deepening[0]
    )
    if not np.isfinite(updated).all():
        raise ValueError("Invalid r37 trajectory")
    drivers = flow.extract_synoptic_refl_driver(
        core,
        torch.from_numpy(updated[None]),
        ctx,
        aux["wet_logit"],
        aux["sat700_logit"],
    )[0].numpy()
    # Store only the pressure, surface and steering wind increments used downstream.
    channels = [*pa.SURFACE, flow._IDX_U700, flow._IDX_V700]
    delta = updated[:, channels] - control[:, channels]
    np.savez(
        root / "drivers.npz",
        issue=now,
        delta=delta,
        driver=drivers.astype(np.float16),
        anchors=anchor,
        prediction=prediction,
        falling=deepening,
        active=int(np.isfinite(anchor[..., 0]).sum()),
    )
    (root / "analysis.json").write_text(json.dumps(diagnostics, indent=2))
    LOG.info(
        "Built hourly drivers for %d anchored stations",
        np.isfinite(anchor[..., 0]).sum(),
    )


def wind(fields: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    direction = np.deg2rad(fields[name + "_dir"])
    return tuple(
        np.nan_to_num(-fields[name] * v) for v in (np.sin(direction), np.cos(direction))
    )


def summary(
    x: np.ndarray, y: np.ndarray, p: np.ndarray, z: np.ndarray, mask: np.ndarray
) -> dict:
    """A center and a radial pressure contrast are diagnostics, not track skill."""
    i = np.nanargmin(np.where(mask, p, np.nan))
    r = np.hypot((x - x[i]) * 111.2 * np.cos(np.deg2rad(y[i])), (y - y[i]) * 111.2)
    ring = (r >= 92) & (r <= 108) & mask
    return {
        "lon": float(x[i]),
        "lat": float(y[i]),
        "pressure": float(p[i]),
        "ring_hpa": float(np.nanmean(p[ring]) - p[i]) if ring.any() else None,
        "echo20": float(np.mean(z[mask] >= 20)),
        "echo35": float(np.mean(z[mask] >= 35)),
    }


@torch.inference_mode()
def prepare_reference(root: Path, hour: int) -> None:
    """Build a matched control to quantify differences from reconstruction."""
    core, _ = plains_v8.load_neural_atmos_v3_core(
        RELEASES / "fart-core24-v1/neural_atmos_v3.pt", device="cpu"
    )
    core.eval()
    with np.load(root / f"base{hour}.npz") as inputs:
        now = int(inputs["hour"])
        state = torch.from_numpy(inputs["state"][None])
        ctx = torch.from_numpy(inputs["ctx"][None])
    outer, aux = core(
        state, ctx, torch.tensor([now]), LEADS, short_1h_until=18, return_aux=True
    )
    drivers = flow.extract_synoptic_refl_driver(
        core, outer, ctx, aux["wet_logit"], aux["sat700_logit"]
    )[0].numpy()
    np.savez(
        root / "reference-drivers.npz",
        issue=now,
        driver=drivers.astype(np.float16),
        delta=np.zeros((len(LEADS), 5, *drivers.shape[-2:]), np.float32),
    )


def replay(root: Path, hour: int, compare: Path, reference: bool = False) -> None:
    """Advance noise and radar every hour. Use the same 3 km western tile lattice."""
    from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid

    stem = "reference" if reference else "candidate"
    with np.load(
        root / ("reference-drivers.npz" if reference else "drivers.npz")
    ) as src:
        now, drivers, delta = int(src["issue"]), src["driver"], src["delta"]
    grid = NeuralAtmosV2Grid()
    comp = flow.ReflFlowV4Companion(RELEASES / "fart-refl-flow-v4b", {}, {}, seed=now)
    comp.set_na3_physics(drivers[:, :14], grid, knot_leads=LEADS)
    with np.load(root / "r36c/domain.npz") as dom:
        x, y, cells = dom["x"], dom["y"], dom["cells"]
    iy, ix = comp.my[cells], comp.mx[cells]
    xy = pa.points(grid, y, x)
    width = min(comp.width, int((ix.max() + 128 + 95) // 96) * 96 + 128)
    ocean = pac.ocean_grid()[:, :width]
    weights = ocean[iy, ix]
    latlon = (x > -128) & (x < -115) & (y > 29) & (y < 40)
    # Only geometry from the earlier comparison, never any comparison forecast.
    with np.load(compare) as geom:
        np.testing.assert_allclose(x[latlon], geom["x"])
        np.testing.assert_allclose(y[latlon], geom["y"])
        area = np.zeros_like(x, bool)
        area[latlon] = geom["ocean"].astype(bool)
    area &= (x >= -126) & (x <= -120) & (y >= 31) & (y <= 38)
    folder = RELEASES / "fart-marine-v1"
    marine = conditions.MarineV1Companion(
        folder,
        {},
        json.loads((folder / "verification.json").read_text()),
        (iy, ix),
        pacific_shadow=True,
    )
    with np.load(root / f"raw{hour}.npz") as raw:
        marine.prepare(raw["b"], now)
        comp.run_synoptic_from_driver(
            drivers[::3],
            raw["rf"],
            load_array(root, "goes_flow_v1", now),
            now,
            grid,
            knot_leads=LEADS[::3],
        )
    old_rectangle = np.zeros_like(comp.mask)
    old_rectangle[eg.INNER] = True
    # In the packed background the old offshore blend has already run. Don't double it.
    expanded = (old_rectangle[iy, ix] | (x >= -120)) & (weights > 0)
    LOG.info(
        "Forecast %d, %d newly eligible marine cells, %d comparison cells",
        now,
        expanded.sum(),
        area.sum(),
    )

    def scatter(v: np.ndarray, fill: float = 0.0, full: bool = False) -> np.ndarray:
        a = np.full((comp.height, comp.width if full else width), fill, np.float32)
        a[iy, ix] = np.nan_to_num(v, nan=fill)
        return a

    results = {}
    for h in LEADS:
        with np.load(root / "r36c" / f"f{h:02}.npz") as data:
            f = {k: grids.unpack(k, data[k]) for k in data.files}
        orig = f["reflectivity"]
        p = f["mslp"]
        fields = np.zeros((len(x), 7), dtype=np.float32)
        fields[:, 2], fields[:, 3] = wind(f, "wind_speed")
        fields[:, 6] = p - 1000.0
        if not reference:
            merged = marine.apply(fields.copy(), h)
            fields[expanded] = merged[expanded]
        change = pa.sample(delta[h], xy) * weights[:, None]
        pressure = fields[:, 6] + 1000.0 + change[:, 0]
        u10, v10 = fields[:, 2:4].T + change[:, 1:3].T * marine.MS_TO_MPH
        if h == 0:
            comp._f00_adv_dbz = scatter(orig, flow.CLEAR_DBZ, full=True)
            forecast = orig.copy()
        else:
            u700, v700 = wind(f, "wind_700mb")
            u = np.clip(
                scatter(u700 + change[:, 3] * 1.94384, 10.0, full=True) * 1.852 / 3.0,
                -12.0,
                12.0,
            )
            v = np.clip(
                scatter(v700 + change[:, 4] * 1.94384, 0.0, full=True) * (-1.852 / 3.0),
                -12.0,
                12.0,
            )
            comp._f00_adv_dbz = flow.advect_f00_radar(comp._f00_adv_dbz, u, v)
            noise = comp.noise.step(u, v, rho=comp.rho)[:, :width]
            phys = {
                key: cv2.remap(
                    drivers[h, k].astype(np.float32),
                    comp._na2_mx[:, :width],
                    comp._na2_my[:, :width],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                for k, key in enumerate(flow.ATMOS_PHYS_KEYS)
            }
            detail = flow.build_cond_channels_v2(
                comp._f00_adv_dbz[:, :width],
                h,
                scatter(f["pop_1h"] / 100.0),
                scatter(f["precip"]),
                scatter(f["thunder_1h"] / 100.0),
                scatter(f["temp_2m"], 55.0),
                scatter(f["dewpoint_2m"], 45.0),
                scatter(u10),
                scatter(v10),
                scatter(pressure, 1013.25),
                phys,
            )
            cond = np.concatenate([detail, comp._interp_syn_4(h)[:, :, :width]])
            if not reference:
                cond = pac.condition(cond, ocean, h)
            dt = observations.instant(now + h)
            scalar = flow.make_scalar_cond_v2(
                h, float(dt.hour), float(dt.timetuple().tm_yday)
            )
            echo, _ = flow.run_conus_tiles_v4(
                comp.model,
                cond,
                scalar,
                noise,
                tile=comp.tile,
                halo=comp.halo,
                stride=comp.stride,
                batch_size=comp.batch_size,
                noise_scale=comp.noise_scale,
            )
            clean = flow.despeckle_output_dbz(echo, min_area=12, keep_peak_dbz=22.0)
            forecast = pac.combine(orig, clean[iy, ix], weights)
        np.testing.assert_array_equal(forecast[weights == 0], orig[weights == 0])
        results[h] = {
            "r36c": summary(x, y, p, orig, area),
            ("reconstructed" if reference else "r37"): summary(
                x, y, pressure, forecast, area
            ),
        }
        np.savez_compressed(
            root / f"{stem}-f{h:02}.npz", p=pressure, u=u10, v=v10, dbz=forecast
        )
        LOG.info("F%02d %s", h, results[h])
        (root / ("reference-track.json" if reference else "track.json")).write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hour", type=int, default=8)
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path("data/performance/fart-r36c-20270101/pac07_f05.npz"),
    )
    parser.add_argument("--reuse-driver", action="store_true")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not args.reuse_driver:
        (prepare_reference if args.reference else prepare)(args.folder, args.hour)
    replay(args.folder, args.hour, args.geometry, args.reference)
