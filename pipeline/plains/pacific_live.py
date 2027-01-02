"""r37 Pacific F00–18 update. Keep the national r36c calculation as the control.

The pressure and surface wind increments also go to the public maps. The
steering, radar advection and rain-rate adjustment are local to the Pacific
decoder. The control advances every hour, including while r37 is active.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import maximum_filter

from . import arctic, atlantic_buoys, buoys, f00_refl_v2_live, pacific_atms, pacific_obs
from . import extended_grid as eg
from . import pacific_analysis as pa
from . import pacific_cyclone as cyclone
from . import pacific_refl as pac
from . import refl_flow_v4 as flow
from .observations import instant

LOG = logging.getLogger(__name__)
WEIGHT_SHA = "c36d9dcafd53579796a3774e03c0539e84d04525c87929c6e4e530eb6de1a22b"
LEADS = tuple(range(19))
MS_TO_MPH = 2.23693629
MS_TO_KT = 1.94384


def checked_checkpoint(path: Path) -> Path:
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT_SHA:
        raise ValueError("Unexpected r37 storm network")
    return path


def _reports(root: Path, issue: int) -> np.ndarray:
    cache = root / "maritime"
    rows = pacific_obs.maritime(cache, instant(issue), hours=30, budget_s=45.0)
    # This directory is dedicated to dated MADIS files. Retain two days.
    for path in cache.glob("????????_??00.gz"):
        if path.name < instant(issue - 48).strftime("%Y%m%d_%H00.gz"):
            path.unlink(missing_ok=True)
    return rows


class PacificCycle:
    """Collect once for the issue. Share the same reports between specialists."""

    regional = None
    trial = None
    replay: Path | None = None

    def save_inputs(self, name: str, **fields: np.ndarray) -> None:
        """Optional private record of one explicit issue. Never impede a forecast."""
        if self.replay is None:
            return
        try:
            if name == "initial":
                # Do not mix a retry with the previous attempt's weather.
                self.replay.mkdir(parents=True, exist_ok=False, mode=0o700)
            temp = self.replay / f"{name}.partial.npz"
            np.savez(temp, issue=self.issue, **fields)
            temp.replace(self.replay / f"{name}.npz")
        except Exception:
            LOG.exception("Skipping private replay record for issue %s", self.issue)
            self.replay = None

    def __init__(self, pool: ThreadPoolExecutor, root: Path, issue: int) -> None:
        self.issue, self.root = issue, root
        self.checkpoint = checked_checkpoint(Path(__file__).with_name("cyclone-low.pt"))
        self.arctic = pool.submit(arctic.recent, issue)
        self.buoys = pool.submit(buoys.recent, issue)
        self.atlantic = pool.submit(atlantic_buoys.recent, issue)
        self.reports = pool.submit(_reports, root, issue)
        self.microwave = pool.submit(
            pacific_atms.fetch_live_atms_u8,
            instant(issue),
            cache_dir=root / "atms",
            timeout_s=30.0,
        )
        self.radar = pool.submit(
            f00_refl_v2_live.fetch_live_f00_refl_u8, instant(issue), timeout_s=10.0
        )
        self.meta = {"version": "r37", "first": 0, "last": 18, "state": "pending"}
        self.inputs = None
        pin = os.getenv("WX_PLAINS_PACIFIC_R38")
        if pin:
            try:
                from .pacific_regional import Trial

                self.trial = Trial(pool, issue, Path(__file__).with_name("r38"), pin)
                self.meta["reflectivity"] = self.trial.info
            except Exception:
                LOG.exception("Pacific r38 setup failed. Retaining r37")
                self.meta["reflectivity"] = {"state": "fallback"}

    def fallback(self) -> None:
        """Preserve the active r37 engine if the optional preparation fails."""
        self.meta["reflectivity"]["state"] = "fallback"
        self.trial = None
        LOG.exception("Pacific r38 preparation failed. Retaining r37")

    def capture(self, core, variables: dict, control: torch.Tensor) -> None:
        """Use the original national ATMS path as control. Replace it only in r37."""
        from .plains_v8 import build_na_v3_inputs_from_arrays

        data = variables.copy()
        packet, info = self.microwave.result()
        if packet is not None:
            data["atms_u8"] = packet[None]
        self.meta["microwave"] = {
            k: info[k]
            for k in ("live", "granules", "cov_pct", "timed_out")
            if k in info
        }
        state, ctx = build_na_v3_inputs_from_arrays(core.na3_analyzer, **data)
        if state.shape != (1, 27, 240, 384):
            raise ValueError("Expected one national analysis")

        def sensor(key: str) -> np.ndarray:
            return (
                data[key][0]
                if data[key] is not None
                else np.zeros((6, 240, 384), np.uint8)
            )

        self.inputs = (
            core.na3_core,
            state[0].detach().numpy(),
            ctx[0].detach().numpy(),
            control[0, :19, [*pa.SURFACE, flow._IDX_U700, flow._IDX_V700]]
            .detach()
            .numpy(),
            sensor("goes_u8"),
            sensor("atms_u8"),
        )

    @torch.inference_mode()
    def initialize(
        self, parent, radar: np.ndarray | None, motion: np.ndarray | None
    ) -> None:
        if self.inputs is None:
            raise ValueError("No r37 analysis available")
        core, state, context, control, ir, microwave = self.inputs
        self.inputs = None
        reports = self.reports.result()
        if motion is None:
            motion = np.zeros((9, 240, 384), np.uint8)
        issue, grid = self.issue, core.grid
        weight = pa.ocean_weights(grid)
        first, used = pa.cycle(state, weight, issue, self.root / "cycle")
        first = pa.flow_nudge(first, motion, weight)
        first, info = pa.surface_update(first, reports, grid, weight, issue * 3600)
        self.meta.update(info, previous_f01=used)
        x, anchor = cyclone.realtime_inputs(issue, reports, motion, ir, microwave)
        active = int(np.isfinite(anchor[..., 0]).sum())
        if active < 3 or info["moored"] < 3:
            raise ValueError("Insufficient recent Pacific observations")
        prediction, deepening = cyclone.infer(self.checkpoint, x, anchor)
        ctx = torch.from_numpy(context[None])
        outer, aux = core(
            torch.from_numpy(first[None]),
            ctx,
            torch.tensor([issue]),
            LEADS,
            short_1h_until=18,
            return_aux=True,
        )
        updated = cyclone.constrain_forecast(
            grid, outer[0].numpy(), weight, prediction[0], deepening[0]
        )
        if not np.isfinite(updated).all():
            raise ValueError("Invalid Pacific atmosphere")
        drivers = (
            flow.extract_synoptic_refl_driver(
                core,
                torch.from_numpy(updated[None]),
                ctx,
                aux["wet_logit"],
                aux["sat700_logit"],
            )[0]
            .numpy()
            .astype(np.float16)
        )
        delta = updated[:, [*pa.SURFACE, flow._IDX_U700, flow._IDX_V700]] - control
        self.install(parent, grid, drivers, delta, radar, motion)
        stamp = instant(issue).strftime("%Y%m%d%H")
        if os.getenv("WX_PLAINS_PACIFIC_REPLAY_ISSUE") == stamp:
            self.replay = self.root / "rehearsal" / stamp
            self.save_inputs(
                "initial",
                first=first,
                context=context,
                control=control[:, :3],
                ir=ir,
                motion=motion,
                mw=microwave,
                prediction=prediction,
                deepening=deepening,
                iy=self.iy,
                ix=self.ix,
                water=self.w,
            )
        if self.trial is not None:
            try:
                self.trial.prepare(
                    core,
                    ctx,
                    outer,
                    updated,
                    control,
                    weight,
                    ir,
                    motion,
                    microwave,
                    reports,
                    deepening,
                )
            except Exception:  # noqa: BLE001 - keep r37 on any unready trial
                self.fallback()
        pa.save_cycle(self.root / "cycle", issue, outer[0, 1].numpy())
        self.meta.update(state="active", anchors=active, ocean_cells=len(self.cells))
        LOG.info("Pacific r37 initialized %s", self.meta)

    def install(
        self,
        parent,
        grid,
        drivers: np.ndarray,
        delta: np.ndarray,
        radar: np.ndarray | None,
        motion: np.ndarray | None,
    ) -> None:
        """Share frozen weights only. Use separate atmospheric, noise and echo state."""
        if not np.isfinite(drivers).all() or not np.isfinite(delta).all():
            raise ValueError("Invalid r37 drivers")
        engine = copy.copy(parent)
        engine.noise = flow.AdvectedNoise(
            seed=self.issue, height=engine.height, width=engine.width
        )
        engine.stats = {}
        engine._f00_adv_dbz = None
        engine.run_synoptic_from_driver(
            drivers[::3], radar, motion, self.issue, grid, knot_leads=LEADS[::3]
        )
        ocean = pac.ocean_grid()
        self.cells = np.flatnonzero(ocean[engine.my, engine.mx] > 0)
        self.iy, self.ix = engine.my[self.cells], engine.mx[self.cells]
        self.w = ocean[self.iy, self.ix]
        # Preserve the national tile origin, overlap and halo, plus space to despeckle.
        self.width = min(engine.width, ((int(self.ix.max()) + 95) // 96) * 96 + 128)
        self.ocean = ocean[:, : self.width].copy()
        self.region = maximum_filter(self.ocean > 0, size=27)
        lon, lat = eg.grid()
        # V4 wraps its noise halo. Cropping the far side of that field would
        # change the *western* edge even with identical seeds and winds.
        window = engine.mask & (lon > -141) & (lon < -115) & (lat > 27) & (lat < 51)
        east = int(np.nonzero(window)[1].max())
        self.noise_width = min(engine.width, ((east + 128 + 95) // 96) * 96 + 128)
        self.xy = pa.points(grid, lat[self.iy, self.ix], lon[self.iy, self.ix])
        old = np.zeros_like(engine.mask)
        old[eg.INNER] = True
        self.added = old[self.iy, self.ix] | (lon[self.iy, self.ix] >= -120)
        self.engine = engine
        self.engine._syn_mx = engine._syn_mx[:, : self.width]
        self.engine._syn_my = engine._syn_my[:, : self.width]
        self.drivers, self.delta = drivers[:, :14], delta
        self.marine = None
        self.previous = None

    def extend_marine(self, config, raw: np.ndarray) -> None:
        from .conditions import MarineV1Companion

        self.marine = MarineV1Companion(
            *config, (self.iy[self.added], self.ix[self.added]), pacific_shadow=True
        )
        self.marine.prepare(raw, self.issue)
        self.save_inputs("marine", raw=raw)
        if self.trial is not None:
            try:
                self.regional = self.trial.compute(config, raw, self.iy, self.ix)
                self.trial = None
            except Exception:  # noqa: BLE001 - keep r37 on any unready trial
                self.fallback()

    def surface(self, h: int, weather: np.ndarray) -> None:
        """Apply once, only over Pacific water. Keep the original decoder input."""
        if h == 0 and self.trial is not None:
            # Marine forecasts can be unavailable independently of GOES.
            self.meta["reflectivity"]["state"] = "no_marine"
            self.trial = None
        original = weather[self.cells, :7].copy()
        data = original.copy()
        if self.marine is not None:
            data[self.added] = self.marine.apply(data[self.added], h)
        change = pa.sample(self.delta[h], self.xy) * self.w[:, None]
        data[:, 6] += change[:, 0]
        data[:, 2:4] += change[:, 1:3] * MS_TO_MPH
        if not np.isfinite(data).all():
            raise ValueError("Invalid r37 surface")
        self.previous = (self.iy, self.ix, original[:, [2, 3, 6]])
        self.steering = change[:, 3:5] * MS_TO_KT
        weather[self.cells, 6] = data[:, 6]
        weather[self.cells, 2:4] = data[:, 2:4]

    def echo(
        self,
        h: int,
        weather: np.ndarray,
        upper: np.ndarray,
        rate: np.ndarray | None,
        base: np.ndarray,
    ) -> np.ndarray:
        """Merge offshore only. Select one complete series for the entire issue."""
        if self.regional is not None:
            result = self.regional.merge(self.issue, h, base, self.cells, self.w)
            self.meta["through"] = h
            if h in (1, 4, 12, 18):
                LOG.info(
                    "Pacific r38 F%02d applied, %d cells at 20 dBZ",
                    h,
                    int((result[self.cells] >= 20).sum()),
                )
            return result
        engine = self.engine
        if engine._f00_adv_dbz is None:
            raise ValueError("No Pacific F00 radar")
        width = self.width

        def scatter(
            vals: np.ndarray, fill: float = 0.0, full: bool = False
        ) -> np.ndarray:
            arr = np.full(engine.mask.shape, fill, np.float32)
            arr[engine.my, engine.mx] = np.nan_to_num(vals, nan=fill)
            return arr if full else arr[:, :width]

        u = scatter(upper[:, engine.i700, 2], 10.0, True)
        v = scatter(upper[:, engine.i700, 3], 0.0, True)
        u[self.iy, self.ix] += self.steering[:, 0]
        v[self.iy, self.ix] += self.steering[:, 1]
        u = np.clip(u * 1.852 / 3.0, -12.0, 12.0)
        v = np.clip(v * (-1.852 / 3.0), -12.0, 12.0)
        engine._f00_adv_dbz = flow.advect_f00_radar(engine._f00_adv_dbz, u, v)
        noise = engine.noise.step(u, v, rho=engine.rho)[:, : self.noise_width]
        physics = {
            key: cv2.remap(
                self.drivers[h, i].astype(np.float32),
                engine._na2_mx[:, :width],
                engine._na2_my[:, :width],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for i, key in enumerate(flow.ATMOS_PHYS_KEYS)
        }
        if rate is None:
            rate = weather[:, 10] * weather[:, 11]
        detail = flow.build_cond_channels_v2(
            engine._f00_adv_dbz[:, :width],
            h,
            scatter(weather[:, 10]),
            scatter(rate),
            scatter(weather[:, 13]),
            scatter(weather[:, 0], 55.0),
            scatter(weather[:, 1], 45.0),
            scatter(weather[:, 2]),
            scatter(weather[:, 3]),
            scatter(weather[:, 6] + 1000.0, 1013.25),
            physics,
        )
        cond = pac.condition(
            np.concatenate([detail, engine._interp_syn_4(h)]), self.ocean, h
        )
        dt = instant(self.issue + h)
        scalar = flow.make_scalar_cond_v2(
            h, float(dt.hour), float(dt.timetuple().tm_yday)
        )
        dbz, tile_stats = flow.run_conus_tiles_v4(
            engine.model,
            cond,
            scalar,
            noise,
            tile=engine.tile,
            halo=engine.halo,
            stride=engine.stride,
            batch_size=engine.batch_size,
            noise_scale=engine.noise_scale,
            region=self.region,
        )
        clean = flow.despeckle_output_dbz(dbz, min_area=12, keep_peak_dbz=22.0)
        prediction = clean[self.iy, self.ix]
        if not np.isfinite(prediction).all():
            raise ValueError("Invalid r37 reflectivity")
        merged = pac.combine(base[self.cells], prediction, self.w)
        if self.replay is not None:
            self.save_inputs(f"f{h:02}", national=base[self.cells], regional=merged)
        base[self.cells] = np.round(merged, 2)
        self.meta["through"] = h
        if h in (1, 4, 12, 18):
            LOG.info(
                "Pacific r37 F%02d applied %d tiles, %d ocean cells at 20 dBZ",
                h,
                tile_stats.active_tiles,
                int((merged >= 20).sum()),
            )
        return base
