"""Rebuild matched r36c and r37 3 km Pacific control input fields for scoring only.

Historical cold starts. Reuse the two releases' shared FART ensemble and
station/air/QPF networks. Omit unavailable day-specific feedback, soil and
live sensor corrections. Run in a private archive with HTTP disabled.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains import (
    arctic,
    atlantic_buoys,
    atms_v2_live,
    buoys,
    conditions,
    f00_refl_v2_live,
    forecast,
    goes_v2_live,
    release,
)
from pipeline.plains import extended_grid as eg
from pipeline.plains.archive import catalog
from pipeline.plains.domain import station_pixel
from pipeline.plains.interpolation import Analysis
from scripts.r38_atmos_archive import RELEASES, Cases
from scripts.r38_windows import CENTERS, SIZE, indices

LOG = logging.getLogger(__name__)
VERSION = "r38-ref-1"


def args(kind: str) -> tuple:
    folder = RELEASES / f"fart-{kind}"
    return (
        folder,
        json.loads((folder / "manifest.json").read_text()),
        json.loads((folder / "verification.json").read_text()),
    )


def align(cases: Cases, idx: int) -> tuple:
    """Adapt archived, already time-filtered sensor arrays to the live interfaces."""
    h = int(cases.hours[idx])
    i = h - cases.b_first
    raw = cases.b[i - buoys.SPAN : i, :20].copy()
    atl = cases.b[i - atlantic_buoys.SPAN : i, 20:].copy()
    a = h - cases.first
    b = (a - 2) // 12
    if a + 1 < arctic.SPAN:
        # The first 00Z systematic launch needs two surface hours from December.
        ar, _, _ = arctic.history(h - arctic.SPAN + 1, h + 1)
    else:
        ar = cases.ar_s[a - arctic.SPAN + 1 : a + 1]
    snd = cases.ar_b[b - np.arange(3)]
    info = {"live": True}
    sensors = cases.sensors
    if len(raw) != buoys.SPAN or len(ar) != arctic.SPAN or b < 2:
        raise ValueError("Missing observation history")
    return raw, [
        patch.object(buoys, "recent", return_value=(raw, [])),
        patch.object(atlantic_buoys, "recent", return_value=(atl, [])),
        patch.object(arctic, "recent", return_value=(ar, snd, {})),
        patch.object(
            goes_v2_live, "fetch_live_goes_u8", return_value=sensors["ir"][idx]
        ),
        patch.object(
            atms_v2_live, "fetch_live_atms_u8", return_value=(sensors["mw"][idx], info)
        ),
        patch.object(
            f00_refl_v2_live,
            "fetch_live_f00_refl_u8",
            return_value=(sensors["radar"][idx], info),
        ),
    ]


class Control:
    def __init__(self) -> None:
        from pipeline.plains.records import target_ids

        self.release = release.Release.load(RELEASES / "fart-conus-v2a")
        self.core = conditions.CoreEnsembleCompanion(*args("core24-v1"))
        self.air = conditions.AirEnsembleCompanion(*args("air-v3"))
        sites = catalog()["surface"]
        loc = np.array(
            [
                station_pixel(sites[i]["lat"], sites[i]["lon"])
                for i in target_ids(sites, in_state=True)
            ]
        )
        rows, cols = indices()
        idx = (np.r_[loc[:, 0], rows.ravel()], np.r_[loc[:, 1], cols.ravel()])
        self.local = np.arange(len(loc))
        self.n = len(loc)
        self.analysis = Analysis(
            self.release.forecaster.ids,
            rows=idx,
            softness=self.release.manifest["softness"],
        )
        points = self.analysis.layout.points
        self.old = conditions.MarineV1Companion(*args("marine-v1"), idx)
        self.new = conditions.MarineV1Companion(
            *args("marine-v1"), idx, pacific_shadow=True
        )
        old = np.zeros_like(eg.mask())
        old[eg.INNER] = True
        self.added = old[idx] | (points[:, 0] >= -120)
        self.terrain = conditions.TerrainPhysicsV2bCompanion(
            *args("terrain-v2b"), points, self.release.forecaster.ids
        )
        # Mirrors the precipitation and surface paths. Skip snow, gust and
        # phase products which cannot affect these input channels.
        stripped = dataclasses.replace(
            self.release, phase=None, gusts=None, snow=None, ground=None
        )
        self.cond = conditions.Conditions(
            stripped,
            points,
            self.local,
            self.analysis.elev,
            qpf=conditions.QPFNA3FastCompanion(*args("qpf-na3-v2")),
            residual=conditions.SurfaceResponseFastCompanion(*args("response-fast-v1")),
        )

    @torch.inference_mode()
    def render(self, cases: Cases, i: int) -> dict:
        from contextlib import ExitStack

        h0 = int(cases.hours[i])
        station = cases.hist.inputs(np.array([h0]))
        if np.isfinite(station.surface[0, 0, :, 0]).sum() < 250:
            raise ValueError("Missing issue")
        base, anchors = self.release.forecaster.predict(station)
        raw, inputs = align(cases, i)
        t0 = time.monotonic()
        with ExitStack() as stack:
            for sensor in inputs:
                stack.enter_context(sensor)
            base, anchors, info = self.core.blend(
                station, base, anchors, h0, refresh=True
            )
        LOG.info("ensemble %s members, %.2fs", info["members"], time.monotonic() - t0)
        if getattr(self.core, "last_na3_phys", None) is None:
            raise ValueError("Missing atmospheric fields")
        profiles = forecast.interpolate_profiles(station, anchors)[0]
        air = forecast.interpolate_profiles(
            station, self.air.predict(station, anchors, self.release.air)
        )[0]
        cond = self.cond
        cond.start(h0, station.surface[0], None)
        cond.set_na3_physics(
            self.core.last_na3_phys, self.core.na3_grid, self.core.last_na3_knot_leads
        )
        self.old.prepare(raw, h0)
        self.new.prepare(raw, h0)
        a = self.analysis
        maps = []
        for h in range(19):
            vals = a.surface(
                base[0, h : h + 1], np.array([h0 + h]), self.release.terrain
            )[0]
            fields = self.release.calibration.apply(
                forecast.constrain(vals), h, h0 + h, a.layout
            )
            if h:
                fields = self.terrain.apply(fields, h0 + h)
            upper = (a.aloft @ profiles[h].reshape(len(profiles[h]), -1)).reshape(
                -1, 8, 5
            )
            env, _ = cond.apply(h, fields, upper)
            old = self.old.apply(env.copy(), h)
            new = self.new.apply(old.copy(), h)
            new[~self.added] = old[~self.added]
            # Expected hourly precipitation is an input only to r36c/r37.
            qpf = cond.qpf_rate if h else np.zeros(len(old), np.float32)
            if qpf is None:
                raise ValueError("No historical QPF")
            upper_wind = a.aloft @ air[h, :, 2, 2:4]
            data = np.column_stack(
                [old[:, [0, 1, 2, 3, 6, 10, 13]], qpf, upper_wind, new[:, [2, 3, 6]]]
            )
            out = (
                data[self.n :]
                .reshape(len(CENTERS), SIZE, SIZE, -1)
                .transpose(0, 3, 1, 2)
            )
            if not np.isfinite(out).all():
                raise ValueError("Invalid historical forcing")
            maps.append(out.astype(np.float16))
        return {
            "version": VERSION,
            "issue": h0,
            "sites": list(CENTERS),
            "maps": np.stack(maps),
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", nargs="+", type=int, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    options = p.parse_args()
    torch.set_num_threads(options.threads)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dest = options.root / "reference"
    dest.mkdir(exist_ok=True)
    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError("Offline replay"),
    ) as http:
        engine = Control()
        for y in options.years:
            cases = Cases(options.root, y, options.limit, "reference")
            for i, stamp in enumerate(cases.stamps):
                t = time.monotonic()
                try:
                    maps = engine.render(cases, i)
                except ValueError as exc:
                    if str(exc) == "Missing issue":
                        LOG.warning("Missing stations at %s", stamp)
                        continue
                    raise
                if http.called:
                    raise AssertionError("Unexpected network call")
                file = dest / f"{stamp}.npz"
                tmp = file.with_suffix(".tmp.npz")
                np.savez(tmp, **maps)
                tmp.replace(file)
                LOG.info(
                    "controls %s %d/%d %.2fs",
                    stamp,
                    i + 1,
                    len(cases.stamps),
                    time.monotonic() - t,
                )
            del cases


if __name__ == "__main__":
    main()
