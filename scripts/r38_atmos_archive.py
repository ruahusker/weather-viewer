"""Paired FART atmospheric replays for the Pacific radar study.

Use historical station packets at the same lag as the publisher. Historical
runs are cold starts, without ships or prior F01. Chronology is common to
all arms. The last available sounding is at least two hours old. NDBC bins
are right-closed with one hour withheld. No verifying radar is loaded here.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import arctic, plains_v8, records
from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_column as col
from pipeline.plains import pacific_cyclone as cyclone
from pipeline.plains import pacific_obs as po
from pipeline.plains import refl_flow_v4 as flow
from pipeline.plains.archive import ROOT, catalog
from pipeline.plains.observations import hour
from pipeline.plains.pacific_cloud import WEST
from pipeline.plains.train_plains_v7 import _build_na_v2_analyzer
from pipeline.plains.train_plains_v8 import _buoy_coords_38, _load_buoy_range_38

LOG = logging.getLogger(__name__)
RELEASES = ROOT / "releases"
REFL = RELEASES / "fart-refl-flow-v4b"
LEADS = col.LEADS
KEEP = (0, 1, 2, 3, 4, 5)


def sensors(year: int, hours: np.ndarray) -> dict:
    """Exact time selection only. Do not round to a later sensor cycle."""
    result = {}
    for name, tag, stride, n in [
        ("goes_v2", "ir", 12, 6),
        ("goes_flow_v1", "motion", 12, 9),
        ("atms_v2", "mw", 6, 6),
        ("f00_refl_v2", "radar", 6, 2),
    ]:
        path = ROOT / name / f"{name}_{year}_{stride}h.npz"
        out = np.zeros((len(hours), n, 240, 384), np.uint8)
        if year >= 2023 or tag != "mw":
            with np.load(path, allow_pickle=False) as z:
                t = z["hours"]
                idx = np.searchsorted(t, hours)
                ok = (idx < len(t)) & (t[idx.clip(0, len(t) - 1)] == hours)
                out[ok] = z["data"][idx[ok]]
        result[tag] = out
    return result


def reports(obs: np.ndarray, start: int, issue: int) -> np.ndarray:
    """Right-closed mean for each completed hour. No future stations or labels."""
    if issue - start < 27 or issue - start > len(obs):
        raise ValueError("Invalid historical issue")
    rows = []
    for lag in range(1, 27):
        t = (issue - lag) * 3600
        for (station, (lat, lon)), row in zip(
            po.SITES.items(), obs[issue - start - lag], strict=True
        ):
            if station not in po.BLIND and np.isfinite(row).any():
                rows.append((station, "mooring", t, t + 3600, lat, lon, *row))
    return np.asarray(rows, dtype=po.DTYPE)


class Cases:
    def __init__(self, folder: Path, year: int, limit: int = 0, group: str = "atmos"):
        self.folder = folder
        rows = json.loads((folder / "obs" / f"origins-{year}.json").read_text())
        self.stamps = [
            r["stamp"]
            for r in rows
            if not (folder / group / f"{r['stamp']}.npz").exists()
        ]
        if limit:
            self.stamps = self.stamps[:limit]
        if not self.stamps:
            return
        self.hours = np.array(
            [
                hour(datetime.strptime(s, "%Y%m%d%H").replace(tzinfo=UTC))
                for s in self.stamps
            ]
        )
        start = hour(datetime(year, 1, 1, tzinfo=UTC))
        self.first = start
        end = max(self.hours)
        self.hist = records.History.load(start, end)
        self.ar_s, self.ar_b, _ = arctic.history(start, end + 1)
        self.b, _, self.b_first = _load_buoy_range_38(year, year)
        with np.load(folder / "obs" / f"moorings-{year}.npz") as f:
            if int(f["first"]) != start or list(f["stations"]) != list(po.SITES):
                raise ValueError("Mooring archive mismatch")
            self.obs = f["obs"]
        self.sensors = sensors(year, self.hours)

    def init(
        self, i: int, engine, *, earlier: int = 0, observed: dict | None = None
    ) -> tuple:
        issue = int(self.hours[i])
        if earlier:
            if (
                observed is None
                or not 1 <= earlier <= 3
                or int(observed["issue"]) != issue
            ):
                raise ValueError("Unexpected cycling observation packet")
            issue -= earlier
            ir, flow0, radar = [
                observed[k][-earlier] for k in ("ir", "motion", "radar")
            ]
            mw = np.zeros_like(ir)
        else:
            ir, flow0, mw, radar = [
                self.sensors[k][i] for k in ("ir", "motion", "mw", "radar")
            ]
        if not ir.any() or not flow0.any():
            raise ValueError("Satellite issue missing")
        frame = self.hist.inputs(np.array([issue]))
        s = frame.surface[:, :, engine.ids]
        if np.isfinite(s[0, 0, :, 0]).sum() < 250:
            raise ValueError("Missing station analysis")
        offset = issue - self.first
        # Match the public core's missing 2-hour intermediate rain report.
        a = self.ar_s
        ar = (offset - 2) // 12
        j = issue - self.b_first - 1
        if min(ar - 1, j - 6) < 0:
            raise ValueError("Insufficient observation history")
        args = {
            "s0": s[:, 0],
            "sm1": s[:, 1],
            "sm2": np.full_like(s[:, 1], np.nan),
            "sm3": s[:, 2],
            "sm6": s[:, 3],
            "u0": frame.upper[:, 0],
            "um1": frame.upper[:, 1],
            "a0": a[None, offset],
            "a3": a[None, offset - 3],
            "a6": a[None, offset - 6],
            "ar0": self.ar_b[None, ar],
            "ar1": self.ar_b[None, ar - 1],
            "b0": self.b[None, j],
            "bm3": self.b[None, j - 3],
            "bm6": self.b[None, j - 6],
            "goes_u8": ir[None],
            "refl_u8": radar[None],
            "atms_u8": mw[None],
            "device": "cpu",
        }
        state, ctx = plains_v8.build_na_v3_inputs_from_arrays(engine.analyzer, **args)
        return (
            issue,
            state[0].numpy(),
            ctx[0].numpy(),
            reports(self.obs, self.first, issue),
            ir,
            flow0,
            mw,
            radar,
        )


class Engine:
    def __init__(self, root: Path, device: str):
        self.device = device
        self.root = root
        self.core, _ = plains_v8.load_neural_atmos_v3_core(
            RELEASES / "fart-core24-v1/neural_atmos_v3.pt", device
        )
        self.weight = pa.ocean_weights(self.core.grid)
        site = catalog()
        self.ids = records.target_ids(site["surface"])
        am = arctic.load_stations()
        positions = lambda name: np.array(
            [[s["lon"], s["lat"], s["elev_m"]] for s in am[name]], np.float32
        )
        self.analyzer = _build_na_v2_analyzer(
            records.coordinates(site["surface"]),
            records.coordinates(site["balloons"]),
            positions("surface"),
            positions("raob"),
            _buoy_coords_38(),
            self.core.grid,
        )
        self.syn = flow.SynopticReflRolloutV4(widths=(32, 48, 64, 96), latent_ch=16)
        ck = torch.load(
            REFL / "synoptic_v4_best.pt", map_location="cpu", weights_only=True
        )
        self.syn.load_state_dict(ck["model"])
        self.syn = self.syn.to(device).eval()

    @torch.inference_mode()
    def run(
        self,
        issue: int,
        state: np.ndarray,
        context: np.ndarray,
        rows: np.ndarray,
        ir: np.ndarray,
        motion: np.ndarray,
        mw: np.ndarray,
        radar: np.ndarray,
        marine: tuple | None = None,
        *,
        training_only: bool = False,
        for_fixed_decoder: bool = False,
        prior: Path | None = None,
        station: torch.nn.Module | None = None,
        objective: bool = False,
    ) -> dict:
        start = state
        if prior is not None:
            start, used = pa.cycle(state, self.weight, issue, prior)
            if not used:
                raise ValueError("Missing prior for cycled trial")
        first = pa.flow_nudge(start, motion, self.weight)
        first, summary = pa.surface_update(
            first, rows, self.core.grid, self.weight, issue * 3600
        )
        if summary["moored"] < 3:
            raise ValueError("Too few marine observations")
        features, anchor = cyclone.realtime_inputs(issue, rows, motion, ir, mw)
        pred, deep = cyclone.infer(
            self.root / "obs" / "cyclone-low.pt", features, anchor
        )
        if station is not None:
            from pipeline.plains.pacific_mooring import at_issue

            # Hold the original confidence and spatial response fixed in this test.
            pred = at_issue(station, issue, rows, motion, ir, mw)[None]
        x = torch.from_numpy(np.stack([state, first])).to(self.device)
        ctx = torch.from_numpy(context[None]).to(self.device)
        ticks = torch.tensor([issue], device=self.device)
        out, aux = self.core(
            x,
            ctx.expand(2, -1, -1, -1),
            ticks.expand(2),
            LEADS,
            short_1h_until=18,
            return_aux=True,
        )
        if objective:
            if station is None or marine is None:
                raise ValueError("Objective analysis requires a graph and marine prior")
            constrained = out[1:2]
        else:
            fixed = cyclone.constrain_forecast(
                self.core.grid, out[1].cpu().numpy(), self.weight, pred[0], deep[0]
            )
            constrained = torch.from_numpy(fixed[None]).to(self.device)
        if marine is not None:
            boundary, raw = marine
            constrained = boundary.apply(raw, issue, out[:1], constrained)
            if objective:
                from pipeline.plains.pacific_mooring import objective_boundary

                constrained = objective_boundary(
                    self.core.grid, self.weight, constrained, pred[0]
                )
        coupled = col.integrate(
            self.core, out[1:2], constrained, ctx, ticks, self.weight
        )
        states = torch.cat([out[:1], constrained, coupled.state], 0)
        wet = torch.cat([aux["wet_logit"], coupled.wet], 0)
        sat = torch.cat([aux["sat700_logit"], coupled.sat], 0)
        drivers = flow.extract_synoptic_refl_driver(
            self.core, states, ctx.expand(3, -1, -1, -1), wet, sat
        )
        if marine is not None and not for_fixed_decoder:
            return {
                "issue": issue,
                "driver": drivers[2][(..., *WEST)].half().cpu().numpy(),
                "state": coupled.state[0][(..., *WEST)].half().cpu().numpy(),
            }
        if training_only:
            # The supplementary 2021–24 storms never need either comparator.
            # Keep only the initialized solution used to build the new inputs.
            return {
                "issue": issue,
                "driver": drivers[2][(..., *WEST)].half().cpu().numpy(),
                "state": coupled.state[0][(..., *WEST)].half().cpu().numpy(),
                "ir": ir[(..., *WEST)],
                "motion": motion[(..., *WEST)],
                "mw": mw[(..., *WEST)],
                "version": col.VERSION,
            }
        r0 = (
            np.where(
                radar[0] > 0, 5 + (radar[0].astype(np.float32) - 1) * (70 / 254), 0
            )
            / 65
        )
        valid = (radar[1] > 0).astype(np.float32)
        flowctx = flow.decode_goes_flow_ctx(
            motion[None], bsz=1, ny=240, nx=384, device="cpu"
        ).to(self.device)
        # For the coupling ablation, preserve the exact inference batch size
        # and the r36c arm. Change only r37's source of atmospheric drivers.
        pair = drivers[[0, 2]] if for_fixed_decoder else drivers[:2]
        syn = self.syn(
            torch.from_numpy(r0[None, None]).to(self.device).expand(2, -1, -1, -1),
            torch.from_numpy(valid[None, None]).to(self.device).expand(2, -1, -1, -1),
            pair[:, ::3].half().float(),
            flowctx.expand(2, -1, -1, -1),
            ticks.expand(2),
            knot_leads=LEADS[::3],
        )

        def clip(a: torch.Tensor) -> np.ndarray:
            return a[(..., *WEST)].half().cpu().numpy()

        if for_fixed_decoder:
            return {
                "issue": issue,
                "driver": clip(pair[1]),
                "syn": clip(
                    torch.cat([syn[k] for k in ("r_syn", "p20_logit", "p35_logit")], 2)[
                        1
                    ]
                ),
            }

        info = {
            "issue": issue,
            "version": col.VERSION,
            "moored": summary["moored"],
            "driver": clip(drivers),
            "surface": clip(states[:2, :, KEEP]),
            "state": clip(coupled.state[0]),
            "syn": clip(
                torch.cat([syn[k] for k in ("r_syn", "p20_logit", "p35_logit")], 2)
            ),
            "ir": ir[(..., *WEST)],
            "motion": motion[(..., *WEST)],
            "mw": mw[(..., *WEST)],
        }
        if not all(
            np.isfinite(info[k]).all() for k in ("driver", "surface", "state", "syn")
        ):
            raise FloatingPointError("Invalid atmospheric trajectory")
        return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--training-only", action="store_true")
    args = p.parse_args()
    if args.training_only and not set(args.years) <= set(range(2021, 2025)):
        p.error("Only training seasons can be compacted")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    folder = args.root / "atmos"
    folder.mkdir(exist_ok=True)
    t0 = time.monotonic()
    engine = Engine(args.root, args.device)
    for y in args.years:
        cases = Cases(args.root, y, args.limit)
        LOG.info("year %d launches %d", y, len(cases.stamps))
        for i, stamp in enumerate(cases.stamps):
            try:
                data = cases.init(i, engine)
                sample = engine.run(*data, training_only=args.training_only)
            except ValueError as exc:
                if str(exc) in (
                    "Satellite issue missing",
                    "Missing station analysis",
                    "Too few marine observations",
                ):
                    LOG.warning("%s %s", stamp, exc)
                    continue
                raise
            dest = folder / f"{stamp}.npz"
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, **sample)
            tmp.replace(dest)
            if i < 3 or i % 10 == 0:
                LOG.info(
                    "year %d %d %s %d bytes %0.1fs",
                    y,
                    i + 1,
                    stamp,
                    dest.stat().st_size,
                    time.monotonic() - t0,
                )
        del cases


if __name__ == "__main__":
    main()
