"""Matched Pacific replay using several consecutive hourly analysis updates.

Only the pressure and wind state goes into the next observation window.
All files written by the state-update code are private temporary priors.
Missing sequences disqualify that launch from the paired cycling diagnostic.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pipeline.plains import buoys
from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_imagery as geo
from pipeline.plains.pacific_boundary import Boundary
from scripts.r38_atmos_archive import Cases, Engine
from scripts.r38_cycle_archive import PRIOR
from scripts.r38_fixed import write
from scripts.r38_reference import args

LOG = logging.getLogger(__name__)


def check(data: dict, issue: int) -> None:
    times = data["clocks"]
    keys = data["keys"]
    cutoff = (issue - np.arange(PRIOR + 1, 0, -1))[:, None] * 3600
    if (
        int(data["issue"]) != issue
        or times.shape != (PRIOR + 1, 6, 2)
        or keys.shape != times.shape[:2]
    ):
        raise ValueError("Missing prior measurements")
    actual = np.array(
        [[tuple(t.timestamp() for t in geo.times(k)) for k in row] for row in keys]
    )
    if not np.array_equal(actual, times) or not np.all(
        (times[..., 0] >= cutoff - 720)
        & (times[..., 0] <= times[..., 1])
        & (times[..., 1] <= cutoff)
    ):
        raise ValueError("Wrong prior satellite clock")
    for name, n in (("ir", 6), ("motion", 9), ("radar", 2)):
        if data[name].shape != (PRIOR, n, 240, 384) or data[name].dtype != np.uint8:
            raise ValueError("Wrong prior observation layout")


@torch.inference_mode()
def assimilate(model: Engine, folder: Path, data: tuple, *, used: bool) -> None:
    """Exactly one observed analysis and one atmospheric integration hour."""
    issue, state, ctx, reports, _, motion, _, _ = data
    start, ok = pa.cycle(state, model.weight, issue, folder)
    if used != ok:
        raise ValueError("Prior continuity failed")
    nudged = pa.flow_nudge(start, motion, model.weight)
    first, meta = pa.surface_update(
        nudged, reports, model.core.grid, model.weight, issue * 3600
    )
    if meta["moored"] < 3:
        raise ValueError("Missing moorings")
    out = model.core(
        torch.from_numpy(first[None]).to(model.device),
        torch.from_numpy(ctx[None]).to(model.device),
        torch.tensor([issue], device=model.device),
        (0, 1),
        short_1h_until=18,
    )
    pa.save_cycle(folder, issue, out[0, 1].cpu().numpy())


def forecast(
    cases: Cases, i: int, model: Engine, loops: int, coast: Boundary | None
) -> dict:
    stamp = cases.stamps[i]
    with np.load(cases.folder / "sequence" / f"{stamp}.npz") as packet:
        observed = {k: packet[k] for k in packet.files}
    original = cases.init(i, model)
    issue = original[0]
    check(observed, issue)
    j = issue - cases.b_first
    raw = cases.b[j - buoys.SPAN : j, :20].copy()
    with TemporaryDirectory(dir=cases.folder, prefix="cycle-") as tmp:
        for lag in range(loops, 0, -1):
            args0 = cases.init(i, model, earlier=lag, observed=observed)
            assimilate(model, Path(tmp), args0, used=lag < loops)
        return model.run(
            *original,
            prior=Path(tmp),
            marine=(coast, raw) if coast else None,
            for_fixed_decoder=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, choices=(2025, 2026), default=2025)
    p.add_argument("--device", default="mps")
    p.add_argument("--marine", action="store_true")
    p.add_argument("--loops", type=int, default=PRIOR, choices=range(1, PRIOR + 1))
    p.add_argument("--limit", type=int, default=0)
    opt = p.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    name = ("moored" if opt.marine else "stepped") + f"-cycle{opt.loops}"
    cases = Cases(opt.root, opt.year, group=name)
    model = Engine(opt.root, opt.device)
    coast = Boundary(model.core.grid, args("marine-v1")) if opt.marine else None
    dest = opt.root / name
    dest.mkdir(exist_ok=True)
    n = 0
    t = time.monotonic()
    for i, stamp in enumerate(cases.stamps):
        if not (opt.root / "sequence" / f"{stamp}.npz").is_file():
            continue
        data = forecast(cases, i, model, opt.loops, coast)
        write(dest / f"{stamp}.npz", **data)
        n += 1
        if n == 1 or n % 10 == 0:
            LOG.info("%s %d %.1fs", stamp, n, time.monotonic() - t)
        if opt.limit and n >= opt.limit:
            break
    LOG.info("Completed %d in %.1fs", n, time.monotonic() - t)


if __name__ == "__main__":
    main()
