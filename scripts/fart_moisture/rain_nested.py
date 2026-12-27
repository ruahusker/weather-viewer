"""Reconstruct six-hour and heavy 24-hour probability bounds for gauge windows.

Use the saved FART-only precipitation calendar and verify the hourly
probability against the previous replay. This calculation does not load
gauge amounts or select among models.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import daily, precip
from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.products import union_probability
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import BASE, Frozen, Inputs, sha
from scripts.fart_moisture.points import SiteGrid
from scripts.fart_moisture.rain_calendar import LEADS

LOG = logging.getLogger(__name__)
COLUMNS = ("six_max", "half_inch", "peak_hourly")


def six_hours(wet: np.ndarray, guidance: np.ndarray) -> np.ndarray:
    """Every complete six-hour subset of the trailing 24 hours."""
    if (
        wet.shape != guidance.shape
        or wet.shape[0] != 24
        or wet.ndim != 2
        or not np.isfinite(wet + guidance).all()
        or wet.min() < 0
        or wet.max() > 1
    ):
        raise ValueError("Require complete probabilities")
    table = np.lib.stride_tricks.sliding_window_view(wet, 6, axis=0)
    return union_probability(guidance[5:], table, axis=-1)


def fields(
    patch: SiteGrid,
    model: daily.Daily,
    base: np.ndarray,
    now: int,
    end: int,
    surface: np.ndarray,
    anchors: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    n = patch.n
    if (
        end not in LEADS
        or len(surface) != 24
        or len(anchors) != 24
        or reference.shape != (n, 24)
    ):
        raise ValueError("Missing full interval")
    w = patch.release
    obs = patch.env.initial(base)
    wet = np.empty((24, n), "f")
    six = np.empty_like(wet)
    xday = []
    for i, h in enumerate(range(end - 23, end + 1)):
        valid = now + h
        core = patch.core(surface[i], h, valid)
        upper = patch.profile(anchors[i])
        x = patch.env.features(
            np.array([valid]), np.array([h]), core[None], upper[None], obs
        )[0]
        local = core[:n]
        forecast = w.response.apply(h, local, x)
        adjusted, _ = w.rain.update(
            h, forecast, w.rain.predict(x, local[:, precip.PRIOR])
        )
        wet[i] = adjusted[:, 10]
        six[i] = adjusted[:, 17]
        xday.append(daily.hourly(local, upper[:n], patch.patch.elev[:n]))
    np.testing.assert_allclose(wet.T, reference, atol=2e-5, rtol=1e-5)
    group = six_hours(wet, six)
    daily_map = model.predict(daily.summarize(np.stack(xday), end))
    heavy = daily_map[:, model.info["products"]["liquid_ge05"]]
    out = np.stack([group.max(0), heavy, wet.max(0)], -1)
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise ValueError("Invalid event chance")
    return out


def forecast(root: Path, device: str, batch: int = 4, limit: int = 0) -> None:
    plan = root / "selection.json"
    roster = json.loads(plan.read_bytes())
    if (
        tuple(roster["end_leads"]) != LEADS
        or batch != 4
        or limit < 0
        or roster["year"] not in (2025, 2026)
    ):
        raise ValueError("Unknown replay calendar")
    code = sha(Path(__file__))
    calendar = sha(plan)
    folder = root / "nesting"
    folder.mkdir(exist_ok=True)
    days = roster["days"]
    if limit:
        days = days[:limit]
    t = time.monotonic()
    engine = Frozen(device)
    w = Weights()
    model = daily.Daily.load(BASE / "daily.pt")
    data = Inputs(
        min(d["valid"] for d in days) - max(LEADS),
        max(d["valid"] for d in days) - min(LEADS),
    )
    # Preserve the original batch boundaries even when resuming a job.
    for i in range(0, len(days), batch):
        if shutil.disk_usage(folder).free < 16 * 2**30:
            raise OSError("Reserve 16 GiB")
        chunk = days[i : i + batch]
        todo = []
        ref = []
        for j, d in enumerate(chunk):
            valid = d["valid"]
            dest = folder / f"{valid}.npz"
            source = root / "weather" / f"{valid}.npz"
            with np.load(source, allow_pickle=False) as z:
                if str(z["sha256"]) != calendar or int(z["valid"]) != valid:
                    raise ValueError("Calendar mismatch")
                ref.append(z["forecast"][..., 0])
            if dest.exists():
                with np.load(dest, allow_pickle=False) as z:
                    if (
                        str(z["selection"]) != calendar
                        or str(z["code"]) != code
                        or str(z["source"]) != sha(source)
                    ):
                        raise ValueError("Changed weather or code")
            else:
                todo.append(j)
        if not todo:
            continue
        sites = [SiteGrid(w, {"rows": d["rows"], "cols": d["cols"]}) for d in chunk]
        dates = np.array([d["valid"] for d in chunk])
        values = [[] for d in chunk]
        for a, end in enumerate(LEADS):
            hours = dates - end
            offsets = np.arange(end - 24, end + 1)
            surf, raw, _ = engine.predict(data, hours, np.unique(np.r_[0, offsets]))
            st = data.hist.inputs(hours)
            profiles = interpolate_profiles(st, raw)
            for j in todo:
                values[j].append(
                    fields(
                        sites[j],
                        model,
                        st.surface[j : j + 1, 0],
                        int(hours[j]),
                        end,
                        surf[j, -24:],
                        profiles[j, offsets[1:]],
                        ref[j][a],
                    )
                )
        for j in todo:
            d = chunk[j]
            dest = folder / f"{d['valid']}.npz"
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    valid=d["valid"],
                    selection=calendar,
                    source=sha(root / "weather" / dest.name),
                    code=code,
                    columns=COLUMNS,
                    values=np.stack(values[j]),
                )
            dest.with_suffix(".part").replace(dest)
        LOG.info(
            "%s/%s dates ending %s, %.1f s",
            i + len(chunk),
            len(days),
            max(dates),
            time.monotonic() - t,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.limit and args.limit % 4:
        p.error("Preserve full original forecast batches")
    torch.set_num_threads(1)
    forecast(args.root, args.device, limit=args.limit)
