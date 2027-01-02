"""Run a private 18-hour Pacific forecast using an exact FART launch.

The only forecast input from the publisher is FART's own observation-only
analysis and background. Compute all ocean leads before loading the r37
comparison, which is read solely by compare(). No public writer is invoked.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import grids, plains_v8
from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_column as column
from pipeline.plains import pacific_cyclone as cyclone
from pipeline.plains import pacific_feed as feed
from pipeline.plains import pacific_refl as pac
from pipeline.plains import pacific_regional as live
from pipeline.plains import pacific_transport as tr
from scripts.r37_pacific_replay import RELEASES
from scripts.r38_reference import args
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def save(path: Path, **values: np.ndarray) -> None:
    """Write atomically, avoiding mixed states if a rehearsal is interrupted."""
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, **values)
    tmp.replace(path)


def load(path: Path, issue: int) -> dict:
    with np.load(path, allow_pickle=False) as f:
        if int(f["issue"]) != issue:
            raise ValueError(f"Wrong issue in {path}")
        return dict(f)


def observations(folder: Path, issue: int) -> feed.Samples:
    """Freeze one checked launch, including exact radar and GOES file identities."""
    path = folder / "launch.npz"
    if not path.is_file():
        obs = feed.observe(issue)
        obs.check(issue)
        save(
            path,
            **{f"now_{k}": v for k, v in obs.current.items()},
            **{f"old_{k}": v for k, v in obs.history.items()},
            issue=issue,
            radar=obs.radar.frames,
            positions=obs.radar.positions,
            seconds=obs.radar.seconds,
            keys=obs.keys,
            elapsed=obs.elapsed,
        )
    fields = load(path, issue)
    out = feed.Samples(
        {k[4:]: v for k, v in fields.items() if k.startswith("now_")},
        {k[4:]: v for k, v in fields.items() if k.startswith("old_")},
        tr.LaunchRadar(fields["radar"], fields["seconds"], fields["positions"]),
        tuple(map(tuple, fields["keys"].tolist())),
        float(fields["elapsed"]),
    )
    out.check(issue)
    LOG.info(
        "%d radar scans, GOES checked, retrieved in %.2fs",
        (out.radar.seconds > 0).sum(),
        out.elapsed,
    )
    return out


def geometry(inputs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Confirm that the exact same Pacific cells and taper were recorded."""
    water = pac.ocean_grid()
    iy, ix, w = inputs["iy"], inputs["ix"], inputs["water"]
    if not (
        iy.ndim == 1
        and iy.shape == ix.shape == w.shape
        and len(iy)
        and all(
            np.issubdtype(index.dtype, np.integer)
            and index.min() >= 0
            and index.max() < size
            for index, size in zip((iy, ix), water.shape, strict=True)
        )
        and np.isfinite(w).all()
    ):
        raise ValueError("Wrong Pacific coverage")
    mapped = np.zeros_like(water)
    mapped[iy, ix] = w
    if (w <= 0).any() or np.count_nonzero(mapped) != len(iy):
        raise ValueError("Repeated Pacific cells")
    np.testing.assert_array_equal(mapped, water)
    return iy, ix, w


@torch.inference_mode()
def prepare(record: Path, issue: int, fields: dict) -> dict:
    """Restore the actual launch rather than a later reconstruction of its weather."""
    core, _ = plains_v8.load_neural_atmos_v3_core(
        RELEASES / "fart-core24-v1/neural_atmos_v3.pt", device="cpu"
    )
    core.eval()
    context = torch.from_numpy(fields["context"][None])
    out, _ = core(
        torch.from_numpy(fields["first"][None]),
        context,
        torch.tensor([issue]),
        column.LEADS,
        short_1h_until=18,
        return_aux=True,
    )
    weight = pa.ocean_weights(core.grid)
    constrained = cyclone.constrain_forecast(
        core.grid,
        out[0].numpy(),
        weight,
        fields["prediction"][0],
        fields["deepening"][0],
    )
    if not np.isfinite(constrained).all():
        raise ValueError("Invalid marine state")
    init = live.Initial(
        issue,
        core,
        context,
        out,
        torch.from_numpy(constrained[None]),
        fields["control"],
        weight,
        fields["ir"],
        fields["motion"],
        fields["mw"],
    )
    return init.integrate(args("marine-v1"), load(record / "marine.npz", issue)["raw"])


@torch.inference_mode()
def run(root: Path, record: Path, stamp: str, model: Path, pin: str) -> None:
    """Generate all 18 Pacific echo fields. Seal results before any comparison."""
    issue = issue_hour(stamp)
    cache = root / "current" / stamp
    before = time.monotonic()
    bundle = live.Bundle.open(model, pin)
    obs = observations(cache, issue)
    initial = load(record / "initial.npz", issue)
    iy, ix, _ = geometry(initial)
    signature = [live.sha(record / n) for n in ("initial.npz", "marine.npz")]
    file = cache / "boundary.npz"
    if not file.is_file():
        save(file, signature=signature, **prepare(record, issue, initial))
    data = load(file, issue)
    if data.pop("signature").tolist() != signature:
        raise ValueError("Changed inputs for the same launch")
    start = time.monotonic()
    forecast = bundle.forecast(data, obs)
    series = bundle.series(issue, forecast, iy, ix)
    end = time.monotonic()
    output = cache / f"{pin}.npz"
    if output.exists():
        prior = load(output, issue)
        np.testing.assert_array_equal(prior["values"], series.values)
        if series.offsets is not None:
            np.testing.assert_array_equal(prior["offsets"], series.offsets)
    else:
        save(
            output,
            issue=issue,
            values=series.values,
            pin=pin,
            signature=signature,
            obs=live.sha(cache / "launch.npz"),
            **({"offsets": series.offsets} if series.offsets is not None else {}),
        )
    LOG.info(
        "Issued %s %s 18 x %d cells, atmosphere %.2fs, prediction %.2fs, SHA256 %s",
        stamp,
        pin,
        len(iy),
        start - before,
        end - start,
        live.sha(output),
    )


def compare(
    root: Path, record: Path, stamp: str, model: Path, pin: str, last: int
) -> None:
    """Combine a frozen regional forecast with the same issued national background.

    Keep the recorded r37 field solely as a benchmark. Check the issued reflectivity
    and the complete national background throughout the Pacific transition.
    """
    issue = issue_hour(stamp)
    cache = root / "current" / stamp
    bundle = live.Bundle.open(model, pin)
    series = load(cache / f"{pin}.npz", issue)
    if str(series["pin"]) != pin or str(series["obs"]) != live.sha(
        cache / "launch.npz"
    ):
        raise ValueError("Unmatched launch")
    if series["signature"].tolist() != [
        live.sha(record / n) for n in ("initial.npz", "marine.npz")
    ]:
        raise ValueError("Changed marine launch")
    iy, ix, w = geometry(load(record / "initial.npz", issue))
    if ("survival" in bundle.spec) != ("offsets" in series):
        raise ValueError("Unmatched echo survival fields")
    computed = live.Series(
        issue, series["values"], bundle.settings, series.get("offsets")
    )
    with np.load(root / "case/graphA/domain.npz") as archive:
        domain = dict(archive)
    rows, cols = domain["rows"], domain["cols"]
    with np.load(root / "live/domain.npz") as snapshot:
        for key in ("x", "y"):
            np.testing.assert_array_equal(domain[key], snapshot[key])
    index = np.full(pac.ocean_grid().shape, -1, int)
    index[iy, ix] = np.arange(len(iy))
    pick = index[rows, cols]
    sea = pick >= 0
    idx = np.arange(len(iy))
    dest = root / "case" / (model.name + "-" + stamp)
    save(dest / "domain.npz", **domain)
    report = []
    for h in range(last + 1):
        with np.load(root / "live" / stamp / f"f{h:02}.npz") as live_frame:
            actual = grids.unpack("reflectivity", live_frame["reflectivity"])
            pressure = grids.unpack("mslp", live_frame["mslp"])
        baseline, trial = actual.copy(), actual.copy()
        if h:
            old = load(record / f"f{h:02}.npz", issue)
            nat = old["national"]
            original = grids.unpack(
                "reflectivity", grids.pack("reflectivity", np.round(old["regional"], 2))
            )
            np.testing.assert_array_equal(actual[sea], original[pick[sea]])
            pred = computed.merge(issue, h, nat.copy(), idx, w)
            baseline[sea] = nat[pick[sea]]
            trial[sea] = pred[pick[sea]]
        np.testing.assert_array_equal(trial[~sea], actual[~sea])
        if not h:
            np.testing.assert_array_equal(trial, actual)
        values = np.stack([baseline, actual, trial])
        save(
            dest / f"f{h:02}.npz",
            dbz=values,
            hour=h,
            pressure=pressure,
            issue=issue,
            pin=pin,
        )
        report.append(
            {
                "h": h,
                "hits_in_box": {
                    str(k): (values[:, domain["area"]] >= k).sum(1).tolist()
                    for k in (5, 20, 35, 45)
                },
            }
        )
    (dest / "forecast.json").write_text(
        json.dumps(
            {
                "issue": stamp,
                "model": model.name,
                "pin": pin,
                "sea": int(sea.sum()),
                "hours": report,
            },
            indent=2,
        )
    )
    LOG.info(
        "Matched %s F00 to F%02d, %d Pacific cells, archived in %s",
        stamp,
        last,
        sea.sum(),
        dest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stamp")
    parser.add_argument(
        "--record", type=Path, default=Path("data/plains/pacific-r37/rehearsal")
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--pin")
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--observe-only", action="store_true")
    opt.add_argument("--compare-through", type=int, choices=range(1, 19))
    arg = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    issue = issue_hour(arg.stamp)
    if arg.stamp != time.strftime("%Y%m%d%H", time.gmtime(issue * 3600)):
        parser.error("Expected a ten-digit UTC launch")
    if arg.observe_only:
        observations(arg.root / "current" / arg.stamp, issue)
        return
    if not arg.pin or not arg.model:
        parser.error("Supply the model and its recorded release hash")
    opts = arg.root, arg.record / arg.stamp, arg.stamp, arg.model, arg.pin
    if arg.compare_through is not None:
        compare(*opts, arg.compare_through)
    else:
        run(*opts)


if __name__ == "__main__":
    main()
