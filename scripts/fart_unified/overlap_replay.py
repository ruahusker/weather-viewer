"""Private two-CPU timing experiment with the unchanged 10Z replay.

No service, scheduler or forecast changes. Both timing paths run the
operational tile operator on the same reconstructed fine inputs. Start a
second, read-only branch without looking at the current reference forecast.
Check the archive-based candidate after each timing measurement.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_run as run
from scripts.fart_unified import portable_boundaries as reference
from scripts.fart_unified import portable_national as full
from scripts.fart_unified import sparse_batches as packed
from scripts.fart_unified import sparse_replay as sparse

LOG = logging.getLogger(__name__)
PIN = "1aec6561659cc3ec8de6e9d9c68225a1d2eaadfc2b3210939a2674cecddab4e1"


def guard() -> None:
    """Yield the machine to normal service if the host is already short."""
    stats = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(s.split()[1]) for s in stats if s.startswith("MemAvailable:"))
    if available < 7 * 1024**2:
        raise RuntimeError("Insufficient room for the two-CPU comparison")


def prep(fine: np.ndarray, h: int) -> tuple:
    end = draw.instant(ci.ISSUE + h)
    sc = draw.gen.make_scalar_cond(h, 0.0, end.hour, end.timetuple().tm_yday)
    prior = draw.gen.smooth_prior_from_env(*np.moveaxis(fine[..., :3], -1, 0))
    return sc, prior


def baseline(
    sharp: draw.gen.ReflGenCompanion, fine: np.ndarray, z: np.ndarray, h: int
) -> tuple:
    """Run the original late generator using its public operator."""
    sc, r = prep(fine, h)
    pop, rate, th, t, td, u, v, a, b, shear, rh, omega, *_ = np.moveaxis(fine, -1, 0)
    before = draw.gen.build_cond_channels(
        r, pop, rate, th, t, td, u, v, a, b, shear, has_radar_prior=0.0
    )
    raw, stats = draw.gen.run_conus_tiles(
        sharp.model,
        before,
        sc,
        z,
        stride=sharp.stride,
        batch_size=sharp.batch_size,
        rh700=rh.copy(),
        omega700=omega.copy(),
    )
    ref = draw.clean(raw)
    x = np.around(ref[sharp.mask], 2).astype("f")
    out = np.full(ci.SIZE, draw.gen.CLEAR_DBZ, "f")
    out[ci.EDGE][sharp.mask] = np.where(
        x >= 5, np.clip(x, 5, draw.gen.MAX_DBZ), draw.gen.CLEAR_DBZ
    )
    if not np.isfinite(ref).all():
        raise ValueError("Invalid control")
    return out, ref, stats.active_tiles


def conservative(valid: np.ndarray, q: np.ndarray, p: np.ndarray, h: int) -> np.ndarray:
    """Every reference value is treated as unprotected until the join."""
    return sparse.needed(np.zeros_like(p), valid, q, p, h)


@torch.inference_mode()
def forecast(
    state: run.Replay, model: torch.nn.Module, fine: np.ndarray, z: np.ndarray, h: int
) -> tuple:
    """This branch receives no r29a reflectivity or previous observation outcomes."""
    tick = time.perf_counter()
    wx = state.data.features(h, state.radar)
    valid = state.data.area
    p, q, raw = state.model.predict(wx, valid, h)
    probabilities = time.perf_counter()
    sharp = state.sharp
    s = ci.EDGE
    values, prob = draw.expanded(raw["full"], valid)
    conf, guide = draw.draft.guidance(values)
    del raw, values
    mask = conservative(valid, conf, prob, h)
    alt = None
    tiles = 0
    required = 0
    if guide[0].any() and mask.any():
        sc, r = prep(fine, h)
        w = draw.replay.channel(fine, h, r)[1]
        tempered = draw.draft.render.temper(tuple(row[s] for row in guide), w[0], 0.56)
        x, field = draw.draft.render.condition(fine, r, h, tempered)
        blocks, n = packed.plan(
            field[0], sparse.neighborhood(mask[s]), sharp.stride, sharp.batch_size
        )
        sub = packed.Subset(model, blocks, n)
        v, covered, _ = draw.sample(sub, x, sc, z, field[0], sharp.stride, max(n, 1))
        tiles = sub.used
        required = sum(len(ids) for ids, _ in blocks)
        if covered != n or not required <= tiles <= n:
            raise ValueError("Changed original conditioning")
        alt = np.full(ci.SIZE, draw.gen.CLEAR_DBZ, "f")
        alt[s] = np.where(sharp.mask, draw.clean(v), draw.gen.CLEAR_DBZ)
    timings = {
        "tiles": tiles,
        "minimum": required,
        "predict": probabilities - tick,
        "prep_draw": time.perf_counter() - probabilities,
    }
    return (alt, conf, prob, wx, p, q), timings


def finish(x: tuple, b: np.ndarray, history: tuple, valid: np.ndarray, h: int) -> tuple:
    alt, conf, prob, wx, p, q = x
    fixed = draw.fixed(b, b if alt is None else alt, conf, prob, wx, valid, h)
    _, _, target = run.cr.refine(b, fixed, valid, h, p, q)
    updated = full.amount.revise(history, b, target, valid, h)
    return draw.serialized(updated, b, valid, h), fixed


def verify_pair(a: tuple, b: tuple) -> None:
    if a[2] != b[2] or not np.array_equal(a[0], b[0]) or not np.array_equal(a[1], b[1]):
        raise ValueError("Concurrent generation changed the original field")


def values(history: tuple, base: np.ndarray) -> tuple:
    if len(history) != 2 or not all(x.shape == base.shape for x in history):
        raise ValueError("Missing same-source history")
    return history[-1], base


def timed(
    state: run.Replay,
    model: torch.nn.Module,
    fine: np.ndarray,
    z: np.ndarray,
    h: int,
    history: tuple,
) -> tuple:
    """Use a short-lived one-worker pool and join it before returning."""
    valid = state.data.area
    snapshots = tuple(run.fingerprint(a) for a in (fine, z))
    stats = {}
    controls = {}
    for branch in ("base", "overlap") if h % 2 else ("overlap", "base"):
        cpu = time.process_time()
        start = time.perf_counter()
        if branch == "overlap":
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(forecast, state, model, fine, z, h)
                controls[branch] = baseline(state.sharp, fine, z, h)
                before = time.perf_counter()
                inputs, cost = future.result()
            joined = time.perf_counter()
            out, _ = finish(inputs, controls[branch][0], history, valid, h)
            cost.update(
                base=before - start,
                join=joined - before,
                post=time.perf_counter() - joined,
            )
        else:
            controls[branch] = baseline(state.sharp, fine, z, h)
        stats[branch] = {
            "wall": time.perf_counter() - start,
            "cpu": time.process_time() - cpu,
        }
        if snapshots != tuple(run.fingerprint(a) for a in (fine, z)):
            raise ValueError("Changed driver fields")
    verify_pair(controls["base"], controls["overlap"])
    stats["details"] = cost
    stats["tiles"] = controls["base"][2]
    stats["matched_rebuilt_base"] = True
    stats["reconstructed_new"] = run.fingerprint(out)
    return controls["base"][0], inputs, stats


def validate_source(root: Path, issued: Path) -> tuple:
    folder = ci.directory(root)
    if run.identity(issued / ci.STAMP) != archive.read(folder / "issued.json"):
        raise ValueError("Mismatched 10Z archive")
    saved = archive.read(folder / "sparse-batches/audit.json", PIN)
    sig = archive.read(folder / "sparse-batches/method.json", saved["method"])
    if (
        not saved["accepted"]
        or sig["base"] != reference.RERUN
        or sig["code"] != digest(Path(packed.__file__))
        or sig["prior"] != digest(Path(sparse.__file__))
    ):
        raise ValueError("Require previously checked batching")
    prior = archive.read(folder / "matched-v3/audit.json", reference.RERUN)
    spec = archive.read(folder / "matched-v3/method.json", prior["method"])
    if spec["sensors"] != json.loads(json.dumps(full.model.design())) or spec[
        "code"
    ] != digest(Path(full.__file__)):
        raise ValueError("Different national experiment")
    _, _, rows = full.report.load(root, full.PRIOR)
    return folder, prior["hours"], rows, saved["hours"]


@torch.inference_mode()
def measure(root: Path, issued: Path) -> str:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder, prior, rows, previous = validate_source(root, issued)
    dest = folder / "overlap-v2"
    dest.mkdir(exist_ok=True)
    recipe = freeze(
        dest / "method.json",
        {"source": digest(Path(__file__)), "base": reference.RERUN, "sparse": PIN},
    )
    guard()
    state = run.Replay(root, issued)
    full.model.match_sensors(state.model)
    # run_conus_tiles calls eval(), so never share its module with a worker.
    second = copy.deepcopy(state.sharp.model).eval()
    history = (state.original(14), state.original(15))
    results = {}
    for h in range(run.START, 61):
        guard()
        fine, z = state.inputs(h)
        if h < 16:
            continue
        rebuilt, inputs, stats = timed(state, second, fine, z, h, history)
        history = values(history, rebuilt)
        # Paired archive check outside the timer. The timed forecast above
        # uses its own computed reference with no lookup of the current image.
        b = state.original(h)
        valid = state.data.area
        earlier = (state.original(h - 2), state.original(h - 1))
        x, fixed = finish(inputs, b, earlier, valid, h)
        old = prior[str(h)]["maps"]
        if (
            run.fingerprint(b) != old["original"]["sha"]
            or run.fingerprint(draw.serialized(fixed, b, valid, h))
            != rows[h]["maps"]["fixed"]["sha"]
            or run.fingerprint(x) != old["new"]["sha"]
            or stats["details"]["tiles"] < previous[str(h)]["packed"]["active"]
        ):
            raise ValueError(f"Archive mismatch F{h:02d}")
        stats["archive_match"] = True
        stats["control20_difference"] = int(
            np.count_nonzero((b >= 20) != (rebuilt >= 20))
        )
        results[str(h)] = stats
        LOG.info(
            "F%02d %d+%d tiles, standalone %.3fs paired %.3fs, archive agrees",
            h,
            stats["tiles"],
            stats["details"]["tiles"],
            stats["base"]["wall"],
            stats["overlap"]["wall"],
        )
        del inputs, fine, z, x, fixed
    if run.identity(issued / ci.STAMP) != archive.read(folder / "issued.json"):
        raise ValueError("Source changed during timing")
    return freeze(
        dest / "audit.json",
        {
            "method": recipe,
            "hours": results,
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--issued", type=Path, default=Path("data/plains/grids"))
    LOG.info("Operator comparison %s", measure(**vars(parser.parse_args())))
