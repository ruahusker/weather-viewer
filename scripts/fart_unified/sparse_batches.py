"""Repeat exact generator work trimming while preserving the batch size per tile.

Test whether different CPU kernels on the last short batch explain output
differences. Keep full inputs on all contributing tiles and the same overlap.
Never use a cross-tile statistic, pad with duplicates if a batch is short,
and discard padding before accumulation.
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

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_run as run
from scripts.fart_unified import portable_boundaries as reference
from scripts.fart_unified import portable_national as full
from scripts.fart_unified import sparse_replay as first

LOG = logging.getLogger(__name__)


def groups(keep: list[bool], batch: int) -> list[tuple[list[int], int]]:
    if batch < 1:
        raise ValueError("Positive batch required")
    end = len(keep) // batch * batch
    ids = [i for i in range(end) if keep[i]]
    out = [(ids[i : i + batch], batch) for i in range(0, len(ids), batch)]
    tail = [i for i in range(end, len(keep)) if keep[i]]
    if tail:
        out.append((tail, len(keep) - end))
    return out


def plan(weight: np.ndarray, nearby: np.ndarray, stride: int, batch: int) -> tuple:
    k = draw.gen.TILE
    if (
        weight.ndim != 2
        or weight.shape != nearby.shape
        or nearby.dtype != bool
        or not 1 <= stride <= k
        or not np.all((weight >= 0) & (weight <= 1))
    ):
        raise ValueError("Unexpected output support")
    pads = [
        (0, k + max(0, (s - k + stride - 1) // stride) * stride - s)
        for s in weight.shape
    ]
    active = np.pad(weight > 0, pads, mode="edge")
    needed = np.pad(nearby & (weight > 0), pads, mode="edge")
    flags = []
    for y in range(0, active.shape[0] - k + 1, stride):
        for x in range(0, active.shape[1] - k + 1, stride):
            tile = np.s_[y : y + k, x : x + k]
            if active[tile].any():
                flags.append(bool(needed[tile].any()))
    selected = groups(flags, batch)
    return selected, len(flags)


class Subset:
    """Interface for draw.sample, which handles padding and the overlap sum."""

    def __init__(self, model: torch.nn.Module, blocks: list, total: int) -> None:
        if model.training:
            raise ValueError("Use the frozen generator")
        self.model = model
        self.training = False
        self.blocks = blocks
        self.total = total
        self.used = 0

    def sample(
        self, x: torch.Tensor, sc: torch.Tensor, z0: torch.Tensor, support: torch.Tensor
    ) -> torch.Tensor:
        if len(x) != self.total or self.used:
            raise ValueError("Expect all original active tile inputs at once")
        out = torch.full_like(support, draw.gen.CLEAR_VAL)
        for ids, n in self.blocks:
            index = torch.tensor(ids + [ids[-1]] * (n - len(ids)), device=x.device)
            selected = self.model.sample(
                x.index_select(0, index),
                sc[:1].expand(n, -1),
                z0=z0.index_select(0, index),
                support=support.index_select(0, index),
            )
            out[ids] = selected[: len(ids)]
            self.used += n
        return out


def trimmed(state: run.Replay, h: int, inputs: tuple) -> tuple:
    sharp = state.sharp
    fine, z, raw, wx, b, valid = inputs
    s = ci.EDGE
    values, prob = draw.expanded(raw, valid)
    q, guide = draw.draft.guidance(values)
    del values
    eligible = first.needed(b, valid, q, prob, h)
    count = required = 0
    alt = b
    if eligible.any() and guide[0].any():
        end = draw.instant(ci.ISSUE + h)
        sc = draw.gen.make_scalar_cond(h, 0.0, end.hour, end.timetuple().tm_yday)
        prior = draw.gen.smooth_prior_from_env(*np.moveaxis(fine[..., :3], -1, 0))
        w = draw.replay.channel(fine, h, prior)[1]
        tempered = draw.draft.render.temper(tuple(row[s] for row in guide), w[0], 0.56)
        x, field = draw.draft.render.condition(fine, prior, h, tempered)
        blocks, total = plan(
            field[0], first.neighborhood(eligible[s]), sharp.stride, sharp.batch_size
        )
        sub = Subset(sharp.model, blocks, total)
        v, covered, _ = draw.sample(
            sub, x, sc, z, field[0], sharp.stride, max(total, 1)
        )
        count = sub.used
        required = sum(len(ids) for ids, _ in blocks)
        if covered != total or count < required or count > total:
            raise ValueError("The tiling changed")
        alt = np.full_like(b, draw.gen.CLEAR_DBZ)
        alt[s] = np.where(sharp.mask, draw.clean(v), draw.gen.CLEAR_DBZ)
    return draw.fixed(b, alt, q, prob, wx, valid, h), {
        "active": count,
        "required": required,
    }


def compare(state: run.Replay, inputs: tuple, h: int, known: dict, old: dict) -> dict:
    fine, z = inputs
    b = state.original(h)
    valid = state.data.area
    wx = state.data.features(h, state.radar)
    p, q, raw = state.model.predict(wx, valid, h)
    args = (fine, z, raw["full"], wx, b, valid)
    fields = {}
    stats = {}
    for variant in ("full", "packed") if h % 2 == 0 else ("packed", "full"):
        cpu = time.process_time()
        tick = time.perf_counter()
        if variant == "full":
            v, r = draw.pair(state.sharp, ci.ISSUE, h, *args, False)
        else:
            v, r = trimmed(state, h, args)
        stats[variant] = {
            "wall": time.perf_counter() - tick,
            "cpu": time.process_time() - cpu,
            "active": r["active"],
        }
        fields[variant] = v
    a, m = fields["full"], fields["packed"]
    if (
        run.fingerprint(b) != old["original"]["sha"]
        or run.fingerprint(draw.serialized(a, b, valid, h)) != known["fixed"]["sha"]
    ):
        raise ValueError("Unmatched reference")
    stats["changed"] = int((a != m).sum())
    stats["max"] = float(np.abs(a - m).max())
    _, _, refined = run.cr.refine(b, m, valid, h, p, q)
    new = full.amount.revise(
        (state.original(h - 2), state.original(h - 1)), b, refined, valid, h
    )
    stats["matched"] = (
        run.fingerprint(draw.serialized(new, b, valid, h)) == old["new"]["sha"]
    )
    LOG.info(
        "F%02d %d/%d tiles. %d differ at most %.9f, hash %s",
        h,
        stats["packed"]["active"],
        stats["full"]["active"],
        stats["changed"],
        stats["max"],
        stats["matched"],
    )
    return stats


@torch.inference_mode()
def main(root: Path, issued: Path, first_report: str) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder = ci.directory(root)
    src = archive.read(folder / "sparse/audit.json", first_report)
    if (
        run.identity(issued / ci.STAMP) != archive.read(folder / "issued.json")
        or src["accepted"]
    ):
        raise ValueError("Need the original launch and a failed sparse attempt")
    prior = archive.read(folder / "matched-v3/audit.json", reference.RERUN)
    sig = archive.read(folder / "matched-v3/method.json", prior["method"])
    if sig["sensors"] != json.loads(json.dumps(full.model.design())) or sig[
        "code"
    ] != digest(Path(full.__file__)):
        raise ValueError("Different sensor policy")
    _, _, rows = full.report.load(root, full.PRIOR)
    out = folder / "sparse-batches"
    out.mkdir(exist_ok=True)
    method = freeze(
        out / "method.json",
        {
            "code": digest(Path(__file__)),
            "base": reference.RERUN,
            "first": first_report,
            "prior": digest(Path(first.__file__)),
        },
    )
    state = run.Replay(root, issued)
    full.model.match_sensors(state.model)
    results = {}
    for h in range(run.START, 61):
        values = state.inputs(h)
        if h < 16:
            continue
        old = prior["hours"][str(h)]["maps"]
        r = compare(state, values, h, rows[h]["maps"], old)
        if src["hours"][str(h)]["full"]["active"] != r["full"]["active"]:
            raise ValueError("Changed reference counts")
        results[str(h)] = r
    return freeze(
        out / "audit.json",
        {
            "method": method,
            "hours": results,
            "accepted": all(
                row["matched"] and not row["changed"] for row in results.values()
            ),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("issued", type=Path)
    p.add_argument("first_report")
    LOG.info("Batch test %s", main(**vars(p.parse_args())))
