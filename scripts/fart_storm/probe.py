"""Inspect the existing 2025 r29a generator before tapering and cleanup.

These are intermediate values from a frozen inference pass. No radar is read.
The network is skipped on wholly blocked frames, exactly as in the control.
Reject the capture unless the final forecast reproduces the archived r29a map.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import (
    archive,
    cases,
    clock_replay,
    displacement,
    parity,
    reference,
)
from scripts.fart_storm.reference import gen

LOG = logging.getLogger(__name__)


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "probe"


def filter_echo(field: np.ndarray) -> np.ndarray:
    return gen.despeckle_output_dbz(field.copy(), min_area=12, keep_peak_dbz=22.0)


@torch.inference_mode()
def inspect(
    net: reference.replay.Generator,
    t: int,
    wx: np.ndarray,
    mask: np.ndarray,
    noise: np.ndarray,
    base: np.ndarray,
    dry: np.ndarray,
    leads: np.ndarray,
) -> dict:
    n = len(leads)
    raw = np.full_like(base, gen.CLEAR_DBZ)
    before = raw.copy()
    zone = np.empty(base.shape, "u1")
    active = np.zeros((n, 3), bool)
    for start in range(0, 3 * n, reference.BATCH):
        selected, cond, aux, support, random = [], [], [], [], []
        for j in range(start, min(start + reference.BATCH, 3 * n)):
            i, k = divmod(j, 3)
            (c, s), a = reference.context(wx[i, k].astype("f"), t, int(leads[i]) + k)
            if not np.array_equal(s[0] <= 0, dry[i, k]):
                raise ValueError("Dry mask changed")
            maximum = gen.apply_dry_guardrail(
                torch.ones_like(torch.from_numpy(s)) * 2,
                torch.from_numpy(c),
                torch.from_numpy(s),
            )
            zone[i, k] = displacement.regions(s[0], gen.norm_to_dbz(maximum)[0])
            if not s.any():
                if (base[i, k] != gen.CLEAR_DBZ).any():
                    raise ValueError("Nonempty skipped frame")
                continue
            active[i, k] = True
            selected.append((i, k))
            cond.append(c)
            support.append(s)
            aux.append(a)
            random.append(noise[i, k, None])
        if not selected:
            continue
        c, a, s, z = [
            torch.from_numpy(np.stack(v).astype("f", copy=False)).to(net.device)
            for v in (cond, aux, support, random)
        ]
        pre = net.net.forward(z, c, a, noise_scale=0.65)
        result = gen.norm_to_dbz(gen.apply_dry_guardrail(pre, c, s))[:, 0]
        unguarded = gen.norm_to_dbz(pre)[:, 0]
        for (i, k), r, original in zip(selected, result, unguarded, strict=True):
            final = np.where(mask[i], filter_echo(r), gen.CLEAR_DBZ)
            if not np.array_equal(final, base[i, k]):
                raise ValueError(
                    f"Replayed outputs differ at {t} {i}/{k} by {np.abs(final - base[i, k]).max()}"
                )
            raw[i, k] = np.where(mask[i], original, gen.CLEAR_DBZ)
            before[i, k] = np.where(mask[i], r, gen.CLEAR_DBZ)
    if np.any((zone < 2) & (base >= 20)) or np.any((base >= 20) & (raw < 20)):
        raise ValueError("Invalid upper bound")
    return {"raw": raw, "before": before, "zone": zone, "active": active}


def run(root: Path) -> None:
    info = cases.load(root, "fit", clock_replay.PLAN)
    controls, rec, wx = parity.read_control(
        root, info, clock_replay.PLAN, clock_replay.CONTROL
    )
    path = folder(root)
    path.mkdir(exist_ok=True, parents=True)
    method = freeze(
        path / "method.json",
        {
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "r29a": cases.REF,
            "device": "mps",
            "torch": str(torch.__version__),
            "code": digest(Path(__file__)),
            "regions": displacement.REGIONS,
            "algorithm": digest(Path(displacement.__file__)),
        },
    )
    files = {}
    net = reference.replay.Generator("mps")
    for j, t in enumerate(cases.launches(info), 1):
        w, _, _ = archive.check(root, info, clock_replay.PLAN, t, "weather", wx[str(t)])
        orig = controls / f"{t}.npz"
        if digest(orig) != rec["files"][str(t)]:
            raise ValueError("Changed baseline")
        dest = path / f"{t}.npz"
        if not dest.exists():
            with (
                np.load(w, allow_pickle=False) as z,
                np.load(orig, allow_pickle=False) as q,
            ):
                archive.aligned(q, info, t, rec["method"])
                if str(q["weather"]) != wx[str(t)]:
                    raise ValueError("Unmatched weather")
                out = inspect(
                    net,
                    t,
                    z["weather"],
                    z["mask"],
                    z["noise"],
                    q["base"],
                    q["dry"],
                    q["lead"],
                )
                tmp = dest.with_suffix(".part")
                with tmp.open("xb") as f:
                    np.savez_compressed(
                        f,
                        issue=t,
                        method=method,
                        site=z["site"],
                        lead=z["lead"],
                        at=z["at"],
                        mask=z["mask"],
                        **out,
                    )
                tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as p:
            archive.aligned(p, info, t, method)
            LOG.info("Trace %d/24 t=%d active=%d", j, t, p["active"].sum())
        files[str(t)] = digest(dest)
    LOG.info(
        "Trace complete %s",
        freeze(path / "receipt.json", {"method": method, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
