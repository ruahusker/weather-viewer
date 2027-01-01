"""Isolate r37 echo conditioning with frozen r36c V4 inputs and matched noise."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import pacific_refl as pac
from pipeline.plains.refl_flow_v4 import ReflDetailNetV4
from pipeline.plains.refl_gen import correlated_noise_torch, norm_to_dbz
from pipeline.plains.refl_gen_v2 import eval_v2_gate_metrics
from pipeline.plains.train_refl_gen import _tile_lonlat

LOG = logging.getLogger(__name__)
WEIGHTS = Path("data/plains/conus/releases/fart-refl-flow-v4b/detail_v4_best.pt")


def export_tiles(folder: Path) -> None:
    """On the training host, select by location and horizon before examining targets."""
    from pipeline.plains.train_refl_flow_v4 import (
        OUT_ROOT,
        _reconstruct_tile_meta,
        _resolve_dataset_dir,
    )

    ds = _resolve_dataset_dir()
    meta = _reconstruct_tile_meta(ds)
    for split in ("dev", "test"):
        m = meta[split]
        x, y = m["clon"], m["clat"]
        keep = (x < -116) & (y < 51) & (y > 27) & (m["lead"] <= 18)
        ex = np.load(OUT_ROOT / f"syn_extra_{split}.npy", mmap_mode="r")
        with np.load(ds / f"{split}.npz") as z:
            np.testing.assert_array_equal(z["lead"], m["lead"])
            data = {
                k: z[k][keep] for k in ("cond", "scalar", "target", "valid", "lead")
            }
            data.update(
                clon=x[keep], clat=y[keep], issue_h=m["issue_h"][keep], syn=ex[keep]
            )
            np.savez_compressed(folder / f"{split}-pac.npz", **data)


@torch.inference_mode()
def evaluate(folder: Path, split: str) -> dict:
    ck = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    net = ReflDetailNetV4(padding_mode=ck.get("padding_mode", "replicate"))
    net.load_state_dict(ck["model"])
    net.eval()
    with np.load(folder / f"{split}-pac.npz") as file:
        data = dict(file)
    ocean = pac.ocean_grid()
    weights = np.stack(
        [
            pac.sample_ocean(ocean, *_tile_lonlat(lon, lat))
            for lon, lat in zip(data["clon"], data["clat"])
        ]
    )
    initial = np.concatenate([data["cond"], data["syn"]], axis=1).astype(np.float32)
    leads = data["lead"]
    candidate = np.stack(
        [pac.condition(c, w, h) for c, w, h in zip(initial, weights, leads)]
    )
    old, new = [], []
    for i in range(0, len(leads), 12):
        sub = slice(i, i + 12)
        sc = torch.from_numpy(data["scalar"][sub].astype(np.float32))
        torch.manual_seed(370100 + i)
        noise = correlated_noise_torch((len(sc), 1, *weights.shape[1:]), "cpu")
        for batch, result in ((initial, old), (candidate, new)):
            pred = net.sample(
                torch.from_numpy(batch[sub]), sc, z0=noise, noise_scale=0.6
            )
            result.extend(norm_to_dbz(pred.squeeze(1).numpy()))
    ref = np.asarray(old)
    new = pac.combine(ref, np.asarray(new), weights)
    np.testing.assert_array_equal(ref[weights == 0], new[weights == 0])
    target = data["target"].astype(np.float32)
    valid = data["valid"].astype(bool) & (weights > 0) & np.isfinite(target)
    ok = valid.any((1, 2))
    if not ok.any():
        raise ValueError("No verifying observations on Pacific water")
    out = {
        "tiles": int(ok.sum()),
        "origins": len(np.unique(data["issue_h"][ok])),
        "pixels": int(valid.sum()),
        "positives": int((valid & (target >= 20)).sum()),
        "weights": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    }
    for tag, pred in (("r36c", ref), ("r37", new)):
        scores = eval_v2_gate_metrics(
            pred[ok], target[ok], valid[ok], initial[ok], leads[ok], ref_preds=ref[ok]
        )
        out[tag] = scores["bands"]
        for name, (lo, hi) in {
            "all": (1, 18),
            "f04_12": (4, 12),
            "f13_60": (13, 18),
            "f01_03": (1, 3),
        }.items():
            if name not in out[tag]:
                continue
            metrics = out[tag][name]
            area = valid & ((leads >= lo) & (leads <= hi))[:, None, None]
            hits = int(((pred >= 20) & (target >= 20) & area).sum())
            n = int(((pred >= 20) & area).sum())
            metrics.update(
                hits=hits,
                forecasts=n,
                observations=int(((target >= 20) & area).sum()),
                far_all_below_20=1 - hits / n if n else None,
            )
            LOG.info(
                "%s %s FSS20/35 %s %s hits %s of %s FAR %s extra/1000 %s",
                tag,
                name,
                metrics["ge20"]["fss"]["33km"],
                metrics["ge35"]["fss"]["33km"],
                hits,
                metrics["observations"],
                metrics["far_all_below_20"],
                metrics["extra_false_per_1k_clear"],
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=("dev", "test", "export"), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    if args.split == "export":
        export_tiles(args.folder)
    else:
        scores = evaluate(args.folder, args.split)
        (args.folder / f"radar-{args.split}.json").write_text(
            json.dumps(scores, allow_nan=False, indent=2)
        )
