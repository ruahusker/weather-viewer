"""Issue the spatial coordinates for all development cases without radar outcomes."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import arrays, network, share, share_fit, train

LOG = logging.getLogger(__name__)
GROUPS = ("development", "extra", "fit")


def load(home: Path, pin: str, device: str) -> dict:
    rec = read(home / "receipt.json", pin)
    if read(home / "method.json", rec["method"]) != share_fit.spec():
        raise ValueError("Different spatial model")
    models = {}
    for source in share.SOURCES:
        members = []
        for seed in share.SEEDS:
            ref = rec["models"][f"{source}-{seed}"]
            model = share_fit.restore(home, rec["method"], source, seed, ref)
            members.append(model.to(device, memory_format=torch.channels_last))
        models[source] = members
    return models


@torch.inference_mode()
def predict(x: np.ndarray, h: np.ndarray, models: dict, device: str) -> np.ndarray:
    if (
        x.shape != (len(h), 32, 32, network.SKY)
        or not np.isfinite(x).all()
        or not np.all((h >= 1) & (h <= 60))
        or tuple(models) != share.SOURCES
    ):
        raise ValueError("Spatial inputs")
    result = np.zeros((len(h), len(models), 32, 32, 3), "f2")
    active = np.flatnonzero(h >= 13)
    for start in range(0, len(active), share_fit.BATCH):
        i = active[start : start + share_fit.BATCH]
        u = torch.from_numpy(x[i].astype("f")).to(device).permute(0, 3, 1, 2)
        z = torch.stack(
            [
                torch.stack([member(u) for member in ensemble]).mean(0)
                for ensemble in models.values()
            ],
            dim=1,
        )
        result[i] = z.permute(0, 1, 3, 4, 2).cpu().numpy()
    return result


def check(value: np.ndarray, h: np.ndarray) -> None:
    if (
        value.shape != (len(h), len(share.SOURCES), 32, 32, 3)
        or value.dtype != np.float16
        or not np.all(np.abs(value) <= 2.5)
        or np.any(value[h < 13] != 0)
    ):
        raise ValueError("Outside spatial prediction range")


def run(root: Path, trial: str, groups: list[str], pin: str) -> None:
    torch.set_num_threads(1)
    home = train.folder(root, trial)
    models = load(home, pin, "mps")
    for group in groups:
        if group not in GROUPS:
            raise ValueError("Development only")
        parent = root / "unified" / group / "inputs"
        inputs = arrays.receipt(root, group, "inputs", arrays.INPUTS[group])
        folder = home / group
        folder.mkdir(exist_ok=True)
        sig = freeze(
            folder / "method.json",
            {
                "program": digest(Path(__file__)),
                "source": pin,
                "group": group,
                "inputs": arrays.INPUTS[group],
                "arms": list(models),
                "levels": list(share.LEVELS),
            },
        )
        files = {}
        for t in sorted(map(int, inputs["files"])):
            keys, x = arrays.read_file(parent, inputs, t, "features")
            s, h = keys
            arrays.training_split(t, h)
            target = folder / f"{t}.npz"
            if not target.exists():
                if shutil.disk_usage(root).free < 24 * 2**30:
                    raise RuntimeError("Research storage budget")
                z = predict(x, h, models, "mps")
                check(z, h)
                part = target.with_suffix(".part")
                with part.open("wb") as f:
                    np.savez(f, issue=t, site=s, lead=h, method=sig, z=z)
                part.replace(target)
            if s.shape != h.shape or len(set(zip(s, h, strict=True))) != len(h):
                raise ValueError("Duplicate launch")
            with np.load(target, allow_pickle=False) as d:
                if (
                    int(d["issue"]) != t
                    or str(d["method"]) != sig
                    or not np.array_equal(d["site"], s)
                    or not np.array_equal(d["lead"], h)
                ):
                    raise ValueError("Mismatched forecast")
                check(d["z"], h)
            files[str(t)] = digest(target)
        LOG.info(
            "%s positions %s",
            group,
            freeze(folder / "receipt.json", {"method": sig, "files": files}),
        )


class Sealed:
    def __init__(self, root: Path, trial: str, group: str, pin: str) -> None:
        if group not in GROUPS:
            raise ValueError("Development only")
        self.folder = train.folder(root, trial) / group
        self.rec = read(self.folder / "receipt.json", pin)
        meta = read(self.folder / "method.json", self.rec["method"])
        if (
            meta["program"] != digest(Path(__file__))
            or meta["group"] != group
            or meta["inputs"] != arrays.INPUTS[group]
            or meta["arms"] != list(share.SOURCES)
            or meta["levels"] != list(share.LEVELS)
        ):
            raise ValueError("Different spatial inventory")
        self.issues = sorted(map(int, self.rec["files"]))

    def load(self, t: int, keys: tuple | None = None) -> tuple:
        (s, h), z = arrays.read_file(self.folder, self.rec, t, "z", keys)
        check(z, h)
        return s, h, z.astype("f")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("groups", nargs="+", choices=GROUPS)
    ap.add_argument("--pin", required=True)
    a = ap.parse_args()
    run(a.root, a.trial, a.groups, a.pin)
