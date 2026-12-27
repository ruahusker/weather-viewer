"""Train comparable point, parcel-path, spatial, and combined echo models."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture import spatial_net as net
from scripts.fart_moisture import spatial_tiles as tiles
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.learn import TASK_WEIGHT

LOG = logging.getLogger(__name__)
BATCH = 64
SEEDS = (538, 2801, 17691)
EPOCHS = 14
RECORDS = {
    "train": (9253, "a8d2545da0aaaeab8c0faa0e667aebb4fd7c600de3922c5d3afc478dbf72a168"),
    "dev": (8230, "30ac4bd5b7683113fa2761410525fcabacd7e9b205493b6e00b79c0348b8282a"),
}
SIZE = 25


def code() -> dict:
    return {
        p.name: sha(p)
        for p in [
            Path(f) for f in (air.__file__, tiles.__file__, net.__file__, __file__)
        ]
    }


def tensor(x: np.ndarray, device: str) -> torch.Tensor:
    return (
        torch.from_numpy(x).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    )


@dataclass
class Cases:
    split: str
    digest: str
    profile: np.ndarray
    local: np.ndarray
    travel: np.ndarray
    labels: np.ndarray
    weight: np.ndarray
    index: np.ndarray
    names: np.ndarray

    def batch(self, i: np.ndarray | slice, device: str) -> tuple[torch.Tensor, ...]:
        return tuple(
            tensor(a[i], device) for a in (self.profile, self.local, self.travel)
        )

    def __len__(self) -> int:
        return len(self.names)


def read(root: Path, split: str, pilot: bool = False) -> Cases:
    expected, signature = RECORDS[split]
    if pilot and split != "train":
        raise ValueError("Pilot is training only")
    if pilot:
        expected = 256
    files = sorted((root / split).glob("???.npz"))
    if (not pilot and len(files) != 106) or not files:
        raise ValueError(f"Wrong location count {len(files)}")
    span = SIZE + 2 * air.CONTEXT
    fields = {
        "profile": (span, span, air.PROFILE_COUNT),
        "travel": (SIZE, SIZE, air.DRIFT_COUNT),
        "local": (SIZE, SIZE, len(air.LOCAL)),
        "labels": (SIZE, SIZE, len(net.HEADS)),
        "weight": (SIZE, SIZE),
        "cases": (3,),
    }
    tables = {
        k: np.empty(
            (expected, *shape),
            np.int64 if k == "cases" else np.uint8 if k == "weight" else np.float16,
        )
        for k, shape in fields.items()
    }
    h = hashlib.sha256()
    n = 0
    sites = []
    for path in files:
        h.update(f"{sha(path)}  {path.name}\n".encode())
        with np.load(path, allow_pickle=False) as src:
            if (
                int(src["version"]) != tiles.VERSION
                or tuple(src["code"]) != tiles.KEY
                or str(src["name"]) != path.stem
            ):
                raise ValueError(f"Identity changed {path}")
            cases = src["cases"]
            count = min(len(cases), expected - n) if pilot else len(cases)
            if (
                count <= 0
                or n + count > expected
                or not np.array_equal(cases[:, 0] + cases[:, 1], cases[:, 2])
            ):
                raise ValueError("Incorrect case alignment")
            years = (
                cases[:, 2].astype("datetime64[h]").astype("datetime64[Y]").astype(int)
                + 1970
            )
            if not np.isin(
                years, list(range(2020, 2025)) if split == "train" else [2025]
            ).all():
                raise ValueError("Incorrect split")
            sites.extend([path.stem] * count)
            for key, shape in fields.items():
                x = src[key]
                if x.shape != (len(cases), *shape) or x.dtype != tables[key].dtype:
                    raise ValueError(f"Incorrect shape or type {path} {key}")
                tables[key][n : n + count] = x[:count]
            n += count
            if pilot and n == expected:
                break
    if n != expected or (not pilot and h.hexdigest() != signature):
        raise ValueError(f"Incorrect data {n} {h.hexdigest()}")
    LOG.info("%s cases %d footprint %s", split, n, h.hexdigest())
    return Cases(
        split,
        h.hexdigest(),
        tables["profile"],
        tables["local"],
        tables["travel"],
        tables["labels"],
        tables["weight"][..., None],
        tables["cases"],
        np.array(sites),
    )


def train(
    d: Cases, mode: str, device: str, seed: int, epochs: int, batch: int
) -> tuple:
    if d.split != "train":
        raise ValueError("Cannot train on verification cases")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = net.EchoField(mode).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.00025
    )
    tasks = torch.tensor(TASK_WEIGHT, device=device).view(1, -1, 1, 1)
    history = []
    start = time.monotonic()
    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        order = rng.permutation(len(d))
        for at in range(0, len(order), batch):
            i = order[at : at + batch]
            label = tensor(d.labels[i], device)
            fraction = tensor(d.weight[i], device) / 25.0
            opt.zero_grad(set_to_none=True)
            logits = model(*d.batch(i, device))
            terms = F.binary_cross_entropy_with_logits(logits, label, reduction="none")
            loss = (terms * tasks * fraction).sum() / fraction.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(i)
        schedule.step()
        score = float(total.item() / len(d))
        if not np.isfinite(score):
            raise RuntimeError("Nonfinite training loss")
        history.append(score)
        LOG.info(
            "%s %d epoch %d/%d loss %.6f after %.2fs",
            mode,
            seed,
            epoch + 1,
            epochs,
            score,
            time.monotonic() - start,
        )
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, history


def fit(
    root: Path, modes: list[str], pilot: bool, device: str, batch: int = BATCH
) -> None:
    d = read(root, "train", pilot)
    directory = root / ("pilot" if pilot else "fits")
    directory.mkdir(exist_ok=True)
    for mode in modes:
        for seed in SEEDS[:1] if pilot else SEEDS:
            spec = {
                "mode": mode,
                "seed": seed,
                "epochs": 2 if pilot else EPOCHS,
                "batch": batch,
                "data": d.digest,
                "code": code(),
                "pilot": pilot,
                "weights": list(TASK_WEIGHT),
            }
            path = directory / f"{mode}-{seed}.pt"
            if path.exists() and not pilot:
                existing = torch.load(path, map_location="cpu", weights_only=True)
                if existing["metadata"] != spec or json.loads(
                    path.with_suffix(".json").read_bytes()
                )["sha256"] != sha(path):
                    raise ValueError(f"Changed fit {path}")
                continue
            state, history = train(d, mode, device, seed, spec["epochs"], batch)
            tmp = path.with_suffix(".part")
            torch.save({"metadata": spec, "state": state}, tmp)
            tmp.replace(path)
            path.with_suffix(".json").write_text(
                json.dumps(
                    {"metadata": spec, "history": history, "sha256": sha(path)},
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--modes", choices=net.MODES, nargs="+", default=list(net.MODES))
    a = p.parse_args()
    torch.set_num_threads(2)
    fit(a.root, a.modes, a.pilot, a.device, a.batch)
