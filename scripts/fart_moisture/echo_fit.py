"""Fit and cross-check small differentiable growth and decay expressions on 2025."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture import echo_objective as loss
from scripts.fart_moisture import echo_response as net
from scripts.fart_moisture import echo_training as training
from scripts.fart_moisture import storm_fit as validation
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
RECEIPT = "5910ba44d05c96d014792d4c7126eff22896f9f877087dbf383d8618decb10b7"


def code() -> dict:
    return {
        m.name: sha(m)
        for m in (
            Path(training.__file__),
            Path(loss.__file__),
            Path(net.__file__),
            Path(__file__),
            Path(validation.__file__),
        )
    }


class Dataset:
    def __init__(self, path: Path):
        if sha(path / "manifest.json") != RECEIPT:
            raise ValueError("Unexpected echo development receipt")
        record = json.loads((path / "manifest.json").read_text())
        if (
            record["code"] != sha(Path(training.__file__))
            or tuple(record["columns"]) != training.COLUMNS
            or tuple(record["fine"]) != training.FINE
        ):
            raise ValueError("Unexpected feature code")
        self.arrays = {}
        for k, (size, dtype) in training.SIZES.items():
            file = path / (k + ".npy")
            if sha(file) != record["files"][k]:
                raise ValueError("Changed tensors")
            x = np.load(file, mmap_mode="r", allow_pickle=False)
            if x.shape != (training.COUNT, 2, *size) or x.dtype != np.dtype(dtype):
                raise ValueError("Incorrect tensor size")
            self.arrays[k] = x
        self.valid = np.asarray([r[1] for r in record["order"]])
        self.leads = np.asarray([r[2] for r in record["order"]])
        self.group = validation.group(self.valid)
        if (
            len(self.valid) != training.COUNT
            or not np.isin(self.leads, [24, 36, 48, 60]).all()
        ):
            raise ValueError("Unexpected development times")

    def batch(self, indices: np.ndarray, device: str) -> tuple:
        def tensor(k: str) -> np.ndarray:
            a = self.arrays[k]
            return a[indices].reshape(-1, *a.shape[2:])

        mask = tensor("mask")
        x = net.standardize(tensor("coarse"), mask)
        return tuple(
            torch.from_numpy(v).to(device, dtype=torch.float32)
            for v in (x, mask, tensor("pixels"), tensor("labels"))
        )


@dataclass(frozen=True)
class Settings:
    objective: str
    context: str = "flow"
    hidden: int = 0
    batch: int = 32
    epochs: int = 6
    seed: int = 52763
    rate: float = 0.016

    def __post_init__(self) -> None:
        if (
            self.objective not in loss.VARIANTS
            or self.context not in net.TAGS
            or not 4 <= self.batch <= 192
            or not 1 <= self.epochs <= 50
            or not 0.0 < self.rate < 0.2
        ):
            raise ValueError("Unsupported training settings")


def restored(path: Path) -> tuple[dict, net.Response]:
    with np.load(path, allow_pickle=False) as f:
        record = json.loads(str(f["record"]))
        cfg = Settings(**record["config"])
        if (
            record["inputs"] != RECEIPT
            or record["files"] != code()
            or record["objective"] != asdict(loss.VARIANTS[cfg.objective])
        ):
            raise ValueError("Changed model inputs")
        model = net.Response(cfg.context, cfg.hidden)
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
    return record, model.eval()


def fit(
    data: Dataset, index: int, device: str, cfg: Settings, dest: Path, steps: int = 0
) -> None:
    if index not in range(-1, validation.K) or steps < 0:
        raise ValueError("Bad fold or step count")
    if index < 0:
        train = np.arange(len(data.valid))
    else:
        train = np.flatnonzero(validation.masks(data.valid, index)[0])
    if steps and cfg.batch * steps > len(train):
        raise ValueError("Increase not allowed for bounded pilots")
    record = {
        "config": asdict(cfg),
        "fold": index,
        "inputs": RECEIPT,
        "files": code(),
        "device": device,
        "objective": asdict(loss.VARIANTS[cfg.objective]),
        "steps": steps,
        "train": len(train),
    }
    if dest.exists():
        old, _ = restored(dest)
        if any(old[k] != v for k, v in record.items()):
            raise ValueError("Different existing forecast calibration")
        return
    torch.manual_seed(cfg.seed)
    generator = np.random.default_rng(cfg.seed)
    model = net.Response(cfg.context, cfg.hidden).to(device)
    adam = torch.optim.AdamW(model.parameters(), lr=cfg.rate, weight_decay=0.07)
    t = time.monotonic()
    progress = []
    for epoch in range(cfg.epochs):
        order = generator.permutation(train)
        scale = epoch / max(cfg.epochs - 1, 1)
        tau = 2.2 - 1.1 * scale
        for param in adam.param_groups:
            param["lr"] = cfg.rate * (1.0 - 0.85 * scale)
        diag = []
        for k in range(0, len(order) - cfg.batch + 1, cfg.batch):
            if steps and k >= steps * cfg.batch:
                break
            x, mask, pixels, y = data.batch(order[k : k + cfg.batch], device)
            adam.zero_grad(set_to_none=True)
            z = model(x, mask, pixels)
            objective, terms = loss.score(z, y, tau, loss.VARIANTS[cfg.objective])
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            adam.step()
            diag.append(terms)
        summaries = torch.stack(diag).mean(0).cpu().numpy()
        if not np.isfinite(summaries).all():
            raise ValueError("Non-finite training scores")
        progress.append(summaries.tolist())
        LOG.info(
            "%s fold %d epoch %d, %d updates: %s in %.1f s",
            cfg.objective,
            index,
            epoch + 1,
            len(diag),
            summaries.round(4),
            time.monotonic() - t,
        )
    with dest.with_suffix(".part").open("wb") as fh:
        state = {k: v.cpu().detach().numpy() for k, v in model.state_dict().items()}
        if any(not np.isfinite(v).all() for v in state.values()):
            raise ValueError("Non-finite model")
        np.savez(
            fh,
            record=json.dumps(record | {"summary": progress}, allow_nan=False),
            **state,
        )
    dest.with_suffix(".part").replace(dest)
    restored(dest)
    LOG.info("Wrote %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tensor", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("objective", choices=tuple(loss.VARIANTS))
    p.add_argument("--context", choices=net.TAGS, default="flow")
    p.add_argument("--folds", nargs="+", type=int, default=list(range(validation.K)))
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--steps", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = Dataset(args.tensor)
    args.folder.mkdir(exist_ok=True, parents=True)
    config = Settings(
        args.objective, args.context, args.hidden, args.batch, args.epochs
    )
    for k in args.folds:
        fit(dataset, k, args.device, config, args.folder / f"f{k}.npz", args.steps)
