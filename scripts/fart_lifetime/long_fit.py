"""Learn the response to a storm's environment on 2020–24 only.

We do not adjust this fit with any of the 2025 development scores.
The three variants ask whether pressure information and nonlinear responses
improve discrimination relative to local weather and time of day.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.plains import accelerator
from scripts.fart_lifetime import archive, history, physics, response, train
from scripts.fart_moisture import spatial_fit
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp

LOG = logging.getLogger(__name__)
DEV = "10919e8a9a4c4eb1fa5991963e5cef20038e4fedaa1c9a85111d1b45732f5e32"
SEED = 65309
WIDTH = 24
EPOCHS = 10
BATCH = 16384
MODES = {
    "surface": (len(physics.LOCAL), 0),
    "column": (len(physics.COLUMNS), 0),
    "storm": (len(physics.COLUMNS), WIDTH),
}


def code() -> dict:
    return archive.identity() | {
        Path(__file__).name: sha(Path(__file__)),
        "train.py": sha(Path(train.__file__)),
    }


def read(root: Path, split: str, digest: str) -> tuple[np.ndarray, ...]:
    folder = root / split
    path = folder / "receipt.json"
    if (
        split not in ("train", "dev")
        or (split == "dev") != (digest == DEV)
        or sha(path) != digest
    ):
        raise ValueError("Unknown physical data")
    meta = json.loads(path.read_bytes())
    n = int(meta["n"])
    count = history.N if split == "train" else archive.labels.COUNT
    if (
        meta["split"] != split
        or meta["signature"] != archive.identity()
        or meta["matrices"] != spatial_fit.RECORDS[split][1]
        or not 0.9 * count <= n <= count
        or bool(meta["older_scans"]) != (split == "train")
    ):
        raise ValueError("Physical training source mismatch")
    data = {}
    for k, (kind, shape) in archive.SPECS.items():
        p = folder / f"{k}.npy"
        if sha(p) != meta["files"][k]:
            raise ValueError("Changed dataset")
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        if a.shape != (count, *shape) or a.dtype != np.dtype(kind):
            raise ValueError("Unknown dimensions")
        data[k] = a[:n]
    dates = data["valid"]
    key = np.rec.fromarrays((data["site"], dates, data["lead"]))
    lo, hi = (2020, 2025) if split == "train" else (2025, 2026)
    if (
        dates.min() < timestamp(lo)
        or dates.max() >= timestamp(hi)
        or len(np.unique(key)) != n
        or not np.isin(data["lead"], history.LEADS).all()
    ):
        raise ValueError("Chronology or duplicate forecasts")
    good = data["target"][..., 0, 1] >= 20
    x = data["features"][good].astype("f")
    y = data["target"][good]
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (y[..., 0] > y[..., 1]).any()
        or np.min(y) < 0
        or np.max(y) > 25.001
    ):
        raise ValueError("Invalid conditions")
    return x, y, np.nonzero(good)[0], np.asarray(dates), np.asarray(data["lead"])


class Storm(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.size, hidden = MODES[mode]
        n = len(response.HEADS)
        self.register_buffer("origin", torch.zeros(n))
        self.register_buffer("mean", torch.zeros(self.size))
        self.register_buffer("spread", torch.ones(self.size))
        self.direct = nn.Linear(self.size, n)
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)
        self.extra = None
        if hidden:
            self.extra = nn.Sequential(
                nn.Linear(self.size, hidden),
                nn.SiLU(),
                nn.Dropout(0.12),
                nn.Linear(hidden, n, bias=False),
            )
            nn.init.zeros_(self.extra[-1].weight)

    def normalize(self, x: np.ndarray, y: np.ndarray) -> None:
        hits, total = y.sum(axis=0, dtype="d").T
        self.origin.copy_(torch.from_numpy(response.logits(hits / total)))
        self.mean.copy_(torch.from_numpy(x[:, : self.size].mean(axis=0, dtype="d")))
        self.spread.copy_(
            torch.from_numpy(x[:, : self.size].std(axis=0, dtype="d").clip(0.16))
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weather = ((x[:, : self.size] - self.mean) / self.spread).clamp(-3.5, 3.5)
        residual = self.direct(weather)
        if self.extra is not None:
            residual = residual + self.extra(weather)
        return self.origin + residual, residual


def fit(
    model: Storm, x: torch.Tensor, y: torch.Tensor, device: torch.device
) -> list[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=0.009, weight_decay=0.085)
    rng = np.random.default_rng(SEED)
    weights = torch.tensor(response.WEIGHT, device=device)
    losses = []
    for epoch in range(EPOCHS):
        start = time.monotonic()
        shuffle = rng.permutation(len(x)).astype("i4")
        group_loss = []
        for param in opt.param_groups:
            param["lr"] = 0.009 * (1.0 - 0.93 * epoch / (EPOCHS - 1))
        for i in range(0, len(x), BATCH):
            index = torch.from_numpy(shuffle[i : i + BATCH]).to(device)
            inputs = x.index_select(0, index)
            labels = y.index_select(0, index)
            opt.zero_grad(set_to_none=True)
            z, delta = model(inputs)
            loss = response.objective(z, delta, labels, weights)
            loss.backward()
            opt.step()
            group_loss.append(loss.detach() * len(index))
        losses.append(float(torch.stack(group_loss).sum().cpu()) / len(x))
        if not np.isfinite(losses[-1]):
            raise ValueError("Failed optimization")
        accelerator.thermal_backoff(time.monotonic() - start)
    return losses


def train_all(root: Path, seal: str, device: torch.device) -> None:
    signature = code()
    x, y, _, dates, _ = read(root, "train", seal)
    LOG.info("Fitting %d blocks from %d pairs", len(x), len(dates))
    X = torch.from_numpy(x).to(device)
    Y = torch.from_numpy(y).to(device)
    state = {}
    losses = {}
    dest = root / "models.npz"
    if dest.exists():
        raise FileExistsError(dest)
    for mode in MODES:
        start = time.monotonic()
        torch.manual_seed(SEED)
        model = Storm(mode)
        model.normalize(x, y)
        model = model.to(device)
        losses[mode] = fit(model, X, Y, device)
        for k, v in model.cpu().state_dict().items():
            state[f"{mode}_{k}"] = v.detach().numpy()
        LOG.info("Fit %s in %.1fs", mode, time.monotonic() - start)
    if signature != code():
        raise ValueError("Code changed during training")
    meta = {
        "data": seal,
        "signature": signature,
        "device": str(device),
        "rows": len(x),
        "pairs": len(dates),
        "utc_range": [int(dates.min()), int(dates.max())],
        "epochs": EPOCHS,
        "batch": BATCH,
        "losses": losses,
        "seed": SEED,
    }
    with dest.with_suffix(".part").open("xb") as f:
        np.savez(f, meta=json.dumps(meta, sort_keys=True, allow_nan=False), **state)
    dest.with_suffix(".part").replace(dest)
    LOG.info("Sealed models %s", sha(dest))


def load(path: Path, seal: str, mode: str) -> Storm:
    if sha(path) != seal or mode not in MODES:
        raise ValueError("Unknown long-history response")
    model = Storm(mode)
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if (
            meta["signature"] != code()
            or meta["device"] != "mps"
            or meta["utc_range"][0] < timestamp(2020)
            or meta["utc_range"][1] >= timestamp(2025)
            or meta["epochs"] != EPOCHS
            or meta["seed"] != SEED
        ):
            raise ValueError("Different history or training method")
        weights = {k: torch.from_numpy(f[f"{mode}_{k}"]) for k in model.state_dict()}
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate(root: Path, seal: str) -> None:
    x, y, idx, dates, lead = read(root, "dev", DEV)
    dest = root / "validation.npz"
    if dest.exists():
        raise FileExistsError(dest)
    metrics = {}
    for mode in MODES:
        model = load(root / "models.npz", seal, mode)
        stats = np.zeros((len(dates), len(response.HEADS), len(train.STAT)), "d")
        bins = np.zeros(
            (len(response.HEADS), len(train.BINS) - 1, len(train.STAT)), "d"
        )
        constant = model.origin.sigmoid().numpy().astype("d")
        for i in range(0, len(x), 65536):
            s = slice(i, i + 65536)
            z, _ = model(torch.from_numpy(x[s]))
            train.accumulate(
                y[s], z.sigmoid().numpy(), constant, constant, idx[s], stats, bins
            )
        metrics[mode] = stats
        metrics[f"bins_{mode}"] = bins
        LOG.info("Held year %s %s", mode, train.summary(stats[lead >= 36]))
    meta = {"data": DEV, "models": seal, "signature": code()}
    with dest.open("xb") as f:
        np.savez_compressed(
            f, meta=json.dumps(meta, sort_keys=True), valid=dates, lead=lead, **metrics
        )
    LOG.info("Sealed held year %s", sha(dest))


if __name__ == "__main__":
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "seal", help="SHA-256 of training receipt or externally pinned model file"
    )
    cli.add_argument("--test", action="store_true")
    args = cli.parse_args()
    if args.test:
        evaluate(args.root, args.seal)
    else:
        train_all(args.root, args.seal, accelerator.training_device("mps"))
