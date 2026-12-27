"""Broad rain-band forecasts from observed station and sounding history only.

The forecast is spatial and temporal. One readout every 12 hours supervises
four distinct 3-hour rainfall windows. Train on measurements in 2014-24 and
assess calibration on 2025. There is no input path for external forecasts.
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
from torch.nn import functional as F

from scripts.fart_analysis import band_data as data
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)
M = len(data.CENTERS)
K = data.YCOUNT
W = 40
SEEDS = (1519, 9413, 33691)
EPOCHS = 14
BATCH = 48
# The subsample offset rotates every epoch. Consecutive examples share most
# targets, so spread training time over more independent weather episodes.
STRIDE = 3
BIASES = (-2.2, -2.95, -4.65, -5.10, -4.1, -1.6)
WEIGHTS = (0.85, 1.0, 1.45, 0.85, 0.35, 0.18)
NINPUT = data.SFC * 4 + data.SONDE * 2 + 7
OFFSET = np.array((0, 1, 2, 4))


def extras(ts: np.ndarray) -> np.ndarray:
    y, x = np.indices(data.SHAPE, dtype="f")
    a = 2 * np.pi * ts / (24 * 365.2425)
    d = 2 * np.pi * ts / 24
    age = (ts - data.BALLOON_LAG) % 12
    t = np.stack((np.sin(a), np.cos(a), np.sin(d), np.cos(d), (age - 5.5) / 6), 1)
    r = np.empty((len(ts), *data.SHAPE, 7), "f2")
    r[..., 0] = (x - 24) / 20
    r[..., 1] = (y - 25) / 14
    r[..., 2:] = t[:, None, None]
    return r


def join(surface: np.ndarray, high: np.ndarray, ts: np.ndarray) -> np.ndarray:
    def stack(x: np.ndarray) -> np.ndarray:
        return x.transpose(0, 2, 3, 1, 4).reshape(len(ts), *data.SHAPE, -1)

    out = np.concatenate([stack(surface), stack(high), extras(ts)], -1)
    if out.shape != (len(ts), *data.SHAPE, NINPUT):
        raise ValueError("Input fields")
    return out


def batch(x: np.ndarray, device: str) -> torch.Tensor:
    return (
        torch.from_numpy(x).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    )


def calendar(times: np.ndarray, start: int, end: int) -> tuple:
    i = np.arange(12, len(times) - M + 1)
    t = times[i]
    s = t[:, None] - data.LAGS
    u = (t - data.BALLOON_LAG) // 12
    loc = u[:, None] - [0, 1] - start // 12
    if (
        np.any(s != times[i[:, None] - OFFSET])
        or loc.min() < 0
        or np.any((loc + start // 12) * 12 + data.BALLOON_LAG > t[:, None])
        or np.any(t + 60 >= end)
        or not np.array_equal(times[i + M - 1] + 3, t + 60)
    ):
        raise ValueError(
            "Input includes future reports or verification crosses a boundary"
        )
    return i, loc


class Dataset:
    def __init__(self, root: Path, years: tuple):
        if not set(years) <= set(data.YEARS) and years != (2025,):
            raise ValueError("Never mix verification into training")
        low = []
        high = []
        hist = []
        flight = []
        hit = []
        count = []
        dates = []
        lo = hi = 0
        self.receipts = {}
        for year in years:
            d = root / "band" / str(year)
            meta = data.check(d)
            if meta["year"] != year:
                raise ValueError("Incorrect case time")
            self.receipts[str(year)] = digest(d / "receipt.json")
            x, y, h, n, t = (
                np.load(d / f"{k}.npy", mmap_mode="r")
                for k in ("low", "high", "hits", "count", "times")
            )
            i, j = calendar(t, meta["start"], meta["end"])
            if len(i) != meta["case_times"]:
                raise ValueError("Unexpected case count")
            hist.append(i + lo)
            flight.append(j + hi)
            dates.append(t[i])
            low.append(x)
            high.append(y)
            hit.append(h)
            count.append(n)
            lo += len(x)
            hi += len(y)
        self.t, self.s, self.u, self.x, self.y, self.h, self.n = (
            np.concatenate(q) for q in (dates, hist, flight, low, high, hit, count)
        )
        self.training = years == data.YEARS
        LOG.info("Prepared %d launches of %s", len(self.t), years)

    def arrays(self, i: np.ndarray) -> tuple:
        s = self.s[i]
        q = join(self.x[s[:, None] - OFFSET], self.y[self.u[i]], self.t[i])
        future = s[:, None] + np.arange(M)
        return q, self.h[future], self.n[future]


class Layer(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(5, W)
        self.a = nn.Conv2d(W, W, 3, padding=dilation, dilation=dilation)
        self.b = nn.Conv2d(W, W, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(F.silu(self.a(self.norm(x))))


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(
            nn.Conv2d(NINPUT, 64, 1),
            nn.SiLU(),
            nn.Conv2d(64, W, 3, padding=1),
            Layer(1),
            Layer(2),
        )
        self.clock = nn.Parameter(torch.randn((5, W, 1, 1)) * 0.09)
        self.advance = nn.Sequential(Layer(1), Layer(2), Layer(1))
        self.read = nn.Sequential(
            nn.GroupNorm(5, W), nn.Conv2d(W, 48, 1), nn.SiLU(), nn.Conv2d(48, 4 * K, 1)
        )
        with torch.no_grad():
            self.read[-1].bias.copy_(torch.tensor(BIASES).repeat(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.start(x)
        blocks = []
        for k in range(5):
            h = self.advance(h + self.clock[k : k + 1])
            blocks.append(self.read(h))
        z = torch.cat(blocks, dim=1)
        return z.reshape(len(x), M, K, *data.SHAPE).permute(0, 1, 3, 4, 2)


def meta(root: Path, seed: int) -> dict:
    return {
        "data": {str(y): digest(root / f"band/{y}/receipt.json") for y in data.YEARS},
        "seed": seed,
        "files": [digest(Path(__file__)), digest(Path(data.__file__))],
        "epochs": EPOCHS,
        "batch": BATCH,
        "stride": STRIDE,
        "weights": list(WEIGHTS),
    }


def train(samples: Dataset, device: str, seed: int) -> tuple:
    if not samples.training:
        raise ValueError("Training on evaluation data")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Forecast().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.025)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=0.00025)
    w = torch.tensor(WEIGHTS, device=device)
    # Keep the product of probabilities and denominators in single precision.
    begin = time.monotonic()
    curve = []
    for epoch in range(EPOCHS):
        net.train()
        order = rng.permutation(
            np.arange((epoch + seed) % STRIDE, len(samples.t), STRIDE)
        )
        total = torch.zeros((), device=device)
        for j in range(0, len(order), BATCH):
            i = order[j : j + BATCH]
            x, h, n = samples.arrays(i)
            a, b = (
                torch.from_numpy(v).to(device=device, dtype=torch.float32)
                for v in (h, n)
            )
            opt.zero_grad(set_to_none=True)
            logits = net(batch(x, device))
            # Binomial log score for all hours and reporting stations.
            loss = ((b * F.softplus(logits) - a * logits) * w).sum() / b[
                ..., 0
            ].sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(i)
            if j == 0 and epoch == 0:
                LOG.info(
                    "First GPU batch %s %s %.1fs",
                    seed,
                    device,
                    time.monotonic() - begin,
                )
        lr.step()
        score = total.item() / len(order)
        if not np.isfinite(score):
            raise ValueError("Invalid training loss")
        curve.append(score)
        LOG.info(
            "%d epoch %d/%d loss %.7f %.1fs",
            seed,
            epoch + 1,
            EPOCHS,
            score,
            time.monotonic() - begin,
        )
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}, curve


def load(root: Path, seed: int, device: str) -> tuple:
    f = root / "band" / f"bands-{seed}.pt"
    record = json.loads(f.with_suffix(".json").read_text())
    if record["sha"] != digest(f) or record["meta"] != meta(root, seed):
        raise ValueError("Unrecognized neural weights")
    model = Forecast()
    model.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    return model.requires_grad_(False).eval().to(
        device=device, memory_format=torch.channels_last
    ), record["sha"]


@torch.inference_mode()
def forecast(nets: list, x: np.ndarray, device: str) -> np.ndarray:
    q = batch(x, device)
    p = torch.stack([model(q).sigmoid() for model in nets]).mean(0)
    return p.cpu().numpy()


@torch.inference_mode()
def evaluate(root: Path, seeds: list, device: str) -> None:
    d = Dataset(root, (2025,))
    nets, hashes = zip(*(load(root, s, device) for s in seeds), strict=True)
    stats = np.zeros((M, K, 4))
    for j in range(0, len(d.t), BATCH):
        i = np.arange(j, min(j + BATCH, len(d.t)))
        x, h, n = d.arrays(i)
        p = forecast(nets, x, device)
        e = p * p * n + (1.0 - 2.0 * p) * h
        stats += np.stack(
            [v.sum(axis=(0, 2, 3), dtype=float) for v in (n, h, n * p, e)], -1
        )
    for l, u in [(0, 4), (4, 12), (12, 20)]:
        n, h, r, s = stats[l:u].sum(0).T
        print_data = np.stack([h / n, r / n, s / n, 1 - s / (h * (1 - h / n))], -1)
        LOG.info(
            "F%02d-%02d occurrence and rain %s",
            3 * l + 1,
            3 * u,
            print_data[:2].tolist(),
        )
    LOG.info(
        "Forecast check %s",
        freeze(
            root / "band" / ("scores-" + "-".join(map(str, seeds)) + ".json"),
            {"stats": stats.tolist(), "train": hashes, "development": d.receipts},
        ),
    )


def run(root: Path, seeds: list, device: str) -> None:
    d = None
    for seed in seeds:
        f = root / "band" / f"bands-{seed}.pt"
        if f.exists():
            load(root, seed, device)
            continue
        if d is None:
            d = Dataset(root, data.YEARS)
        state, curve = train(d, device, seed)
        tmp = f.with_suffix(".part")
        torch.save(state, tmp)
        freeze(
            f.with_suffix(".json"),
            {"meta": meta(root, seed), "curve": curve, "sha": digest(tmp)},
        )
        tmp.replace(f)
    del d
    evaluate(root, seeds, device)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.root, a.seeds, a.device)
