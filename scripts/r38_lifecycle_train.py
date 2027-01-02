"""Fit five-state echo changes to measured radar over the Pacific coastal ring.

Use only the initialization channels in the atmosphere and satellite archives.
The target file contains observational labels and never supplies predictors.
Evaluate separate free integrations with and without phase changes.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from pipeline.plains import pacific_airmass as air
from pipeline.plains import pacific_front as front
from pipeline.plains import pacific_imagery as geo
from pipeline.plains import pacific_lifecycle as life
from pipeline.plains import pacific_spin as spin
from scripts.r38_windows import CENTERS, issue_hour

LOG = logging.getLogger(__name__)
S = 16


def sample_grid() -> Tensor:
    """24 km block centers for each radar, normalized to align_corners=False."""
    y, x = np.indices((S, S))
    grid = []
    for row, col in CENTERS.values():
        # 8 3-km pixels fill one training footprint. The first pixel
        # begins 64 pixels northwest of the center of each saved radar.
        i = x + (col - geo.WEST - 64) / 8
        j = y + (row - geo.NORTH - 64) / 8
        grid.append(np.stack([i, j], -1))
    g = life.normalize(torch.from_numpy(np.concatenate(grid).astype("f")))
    if not (g.abs() < 1).all():
        raise ValueError("Window outside thermodynamic grid")
    return g


def labels(
    z: np.ndarray, times: np.ndarray, ceil: np.ndarray, issue: int
) -> np.ndarray:
    if (
        z.shape != (19, len(CENTERS), 128, 128)
        or times.shape != z.shape[:2]
        or ceil.shape != times.shape
    ):
        raise ValueError("Expected 19 hourly radar labels per site")
    lag = (issue + np.arange(19))[:, None] * 3600 - times
    if np.any((times != 0) & ((lag < 0) | (lag > 1200))):
        raise ValueError("Observed label out of time")
    fields = []
    for k in life.LEVELS:
        cap = ceil[..., None, None]
        v = (times[..., None, None] != 0) & (z > -100) & ~((cap < k) & (z >= cap))
        # Keep cloudy areas with no measurable echo. Never let missing
        # observations turn into zero-echo labels.
        vals = [(v & (z >= k)), v]
        fields.extend([front.reduce(a, 8).reshape(19, -1, S) for a in vals])
    return np.rint(np.stack(fields, 1) * 64).astype("u1")


class Samples:
    def __init__(
        self, root: Path, train: bool, limit: int = 0, *, seeded: bool = False
    ) -> None:
        directory = root / "training"
        self.names = []
        self.rows = []
        for year in range(2021, 2025) if train else (2025,):
            for f in sorted((directory / "water").glob(f"{year}??????.npz")):
                ref = directory / "front" / f.name
                observation = root / "truth" / f.name
                if train and not ref.is_file():
                    ref = directory / "front-storms" / f.name
                if train and not observation.is_file():
                    observation = root / "storms/truth" / f.name
                if not observation.exists():
                    continue
                tick = issue_hour(f.stem)
                with (
                    np.load(f) as a,
                    np.load(ref) as r,
                    np.load(observation) as t,
                    np.load(directory / "winds" / f.name) as w,
                ):
                    if (
                        any(int(p["issue"]) != tick for p in (a, r, t, w))
                        or str(a["version"]) != air.VERSION
                        or str(r["version"]) != front.VERSION
                        or str(w["version"]) != spin.VERSION
                        or not np.array_equal(a["leads"], front.LEADS)
                        or not np.array_equal(r["leads"], front.LEADS)
                        or not 0 <= float(w["age"]) <= 0.2
                    ):
                        raise ValueError(f"Mismatched lifecycle archive {f.stem}")
                    # r['y'] holds future satellite observations and is never opened.
                    start = life.sensor(r["src"])
                    if seeded:
                        obs = life.measured(root / "seeds" / f.name, tick)
                        start = life.launch(r["src"], obs)
                    self.rows.append(
                        (
                            a["x"],
                            w["wind"],
                            start.astype("f2"),
                            labels(t["dbz"], t["times"], t["ceiling"], tick),
                        )
                    )
                    self.names.append(f.stem)
                if limit and len(self.names) >= limit:
                    return
        if not self.names:
            raise ValueError("No matched lifecycle examples")

    def batch(self, ids: np.ndarray, device: str) -> tuple[Tensor, ...]:
        def get(i: int) -> Tensor:
            return (
                torch.from_numpy(np.stack([self.rows[k][i] for k in ids]))
                .to(device)
                .float()
            )

        q = get(3) / 64
        mask = q[:, :, 1::2]
        return (
            get(0) / 30,
            get(1) / 128,
            get(2),
            q[:, :, ::2] / mask.clamp_min(1 / 64),
            mask,
        )


def align(state: Tensor, grid: Tensor) -> Tensor:
    s = state.flatten(0, 1)
    return life.exceedance(
        life.transport(s, grid[None].expand(len(s), -1, -1, -1))
    ).unflatten(0, (len(state), 19))


def objective(f: Tensor, y: Tensor, mask: Tensor) -> Tensor:
    w = f.new_tensor([0.65, 1.0, 2.5, 4.0])[None, None, :, None, None]
    p = f.clamp(1e-6, 1 - 1e-6)
    ce = -y * p.log() - (1 - y) * torch.log1p(-p)
    err = f - y
    pair = mask[:, 1:] * mask[:, :-1]
    delta = (err[:, 1:] - err[:, :-1]).square()
    return ((ce + err.square()) * mask * w).sum() / mask.sum().clamp_min(1) + 0.8 * (
        delta * pair * w
    ).sum() / pair.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(
    net: life.Lifecycle, data: Samples, device: str, batch: int, loc: Tensor
) -> dict:
    net.eval()
    stats = torch.zeros((2, 6, 19, 4), device=device)
    for i in range(0, len(data.rows), batch):
        x, v, t, y, m = data.batch(np.arange(i, min(len(data.rows), i + batch)), device)
        for k in range(2):
            p = align(net(x, v, t, static=k == 0), loc)
            z = torch.stack([p * y, p * p, y * y, p, y, torch.ones_like(m)])
            stats[k] += (m * z).sum((1, 4, 5))
    a = stats.cpu().numpy().astype(float)
    out = {}
    for key, s in [
        ("start", slice(0, 1)),
        ("early", slice(1, 4)),
        ("middle", slice(4, 13)),
        ("late", slice(13, 19)),
        ("total", slice(1, 19)),
    ]:
        py, pp, yy, p, y, n = np.moveaxis(a[:, :, s].sum(2), 1, 0)
        brier = (pp + yy - 2 * py) / (yy - y * y / n.clip(1)).clip(0.001)
        out[key] = {
            "relative": brier.tolist(),
            "ratio": (p / y.clip(1)).tolist(),
            "overlap": (2 * py / (pp + yy).clip(0.001)).tolist(),
        }
    out["value"] = float(
        (np.array(out["middle"]["relative"][1]) + np.array(out["total"]["relative"][1]))
        @ np.array([0.18, 0.22, 0.08, 0.02])
    )
    return out


def main() -> None:
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("name")
    arg.add_argument("--batch", type=int, default=6)
    arg.add_argument("--width", type=int, default=16)
    arg.add_argument("--epochs", type=int, default=12)
    arg.add_argument("--limit", type=int, default=0)
    arg.add_argument("--device", default="mps")
    arg.add_argument("--drop", type=float, default=0.3)
    arg.add_argument("--seeded", action="store_true")
    arg.add_argument("--drift", action="store_true")
    arg.add_argument("--tendency", action="store_true")
    opt = arg.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    torch.manual_seed(3858)
    rng = np.random.default_rng(3858)
    start = time.monotonic()
    output = opt.root / "work" / opt.name
    output.mkdir(parents=True, exist_ok=False)
    train = Samples(opt.root, True, opt.limit, seeded=opt.seeded)
    dev = Samples(opt.root, False, opt.limit, seeded=opt.seeded)
    LOG.info(
        "Training %d development %d in %.1fs",
        len(train.rows),
        len(dev.rows),
        time.monotonic() - start,
    )
    if len(train.rows) < opt.batch:
        raise ValueError("Expected at least one training batch")
    (output / "split.json").write_text(
        json.dumps({"train": train.names, "dev": dev.names})
    )
    loc = sample_grid().to(opt.device)
    net = life.Lifecycle(
        opt.width, seeded=opt.seeded, drift=opt.drift, tendency=opt.tendency
    ).to(opt.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0018)
    steps = len(train.rows) // opt.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps * opt.epochs, eta_min=0.00006
    )
    selected, best, history = 0, float("inf"), []
    for epoch in range(1, opt.epochs + 1):
        net.train()
        losses = torch.zeros((), device=opt.device)
        for i, ids in enumerate(
            rng.permutation(len(train.rows))[: steps * opt.batch].reshape(-1, opt.batch)
        ):
            x, v, t, y, m = train.batch(ids, opt.device)
            if opt.seeded:
                # Expose the same storm both with and without radar support.
                # No validity map for a future hour is ever supplied.
                keep = (rng.random(len(ids)) >= 0.2).astype("f")
                t[:, 4:] *= torch.from_numpy(keep).to(opt.device).view(-1, 1, 1, 1)
            drop = rng.random(len(ids)) < opt.drop
            if drop.any():
                keep = (
                    torch.from_numpy((~drop).astype("f"))
                    .to(opt.device)
                    .view(-1, 1, 1, 1, 1)
                )
                x[:, :, air.MICROWAVE] *= keep
            optimizer.zero_grad(set_to_none=True)
            p = align(net(x, v, t), loc)
            loss = (
                objective(p[:, 1:], y[:, 1:], m[:, 1:])
                if opt.seeded
                else objective(p, y, m)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses += loss.detach()
            if epoch == 1 and (i == 0 or (i + 1) % 25 == 0):
                LOG.info(
                    "Step %d/%d loss %.5f in %.1fs",
                    i + 1,
                    steps,
                    float(losses) / (i + 1),
                    time.monotonic() - start,
                )
        ev = evaluate(net, dev, opt.device, opt.batch, loc)
        mean = float(losses) / steps
        if not np.isfinite(mean + ev["value"]):
            raise ValueError("Unstable transport training")
        if ev["value"] < best:
            selected, best = epoch, ev["value"]
            file = output / "saving.pt"
            torch.save(
                {
                    "version": life.VERSION,
                    "air": air.VERSION,
                    "wind": spin.VERSION,
                    "width": opt.width,
                    "seeded": opt.seeded,
                    "radar": life.observations.VERSION if opt.seeded else None,
                    "drift": opt.drift,
                    "tendency": opt.tendency,
                    "epoch": epoch,
                    "model": {k: v.cpu() for k, v in net.state_dict().items()},
                },
                file,
            )
            file.replace(output / "lifecycle.pt")
        history.append({"epoch": epoch, "loss": mean, "dev": ev, "selected": selected})
        (output / "epochs.json").write_text(
            json.dumps(history, allow_nan=False, indent=2)
        )
        LOG.info(
            "Epoch %d loss %.5f mid 20 relative %.3f to %.3f area %.3f chosen %d %.1fs",
            epoch,
            mean,
            ev["middle"]["relative"][0][1],
            ev["middle"]["relative"][1][1],
            ev["middle"]["ratio"][1][1],
            selected,
            time.monotonic() - start,
        )
        if epoch >= selected + 4:
            break


if __name__ == "__main__":
    main()
