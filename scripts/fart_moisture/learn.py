"""Train matched environmental, isolated-column and transported echo forecasters.

Only 2020–24 measured composites provide training labels. All modes and
members see the same sampled pixels, weights, optimizer and training budget.
The extension weights and FART forecast components remain read-only.
"""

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
from torch import nn
from torch.nn import functional as F

from pipeline.plains.moisture_area import FIELDS as AREA_FIELDS
from pipeline.plains.moisture_echo import (
    ADIABATIC,
    AREA_MODES,
    BASE_MODES,
    CORE_FIELDS,
    INPUT_NAMES,
    LIFT_FIELDS,
    MODES,
    NO_TRANSPORT,
    WATER_FIELDS,
    WITH_HISTORY,
    Calibration,
    restrict,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.samples import PLAN_HASH, TRAIN, plan

LOG = logging.getLogger(__name__)
SEEDS = (2107, 9634, 3571)
TASK_WEIGHT = (0.65, 1.5, 3.0, 5.0, 0.15, 0.3, 0.6, 0.9)


@dataclass
class Matrix:
    x: np.ndarray
    y: np.ndarray
    area: np.ndarray
    year: np.ndarray
    lead: np.ndarray
    report: dict

    def features(self, mode: str, mask: np.ndarray) -> np.ndarray:
        core = len(CORE_FIELDS)
        x = self.x[mask, : len(INPUT_NAMES)].astype(np.float32)
        offset = len(INPUT_NAMES) + len(WATER_FIELDS)
        if mode in NO_TRANSPORT:
            x[:, core:] = self.x[mask, len(INPUT_NAMES) : offset]
        if mode in ADIABATIC:
            if not self.report.get("thermal"):
                raise ValueError("Missing thermal predictors")
            x[:, core:] = self.x[
                mask, -(len(AREA_FIELDS) + len(WATER_FIELDS)) : -len(AREA_FIELDS)
            ]
        if mode in WITH_HISTORY:
            stop = offset + len(LIFT_FIELDS)
            x = np.column_stack((x, self.x[mask, offset:stop])).astype(
                np.float32, copy=False
            )
            if mode in AREA_MODES:
                if mode in NO_TRANSPORT:
                    stop += len(AREA_FIELDS)
                extra = (
                    self.x[mask, -len(AREA_FIELDS) :]
                    if mode in ADIABATIC
                    else self.x[mask, stop : stop + len(AREA_FIELDS)]
                )
                x = np.column_stack((x, extra))
        return restrict(x, mode)


def load(
    root: Path,
    split: str,
    per_site: int = 64,
    *,
    lifting: bool = False,
    area: bool = False,
    thermal: bool = False,
) -> Matrix:
    """Draw independently of intensities, stratified by launch and radar."""
    if split not in ("train", "dev"):
        raise ValueError("Training cannot read the test sets")
    target = root / "learning" / split
    batches = []
    info = []
    rng = np.random.default_rng(8234)
    digest = hashlib.sha256()
    roster = plan(root, split)
    for name, items in roster.items():
        file = target / f"{name}.npz"
        fitting_hash = sha(file)
        digest.update(bytes.fromhex(fitting_hash))
        with np.load(file, allow_pickle=False) as f:
            x, y, n, meta = f["x"], f["y"], f["area"], f["cases"]
            if (
                x.shape != (len(n), len(INPUT_NAMES) + len(WATER_FIELDS))
                or y.shape != (len(n), 8)
                or len(items) != len(meta)
                or len(n) != meta[:, 2].sum()
                or not np.isfinite(x).all()
                or not np.isfinite(y).all()
                or y.min() < 0
                or y.max() > 1
            ):
                raise ValueError(f"Damaged learning block at {file}")
            info.extend(f["checks"])
            selected = []
            row = 0
            for (valid, h, length), (job, _) in zip(meta, items, strict=True):
                if (
                    valid != job["valid"]
                    or h != job["lead"]
                    or (split == "train" and job["year"] not in TRAIN)
                ):
                    raise ValueError("Wrong fitting year or launch")
                take = rng.choice(length, min(per_site, length), replace=False)
                selected.append(
                    np.column_stack(
                        (
                            row + take,
                            np.full(len(take), job["year"]),
                            np.full(len(take), h),
                        )
                    )
                )
                row += length
            idx, year, lead = np.concatenate(selected).T
            row_x = x[idx]
            variants = []
            if lifting or area:
                variants.append(("lifting", LIFT_FIELDS, 1))
            if area:
                variants.append(("areal", AREA_FIELDS, 2))
            if thermal:
                variants.append(("parcel", WATER_FIELDS + AREA_FIELDS, 1))
            for key, fields, width in variants:
                extra = root / key / split / f"{name}.npz"
                digest.update(bytes.fromhex(sha(extra)))
                with np.load(extra, allow_pickle=False) as block:
                    if (
                        str(block["source"]) != fitting_hash
                        or tuple(block["names"]) != fields
                    ):
                        raise ValueError("Inconsistent fitting cache")
                    shifted = block["x"]
                    if (
                        shifted.shape != (len(x), len(fields) * width)
                        or not np.isfinite(shifted).all()
                    ):
                        raise ValueError("Mismatched pressure-level inputs")
                    row_x = np.column_stack((row_x, shifted[idx]))
            batches.append(
                (row_x, y[idx], n[idx], year.astype("i2"), lead.astype("i2"))
            )
    a, b, c, yr, h = [np.concatenate(col) for col in zip(*batches, strict=True)]
    report = {
        "split": split,
        "thermal": thermal,
        "hash": digest.hexdigest(),
        "roster": PLAN_HASH["main"],
        "sites": len(batches),
        "cases": len(info),
        "rows": len(a),
        "max_relative_error": float(np.max(np.array(info)[:, 0])),
        "max_cfl": float(np.max(np.array(info)[:, 1])),
        "min_water": float(np.min(np.array(info)[:, 2])),
        "target": np.average(b.astype(float), axis=0, weights=c).tolist(),
    }
    LOG.info("%s", report)
    return Matrix(a, b.astype("f"), c.astype("f"), yr, h, report)


def scores(p: np.ndarray, y: np.ndarray, n: np.ndarray) -> dict:
    p = p.clip(1.0e-6, 1 - 1.0e-6).astype(float)
    y = y.astype(float)

    def mean(x: np.ndarray) -> np.ndarray:
        return np.average(x, axis=0, weights=n)

    return {
        "fraction_mse": mean((p - y) ** 2).tolist(),
        "observed": mean(y).tolist(),
        "forecast": mean(p).tolist(),
        "brier": mean(p * p + (1.0 - 2.0 * p) * y).tolist(),
        "log_loss": -float(
            (mean(np.log(p) * y + np.log1p(-p) * (1 - y)) * TASK_WEIGHT).sum()
        ),
    }


def evaluate(cal: Calibration, d: Matrix, mask: np.ndarray) -> dict:
    x = d.features(cal.mode, mask)
    prob = np.vstack([cal.predict(x[i : i + 16384]) for i in range(0, len(x), 16384)])
    y, n, h = d.y[mask], d.area[mask], d.lead[mask]
    out = {"all": scores(prob, y, n)}
    for lead in [13, 24, 36, 48, 60]:
        sel = h == lead
        if np.any(sel):
            out[str(lead)] = scores(prob[sel], y[sel], n[sel])
    return out


def fit(
    d: Matrix, mask: np.ndarray, mode: str, args: argparse.Namespace
) -> Calibration:
    x = d.features(mode, mask)
    mean = x.mean(0, dtype=float).astype("f")
    invscale = (1.0 / np.maximum(x.std(0, dtype=float), 0.01)).astype("f")
    x -= mean
    x *= invscale
    np.clip(x, -6, 6, out=x)
    device = torch.device(args.device)
    base = torch.from_numpy(x).to(device)
    labels = torch.from_numpy(d.y[mask]).to(device)
    weight = torch.from_numpy(d.area[mask, None] / 25.0).to(device)
    importance = torch.tensor(TASK_WEIGHT, device=device)
    prior = torch.logit(labels.mean(0).clamp(0.001, 0.999))
    cal = Calibration(mode, mean, invscale, [])
    for seed in SEEDS[: args.members]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        width = args.width
        net = nn.Sequential(
            nn.Linear(x.shape[1], width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 8),
        ).to(device)
        with torch.no_grad():
            net[-1].bias.copy_(prior)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
        step = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, args.epochs, eta_min=0.0003
        )
        start = time.monotonic()
        for epoch in range(args.epochs):
            order = torch.from_numpy(rng.permutation(len(x))).to(device)
            total = torch.zeros((), device=device)
            for idx in order.split(args.batch):
                logits = net(base.index_select(0, idx))
                loss = F.binary_cross_entropy_with_logits(
                    logits, labels.index_select(0, idx), reduction="none"
                )
                loss = (loss * weight.index_select(0, idx) * importance).sum() / len(
                    idx
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total += loss.detach() * len(idx)
            step.step()
            if epoch in (0, args.epochs - 1) or (epoch + 1) % 5 == 0:
                LOG.info(
                    "%s %d epoch %d/%d loss %.5f in %.2fs",
                    mode,
                    seed,
                    epoch + 1,
                    args.epochs,
                    float(total.item() / len(x)),
                    time.monotonic() - start,
                )
        cpu = net.cpu().eval()
        parameters = []
        for layer in (cpu[0], cpu[3], cpu[5]):
            parameters.extend(
                [
                    layer.weight.detach().numpy().T.copy(),
                    layer.bias.detach().numpy().copy(),
                ]
            )
        cal.members.append(parameters)
        with torch.inference_mode():
            expected = torch.sigmoid(cpu(torch.from_numpy(x[:4096]))).numpy()
        expected[:, :4] = np.minimum.accumulate(expected[:, :4], axis=1)
        expected[:, 4:] = np.maximum(
            expected[:, :4], np.minimum.accumulate(expected[:, 4:], axis=1)
        )
        actual = Calibration(
            mode, np.zeros_like(mean), np.ones_like(mean), [parameters]
        ).predict(x[:4096])
        np.testing.assert_allclose(expected, actual, rtol=1e-4, atol=2e-6)
        del cpu, net, opt, step
    return cal


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=MODES, default=list(BASE_MODES), nargs="+")
    p.add_argument("--members", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--sample", type=int, default=64)
    p.add_argument(
        "--early", action="store_true", help="Use 2024 for an internal trial"
    )
    p.add_argument(
        "--score", action="store_true", help="Score frozen fits on development"
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    lifting = bool(set(a.mode).intersection(WITH_HISTORY))
    area = bool(set(a.mode).intersection(AREA_MODES))
    thermal = bool(set(a.mode).intersection(ADIABATIC))
    if a.score:
        matrix = load(a.root, "dev", lifting=lifting, area=area, thermal=thermal)
        report = {"source": matrix.report}
        for key in a.mode:
            model = Calibration.load(a.out / f"{key}.npz", key)
            result = evaluate(model, matrix, matrix.year == 2025)
            report[key] = result
            LOG.info("%s development %s", key, result["all"])
        (a.out / "dev.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return
    data = load(a.root, "train", a.sample, lifting=lifting, area=area, thermal=thermal)
    train = data.year <= (2023 if a.early else 2024)
    for key in a.mode:
        dest = a.out / f"{key}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        model = fit(data, train, key, a)
        report = {
            "mode": key,
            "fit": data.report,
            "seeds": SEEDS[: a.members],
            "epochs": a.epochs,
            "width": a.width,
            "batch": a.batch,
            "device": a.device,
            "last_year": int(data.year[train].max()),
        }
        if a.early:
            report["held_out"] = evaluate(model, data, ~train)
            LOG.info("%s check %s", key, report["held_out"]["all"])
        model.save(dest)
        report["sha256"] = sha(dest)
        (a.out / f"{key}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        assert Calibration.load(dest, key).mode == key


if __name__ == "__main__":
    main()
