"""Train matched surface adjustments on FART 2020–24 and evaluate on 2025."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.surface_model import (
    FIELDS,
    METHODS,
    SELECT,
    Residual,
    apply,
    matrix,
)
from scripts.fart_moisture.surface_pairs import labels
from scripts.fart_moisture.surface_scores import report

LOG = logging.getLogger(__name__)
SEEDS = (713, 1917, 9504)
WIDTH = 32
BATCH = 8192


def standard(data: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip((data - center) / scale, -5.0, 5.0).astype("f", copy=False)


def fit(
    path: Path, truth: np.ndarray, method: str, dest: Path, device: str, epochs: int
) -> None:
    if path.name != "train.npz" or dest.exists() or not epochs:
        raise ValueError("Use a new experiment and the training years only")
    with np.load(path, allow_pickle=False) as z:
        years = np.unique(
            z["valid"].astype("datetime64[h]").astype("datetime64[Y]").astype(int)
            + 1970
        )
        if years.tolist() != [2020, 2021, 2022, 2023, 2024]:
            raise ValueError("Unexpected years")
    x, p = matrix(path, method)
    if p.shape != truth.shape:
        raise ValueError("Unmatched truth")
    x = x.reshape(-1, x.shape[-1])
    center = np.mean(x, axis=0, dtype=float).astype("f")
    scale = np.std(x, axis=0, dtype=float).clip(0.0001).astype("f")
    x = standard(x, center, scale)

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    y = truth[..., SELECT].reshape(-1, len(FIELDS))
    available = np.isfinite(y)
    if available.sum(0).min() < 20000:
        raise ValueError("Not enough outcomes")
    data = [
        tensor(x),
        tensor(p[..., SELECT].reshape(y.shape)),
        tensor(np.nan_to_num(y)),
        tensor(available.astype("f")),
    ]
    size = len(x)
    n = x.shape[-1]
    del x, p, y
    team = []
    log = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Residual(n, WIDTH, method).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.004)
        start = time.monotonic()
        for epoch in range(epochs):
            totals = torch.zeros((), device=device)
            for group in optimizer.param_groups:
                group["lr"] = 0.002 * (
                    0.25 + 0.75 * np.cos(np.pi * epoch / (2 * epochs)) ** 2
                )
            index = tensor(rng.permutation(size))
            for first in range(0, size, BATCH):
                ix = index[first : first + BATCH]
                cost = model.objective(*(t.index_select(0, ix) for t in data))
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                totals += cost.detach() * len(ix)
            value = totals.item() / size
            if not np.isfinite(value):
                raise ValueError("Non-finite objective")
            LOG.info(
                "%s %s epoch %s %.6f at %.2fs",
                method,
                seed,
                epoch + 1,
                value,
                time.monotonic() - start,
            )
            log.append(value)
        team.append(model.cpu().state_dict())
    with dest.with_suffix(".part").open("wb") as f:
        torch.save(
            {
                "method": method,
                "center": torch.from_numpy(center),
                "scale": torch.from_numpy(scale),
                "fields": FIELDS,
                "team": team,
                "width": WIDTH,
                "epochs": epochs,
                "seeds": SEEDS,
            },
            f,
        )
    dest.with_suffix(".part").replace(dest)
    meta = {
        "fit": sha(dest),
        "method": method,
        "last_year": 2024,
        "loss": log,
        "seeds": SEEDS,
        "width": WIDTH,
        "epochs": epochs,
        "n": size,
        "observations": available.sum(0).tolist(),
    }
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=1, allow_nan=False))


def infer(path: Path, fitfile: Path, device: str) -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads(fitfile.with_suffix(".json").read_bytes())
    if meta["fit"] != sha(fitfile) or meta["last_year"] != 2024:
        raise ValueError("Weight mismatch")
    bundle = torch.load(fitfile, map_location="cpu", weights_only=True)
    if tuple(bundle["fields"]) != FIELDS or bundle["method"] != meta["method"]:
        raise ValueError("Field mismatch")
    x, p = matrix(path, meta["method"])
    x = standard(x, bundle["center"].numpy(), bundle["scale"].numpy())
    n = x.shape[-1]
    data = x.reshape(-1, n)
    team = []
    for row in bundle["team"]:
        net = Residual(n, bundle["width"], meta["method"])
        net.load_state_dict(row)
        team.append(net.requires_grad_(False).to(device).eval())
    with torch.inference_mode():
        output = []
        for i in range(0, len(data), 32768):
            t = torch.from_numpy(np.ascontiguousarray(data[i : i + 32768])).to(device)
            output.append(torch.stack([m(t) for m in team]).mean(0).cpu().numpy())
    return p, np.concatenate(output).reshape(*p.shape[:-1], len(FIELDS))


def development(root: Path, dest: Path, methods: list[str], device: str) -> None:
    path = root / "matrices" / "dev.npz"
    with np.load(path, allow_pickle=False) as z:
        lead, valid = z["lead"], z["valid"]
    truth = labels(root, "dev")
    tests = {"base": None}
    for method in methods:
        p, raw = infer(path, dest / f"{method}.pt", device)
        tests["base"] = p
        tests[method] = apply(p, raw)
        tests[method + "_half"] = apply(p, raw, 0.5)
        LOG.info("Finished predictions %s", method)
    controls = ["base"] + (["scalar"] if "scalar" in tests else [])
    scores = report(tests, truth, valid, lead, controls, (*FIELDS, "vector"))
    (dest / "dev.json").write_text(json.dumps(scores, indent=1, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.dest.mkdir(parents=True, exist_ok=True)
    if args.train:
        obs = labels(args.root, "train")
        for arm in args.methods:
            fit(
                args.root / "matrices/train.npz",
                obs,
                arm,
                args.dest / f"{arm}.pt",
                args.device,
                args.epochs,
            )
        del obs
    if args.dev:
        development(args.root, args.dest, args.methods, args.device)
