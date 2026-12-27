"""Learn how much information the moist dynamics add before generating late echoes.

Fit same-sized networks with and without the new fields. Forecast the measured
fraction of a 15 km box at 20 and 35 dBZ. Hold out complete weather periods,
including every site and lead that verifies in each period. No 2026 inputs.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_analysis import (
    development,
    ingredients,
    moist,
    moist_archive,
    resolution,
)
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture.diagnostics import SUBSET

LOG = logging.getLogger(__name__)
BASE = "9e4f1951bf0a54ca58659e87a97fe9b5dc02e12ef788a5843a15fdf3b2389fce"
OBS = "be380f0bf2470edf4fc2afa45a9c64d7c8f27012673d5599a177588548f73455"
N_BASE = 40
N_FULL = 52
MODEL = ("columns", "moist")
SEEDS = (77, 490)
EPOCHS = 7
N_FOLDS = 3


def open_physics(root: Path, tag: str) -> tuple:
    folder = root / "moist" / tag
    meta = read(folder / "method.json")
    pin = digest(folder / "method.json")
    if (
        meta["solver"] != digest(moist.SOURCE)
        or meta["code"] != digest(Path(moist_archive.__file__))
        or meta["input"] != resolution.DEV
        or meta["schedule"] != "all"
        or meta["columns"] != [*moist.SAVED, "support"]
    ):
        raise ValueError("Unrecognized solver")
    groups = resolution.groups(root, 2025)
    out = {}
    receipts = {}
    for j in range(meta["total"]):
        report = folder / f"receipt-{j}.json"
        rec = read(report)
        if rec["method"] != pin:
            raise ValueError("unsealed study")
        receipts[report.name] = digest(report)
        for t, sig in rec["files"].items():
            path = folder / f"{t}.npz"
            if digest(path) != sig:
                raise ValueError("Pressure input changed")
            with np.load(path, allow_pickle=False) as f:
                x = f["x"]
                pairs = list(zip(f["site"].tolist(), f["lead"].tolist(), strict=True))
                if (
                    str(f["pin"]) != pin
                    or int(f["issue"]) != int(t)
                    or pairs != groups[int(t)]
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("Bad physical time")
                for i, (site, h) in enumerate(pairs):
                    key = (site, int(t), h)
                    if key in out:
                        raise ValueError("Repeated storm")
                    out[key] = x[i]
    if len(out) != sum(len(v) for v in groups.values()):
        raise ValueError("Missing physical data")
    return out, receipts


def base_fields(a: dict) -> np.ndarray:
    v = np.moveaxis(a["surface"].astype("f"), -1, 0)
    # These are pressure, surface and original FART probabilities available
    # before sharpening. No rendered echo or measured radar input.
    pop, rate, th, t, d, u, w, _t850, t500, _shear, rh, omega, p20, p35 = v
    # Some 700 hPa levels lie below terrain. Their two missing fields
    # supply zero standardized increments and a presence flag. The archive
    # has no validity flag for 850 hPa, so omit its temperature and shear.
    present = np.isfinite(rh) & np.isfinite(omega)
    b = a["bands"].astype("f")
    c = a["prob"].astype("f")
    return np.concatenate(
        (
            np.stack(
                (
                    pop * 3,
                    np.log1p(200 * np.maximum(rate, 0)),
                    th * 6,
                    (t - 55) / 30,
                    (t - d) / 18,
                    u / 12,
                    w / 12,
                    np.hypot(u, w) / 18,
                    (t500 + 15) / 15,
                    present.astype("f"),
                    np.where(present, (rh - 55) / 35, 0.0),
                    np.where(present, omega, 0.0),
                    p20 * 4,
                    p35 * 10,
                    c[..., 0] * 2,
                    c[..., 1] * 4,
                    c[..., 2] * 10,
                    b[:, 1, ..., 1] * 4,
                    (b[:, 2, ..., 1] - b[:, 0, ..., 1]) * 7,
                    np.broadcast_to((a["lead"][:, None, None] - 36) / 24, t.shape),
                ),
                axis=-1,
            ),
            a["layers"].astype("f"),
        ),
        axis=-1,
    ).astype("f")


def physics_fields(v: np.ndarray) -> np.ndarray:
    rain, cond, evap, lift, cloud, falling, dp, energy, water, turn, den = np.moveaxis(
        v, -1, 0
    )
    # Keep missing edge predictions neutral. No local radar coverage flag.
    z = np.stack(
        (
            np.log1p(25 * rain),
            np.log1p(25 * cond),
            np.log1p(25 * evap),
            lift * 30,
            np.log1p(50 * cloud),
            np.log1p(50 * falling),
            dp / 5,
            np.log1p(energy / 200),
            np.log1p(25 * water),
            turn * 8,
            np.tanh(10 * (cond - evap)),
            np.log1p(100 * np.maximum(cond - water, 0)),
        ),
        axis=-1,
    )
    return z * np.clip(den[..., None], 0, 1)


def aggregate(y: np.ndarray) -> np.ndarray:
    if y.shape != (128, 128):
        raise ValueError("Missing verifying grid")
    obs = np.stack((y >= 20, y >= 35, np.isfinite(y)), axis=-1).astype("f")
    box = cv2.boxFilter(
        obs, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT
    )[SUBSET]
    box[..., :2] /= np.maximum(1, box[..., 2:])
    box[..., 2] = np.where(box[..., 2] >= 15, box[..., 2] / 25, 0.0)
    return box


def block(t: np.ndarray) -> np.ndarray:
    # Adjacent flights on the same launch day stay together. The first three
    # months in each quarter interleave to cover changing weather regimes.
    d = issues(2025).reshape(-1, 6)[:, 0] // 24
    lookup = {int(day): j for j, day in enumerate(d)}
    return np.array([lookup[int(k) // 24] for k in t])


def prepare(root: Path, tag: str) -> dict:
    extras, receipts = open_physics(root, tag)
    source = ingredients.source(root, 2025)
    label = ingredients.records(root, 2025) / "labels/receipt.json"
    if digest(source / "receipt.json") != BASE or digest(label) != OBS:
        raise ValueError("Unsealed 2025 cases")
    records = read(source / "receipt.json")
    labels = {k: aggregate(y) for k, y in development.read(root).items()}
    recipe = {
        "input": BASE,
        "measurements": OBS,
        "dynamics": receipts,
        "code": digest(Path(__file__)),
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "groups": N_FOLDS,
        "modes": MODEL,
        "blocks": "24 dates in 2025, modulo 3 on launch date index",
        "task": "15 km fractional 20/35 dBZ coverage before the generator",
    }
    destination = root / "moist" / tag / "learn"
    destination.mkdir(exist_ok=True)
    pin = freeze(destination / "method.json", recipe)
    xs, ys, names, leads, valid, keys = [], [], [], [], [], []
    begin = time.monotonic()
    for i, k in enumerate(sorted(records["files"])):
        f = ingredients.rain.read(
            source / k,
            records["files"][k],
            records["manifest"],
            ("lead", "name", "valid", "coarse", "surface", "layers", "prob", "bands"),
        )
        z = []
        target = []
        for s, h, t in zip(f["name"], f["lead"], f["valid"], strict=True):
            z.append(extras.pop((str(s), int(t - h), int(h))))
            target.append(labels.get((str(s), int(t)), np.zeros((25, 25, 3), "f")))
        a = np.concatenate((base_fields(f), physics_fields(np.stack(z))), axis=-1)
        mask = f["coarse"][..., None]
        if not np.isfinite(a).all() or a.shape != (len(z), 25, 25, N_FULL):
            raise ValueError("Bad predictor dimensions")
        xs.append(np.where(mask, a, 0).clip(-5, 5).astype("f2"))
        ys.append(np.where(mask, np.stack(target), 0))
        names.extend(f["name"])
        keys.extend([k] * len(z))
        leads.extend(f["lead"])
        valid.extend(f["valid"])
        if i % 180 == 0:
            LOG.info("Forecasts %d %.1fs", i, time.monotonic() - begin)
    if extras:
        raise ValueError("Unpaired temperatures")
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    v = np.asarray(valid)
    h = np.asarray(leads)
    groups = block(v - h)
    if (
        len(x) != 11664
        or len(set(groups)) != 24
        or len(set(zip(names, v, h, strict=True))) != len(x)
    ):
        raise ValueError("Incomplete development calendar")
    return {
        "x": x,
        "y": y,
        "site": np.array(names),
        "lead": h,
        "valid": v,
        "group": groups,
        "key": np.asarray(keys),
        "pin": pin,
    }


def folds(a: dict, k: int) -> tuple:
    held = a["group"] % N_FOLDS == k
    tr, te = np.flatnonzero(~held), np.flatnonzero(held)
    v1, v2 = a["valid"][tr], a["valid"][te]
    if not len(tr) or not len(te) or set(v1) & set(v2):
        raise ValueError("Overlapping verifying hours")
    return tr, te


def model() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(N_FULL, 24, 1),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 2, 1),
    )


def predict(a: dict, mode: str, device: str, folder: Path) -> np.ndarray:
    data = a["x"].astype("f")
    if mode == "columns":
        data[..., N_BASE:] = 0
    x = torch.from_numpy(data).permute(0, 3, 1, 2).to(device)
    y = torch.from_numpy(a["y"]).permute(0, 3, 1, 2).to(device)
    prior = torch.tensor([5.0, 15.0], device=device)[None, :, None, None]
    pred = np.full((*a["x"].shape[:-1], 2), np.nan, "f")
    for k in range(N_FOLDS):
        train, test = folds(a, k)
        result = []
        for seed in SEEDS:
            torch.manual_seed(seed + k * 101)
            rng = np.random.default_rng(seed + k * 101)
            net = model().to(device, memory_format=torch.channels_last)
            dest = folder / f"{mode}-{k}-{seed}.pt"
            if dest.is_file():
                bundle = torch.load(dest, weights_only=True, map_location="cpu")
                if bundle["method"] != a["pin"] or bundle["name"] != dest.name:
                    raise ValueError("Stale network")
                net.load_state_dict(bundle["state"])
            else:
                optimizer = torch.optim.AdamW(
                    net.parameters(), lr=0.003, weight_decay=0.03
                )
                for epoch in range(EPOCHS):
                    if epoch == 5:
                        optimizer.param_groups[0]["lr"] = 0.001
                    for ids in np.array_split(
                        rng.permutation(train), int(np.ceil(len(train) / 96))
                    ):
                        ix = torch.as_tensor(ids, device=device)
                        obs = y.index_select(0, ix)
                        logits = net(x.index_select(0, ix))
                        loss = F.binary_cross_entropy_with_logits(
                            logits, obs[:, :2], pos_weight=prior, reduction="none"
                        )
                        flag = obs[:, 2:]
                        cost = (loss * flag).sum() / (flag.sum().clamp_min(1) * 2)
                        optimizer.zero_grad(set_to_none=True)
                        cost.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                        optimizer.step()
                torch.save(
                    {"name": dest.name, "method": a["pin"], "state": net.state_dict()},
                    dest.with_suffix(".part"),
                )
                dest.with_suffix(".part").replace(dest)
            net.eval()
            with torch.no_grad():
                value = torch.cat(
                    [
                        torch.sigmoid(
                            net(x.index_select(0, torch.as_tensor(ids, device=device)))
                            - prior.log()
                        )
                        for ids in np.array_split(test, int(np.ceil(len(test) / 128)))
                    ]
                )
                result.append(value.permute(0, 2, 3, 1).cpu().numpy())
        pred[test] = np.mean(result, axis=0)
        LOG.info("%s validation group %d %d maps", mode, k, len(test))
    if not np.isfinite(pred).all():
        raise ValueError("Bad forecast output")
    return pred


def evaluate(a: dict, pred: np.ndarray) -> dict:
    y = a["y"]
    e = (pred - y[..., None, :2]) ** 2 * y[..., None, 2:]
    mse = e.sum((1, 2), dtype="d")
    w = y[..., 2].sum((1, 2), dtype="d")
    reports = {}
    for name, m in (("early", a["lead"] < 36), ("late", a["lead"] >= 36)):
        grouped = np.eye(24)[a["group"][m]].T
        if not np.all(grouped @ w[m] > 0):
            raise ValueError("Unrepresented dates")
        stats = np.einsum("di,ijk->djk", grouped, mse[m])
        draws = np.random.default_rng(782).multinomial(24, [1 / 24] * 24, 8000)
        random = (
            np.einsum("rd,djk->rjk", draws, stats)
            / (draws @ (grouped @ w[m]))[:, None, None]
        )
        means = stats.sum(0) / w[m].sum()
        reports[name] = {
            "mean": means.tolist(),
            "change": (means[1] - means[0]).tolist(),
            "interval": np.percentile(
                random[:, 1] - random[:, 0], [2.5, 97.5], axis=0
            ).T.tolist(),
        }
    return reports


def run(root: Path, tag: str, device: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    a = prepare(root, tag)
    folder = root / "moist" / tag / "learn"
    out = folder / "validation.npz"
    p = np.stack([predict(a, k, device, folder) for k in MODEL], axis=-2)
    if not out.exists():
        with out.with_suffix(".temp").open("wb") as f:
            np.savez(f, **{k: v for k, v in a.items() if k not in ("x", "y")}, p=p)
        out.with_suffix(".temp").replace(out)
    with np.load(out, allow_pickle=False) as saved:
        if not np.allclose(saved["p"], p, atol=2e-6) or str(saved["pin"]) != a["pin"]:
            raise ValueError("Changed prediction")
    report = evaluate(a, p)
    LOG.info("MSE %s", report)
    LOG.info(
        "Predictions %s",
        freeze(
            folder / "receipt.json",
            {
                "method": a["pin"],
                "scores": report,
                "maps": digest(out),
                "weights": {f.name: digest(f) for f in folder.glob("*.pt")},
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()
    run(args.root, args.tag, args.device)
