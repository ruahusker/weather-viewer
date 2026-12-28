"""Cross-year training of joint three-hour states on M1 Metal.

Use the 2020–23 index for fitting, early 2024 for paired epoch selection,
and later 2024 for diagnostics. Never open 2025 during fitting.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    detail_archive,
    detail_fit,
    detail_model,
    lagged,
    motion_archive,
    transition_data,
)
from scripts.fart_unified import motion_features as fields
from scripts.fart_unified import motion_net as net

LOG = logging.getLogger(__name__)
SEEDS = (52147, 52153, 52163)
BATCH = 48
LR = 0.0015
EPOCHS = 10
PATIENCE = 3
DEVICE = "mps"
SELECT = (0.25, 0.25, 0.2, 0.2, 0.1)
WEIGHT_LATE = 0.7


def folder(root: Path) -> Path:
    return root / "unified" / "detail" / "motion-models"


def policy(pin: str) -> dict:
    return {
        "motion": pin,
        "past": detail_fit.PIN,
        "archive": motion_archive.method(),
        "history": detail_archive.policy(),
        "arms": list(fields.ARMS),
        "seeds": list(SEEDS),
        "codes": {
            m.__name__: digest(Path(m.__file__))
            for m in (fields, net, transition_data, detail_model, lagged, detail_fit)
        },
        "fit": digest(Path(__file__)),
        "optimizer": [BATCH, LR, EPOCHS, PATIENCE],
        "selection": [*SELECT, WEIGHT_LATE],
        "version": str(torch.__version__),
    }


@dataclass
class Dataset:
    t: np.ndarray
    h: np.ndarray
    s: np.ndarray
    x: torch.Tensor
    weather: torch.Tensor
    y: torch.Tensor
    clock: torch.Tensor
    split: tuple
    v: np.ndarray
    ok: np.ndarray

    @classmethod
    def read(cls, root: Path, pin: str) -> Dataset:
        t, h, s, earlier, y = detail_archive.load(root, detail_fit.PIN)
        current, v, ok = motion_archive.load(root, pin, (t, h, s))
        if not np.array_equal(
            current == lagged.UNKNOWN, earlier[:, 0] == lagged.UNKNOWN
        ):
            raise ValueError("Inconsistent current geography")
        x = np.concatenate([earlier, current[:, None]], 1)
        del earlier, current
        times = detail_model.clock(t, h)
        years = t.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
        split = transition_data.partition(h, t + h, years)
        features = np.empty((len(x), fields.TOTAL, 32, 32), "f2")
        for k in range(0, len(x), 1000):
            i = slice(k, k + 1000)
            features[i] = fields.pack(x[i], v[i], ok[i])
            if k % 4000 == 0:
                LOG.info("Motion %d/%d", min(k + 1000, len(x)), len(x))
        return cls(
            t,
            h,
            s,
            torch.from_numpy(x),
            torch.from_numpy(features),
            torch.from_numpy(y),
            torch.from_numpy(times),
            split,
            v,
            ok,
        )

    def batch(self, ids: np.ndarray, device: str = DEVICE) -> tuple:
        idx = torch.from_numpy(ids)
        return tuple(
            z.index_select(0, idx).to(dtype=torch.float32, device=device)
            for z in (self.x, self.weather, self.clock, self.y)
        )


def summarize(raw: np.ndarray, h: np.ndarray) -> dict:
    if (
        raw.shape != (len(h), 4, len(net.STRATA))
        or not np.isfinite(raw).all()
        or np.any(raw < 0)
    ):
        raise ValueError("Invalid selection counts")
    out = {}
    score = 0.0
    for name, mask, wt in (
        ("late", h >= 36, WEIGHT_LATE),
        ("early", h < 36, 1 - WEIGHT_LATE),
    ):
        n, y, p, err = raw[mask].sum(0, dtype="d")
        if np.any(n[: len(SELECT)] <= 0) or (y > n).any() or (p > n + 1e-3).any():
            raise ValueError("Empty or unmatched development population")
        den = np.maximum(n, 1)
        score += wt * float(np.dot(SELECT, (err / den)[: len(SELECT)]))
        out[name] = {
            "count": n.tolist(),
            "yes": y.tolist(),
            "forecast": p.tolist(),
            "error": err.tolist(),
            "brier": [float(a / b) if b else None for a, b in zip(err, n, strict=True)],
        }
    return {**out, "selection": score}


@torch.inference_mode()
def evaluate(model: net.Motion, d: Dataset, ids: np.ndarray) -> dict:
    model.eval()
    output = []
    for k in range(0, len(ids), BATCH):
        x, a, t, y = d.batch(ids[k : k + BATCH])
        output.append(net.statistics(model(x, a, t), x, y).cpu())
    return summarize(torch.cat(output).numpy(), d.h[ids])


def key(arm: str, seed: int) -> str:
    if arm not in fields.ARMS or seed not in SEEDS:
        raise ValueError("Unregistered speed or initialization")
    return f"{arm}-{seed}"


def restore(
    home: Path, arm: str, seed: int, sig: str, pin: str, device: str = DEVICE
) -> net.Motion:
    dest = home / key(arm, seed)
    rec = archive.read(dest / "receipt.json", pin)
    weights = dest / "best.pt"
    if (
        rec["arm"] != arm
        or rec["seed"] != seed
        or rec["method"] != sig
        or digest(weights) != rec["weights"]
        or rec["best"] != int(np.argmin([e["selection"] for e in rec["history"]]))
    ):
        raise ValueError("Wrong motion model or epoch")
    model = net.Motion(arm)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def member(home: Path, d: Dataset, arm: str, seed: int, sig: str) -> str:
    name = key(arm, seed)
    dest = home / name
    dest.mkdir(exist_ok=True)
    out = dest / "receipt.json"
    if out.is_file():
        pin = digest(out)
        restore(home, arm, seed, sig, pin)
        return pin
    if shutil.disk_usage(home).free < 20 * 2**30:
        raise RuntimeError("Keep M1 headroom")
    tr, stop, _ = d.split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = net.Motion(arm).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    best, low = 0, float("inf")
    history = []
    w = dest / "best.pt"
    start = time.monotonic()
    for epoch in range(EPOCHS + 1):
        loss_mean = None
        if epoch:
            model.train()
            ids = rng.permutation(tr)
            losses = []
            for k in range(0, len(ids), BATCH):
                x, a, t, y = d.batch(ids[k : k + BATCH])
                opt.zero_grad(set_to_none=True)
                loss = net.objective(model(x, a, t), x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.detach())
            loss_mean = float(torch.stack(losses).mean().cpu())
            if not np.isfinite(loss_mean):
                raise ValueError("Motion loss diverged")
        values = evaluate(model, d, stop)
        history.append({**values, "loss": loss_mean})
        if values["selection"] < low:
            best, low = epoch, values["selection"]
            torch.save(model.state_dict(), w.with_suffix(".part"))
            w.with_suffix(".part").replace(w)
        LOG.info(
            "%s epoch %d selection %.6f, late Brier %.6f after prior hit %.6f, best %d %.1fs",
            name,
            epoch,
            values["selection"],
            values["late"]["brier"][0],
            values["late"]["brier"][3],
            best,
            time.monotonic() - start,
        )
        if epoch - best >= PATIENCE:
            break
    return freeze(
        out,
        {
            "method": sig,
            "arm": arm,
            "seed": seed,
            "weights": digest(w),
            "history": history,
            "best": best,
            "samples": [len(g) for g in d.split],
        },
    )


def run(root: Path, pin: str) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Fit on Metal")
    out = folder(root)
    out.mkdir(parents=True, exist_ok=True)
    sig = freeze(out / "method.json", policy(pin))
    d = Dataset.read(root, pin)
    models = {}
    for seed in SEEDS:
        for arm in fields.ARMS:
            models[key(arm, seed)] = member(out, d, arm, seed, sig)
    LOG.info(
        "Storm path training %s",
        freeze(out / "receipt.json", {"method": sig, "members": models}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    run(args.root, args.pin)
