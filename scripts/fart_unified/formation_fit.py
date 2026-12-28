"""Fit dry-support residuals in whole-launch folds on 2024 only.

Each month is predicted out of fold for the initiation fit. The three-part
parent is frozen. Its prior selection used 2024, so none of this is a clean
test. Forecast 2025 with all folds averaged, before opening any 2025 outcomes.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    compare,
    draft,
    patch_store,
    patches,
    risk_maps,
    train,
)
from scripts.fart_unified import formation as f

LOG = logging.getLogger(__name__)
GROUP = "extra"
BATCH = 96
EPOCHS = 12
PATIENCE = 3
DEVICE = "mps"
FOLDS = 4
HOME = "formation"


def split(t: int) -> int:
    dt = instant(t)
    if dt.year != 2024:
        raise ValueError("No later reports in training")
    return (dt.month - 1) % FOLDS


def index(
    t: int,
    h: np.ndarray,
    site: np.ndarray,
    fields: np.ndarray,
    ref: compare.Reference,
    p: np.ndarray,
    wx: np.ndarray,
    mask: np.ndarray,
) -> tuple:
    _, dry = ref.aligned(t, site, h)
    core = f.base(wx, p, dry, mask)
    data = f.change(fields)
    if len(core) != len(data):
        raise ValueError("Wrong native patch count")
    return core, data, dry


@dataclass
class Examples:
    x: np.ndarray
    physical: np.ndarray
    target: np.ndarray
    fold: np.ndarray
    lead: np.ndarray

    def parts(self, k: int) -> tuple:
        valid = np.flatnonzero(self.fold == k)
        tr = np.flatnonzero(self.fold != k)
        if (
            k not in range(FOLDS)
            or len(valid) != 1008
            or len(tr) != 3024
            or not np.isin(self.fold, range(FOLDS)).all()
        ):
            raise ValueError("Missing seasonal fold")
        return tr, valid


def examples(root: Path, pin: str) -> Examples:
    data = patch_store.Source(root, GROUP, pin)
    parent = risk_maps.Parents(root, GROUP)
    labels = arrays.receipt(root, GROUP, "outcomes", arrays.OUTCOMES[GROUP])
    values = []
    for t in parent.issues:
        fold = split(t)
        entry, wx = parent.get(t)
        fields = data.read(t, entry.s, entry.h)
        x, v, dry = index(
            t, entry.h, entry.s, fields, parent.parent.ref, entry.p, wx, entry.mask
        )
        _, y = arrays.read_file(
            root / "unified" / GROUP / "outcomes", labels, t, "y", (entry.s, entry.h)
        )
        if arrays.training_split(t, entry.h) != 2024:
            raise ValueError("Wrong calibration weather")
        target = f.supervision(y, dry, entry.mask, entry.h, entry.s)
        values.append((x, v, target, np.full(len(x), fold), entry.h))
    if len(values) != 12:
        raise ValueError("Incomplete calendar")
    return Examples(*(np.concatenate(a) for a in zip(*values, strict=True)))


def policy(pin: str) -> dict:
    return {
        "group": GROUP,
        "forcing": pin,
        "parent": risk_maps.PARENTS[GROUP],
        "reference": compare.CONTROLS[GROUP],
        "labels": arrays.OUTCOMES[GROUP],
        "inputs": arrays.INPUTS[GROUP],
        "program": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (arrays, patches, patch_store, risk_maps, f, draft)
        },
        "arms": list(f.ARMS),
        "seeds": list(f.SEEDS),
        "folds": FOLDS,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch": BATCH,
        "targets": list(f.TARGETS),
        "torch": str(torch.__version__),
    }


def tensor(v: torch.Tensor, ids: np.ndarray, device: str = DEVICE) -> torch.Tensor:
    return (
        v.index_select(0, torch.from_numpy(ids))
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
    )


def measures(stats: np.ndarray, h: np.ndarray) -> dict:
    if not np.isfinite(stats).all() or stats.shape != (len(h), len(f.TARGETS), 4):
        raise ValueError("Invalid statistics")

    def subset(where: np.ndarray) -> dict:
        v = stats[where].astype("d").sum(0)
        if np.any(v[:, 0] <= 0):
            raise ValueError("Empty measured group")
        return {
            "count": v[:, 0].tolist(),
            "measured": (v[:, 1] / v[:, 0]).tolist(),
            "issued": (v[:, 2] / v[:, 0]).tolist(),
            "error": (v[:, 3] / v[:, 0]).tolist(),
        }

    late = subset(h >= 36)
    early = subset((h >= 16) & (h < 36))
    score = np.dot(
        0.7 * np.array(late["error"]) + 0.3 * np.array(early["error"]),
        [0.65, 0.25, 0.10],
    )
    return {"objective": float(score), "late": late, "earlier": early}


@torch.inference_mode()
def assess(
    net: f.Support, x: torch.Tensor, y: torch.Tensor, h: np.ndarray, valid: np.ndarray
) -> dict:
    net.eval()
    parts = []
    for i in range(0, len(valid), BATCH):
        ids = valid[i : i + BATCH]
        parts.append(f.totals(net(tensor(x, ids)), tensor(y, ids)))
    return measures(torch.cat(parts).cpu().numpy(), h[valid])


def key(arm: str, k: int, seed: int) -> str:
    if arm not in f.ARMS or not 0 <= k < FOLDS or seed not in f.SEEDS:
        raise ValueError("Unspecified member")
    return f"{arm}-{k}-{seed}"


def restore(home: Path, name: str, method: str, pin: str) -> f.Support:
    work = home / name
    r = archive.read(work / "receipt.json", pin)
    if (
        r["name"] != name
        or r["method"] != method
        or digest(work / "best.pt") != r["weights"]
    ):
        raise ValueError("Unregistered weights")
    net = f.Support()
    net.load_state_dict(
        torch.load(work / "best.pt", weights_only=True, map_location="cpu")
    )
    return net.eval().requires_grad_(False)


def fit(
    home: Path,
    method: str,
    data: Examples,
    x: torch.Tensor,
    y: torch.Tensor,
    arm: str,
    k: int,
    seed: int,
) -> str:
    name = key(arm, k, seed)
    work = home / name
    work.mkdir(exist_ok=True)
    final = work / "receipt.json"
    if final.exists():
        signed = digest(final)
        restore(home, name, method, signed)
        return signed
    tr, valid = data.parts(k)
    rng = np.random.default_rng(seed + k)
    torch.manual_seed(seed + k)
    net = f.Support().to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.05)
    least = float("inf")
    best = 0
    history = []
    start = time.monotonic()
    for epoch in range(EPOCHS + 1):
        avg = None
        if epoch:
            net.train()
            losses = []
            order = rng.permutation(tr)
            for i in range(0, len(order), BATCH):
                ids = order[i : i + BATCH]
                opt.zero_grad(set_to_none=True)
                z = net(tensor(x, ids))
                loss = f.loss(z, tensor(y, ids))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                losses.append(loss.detach())
            avg = float(torch.stack(losses).mean())
            if not np.isfinite(avg):
                raise ValueError("Training instability")
        row = assess(net, x, y, data.lead, valid)
        history.append({**row, "train": avg})
        if row["objective"] < least:
            best, least = epoch, row["objective"]
            tmp = work / "best.part"
            torch.save({n: v.detach().cpu() for n, v in net.state_dict().items()}, tmp)
            tmp.replace(work / "best.pt")
        if epoch - best >= PATIENCE:
            break
    LOG.info(
        "%s epoch %d/%d loss %.7f -> %.7f late dry %.7f -> %.7f %.1fs",
        name,
        best,
        epoch,
        history[0]["objective"],
        least,
        history[0]["late"]["error"][0],
        history[best]["late"]["error"][0],
        time.monotonic() - start,
    )
    return freeze(
        final,
        {
            "name": name,
            "method": method,
            "weights": digest(work / "best.pt"),
            "history": history,
            "best": best,
            "training": len(tr),
            "validation": len(valid),
        },
    )


def run(root: Path, pin: str) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 GPU required")
    torch.set_num_threads(1)
    home = train.folder(root, HOME)
    home.mkdir(exist_ok=True)
    sig = freeze(home / "method.json", policy(pin))
    e = examples(root, pin)
    y = torch.from_numpy(e.target)
    models = {}
    for arm in f.ARMS:
        x = torch.from_numpy(f.join(e.x, e.physical, arm))
        for k in range(FOLDS):
            for seed in f.SEEDS:
                models[key(arm, k, seed)] = fit(home, sig, e, x, y, arm, k, seed)
        del x
    LOG.info(
        "Support %s", freeze(home / "receipt.json", {"method": sig, "models": models})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    a = p.parse_args()
    run(a.root, a.pin)
