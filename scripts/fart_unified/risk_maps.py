"""Freeze conditional probabilities and 3 km echo changes before scoring."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, render
from scripts.fart_unified import (
    arrays,
    choices,
    compare,
    daily,
    draft,
    protect,
    risk,
    risk_fit,
    tendency,
    train,
    transfer,
    verification,
)

LOG = logging.getLogger(__name__)
PARENTS = {
    "extra": "611684f8f2ac9f74b57cf10823b1bca38d9475e1ef08be37a0d9f879aa88b3ea",
    "fit": "15aa5ba3ccf67ee1d9489feba304a223174261ce026d2a0f90b59d3a5cc5904c",
    "development": daily.GENERIC,
}
METHODS = ("maps", "weather", "rotated", "absolute", "prior")
PROBS = ("prior", "maps", "weather", "rotated")
DAILY = "risk-choices"


def load_models(root: Path, pin: str) -> dict:
    home = train.folder(root, "risk")
    rec = archive.read(home / "receipt.json", pin)
    method = archive.read(home / "method.json", rec["method"])
    if method != risk_fit.policy(method["parent"]):
        raise ValueError("Unknown risk method")
    return {
        k: [
            risk_fit.restore(home, k, s, rec["method"], rec["models"][f"{k}-{s}"]).to(
                "mps", memory_format=torch.channels_last
            )
            for s in risk.SEEDS
        ]
        for k in risk.SOURCES
    }


@torch.inference_mode()
def estimate(models: dict, features: np.ndarray, device: str = "mps") -> np.ndarray:
    parts = []
    for i in range(0, len(features), risk_fit.BATCH):
        x = (
            torch.from_numpy(features[i : i + risk_fit.BATCH])
            .to(device=device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
        )
        output = [x[:, 0]]
        for k in PROBS[1:]:
            source = models["maps" if k == "rotated" else k]
            values = [net(x, k == "rotated")[:, 0] for net in source]
            output.append(torch.stack(values).mean(0))
        parts.append(torch.stack(output, 1).cpu().numpy().astype("f2"))
    p = np.concatenate(parts, 0)
    if p.shape != (len(features), len(PROBS), 32, 32) or not np.all(
        (p >= 0) & (p <= 1)
    ):
        raise ValueError("Unstable probabilities")
    return p


def enlarge(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mass = risk.pool(mask)
    rows = []
    for a, v, ok in zip(mass, p, mask, strict=True):
        w = compare.enlarge(a)
        z = compare.enlarge(v.astype("f") * a) / np.maximum(0.01, w)
        rows.append(np.where(ok & (w >= 0.25), z, 0))
    return np.clip(np.stack(rows), 0, 1)


def relative(p: np.ndarray, old: np.ndarray, increase: np.ndarray) -> np.ndarray:
    """Lower support for a forecast change only if the new evidence opposes it."""

    def odds(x: np.ndarray) -> np.ndarray:
        v = x.clip(0.001, 0.999)
        return np.log(v) - np.log1p(-v)

    change = odds(p) - odds(old)
    adverse = np.where(increase, -change, change)
    return 1.0 - 0.90 * render.smooth((adverse - 0.05) / 0.70)


def absolute(p: np.ndarray, increase: np.ndarray) -> np.ndarray:
    return render.smooth(np.where(increase, (p - 0.10) / 0.10, (0.14 - p) / 0.07))


def maps(pair: choices.Pair, p: np.ndarray, methods: tuple[str, ...] = METHODS) -> dict:
    if (
        p.shape != (len(pair.h), len(PROBS), 32, 32)
        or not np.array_equal(p[:, 0], pair.p[..., 1])
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Different parent estimate")
    old = enlarge(p[:, 0], pair.mask)
    gains = pair.m > pair.b
    result = {}
    for k in methods:
        if k not in METHODS:
            raise ValueError("Unknown control")
        source = "maps" if k == "absolute" else k
        z = old if source == "prior" else enlarge(p[:, PROBS.index(source)], pair.mask)
        allow = (
            absolute(z, gains)
            if k in ("absolute", "prior")
            else relative(z, old, gains)
        )
        result[k] = protect.mix(pair.b, pair.m, allow)
        pair.validate(result[k])
    return result


class Parents:
    def __init__(self, root: Path, group: str) -> None:
        self.inputs = arrays.Forecasts(root, group)
        self.group = group
        self.pin = PARENTS[group]
        if group == "development":
            self.parent = choices.Daily(root, group, self.pin)
        else:
            self.parent = transfer.Fixed(root, group, self.pin)
            self.folder = train.folder(root, transfer.PARENT) / group
            self.probs, meta = draft.check_forecasts(
                self.folder, self.parent.probability, group
            )
            self.member = meta["arms"].index(draft.PRIMARY)
        self.issues = self.parent.issues

    def get(self, t: int) -> tuple:
        if self.group == "development":
            x = self.parent.get(t)
        else:
            s, h, b, m, mask = self.parent.get(t)
            _, p = arrays.read_file(self.folder, self.probs, t, "p", (s, h))
            x = choices.Pair(t, s, h, b, m, mask, p[:, self.member])
        x.validate(x.m)
        wx = choices.aligned(self.inputs.get(t), x)
        return x, wx


def policy(group: str) -> dict:
    return {
        "group": group,
        "parent": PARENTS[group],
        "control": compare.CONTROLS.get(group),
        "code": digest(Path(__file__)),
        "neural": digest(Path(risk.__file__)),
        "mix": digest(Path(protect.__file__)),
        "inputs": arrays.INPUTS[group],
    }


def run(root: Path, group: str, pin: str) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    nets = load_models(root, pin)
    reader = Parents(root, group)
    home = train.folder(root, "risk") / group
    home.mkdir(exist_ok=True)
    meta = {**policy(group), "training": pin}
    signature = freeze(home / "method.json", {**meta, "outputs": list(PROBS)})
    files = {}
    dests = {}
    if group == "development":
        folder = root / "unified" / group / DAILY
        folder.mkdir(exist_ok=True)
        dests[DAILY] = (
            folder,
            freeze(folder / "method.json", {**meta, "arms": list(METHODS)}),
        )
    else:
        for method in METHODS:
            folder = home / f"adjust-{method}"
            folder.mkdir(exist_ok=True)
            dests[method] = (
                folder,
                freeze(folder / "method.json", {**meta, "name": method}),
            )
    outputs = {k: {} for k in dests}
    for j, t in enumerate(reader.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        pair, x = reader.get(t)
        f = risk.features_for(x, pair.p, pair.b, pair.m, pair.mask)
        p = estimate(nets, f)
        path = home / f"{t}.npz"
        if not path.is_file():
            with path.with_suffix(".part").open("wb") as buf:
                np.savez(buf, issue=t, method=signature, site=pair.s, lead=pair.h, p=p)
            path.with_suffix(".part").replace(path)
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["method"]) != signature
                or int(z["issue"]) != t
                or not np.array_equal(z["site"], pair.s)
                or not np.array_equal(z["lead"], pair.h)
                or not np.array_equal(z["p"], p)
            ):
                raise ValueError("Prediction drift")
        files[str(t)] = digest(path)
        fields = maps(pair, p)
        for k, (folder, sig) in dests.items():
            outputs[k][str(t)] = (
                choices.save(folder, sig, pair, fields)
                if k == DAILY
                else tendency.store_file(
                    folder / f"{t}.npz",
                    t,
                    sig,
                    pair.s,
                    pair.h,
                    pair.mask,
                    pair.b,
                    fields[k],
                )
            )
        if j == 1 or j % 10 == 0 and group != "development" or j % 100 == 0:
            LOG.info("Mapped %s %d/%d", group, j, len(reader.issues))
    receipt = freeze(home / "receipt.json", {"files": files, "method": signature})
    for key, (folder, sig) in dests.items():
        LOG.info(
            "Maps %s %s %s",
            group,
            key,
            freeze(
                folder / "receipt.json",
                {"files": outputs[key], "method": sig, "probabilities": receipt},
            ),
        )
    LOG.info("Probabilities %s %s", group, receipt)


def verify(root: Path, group: str, pins: list[str], workers: int) -> None:
    if group not in compare.CONTROLS:
        raise ValueError("Use daily for single frames")
    items = {}
    for k, pin in zip(METHODS, pins, strict=True):
        folder = train.folder(root, "risk") / group / f"adjust-{k}"
        items[k] = verification.lock(
            root, group, folder, pin, {**policy(group), "name": k}
        )
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(PARENTS))
    cmd = ap.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--model")
    cmd.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.model:
        run(a.root, a.group, a.model)
    else:
        verify(a.root, a.group, a.verify, a.workers)
