"""Use only out-of-fold or fully independent FART storm probabilities.

The forecasting process has no radar label reader. Its inputs are sealed
weights, a clock plan and the two same-launch weather paths.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, dataset, examples, fit, network, signals

LOG = logging.getLogger(__name__)
ARMS = ("alone", "physics", "opposite")


def load_models(root: Path, tag: str, pin: str, group: str, epochs: list[int]) -> tuple:
    src = fit.work(root, tag)
    index = archive.read(src / "receipt.json", pin)
    cfg = archive.read(src / "method.json", index["method"])
    if (
        cfg["tag"] != tag
        or cfg["r29a"] != cases.REF
        or cfg["sources"] != fit.sources()
        or cfg["code"] != digest(Path(fit.__file__))
        or cfg["device"] != "mps"
        or cfg["arms"] != list(fit.ARMS)
        or not epochs
        or sorted(set(epochs)) != epochs
        or not set(epochs) <= set(cfg["epochs"])
        or cfg["torch"] != str(torch.__version__)
    ):
        raise ValueError("Changed network or runtime")
    if set(cfg["inputs"]) - set(dataset.TRAIN):
        raise ValueError("Forbidden training data")
    groups = {}
    for g, item in cfg["inputs"].items():
        known = cases.launches(cases.load(root, g, item["plan"]))
        dates = list(map(int, item["records"]))
        if not set(dates) <= set(known) or (
            cfg["final"] and (set(dates) != set(known) or not item["complete"])
        ):
            raise ValueError("Unknown issue in model fitting")
        groups[g] = dates
    assignment = examples.split(groups["fit"], cfg["folds"])
    if assignment != {int(t): f for t, f in cfg["assignment"].items()}:
        raise ValueError("Changed split")
    if group == "fit":
        if cfg["final"]:
            raise ValueError("Development requires left-out launches")
    elif group in ("reserve", "audit"):
        if set(groups) != set(dataset.TRAIN) or cfg["pilot"] or not cfg["final"]:
            raise ValueError("Only fully fitted models on the reserve")
    else:
        raise ValueError("Invalid prediction calendar")
    models = {}
    for k, seed, arm in fit.keys(cfg):
        name = fit.key(k, seed, arm)
        folder = src / name
        rec = archive.read(folder / "record.json", index["files"][name])
        test = {t for t, f in assignment.items() if f == k}
        train = set().union(*groups.values()) - test
        if (
            rec["method"] != index["method"]
            or rec["name"] != name
            or set(rec["test"]) != test
            or set(rec["train"]) != train
        ):
            raise ValueError("Launch leakage")
        for e in epochs:
            path = folder / f"epoch-{e}.pt"
            if digest(path) != rec["files"][path.name]:
                raise ValueError("Checkpoint changed")
            z = torch.load(path, map_location="cpu", weights_only=True)
            if (z["method"], z["name"], z["epoch"]) != (index["method"], name, e):
                raise ValueError("Unexpected weights")
            net = fit.model(cfg, arm)
            if not torch.equal(net.active.cpu(), z["weights"]["active"]):
                raise ValueError("Wrong physical channels")
            net.load_state_dict(z["weights"], strict=True)
            net.eval().requires_grad_(False)
            models.setdefault((k, arm), []).append(net)
    return cfg, assignment, models


@torch.inference_mode()
def infer(x: np.ndarray, fold: int, models: dict) -> np.ndarray:
    if x.ndim != 5 or x.shape[1:] != (3, 64, 64, signals.WIDTH):
        raise ValueError("Unexpected native inputs")
    flat = x.reshape(-1, *x.shape[2:])
    out = np.empty((len(flat), len(ARMS), 64, 64, len(network.NAMES)), "f2")
    for first in range(0, len(flat), fit.BATCH):
        chunk = flat[first : first + fit.BATCH]
        standard = examples.tensor(chunk)
        for j, arm in enumerate(ARMS):
            if arm == "opposite":
                data = examples.tensor(signals.exchange(chunk))
                arm_key = "physics"
            else:
                data = standard
                arm_key = arm
            members = models[fold, arm_key]
            total = network.prediction(members[0](data))
            for net in members[1:]:
                total += network.prediction(net(data))
            out[first : first + len(chunk), j] = (
                (total / len(members)).permute(0, 2, 3, 1).cpu().numpy()
            )
    if (
        not np.isfinite(out).all()
        or (out[..., :3] < 0).any()
        or (out[..., :3] > 1).any()
        or (out[..., 0] < out[..., 1]).any()
        or (out[..., 1] < out[..., 2]).any()
        or (out[..., 3] < 20).any()
        or (out[..., 3] > 45).any()
    ):
        raise ValueError("Invalid storm probabilities")
    return out.reshape(len(x), 3, *out.shape[1:])


def destination(root: Path, group: str, tag: str, epochs: list[int]) -> Path:
    return fit.work(root, tag) / group / ("-".join(map(str, epochs)))


def process(
    a: argparse.Namespace,
    info: dict,
    folder: Path,
    t: int,
    method: str,
    cfg: dict,
    assignment: dict,
    models: dict,
) -> str:
    fit_group = a.group == "fit"
    k = assignment[t] if fit_group else -1
    if fit_group:
        entry = cfg["inputs"]["fit"]["records"][str(t)]
        path = a.root / f"storm/fit/examples/{t}.x.npy"
        if digest(path) != entry["x"]:
            raise ValueError("Unexpected development input")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        hashes = entry["source"]
    else:
        if t in assignment or t in [
            int(t0) for item in cfg["inputs"].values() for t0 in item["records"]
        ]:
            raise ValueError("In-sample predictions")
        x, _, hashes = dataset.prepare_inputs(a.root, info, a.plan, t)
    dest = folder / f"{t}.npz"
    receipt = folder / f"{t}.json"
    if receipt.exists():
        z = archive.read(receipt)
        if (
            z["method"] != method
            or z["inputs"] != hashes
            or z["file"] != digest(dest)
            or z["fold"] != k
            or z["issue"] != t
        ):
            raise ValueError("Stale predictions")
        return digest(receipt)
    outputs = infer(x, k, models)
    s, h, at = archive.order(info, t)
    path = dest.with_suffix(".part")
    with path.open("wb") as f:
        np.savez(f, site=s, lead=h, issue=t, at=at, method=method, p=outputs)
    with np.load(path, allow_pickle=False) as z:
        archive.aligned(z, info, t, method)
        if not np.array_equal(z["p"], outputs):
            raise ValueError("Corrupt prediction")
    path.replace(dest)
    return freeze(
        receipt,
        {
            "file": digest(dest),
            "method": method,
            "inputs": hashes,
            "fold": k,
            "issue": t,
        },
    )


def validate_sources(
    folder: Path, method: str, files: dict, weather: dict, physics: dict
) -> None:
    if set(files) != set(weather) or set(files) != set(physics):
        raise ValueError("Incomplete source manifest")
    for t, checksum in files.items():
        rec = archive.read(folder / f"{t}.json", checksum)
        if (
            rec["method"] != method
            or rec["inputs"] != {"weather": weather[t], "physics": physics[t]}
            or rec["file"] != digest(folder / f"{t}.npz")
        ):
            raise ValueError("Mismatched physical source")


def run(a: argparse.Namespace) -> None:
    info = cases.load(a.root, a.group, a.plan)
    cfg, assignment, models = load_models(a.root, a.tag, a.models, a.group, a.epochs)
    if a.group == "fit" and cfg["inputs"]["fit"]["plan"] != a.plan:
        raise ValueError("Wrong validation data")
    folder = destination(a.root, a.group, a.tag, a.epochs)
    folder.mkdir(exist_ok=True, parents=True)
    ticks = cases.launches(info) if a.group != "fit" else sorted(assignment)
    method = freeze(
        folder / "method.json",
        {
            "code": digest(Path(__file__)),
            "group": a.group,
            "plan": a.plan,
            "tag": a.tag,
            "epochs": a.epochs,
            "models": a.models,
            "arms": ARMS,
            "predictions": network.NAMES,
            "forecasts": ticks,
            "r29a": cases.REF,
        },
    )
    work = a.issues or ticks
    if not set(work) <= set(ticks) or len(set(work)) != len(work):
        raise ValueError("Unregistered issue")
    start = time.monotonic()
    files = {}
    for i, t in enumerate(work, 1):
        files[str(t)] = process(a, info, folder, t, method, cfg, assignment, models)
        LOG.info(
            "%d/%d issue %d elapsed %.1fs", i, len(work), t, time.monotonic() - start
        )
    if not a.issues:
        if a.group != "fit":
            if not a.weather or not a.physics:
                raise ValueError("First close both inputs")
            validate_sources(
                folder,
                method,
                files,
                archive.complete(a.root, info, a.plan, "weather", a.weather),
                archive.complete(a.root, info, a.plan, "physics", a.physics),
            )
        LOG.info(
            "Predictions %s",
            freeze(
                folder / "receipt.json",
                {
                    "method": method,
                    "files": files,
                    "weather": a.weather,
                    "physics": a.physics,
                },
            ),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "reserve", "audit"))
    p.add_argument("--plan", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--epochs", type=int, nargs="+", required=True)
    p.add_argument("--issues", type=int, nargs="+")
    p.add_argument("--weather")
    p.add_argument("--physics")
    run(p.parse_args())
