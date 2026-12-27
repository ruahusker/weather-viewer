"""Seal a single 2025-selected placement proposal before the extra radar joins."""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    cell_balance,
    cell_data,
    cell_extra,
    cell_inputs,
    cell_issue,
    cell_metrics,
    cell_net,
    cell_policy,
    cell_score,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import metrics, tracked_lock

LOG = logging.getLogger(__name__)
PARTS = {
    "v1": "054aff08b5421048d92613773e4c033ec3b25b13912e762aab5361cde1d11042",
    "check": "2c63249892a1c347c648ce6c75cec9264b17559a9969e5aa81a9da8a09946642",
}
CHOICE = "history-soft"


def rules() -> dict:
    main = cell_balance.proposals()[CHOICE]
    return {
        CHOICE: main,
        **{k: replace(main, group=k) for k in ("images", "environment", "dynamics")},
    }


def estimate(root: Path, data: dict, group: str, device: str) -> np.ndarray:
    fit = cell_policy.check_fit(root)
    folder = root / "patches/fit"
    x = cell_net.tensor(data, group, device)
    forecasts = []
    for k in range(cell_net.FOLDS):
        for seed in cell_net.SEEDS:
            name = f"{group}/{k}-{seed}.pt"
            f = folder / name
            if digest(f) != fit["weights"][name]:
                raise ValueError("Changed weights")
            a = torch.load(f, map_location="cpu", weights_only=True)
            if a["method"] != fit["method"] or a["name"] != name:
                raise ValueError("Unrecognized weights")
            net = cell_net.network()
            net.load_state_dict(a["state"])
            forecasts.append(cell_net.probability(net.eval().to(device), x))
    return np.mean(forecasts, axis=0)


def case(job: tuple) -> tuple:
    work, part, key, source, methods, prob, identity = job
    d = work / part
    row = cell_issue.load(d / "sharpen-2574" / key, source)
    dest = work / "placement" / part / key
    if not dest.exists():
        x = cell_policy.predict(row, prob, methods)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f, identity=identity, source=source, values=x, stats=np.zeros(1, "f")
            )
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as saved:
        if str(saved["identity"]) != identity or str(saved["source"]) != source:
            raise ValueError("Stale issue")
    return key, digest(dest)


def forbidden(root: Path) -> set:
    # These cases have separate station/valid times from the two short
    # diagnostic samples and the long-lead reserve. Earlier use of the
    # year in other research still makes this a retrospective check.
    blocked = {
        (u["start"] + j, s)
        for u in read(root / "radar-plan.json")["jobs"]
        for j in range(3)
        for s in u["sites"]
    }
    for part in ("v2a", "v2b"):
        d = root / "early" / part / "sharpen-2574"
        receipt = d / "receipt.json"
        if digest(receipt) != cell_data.FORECASTS[part]:
            raise ValueError("Wrong prior hours")
        for k, sha in read(receipt)["files"].items():
            a = cell_issue.load(d / k, sha)
            blocked.add((int(a["issue"]) + int(a["lead"]), str(a["site"])))
    return blocked


def issue(root: Path, device: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    work = cell_inputs.work(root, "v1")
    folder = work / "placement"
    folder.mkdir(exist_ok=True)
    if any((work / p / "observed-2574").exists() for p in PARTS):
        raise ValueError("Additional observations must remain separate")
    blocked = forbidden(root)
    methods = rules()
    arms = cell_policy.CONTROLS + tuple(methods)
    meta = {
        "choice": CHOICE,
        "controls": cell_policy.CONTROLS,
        "arms": arms,
        "methods": {k: asdict(m) for k, m in methods.items()},
        "fit": cell_policy.FIT,
        "forecasts": cell_extra.EXTRA,
        "features": PARTS,
        "device": device,
        "file": digest(Path(__file__)),
        "screen": digest(root / "patches/balance/report.json"),
        "code": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                cell_policy,
                cell_net,
                cell_score,
                cell_metrics,
                metrics,
                tracked_lock,
            )
        },
        "primary": "F04-09 35 dBZ 24 km core CSI gain with paired week 95% lower limit above zero.",
        "guards": "More core hits, no greater fraction false. Nonnegative 20 and 35 dBZ FSS33 changes. At 20 require no FAR increase and at most +3 false per 1000 clear. Also check F10-12, recovery and tracker. No direct promotion.",
        "support": "One occurrence of each radar and valid time, first sorted within part. Reject overlaps of any part with previous v2a/v2b or the late schedule.",
        "other": "Three input ablations for explanation only. Evaluate controls and proposal together.",
    }
    sig = freeze(folder / "method.json", meta)
    files = {}
    omit = {}
    seen = set()
    for part, pin in PARTS.items():
        (folder / part).mkdir(exist_ok=True)
        data = cell_net.load(root, part, pin)
        rec = work / part / "sharpen-2574/receipt.json"
        if digest(rec) != cell_extra.EXTRA[part]:
            raise ValueError("Wrong launches")
        records = read(rec)["files"]
        if sorted(records) != data["key"].tolist():
            raise ValueError("Unexpected keys")
        omit[part] = []
        for key, t, h, s in zip(
            data["key"], data["issue"], data["lead"], data["site"], strict=True
        ):
            pair = (int(t + h), str(s))
            if pair in blocked:
                raise ValueError("Repeated early or late outcome")
            if pair in seen:
                omit[part].append(str(key))
            seen.add(pair)
        p = {k: estimate(root, data, k, device) for k in cell_net.WIDTHS}
        jobs = [
            (
                work,
                part,
                k,
                records[k],
                methods,
                {name: a[i] for name, a in p.items()},
                sig,
            )
            for i, k in enumerate(sorted(records))
        ]
        with ProcessPoolExecutor(
            max_workers=7, initializer=cv2.setNumThreads, initargs=(1,)
        ) as pool:
            files[part] = dict(pool.map(case, jobs, chunksize=5))
        LOG.info("Issued %s %d omit %s", part, len(files[part]), omit[part])
    LOG.info(
        "Sealed %s",
        freeze(
            folder / "receipt.json",
            {"method": sig, "files": files, "omit": omit, "count": len(seen)},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    a = p.parse_args()
    issue(a.root, a.device)
