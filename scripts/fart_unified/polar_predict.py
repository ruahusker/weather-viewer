"""Issue paired, pre-drawing probabilities on development data only.

Keep the original expert scores paired with the new ones, and bind the
complete six-channel forecasts for the subsequent map replay. No reader for
outcomes, sensitivity masks or station reports is used in this step.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import (
    alternatives,
    arrays,
    continental_rank,
    draft,
    forecast,
    polar_fit,
    region_preds,
    train,
    trio_maps,
)

LOG = logging.getLogger(__name__)
GROUPS = ("extra", "fit", "triplets")
ARMS = ("full", polar_fit.NAME)


def folder(root: Path, group: str) -> Path:
    if group not in GROUPS:
        raise ValueError("Only development comparison launches")
    return train.folder(root, polar_fit.NAME) / ("pre-" + group)


def method(group: str, model: str) -> dict:
    if group not in GROUPS:
        raise ValueError("Cannot use independent examples")
    return {
        "code": digest(Path(__file__)),
        "modules": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                polar_fit,
                arrays,
                forecast,
                trio_maps,
                continental_rank,
                draft,
                alternatives,
            )
        },
        "group": group,
        "arms": list(ARMS),
        "original": polar_fit.PRIMARY,
        "change": model,
        "parent": alternatives.FULL[group],
        "inputs": [region_preds.WEATHER]
        if group == "triplets"
        else [arrays.INPUTS[group], arrays.PAIRED[group]],
        "band": 20,
        "fields": list(forecast.NAMES),
    }


def raw_digest(p: np.ndarray) -> str:
    if (
        p.ndim != 4
        or p.shape[1:] != (32, 32, len(forecast.NAMES))
        or p.dtype != np.float16
    ):
        raise ValueError("Expected complete stored probabilities")
    forecast.check(p)
    return hashlib.sha256(p.tobytes()).hexdigest()


def read(
    home: Path, rec: dict, r: arrays.Launch, full: np.ndarray | None = None
) -> np.ndarray:
    file = home / f"{r.t}.npz"
    if digest(file) != rec["files"][str(r.t)]:
        raise ValueError("Changed probability forecast")
    with np.load(file, allow_pickle=False) as f:
        p = f["p"]
        if (
            int(f["issue"]) != r.t
            or str(f["method"]) != rec["method"]
            or not np.array_equal(f["site"], r.sites)
            or not np.array_equal(f["lead"], r.leads)
            or p.shape != (len(r.sites), 2, 32, 32)
            or p.dtype != np.float16
            or not np.all((p >= 0) & (p <= 1))
            or len(str(f["sha"])) != 64
            or (
                full is not None
                and (
                    str(f["sha"]) != raw_digest(full)
                    or not np.array_equal(p[:, 1], full[..., 1])
                )
            )
        ):
            raise ValueError("Different pre-drawing forecasts")
    return p


class Inputs:
    def __init__(self, root: Path, group: str):
        self.parent = alternatives.Full(root, group)
        self.group = group
        if group == "triplets":
            self.reader = trio_maps.Inputs(root, region_preds.WEATHER)
            self.issues = sorted(self.reader.rows)
            self.home = self.parent.home
            self.rec = self.parent.index
        else:
            self.reader = arrays.Forecasts(root, group)
            self.issues = self.reader.issues
            self.home = train.folder(root, "full") / group
            self.rec, meta = draft.check_forecasts(
                self.home, self.parent.maps.probability, group
            )
            if (
                meta["models"] != polar_fit.PRIMARY
                or meta["daily_short_only"]
                or meta["inputs"] != arrays.INPUTS[group]
                or meta["radar"] != arrays.PAIRED[group]
            ):
                raise ValueError("Different forecast inputs")
            self.index = meta["arms"].index(draft.PRIMARY)
        if set(self.rec["files"]) != set(map(str, self.issues)):
            raise ValueError("Changed forecast issue set")

    def get(self, t: int) -> tuple:
        if self.group == "triplets":
            launch, _ = self.reader.load(t, False)
        else:
            launch = self.reader.get(t)
        _, p = arrays.read_file(
            self.home, self.rec, t, "p", (launch.sites, launch.leads)
        )
        if not np.all((launch.leads >= 13) & (launch.leads <= 60)):
            raise ValueError("Wrong forecast horizon")
        return launch, (p if self.group == "triplets" else p[:, self.index])


def networks(root: Path, model: str, paired: bool) -> dict:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Use the same M5 GPU as for the original training")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    out = {}
    if paired:
        out[ARMS[0]] = continental_rank.observed(
            train.folder(root, "full"), polar_fit.PRIMARY
        )
    out[ARMS[1]] = polar_fit.models(root, model)
    for nets in out.values():
        for m in nets:
            m.to("mps", memory_format=torch.channels_last)
    return out


def run(root: Path, group: str, model: str) -> str:
    home = folder(root, group)
    home.mkdir(exist_ok=True)
    models = networks(root, model, True)
    src = Inputs(root, group)
    sig = freeze(home / "method.json", method(group, model))
    rec = {"files": {}, "method": sig}
    for j, t in enumerate(src.issues, 1):
        launch, original = src.get(t)
        v, _ = forecast.execute(models, launch, "mps")
        if not np.array_equal(v[:, 0], original):
            raise ValueError("Could not reproduce the original ensemble")
        file = home / f"{t}.npz"
        if not file.exists():
            if shutil.disk_usage(root).free < 24 * 2**30:
                raise RuntimeError("Disk pressure")
            tmp = file.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    issue=t,
                    method=sig,
                    site=launch.sites,
                    lead=launch.leads,
                    p=v[..., 1],
                    sha=raw_digest(v[:, 1]),
                )
            tmp.replace(file)
        rec["files"][str(t)] = digest(file)
        if not np.array_equal(read(home, rec, launch, v[:, 1]), v[..., 1]):
            raise ValueError("Saved a different 20 dBZ probability")
        if j in (1, len(src.issues)) or not j % 10:
            LOG.info(
                "Issued %s %d/%d, original matches archive", group, j, len(src.issues)
            )
    return freeze(home / "receipt.json", rec)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("model")
    a = p.parse_args()
    LOG.info("Paired probabilities %s", run(a.root, a.group, a.model))
