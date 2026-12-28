"""Generate and pin regional occurrence and wet-fraction probabilities on private calendars."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import choices, risk_maps, train, trio_maps
from scripts.fart_unified import region_fit as fit
from scripts.fart_unified import region_model as net

LOG = logging.getLogger(__name__)
PINS = {
    "regional": "0f7a2eed025546ca3a601e00237ddaece1a4b08d197c38777bf553f8f93c685d",
    "regional-wide": "cd55e300d810a9a60903d6166914719fc6413e2c9136f76554dde29708afa8ed",
}
WEATHER = "a552408ea9391172763013fae958c5d026eca1ccc0db42e3330c0dd2b6996934"
TRIPLETS = "cd06b1ac0149363a977832b2f7f78e9e37d71d53d3be01b296d820b7ca9082df"
GROUPS = (*risk_maps.PARENTS, "triplets")
NAMES = ("raw", "baseline", "scale", "wide", "terrain", "turned", "both", "rotated")
TURN = {"turned": "terrain", "rotated": "both"}


class Timing:
    def __init__(self, root: Path) -> None:
        self.inputs = trio_maps.Inputs(root, WEATHER)
        self.issues = sorted(self.inputs.rows)
        self.folder = train.folder(root, "pairs-matched") / "triplets"
        self.pin = TRIPLETS
        self.rec = archive.read(self.folder / "receipt.json", self.pin)
        spec = archive.read(self.folder / "method.json", self.rec["method"])
        if (
            spec["weather"] != WEATHER
            or spec["weights"] != trio_maps.MATCHED
            or spec["code"] != digest(Path(trio_maps.__file__))
        ):
            raise ValueError("Unpaired forecasts")

    def get(self, t: int) -> tuple:
        x, mask = self.inputs.load(t, False)
        file = self.folder / f"{t}.npz"
        if digest(file) != self.rec["files"][str(t)]:
            raise ValueError("Changed maps")
        with np.load(file, allow_pickle=False) as z:
            row = trio_maps.validate(z, t, self.rec["method"], self.inputs.rows[t])
        if (
            not np.array_equal(x.leads, row.h)
            or not np.array_equal(x.sites, row.s)
            or not np.array_equal(mask, row.mask)
        ):
            raise ValueError("Weather and timing maps differ")
        return row, x.data


def parents(root: Path, group: str):
    if group not in GROUPS:
        raise ValueError("Private calendars only")
    return Timing(root) if group == "triplets" else risk_maps.Parents(root, group)


def models(root: Path) -> dict:
    out = {}
    for trial, pin in PINS.items():
        home = train.folder(root, trial)
        rec = archive.read(home / "receipt.json", pin)
        if archive.read(home / "method.json", rec["method"]) != fit.policy(trial):
            raise ValueError("Training code has changed")
        if trial == "regional":
            out["raw"] = ([], rec["calibration"]["baseline"])
        elif rec["calibration"]["baseline"] != out["raw"][1]:
            raise ValueError("Unequal calibration")
        for variant in fit.GROUPS[trial]:
            group = []
            for seed in net.SEEDS:
                key = f"{variant}-{seed}"
                entry = rec["models"][key]
                m = fit.restore(home, variant, seed, rec["method"], entry)
                if variant in ("plain", "rank"):
                    check = archive.read(home / key / "receipt.json", entry)
                    if check["best"] != 0 or any(
                        torch.count_nonzero(v) for v in m.out.parameters()
                    ):
                        raise ValueError("No longer an identity model")
                group.append(m.to(fit.DEVICE, memory_format=torch.channels_last))
            if variant == "plain":
                # Apply the calibrated identity ensemble through the same
                # probability and logit round trip used for its fit.
                out["baseline"] = group, rec["calibration"][variant]
            elif variant == "rank":
                if rec["calibration"][variant] != out["baseline"][1]:
                    raise ValueError("Calibrator changed")
            else:
                out[variant] = group, rec["calibration"][variant]
    return out


@torch.inference_mode()
def predict(nets: dict, row: choices.Pair, wx: np.ndarray) -> tuple:
    def part(rotated: bool):
        x = fit.inputs(wx, row, rotated)
        return (
            torch.from_numpy(x).to(fit.DEVICE, dtype=torch.float32).permute(0, 3, 1, 2)
        )

    a, b = part(False), part(True)
    z, q = [], []
    for name in NAMES:
        x = b if name in TURN else a
        key = TURN.get(name, name)
        m, cal = nets[key]
        p, r = fit.ensemble(m, x)
        if name != "raw":
            p = fit.calibrate(p, row.h, cal, "point")
            r = fit.calibrate(r, row.h, cal, "region")
        z.append(p.sigmoid())
        q.append(r.sigmoid())
    data = tuple(torch.stack(v, 1).cpu().numpy().astype("f2") for v in (z, q))
    check(row, *data)
    return data


def check(row: choices.Pair, p: np.ndarray, q: np.ndarray) -> None:
    n = len(row.h)
    if (
        p.shape != (n, len(NAMES), 32, 32)
        or q.shape != (n, len(NAMES), 4, 4)
        or any(not np.all((z >= 0) & (z <= 1)) for z in (p, q))
        or not np.allclose(p[:, 0].astype("f"), row.p[..., 1], atol=0.00055, rtol=0)
    ):
        raise ValueError("Bad regional prediction")


def home(root: Path, group: str) -> Path:
    if group not in GROUPS:
        raise ValueError("Invalid group")
    return train.folder(root, "regional") / group / "probabilities"


def policy(group: str) -> dict:
    return {
        "parent": TRIPLETS if group == "triplets" else risk_maps.PARENTS[group],
        "inputs": WEATHER if group == "triplets" else risk_maps.arrays.INPUTS[group],
        "weights": PINS,
        "arms": list(NAMES),
        "group": group,
        "code": digest(Path(__file__)),
        "generators": [
            digest(Path(m.__file__)) for m in (risk_maps, trio_maps, fit, net)
        ],
    }


def read(folder: Path, row: choices.Pair, sig: str, pin: str) -> tuple:
    file = folder / f"{row.t}.npz"
    if digest(file) != pin:
        raise ValueError("Changed regional file")
    with np.load(file, allow_pickle=False) as z:
        if (
            str(z["method"]) != sig
            or int(z["issue"]) != row.t
            or not np.array_equal(z["site"], row.s)
            or not np.array_equal(z["lead"], row.h)
        ):
            raise ValueError("Case mismatch")
        p, q = z["p"], z["q"]
    check(row, p, q)
    return p, q


def run(root: Path, group: str) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    d = parents(root, group)
    nets = models(root)
    folder = home(root, group)
    folder.mkdir(parents=True, exist_ok=True)
    sig = freeze(folder / "method.json", policy(group))
    files = {}
    for i, t in enumerate(d.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        x, wx = d.get(t)
        p, q = predict(nets, x, wx)
        dest = folder / f"{t}.npz"
        if not dest.exists():
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f, issue=t, site=x.s, lead=x.h, p=p, q=q, method=sig
                )
            dest.with_suffix(".part").replace(dest)
        pin = digest(dest)
        a, b = read(folder, x, sig, pin)
        if not np.array_equal(p, a) or not np.array_equal(q, b):
            raise ValueError("Non-reproducible forecast")
        files[str(t)] = pin
        if i in (1, 10, len(d.issues)) or i % 100 == 0:
            LOG.info("Forecasts %s %d/%d", group, i, len(d.issues))
    LOG.info(
        "Regional %s %s",
        group,
        freeze(folder / "receipt.json", {"method": sig, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    a = p.parse_args()
    run(a.root, a.group)
