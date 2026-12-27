"""Change just the precursor grid, then run the same generator at 3 km.

Use the same withheld weather dates, the frozen 30 km weights, launch state,
generator, noise, and comparison footprint. Keep radar in the review step.
A matched test of the grid in this interface cannot assess new 12 km weights
or the benefit of native fine detail removed by the 15 km conditioning grid.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    drivers,
    ingredients,
    moist,
    moist_archive,
    moist_issue,
    moist_tight,
    rain_fields,
    resolution,
)
from scripts.fart_analysis import moist_learn as fit
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import replay

LOG = logging.getLogger(__name__)
TRAIN = "40f8a2562bc3b7e706656cfbb540b8d1d61524134b0d7a4793056f0fbc1c98ab"
COARSE = "8e5718a2dae6014eaabafd9f6f8795c1d57220c909a632ee2697b832cc3415f3"
ARM_NAMES = ("original", "columns", "km30", "km12")
WEATHER = ("weather", "name", "lead", "valid", "support", "coarse", "noise")
COLUMNS = (
    "lead",
    "valid",
    "name",
    "offset",
    "coarse",
    "surface",
    "layers",
    "prob",
    "bands",
)


def matching(root: Path, tag: str = "paired12") -> tuple:
    parent = root / "moist"
    base = parent / "plume30"
    trial = parent / tag
    block = moist_tight.select(resolution.groups(root, 2025))
    recipe = read(trial / "method.json")
    if (
        recipe["km"] != 12
        or recipe["levels"] != 12
        or recipe["dt"] != moist.DT[12]
        or recipe["code"] != digest(Path(moist_tight.__file__))
        or recipe["solver"] != digest(moist.SOURCE)
        or recipe["archive"] != digest(Path(moist_archive.__file__))
        or recipe["interface"] != digest(Path(moist.__file__))
        or recipe["data"] != resolution.DEV
        or {int(k): list(map(tuple, v)) for k, v in recipe["schedule"].items()} != block
        or len(block) != 24
        or sum(map(len, block.values())) != 3159
    ):
        raise ValueError("Different grid or dates")
    recipe30 = read(base / "method.json")
    if (
        recipe30["km"] != 30
        or recipe30["levels"] != 12
        or recipe30["solver"] != recipe["solver"]
        or recipe30["interface"] != recipe["interface"]
        or recipe30["code"] != recipe["archive"]
    ):
        raise ValueError("Different physics")
    train = read(base / "learn/method.json")
    pairs = {}
    receipts = {}
    for path in (base, trial):
        km = read(path / "method.json")["km"]
        files = {}
        for stripe in (0, 1):
            p = path / f"receipt-{stripe}.json"
            rec = read(p)
            if (
                rec["method"] != digest(path / "method.json")
                or set(files) & rec["files"].keys()
                or (km == 30 and train["dynamics"][p.name] != digest(p))
            ):
                raise ValueError("Invalid stripe")
            receipts[f"{km}/{stripe}"] = digest(p)
            files.update(rec["files"])
        if km == 12 and set(map(int, files)) != set(block):
            raise ValueError("Missing day")
        for t, sites in block.items():
            f = path / f"{t}.npz"
            if digest(f) != files[str(t)]:
                raise ValueError("File changed")
            with np.load(f, allow_pickle=False) as z:
                x = z["x"]
                if (
                    int(z["issue"]) != t
                    or str(z["source"]) != digest(drivers.archive(root, t))
                    or str(z["pin"]) != digest(path / "method.json")
                    or list(zip(z["site"].tolist(), z["lead"].tolist(), strict=True))
                    != sites
                    or x.shape != (len(sites), 25, 25, 11)
                    or not np.isfinite(x).all()
                    or np.any((x[..., -1] < 0) | (x[..., -1] > 1))
                ):
                    raise ValueError("Different launch or grid")
                for (s, h), row in zip(sites, x, strict=True):
                    key = (s, t, h)
                    if len(pairs.setdefault(key, [])) != int(km == 12):
                        raise ValueError("Unpaired time")
                    pairs[key].append(row)
    if len(pairs) != 3159:
        raise ValueError("Missing cases")
    return pairs, receipts


def predictors(root: Path, extras: dict, v: dict) -> dict:
    path = ingredients.source(root, 2025)
    if digest(path / "receipt.json") != fit.BASE:
        raise ValueError("Different atmospheric predictors")
    rec = read(path / "receipt.json")
    select = np.array(
        [
            (str(s), int(t) - int(h), int(h)) in extras
            for s, t, h in zip(v["site"], v["valid"], v["lead"], strict=True)
        ]
    )
    row_ids = np.flatnonzero(select)
    if len(row_ids) != len(extras) or not np.all(
        select.reshape(-1, 3) == select[::3, None]
    ):
        raise ValueError("Partial time series")
    result = {k: v[k][row_ids] for k in ("key", "site", "lead", "valid", "group")}
    if not np.array_equal(result["group"], fit.block(result["valid"] - result["lead"])):
        raise ValueError("Different folds")
    raw = []
    inputs = []
    masks = []
    local = []
    for k in np.unique(result["key"]):
        rows = np.flatnonzero(v["key"] == k)
        ix = np.flatnonzero(select[rows])
        a = rain_fields.read(path / k, rec["files"][k], rec["manifest"], COLUMNS)
        if any(
            not np.array_equal(a[u], v["site" if u == "name" else u][rows])
            for u in ("name", "lead", "valid")
        ):
            raise ValueError("Reordered inputs")
        if not np.array_equal(a["offset"][ix], np.tile([0, 1, 2], len(ix) // 3)):
            raise ValueError("Broken sequence")
        fields = fit.base_fields(a)[ix]
        physical = np.stack(
            [
                extras.pop(
                    (
                        str(a["name"][j]),
                        int(a["valid"][j]) - int(a["lead"][j]),
                        int(a["lead"][j]),
                    )
                )
                for j in ix
            ]
        )
        controls = np.stack(
            [fit.physics_fields(physical[:, j]) for j in range(2)], axis=1
        )
        inputs.append(
            np.concatenate([np.repeat(fields[:, None], 2, axis=1), controls], axis=-1)
        )
        raw.append(physical)
        masks.append(a["coarse"][ix])
        local.append(ix)
    if extras:
        raise ValueError("Unused forecast")
    mask = np.concatenate(masks)
    x = np.concatenate(inputs)
    physical = np.concatenate(raw)
    if not np.isfinite(x).all() or x.shape != (len(row_ids), 2, 25, 25, 52):
        raise ValueError("Invalid feature")
    return dict(
        **result,
        mask=mask,
        index=np.concatenate(local),
        physical=physical,
        x=np.where(mask[:, None, :, :, None], x, 0).clip(-5, 5).astype("f2"),
        reference=v["p"][row_ids, ..., 1, :],
    )


@torch.inference_mode()
def probabilities(a: dict, folder: Path, device: str) -> tuple:
    rec = read(folder / "receipt.json")
    if digest(folder / "receipt.json") != TRAIN:
        raise ValueError("Missing trained weights")
    p = np.full(a["x"].shape[:-1] + (2,), np.nan, "f")
    prior = torch.tensor([5.0, 15.0], device=device)[None, :, None, None].log()
    for k in range(fit.N_FOLDS):
        _, test = fit.folds(a, k)
        x = a["x"][test].reshape(-1, 25, 25, fit.N_FULL)
        r = torch.from_numpy(x.astype("f")).permute(0, 3, 1, 2).to(device)
        forecasts = []
        for seed in fit.SEEDS:
            f = folder / f"moist-{k}-{seed}.pt"
            if digest(f) != rec["weights"][f.name]:
                raise ValueError("Missing fixed predictor")
            bundle = torch.load(f, weights_only=True, map_location="cpu")
            if bundle["name"] != f.name or bundle["method"] != rec["method"]:
                raise ValueError("Incompatible weights")
            net = fit.model().to(device, memory_format=torch.channels_last)
            net.load_state_dict(bundle["state"])
            net.eval()
            y = torch.cat([torch.sigmoid(net(z) - prior) for z in r.split(128)])
            forecasts.append(y.permute(0, 2, 3, 1).cpu().numpy())
        p[test] = np.mean(forecasts, axis=0).reshape(len(test), 2, 25, 25, 2)
    error = float(abs(p[:, 0] - a["reference"]).max())
    if not np.isfinite(p).all() or error > 2e-5:
        raise ValueError(f"30 km forecast not reproduced, error {error}")
    return np.moveaxis(p, 1, -2), error


def issue(root: Path, device: str) -> None:
    folder = root / "moist/paired12/forecast"
    folder.mkdir(exist_ok=True)
    base = root / "moist/plume30/forecast"
    begin = time.monotonic()
    v, stamp = moist_issue.validation(root, "plume30")
    if stamp != TRAIN or digest(base / "receipt.json") != COARSE:
        raise ValueError("Changed forecast")
    old = read(base / "receipt.json")
    path, rec = rain_fields.source(ingredients.records(root, 2025), 2025)
    if digest(path / "receipt.json") != moist_issue.PRED:
        raise ValueError("Different generator inputs")
    pairs, receipts = matching(root)
    a = predictors(root, pairs, v)
    p, error = probabilities(a, base.parent / "learn", device)
    method = freeze(
        folder / "method.json",
        {
            "code": digest(Path(__file__)),
            "inputs": receipts,
            "baseline": COARSE,
            "training": TRAIN,
            "fields": fit.BASE,
            "predictors": moist_issue.PRED,
            "implementation": digest(Path(moist_issue.__file__)),
            "device": device,
            "arms": ARM_NAMES,
            "prediction_max_error": error,
        },
    )
    net = replay.Generator(device)
    files = {}
    changes = np.zeros((2, 3), "i8")
    gap = 0.0
    for i, k in enumerate(np.unique(a["key"]), 1):
        rows = np.flatnonzero(a["key"] == k)
        ix = a["index"][rows]
        original = rain_fields.read(
            base / k, old["files"][k], old["method"], ("maps",)
        )["maps"][ix]
        fields = rain_fields.read(path / k, rec["files"][k], rec["manifest"], WEATHER)
        z = {name: f[ix] for name, f in fields.items()}
        if any(
            not np.array_equal(z[name], a["site" if name == "name" else name][rows])
            for name in ("name", "lead", "valid")
        ):
            raise ValueError("Generator input drift")
        runs = moist_issue.pack(z, p[rows], net)
        pair = original[:, [0, 2]]
        gap = max(gap, float(abs(pair - runs[:, :2]).max()))
        for j, dbz in enumerate((5.0, 20.0, 35.0)):
            changes[:, j] += ((pair >= dbz) != (runs[:, :2] >= dbz)).sum((0, 2, 3))
        maps = np.concatenate((original, runs[:, 2:]), axis=1)
        file = folder / k
        data = {
            "maps": maps,
            "p": p[rows],
            "index": ix,
            "physical": a["physical"][rows],
            "mask": a["mask"][rows],
            "identity": method,
            "group": a["group"][rows],
        }
        if not file.exists():
            with file.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **data)
            file.with_suffix(".part").replace(file)
        else:
            with np.load(file, allow_pickle=False) as f:
                if any(not np.array_equal(f[u], val) for u, val in data.items()):
                    raise ValueError("Changed forecast")
        files[k] = digest(file)
        if i % 100 == 0:
            LOG.info("Generated %d files %.1fs", i, time.monotonic() - begin)
    if np.max(changes[:, 1:]) > 5:
        raise ValueError(f"Unexpected generator changes {changes}")
    LOG.info(
        "Paired %s",
        freeze(
            folder / "receipt.json",
            {
                "method": method,
                "count": len(p),
                "files": files,
                "max_dbz_difference": gap,
                "repeated_crossings_5_20_35": changes.tolist(),
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    issue(args.root, args.device)
