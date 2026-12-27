"""Hold one June weather launch fixed and vary only the physics sent to FART.

This is a deployment sensitivity check on one previously used date. Report
direct storm discrimination and downstream changes, with no inference
about other weather, no selection between network variants, and no promotion.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    cell_metrics,
    development,
    ingredients,
    moist_apply,
    moist_compare,
    moist_issue,
    moist_learn,
    moist_resolution,
    moist_response,
    moist_train,
    rain_fields,
)
from scripts.fart_analysis import moist_delivery as packets
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import metrics, replay
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
FIXED = {
    "plume12": "8af6a02fdc82aff532fa120780769229fb866aee2e49aace7056cf36cae09f31",
    "plume6": "c5cfda2301b86ffe3bf059ff59bf6e14baa7f0866e25c7d43fe8f902bedaf620",
}
FIT = "60fe82071c798f11959405caa156283544053a4939f9eafe2881d52881ee07d6"
ISSUED = "4f5fc7e0cf5690fd8638f3ab6f947a93943d68c77a3a983a8f4d5bbca8b66a9c"
COARSE = "12147e7cb5310a8554b62c2ed2d598800c7c9bf7774986403a48ddacc002bdb5"


def patch(x: np.ndarray, site: str) -> np.ndarray:
    r, c = center(site)
    if r % 5 != 2 or c % 5 != 2:
        raise ValueError("Off the national interpolation centers")
    a = x[r // 5 - 12 : r // 5 + 13, c // 5 - 12 : c // 5 + 13]
    if a.shape != (25, 25, 11) or not np.all(a[..., -1] > 0.99):
        raise ValueError("Missing physical field")
    return a


def pair(root: Path, tag: str, pin: str) -> dict:
    archive = packets.load(root, tag, pin)
    src = root / "moist/plume30" / f"{packets.LAUNCH}.npz"
    if digest(src) != COARSE:
        raise ValueError("Different baseline")
    with np.load(src, allow_pickle=False) as z:
        if (
            str(z["source"]) != packets.DRIVER
            or int(z["issue"]) != packets.LAUNCH
            or len(z["lead"]) != 108
        ):
            raise ValueError("Different time")
        return {
            (str(s), packets.LAUNCH, int(h)): [x, patch(archive[int(h)], str(s))]
            for s, h, x in zip(z["site"], z["lead"], z["x"], strict=True)
        }


def infer(root: Path, a: dict, device: str) -> np.ndarray:
    path = root / "moist/response/learn"
    r = read(path / "receipt.json")
    method = read(path / "method.json")
    if (
        digest(path / "receipt.json") != FIT
        or digest(path / "method.json") != r["method"]
        or method["train"] != digest(Path(moist_train.__file__))
        or method["adapt"] != digest(Path(moist_response.__file__))
    ):
        raise ValueError("Unexpected prior fit")
    folds = np.unique(a["group"] % moist_learn.N_FOLDS)
    if len(folds) != 1:
        raise ValueError("Only one weather date")
    k = int(folds[0])
    selected = {"x": a["x"].reshape(-1, 25, 25, moist_learn.N_FULL)}
    out = []
    for seed in moist_train.SEEDS:
        file = path / f"moist-{k}-{seed}.pt"
        if digest(file) != r["files"][file.name]:
            raise ValueError("Changed neural network")
        b = torch.load(file, weights_only=True, map_location="cpu")
        if b["method"] != r["method"] or b["name"] != file.name:
            raise ValueError("Unpaired model")
        net = moist_response.layers().to(device, memory_format=torch.channels_last)
        net.load_state_dict(b["state"])
        out.append(
            moist_train.infer(
                selected, net, "moist", np.arange(len(selected["x"])), device
            )
        )
    pred = np.mean(out, axis=0).reshape(len(a["lead"]), 2, 25, 25)
    return (
        np.moveaxis(pred, 1, -1) * moist_response.scale(a["lead"])[:, None, None, None]
    )


def issue(root: Path, folder: Path, tag: str, pin: str, device: str) -> str:
    v, sha = moist_issue.validation(root, "plume30")
    if sha != moist_resolution.TRAIN:
        raise ValueError("Unrecognized weather archive")
    a = moist_resolution.predictors(root, pair(root, tag, pin), v)
    p = infer(root, a, device)
    source = root / "moist/response/forecast"
    index = read(source / "receipt.json")
    weather, rec = rain_fields.source(ingredients.records(root, 2025), 2025)
    if (
        digest(source / "receipt.json") != ISSUED
        or digest(weather / "receipt.json") != moist_issue.PRED
    ):
        raise ValueError("Different control or pre-generation weather")
    ref = root / "moist/response/learn"
    fits = read(ref / "receipt.json")
    with np.load(ref / "corrections.npz", allow_pickle=False) as c:
        if digest(ref / "corrections.npz") != fits["gains"]:
            raise ValueError("Different correction")
        take = (c["valid"] - c["lead"]) == packets.LAUNCH
        if not np.allclose(c["gains"][take, ..., 1], p[..., 0], atol=2e-5) or any(
            not np.array_equal(c[k][take], a[k])
            for k in ("site", "lead", "valid", "key")
        ):
            raise ValueError("Did not reproduce 30 km correction")
    net = replay.Generator(device)
    maps = []
    drift = 0
    for key in np.unique(a["key"]):
        sel = np.flatnonzero(a["key"] == key)
        ix = a["index"][sel]
        original = rain_fields.read(
            source / key, index["files"][key], index["method"], ("maps",)
        )["maps"][ix]
        fields = rain_fields.read(
            weather / key, rec["files"][key], rec["manifest"], moist_resolution.WEATHER
        )
        d = {k: z[ix] for k, z in fields.items()}
        if (
            not np.array_equal(d["name"], a["site"][sel])
            or not np.array_equal(d["lead"], a["lead"][sel])
            or not np.all(d["valid"] - d["lead"] == packets.LAUNCH)
        ):
            raise ValueError("Wrong station input")
        raw = moist_apply.issue_fields(d, p[sel], net)
        drift += int(
            np.count_nonzero((raw[:, :2] >= 20) != (original[:, [0, 2]] >= 20))
        )
        maps.append(np.concatenate([original, raw[:, 2:]], axis=1))
    if drift:
        raise ValueError("Original threshold decisions changed")
    data = {
        "physical": a["physical"],
        "maps": np.concatenate(maps),
        "site": a["site"],
        "lead": a["lead"],
        "valid": a["valid"],
        "mask": a["mask"],
        "gain": p,
    }
    sig = freeze(
        folder / "method.json",
        {
            "identity": digest(Path(__file__)),
            "packet": pin,
            "controls": ISSUED,
            "lead": packets.LAUNCH,
            "fit": FIT,
            "coarse": COARSE,
            "application": digest(Path(moist_apply.__file__)),
            "device": device,
            "treatment": tag,
        },
    )
    f = folder / "forecast.npz"
    if not f.exists():
        with f.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, identity=sig, **data)
        f.with_suffix(".part").replace(f)
    with np.load(f, allow_pickle=False) as z:
        if str(z["identity"]) != sig or any(
            not np.array_equal(z[k], x) for k, x in data.items()
        ):
            raise ValueError("Forecast changed")
    return digest(f)


def verify(root: Path, folder: Path, tag: str, forecast: str) -> None:
    if (
        digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
    ):
        raise ValueError("Different radar labels")
    a = rain_fields.read(
        folder / "forecast.npz", forecast, digest(folder / "method.json")
    )
    obs = development.read(root)
    totals = []
    direct = []
    cores = []
    n = 0
    changed = 0
    for i, (s, t) in enumerate(zip(a["site"], a["valid"], strict=True)):
        y = obs.get((str(s), int(t)))
        if y is None:
            continue
        n += 1
        maps = a["maps"][i]
        m = metrics.Match(y, maps[0])
        totals.append(np.stack([m.score(x) for x in maps]))
        changed += int(np.sum(m.valid & ((maps[2] >= 20) != (maps[3] >= 20))))
        centers = [cell_metrics.peaks(z, m.valid, 35) for z in (y, *maps)]
        cores.append(
            np.stack([cell_metrics.match(z, centers[0], 24) for z in centers[1:]])
        )
        d = moist_compare.direct(
            a["physical"][i],
            np.zeros((25, 25, 2, 2), "f"),
            a["mask"][i],
            moist_learn.aggregate(y),
        )
        direct.append(d)
    if n < 95:
        raise ValueError("Too little measured weather")
    sums = np.sum(totals, axis=0)
    counts = np.sum(cores, axis=0)
    scored = metrics.scores(sums)
    area = sum(d["valid"] for d in direct)
    measured = sum(d["actual"] for d in direct) / area
    hits = sum(d["hits"] for d in direct) / (area * 0.05)
    results = {}
    for j, name in enumerate(("public", "columns", "plume30", tag)):
        row = scored[j, metrics.LEVELS.tolist().index(20)]
        results[name] = {
            "cores": counts[j, :3].astype(int).tolist(),
            **{
                k: float(row[metrics.SCORES.index(k)])
                for k in ("fss33", "csi", "detection", "far")
            },
        }
    record = {
        "maps": n,
        "issue": packets.LAUNCH,
        "forecast": forecast,
        "changed_20": changed,
        "mask_size": int(sums[0, 0, 0]),
        "results": results,
        "physics": ["plume30", tag],
        "observed_fraction": measured.tolist(),
        "measured_top_five": {
            k: hits[:, j].tolist() for j, k in enumerate(moist_compare.SIGNALS[:4])
        },
        "absolute_gain_change": float(
            abs(a["gain"][..., 0] - a["gain"][..., 1]).mean()
        ),
    }
    LOG.info(
        "Development sensitivity %s %d maps %d cells %s",
        tag,
        n,
        changed,
        freeze(folder / "review.json", record),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag", choices=tuple(packets.TAGS))
    p.add_argument("--deep-receipt")
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    a = p.parse_args()
    pin = FIXED.get(a.tag) or a.deep_receipt
    if not pin:
        raise ValueError("Require delivered field receipt")
    dest = a.root / "moist/sensitivity" / a.tag
    dest.mkdir(exist_ok=True, parents=True)
    prediction = issue(a.root, dest, a.tag, pin, a.device)
    LOG.info("Forecast %s", prediction)
    verify(a.root, dest, a.tag, prediction)
