"""Fit two FART rain-probability corrections through the existing generator.

Leave all leads from each held-out date and its verifying radar out of
every fit used on that date. This is 2025 development, never release data.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.observations import instant
from scripts.fart_analysis import (
    development,
    ingredients,
    moist_issue,
    moist_resolution,
    rain_fields,
)
from scripts.fart_analysis import moist_learn as fit
from scripts.fart_analysis import moist_response as response
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import SHARP

LOG = logging.getLogger(__name__)
SEEDS = (273, 602)
BATCH = 6
EPOCHS = 4


def prepare(root: Path) -> dict:
    a = fit.prepare(root, "plume30")
    if digest(root / "moist/plume30/learn/receipt.json") != moist_resolution.TRAIN:
        raise ValueError("Different development set")
    del a["y"]
    source = ingredients.source(root, 2025)
    rec = read(source / "receipt.json")
    path, index = rain_fields.source(ingredients.records(root, 2025), 2025)
    if digest(path / "receipt.json") != moist_issue.PRED or set(index["files"]) != set(
        a["key"]
    ):
        raise ValueError("Unmatched generator inputs")
    labels = development.read(root)
    n = len(a["lead"])
    weather = np.empty((n, 128, 128, 12), "f2")
    noise = np.empty((n, 128, 128), "f")
    obs = np.full((n, 128, 128), -100.0, "f")
    baseline = np.empty_like(obs)
    mask = np.empty((n, 25, 25), bool)
    scalar = np.empty((n, 7), "f")
    selected = np.zeros(n, bool)
    for j, k in enumerate(sorted(index["files"]), 1):
        z = rain_fields.read(
            path / k, index["files"][k], index["manifest"], moist_resolution.WEATHER
        )
        saved = rain_fields.read(
            source / k, rec["files"][k], rec["manifest"], ("base", "offset")
        )
        rows = np.flatnonzero(a["key"] == k)
        if not np.array_equal(
            saved["offset"], np.tile([0, 1, 2], len(rows) // 3)
        ) or any(
            not np.array_equal(z[s], a["site" if s == "name" else s][rows])
            for s in ("name", "lead", "valid")
        ):
            raise ValueError("Unpaired case")
        x = z["weather"]
        response.check_inputs(x)
        weather[rows] = x[..., :12]
        noise[rows] = z["noise"]
        mask[rows] = z["coarse"]
        baseline[rows] = saved["base"]
        # Omit inputs with no useful generator gradient during fitting.
        # Keep all three maps whenever one is active. Forecast and score all.
        selected[rows] = (x[..., 0].max((1, 2)) > 0.085) | (
            x[..., 1].max((1, 2)) > 0.006
        )
        for i in rows:
            t = int(a["valid"][i])
            h = int(a["lead"][i])
            stamp = instant(t)
            scalar[i] = gen.make_scalar_cond(
                h, 0.0, stamp.hour, stamp.timetuple().tm_yday
            )
            y = labels.get((str(a["site"][i]), t))
            if y is not None:
                obs[i] = np.where(np.isfinite(y), y, -100.0)
        if j % 180 == 0:
            LOG.info("Atmosphere %d/%d", j, len(index["files"]))
    a.update(
        weather=weather,
        noise=noise,
        mask=mask,
        obs=obs,
        base=baseline,
        scalar=scalar,
        active=selected.reshape(-1, 3).any(1),
        scale=response.scale(a["lead"]),
    )
    if not np.all(
        a["valid"].reshape(-1, 3) == a["valid"][::3, None] + np.arange(3)
    ) or not np.all(a["lead"].reshape(-1, 3) == a["lead"][::3, None] + np.arange(3)):
        raise ValueError("Unmatched valid time")
    LOG.info("Active sequences %d of %d", int(a["active"].sum()), len(a["active"]))
    return a


def inputs(a: dict, rows: np.ndarray, name: str, device: str) -> torch.Tensor:
    x = a["x"][rows].astype("f")
    if name == "columns":
        x[..., fit.N_BASE :] = 0
    elif name != "moist":
        raise ValueError("Unrecognized input")
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(device)


def train(
    net: torch.nn.Module,
    generator: torch.nn.Module,
    indices: np.ndarray,
    a: dict,
    seed: int,
    name: str,
    device: str,
) -> None:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    weights = torch.from_numpy(response.optical_weights()).to(device)
    groups = indices[::3] // 3
    if not np.array_equal((groups[:, None] * 3 + np.arange(3)).ravel(), indices):
        raise ValueError("Partial sequence")
    groups = groups[a["active"][groups]]
    for epoch in range(EPOCHS):
        start = time.monotonic()
        if epoch == EPOCHS - 1:
            optimizer.param_groups[0]["lr"] = 0.0006
        order = rng.permutation(groups)
        metrics = []
        for j in range(0, len(order), BATCH):
            ids = (order[j : j + BATCH, None] * 3 + np.arange(3)).ravel()

            def tensor(key: str, rows: np.ndarray = ids) -> torch.Tensor:
                return torch.from_numpy(a[key][rows].astype("f", copy=False)).to(device)

            pred = net(inputs(a, ids, name, device))
            gain = (
                response.spread(pred, weights, tensor("mask")[:, None])
                * tensor("scale")[:, None, None, None]
            )
            c, s = response.torch_channels(tensor("weather").permute(0, 3, 1, 2), gain)
            z = generator(tensor("noise")[:, None], c, tensor("scalar"))
            dbz = gen.apply_dry_guardrail(z, c, s) * gen.DBZ_SCALE
            cost = response.loss(
                dbz, gain, tensor("obs")[:, None], tensor("base")[:, None]
            )
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.45)
            optimizer.step()
            metrics.append(cost.detach())
        mean = float(torch.stack(metrics).mean().cpu())
        if not np.isfinite(mean):
            raise ValueError("Nonfinite training loss")
        LOG.info(
            "%s %d epoch %d loss %.6f %.1fs",
            name,
            seed,
            epoch + 1,
            mean,
            time.monotonic() - start,
        )


def infer(
    a: dict, net: torch.nn.Module, name: str, ids: np.ndarray, device: str
) -> np.ndarray:
    with torch.no_grad():
        net.eval()
        z = torch.cat(
            [
                net(inputs(a, b, name, device))
                for b in np.array_split(ids, int(np.ceil(len(ids) / 96)))
            ]
        )
        return z[:, 0].cpu().numpy()


def run(root: Path, device: str) -> None:
    begin = time.monotonic()
    out = root / "moist/response/learn"
    out.mkdir(exist_ok=True, parents=True)
    recipe = freeze(
        out / "method.json",
        {
            "train": digest(Path(__file__)),
            "adapt": digest(Path(response.__file__)),
            "generator": digest(Path(gen.__file__)),
            "weights": digest(SHARP / "sharp_best.pt"),
            "source": moist_issue.PRED,
            "radar": fit.OBS,
            "features": moist_resolution.TRAIN,
            "modes": response.FITTED,
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "device": device,
            "folds": fit.N_FOLDS,
            "batch": BATCH,
        },
    )
    a = prepare(root)
    ref = replay.Generator(device).net
    result = np.full((len(a["lead"]), 25, 25, 2), np.nan, "f")
    for k in range(fit.N_FOLDS):
        training, test = fit.folds(a, k)
        for code, name in enumerate(response.FITTED):
            preds = []
            for init in SEEDS:
                seed = init + k * 71
                torch.manual_seed(seed)
                net = response.layers().to(device, memory_format=torch.channels_last)
                file = out / f"{name}-{k}-{init}.pt"
                if file.exists():
                    z = torch.load(file, weights_only=True, map_location="cpu")
                    if z["name"] != file.name or z["method"] != recipe:
                        raise ValueError("Wrong fold weights")
                    net.load_state_dict(z["state"])
                else:
                    train(net, ref, training, a, seed, name, device)
                    torch.save(
                        {
                            "name": file.name,
                            "method": recipe,
                            "state": net.state_dict(),
                        },
                        file.with_suffix(".part"),
                    )
                    file.with_suffix(".part").replace(file)
                preds.append(infer(a, net, name, test, device))
            result[test, :, :, code] = (
                np.mean(preds, axis=0) * a["scale"][test, None, None]
            )
            LOG.info(
                "%s withheld %d, maps %d total %.1fs",
                name,
                k,
                len(test),
                time.monotonic() - begin,
            )
    if (
        not np.isfinite(result).all()
        or np.max(abs(result)) > 1
        or np.any(result[a["lead"] <= 15] != 0)
    ):
        raise ValueError("Unexpected probability adjustment")
    f = out / "corrections.npz"
    if not f.exists():
        with f.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(
                stream,
                gains=result,
                identity=recipe,
                **{k: a[k] for k in ("site", "key", "lead", "valid", "group")},
            )
        f.with_suffix(".part").replace(f)
    with np.load(f, allow_pickle=False) as q:
        if str(q["identity"]) != recipe or not np.allclose(
            q["gains"], result, atol=2e-6
        ):
            raise ValueError("Reproduction changed")
    LOG.info(
        "Correction %s",
        freeze(
            out / "receipt.json",
            {
                "method": recipe,
                "gains": digest(f),
                "files": {f.name: digest(f) for f in out.glob("*.pt")},
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps", choices=("cpu", "mps"))
    z = p.parse_args()
    run(z.root, z.device)
