"""Lock GOES contrasts and report paired Brier differences by valid week.

The check split cannot load before the development receipt and the selected
weight hashes have been frozen. No independent-point confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture import water_fit as model

LOG = logging.getLogger(__name__)
PAIRS = tuple(zip(model.SOURCES[:-1], model.SOURCES[1:], strict=True))
SAMPLES = 8000


def receipts(root: Path, control: bool = False) -> dict:
    files = root / ("smoke" if control else "fits")
    results = {}
    train = set()
    for radar in (True, False):
        for source in model.SOURCES:
            name = model.fitted_name(source, radar)
            path = files / (name + ".pt")
            obj = json.loads(path.with_suffix(".json").read_text())
            info = obj["architecture"]
            if (
                info["group"] != ("smoke" if control else "train")
                or info["source"] != source
                or info["radar"] != radar
                or info["version"] != model.VERSION
                or not control
                and (
                    info["epochs"] != model.EPOCHS
                    or tuple(info["seeds"]) != model.SEEDS
                )
                or obj["digest"] != model.sha(path)
            ):
                raise ValueError("Unexpected model or settings")
            train.add(info["training"])
            results[name] = obj["digest"]
    if len(train) != 1:
        raise ValueError("Training samples differ")
    return {
        "training": train.pop(),
        "models": results,
        "code": {
            p.name: model.sha(p)
            for p in sorted(Path(__file__).parent.glob("water_*.py"))
        },
    }


def lock(root: Path, out: Path) -> dict:
    r = receipts(root)
    dev = json.loads((root / "dev.json").read_text())
    if dev["group"] != "dev" or r != dev["receipts"]:
        raise ValueError("Development scores required for these exact weights")
    record = {
        "receipts": r,
        "development": model.sha(root / "dev.json"),
        "target": "Brier 20 dBZ",
        "contrasts": [
            "radar-middle versus radar-infrared",
            "radar-all versus radar-middle",
        ],
        "block": "7 days",
        "paired_interval": 0.975,
    }
    with out.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    return record


@torch.no_grad()
def infer(raw: np.ndarray, path: Path, device: str) -> np.ndarray:
    fit = torch.load(path, weights_only=True, map_location="cpu")
    spec = fit["info"]
    center, scale = (fit[k].numpy() for k in ("center", "scale"))
    models = []
    for state in fit["state"]:
        net = model.Model()
        net.load_state_dict(state)
        models.append(net.to(device).eval())
    if len(models) != len(spec["seeds"]):
        raise ValueError("Incorrect ensemble member count")
    out = np.empty((len(raw), 2), np.float32)
    for start in range(0, len(raw), 65536):
        s = slice(start, start + 65536)
        data = model.select(
            np.clip((raw[s] - center) / scale, -6, 6), spec["source"], spec["radar"]
        )
        x = torch.from_numpy(data).to(device)
        out[s] = torch.stack([m.forecast(x) for m in models]).mean(dim=0).cpu().numpy()
    if (
        not np.isfinite(out).all()
        or (out < 0).any()
        or (out > 1).any()
        or (out[:, 1] > out[:, 0]).any()
    ):
        raise ValueError("Invalid threshold probabilities")
    return out


def groups(meta: dict) -> dict:
    lead = meta["lead"]
    return {
        "all": lead > 0,
        "early": lead <= 3,
        "middle": (lead > 3) & (lead <= 6),
        "later": lead >= 7,
        "coast": meta["coast"],
        "inland": ~meta["coast"],
        "quiet": meta["initial"] == 0,
        "active": meta["initial"] == 1,
        "paired": meta["available"],
        "timely": meta["timely"],
    }


def totals(
    valid: np.ndarray, y: np.ndarray, p: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict]:
    """Aggregate dates together before resampling. One shared draw per arm."""
    if len(y) != len(valid) or not len(valid) or set(p) != set(model.SOURCES):
        raise ValueError("Unmatched GOES experiment")
    _, index = np.unique(valid // 168, return_inverse=True)
    count = np.bincount(index)
    scores = {}
    for k, pred in p.items():
        if (
            y.shape != pred.shape
            or not np.isfinite(pred).all()
            or not np.isin(y, (0, 1)).all()
        ):
            raise ValueError("Mismatched observations or predictions")
        scores[k] = np.bincount(index, weights=(pred.astype(float) - y) ** 2)
    return count, scores


def compare(valid: np.ndarray, y: np.ndarray, p: dict[str, np.ndarray]) -> dict:
    n, scores = totals(valid, y, p)
    rng = np.random.default_rng(92816)
    order = rng.integers(0, len(n), size=(SAMPLES, len(n)))
    size = n[order].sum(axis=1)
    brier = {k: float(v.sum() / n.sum()) for k, v in scores.items()}
    paired = {}
    for before, after in PAIRS:
        change = scores[after] - scores[before]
        samples = change[order].sum(axis=1) / size
        paired[after] = {
            "minus": before,
            "change": float(change.sum() / n.sum()),
            "interval": np.quantile(samples, [0.0125, 0.9875]).tolist(),
            "relative_skill": float(1 - brier[after] / brier[before])
            if brier[before] > 0
            else None,
            "better_blocks": int((change < 0).sum()),
        }
    return {
        "points": int(n.sum()),
        "weeks": len(n),
        "events": int(y.sum()),
        "forecast_rate": {k: float(v.mean(dtype=float)) for k, v in p.items()},
        "brier": brier,
        "pairs": paired,
    }


def score(root: Path, group: str, device: str, proof: Path | None = None) -> dict:
    out = root / (group + ".json")
    if out.exists():
        raise FileExistsError(out)
    smoke = group == "smoke"
    hashes = receipts(root, smoke)
    if group == "check":
        if not proof:
            raise ValueError("No check without an explicit selection lock")
        frozen = json.loads(proof.read_text())
        if frozen["receipts"] != hashes or frozen["development"] != model.sha(
            root / "dev.json"
        ):
            raise ValueError("Changed candidate, experiment or development receipt")
    elif group not in ("dev", "smoke"):
        raise ValueError("Unsupported forecast group")
    cases = model.load(root / "matrix", group)
    result = {
        "group": group,
        "receipts": hashes,
        "data": cases.fingerprint,
        "dates": len(np.unique(cases.meta["day"])),
        "sites": len(np.unique(cases.meta["site"])),
        "results": {},
    }
    save = {}
    folder = root / ("smoke" if smoke else "fits")
    for radar in (True, False):
        forecasts = {}
        for s in model.SOURCES:
            name = model.fitted_name(s, radar)
            forecasts[s] = infer(cases.x, folder / (name + ".pt"), device)
            save[name] = forecasts[s]
        arms = {}
        for k, mask in groups(cases.meta).items():
            if not mask.any():
                continue
            arms[k] = {
                str(q): compare(
                    cases.meta["valid"][mask],
                    cases.y[mask, i],
                    {s: v[mask, i] for s, v in forecasts.items()},
                )
                for i, q in enumerate((20, 35))
            }
        key = "radar" if radar else "open"
        result["results"][key] = arms
        LOG.info("%s %s %s", group, key, arms["all"]["20"]["brier"])
    with (root / (group + "-predictions.npz")).open("wb") as f:
        np.savez_compressed(f, **save, **cases.meta, y=cases.y)
    out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=("smoke", "dev", "freeze", "check"))
    ap.add_argument("--device", default="mps", choices=["cpu", "mps"])
    ap.add_argument("--lock", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(3)
    if a.group == "freeze":
        lock(a.root, a.lock)
    else:
        score(a.root, a.group, a.device, a.lock)
