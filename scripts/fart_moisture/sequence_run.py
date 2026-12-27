"""Freeze and predict independent three-hour radar sequences, with no radar reader.

The verification program can only accept finished batches matching the calendar,
code, forecast receipt and model hashes. Scan paths are excluded from predictors.
No forecast is restarted due to a missed echo or other verification result.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import (
    replay,
    sequence_inputs,
    spatial_fit,
    spatial_score,
    spatial_tiles,
)
from scripts.fart_moisture.distribution import Structure, Synthesis, probabilities
from scripts.fart_moisture.environment import STRIDE, TILE, WIDTH
from scripts.fart_moisture.forecasts import GRID_PINS, PINS, sha
from scripts.fart_moisture.spatial_maps import FIXED, SEED, WEIGHTS, Weather, reference

LOG = logging.getLogger(__name__)
PREDICTORS = ("soundings", "point", "path", "field", "field_path")
FAST = replace(FIXED, center=0.17)
PRIORS = {
    "soundings": ("soundings", FIXED),
    "P170": ("field_path", FAST),
    "profile170": ("soundings", FAST),
    "point170": ("point", FAST),
    "path170": ("path", FAST),
    "field170": ("field", FAST),
}
BASES = ("r27e", *PRIORS)
# Independent changes to the conditioning and probabilities use the same
# network for both the core map and its probability fields in each case.
ANCHORS = {
    "candidate": "P170",
    "round": "P170",
    "profile": "profile170",
    "point": "point170",
    "path": "path170",
    "field": "field170",
}
METHODS = (*BASES, *ANCHORS)
GROUP = 3
SIZE = 10590
VOLUMES = 2118
VERSION = 1
CODE = (
    "distribution",
    "spatial_score",
    "sequence_run",
    "sequence_inputs",
    "spatial_maps",
    "replay",
    "forecasts",
    "environment",
    "lift",
    "metrics",
    "placement",
    "samples",
    "score_live",
    "sequence_verify",
)


def digest(data: object) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def methods() -> dict:
    folder = Path(__file__).resolve().parent
    code = {f"{k}.py": sha(folder / f"{k}.py") for k in CODE}
    for k in ("refl_gen", "moisture_echo", "moisture_lift", "kinematics"):
        code[k + ".py"] = sha(Path(gen.__file__).parent / f"{k}.py")
    return dict(spatial_fit.code(), **code)


def roster(root: Path) -> tuple[list, dict]:
    if sha(root / "design.json") != sequence_inputs.CALENDAR:
        raise ValueError("Changed independent calendar")
    meta = json.loads((root / "main.json").read_bytes())
    if meta["sequences"] != sequence_inputs.CALENDAR or meta["manifest"] != {
        p.name: s for p, s in PINS.items()
    }:
        raise ValueError("Unknown environment")
    design = json.loads((root / "design.json").read_bytes())
    index = {
        (s["valid"], lead): s["sites"]
        for s in design["design"]
        for lead in design["leads"]
    }
    paths, scans, groups = {}, {}, {}
    seen = set()
    for j in meta["cases"]:
        issue, h, target, offset, start = (
            j[k] for k in ("issue", "lead", "valid", "offset", "base")
        )
        intended = index[target - offset, start]
        if (
            target != issue + h
            or h != start + offset
            or not 0 <= offset < 3
            or (issue, h) in seen
            or j["year"] != 2026
            or j["key"] != f"{issue}-{h:02d}"
        ):
            raise ValueError("Wrong forecast sequence")
        seen.add((issue, h))
        job = {k: v for k, v in j.items() if k != "sites"}
        for s in j["sites"]:
            name = s["site"]
            if (
                name not in intended
                or (name, issue, h) in paths
                or scans.setdefault((target, name), s["scan"]) != s["scan"]
            ):
                raise ValueError("Mismatched site or scan")
            paths[name, issue, h] = s
            groups.setdefault((name, issue, start), []).append(job)
    flat = []
    for (name, issue, start), items in sorted(groups.items()):
        ordered = sorted(items, key=lambda j: j["lead"])
        flat.append([(name, job) for job in ordered])
    if (
        len(index) != 600
        or len(seen) != 1800
        or len(paths) != SIZE
        or len(scans) != VOLUMES
        or len(set(scans.values())) != VOLUMES
    ):
        raise ValueError("Incomplete sequence manifest")
    return flat, paths


def manifest(root: Path, selection: Synthesis, fits: dict) -> dict:
    rows, paths = roster(root)
    return {
        "version": VERSION,
        "calendar": sequence_inputs.CALENDAR,
        "observed_ids": digest(sorted([*k, v["scan"]] for k, v in paths.items())),
        "forecast_ids": digest(rows),
        "cases": SIZE,
        "scans": VOLUMES,
        "consecutive_pairs": sum(
            b[1]["lead"] == a[1]["lead"] + 1
            for r in rows
            for a, b in itertools.pairwise(r)
        ),
        "releases": {p.name: s for p, s in (PINS | GRID_PINS).items()},
        "fits": fits,
        "profiles": WEIGHTS,
        "code": methods(),
        "seed": SEED,
        "group_size": GROUP,
        "priors": {k: [a, asdict(b)] for k, (a, b) in PRIORS.items()},
        "order": list(METHODS),
        "anchors": ANCHORS,
        "synthesis": asdict(selection),
        "primary": {
            "threshold": 20,
            "square_km": 33,
            "from": 36,
            "through": 60,
            "method": "candidate",
            "references": ["r27e", "soundings"],
            "week_draws": 8000,
            "interval": 0.975,
        },
    }


def weather_wind(wind: np.ndarray) -> np.ndarray:
    if wind.shape != (WIDTH, WIDTH, 2) or np.isinf(wind).any():
        raise ValueError("Invalid steering")
    y, x = np.indices((TILE, TILE), dtype="f")
    x = (x - TILE // 2) / STRIDE + WIDTH // 2
    y = (y - TILE // 2) / STRIDE + WIDTH // 2
    return cv2.remap(np.nan_to_num(wind), x, y, cv2.INTER_LINEAR)


def advect(state: gen.AdvectedNoise, wind: np.ndarray) -> None:
    delta = wind * (1.852 / 3.0)
    state.step(delta[..., 0].clip(-12, 12), -delta[..., 1].clip(-12, 12))


def spin(site: str, issue: int, flow: np.ndarray) -> gen.AdvectedNoise:
    """Match the initial six-step spin-up, retaining the random state."""
    seed = int.from_bytes(
        hashlib.sha256(f"{site}:{issue}:{SEED}".encode()).digest()[:8], "little"
    )
    state = gen.AdvectedNoise(seed, TILE, TILE)
    prior = weather_wind(flow[0])
    for steps, wind in zip((3, 2, 1), flow[1:], strict=True):
        current = weather_wind(wind)
        for i in range(1, steps + 1):
            advect(state, prior + (current - prior) * (i / steps))
        prior = current
    return state


def simulate(
    s: Synthesis, weather: Weather, levels: dict, random: np.ndarray, maps: np.ndarray
) -> np.ndarray:
    expanded = {
        k: probabilities(
            layer, weather.interpolate.mask, (TILE, TILE), TILE // 2 % STRIDE
        )
        for k, layer in levels.items()
    }
    generated = {}
    states = {}
    for key, anchor in ANCHORS.items():
        if anchor not in states:
            states[anchor] = Structure.prepare(
                weather.support,
                random,
                maps[BASES.index(anchor)],
                weather.fine[..., [0, 1, 2, 10, 11]],
            )
        recipe = replace(s, align=0.0) if key == "round" else s
        generated[key] = recipe.predict(states[anchor], expanded[PRIORS[anchor][0]])
    values = np.stack([*maps, *generated.values()])
    if values.shape != (len(METHODS), TILE, TILE) or not np.isfinite(values).all():
        raise ValueError("Invalid simulated reflectivity")
    return values


def networks(folder: Path, device: str) -> tuple:
    bundle = {k: spatial_score.load(folder, k, device) for k in PREDICTORS[1:]}
    return {k: v for k, (v, _) in bundle.items()}, {
        k: v for _, r in bundle.values() for k, v in r.items()
    }


class Predictor:
    def __init__(self, device: str, weights: Path, nets: dict, recipe: Synthesis):
        self.device = device
        self.recipe = recipe
        self.simple = reference(weights)
        self.nets = nets
        self.generator = replay.Generator(device)

    def batch(self, root: Path, groups: list) -> dict:
        cases, fields = [], []
        for path in groups:
            prior = state = None
            for name, job in path:
                x = Weather.load(root, name, job)
                at, profile, travel, local = spatial_tiles.features(root, name, job)
                if not np.array_equal(x.at, at):
                    raise ValueError("Weather and predictions at different sites")
                key = (name, job["issue"], job["lead"])
                if prior == (*key[:2], key[2] - 1):
                    advect(state, weather_wind(x.flow[-1]))
                else:
                    state = spin(*key[:2], x.flow)
                prior = key
                # AdvectedNoise replaces the array on every step.
                cases.append((name, job, x, state.field))
                fields.append((profile, local, travel))
        arguments = tuple(
            spatial_fit.tensor(np.stack(v).astype("f2"), self.device)
            for v in zip(*fields, strict=True)
        )
        predicted = {
            k: spatial_score.probability(net, arguments) for k, net in self.nets.items()
        }
        buffers = ([], [], [])
        levels = []
        for i, (_, _, x, z) in enumerate(cases):
            layer = {
                "soundings": self.simple.predict(x.profile),
                **{k: a[i] for k, a in predicted.items()},
            }
            levels.append(layer)
            processed = x.prepare(PRIORS, {k: x.expand(v) for k, v in layer.items()}, z)
            for dest, part in zip(buffers, processed, strict=True):
                dest.extend(part)
        refs = self.generator.apply(*buffers).reshape(
            len(cases), len(BASES), TILE, TILE
        )
        results = []
        for (name, j, x, z), layers, bases in zip(cases, levels, refs, strict=True):
            values = simulate(self.recipe, x, layers, z, bases)
            results.append(
                {
                    "sites": name,
                    "valid": j["valid"],
                    "leads": j["lead"],
                    "issues": j["issue"],
                    "at": x.at,
                    "offset": j["offset"],
                    "support": x.support,
                    "maps": values,
                    "p": np.stack([layers[k] for k in PREDICTORS]),
                    "near": x.fine[..., 12:14].astype("f2"),
                }
            )
        return {k: np.stack([r[k] for r in results]) for k in results[0]}


def write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def run(a: argparse.Namespace) -> None:
    start = time.monotonic()
    nets, fits = networks(a.models, a.device)
    if a.freeze:
        if a.lock.exists():
            raise FileExistsError(a.lock)
        reference(a.simple)
        dev = json.loads(a.freeze.read_bytes())["bands"]
        if dev["mode"] != "field_path":
            raise ValueError("Wrong probability network")
        write(a.lock, manifest(a.root, Synthesis(**dev["parameters"]), fits))
        LOG.info("Selected %s", sha(a.lock))
        return
    if sha(a.lock) != a.sha:
        raise ValueError("Missing or changed selection")
    lock = json.loads(a.lock.read_bytes())
    s = Synthesis(**lock["synthesis"])
    if manifest(a.root, s, fits) != lock:
        raise ValueError("Unexpected sequence specification")
    predictor = Predictor(a.device, a.simple, nets, s)
    groups, _ = roster(a.root)
    if a.dev:
        from scripts.fart_moisture import samples

        rows = [
            [(site["site"], dict(job, offset=0))]
            for pairs in samples.plan(a.dev, "dev").values()
            for job, site in pairs
        ]
        trial = predictor.batch(a.dev, rows[:: len(rows) // 9][:9])
        if not np.isfinite(trial["near"]).all() or np.any(
            (trial["near"] < 0) | (trial["near"] > 1)
        ):
            raise ValueError("Invalid operational echo probability")
        LOG.info("2025 pilot %s %.2fs", trial["maps"].shape, time.monotonic() - start)
        return
    folder = a.root / "issued"
    folder.mkdir(exist_ok=True)
    marker = folder / "progress.json"
    receipt = {"lock": a.sha, "device": a.device, "files": {}}
    if marker.exists():
        saved = json.loads(marker.read_bytes())
        if {**saved, "files": {}} != receipt:
            raise ValueError("Incomplete forecast from another build")
        receipt = saved
    total = 0
    for i in range(0, len(groups), GROUP):
        rows = groups[i : i + GROUP]
        target = folder / f"b{i:04d}.npz"
        total += sum(map(len, rows))
        if target.name in receipt["files"]:
            if sha(target) != receipt["files"][target.name]:
                raise ValueError("Unexpected modified sealed prediction")
            continue
        if shutil.disk_usage(folder).free < 11 * 2**30:
            raise OSError("Preserve machine reserve")
        out = predictor.batch(a.root, rows)
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **out)
        tmp.replace(target)
        receipt["files"][target.name] = sha(target)
        write(marker, receipt)
        if i % (GROUP * 18) == 0 or total == SIZE:
            LOG.info("Predicted %s/%s %.1fs", total, SIZE, time.monotonic() - start)
    if total != SIZE or len(receipt["files"]) != (len(groups) + GROUP - 1) // GROUP:
        raise ValueError("Incomplete or extraneous forecast files")
    write(folder / "complete.json", {**receipt, "total": total})
    LOG.info(
        "Finished %s %.1fs", sha(folder / "complete.json"), time.monotonic() - start
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("simple", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--sha")
    p.add_argument("--dev", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(p.parse_args())
