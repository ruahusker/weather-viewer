"""Time a private full-grid candidate and check edges, motion and handoff.

Use the 3 km maps as published by r29. Evaluate on complete weather
from one issue only, without an observation target. No public files change.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains import refl_gen
from pipeline.plains.grids import Reader, pack, unpack
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import (
    inventory,
    lifecycle,
    national_inputs,
    predict,
    render,
    weather,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import raster

LOG = logging.getLogger(__name__)
THRESHOLDS = (5, 20, 35, 45)


def length(lines: np.ndarray) -> int:
    """Longest run on one scanline. Include a zero between scanlines."""
    flat = np.pad(lines, ((0, 0), (1, 1)), constant_values=False).reshape(-1)
    changes = np.flatnonzero(flat[1:] != flat[:-1])
    return int(np.max(changes[1::2] - changes[::2], initial=0))


def edges(field: np.ndarray, support: np.ndarray) -> list[int]:
    """Longest straight wet/dry boundary along an interior grid edge."""
    keep = support[:-1] & support[1:]
    return [
        max(
            length(keep & field[:-1] & ~field[1:]),
            length(keep & ~field[:-1] & field[1:]),
        )
    ]


def measures(present: np.ndarray, previous: np.ndarray, mask: np.ndarray) -> dict:
    result = {}
    for t in THRESHOLDS:
        now = present >= t
        prior = previous >= t
        item = {
            "area": int(now.sum()),
            "overlap": int((now & prior).sum()),
            "new": int((now & ~prior).sum()),
            "gone": int((prior & ~now).sum()),
        }
        if t <= 20:
            item["axis"] = edges(now, mask) + edges(now.T, mask.T)
        result[str(t)] = item
    return result


def recipe(root: Path, digest: str, device: str) -> tuple[Path, dict, dict]:
    folder = root / ("context-" + device)
    src = folder / "receipt.json"
    if sha(src) != digest:
        raise ValueError("Changed weather")
    reg = json.loads(src.read_bytes())
    path = folder / "identity.json"
    if sha(path) != reg["spec"]:
        raise ValueError("Changed issue identity")
    meta = json.loads(path.read_bytes())
    if (
        meta["archive"] != national_inputs.ARCHIVE
        or meta["stamp"] != national_inputs.STAMP
        or meta["generator"] != weather.GENERATOR
        or meta["device"] != device
        or meta["code"]["national_inputs.py"] != sha(Path(national_inputs.__file__))
        or set(reg["results"]) != {str(h) for h in range(13, 61)}
    ):
        raise ValueError("Unexpected forecast")
    return folder, meta, reg["results"]


@torch.inference_mode()
def decode(
    data: dict,
    h: int,
    init: int,
    model: lifecycle.Learner,
    sample: Interpolation,
    support: np.ndarray,
) -> lifecycle.State:
    if int(data["lead"]) != h or model.development:
        raise ValueError("Wrong lead or weights")
    raw = data["raw"].astype("f")
    p = model.field.grid(raw, sample, init + h, -1)
    area = predict.expand(data["probability"].astype("f"), sample)
    wx = np.zeros((*support.shape, 5), "f")
    wx[..., 3] = 60
    wx[support] = data["weather"].astype("f")
    base = raster(data["base"], refl_gen.CLEAR_DBZ)
    frame = render.Frame.make(base, support, data["noise"].astype("f"), wx, area, p)
    start = lifecycle.growth(p, frame.intensity, frame.height)
    if model.extra is None:
        life = np.zeros_like(start)
    elif isinstance(model.extra, predict.Model):
        life = lifecycle.survival(model.extra.grid(raw, sample, init + h, -1))
    else:
        features = torch.from_numpy(data["physics"][sample.mask].astype("f"))
        z, _ = model.extra(features)
        prob = np.zeros((*sample.mask.shape, 8), "f")
        prob[sample.mask] = z.sigmoid().numpy()
        outcomes = predict.expand(prob, sample)
        if model.source == "hybrid":
            return lifecycle.hybrid_state(frame, outcomes)
        life = lifecycle.survival(outcomes)
    return lifecycle.State(frame, start, life)


def encode(
    base: np.ndarray, estimate: np.ndarray, mask: np.ndarray, h: int
) -> tuple[np.ndarray, np.ndarray]:
    render.check(base, estimate, mask)
    codes = np.stack([pack("reflectivity", m[mask]) for m in (base, estimate)])
    output = raster(unpack("reflectivity", codes[1]), refl_gen.CLEAR_DBZ)
    render.check(base, output, mask)
    if h <= 15 and not np.array_equal(codes[0], codes[1]):
        raise ValueError("Changed protected handoff")
    return codes, output


def run(
    folder: Path,
    digest: str,
    device: str,
    mode: str,
    history: str,
    seal: str,
    out: Path,
) -> None:
    root = folder / "national"
    source, meta, keys = recipe(root, digest, device)
    rule = lifecycle.options()[mode]
    model = lifecycle.Learner.open(folder, history, False, seal)
    if bool(rule.keep) != (model.extra is not None) or out.exists():
        raise ValueError("Timing configuration mismatch or repeated replay")
    out.mkdir()
    spec = {
        "weather": digest,
        "rule": asdict(rule),
        "mode": mode,
        "history": history,
        "seal": seal,
        "compact": inventory.FIELD,
        "supply": inventory.SUPPLY if history == "supply" else "",
        "code": {
            p.name: sha(p)
            for p in (Path(__file__), Path(lifecycle.__file__), Path(render.__file__))
        },
    }
    weather.keyfile(out / "protocol.json", spec)
    support = grid.mask()
    sample = Interpolation(support[2::5, 2::5], support.shape, 2)
    rd = Reader(root / "issued", meta["stamp"])
    prior = raster(rd._row("reflectivity", 12), refl_gen.CLEAR_DBZ)
    old = new = prior
    results = {}
    for h in range(13, 61):
        key = f"f{h:02d}.npz"
        path = source / key
        if sha(path) != keys[str(h)]["digest"]:
            raise ValueError("Altered weather")
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z}
        if not np.array_equal(arrays["base"], rd._row("reflectivity", h)):
            raise ValueError("Control differs from published analysis")
        cpu = time.process_time()
        begin = time.monotonic()
        state = decode(arrays, h, meta["init"], model, sample, support)
        pred = rule.apply(state, h)
        elapsed = time.monotonic() - begin
        used = time.process_time() - cpu
        raw = state.base
        codes, estimate = encode(raw, pred, support, h)
        del state, arrays
        with (out / key).open("xb") as stream:
            np.savez_compressed(stream, maps=codes)
        results[str(h)] = {
            "file": sha(out / key),
            "wall": elapsed,
            "cpu": used,
            "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "changed": int(np.sum(codes[0] != codes[1])),
            "r29": measures(raw, old, support),
            "trial": measures(estimate, new, support),
        }
        old, new = raw, estimate
        if h % 6 == 0 or h == 13:
            LOG.info(
                "F%02d. Adjusted %d cells in %.2fs",
                h,
                results[str(h)]["changed"],
                elapsed,
            )
    weather.keyfile(out / "receipt.json", {"spec": spec, "scores": results})
    LOG.info("National diagnostic %s", sha(out / "receipt.json"))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("digest")
    cli.add_argument("mode", choices=list(lifecycle.options()))
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument(
        "--history", choices=(*lifecycle.PHYSICAL, "none", "supply"), default="none"
    )
    cli.add_argument("--seal", default="")
    a = cli.parse_args()
    run(a.folder, a.digest, a.device, a.mode, a.history, a.seal, a.out)
