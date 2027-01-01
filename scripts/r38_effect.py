"""Measure release-specific sensitivity to direct inputs with frozen settings.

The column, satellite motion, decoder weights and thresholds are held fixed.
Hiding an input here has no effect on earlier uses of it by the atmosphere.
Use only development launches. This is a sensitivity check, not a retrain.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_decoder as decoder
from pipeline.plains.pacific_echo import Settings
from scripts.r38_infer import infer
from scripts.r38_verify import (
    ARMS,
    BANDS,
    EVENTS,
    FIELDS,
    Match,
    candidate,
    pick,
    summary,
    verify,
)
from scripts.r38_windows import OBS, Radar, issue_hour, layout

LOG = logging.getLogger(__name__)


def evaluate(
    root: Path,
    path: Path,
    net: decoder.BandNet,
    settings: Settings,
    device: str,
    modes: tuple[str, ...],
) -> tuple:
    stamp = path.stem
    if stamp[:4] != "2025":
        raise ValueError("Only development issues")
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["issue"] != issue_hour(stamp) or meta["version"] != bands.VERSION:
        raise ValueError("Misaligned observation inputs")
    features = np.load(path, mmap_mode="r")
    evidence = np.load(path.parent / "evidence" / path.name)
    raw = [
        infer(features, [net], device, mode).astype("f2").astype("f") for mode in modes
    ]
    with (
        np.load(root / "truth" / f"{stamp}.npz") as f,
        np.load(root / "controls" / f"{stamp}.npz") as c,
    ):
        if (
            not np.array_equal(meta["start"][1], c["t0"])
            or not np.array_equal(f["times"][0], c["t0"])
            or int(c["issue"]) != meta["issue"]
            or int(f["issue"]) != meta["issue"]
            or tuple(c["arms"]) != ARMS[:2]
        ):
            raise ValueError("Mismatched time")
        obs = Radar(f["dbz"], f["ceiling"], f["distance"], f["times"])
        dbz = c["dbz"].astype("f") / 100
    w = layout()[6][OBS].astype("f")
    forecasts = np.stack(
        [candidate(Match(stamp, dbz, obs, z, w, evidence), settings) for z in raw]
    )
    # Verify raw probabilities before the map decision or coastline taper.
    levels = np.asarray(EVENTS)[None, None, :, None, None]
    y = obs.dbz[1:, :, None]
    t = obs.ceiling[1:, :, None, None, None]
    v = (y > -100) & ~((t < levels) & (y >= t))
    losses = np.stack(
        [(((y >= levels) - z) ** 2 * v).sum((-1, -2), dtype=float) for z in raw], -1
    )
    return verify(obs, forecasts), losses


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("net")
    p.add_argument("settings")
    p.add_argument("--features", default="physical")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--omit",
        nargs=2,
        choices=("atms", "wet", "radar", "cloud", "physics", "spectral"),
        default=("atms", "wet"),
    )
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = decoder.load(opt.root / "work" / opt.net / "best.pt", opt.device)
    settings = Settings.read(opt.root / "settings" / f"{opt.settings}.json")
    if settings.response != "distribution" or not net.distribution:
        raise ValueError("Require distribution forecasts")
    modes = (*opt.omit, "none")
    scores = []
    losses = []
    stamps = []
    t = time.monotonic()
    for path in sorted((opt.root / opt.features).glob("2025??????.npy")):
        if not (opt.root / "controls" / path.with_suffix(".npz").name).is_file():
            continue
        a, b = evaluate(opt.root, path, net, settings, opt.device, modes)
        scores.append(a)
        losses.append(b)
        stamps.append(path.stem)
        if len(stamps) % 10 == 0 or len(stamps) == 1:
            LOG.info("%s %d %.1fs", path.stem, len(stamps), time.monotonic() - t)
    dest = opt.root / "scores" / opt.name / "2025"
    dest.mkdir(exist_ok=True, parents=True)
    scores = np.stack(scores)
    losses = np.stack(losses)
    np.savez_compressed(
        dest / "scores.npz",
        scores=scores,
        losses=losses,
        events=EVENTS,
        fields=FIELDS,
        stamps=stamps,
    )
    all_cases = {"n": len(stamps)}
    for tag, (lo, hi) in BANDS.items():
        values = pick(scores, lo, hi)
        result = summary(values, 1000)
        brier = pick(losses, lo, hi).sum(0) / values[..., 0].sum(0).clip(1)
        for i, k in enumerate(EVENTS):
            result[str(k)]["brier"] = brier[i].tolist()
        all_cases[tag] = result
    report = {
        "all": all_cases,
        "omitted": modes,
        "net": opt.net,
        "settings": opt.settings,
    }
    (dest / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    LOG.info("F04-12 FSS20 %s %s", modes, all_cases["middle"]["20"]["fss33"])


if __name__ == "__main__":
    main()
