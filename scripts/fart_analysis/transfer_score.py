"""Use previously opened two-hour sequences to check transfer before selection."""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import cautious, growth, saturation, screen, transfer
from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring
from scripts.fart_moisture import episode_pairs

LOG = logging.getLogger(__name__)
STATE = None


def candidates() -> dict:
    all_options = growth.candidates()
    return {k: all_options[k] for k in ("storm", "balance")} | cautious.candidates()


def init(root: Path) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    src = root.parent / "episodes/observed/paired.npz"
    if digest(src) != episode_pairs.OBSERVED:
        raise ValueError("Different observations")
    with np.load(src, allow_pickle=False) as f:
        obs = {
            (str(s), int(v)): (at, y)
            for s, v, at, y in zip(
                f["site"], f["valid"], f["at"], f["dbz"], strict=True
            )
        }
    folder = root / "repeat"
    rec = data.read(folder / "receipt.json")
    if digest(folder / "method.json") != rec["manifest"] or data.read(
        folder / "method.json"
    )["script"] != digest(Path(transfer.__file__)):
        raise ValueError("Different forecasts")
    STATE = (obs, folder, rec, saturation.Moisture(saturation.load(root)), candidates())


def part(key: str) -> dict:
    obs, folder, rec, model, rules = STATE
    a = data.load(folder, key, rec)
    evidence = growth.weather(a, model)
    scores = {k: [] for k in rules}
    timing = {k: [] for k in rules}
    for i in range(0, len(evidence), 2):
        v = int(a["valid"][i + 1])
        match = obs.get((str(a["name"][i]), v))
        if match is None:
            continue
        at, truth = match
        if tuple(at) != tuple(a["at"][i]):
            raise ValueError("Radar alignment")
        original = {}
        for name, rule in rules.items():
            rows = []
            same = True
            for j in (0, 1):
                out = rule.apply(evidence[i + j])
                row = screen.frame(a, i + j, out)
                # Represent the two successive hours as the final two slots
                # of the normal three-hour score window, including F59-60.
                # Valid time, issue time, lead and the one-hour lag stay fixed.
                if int(row["offset"]) != j:
                    raise ValueError("Pair order")
                row["offset"] = j + 1
                unchanged = np.array_equal(out, row["maps"][0])
                same &= unchanged
                if unchanged and j in original:
                    entry = original[j]
                else:
                    entry = scoring.single(row, truth[j])
                    if unchanged:
                        original[j] = entry
                scores[name].append(entry)
                rows.append(row)
            if same and 2 in original:
                comparison = original[2]
            else:
                comparison = scoring.pair(*rows, *truth)
                if same:
                    original[2] = comparison
            timing[name].append(comparison)
    return (
        {
            k: {**scoring.pack(scores[k]), **scoring.pack(timing[k], "pair_")}
            for k in rules
        }
        if any(scores.values())
        else {}
    )


def card(a: dict) -> dict:
    result = {}
    hours = a["base"] + a["offset"]
    ends = a["pair_base"] + a["pair_offset"]
    for name, mask, mask_pair in (
        ("earlier", hours < 36, ends < 36),
        ("late", hours >= 36, ends >= 36),
    ):
        total, n = scoring.combine(a, mask, "", 8000)
        sequences, _ = scoring.combine(a, mask_pair, "pair_", 8000)
        scores = total("scores")
        place = total("placed")
        result[name] = {
            "frames": int(mask.sum()),
            "pairs": int(mask_pair.sum()),
            "weeks": n,
            "movement20": scoring.timing(sequences),
            "thresholds": {
                str(int(k)): scoring.decision.measures(scores[:, :, i])
                for i, k in enumerate(scoring.metrics.LEVELS)
            },
            "equal_area20": scoring.decision.paired(scoring.placement.compute(place)),
        }
    result["summary"] = scoring.decision.screen(
        result["late"], result["earlier"], 3.0, False
    )
    result["summary"]["decision"] = "Sensitivity only. End hour assigns transition."
    return result


def run(root: Path, n: int) -> None:
    folder = root / "repeat"
    out = folder / "results"
    out.mkdir(exist_ok=True)
    keys = sorted(data.read(folder / "receipt.json")["files"])
    begin = time.monotonic()
    groups = []
    with ProcessPoolExecutor(max_workers=n, initializer=init, initargs=(root,)) as pool:
        for i, group in enumerate(pool.map(part, keys), 1):
            if group:
                groups.append(group)
            if i == 1 or i % 120 == 0 or i == len(keys):
                LOG.info("%d/%d %.1fs", i, len(keys), time.monotonic() - begin)
    result = {}
    for k, r in candidates().items():
        values = screen.combine([g[k] for g in groups])
        if len(values["pair_start"]) != 6576:
            raise ValueError("Wrong number of paired sequences")
        name = out / f"{k}.npz"
        np.savez_compressed(name, **values)
        result[k] = {"card": card(values), "rule": asdict(r), "file": digest(name)}
        LOG.info(
            "%s %.5f %s",
            k,
            result[k]["card"]["late"]["thresholds"]["20"]["fss33"]["change"],
            result[k]["card"]["summary"]["failed"],
        )
    LOG.info(
        "Sensitivity %s",
        freeze(
            out / "report.json",
            {
                "script": digest(Path(__file__)),
                "forecast": digest(folder / "receipt.json"),
                "measurement": episode_pairs.OBSERVED,
                "code": screen.code(cautious),
                "results": result,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    a = p.parse_args()
    run(a.root, a.workers)
