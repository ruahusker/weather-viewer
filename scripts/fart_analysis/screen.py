"""Paired development checks on 2025 storm sequences, never the held-out set."""

from __future__ import annotations

import argparse
import importlib
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import development, growth, saturation
from scripts.fart_analysis import ingredients as source
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring
from scripts.fart_moisture import late_decision, metrics, placement, sequence_common

LOG = logging.getLogger(__name__)
STATE = None


def code(module) -> dict:
    return {
        x.__name__: digest(Path(x.__file__))
        for x in (
            module,
            growth,
            source,
            saturation,
            development,
            scoring,
            metrics,
            placement,
            late_decision,
            sequence_common,
        )
    }


def init(root: Path, method: str) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    module = importlib.import_module("scripts.fart_analysis." + method)
    folder = source.source(root, 2025)
    STATE = (
        module,
        module.candidates(),
        saturation.Moisture(saturation.load(root)),
        folder,
        source.read(folder / "receipt.json"),
        development.read(root),
    )


def combine(rows: list) -> dict:
    return {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}


def frame(a: dict, j: int, output: np.ndarray) -> dict:
    return {
        **{k: a[k][j] for k in ("name", "at", "lead", "valid", "offset", "support")},
        "primary": True,
        "maps": np.stack([a["base"][j], output]),
    }


def process(key: str) -> dict:
    module, rules, model, folder, rec, obs = STATE
    a = source.load(folder, key, rec)
    evidence = module.weather(a, model)
    singles = {s: [] for s in rules}
    pairs = {s: [] for s in rules}
    for i in range(0, len(evidence), 3):
        truth = [obs.get((a["name"][j], a["valid"][j])) for j in range(i, i + 3)]
        frames = {}
        same = {}
        base = {}
        for k, rule in rules.items():
            frames[k] = []
            same[k] = []
            for b, y in enumerate(truth):
                if y is None:
                    frames[k].append(None)
                    same[k].append(False)
                    continue
                j = i + b
                result = rule.apply(evidence[j])
                row = frame(a, j, result)
                frames[k].append(row)
                original = np.array_equal(a["base"][j], result)
                same[k].append(original)
                if original and b in base:
                    s = base[b]
                else:
                    s = scoring.single(row, y)
                    if original:
                        base[b] = s
                singles[k].append(s)
            for m, n in scoring.SPANS:
                if truth[m] is None or truth[n] is None:
                    continue
                original = same[k][m] and same[k][n]
                if original and (m, n) in base:
                    q = base[m, n]
                else:
                    q = scoring.pair(frames[k][m], frames[k][n], truth[m], truth[n])
                    if original:
                        base[m, n] = q
                pairs[k].append(q)
    return {
        k: {
            **(scoring.pack(singles[k]) if singles[k] else {}),
            **(scoring.pack(pairs[k], "pair_") if pairs[k] else {}),
        }
        for k in rules
    }


def run(root: Path, method: str, tag: str, workers: int) -> None:
    if not tag.replace("-", "").isalnum() or not method.isidentifier():
        raise ValueError("Unexpected proposal")
    module = importlib.import_module("scripts.fart_analysis." + method)
    out = source.records(root, 2025) / "trials" / tag
    out.mkdir(exist_ok=True, parents=True)
    folder = source.source(root, 2025)
    method_hash = freeze(
        out / "procedure.json",
        {
            "script": digest(Path(__file__)),
            "code": code(module),
            "method": method,
            "test": digest(folder / "receipt.json"),
            "labels": digest(source.records(root, 2025) / "labels/receipt.json"),
            "calibration": digest(root / "saturation/curves.json"),
            "choices": {k: asdict(v) for k, v in module.candidates().items()},
        },
    )
    keys = sorted(source.read(folder / "receipt.json")["files"])
    begin = time.monotonic()
    groups = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root, method)
    ) as pool:
        for i, answer in enumerate(pool.map(process, keys), 1):
            groups.append(answer)
            if i == 1 or i % 60 == 0 or i == len(keys):
                LOG.info(
                    "%s %d/%d %.1fs", method, i, len(keys), time.monotonic() - begin
                )
    reports = {}
    for name in module.candidates():
        allrows = [d[name] for d in groups]
        keys = set().union(*(v.keys() for v in allrows))
        result = {
            k: np.concatenate([d[k] for d in allrows if k in d]) for k in sorted(keys)
        }
        if len(result["start"]) < 0.90 * 11664:
            raise ValueError("Insufficient scans")
        dest = out / f"{name}.npz"
        if not dest.exists():
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **result)
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            if any(not np.array_equal(f[k], v) for k, v in result.items()):
                raise ValueError("Changed scores")
        card = scoring.card(result, independent=False, draws=8000)
        reports[name] = {"card": card, "file": digest(dest)}
        LOG.info(
            "%s FSS change %.6f failed %s",
            name,
            card["late"]["thresholds"]["20"]["fss33"]["change"],
            card["summary"]["failed"],
        )
    LOG.info(
        "Development report %s",
        freeze(out / "report.json", {"method": method_hash, "results": reports}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--method", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    a = p.parse_args()
    run(a.root, a.method, a.tag, a.workers)
