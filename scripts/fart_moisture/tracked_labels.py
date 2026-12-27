"""Attach verified radar observations to completed independent tile forecasts.

Labels never enter the forecasting programs. Accept only a single predeclared
forecast receipt. A missing Level II value is never a clear-sky observation.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import tracked_cases
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)


def join(root: Path, sample: str, seed: int, receipt: str) -> None:
    directory = root / sample
    pred = directory / f"sharpen-{seed}"
    index = pred / "receipt.json"
    if sha(index) != receipt:
        raise ValueError("Forecasts changed before verification")
    forecasts = json.loads(index.read_bytes())
    if sha(pred / "config.json") != forecasts["config"]:
        raise ValueError("Unknown predictor")
    saved = directory / f"observed-{seed}"
    saved.mkdir(exist_ok=True)
    results = {}
    for d, t, h, path, _ in tracked_cases.inputs(sample):
        digest = sha(path)
        with np.load(path, allow_pickle=False) as src:
            sizes = src["sizes"]
            sites = src["sites"].tolist()
            y, x = src["rows"], src["cols"]
            target = src["y"][:, :2]
        i = 0
        for site, size in zip(sites, sizes, strict=True):
            name = f"{d}-{site}.npz"
            f = pred / name
            if sha(f) != forecasts["files"][name] or name in results:
                raise ValueError("Duplicate or changed forecast")
            with np.load(f, allow_pickle=False) as a:
                rows, cols = a["i"].astype(int), a["j"].astype(int)
                r, c = a["at"]
                if (
                    str(a["site"]) != site
                    or str(a["source"]) != digest
                    or int(a["lead"]) != h
                    or int(a["issue"]) != t
                    or int(a["offset"]) != i
                    or int(a["day"]) != d
                    or not np.array_equal(rows + r - 64, y[i : i + size])
                    or not np.array_equal(cols + c - 64, x[i : i + size])
                ):
                    raise ValueError("Location or time mismatch")
            label = target[i : i + size]
            if np.isinf(label).any() or label.shape != (size, 2):
                raise ValueError("Corrupt observation")
            dest = saved / name
            if not dest.exists():
                archive(
                    dest,
                    measured=label,
                    source=forecasts["files"][name],
                    verified=t + h,
                )
            else:
                with np.load(dest, allow_pickle=False) as z:
                    if (
                        not np.array_equal(z["measured"], label, equal_nan=True)
                        or str(z["source"]) != forecasts["files"][name]
                        or int(z["verified"]) != t + h
                    ):
                        raise ValueError("Incorrect cached verification")
            results[name] = sha(dest)
            i += size
        if i != len(target):
            raise ValueError("Unused measurements")
    if set(results) != set(forecasts["files"]):
        raise ValueError("Incomplete verification roster")
    report = saved / "labels.json"
    content = json.dumps(
        {"prediction": receipt, "records": results}, sort_keys=True, indent=1
    )
    if report.exists() and report.read_text() != content:
        raise ValueError("Changed observations")
    report.write_text(content)
    LOG.info("%s %d locations matched %s", sample, len(results), sha(report))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("sample", choices=tracked_cases.SAMPLES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--receipt", required=True)
    args = p.parse_args()
    join(args.root, args.sample, args.seed, args.receipt)
