"""Compare an isolated frequency-based transition rule with the neural forecasts.

Read the previously signed r29a and gentle fields without any verification
inputs in the issuer. The fitting step reads the 2024 sample only.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    choices,
    compare,
    formation_fit,
    history_value,
    lagged,
    overlap,
    path_model,
    region_preds,
    timing_paths,
    transition_forecast,
    transition_inputs,
    trio_maps,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
NAMES = ("history-joint", "history-place", "history-reverse")
BASE = "extra"
EARLIER, LATE = 24, 48
PRIOR = {
    "extra": "c089a84a1556eabaeec7a9ce1e2fb42b6b052a8734f927c43712b8e7de7b5c40",
    "fit": "560f7ef43413b3e4928b3f2d243130500f227d5005a589e9aa726f793a7b8999",
    "triplets": "4b8e28502aa7f6867b6144bc3f66135d2096f94926b6735cdf34e3a67004fbc7",
}


def home(root: Path) -> Path:
    return root / "unified" / "models" / "empirical-history"


def rates(clock: np.ndarray, counts: np.ndarray) -> dict:
    """Never estimate a frequency from the launch used in the corresponding fold."""
    if (
        clock.ndim != 2
        or clock.shape[1] != 3
        or counts.shape != (len(clock), 8, 8)
        or np.any((clock[:, 1] < 15) | (clock[:, 1] > 60))
    ):
        raise ValueError("Wrong launch or labels")
    t, h, _ = clock.T
    folds = np.array([formation_fit.split(int(k)) for k in t])
    out = {}
    for key in (-1, *range(formation_fit.FOLDS)):
        include = folds != key
        block = []
        for late in (False, True):
            selected = include & ((h >= 36) == late)
            block.append(history_value.forecast(counts[selected].sum(0))[[1, 3]])
        out[str(key)] = {
            "rates": np.stack(block).tolist(),
            "issues": np.unique(t[include]).tolist(),
        }
    return out


def policy() -> dict:
    return {
        "control": compare.CONTROLS[BASE],
        "outcomes": arrays.OUTCOMES[BASE],
        "folds": formation_fit.FOLDS,
        "code": digest(Path(__file__)),
        "rates": digest(Path(history_value.__file__)),
        "split": digest(Path(formation_fit.__file__)),
    }


def fit(root: Path) -> None:
    clock, y = history_value.table(root, BASE)
    folder = home(root)
    folder.mkdir(exist_ok=True)
    value = {"method": policy(), "tables": rates(clock, y)}
    LOG.info("History rates %s", freeze(folder / "frequency.json", value))


def probabilities(
    x: choices.Pair, prior: np.ndarray, rate: np.ndarray, reverse: bool = False
) -> tuple:
    if (
        rate.shape != (2, 2, 8)
        or not np.all((rate >= 0) & (rate <= 1))
        or prior.shape != (len(x.h), 2, 128, 128)
        or not np.array_equal(np.tile(rate[:, 0, :2], (1, 4)), rate[:, 0])
    ):
        raise ValueError("Inconsistent history or marginal")
    # sequence() provides old-first, states() expects recent-first.
    code = path_model.states(prior if reverse else prior[:, ::-1])
    ok = x.mask & (code != path_model.MISSING)
    index = (2 * np.minimum(code, 3) + (x.b >= 20)).astype("u1")
    phase = np.clip((x.h.astype("f") - EARLIER) / (LATE - EARLIER), 0, 1)
    tables = rate[0] + phase[:, None, None] * (rate[1] - rate[0])
    ids = np.arange(len(index))[:, None, None]
    a = tables[ids, 0, index].astype("f")
    b = tables[ids, 1, index].astype("f")
    return a, np.where(ok, a + 0.75 * (b - a), a), ok


def predict(
    row: choices.Pair, history: np.ndarray, rate: np.ndarray, key: str
) -> np.ndarray:
    if key not in NAMES:
        raise ValueError("Unknown candidate")
    a, p, ok = probabilities(row, history, rate, key == "history-reverse")
    how = "place" if key == "history-place" else "joint"
    shift = transition_forecast.correction(
        {"initial": (a, a, a), "estimate": (a, p, p)}, "estimate", how, ok
    )
    return transition_forecast.translate(row.m, shift, row.mask, row.h)


class Forecasts:
    """Load geometry and maps without using the radar outcome archive."""

    def __init__(self, root: Path, group: str):
        self.group = group
        self.folder = window_maps.folder(root, group, "centered")
        self.record = archive.read(
            self.folder / "receipt.json", timing_paths.CENTER[group]
        )
        self.issues = sorted(map(int, self.record["files"]))
        self.lag = transition_inputs.Previous(root, group, PRIOR[group])
        if group == "triplets":
            self.ref = None
            self.parent = archive.read(
                self.folder.parent / "receipt.json", region_preds.TRIPLETS
            )
        else:
            self.ref = compare.Reference(root, group)
            self.parent = self.ref.meta
        if set(self.parent["files"]) != set(self.record["files"]):
            raise ValueError("Mismatched parent")

    def get(self, t: int) -> tuple:
        if self.ref is None:
            path = self.folder.parent / f"{t}.npz"
            if digest(path) != self.parent["files"][str(t)]:
                raise ValueError("Triplets changed")
            with np.load(path, allow_pickle=False) as z:
                pairs = list(zip(z["site"][::3], z["lead"][::3], strict=True))
                row = trio_maps.validate(z, t, self.parent["method"], pairs)
        else:
            s, h, b, _ = self.ref.load(t)
            mask = np.stack([transition_inputs.geography(str(site)) for site in s])
            # This control needs no probabilities from the parent network.
            row = choices.Pair(t, s, h, b, b, mask, np.empty((len(h), 0), "f"))
        row.m = trio_score.additional(self.folder, self.record, t, row)
        row.validate(row.m)
        initial = self.lag.rows(t, row.s[::3], row.h[::3], row.mask[::3])
        previous = transition_inputs.sequence(
            row.s, row.h, initial, lagged.encode(row.b, row.mask)
        )
        return row, previous


def issue(root: Path, group: str, pin: str) -> None:
    cv2.setNumThreads(1)
    check = archive.read(home(root) / "frequency.json", pin)
    if check["method"] != policy():
        raise ValueError("Different fitting method")
    source = Forecasts(root, group)
    targets = {}
    for key in NAMES:
        recipe = {
            "arm": key,
            "training": pin,
            "center": timing_paths.CENTER[group],
            "history": PRIOR[group],
            "program": digest(Path(__file__)),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    transition_forecast,
                    transition_inputs,
                    overlap,
                    path_model,
                    trio_maps,
                    trio_score,
                )
            },
        }
        targets[key] = window_maps.Writer(root, group, key, recipe, source.issues)
    for j, t in enumerate(source.issues, 1):
        x, previous = source.get(t)
        expected_year = 2024 if group == BASE else 2025
        if arrays.training_split(t, x.h) != expected_year:
            raise ValueError("Wrong year")
        which = formation_fit.split(t) if group == BASE else -1
        entry = check["tables"][str(which)]
        if t in entry["issues"] or len(entry["issues"]) != (9 if group == BASE else 12):
            raise ValueError("Own forecast in calibration")
        for key, writer in targets.items():
            writer.save(x, predict(x, previous, np.array(entry["rates"], "f"), key))
        if j == 1 or not j % 10:
            LOG.info("History %s %d/%d", group, j, len(source.issues))
    for writer in targets.values():
        writer.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--fit", action="store_true")
    cmd.add_argument("--maps", choices=PRIOR)
    parser.add_argument("--pin")
    args = parser.parse_args()
    if args.fit and not args.pin:
        fit(args.root)
    elif args.maps and args.pin:
        issue(args.root, args.maps, args.pin)
    else:
        parser.error("Specify a fit checksum for issuing only")
