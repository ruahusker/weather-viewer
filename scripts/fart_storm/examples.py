"""Bind fitting examples to complete 2024/25 days. Reserve years are not accepted."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, cases, dataset, signals, targets

LOG = logging.getLogger(__name__)


def pilot_dates(times: list[int], limit: int, positions: list[int] | None) -> list[int]:
    """Allow disjoint CPU assignments to supply a fixed development subset."""
    if not 1 <= limit < len(times):
        raise ValueError("Pilot size must be smaller than a sealed cohort")
    if positions is None:
        return times[:limit]
    if (
        len(positions) != limit
        or positions != sorted(set(positions))
        or positions[0] < 1
        or positions[-1] > len(times)
    ):
        raise ValueError("Expected ascending, distinct, one-based positions")
    return [times[j - 1] for j in positions]


def manifest(
    root: Path,
    group: str,
    plan: str,
    labels: str,
    limit: int,
    complete: str | None,
    positions: list[int] | None = None,
) -> dict:
    dataset.training_only(group)
    if positions is not None and (group != "fit" or complete or not limit):
        raise ValueError("Only 2025 pilots accept a position list")
    info = cases.load(root, group, plan)
    times = cases.launches(info)
    if limit and (complete or not 1 <= limit < len(times)):
        raise ValueError("Choose either a pilot or a complete cohort")
    folder = root / "storm" / group / "examples"
    label_folder = folder.parent / "labels"
    inventory = archive.read(label_folder / "receipt.json", labels)
    method = archive.read(label_folder / "method.json", inventory["method"])
    if (
        method["plan"] != plan
        or method["forecast"] is not None
        or set(map(int, inventory["files"])) != set(times)
    ):
        raise ValueError("Unexpected training truth")
    expected = dataset.schema(root, info, plan, labels)
    if limit:
        times = pilot_dates(times, limit, positions)
        marks = {str(t): digest(folder / f"{t}.json") for t in times}
    else:
        if not complete:
            raise ValueError("Provide sealed examples")
        src = archive.read(folder / "receipt.json", complete)
        if (
            src["group"] != group
            or src["method"] != expected
            or src["plan"] != plan
            or src["labels"] != labels
        ):
            raise ValueError("Different examples")
        marks = src["files"]
        if set(map(int, marks)) != set(times):
            raise ValueError("Incomplete days")
    records = {}
    for t in sorted(times):
        a = archive.read(folder / f"{t}.json", marks[str(t)])
        if (
            a["method"] != expected
            or a["issue"] != t
            or list(zip(a["site"], a["lead"], strict=True)) != cases.pairs(info, t)
        ):
            raise ValueError("Unexpected sequence order")
        records[str(t)] = a
    return {
        "plan": plan,
        "labels": labels,
        "method": expected,
        "complete": complete,
        "records": records,
    }


def split(dates: list[int], folds: int) -> dict[int, int]:
    """Whole launches, interleaved across seasons. Never split a triplet."""
    dates = sorted(map(int, dates))
    if (
        not dates
        or folds < 2
        or folds > len(dates)
        or any(b - a < 168 for a, b in pairwise(dates))
    ):
        raise ValueError("Need separated weather systems")
    return {t: j % folds for j, t in enumerate(dates)}


@dataclass
class Examples:
    x: np.ndarray
    y: np.ndarray
    issue: np.ndarray
    lead: np.ndarray
    available: np.ndarray
    fold: np.ndarray

    @classmethod
    def load(cls, root: Path, groups: dict, folds: int) -> Examples:
        if set(groups) - set(dataset.TRAIN) or "fit" not in groups:
            raise ValueError("Forbidden training year")
        assignment = split(list(groups["fit"]["records"]), folds)
        total = sum(
            3 * len(row["site"])
            for g in groups.values()
            for row in g["records"].values()
        )
        shape = (total, 64, 64)
        x = np.empty((*shape, signals.WIDTH), "f2")
        y = np.empty((*shape, len(targets.NAMES)), "f")
        issue = np.empty(total, "i8")
        lead = np.empty(total, "i4")
        fold = np.full(total, -1, "i4")
        cursor = 0
        for group, g in groups.items():
            info = cases.load(root, group, g["plan"])
            directory = root / "storm" / group / "examples"
            for key, a in sorted(g["records"].items()):
                t = int(key)
                if (
                    a["issue"] != t
                    or a["method"] != g["method"]
                    or cases.pairs(info, t)
                    != list(zip(a["site"], a["lead"], strict=True))
                ):
                    raise ValueError("Corrupt training calendar")
                count = 3 * len(a["site"])
                ix = slice(cursor, cursor + count)
                lead[ix] = (np.asarray(a["lead"])[:, None] + np.arange(3)).reshape(-1)
                issue[ix] = t
                if group == "fit":
                    fold[ix] = assignment[t]
                for view, name in ((x, "x"), (y, "y")):
                    path = directory / f"{key}.{name}.npy"
                    if digest(path) != a[name]:
                        raise ValueError("Stale training file")
                    arr = np.load(path, mmap_mode="r", allow_pickle=False)
                    if arr.dtype != view.dtype or arr.shape != (
                        count // 3,
                        3,
                        *view.shape[1:],
                    ):
                        raise ValueError("Wrong input layout")
                    view[ix] = arr.reshape(view[ix].shape)
                    del arr
                cursor += count
            LOG.info("Loaded %s, %d frames", group, cursor)
        if cursor != total or np.any((lead < 13) | (lead > 60)):
            raise ValueError("Invalid training leads")
        measured = (y[..., 0] > 0).any(axis=(1, 2))
        return cls(x, y, issue, lead, measured, fold)

    def indices(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Train on available frames regardless of whether the old forecast was dry."""
        val = self.fold == k if k >= 0 else np.zeros(len(self.fold), bool)
        fit = self.available & ~val
        valid = self.available & val
        if (
            not fit.any()
            or (k >= 0 and not valid.any())
            or np.intersect1d(self.issue[fit], self.issue[valid]).size
        ):
            raise ValueError("Incomplete or leaking training split")
        return np.flatnonzero(fit), np.flatnonzero(valid)


def tensor(x: np.ndarray, device: str = "mps") -> torch.Tensor:
    return (
        torch.from_numpy(np.ascontiguousarray(x))
        .permute(0, 3, 1, 2)
        .to(device=device, dtype=torch.float32)
    )
