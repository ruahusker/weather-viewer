"""Validated independent inputs and target fractions for supervised development."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm.archive import read
from scripts.fart_unified import inputs, local
from scripts.fart_unified.features import SIDE, STEP

LOG = logging.getLogger(__name__)
GROUPS = ("train", "development", "extra", "fit")
INPUTS = {
    "train": "0ffa849d09467c01135f35b236ddfc09c97fa45bfd5739b7f5c3a52bdc582b89",
    "development": "2b7ea3b597677d559d9ca20c8c7620f24fd49da2ede756c15232686786ca048d",
    "extra": "0697f36d195426efd614bed0ece8968fc2116c6194a32177ba7c78cb3eac9d5f",
    "fit": "6e61b15516d9aad9cd08375812940799862487a761fe76222f9e5275518259a8",
}
OUTCOMES = {
    "train": "a63b107c2471bf3e0986def9898a9023864c12e962c40ac83d7e811c0e1fd974",
    "development": "cdfc96924021ccbc5262b31f4e79292f009704688e9f2f8d31645f16345501ef",
    "extra": "882010c190fd6c0c62d2f00a5e6976a1d764ce5c0972e8f9dac022f7f01d5413",
    "fit": "c8fdbfe308233787b720c7f62b37610d1d0dbba968a050cc82250bf3dacef196",
}
EARLY = {
    "train": "f2e74eccf15679916f24f41dced4192c46d55ee7bcc56cebcb237c2d4a130873",
    "development": "5fd33d5d835468eba57125d9b8d828211f220445467610c9b32811121810a0c6",
}
PAIRED = {
    "extra": "ca6e6e2bbbe0f4cbcb7653563e03bd2c6c1f40f1e72b1705562b03b08432dda0",
    "fit": "dcf78dc0ac7149e35a65bc8bb8672e3dbc6997777a8dd19ab95367d2173cf81a",
}
CHANNELS = (*inputs.CHANNELS, *local.CHANNELS)


def same_year(t: int, lead: np.ndarray) -> np.ndarray:
    """Remove forecast rows straddling a year before assigning a split."""
    year = instant(t).year
    return np.array([instant(t + int(h)).year == year for h in lead])


def training_split(t: int, lead: np.ndarray) -> int:
    """Never share verifying weather between the fit, tuning and held development years."""
    year = instant(t).year
    if (
        year not in range(2020, 2026)
        or not len(lead)
        or int(lead.min()) < 1
        or int(lead.max()) > 60
        or instant(t + int(max(lead))).year != year
    ):
        raise ValueError("Forecast crosses the year boundary")
    return year


def fractions(y: np.ndarray) -> np.ndarray:
    """Four disjoint intensity classes. Preserve the fraction of coverage in each cell."""
    if y.ndim != 3 or y.shape[1:] != (SIDE * STEP, SIDE * STEP) or np.isinf(y).any():
        raise ValueError("Invalid composite shape")
    events = (y < 5, (y >= 5) & (y < 20), (y >= 20) & (y < 35), y >= 35)
    b = np.stack(
        [
            e.reshape(len(y), SIDE, STEP, SIDE, STEP).sum((2, 4), dtype="u1")
            for e in events
        ],
        axis=-1,
    )
    if np.sum(b) != np.count_nonzero(np.isfinite(y)):
        raise ValueError("Radar area mismatch")
    return b


def receipt(root: Path, group: str, which: str, pin: str) -> dict:
    if group not in GROUPS or len(pin) != 64:
        raise ValueError("Development groups only")
    folder = root / "unified" / group / which
    rec = read(folder / "receipt.json", pin)
    method = read(folder / "method.json", rec["method"])
    if method["group"] != group:
        raise ValueError("Wrong cohort")
    if which in ("initial", "radar", "inputs"):
        expected = inputs.CHANNELS if which == "inputs" else local.CHANNELS
        if tuple(method["channels"]) != expected:
            raise ValueError("Changed input order")
    return rec


def radar_ref(group: str, full: dict | None) -> tuple[str, str]:
    if group in PAIRED:
        return "radar", PAIRED[group]
    return ("initial", EARLY[group]) if full is None else ("radar", full[group])


def read_file(
    folder: Path, rec: dict, t: int, name: str, known: tuple | None = None
) -> tuple:
    path = folder / f"{t}.npz"
    if rec["files"][str(t)] != digest(path):
        raise ValueError("Unregistered data file")
    with np.load(path, allow_pickle=False) as z:
        if int(z["issue"]) != t or str(z["method"]) != rec["method"]:
            raise ValueError("Changed launch")
        keys = z["site"], z["lead"]
        if known is not None and not all(
            np.array_equal(a, b) for a, b in zip(keys, known, strict=True)
        ):
            raise ValueError("Unmatched prediction and truth")
        return keys, z[name]


@dataclass
class Launch:
    t: int
    sites: np.ndarray
    leads: np.ndarray
    data: np.ndarray


class Forecasts:
    """Prediction-only iterator. It is independent of the label calendar and availability."""

    def __init__(self, root: Path, group: str, full: dict | None = None) -> None:
        self.root = root
        self.home = root / "unified" / group
        self.group = group
        self.kind, self.pin = radar_ref(group, full)
        self.a = receipt(root, group, "inputs", INPUTS[group])
        self.b = receipt(root, group, self.kind, self.pin)
        if self.a["files"].keys() != self.b["files"].keys():
            raise ValueError("Different launch calendars")
        self.issues = sorted(int(v) for v in self.a["files"])

    def get(self, t: int) -> Launch:
        keys, x = read_file(self.home / "inputs", self.a, t, "features")
        _, radar = read_file(self.home / self.kind, self.b, t, "features", keys)
        if not np.isfinite(x).all() or not np.isfinite(radar).all():
            raise ValueError("Missing input indicator")
        sites, leads = keys
        if (
            len(sites) != len(leads)
            or len(sites) != len(x)
            or len(set(zip(sites, leads, strict=True))) != len(sites)
        ):
            raise ValueError("Invalid forecast roster")
        if self.group != "train":
            training_split(t, leads)
        return Launch(t, sites, leads, np.concatenate([x, radar], axis=-1))


@dataclass
class Corpus:
    x: np.ndarray
    target: np.ndarray
    hour: np.ndarray
    lead: np.ndarray
    year: np.ndarray
    site: np.ndarray

    @classmethod
    def load(cls, root: Path, group: str, full: dict | None = None) -> Corpus:
        if group != "train":
            raise ValueError("Only daily 2020–24 cases may enter fitting")
        start = time.monotonic()
        fc = Forecasts(root, group, full)
        labels = receipt(root, group, "outcomes", OUTCOMES[group])
        folder = fc.home / "outcomes"
        n = int(fc.a["total"])
        if n != labels["count"] or labels["files"].keys() != fc.a["files"].keys():
            raise ValueError("Unmatched training set")
        self = cls(
            np.empty((n, SIDE, SIDE, len(CHANNELS)), np.float16),
            np.empty((n, SIDE, SIDE, 4), "u1"),
            np.empty(n, "i8"),
            np.empty(n, "i4"),
            np.empty(n, "i4"),
            np.empty(n, "U3"),
        )
        i = 0
        omitted = 0
        for t in fc.issues:
            r = fc.get(t)
            _, y = read_file(folder, labels, t, "y", (r.sites, r.leads))
            keep = same_year(t, r.leads)
            if not keep.all():
                omitted += int((~keep).sum())
                if not keep.any():
                    continue
                r = Launch(t, r.sites[keep], r.leads[keep], r.data[keep])
                y = y[keep]
            year = training_split(t, r.leads)
            if year > 2024 or not np.isfinite(y).any((1, 2)).all():
                raise ValueError("Invalid optimization examples")
            sl = slice(i, i + len(y))
            self.x[sl] = r.data
            self.target[sl] = fractions(y)
            self.hour[sl] = t
            self.lead[sl] = r.leads
            self.year[sl] = year
            self.site[sl] = r.sites
            i += len(y)
        if i + omitted != n:
            raise ValueError("Lost training cases")
        self = cls(
            self.x[:i],
            self.target[:i],
            self.hour[:i],
            self.lead[:i],
            self.year[:i],
            self.site[:i],
        )
        if np.any(
            self.hour[self.year < 2024] + self.lead[self.year < 2024]
            >= self.hour[self.year == 2024].min()
        ):
            raise ValueError("Overlapping calendar")
        LOG.info(
            "Loaded %d forecasts, omitted %d year crossings (%.1f GiB) in %.1fs",
            i,
            omitted,
            (self.x.nbytes + self.target.nbytes) / 2**30,
            time.monotonic() - start,
        )
        return self
