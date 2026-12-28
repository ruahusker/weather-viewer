"""Seal probability rankings before any two-hour radar comparison.

Keep one exact content hash per forecast to avoid another copy of the weather
archive. A separate verification pass must reproduce all output probabilities,
forecast identifiers and r29a fields. Never give a radar observation to the
issuer or use forecast probabilities as scores without matching the seal.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    lagged,
    path_model,
    timing_skill,
    transition_fit,
    transition_forecast,
    transition_model,
    window_maps,
)
from scripts.fart_unified import transition_inputs as src

LOG = logging.getLogger(__name__)


def checksum(
    t: int, sites: np.ndarray, leads: np.ndarray, base: np.ndarray, p: np.ndarray
) -> str:
    if (
        leads.ndim != 1
        or len(leads) == 0
        or sites.shape != leads.shape
        or len(leads) % 3
        or sites.dtype.kind != "U"
        or np.any(sites.reshape(-1, 3) != sites[::3, None])
        or np.any(np.diff(leads.reshape(-1, 3), axis=1) != 1)
        or base.shape != (len(leads), 128, 128)
        or p.ndim != 4
        or not p.shape[1]
        or p.shape[0] * 3 != len(leads)
        or p.shape[-2:] != (128, 128)
        or p.dtype != np.float32
        or not np.isfinite(base).all()
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Invalid sealed forecasts")
    sig = hashlib.sha256(str(t).encode())
    for a in (sites, leads, base, p):
        sig.update(repr((a.shape, a.dtype.str)).encode())
        sig.update(np.ascontiguousarray(a))
    return sig.hexdigest()


def endpoint(row: src.Frame) -> src.Frame:
    """The last forecast in a window has the two complete forecast predecessors."""
    sl = slice(2, None, 3)
    return src.Frame(
        row.t,
        row.s[sl],
        row.h[sl],
        row.wx[sl],
        row.p[sl],
        row.mask[sl],
        row.previous[sl],
    )


class Issuer:
    def __init__(self, root: Path, group: str, prior: str, models: dict):
        if (
            group not in window_maps.SOURCE
            or not models
            or set(models) - set(transition_fit.GROUPS)
        ):
            raise ValueError("Unknown forecast comparison")
        self.source = src.Windows(root, group, prior)
        self.nets = {}
        self.names = ["initial"]
        for trial, arms in transition_fit.GROUPS.items():
            if trial not in models:
                continue
            ensemble = transition_forecast.Ensemble(
                root, models[trial], list(arms), trial == "transition-observed"
            )
            self.nets[trial] = ensemble
            self.names.extend(arms)
        self.recipe = {
            "inputs": prior,
            "models": models,
            "order": self.names,
            "group": group,
            "parent": window_maps.policy(group, "centered")["parent"],
            "issuer": digest(Path(__file__)),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    src,
                    transition_fit,
                    transition_forecast,
                    transition_model,
                    path_model,
                    src.transport,
                    lagged,
                )
            },
        }

    def forward(self, t: int) -> tuple:
        a = self.source.get(t)
        row = endpoint(a)
        out = {}
        for trial, net in self.nets.items():
            values = net.issue(row)
            initial = values["initial"][2]
            if "initial" in out and not np.array_equal(initial, out["initial"]):
                raise ValueError("Different initial calibration")
            out["initial"] = initial
            out.update({k: values[k][2] for k in transition_fit.GROUPS[trial]})
        p = np.stack([out[k] for k in self.names], axis=1)
        return a, p, checksum(t, a.s, a.h, a.pair.b, p)


def issue(home: Path, gen: Issuer) -> None:
    files = {}
    for j, t in enumerate(gen.source.issues, 1):
        _, _, files[str(t)] = gen.forward(t)
        if j == 1 or j % 100 == 0:
            LOG.info("Sealed %d/%d", j, len(gen.source.issues))
    LOG.info(
        "Probability forecasts %s",
        freeze(
            home / "receipt.json",
            {"method": digest(home / "method.json"), "files": files},
        ),
    )


class Check:
    def __init__(self, home: Path, gen: Issuer, pin: str):
        receipt = archive.read(home / "receipt.json", pin)
        d = archive.read(home / "method.json", receipt["method"])
        self.hashes = receipt["files"]
        if d != gen.recipe or set(self.hashes) != set(map(str, gen.source.issues)):
            raise ValueError("Different comparison")
        self.gen = gen
        self.names = tuple(gen.names)
        self.pin = pin
        self.done = set()

    def get(self, t: int, leads: np.ndarray, base: np.ndarray) -> np.ndarray:
        if t in self.done or str(t) not in self.hashes:
            raise ValueError("Unexpected issue")
        a, p, sha = self.gen.forward(t)
        if (
            sha != self.hashes[str(t)]
            or not np.array_equal(leads, a.h)
            or not np.array_equal(base, a.pair.b)
        ):
            raise ValueError("Forecast changed or misaligned")
        self.done.add(t)
        return p

    def finish(self) -> None:
        if self.done != set(self.gen.source.issues):
            raise ValueError("Incomplete forecast check")


def run(
    root: Path, group: str, prior: str, pins: list[str], verify: str | None
) -> None:
    if not 1 <= len(pins) <= len(transition_fit.GROUPS) or any(
        len(h) != 64 for h in pins
    ):
        raise ValueError("Need ordered transition receipts")
    lagged.setup()
    models = dict(zip(list(transition_fit.GROUPS)[: len(pins)], pins, strict=True))
    gen = Issuer(root, group, prior, models)
    home = root / "unified" / "timing-skill" / group / f"forecast-{len(models)}"
    if verify:
        check = Check(home, gen, verify)
        timing_skill.save(root, timing_skill.report(root, group, check))
    else:
        home.mkdir(exist_ok=True, parents=True)
        freeze(home / "method.json", gen.recipe)
        issue(home, gen)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(window_maps.SOURCE))
    ap.add_argument("prior")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--verify")
    a = ap.parse_args()
    run(a.root, a.group, a.prior, a.models, a.verify)
