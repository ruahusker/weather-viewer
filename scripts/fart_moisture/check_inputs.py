"""Inspect national predictors for distribution shifts without opening radar labels."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.moisture import Sequence
from pipeline.plains.moisture_echo import INPUT_NAMES, Calibration, inputs
from pipeline.plains.products import rh
from scripts.fart_moisture.issued import (
    Columns,
    Kernel,
    coarse_columns,
    national_domain,
)

LOG = logging.getLogger(__name__)


def collect(root: Path, stamp: str, hours: list[int]) -> None:
    domain, cells = national_domain(Kernel(root / "build" / "moisture.so"))
    source = Columns(root / "issued", stamp, cells)
    folder = root / "national-inputs" / stamp
    folder.mkdir(exist_ok=True, parents=True)
    for h in range(1, max(hours) + 1):
        p, up = source.profile(h)
        now = domain.prepare(coarse_columns(domain, p, up), h)
        if h == 1:
            seq = Sequence(domain, h, now)
            continue
        state = seq.step(h, now)
        if h not in hours:
            continue
        q = seq.readout(state)[domain.mask != 0]
        x = np.zeros((len(cells), 14), np.float32)
        for j, k in [
            (0, "pop_1h"),
            (1, "precip"),
            (2, "thunder_1h"),
            (11, "omega_700mb"),
            (12, "echo_20dbz"),
            (13, "echo_35dbz"),
        ]:
            x[:, j] = source.reader._row(k, h)[cells] * (1.0 if j in (1, 11) else 0.01)
        x[:, 3:5] = p[:, 1:3] * 1.8 + 32.0
        x[:, 5:7] = p[:, 3:5] * 1.150779448
        x[:, 10] = np.where(p[:, 0] > 700, rh(up[:, 2, 0], up[:, 2, 1]), np.nan)
        a = inputs(x, q, p[:, 5], p[:, 0], source.init + h, h, "transport")
        np.savez(
            folder / f"f{h:02d}.npz",
            features=a,
            values=x,
            water=q,
            ground=p,
            upper=up,
            names=INPUT_NAMES,
        )

        LOG.info("%s F%02d saved", stamp, h)


def describe(path: Path, fit: Path) -> None:
    with np.load(path) as f:
        x = f["features"]
    model = Calibration.load(fit / "transport.npz")
    p = model.predict(x)
    z = (x - model.mean) * model.invscale
    heavy = p[:, 2] > 0.20
    if not np.any(heavy):
        raise ValueError("No wet subset for probe")

    LOG.info(
        "%d of %d coarse locations above 20%% chance of 35 dBZ", heavy.sum(), len(z)
    )
    for i, col in enumerate(INPUT_NAMES):
        LOG.info(
            "%20s std %5.2f, >4σ %5.2f%%, intense P10/50/90 in σ %s, median %.4f",
            col,
            z[:, i].std(),
            100 * (np.abs(z[:, i]) > 4).mean(),
            np.round(np.percentile(z[heavy, i], [10, 50, 90]), 2),
            np.median(x[heavy, i]),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("--hours", type=int, nargs="+", default=[13, 18, 24, 36, 48, 60])
    p.add_argument("--fit", type=Path)
    args = p.parse_args()
    if args.fit:
        for hour in args.hours:
            describe(
                args.root / "national-inputs" / args.stamp / f"f{hour:02d}.npz",
                args.fit,
            )
    else:
        collect(args.root, args.stamp, args.hours)
