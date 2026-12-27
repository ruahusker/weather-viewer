"""Save previously issued FART-only station forecasts for innovation experiments.

Generate independent forecasts from six, twelve and twenty-four hours before
each archived launch. Use snapshots at t-6 and t, and the same later valid
time if it falls within the older forecast's horizon. Never use a later
observed value or extrapolate a pressure forecast. No targets are read.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture import barometer_samples as archive
from scripts.fart_moisture import forecasts
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
LAGS = (6, 12, 24)
PREDICTORS = (0, 1, 2, 3, 6)
LEADS = np.array([0, 6, 12, 18, 19, 24, 25, 30, 36, 37, 42, 48, 54, 60])
BATCH = 6
SHARD = 96


def offsets(
    issue: np.ndarray, lead: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique launches and indexes for [earlier, present, future]."""
    if (
        issue.ndim != 1
        or issue.shape != lead.shape
        or not len(issue)
        or issue.dtype.kind not in "ui"
        or lead.dtype.kind not in "ui"
        or not np.isin(lead, (13, 18, 24, 30, 36, 42, 48, 54, 60)).all()
    ):
        raise ValueError("Unknown forecast schedule")
    previous = issue.astype("i8")[:, None] - LAGS
    requested = np.stack([issue - 6, issue, issue + lead], axis=1)[:, None, :]
    delta = requested - previous[..., None]
    possible = delta <= 60
    if not np.isin(delta[possible], LEADS).all() or not possible[..., :2].all():
        raise ValueError("Unsupported previous launch")
    hours, which = np.unique(previous.ravel(), return_inverse=True)
    return (
        hours,
        which.reshape(previous.shape),
        np.where(possible, np.searchsorted(LEADS, delta), -1),
    )


def lookup(fields: np.ndarray, which: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if fields.shape[1] != len(LEADS) or indices.shape != (*which.shape, 3):
        raise ValueError("Missing pressure predictions")
    x = fields[which[..., None], np.maximum(indices, 0)]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite predictors")
    x[indices < 0] = np.nan
    return x


def generate(root: Path, model: forecasts.Frozen, year: int, limit: int = 0) -> None:
    if year not in archive.TRAINING or limit < 0:
        raise ValueError("Only generate on training and development dates")
    current = archive.read(root, year)
    if not np.array_equal(current.ids, model.base.ids):
        raise ValueError("Unexpected station order")
    directory = root / "pressure" / "previous" / str(year)
    directory.mkdir(exist_ok=True, parents=True)
    signature = sha(Path(__file__))
    version = sha(Path(forecasts.__file__))
    history = None
    n = len(current.issue)
    start = time.monotonic()
    block = 0
    for i in range(0, n, SHARD):
        if limit and i >= limit * SHARD:
            break
        if shutil.disk_usage(directory).free < 18 * 1024**3:
            raise OSError("Reserve 18 GiB of disk")
        source = archive.TRAINING[year]
        chunk = slice(i, i + SHARD)
        issue, lead = current.issue[chunk], current.lead[chunk]
        hours, which, indices = offsets(issue, lead)
        dest = directory / f"p{i:04d}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                if (
                    str(z["source"]) != source
                    or str(z["code"]) != signature
                    or str(z["engine"]) != version
                    or not np.array_equal(z["issue"], issue)
                    or not np.array_equal(z["lead"], lead)
                    or not np.array_equal(z["ids"], current.ids)
                ):
                    raise ValueError("Mismatched pressure predictions")
            continue
        if history is None:
            history = forecasts.Inputs(
                int(current.issue.min()) - max(LAGS),
                int(current.issue.max()) - min(LAGS),
            )
        x = np.empty((len(hours), len(LEADS), len(current.ids), len(PREDICTORS)), "f")
        for j in range(0, len(hours), BATCH):
            sf, _, _ = model.predict(history, hours[j : j + BATCH], LEADS)
            x[j : j + BATCH] = sf[..., list(PREDICTORS)]
            if j == 0 and not block:
                LOG.info(
                    "%d first %d launches %.1fs",
                    year,
                    len(sf),
                    time.monotonic() - start,
                )
        result = lookup(x, which, indices)
        del x
        with dest.with_suffix(".part").open("wb") as out:
            np.savez(
                out,
                issue=issue,
                lead=lead,
                ids=current.ids,
                code=signature,
                engine=version,
                source=source,
                previous=result,
                lags=LAGS,
                columns=PREDICTORS,
                launches=hours,
            )
        dest.with_suffix(".part").replace(dest)
        block += len(hours)
        LOG.info(
            "%d %d/%d launches %d previous forecasts %.1fs",
            year,
            i + len(issue),
            n,
            block,
            time.monotonic() - start,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("years", nargs="+", type=int)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(2)
    f = forecasts.Frozen(args.device)
    for year in args.years:
        generate(args.root, f, year, args.limit)
