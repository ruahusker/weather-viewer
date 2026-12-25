"""Daily neural corrections tested against the existing rolling forecast.

Sample only previously issued FART fields and verifying station reports.
Preserve the current learner when the optional Mac or a check is unavailable.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from . import feedback as fb
from . import online_fit as trainer
from .observations import instant

LOG = logging.getLogger(__name__)
VERSION = 5
N = len(fb.CAP)
# The 2022–24 trials supported near-term temperature, dew point and
# pressure corrections. Keep wind and longer leads as training context.
ELIGIBLE = np.array([True, True, False, False, True])
LAST = 3
TRAIN_TO = 12
OFFSETS = (1, 3, 6, 12, 24)
CENTER = np.array([53, 42, 9, 14, 13, 0, 0, 0, 0], np.float32)
SCALE = np.array([28, 26, 10, 13, 15, 0.3, 0.35, 0.35, 0.35], np.float32)
CHANGE = np.array([15, 12, 8, 11, 8], np.float32)


def errors(
    history: fb.Cases,
    issue: np.ndarray,
    site: np.ndarray,
    initial: np.ndarray,
) -> np.ndarray:
    """Use only earlier forecasts valid at issue time and reports stored at that time."""
    # Index only exact matches. A delayed or skipped issue must never cause
    # us to read the following run, even when evaluating a historical batch.
    issue, site = np.broadcast_arrays(issue, site)
    lagged = np.zeros((*issue.shape, len(OFFSETS), N), np.float32)
    if not history.issue.size:
        return lagged.reshape(*issue.shape, -1)
    for column, h in enumerate(OFFSETS):
        stamp = issue - h
        pos = np.searchsorted(history.issue, stamp, side="right") - 1
        available = (pos >= 0) & (history.issue[pos] == stamp)
        predicted = history.base[pos[available], np.searchsorted(fb.LEADS, h), site[available], :N]
        error = (initial[available] - predicted) / (fb.CAP * 1.5)
        lagged[available, column, :] = np.where(np.isfinite(error), error, 0)
    return lagged.reshape(*issue.shape, -1)


def features(
    base: np.ndarray,
    initial: np.ndarray,
    points: np.ndarray,
    issue: np.ndarray,
    hours: np.ndarray,
    lagged: np.ndarray,
) -> np.ndarray:
    """Use the forecast, changes from issue reports and the local solar clock."""
    x = np.empty((*base.shape[:-1], trainer.INPUTS), np.float32)
    x[..., :9] = (base - CENTER) / SCALE
    delta = (base[..., :N] - initial) / CHANGE
    x[..., 9:14] = np.where(np.isfinite(delta), delta, 0)
    x[..., 14:19] = np.isfinite(initial)
    x[..., 19] = (points[..., 0] + 98) / 23
    x[..., 20] = (points[..., 1] - 38) / 10
    x[..., 21] = points[..., 2] / 1200
    phase = ((issue + hours) % 24 + points[..., 0] / 15) * (np.pi / 12)
    x[..., 22] = np.sin(phase)
    x[..., 23] = np.cos(phase)
    x[..., 24] = hours / 30 - 1
    x[..., 25] = (base[..., 0] - base[..., 1]) / 15
    x[..., 26] = (base[..., 3] - base[..., 2]) / 8
    x[..., 27:] = lagged
    return x.clip(-5, 5, out=x)


def sample(day: int, history: fb.Cases, points: np.ndarray) -> np.ndarray | None:
    """A day of issues shares one fit, ending before the rolling validation period."""
    if day % 24 or history.initial is None:
        return None
    valid = history.valid
    eligible = (valid <= day - fb.HOLD) & (valid > day - 24 * fb.DAYS) & (fb.LEADS <= TRAIN_TO)
    if np.unique(valid[eligible]).size < 10 * 24 or eligible.any(1).sum() < 168:
        return None
    i, j = np.nonzero(eligible)
    rng = np.random.default_rng(day + 9273)
    draw = rng.integers(len(i), size=trainer.ROWS)
    i, j = i[draw], j[draw]
    site = rng.integers(len(points), size=len(i))
    base = history.base[i, j, site]
    initial = history.initial[i, site]
    lagged = errors(history, history.issue[i], site, initial)
    x = features(base, initial, points[site], history.issue[i], fb.LEADS[j], lagged)
    y = (history.actual[i, j, site, :N] - base[:, :N]) / fb.CAP
    mask = np.isfinite(y)
    if not mask.any():
        return None
    return np.column_stack((x, np.where(mask, y.clip(-3, 3), 0), mask)).astype(np.float32)


def daily_network(
    day: int,
    history: fb.Cases,
    points: np.ndarray,
    version: str,
    folder: Path,
    fit: Callable[[np.ndarray], bytes],
) -> trainer.Network | None:
    """Keep at most two successful daily fits, keyed by release and station order."""
    signature = hashlib.sha256(version.encode() + points.tobytes()).hexdigest()[:20]
    dest = folder / f"daily-v{VERSION}-{signature}-{day}.bin"
    if dest.is_file():
        try:
            with dest.open("rb") as src:
                return trainer.Network.load(src.read(trainer.WIRE.itemsize * trainer.SIZE + 1))
        except ValueError:
            LOG.warning("Discarding invalid cached daily fit")
    examples = sample(day, history, points)
    if examples is None:
        return None
    raw = fit(examples)
    net = trainer.Network.load(raw)
    folder.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(raw)
    temp.replace(dest)
    for path in folder.glob("daily-v*-*-*.bin"):
        stamp = path.stem.rsplit("-", 1)[-1]
        if stamp.isdigit() and int(stamp) < day - 24:
            path.unlink(missing_ok=True)
    return net


def project(shift: np.ndarray, matrix: csr_matrix) -> np.ndarray:
    size = shift.shape[1]
    packed = shift.transpose(1, 0, 2).reshape(size, -1)
    return (matrix @ packed).reshape(size, -1, N).transpose(1, 0, 2)


@dataclass
class Update:
    net: trainer.Network
    initial: np.ndarray
    points: np.ndarray
    now: int
    allowed: np.ndarray
    info: dict
    lagged: np.ndarray

    def shifts(self, current: np.ndarray, lead: int, base: np.ndarray) -> np.ndarray:
        mask = self.allowed[lead]
        if not mask.any():
            return current
        x = features(
            base,
            self.initial,
            self.points,
            np.asarray(self.now),
            np.asarray(lead),
            self.lagged,
        )
        candidate = self.net.predict(x) * fb.CAP
        return np.where(mask, 0.5 * current + 0.5 * candidate, current)


def gate(
    net: trainer.Network,
    now: int,
    history: fb.Cases,
    initial: np.ndarray,
    points: np.ndarray,
    projection: csr_matrix,
    baseline: fb.Adaptive,
) -> Update:
    """Compare with the accepted local corrections on later, already verified cases."""
    if history.initial is None or initial.shape != (len(points), N):
        raise ValueError("Missing issue observations")
    cutoff = now // 24 * 24 - fb.HOLD
    info = {"trained_through": instant(cutoff).isoformat(), "adopted": 0, "groups": []}
    sites = np.arange(len(points))
    lagged = errors(history, np.asarray(now), sites, initial)
    result = Update(net, initial, points, now, np.zeros((fb.HORIZON + 1, N), bool), info, lagged)
    valid = history.valid
    for low, high in fb.GROUPS:
        if high > LAST:
            continue
        selected = (fb.LEADS >= low) & (fb.LEADS <= high)
        check = (history.issue[:, None] > now - fb.HOLD) & (valid <= now) & selected
        if np.unique(valid[check]).size < 24 or check.any(1).sum() < 12:
            continue
        row, col = np.nonzero(check)
        hours = fb.LEADS[col]
        x = history.base[row, col]
        y = history.actual[row, col, :, :N]
        # Recreate the local time harmonic at each verification time.
        static = baseline.at_times(low, valid[check])
        learned = np.empty_like(static)
        for start in range(0, len(row), 32):
            part = slice(start, start + 32)
            idx = row[part]
            past = errors(history, history.issue[idx, None], sites, history.initial[idx])
            features_check = features(
                x[part],
                history.initial[idx],
                points,
                history.issue[idx, None],
                hours[part, None],
                past,
            )
            learned[part] = net.predict(features_check) * fb.CAP
        before = x[..., :N] + project(static, projection)
        after = x[..., :N] + project(0.5 * (static + learned), projection)
        count = np.isfinite(y).sum((0, 1))
        previous_error = np.abs(y - before)
        new_error = np.abs(y - after)
        old = np.nansum(previous_error, (0, 1), dtype=np.float64) / np.maximum(count, 1)
        new = np.nansum(new_error, (0, 1), dtype=np.float64) / np.maximum(count, 1)
        by_hour = np.nansum(previous_error - new_error, axis=1, dtype=np.float64)
        _, block = np.unique(valid[check], return_inverse=True)
        wins = np.zeros((block.max() + 1, N), np.float64)
        np.add.at(wins, block, by_hour)
        ok = ELIGIBLE & (count >= 10000) & (new < 0.995 * old) & ((wins > 0).mean(0) >= 0.60)
        result.allowed[low : high + 1] = ok
        info["adopted"] += int(ok.sum())
        info["groups"].append(
            {
                "leads": [low, high],
                "fields": list(fb.LABELS[:N]),
                "pairs": count.tolist(),
                "before": old.tolist(),
                "after": new.tolist(),
                "accepted": [key for key, use in zip(fb.LABELS[:N], ok, strict=True) if use],
            }
        )
    return result


def optional(
    host: str,
    now: int,
    history: fb.Cases,
    initial: np.ndarray,
    points: np.ndarray,
    projection: csr_matrix,
    baseline: fb.Adaptive,
    version: str,
    folder: Path,
) -> Update | None:
    try:
        net = daily_network(
            now // 24 * 24,
            history,
            points,
            version,
            folder,
            lambda x: trainer.remote(host, x),
        )
        if net is not None:
            return gate(net, now, history, initial, points, projection, baseline)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        LOG.warning(
            "Daily fit unavailable, retaining the local learner (%s)",
            type(exc).__name__,
        )
    return None
