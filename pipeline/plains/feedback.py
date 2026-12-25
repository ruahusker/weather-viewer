"""Causal, bounded online learning from FART forecasts and verifying METARs.

Keep a compact rolling record at station pixels, distinct from map retention.
A new layer must improve on the fixed neural forecast during a later block of
weather before it can change the next run. Neither weight training nor this
learner ever reads another model's outputs.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, logit

from .archive import ROOT, STATES, catalog
from .calibration import event_truth
from .coverage import HORIZON, NATIONAL
from .forecast import constrain
from .interpolation import matrix, xy
from .live import cached
from .observations import SURFACE, instant
from .records import coordinates, target_ids

if TYPE_CHECKING:
    from .online import Update

LOG = logging.getLogger(__name__)
STORE = ROOT / "feedback"
LEADS = np.array([1, 2, 3, 6, 9, 12, 18, 24, 30, 36, 42, 48])
DISPLAY_LEADS = (1, 6, 12, 24, 48)
GROUPS = ((1, 3), (4, 12), (13, 24), (25, 48))
if NATIONAL:
    LEADS = np.r_[LEADS, 54, 60]
    DISPLAY_LEADS += (60,)
    GROUPS += ((49, 60),)
LINEAR = (0, 1, 4, 5, 6)
BINARY = (10, 14, 15, 16)
FIELDS = LINEAR + BINARY
LABELS = (
    "temperature",
    "dew_point",
    "speed",
    "peak",
    "pressure",
    "wet_hour",
    "low_ceiling",
    "low_visibility",
    "wind_30",
)
CAP = np.array([2.5, 2.5, 2.0, 2.0, 1.5], np.float32)
DAYS = 28
HOLD = 96
# Shifts in regional event frequency did not generalize in development replays.
# Keep measuring these candidates, but only adapt the five continuous fields.
ELIGIBLE = np.array([column in LINEAR for column in FIELDS])


def valid_clock(h: np.ndarray) -> np.ndarray:
    """Periodic features for locally recurring day/night biases."""
    t = np.asarray(h) % 24 * np.pi / 12
    return np.stack([np.ones_like(t), np.sin(t), np.cos(t)], axis=-1).astype(np.float32)


def truth(observed: np.ndarray) -> np.ndarray:
    out = [observed[..., i] for i in LINEAR]
    out.extend(event_truth(observed, None, i) for i in BINARY)
    return np.stack(out, axis=-1).astype(np.float32)


@dataclass
class Cases:
    issue: np.ndarray
    base: np.ndarray
    actual: np.ndarray
    published: np.ndarray | None = None
    initial: np.ndarray | None = None

    @property
    def valid(self) -> np.ndarray:
        return self.issue[:, None] + LEADS


def file_at(t: int, folder: Path = STORE) -> Path:
    return folder / instant(t).strftime("%Y%m%d%H.npz")


def remember(
    t: int,
    version: str,
    base: np.ndarray,
    published: np.ndarray,
    folder: Path = STORE,
    *,
    initial: np.ndarray | None = None,
    core: np.ndarray | None = None,
) -> None:
    """Save only forecasts of local reporting sites, before and after learning."""
    dest = file_at(t, folder)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    if base.shape != published.shape or base.shape[0] != len(LEADS):
        raise ValueError("Inconsistent verification forecast")
    if not (np.isfinite(base).all() and np.isfinite(published).all()):
        raise ValueError("Unsafe values in verification archive")
    # Freeze the actual reports available at issue time. Never backfill this baseline.
    if initial is None:
        initial = np.full((base.shape[1], len(LINEAR)), np.nan, np.float32)
    if initial.shape != (base.shape[1], len(LINEAR)) or np.isinf(initial).any():
        raise ValueError("Invalid observations at initialization")
    extra = {}
    if core is not None:
        if core.shape != (*base.shape[:2], len(LINEAR)) or not np.isfinite(core).all():
            raise ValueError("Invalid core verification forecasts")
        extra["core"] = core.astype(np.float16)
    with tmp.open("wb") as f:
        np.savez(
            f,
            base=base[..., FIELDS].astype(np.float32),
            published=published[..., FIELDS].astype(np.float32),
            initial=initial.astype(np.float32),
            issue=int(t),
            version=version,
            leads=LEADS,
            **extra,
        )
    tmp.replace(dest)


def recent(now: int, version: str, ids: np.ndarray, folder: Path = STORE) -> Cases | None:
    """Only load targets at or before the observation cutoff, never future stamps."""
    first = now - DAYS * 24
    forecasts, issued, stamps, starts = [], [], [], []
    expected = (len(LEADS), len(ids), len(FIELDS))
    for t in range(first, now):
        path = file_at(t, folder)
        if not path.is_file():
            continue
        try:
            with path.open("rb") as file, np.load(file, allow_pickle=False) as z:
                if (
                    str(z["version"]) != version
                    or int(z["issue"]) != t
                    or not np.array_equal(z["leads"], LEADS)
                ):
                    continue
                a, b = z["base"], z["published"]
                observed = z["initial"] if "initial" in z else np.full((len(ids), len(LINEAR)), np.nan)
                if observed.shape != (len(ids), len(LINEAR)) or np.isinf(observed).any():
                    continue
                if any(
                    arr.shape != expected or arr.dtype.kind != "f" or not np.isfinite(arr).all()
                    for arr in (a, b)
                ):
                    continue
            forecasts.append(a)
            issued.append(b)
            starts.append(observed)
            stamps.append(t)
        except (ValueError, EOFError, KeyError, OSError, TypeError, BadZipFile) as exc:
            LOG.warning("Ignoring unreadable forecast %s: %s", path, exc)
    if not stamps:
        return None
    y = np.full((now - first + 1, len(ids), len(FIELDS)), np.nan, np.float32)
    shape = len(catalog()["surface"]), len(SURFACE)
    for i in range(stamps[0] + 1, now + 1):
        y[i - first] = truth(cached("surface", i, shape)[ids])
    times = np.array(stamps)
    valid = times[:, None] + LEADS
    measured = y[np.minimum(valid, now) - first]
    measured[valid > now] = np.nan
    return Cases(
        times, np.stack(forecasts), measured, np.stack(issued), np.stack(starts).astype(np.float32)
    )


def kernel(points: np.ndarray) -> np.ndarray:
    """Borrow nearby residuals when a site is sparse or does not report pressure."""
    delta = xy(points)[:, None] - xy(points)[None]
    k = np.exp(-0.5 * np.sum((delta / 90) ** 2, axis=2))
    k /= k.sum(1, keepdims=True)
    return (0.65 * k + 0.35 * np.eye(len(k))).astype(np.float32)


def local_coefficients(
    base: np.ndarray, actual: np.ndarray, valid: np.ndarray, until: int, weights: np.ndarray
) -> np.ndarray:
    """Ridge fit of intercept plus daily harmonics with an eight-day half-life."""
    if not len(valid) or valid.max() > until:
        raise ValueError("Invalid online learning period")
    x = valid_clock(valid)
    w = np.exp2((valid - until) / (8 * 24)).astype(np.float32)
    errors = (actual[..., : len(CAP)] - base[..., : len(CAP)]).clip(-CAP * 3, CAP * 3)
    known = np.isfinite(errors)
    design = (x[:, :, None] * x[:, None, :]).reshape(len(x), 9)
    gram = (design.T * w) @ known.reshape(len(x), -1).astype(np.float32)
    rhs = (x.T * w) @ np.nan_to_num(errors.reshape(len(x), -1))

    # A drifting station or local bias can recur for weeks. Errors shared
    # by the whole area often change sign as weather systems come and go.
    # Separate the two before the validation gate. Sparse reporters retain
    # support from their neighbors without subtracting a fictitious local zero.
    n = len(weights)
    penalty = np.diag([100.0, 180.0, 180.0]).astype(np.float32)
    moments = np.concatenate([gram, rhs]).T.reshape(n, -1)
    neighborhood = ((weights - 0.35 * np.eye(n, dtype=np.float32)) / 0.65) @ moments

    def solve(rows: np.ndarray) -> np.ndarray:
        values = rows.reshape(n, len(CAP), 12)
        matrix = values[:, :, :9].reshape(n, len(CAP), 3, 3) + penalty
        return np.linalg.solve(matrix, values[:, :, 9:, None])[..., 0]

    local = solve(moments)
    region = solve(neighborhood)
    pooled = solve(0.35 * moments + 0.65 * neighborhood)
    exposure = (moments[:, ::12] / np.maximum(neighborhood[:, ::12], 1)).clip(0.0, 1.0)
    result = (local - region) * exposure[..., None] + 0.4 * pooled
    # Pressure is observed more sparsely and is spatially coherent.
    result[:, -1] = 0.5 * pooled[:, -1]
    return result


def odds_shift(base: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """A conservative regional correction to event odds, limited to a factor of 1.5."""
    y = actual[..., len(CAP) :]
    known = np.isfinite(y)
    z = logit(np.clip(base[..., len(CAP) :], 0.00001, 0.99999))
    delta = np.zeros(len(BINARY), np.float64)
    for _ in range(4):
        p = expit(z + delta)
        grad = np.nansum(p - y, axis=(0, 1)) + delta * 600.0
        hess = np.sum(p * (1 - p) * known, axis=(0, 1)) + 600.0
        delta = (delta - grad / hess).clip(-0.40, 0.40)
    return delta.astype(np.float32)


def adjustment(coeff: np.ndarray, valid: np.ndarray) -> np.ndarray:
    raw = (valid_clock(valid) @ coeff.reshape(-1, 3).T).reshape(*np.shape(valid), *coeff.shape[:2])
    return raw.clip(-CAP, CAP)


def measure(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """MAE for measured fields, Brier score for events. No missing-as-zero."""
    error = np.abs(predicted - actual)
    error[..., len(CAP) :] **= 2
    count = np.isfinite(error).sum((0, 1))
    return np.nansum(error, axis=(0, 1), dtype=np.float64) / np.maximum(count, 1)


def recent_scores(data: Cases, now: int) -> dict:
    """Matched, already-issued verification scores. Never mix with the backtest."""
    if data.published is None:
        return {}
    result = {}
    for j, lead in enumerate(LEADS):
        if lead not in DISPLAY_LEADS:
            continue
        include = data.valid[:, j] <= now
        y = data.actual[include, j]
        known = np.isfinite(y[..., 0])
        runs = int(known.any(1).sum())
        if runs < 2:
            continue
        error = measure(data.published[include, j], y)
        baseline = measure(data.base[include, j], y)
        pop_n = np.isfinite(y[..., len(CAP)]).sum()
        result[str(lead)] = {
            "runs": runs,
            "n": int(known.sum()),
            "temp_mae": round(float(error[0]), 3),
            "unadjusted_mae": round(float(baseline[0]), 3),
            "gauge_pairs": int(pop_n),
            "wet_events": int(np.nansum(y[..., len(CAP)])),
            "wet_brier": round(float(error[len(CAP)]), 5) if pop_n else None,
        }
    return result


def state_scores(data: Cases, now: int, states: np.ndarray) -> dict:
    """Compare issued values, unadjusted forecasts and measured persistence on identical pairs."""
    if data.published is None or data.initial is None:
        return {}
    if states.shape != (data.actual.shape[2],) or not np.isin(states, STATES).all():
        raise ValueError("Verification station states do not match")
    groups = {"all": np.ones(len(states), bool), **{key: states == key for key in STATES}}
    result = {}
    for j, lead in enumerate(LEADS):
        if lead not in DISPLAY_LEADS:
            continue
        ready = data.valid[:, j] <= now
        if ready.sum() < 2:
            continue
        for col, name in enumerate(LABELS):
            y = data.actual[ready, j, :, col]
            f = data.published[ready, j, :, col]
            base = data.base[ready, j, :, col]
            available = np.isfinite(y) & np.isfinite(f) & np.isfinite(base)
            event = col >= len(LINEAR)
            if not event:
                initial = data.initial[ready, :, col]
                available &= np.isfinite(initial)
            for region, sites in groups.items():
                paired = available & sites
                runs = int(paired.any(axis=1).sum())
                if runs < 2:
                    continue
                truth = y[paired]
                diff = f[paired] - truth
                old = base[paired] - truth
                power = 2 if event else 1
                report = {
                    "runs": runs,
                    "n": len(truth),
                    "issued": round(float(np.mean(np.abs(diff) ** power, dtype=np.float64)), 6),
                    "before": round(float(np.mean(np.abs(old) ** power, dtype=np.float64)), 6),
                    "bias": round(float(diff.mean(dtype=np.float64)), 6),
                }
                if event:
                    report["events"] = int(truth.sum())
                    report["forecast"] = round(float(f[paired].mean(dtype=np.float64)), 6)
                else:
                    report["persistence"] = round(float(np.mean(np.abs(initial[paired] - truth))), 6)
                result.setdefault(region, {}).setdefault(name, {})[str(lead)] = report
    return result


@dataclass
class Adaptive:
    """A small, expiring correction. Failure or insufficient evidence means zero."""

    shifts: np.ndarray
    odds: np.ndarray
    info: dict
    coefficients: dict[int, np.ndarray] = field(default_factory=dict)
    daily: Update | None = None

    @classmethod
    def neutral(cls, n: int, now: int) -> Adaptive:
        return cls(
            np.zeros((HORIZON + 1, n, len(CAP)), np.float32),
            np.zeros((HORIZON + 1, len(BINARY)), np.float32),
            {"cutoff": instant(now).isoformat(), "issues": 0, "adopted": 0, "evaluations": [], "live": {}},
        )

    def at_times(self, low: int, times: np.ndarray) -> np.ndarray:
        """Replay only accepted harmonic terms at their original valid times."""
        if low not in self.coefficients:
            return np.zeros((len(times), *self.shifts.shape[1:]), np.float32)
        return adjustment(self.coefficients[low], times)

    def attach(self, candidate: Update | None) -> None:
        """Count each accepted variable and lead band once across both learners."""
        if candidate is None:
            return
        self.daily = candidate
        self.info["daily"] = candidate.info
        already = {(row["leads"][0], name) for row in self.info["evaluations"] for name in row["accepted"]}
        extra = {(row["leads"][0], name) for row in candidate.info["groups"] for name in row["accepted"]}
        self.info["adopted"] = len(already | extra)

    def apply(
        self,
        field: np.ndarray,
        h: int,
        projection: csr_matrix | None = None,
        station_rows: np.ndarray | None = None,
    ) -> np.ndarray:
        """Adjust a single lead at local station centers or at interpolated pixels."""
        if not h or not self.info["adopted"]:
            return field
        out = field.copy()
        delta = self.shifts[h]
        if self.daily is not None and self.daily.allowed[h].any():
            inputs = field if station_rows is None else field[station_rows]
            delta = self.daily.shifts(delta, h, inputs[..., FIELDS])
        if projection is not None:
            delta = projection @ delta
        out[..., LINEAR] += delta.clip(-CAP, CAP)
        for index, shift in zip(BINARY, self.odds[h]):
            if shift:
                out[..., index] = expit(logit(out[..., index].clip(0.00001, 0.99999)) + shift)
        return constrain(out)


def learn(
    now: int, data: Cases | None, points: np.ndarray, site_projection: csr_matrix | None = None
) -> Adaptive:
    """Fit on earlier outcomes and gate updates on four later days.

    Calibration labels end at the split. Validation *issues* begin afterwards
    and must already have verified. Even when the clock advances, this is a
    fresh comparison with the unmodified base forecast, never a feedback loop
    trained on the adjustments themselves.
    """
    result = Adaptive.neutral(len(points), now)
    if data is None:
        return result
    valid = data.valid
    split = now - HOLD
    info = result.info
    info.update(
        issues=len(data.issue), live=recent_scores(data, now), train_through=instant(split).isoformat()
    )
    if np.count_nonzero(data.issue <= split) < 48:
        return result
    weights = kernel(points)
    for low, high in GROUPS:
        match = (LEADS >= low) & (LEADS <= high)
        train = (valid <= split) & (valid > now - DAYS * 24) & match
        check = (data.issue[:, None] > split) & (valid <= now) & match
        if (
            np.unique(valid[train]).size < 48
            or np.unique(valid[check]).size < 24
            or np.sum(check.any(1)) < 12
        ):
            continue
        base, truth_train = data.base[train], data.actual[train]
        coeff = local_coefficients(base, truth_train, valid[train], split, weights)
        odds = odds_shift(base, truth_train)
        prior, truth_check = data.base[check], data.actual[check]
        proposed = prior.copy()
        shift = adjustment(coeff, valid[check])
        if site_projection is not None:
            packed = shift.transpose(1, 0, 2).reshape(len(points), -1)
            shift = (site_projection @ packed).reshape(len(points), -1, len(CAP)).transpose(1, 0, 2)
        proposed[..., : len(CAP)] += shift.clip(-CAP, CAP)
        proposed[..., len(CAP) :] = expit(logit(prior[..., len(CAP) :].clip(0.00001, 0.99999)) + odds)
        baseline = measure(prior, truth_check)
        changed = measure(proposed, truth_check)
        pairs = np.isfinite(truth_check).sum((0, 1))
        # Require a real reduction, adequate exposure, and enough observed
        # events to avoid learning "it never rains" during a dry stretch.
        accept = ELIGIBLE & (pairs >= 1000) & (changed < 0.995 * baseline)
        accept[len(CAP) :] &= np.nansum(truth_check[..., len(CAP) :], axis=(0, 1)) >= 40
        info["evaluations"].append(
            {
                "leads": [low, high],
                "cases": int(check.sum()),
                "before": baseline.round(6).tolist(),
                "after": changed.round(6).tolist(),
                "pairs": pairs.tolist(),
                "fields": list(LABELS),
                "accepted": [name for name, ok in zip(LABELS, accept) if ok],
            }
        )
        info["adopted"] += int(accept.sum())
        hours = np.arange(low, high + 1)
        result.coefficients[low] = coeff * accept[: len(CAP), None]
        result.shifts[hours] = adjustment(coeff, now + hours) * accept[: len(CAP)]
        result.odds[hours] = odds * accept[len(CAP) :]
    return result


def daily_host(version: str) -> str | None:
    """Do not carry approval for a correction over to a different release."""
    if NATIONAL and version and os.getenv("WX_PLAINS_DAILY_VERSION") == version:
        return os.getenv("WX_PLAINS_DAILY_HOST") or None
    return None


def current(now: int, version: str, folder: Path = STORE, *, initial: np.ndarray | None = None) -> Adaptive:
    from .verification import station_pixels

    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    points = coordinates(sites)[ids]
    history = recent(now, version, ids, folder)
    pixels = projection(station_pixels(sites, ids))
    learned = learn(now, history, points, pixels)
    if history is not None:
        learned.info["regions"] = state_scores(history, now, np.array([sites[i]["state"] for i in ids]))
        host = daily_host(version)
        if host and initial is not None:
            from .online import optional

            learned.attach(optional(host, now, history, initial, points, pixels, learned, version, folder))
    return learned


def projection(rows: tuple[np.ndarray, np.ndarray] | None = None) -> csr_matrix:
    """Smooth station corrections over the active forecast footprint."""
    from .domain import grid, mask

    sites = catalog()["surface"]
    local = coordinates(sites)[target_ids(sites, in_state=True)]
    index = mask() if rows is None else rows
    return matrix(local, np.column_stack([field[index] for field in grid()]), softness=1.3)
