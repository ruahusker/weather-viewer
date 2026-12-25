"""Lead-dependent reliability and uncertainty calibration using observations.

Fit to a separate calibration season after the supervised training period.
Keep the final verification year out of these transforms and checkpoint
selection. Coefficients interpolate smoothly between sampled lead times.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, ndtr

from . import local_bias
from .coverage import HORIZON, NATIONAL
from .forecast import constrain

LOG = logging.getLogger(__name__)
EVENTS = (10, 12, 13, 14, 15, 16, 17)
ADDITIVE = (0, 1, 4, 5, 6)
LIMITS = np.array([2.0, 2.0, 1.5, 1.5, 1.5])
P90 = 1.2815515655
LEAD_GROUPS = ((1, 1), (2, 3), (4, 6), (7, 12), (13, 18), (19, 24), (25, 33), (34, 42), (43, 48))
if NATIONAL:
    LEAD_GROUPS += ((49, 54), (55, 60))
if HORIZON == 84:
    LEAD_GROUPS += ((61, 66), (67, 72), (73, 78), (79, 84))


def temperature_odds(temperature: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Initial Gaussian tail estimates in log-odds for 32°F and 90°F."""
    z = np.stack(((32.0 - temperature) / sigma, (temperature - 90.0) / sigma), axis=-1)
    return logit(ndtr(z).clip(0.00001, 0.99999))


def event_truth(obs: np.ndarray, six: np.ndarray, channel: int) -> np.ndarray:
    """A missing or unreliable event observation must never count as false."""
    if channel == 17:
        return six
    col, threshold, high = {
        10: (8, 0.01, True),
        12: (13, 0.5, True),
        13: (15, 0.5, True),
        14: (11, 1, False),
        15: (10, 3, False),
        16: (5, 30, True),
    }[channel]
    y = obs[..., col]
    return np.where(np.isfinite(y), y >= threshold if high else y < threshold, np.float32(np.nan)).astype(
        np.float32
    )


def logistic(p: np.ndarray, y: np.ndarray, penalty: float = 60.0) -> np.ndarray:
    """Regularized Platt scaling. Newton steps on grouped forecasts.

    The prior shrinks toward the identity map, especially for very rare
    events. A positive slope preserves ordering; no hard class decisions.
    """
    ok = np.isfinite(y) & np.isfinite(p)
    actual = y[ok]
    if actual.sum() < 20 or (1 - actual).sum() < 20:
        return np.array([0.0, 1.0])
    z = logit(np.clip(p[ok].astype(np.float64), 0.00001, 0.99999))
    bins = np.rint(z * 20).astype(np.int32) + 240
    count = np.bincount(bins)
    select = count > 0
    values = np.bincount(bins, weights=z)[select] / count[select]
    events = np.bincount(bins, weights=actual)[select]
    pivot = float(logit(actual.mean()))
    x = np.stack([np.ones(len(values)), values - pivot], axis=1)
    regular = np.diag([penalty, penalty * 1.5])
    coeff = np.zeros(2, np.float64)
    for _ in range(15):
        prob = expit(values + x @ coeff)
        grad = x.T @ (prob * count[select] - events) + regular @ coeff
        hess = (x.T * (count[select] * prob * (1.0 - prob))) @ x + regular
        change = np.linalg.solve(hess, grad)
        coeff -= change.clip(-0.4, 0.4)
        coeff = np.clip(coeff, [-1.0, -0.78], [1.0, 0.7])
        if np.linalg.norm(change) < 1.0e-6:
            break
    return np.array([coeff[0] - pivot * coeff[1], coeff[1] + 1])


def spread(error: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Estimate the conditional 80th percentile of absolute temperature error."""
    valid = np.isfinite(error) & np.isfinite(sigma)
    if valid.sum() < 500:
        return np.array([0.0, 1.0])
    s = np.clip(sigma[valid], 0.4, 25)
    e = np.abs(error[valid])
    sections = np.array_split(np.argsort(s), 8)
    x = np.log(np.array([np.median(s[ix]) for ix in sections]))
    y = np.log(np.maximum([np.quantile(e[ix], 0.8) / P90 for ix in sections], 0.4))
    m = np.clip((np.dot(x - x.mean(), y - y.mean()) + 0.02) / (np.var(x) * len(x) + 0.02), 0.05, 1.3)
    # Normalize the marginal coverage after fitting conditional dispersion.
    b = np.log(np.quantile(e / s**m, 0.8) / P90 + 1.0e-6)
    return np.array([b, m])


def timeline(hours: list[float], coeff: list[np.ndarray]) -> np.ndarray:
    """Interpolate between fitted horizons without extrapolating at either end."""
    values = np.stack(coeff)
    flat = values.reshape(len(values), -1)
    curve = np.stack([np.interp(np.arange(HORIZON + 1), hours, v) for v in flat.T], axis=1)
    return curve.reshape((HORIZON + 1,) + values.shape[1:]).astype(np.float32)


@dataclass
class Calibration:
    shift: np.ndarray
    scale: np.ndarray
    platt: np.ndarray
    amount: np.ndarray
    first: int
    cutoff: int
    tails: np.ndarray
    spatial: local_bias.Correction | None = None

    @classmethod
    def identity(cls, *, horizon: int = HORIZON) -> Calibration:
        if horizon not in (48, 60, 84):
            raise ValueError("Invalid calibration horizon")
        return cls(
            np.zeros((horizon + 1, len(ADDITIVE)), np.float32),
            np.tile(np.array([0, 1], np.float32), (horizon + 1, 1)),
            np.tile(np.array([0, 1], np.float32), (horizon + 1, len(EVENTS), 1)),
            np.ones(horizon + 1, np.float32),
            0,
            0,
            np.tile(np.array([0, 1], np.float32), (horizon + 1, 2, 1)),
        )

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        fields = {k: v for k, v in vars(self).items() if k != "spatial"}
        if self.spatial is not None:
            fields.update(vars(self.spatial))
        with tmp.open("wb") as out:
            np.savez(out, **fields)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, *, horizon: int = HORIZON) -> Calibration:
        with np.load(path, allow_pickle=False) as src:
            obj = cls(
                src["shift"],
                src["scale"],
                src["platt"],
                src["amount"],
                int(src["first"]),
                int(src["cutoff"]),
                src["tails"] if "tails" in src else cls.identity(horizon=horizon).tails,
                local_bias.Correction.load(src, horizon=horizon) if "common" in src or "local" in src else None,
            )
        for key, default in vars(cls.identity(horizon=horizon)).items():
            if key == "spatial":
                continue
            field = getattr(obj, key)
            if np.shape(field) != np.shape(default) or not np.isfinite(field).all():
                raise ValueError("Corrupt calibration parameters")
        return obj

    def temperature_events(self, adjusted: np.ndarray, leads: np.ndarray | int) -> np.ndarray:
        """Post-calibration probability of freezing and of reaching 90°F."""
        c = self.tails[np.asarray(leads, dtype=int)]
        z = temperature_odds(adjusted[..., 0], adjusted[..., 9])
        return expit(c[..., None, :, 0] + z * c[..., None, :, 1])

    def apply(
        self,
        predictions: np.ndarray,
        leads: np.ndarray | int,
        valid: np.ndarray | int | None = None,
        layout: local_bias.Layout | None = None,
    ) -> np.ndarray:
        """Return adjusted forecasts, broadcasting leads over the station dimension."""
        p = predictions.copy()
        h = np.asarray(leads, dtype=int)
        if self.spatial is not None:
            if valid is None or layout is None:
                raise ValueError("Local calibration needs valid hours and pixel positions")
            self.spatial.apply(p, h, valid, layout)
            constrain(p)
        p[..., ADDITIVE] += self.shift[h][..., None, :]
        s = self.scale[h]
        p[..., 9] = np.exp(s[..., 0, None] + s[..., 1, None] * np.log(p[..., 9]))
        c = self.platt[h]
        z = logit(p[..., EVENTS].clip(0.00001, 0.99999))
        p[..., EVENTS] = expit(c[..., None, :, 0] + z * c[..., None, :, 1])
        p[..., 11] *= self.amount[h][..., None]
        return constrain(p)


def fit(
    sample: dict,
    select: np.ndarray | slice = slice(None),
    bias_fraction: float = 0.45,
    spatial: bool = False,
) -> Calibration:
    """Learn adjustments on observation matches for the exact rendered pixels."""
    leads = sample["leads"]
    times = sample["times"][select]
    if not len(times):
        raise ValueError("No calibration cases")
    correction = None
    if spatial:
        correction = local_bias.fit(sample, select)
        adjusted = sample["pred"][select].copy()
        layout = local_bias.Layout.make(local_bias.locations()[1])
        correction.apply(adjusted, leads, times[:, None] + leads, layout)
        sample = {
            "times": times,
            "pred": constrain(adjusted),
            "obs": sample["obs"][select],
            "pop6": sample["pop6"][select],
        }
        select = slice(None)
    hours, shifts, scales, amounts = [], [], [], []
    rates = {key: ([], []) for key in EVENTS}
    tails = []
    for low, high in LEAD_GROUPS:
        indices = np.flatnonzero((leads >= low) & (leads <= high))
        if not len(indices):
            continue
        center = float(leads[indices].mean())
        hours.append(center)
        ix = np.ix_(np.arange(len(sample["times"]))[select], indices)
        pred, obs, six = (sample[k][ix] for k in ("pred", "obs", "pop6"))
        delta = obs[..., ADDITIVE] - pred[..., ADDITIVE]
        shift = np.nanmedian(delta.reshape(-1, len(ADDITIVE)), axis=0)
        shift = np.nan_to_num(shift).clip(-LIMITS, LIMITS) * bias_fraction
        shifts.append(shift)
        scales.append(spread(delta[..., 0] - shift[0], pred[..., 9]))
        b, m = scales[-1]
        sigma = np.exp(b + m * np.log(pred[..., 9])).clip(0.4, 25)
        guess = expit(temperature_odds(pred[..., 0] + shift[0], sigma))
        t = obs[..., 0]
        tails.append(
            np.stack(
                [
                    logistic(guess[..., i], np.where(np.isfinite(t), event, np.nan), 120.0)
                    for i, event in enumerate((t <= 32, t >= 90))
                ]
            )
        )
        for key in EVENTS:
            y = event_truth(obs, six, key)
            good = np.isfinite(y)
            if not good.any():
                continue
            coefficients = logistic(pred[..., key], y)
            rates[key][0].append(center)
            rates[key][1].append(coefficients)
        wet = obs[..., 8] >= 0.01
        amt = float(np.sum(obs[..., 8][wet].clip(0.01, 4)))
        forecast = float(pred[..., 11][wet].sum())
        amounts.append(np.asarray(np.clip((amt + 40) / (forecast + 40), 0.7, 1.5)))
        LOG.info(
            "F%02d-F%02d center %.1f, shift %s, log-spread %s, wet ratio %.3f",
            low,
            high,
            center,
            shift.round(2),
            scales[-1].round(2),
            amounts[-1],
        )
    output = Calibration.identity()
    output.spatial = correction
    output.shift[1:] = timeline(hours, shifts)[1:]
    output.scale[1:] = timeline(hours, scales)[1:]
    output.amount[1:] = timeline(hours, amounts)[1:]
    output.tails[1:] = timeline(hours, tails)[1:]
    for i, (x, y) in enumerate(rates.values()):
        if x:
            output.platt[1:, i] = timeline(x, y)[1:]
    output.first = int(times.min())
    output.cutoff = int(times.max() + leads.max())
    return output


def validate(sample: dict, folds: int = 3, spatial: bool = False) -> dict:
    """Validate on disjoint multi-week blocks, purged around the fold boundaries."""
    out = dict(sample)
    out["pred"] = np.empty_like(sample["pred"])
    out["temperature_events"] = np.empty_like(sample["pred"][..., :2])
    t = sample["times"]
    layout = local_bias.Layout.make(local_bias.locations()[1]) if spatial else None
    block = 28 * 24
    for f in range(folds):
        valid = (t // block) % folds == f
        train = ~valid & ((t % block) >= HORIZON) & ((t % block) < block - HORIZON)
        calibration = fit(sample, train, spatial=spatial)
        out["pred"][valid] = calibration.apply(
            sample["pred"][valid], sample["leads"], t[valid, None] + sample["leads"], layout
        )
        out["temperature_events"][valid] = calibration.temperature_events(
            out["pred"][valid], sample["leads"]
        )
    return out


if __name__ == "__main__":
    import json

    from .verification import display, summary

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path, help="Numerical map replay from plains.verification")
    ap.add_argument("out", type=Path)
    ap.add_argument("--validate", type=Path, help="Write cross-validated scores")
    ap.add_argument("--test", type=Path, help="Apply existing coefficients to later data")
    ap.add_argument("--pairs", type=Path, help="Save matched-case loss totals for model comparisons")
    ap.add_argument(
        "--local",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit local and weather-dependent bias corrections",
    )
    args = ap.parse_args()
    if args.pairs and not args.test:
        ap.error("--pairs requires --test")
    with np.load(args.data, allow_pickle=False) as src:
        dataset = dict(src)
    if args.test:
        calib = Calibration.load(args.out)
        if calib.cutoff >= dataset["times"].min():
            raise ValueError("Calibration overlaps independent test")
        layout = None
        if calib.spatial is not None:
            ids, points = local_bias.locations()
            if not np.array_equal(ids, dataset["ids"]):
                raise ValueError("Unexpected verification station order")
            layout = local_bias.Layout.make(points)
        for i in range(0, len(dataset["times"]), 24):
            batch = slice(i, i + 24)
            valid_times = dataset["times"][batch, None] + dataset["leads"]
            dataset["pred"][batch] = calib.apply(
                dataset["pred"][batch], dataset["leads"], valid_times, layout
            )
        dataset["temperature_events"] = calib.temperature_events(dataset["pred"], dataset["leads"])
        if args.pairs:
            from .compare_versions import save_losses
            from .release import digest

            dataset["source"] = json.dumps(
                {"replay": json.loads(str(dataset["source"])), "calibration": digest(args.out)}
            )
            save_losses(dataset, args.pairs)
        output = summary(dataset)
        args.test.write_text(json.dumps(output, indent=2, allow_nan=False))
        display(output)
    else:
        fitted = fit(dataset, spatial=args.local)
        fitted.save(args.out)
        if args.validate:
            output = summary(validate(dataset, spatial=args.local))
            args.validate.write_text(json.dumps(output, indent=2, allow_nan=False))
            display(output)
