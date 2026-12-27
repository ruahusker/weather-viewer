"""Station reports and forecast changes available up to the launch hour.

Historical reports use the observation archive's nominal hours. Exact delivery
times are unavailable. Future reports are loaded only by the separate scoring
path. Never replace missing sea-level pressure with an altimeter setting.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.fart_moisture import barometer_samples, forecasts, pressure_offsets
from scripts.fart_moisture.forecasts import sha


@dataclass
class History:
    issue: np.ndarray
    lead: np.ndarray
    current: np.ndarray
    earlier: np.ndarray
    reports: np.ndarray

    def validate(self, n: int) -> None:
        if (
            self.issue.ndim != 1
            or self.lead.shape != self.issue.shape
            or self.current.shape != (len(self.issue), 3, n, 5)
            or self.earlier.shape != (len(self.issue), 3, 3, n, 5)
            or self.reports.shape != (len(self.issue), 2, n, 5)
            or not np.isfinite(self.current).all()
            or np.isinf(self.reports).any()
        ):
            raise ValueError("Inconsistent station history")
        _, _, address = pressure_offsets.offsets(self.issue, self.lead)
        if (
            not np.all(np.isfinite(self.earlier) == (address >= 0)[..., None, None])
            or np.isinf(self.earlier).any()
        ):
            raise ValueError("Missing or misplaced forecast hour")


def slices(
    root: Path, year: int, current: barometer_samples.Forecast, block: int = 16
) -> Iterator[tuple[slice, History]]:
    if (
        year not in barometer_samples.TRAINING
        or not 1 <= block <= pressure_offsets.SHARD
    ):
        raise ValueError("Use only development dates")
    base = root / "pressure" / "previous" / str(year)
    code = sha(Path(pressure_offsets.__file__))
    engine = sha(Path(forecasts.__file__))
    sites = current.ids
    keys = list(pressure_offsets.PREDICTORS)
    for i in range(0, len(current.issue), pressure_offsets.SHARD):
        chunk = slice(i, i + pressure_offsets.SHARD)
        issue = current.issue[chunk]
        lead = current.lead[chunk]
        launches, _, _ = pressure_offsets.offsets(issue, lead)
        with np.load(base / f"p{i:04d}.npz", allow_pickle=False) as f:
            if (
                str(f["source"]) != barometer_samples.TRAINING[year]
                or str(f["code"]) != code
                or str(f["engine"]) != engine
                or not np.array_equal(f["issue"], issue)
                or not np.array_equal(f["lead"], lead)
                or not np.array_equal(f["ids"], sites)
                or not np.array_equal(f["launches"], launches)
                or not np.array_equal(f["lags"], pressure_offsets.LAGS)
                or not np.array_equal(f["columns"], keys)
            ):
                raise ValueError("Changed or mismatched station forecasts")
            old = f["previous"]
        observations = np.stack(
            [
                barometer_samples.reports(year, issue - lag, sites)[..., keys]
                for lag in (6, 0)
            ],
            axis=1,
        )
        for j in range(0, len(issue), block):
            n = min(j + block, len(issue))
            portion = slice(i + j, i + n)
            history = History(
                issue[j:n],
                lead[j:n],
                current.values[portion][..., keys],
                old[j:n],
                observations[j:n],
            )
            history.validate(len(sites))
            yield portion, history
