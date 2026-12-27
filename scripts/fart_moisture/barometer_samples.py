"""Station predictions and independent ASOS targets for the pressure study.

The exported core predictors are fixed for each launch. Measured station
targets come from the saved hourly surface archive. Pressure is hPa relative
to 1000. A missing report is left missing, including at observing sites that
report an altimeter setting but no sea-level pressure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.observations import PROCESSED, SURFACE
from pipeline.plains.records import target_ids
from scripts.fart_moisture import surface_history as history
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp

TRAINING = {
    2020: "998eae8b4573481b53d369c18c1e93ce648ae0572bf9fbe8c4ea1e660fe25ebe",
    2021: "852ad4fecffa8193c89d5560be7ad04db4ae38186b69d29d8722b64cc75ff144",
    2022: "3d012630909d1777f461851db4cf716e75c4c29e606bf85d22a23f4494a41f98",
    2023: "2edabd7ff3f57cd878c4f3fca8d834fddd81ee33bc2be240124367ed3a32e235",
    2024: "f82a1002ce203efafe8a41b21e7318d9773cbf26b2c5a7b70bb4e64d2c855bdd",
    2025: "9640dbc7a82fb74ea51f8e65859537969f8bc1122024c70885698f87a4bc81ca",
}


@dataclass
class Forecast:
    issue: np.ndarray
    valid: np.ndarray
    lead: np.ndarray
    values: np.ndarray
    ids: np.ndarray
    home: np.ndarray


def read(root: Path, year: int, receipt: str | None = None) -> Forecast:
    path = root / "pressure" / f"core-{year}.npz"
    expected = TRAINING.get(year)
    if expected is None:
        if year != 2026 or not receipt:
            raise ValueError("An independent confirmation requires its own receipt")
        expected = receipt
    if sha(path) != expected:
        raise ValueError("Unexpected pressure archive")
    jobs = history.roster(root / "v1", year)
    ids, signature = history.stations()
    home = np.isin(ids, target_ids(catalog()["surface"], in_state=True))
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["code"]) != sha(Path(history.__file__))
            or signature != str(z["signature"])
            or not np.array_equal(z["ids"], ids)
            or list(z["columns"]) != list(history.COLUMNS)
        ):
            raise ValueError("Station order or layout changed")
        issue, valid, lead = [z[k] for k in ("issue", "valid", "lead")]
        if not np.array_equal(valid, issue + lead) or any(
            not np.array_equal(z[k], [j[k] for j in jobs])
            for k in ("issue", "valid", "lead")
        ):
            raise ValueError("Misaligned hours")
        x = z["forecast"]
        if (
            x.shape != (len(jobs), 3, len(ids), len(history.COLUMNS))
            or not np.isfinite(x).all()
        ):
            raise ValueError("Missing station forecast")
        return Forecast(issue, valid, lead, x, ids, home)


def reports(year: int, valid: np.ndarray, ids: np.ndarray) -> np.ndarray:
    times = valid - timestamp(year)
    n = timestamp(year + 1) - timestamp(year)
    if (
        valid.ndim != 1
        or valid.dtype.kind not in "ui"
        or np.any(times < 0)
        or np.any(times >= n)
    ):
        raise ValueError("Unexpected station report year")
    raw = np.load(PROCESSED / f"surface-{year}.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != (n + 1, len(catalog()["surface"]), len(SURFACE)) or SURFACE[:7] != (
        "t",
        "td",
        "u",
        "v",
        "speed",
        "peak",
        "mslp",
    ):
        raise ValueError("Wrong surface observation layout")
    values = raw[times[:, None], ids, :7].astype("f")
    if np.any(times == 0):
        prev = np.load(
            PROCESSED / f"surface-{year - 1}.npy", mmap_mode="r", allow_pickle=False
        )[-1, ids, :7]
        row = values[times == 0]
        values[times == 0] = np.where(np.isfinite(row), row, prev)
    return values
