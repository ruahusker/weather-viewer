"""Observation-only temperature, humidity and pressure changes from public CWOP.

Require agreement with airport thermometers and independent neighbors. Learn
only the amplitude of the resulting local residual. No quality scores, model
analyses or filled observations are ingested. Station details stay private.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from scipy.spatial import cKDTree

from . import cwop_data
from .archive import catalog
from .coverage import NATIONAL
from .interpolation import xy
from .observations import instant
from .records import coordinates

LOG = logging.getLogger(__name__)
VERSION = 1
LAPSE = np.array([-0.008, -0.004], np.float32)  # F per metre, for comparisons only
MAXIMUM = np.array([5, 6], np.float32)
MAX_LEAD = 6


def validate(rows: np.ndarray, t: int) -> None:
    """Fail closed on changed provider schema or a stale/future payload."""
    if (
        not isinstance(rows, np.ndarray)
        or rows.ndim != 1
        or rows.dtype != cwop_data.SAMPLE
    ):
        raise ValueError("Wrong CWOP format")
    if not 1 <= len(rows) <= 60000 or np.unique(rows["site"]).size != len(rows):
        raise ValueError("Missing or duplicate stations")
    stamp = t * 3600
    ok = (
        (rows["site"] != b"")
        & (rows["time"] >= stamp - 1800)
        & (rows["time"] < stamp)
        & (rows["received"] >= rows["time"] - 120)
        & (rows["received"] <= stamp + 900)
        & (rows["height"] >= -110)
        & (rows["height"] <= 4400)
        & (rows["lon"] >= -125)
        & (rows["lon"] <= -66)
        & (rows["lat"] >= 24)
        & (rows["lat"] <= 50)
        & (rows["temp"] >= -85)
        & (rows["temp"] <= 135)
        & (np.isnan(rows["rh"]) | ((rows["rh"] >= 1) & (rows["rh"] <= 100)))
    )
    if not ok.all():
        raise ValueError("CWOP reports outside expected time or measurement bounds")


def live(t: int) -> np.ndarray:
    """Read NOAA directly when the optional weather host is unavailable."""
    host = os.environ.get("WX_PLAINS_CWOP_HOST")
    rows = None
    if host:
        if not re.fullmatch(
            r"[a-zA-Z0-9_.][a-zA-Z0-9_.-]*(@[a-zA-Z0-9_.][a-zA-Z0-9_.-]*)?", host
        ):
            raise ValueError("Invalid observation host")
        stamp = instant(t).strftime("%Y%m%d%H")
        cmd = [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=8",
            "-oStrictHostKeyChecking=yes",
            "-oForwardAgent=no",
            "-oClearAllForwardings=yes",
            host,
            f"cd ~/plains-ai && .venv/bin/python -m pipeline.plains.cwop_data {stamp} --export",
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=95, check=True
            )
        except (OSError, subprocess.SubprocessError) as exc:
            LOG.warning("CWOP host unavailable (%s), reading NOAA directly", type(exc).__name__)
        else:
            if len(result.stdout) > 5_000_000:
                raise ValueError("Oversized CWOP response")
            rows = np.load(io.BytesIO(result.stdout), allow_pickle=False)
    if rows is None:
        with requests.Session() as session:
            rows = cwop_data.collect(session, t, cache=False)
    validate(rows, t)
    return rows


def dewpoint(temp: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Dewpoint in Fahrenheit from the same station's measured temperature and RH."""
    c = (temp - 32) / 1.8
    x = 17.625 * c / (243.04 + c) + np.log(rh / 100)
    return np.minimum(temp, 32 + 1.8 * 243.04 * x / (17.625 - x))


def projected(points: np.ndarray) -> np.ndarray:
    if not NATIONAL:
        raise ValueError("CWOP requires the continental projection")
    return np.column_stack((xy(points), points[:, 2])).astype(np.float32)


@dataclass
class Airports:
    """Reference analysis from current ASOS observations with elevation adjustment."""

    points: np.ndarray
    values: np.ndarray
    tree: cKDTree

    @classmethod
    def build(cls, surface: np.ndarray, exclude: np.ndarray | None = None) -> Airports:
        sites = catalog()["surface"]
        use = np.array([bool(s["asos"]) for s in sites]) & np.isfinite(
            surface[:, :2]
        ).all(1)
        if exclude is not None:
            use[exclude] = False
        points = projected(coordinates(sites)[use])
        if len(points) < 100:
            raise ValueError("Insufficient reference sites")
        return cls(points, surface[use, :2].astype(np.float32), cKDTree(points[:, :2]))

    def estimate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        distance, j = self.tree.query(points[:, :2], k=10)
        dz = points[:, 2, None] - self.points[j, 2]
        w = np.exp(-0.5 * ((distance / 90) ** 2 + (dz / 650) ** 2)) / (
            distance**2 + 14**2
        )
        w /= w.sum(1, keepdims=True).clip(1e-20)
        obs = self.values[j] + dz[..., None].clip(-900, 900) * LAPSE
        return np.einsum("ij,ijk->ik", w, obs).astype(np.float32), distance[:, 0]


class Neighborhood:
    """Screen each variable separately and pool nearby independent observations."""

    def __init__(self, rows: np.ndarray, t: int, reference: Airports) -> None:
        validate(rows, t)
        points = projected(np.column_stack((rows["lon"], rows["lat"], rows["height"])))
        # Multiple call signs for the same backyard should count once.
        bucket = np.floor(points[:, :2] / 0.5).astype(np.int32)
        order = np.argsort(-rows["time"], kind="stable")
        _, unique = np.unique(bucket[order], axis=0, return_index=True)
        chosen = order[unique]
        loc, src = points[chosen], rows[chosen]
        if len(src) < 20:
            raise ValueError("Insufficient CWOP coverage")
        background, gap = reference.estimate(loc)
        v = np.column_stack([src["temp"], dewpoint(src["temp"], src["rh"])])
        residual = v - background
        residual[(gap > 150) | (np.abs(residual[:, 0]) > 14)] = np.nan
        residual[np.abs(residual[:, 1]) > 17, 1] = np.nan
        dist, idx = cKDTree(loc[:, :2]).query(loc[:, :2], k=12)
        neighbors = (
            (dist >= 0.55) & (dist < 40) & (np.abs(loc[idx, 2] - loc[:, 2, None]) < 480)
        )
        peers = np.where(neighbors[..., None], residual[idx], np.nan)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            median = np.nanmedian(peers, axis=1)
        valid = (np.isfinite(peers).sum(1) >= 2) & (
            np.abs(residual - median) < [5.5, 7.0]
        )
        self.valid = valid
        self.reference = reference
        self.points = loc
        self.tree = cKDTree(loc[:, :2])
        self.anomaly = np.where(valid, residual.clip(-MAXIMUM, MAXIMUM), 0).astype(
            np.float32
        )
        self.quality = valid * np.exp(
            -(((t * 3600 - src["time"][:, None]) / 1500) ** 2)
        )
        accepted = valid.any(1)
        self.statistics = {
            "reported": len(rows),
            "distinct": len(src),
            "accepted": int(accepted.sum()),
            "temperature": int(valid[:, 0].sum()),
            "humidity": int(valid[:, 1].sum()),
            "references": len(reference.points),
            "through": int(src["time"][accepted].max()) if accepted.any() else None,
        }

    def predict(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return a bounded residual and an analysis weight fading to zero at ASOS."""
        change = np.zeros((len(points), 2), np.float32)
        taper = np.zeros(len(points), np.float32)
        for i in range(0, len(points), 16384):
            s = slice(i, i + 16384)
            q = points[s]
            d, j = self.tree.query(q[:, :2], k=16)
            relief = (q[:, 2, None] - self.points[j, 2]) / 280
            proximity = np.maximum(0, 1 - (d / 48) ** 2) ** 2
            w = proximity * np.exp(-0.5 * ((d / 16) ** 2 + relief**2))
            w = w[..., None] * self.quality[j]
            # Shrink sparse coverage. Skip fields without two usable sensors.
            raw = (w * self.anomaly[j]).sum(1) / (1.1 + w.sum(1))
            change[s] = np.where((w > 0.04).sum(1) >= 2, raw, 0)
            gap = self.reference.tree.query(q[:, :2])[0]
            taper[s] = 1.0 - np.exp(-((np.maximum(0.0, gap - 2.3) / 17.0) ** 2))
        return change, taper


@dataclass
class Response:
    gain: np.ndarray
    info: dict

    @classmethod
    def load(cls, path: Path) -> Response:
        content = json.loads(path.read_text())
        gain = np.array(content["gain"], np.float32)
        if (
            content["version"] != VERSION
            or gain.shape != (MAX_LEAD + 1, 3)
            or not np.isfinite(gain).all()
            or np.any(gain < 0)
            or np.any(gain > 1)
            or np.any(gain[1:] > 0.45)
        ):
            raise ValueError("Invalid CWOP response")
        return cls(gain, content)


def validation_summary(test: dict) -> dict:
    """Return only matched aggregate airport errors for the published CWOP adjustments."""
    gains = np.asarray(test.get("gain"), dtype=np.float64)
    scores = test.get("scores", [])
    issues = test.get("verification_issues", 0)
    if (
        test.get("test") is not True
        or test.get("heldout_asos_folds") != 4
        or test.get("version") != VERSION
        or issues < 80
        or gains.shape != (MAX_LEAD + 1, 3)
        or not np.isfinite(gains).all()
        or np.any(gains < 0)
        or np.any(gains[0] > 1)
        or np.any(gains[1:] > 0.45)
        or len(scores) != len(gains)
    ):
        raise ValueError("Incomplete CWOP verification")
    active = {}
    for h, row in enumerate(scores):
        fields = {}
        for i, name in enumerate(("temp_f", "dew_f", "pressure_hpa")):
            if gains[h, i] == 0:
                continue
            before, after = (row[name][k] for k in ("mae", "adjusted_mae"))
            n = row[name]["reports"]
            if (
                n <= 0
                or min(before, after) < 0
                or not np.isfinite([before, after]).all()
            ):
                raise ValueError("Missing matched airport verification")
            fields[name] = {"n": n, "base": before, "adjusted": after}
        if fields:
            active[str(h)] = fields
    return {"year": test["year"], "issues": issues, "by_hour": active}


class Correction:
    """Compute the interpolation once per cycle and reuse it at retained leads."""

    def __init__(
        self, model: Response, group: Neighborhood, points: np.ndarray, barometers=None
    ) -> None:
        self.gain = model.gain
        query = projected(points)
        self.change, self.taper = group.predict(query)
        self.pressure, self.anomaly = None, None
        if barometers is not None and self.gain[:, 2].any():
            reference, self.anomaly, fade = barometers.predict(query)
            if self.gain[0, 2] > 0:
                self.pressure = reference + self.gain[0, 2] * self.anomaly * fade

    def apply(self, fields: np.ndarray, h: int) -> np.ndarray:
        if not 0 <= h <= MAX_LEAD or not self.gain[h].any():
            return fields
        adjustment = self.change * self.gain[h, :2]
        if h == 0:
            adjustment *= self.taper[:, None]
        out = fields.copy()
        out[:, :2] += adjustment
        if h and self.anomaly is not None and self.gain[h, 2]:
            out[:, 6] = np.clip(out[:, 6] + self.gain[h, 2] * self.anomaly, -70, 75)
        np.clip(out[:, 0], -85, 132, out=out[:, 0])
        np.clip(out[:, 1], -95, np.minimum(93, out[:, 0]), out=out[:, 1])
        return out


def snapshot(t: int) -> np.ndarray:
    """Private short-lived local cache. Never send home locations to the web layer."""
    from .live import LIVE

    dest = LIVE / "cwop" / instant(t).strftime("%Y%m%d%H.npy")
    if dest.exists():
        try:
            rows = np.load(dest, allow_pickle=False)
            validate(rows, t)
            return rows
        except (OSError, ValueError, EOFError):
            LOG.warning("Replacing unusable private CWOP snapshot %s", dest.name)
    rows = live(t)
    dest.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    tmp = dest.with_suffix(f".{os.getpid()}.part")
    try:
        with tmp.open("wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            np.save(stream, rows, allow_pickle=False)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return rows


def current(
    model: Response, now: int, surface: np.ndarray, points: np.ndarray
) -> tuple[Correction | None, dict]:
    """Use ASOS alone when personal observations or the pressure history are delayed."""
    from . import pressure
    from .records import LAGS

    errors = (
        requests.RequestException,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    )
    try:
        rows = snapshot(now)
        group = Neighborhood(rows, now, Airports.build(surface[0]))
    except errors as exc:
        LOG.warning("CWOP unavailable this cycle (%s)", type(exc).__name__)
        return None, {"available": False, "accepted": 0}
    info = dict(
        group.statistics,
        available=True,
        pressure=0,
        leads=np.flatnonzero(model.gain.any(1)).tolist(),
    )
    trend = None
    if model.gain[:, 2].any():
        try:
            earlier = snapshot(now - pressure.LAG)
            pairs = pressure.paired(rows, earlier, now)
            previous = int(np.flatnonzero(LAGS == pressure.LAG)[0])
            reference = pressure.Reference.build(
                pressure.asos(surface[0], surface[previous])
            )
            trend = pressure.Barometers(reference, *pairs)
            info.update(trend.stats)
            # A pressure pair may pass even if a thermometer at that site fails.
            # Count each occupied 500 m cell once across all accepted variables.
            if trend.valid.any():
                loc = np.vstack(
                    (group.points[group.valid.any(1)], trend.points[trend.valid])
                )
                cells = np.floor(loc[:, :2] * 2).astype(np.int32)
                info["accepted"] = len(np.unique(cells, axis=0))
                info["through"] = max(
                    info["through"] or 0, int(trend.times[trend.valid].max())
                )
        except errors as exc:
            LOG.warning(
                "CWOP pressure pairs unavailable this cycle (%s)", type(exc).__name__
            )
    return Correction(model, group, points, trend), info
