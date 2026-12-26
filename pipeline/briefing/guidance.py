"""Collect a matched, time-stamped forecast packet from WX Viewer, wx-cubes and NWS."""

from __future__ import annotations

import json
import logging
import math
import re
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from zoneinfo import ZoneInfo

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
CUBES = Path.home() / "wx-cubes/data"
CT = ZoneInfo("America/Chicago")
MODELS = (
    "rrfs",
    "plains",
    "ecmwf",
    "gfs",
    "hrrr",
    "rap",
    "gefs",
    "eps",
    "refs",
    "aifs",
    "aigfs",
    "gdps",
)
POINTS = {"OMA": (41.30, -95.89), "LNK": (40.81, -96.68)}
HOURS = (6, 9, 12, 15, 18, 21)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def get(url: str, *, retry_delays: tuple[int, ...] = (1, 2)) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": "WXViewer (https://www.wxviewer.us/)"}
    )
    for attempt in range(len(retry_delays) + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=60 if "127.0.0.1" in url else 15
            ) as response:
                return json.load(response)
        except (OSError, ValueError, HTTPException) as exc:
            if attempt == len(retry_delays):
                raise
            delay = retry_delays[attempt]
            LOG.warning("Request to %s failed (%s), retrying in %ds", url, exc, delay)
            time.sleep(delay)


def next_slot(now: datetime) -> datetime:
    local = now.astimezone(CT)
    for hour in HOURS:
        if hour > local.hour:
            return local.replace(hour=hour, minute=0, second=0, microsecond=0)
    return (local + timedelta(days=1)).replace(
        hour=6, minute=0, second=0, microsecond=0
    )


def utc_run(run: str) -> datetime:
    return datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=UTC)


def clock(t: datetime) -> str:
    return t.astimezone(CT).strftime("%a %b %-d, %-I %p %Z")


def point_alerts(raw: dict, now: datetime) -> list[dict]:
    if not isinstance(raw["features"], list):
        raise ValueError("Invalid NWS alert collection")
    rows = []
    for entry in raw["features"]:
        props = entry["properties"]
        end = props.get("ends") or props["expires"]
        if datetime.fromisoformat(end) <= now or props["status"] != "Actual":
            continue
        rows.append(
            {
                "event": props["event"],
                "start": props.get("onset") or props["effective"],
                "end": end,
                "description": (props.get("description") or "")[:1400],
                "severity": props["severity"],
            }
        )
    return rows


def alerts(now: datetime) -> dict[str, list[dict] | None]:
    """Keep an unavailable feed (null) distinct from a confirmed empty list."""
    result = {}
    for city, (lat, lon) in POINTS.items():
        try:
            raw = get(
                f"https://api.weather.gov/alerts/active?point={lat},{lon}",
                retry_delays=(15, 60),
            )
            result[city] = point_alerts(raw, now)
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
            LOG.warning("NWS alerts unavailable for %s after lookup: %s", city, exc)
            result[city] = None
    return result


def ensemble(now: datetime) -> dict:
    grand = read(CUBES / "ens/grand/latest.json")
    if (
        not -1
        < (now - datetime.fromisoformat(grand["created"])).total_seconds() / 3600
        < 30
    ):
        raise ValueError("Ensemble data too old")
    start = now.date() + timedelta(days=now.hour >= 15)
    dates = [(start + timedelta(days=n)).isoformat() for n in range(7)]
    sites = {}
    for sid, s in grand["sites"].items():
        bydate = {
            k: {v["date"]: v for v in s[k].values()}
            for k in ["tmax", "tmin", "qpf24", "snow24"]
        }
        days = []
        for date in dates:
            if date not in bydate["tmax"]:
                continue
            high, low, q, snow = [bydate[k].get(date, {}) for k in bydate]
            days.append(
                {
                    "date": date,
                    "n": high["n"],
                    "tmax": {k: high[k] for k in ("p10", "p50", "p90")},
                    "overnightLow": low.get("p50"),
                    "p_wet": q.get("prob", {}).get(">=0.01"),
                    "p_qpf_01": q.get("prob", {}).get(">=0.1"),
                    "p_snow_1": snow.get("prob", {}).get(">=1"),
                    "p_snow_3": snow.get("prob", {}).get(">=3"),
                }
            )
        sites[sid[1:]] = days
    for city in POINTS:
        if len(sites[city]) != 7 or any(d["p_wet"] is None for d in sites[city]):
            raise ValueError(f"Incomplete weekly outlook for {city}")
    return {
        "parts": grand["parts"],
        "created": grand["created"],
        "sites": sites,
        "dates": dates,
    }


def increment(series: dict[int, float], start: int, end: int) -> float | None:
    a, b = series.get(start), series.get(end)
    if a is None or b is None or b < a or not math.isfinite(b - a):
        return None
    return round(b - a, 2)


def recent_changes(city: str, start: datetime) -> dict:
    """Compare an identical 24-hour interval across three cycles, including dry runs."""
    trends = {}
    for model in ["ecmwf", "gfs", "rrfs"]:
        rows = []
        for src in sorted(
            (CUBES / "bundles" / model).glob("2?????????.json"), reverse=True
        )[:6]:
            bundle = read(src)
            s = bundle["sites"].get("K" + city)
            if not s:
                continue
            h = round((start - utc_run(bundle["run"])).total_seconds() / 3600)
            amount = increment(
                dict(zip(s["fxx"], s.get("qpf_acc_in") or [])), h, h + 24
            )
            if amount is not None:
                rows.append([bundle["run"], amount])
            if len(rows) == 3:
                break
        if rows:
            trends[model] = rows[::-1]
    plains_dir = ROOT / "data/plains/grids"
    if plains_dir.is_dir():
        try:
            from pipeline.plains.grids import Reader

            lat, lon = POINTS[city]
            candidates = []
            for path in sorted(plains_dir.iterdir(), reverse=True):
                if not (path.is_dir() and re.fullmatch(r"\d{10}", path.name)):
                    continue
                run_id = path.name
                h = round((start - utc_run(run_id)).total_seconds() / 3600)
                if h < 0:
                    continue
                try:
                    series = Reader(plains_dir, run_id).series(("precip_total",), lat, lon)
                except (OSError, ValueError, KeyError):
                    continue
                amount = increment({0: 0.0, **dict(series.get("precip_total", ()))}, h, h + 24)
                if amount is not None:
                    candidates.append([run_id, amount])
            chosen: list[list] = []
            for row in candidates:
                run_dt = utc_run(row[0])
                if not chosen or all(
                    abs((utc_run(prev[0]) - run_dt).total_seconds()) >= 7200
                    for prev in chosen
                ):
                    chosen.append(row)
                if len(chosen) == 3:
                    break
            if len(chosen) < 3:
                seen = {row[0] for row in chosen}
                for row in candidates:
                    if row[0] not in seen:
                        chosen.append(row)
                        seen.add(row[0])
                    if len(chosen) == 3:
                        break
            if chosen:
                chosen.sort(key=lambda row: row[0])
                trends["plains"] = chosen
        except (OSError, ValueError, KeyError, ImportError) as exc:
            LOG.warning("Skipping unavailable plains trends for %s: %s", city, exc)
    return trends


def point(
    city: str, model: str, now: datetime, times: list[datetime], run: str = ""
) -> dict:
    lat, lon = POINTS[city]
    url = f"http://127.0.0.1:8000/api/meteogram/{model}?lat={lat}&lon={lon}"
    d = get(url + ("&run_id=" + run if run else ""))
    init = utc_run(d["run_id"])
    if (now - init) > timedelta(hours=24 if model not in ("rap", "hrrr", "plains") else 9):
        raise ValueError("stale model")
    hours = [round((t - init).total_seconds() / 3600) for t in times]
    series = {k: dict(v) for k, v in d["series"].items()}
    result = {
        "name": d["label"],
        "run": d["run_id"],
        "temps": [series["temp_2m"].get(h) for h in hours],
        "gusts": [series.get("wind_gusts", {}).get(h) for h in hours],
    }
    for k, key in [("snow_total", "snow"), ("rain_total", "rain")]:
        if k in series:
            vals = [increment(series[k], hours[0], end) for end in hours]
            if vals[8] is not None and vals[-1] is not None and vals[-1] >= vals[8]:
                result[key] = [vals[8], vals[-1]]
                result[key + "Series"] = vals
    return result


def collect(now: datetime) -> dict:
    now = now.astimezone(CT)
    ens = ensemble(now)
    utc = now.astimezone(UTC)
    start = utc.replace(minute=0, second=0, microsecond=0) + timedelta(
        hours=(-utc.hour) % 3
    )
    times = [start + timedelta(hours=h) for h in range(0, 49, 3)]
    obs = {
        r["sid"]: r
        for r in read(ROOT / "data/surface_obs.json")["stations"]
        if r["sid"] in POINTS
    }
    sites = {}
    for city in POINTS:
        station = obs.get(city)
        if (
            station
            and (now - datetime.fromisoformat(station["valid"])).total_seconds() > 7200
        ):
            station = None
        sites[city] = {"obs": station, "days": ens["sites"][city], "models": {}}
    for model in MODELS:
        try:
            first = point("OMA", model, now, times)
            second = point("LNK", model, now, times, first["run"])
            if model == "rrfs" and any(None in s["temps"] for s in (first, second)):
                raise ValueError("Missing RRFS frames")
            sites["OMA"]["models"][model] = first
            sites["LNK"]["models"][model] = second
        except (OSError, KeyError, TypeError, ValueError):
            if model in ("rrfs", "gfs", "ecmwf"):
                raise
            LOG.warning("Skipping unavailable %s", model, exc_info=True)
    snow = max(
        (
            v["snow"][1]
            for c in sites.values()
            for v in c["models"].values()
            if "snow" in v
        ),
        default=0,
    )
    mode = (
        "snow"
        if snow >= 0.15
        and all(
            sum("snow" in m for m in c["models"].values()) >= 2 for c in sites.values()
        )
        else "temperature"
    )
    focus = max(
        range(2), key=lambda i: sum(c["days"][i]["p_wet"] for c in sites.values())
    )
    trend_start = start + timedelta(hours=24 * focus)
    for city in POINTS:
        sites[city]["trends"] = recent_changes(city, trend_start)
    tracks = {}
    for model in ("gfs", "ecmwf", "rrfs"):
        src = (
            CUBES / "digests" / model / (sites["OMA"]["models"][model]["run"] + ".json")
        )
        if src.exists():
            tracks[model] = [
                {
                    "hpa": t["min_hpa"],
                    "points": [p for p in t["track"] if 0 <= p["fxx"] <= 72],
                }
                for t in read(src).get("lows", [])
                if t["closest_to_lincoln_km"] < 750
            ][:2]
    return {
        "issue": now.isoformat(),
        "nextIssue": next_slot(now).isoformat(),
        "times": [t.isoformat() for t in times],
        "clock": list(map(clock, times)),
        "dates": ens["dates"],
        "parts": ens["parts"],
        "ensembleCreated": ens["created"],
        "mode": mode,
        "focus": focus,
        "trendStart": clock(trend_start),
        "trendEnd": clock(trend_start + timedelta(hours=24)),
        "sites": sites,
        "alerts": alerts(now),
        "regional": {
            city: v[:2] for city, v in ens["sites"].items() if city not in POINTS
        },
        "tracks": tracks,
    }
