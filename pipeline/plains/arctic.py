"""100% observation-only Alaska and northern Canada Arctic upstream archive.

Decoupled from `catalog.json` so existing 1,205-station models (`fart-conus-v2a`
and companions) keep an unchanged station signature. Provides:
  - Curated northern surface sites (`AK_ASOS`, `CA_YT_ASOS`, `CA_NT_ASOS`,
    `CA_NU_ASOS`, `CA_QC_ASOS`, lat 48..75N, lon -172..-55W) with 6 channels:
    `("mslp", "alt", "tmpf", "dwpf", "u", "v")`.
    Pressures are stored in ABSOLUTE hPa (915..1080), temperatures in F,
    and winds in mph.
  - Curated northern RAOB sites (Alaska + Canadian Arctic, lat >= 52N) with
    levels `(500, 850)` hPa and channels `("z", "u", "v")` (m, kt, kt) at
    00/12 UTC synoptic launches.

Causal contract matches `observations.py` and `buoys.py`:
  - Surface hour H means the *last* routine report in (H-1, H], right-closed.
  - Live balloon cycles become eligible after `BALLOON_LAG` (2 h).
  - Live `recent(now)` discards everything after `now`, uses a bounded timeout,
    and degrades gracefully to NaN so hourly publishing never stalls.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .archive import AGENT, BASE, ROOT, catalog
from .observations import BALLOON_LAG, KT_MPH, bounded, hour, instant

LOG = logging.getLogger(__name__)
FOLDER = ROOT / "arctic" / "v1"
STATIONS_PATH = FOLDER / "stations.json"

SURF_NETWORKS = ("AK_ASOS", "CA_YT_ASOS", "CA_NT_ASOS", "CA_NU_ASOS", "CA_QC_ASOS")
SURF_CHANNELS = ("mslp", "alt", "tmpf", "dwpf", "u", "v")
RAOB_LEVELS = (500, 850)
RAOB_CHANNELS = ("z", "u", "v")
SPAN = 51  # Covers F00 through -48h lags with 2h cushion
ASOS_FIELDS = ("tmpf", "dwpf", "sknt", "drct", "mslp", "alti")

# Canonical Alaska + northern Canada RAOB station IDs (IEM RAOB identifiers).
ARCTIC_RAOB_PRIORITY = (
    # Alaska (13 sites)
    "PANC", "PFAI", "PBRW", "PBET", "PCDB", "PADQ", "PAKN",
    "PANN", "POME", "POTZ", "PYAK", "PASN", "PMCG",
    # Yukon / NWT / Nunavut / Northern BC / AB / QC / Labrador
    "CYXY", "CYYE", "CYEV", "CYVQ", "CYCB", "CYCO", "CYBK",
    "CYUX", "CYFB", "CYZS", "CYRB", "CYVP", "CYAH", "CYPH",
    "CYYR", "CYMM", "CZXS",
)

# Priority surface hubs across Alaska, Yukon, NWT, Nunavut, and Quebec to ensure
# representative coverage of Pacific storm tracks and Arctic cold-dome highs.
PRIORITY_SURFACE = (
    # Alaska
    "PANC", "PAFA", "PABR", "PAOM", "PAOT", "PABE", "PACD", "PADQ", "PAKN",
    "PAJN", "PAYA", "PASC", "PASY", "PADU", "PAAD", "PAGA", "PAKU", "PAEN",
    "PAIL", "PAED", "PAEI", "PANT", "PAKT", "PASI", "PAGY", "PASN", "PATK",
    "PAMC", "PAGL", "PAUN", "PAHC", "PAOR", "PALU", "PABT", "PAFY", "PAEG",
    "PATG", "PAHO", "PAWD", "PAVD", "PAAQ", "PABI", "PAPG", "PAWR", "PAHL",
    # Yukon
    "CYXY", "CYDA", "CYQH", "CYMA", "CYZW", "CYDB",
    # NWT
    "CYZF", "CYEV", "CYVQ", "CYFS", "CYSM", "CYHY", "CYSY", "CYHI", "CYPC",
    # Nunavut
    "CYFB", "CYRT", "CYRB", "CYCB", "CYBK", "CYCO", "CYUX", "CYZS", "CYEK",
    "CYCS", "CYUT", "CYTE", "CYCY", "CYXP", "CYYH", "CYIO", "CYHK",
    # Quebec (north of ~48N)
    "CYVP", "CYZV", "CYBG", "CYQB", "CYGL", "CYGV", "CYPH", "CYKL", "CYUY",
    "CYVO", "CYBC", "CYWK", "CYYU", "CYFB", "CYGW", "CYMT", "CYRJ", "CYGR",
    "CYGP", "CYZG", "CYAS", "CYIK", "CYKO", "CYLA", "CYLU", "CYMU", "CYPX",
    "CYTQ", "CYKG",
)


def _greedy_spread(candidates: list[dict], target_n: int, min_km: float = 110.0) -> list[dict]:
    """Deterministically select spatially distributed stations, prioritizing priority IDs."""
    prio = {sid: i for i, sid in enumerate(PRIORITY_SURFACE)}
    ordered = sorted(
        candidates,
        key=lambda s: (0 if s["id"] in prio else 1, prio.get(s["id"], 9999), s["id"]),
    )
    selected: list[dict] = []
    sel_coords: list[tuple[float, float]] = []

    def _dist_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        dx = (lon1 - lon2) * np.cos(np.radians(0.5 * (lat1 + lat2))) * 111.2
        dy = (lat1 - lat2) * 111.2
        return float(np.hypot(dx, dy))

    for s in ordered:
        if len(selected) >= target_n:
            break
        if all(_dist_km(s["lat"], s["lon"], la, lo) >= min_km for la, lo in sel_coords):
            selected.append(s)
            sel_coords.append((s["lat"], s["lon"]))
    return sorted(selected, key=lambda s: s["id"])


def station_signature(surf: list[dict], raob: list[dict]) -> str:
    payload = (
        [(s["id"], round(s["lat"], 4), round(s["lon"], 4)) for s in surf],
        [(r["id"], round(r["lat"], 4), round(r["lon"], 4)) for r in raob],
        SURF_CHANNELS,
        RAOB_LEVELS,
        RAOB_CHANNELS,
    )
    return hashlib.sha256(repr(payload).encode()).hexdigest()


def build_stations(dest: Path = STATIONS_PATH, max_surf: int = 105) -> dict:
    """Query IEM GeoJSON once and write deterministic Arctic station manifest."""
    cat = catalog()
    cat_surf = {s["id"] for s in cat["surface"]}
    cat_raob = {s["id"] for s in cat["balloons"]}
    surf_cands: list[dict] = []
    seen: set[str] = set()
    with requests.Session() as session:
        for net in SURF_NETWORKS:
            resp = session.get(f"{BASE}/geojson/network/{net}.geojson", headers=AGENT, timeout=30)
            resp.raise_for_status()
            for feat in resp.json()["features"]:
                sid = str(feat["properties"]["sid"])
                if sid in cat_surf or sid in seen:
                    continue
                lon, lat = float(feat["geometry"]["coordinates"][0]), float(feat["geometry"]["coordinates"][1])
                if not (48.0 <= lat <= 75.0 and -179.0 <= lon <= -55.0):
                    continue
                if net == "AK_ASOS" and lat < 51.5:
                    continue
                elev_raw = feat["properties"].get("elevation")
                elev = float(elev_raw) if elev_raw not in (None, "", "M") else 0.0
                surf_cands.append({
                    "id": sid,
                    "network": net,
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "elev_m": round(elev, 1),
                    "name": str(feat["properties"].get("sname", "")),
                })
                seen.add(sid)
            time.sleep(0.3)

        raob_resp = session.get(f"{BASE}/geojson/network/RAOB.geojson", headers=AGENT, timeout=30)
        raob_resp.raise_for_status()
        raob_map: dict[str, dict] = {}
        for feat in raob_resp.json()["features"]:
            sid = str(feat["properties"]["sid"])
            if sid in cat_raob:
                continue
            lon, lat = float(feat["geometry"]["coordinates"][0]), float(feat["geometry"]["coordinates"][1])
            elev_raw = feat["properties"].get("elevation")
            elev = float(elev_raw) if elev_raw not in (None, "", "M") else 0.0
            raob_map[sid] = {
                "id": sid,
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "elev_m": round(elev, 1),
                "name": str(feat["properties"].get("sname", "")),
            }

    selected_surf = _greedy_spread(surf_cands, target_n=max_surf, min_km=110.0)
    selected_raob = sorted(
        [raob_map[sid] for sid in ARCTIC_RAOB_PRIORITY if sid in raob_map],
        key=lambda r: r["id"],
    )
    meta = {
        "signature": station_signature(selected_surf, selected_raob),
        "surface": selected_surf,
        "raob": selected_raob,
        "surf_channels": list(SURF_CHANNELS),
        "raob_levels": list(RAOB_LEVELS),
        "raob_channels": list(RAOB_CHANNELS),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
    tmp.replace(dest)
    LOG.info("Wrote Arctic stations manifest: %d surface, %d RAOB (sig=%.12s)",
             len(selected_surf), len(selected_raob), meta["signature"])
    return meta


def load_stations(path: Path = STATIONS_PATH) -> dict:
    meta = json.loads(path.read_text())
    expected = station_signature(meta["surface"], meta["raob"])
    if meta.get("signature") != expected:
        raise ValueError("Corrupt Arctic stations manifest signature")
    return meta


def parse_surface_csv(source: io.BytesIO | bytes, sites: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode IEM ASOS CSV into right-closed hourly arrays (absolute hPa, F, mph)."""
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    frame = pd.read_csv(
        buf,
        keep_default_na=False,
        na_values=["M", ""],
        low_memory=False,
        dtype={"station": str},
    )
    if frame.empty:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty((0, len(SURF_CHANNELS)), dtype=np.float32),
        )
    idx = {s["id"]: i for i, s in enumerate(sites)}
    frame = frame[frame["station"].isin(idx)].copy()
    if frame.empty:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty((0, len(SURF_CHANNELS)), dtype=np.float32),
        )
    times = pd.to_datetime(frame["valid"], format="%Y-%m-%d %H:%M", utc=True, errors="coerce")
    frame["hour"] = times.dt.ceil("h")
    frame = frame.dropna(subset=["hour"]).sort_values("valid", kind="stable")
    frame = frame.drop_duplicates(["hour", "station"], keep="last")
    hours = frame["hour"].to_numpy(dtype="datetime64[h]").astype(np.int64)
    indices = frame["station"].map(idx).to_numpy(dtype=np.int32)

    def _num(col: str, lo: float, hi: float) -> np.ndarray:
        if col not in frame.columns:
            return np.full(len(frame), np.nan, dtype=np.float32)
        arr = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float32)
        return bounded(arr, lo, hi).astype(np.float32)

    mslp = _num("mslp", 915.0, 1080.0)
    alt = _num("alti", 26.0, 32.2) * 33.8638867
    tmpf = _num("tmpf", -95.0, 115.0)
    dwpf = _num("dwpf", -110.0, 90.0)
    dwpf = np.where(dwpf > tmpf + 3.0, np.nan, np.where(dwpf > tmpf, tmpf, dwpf)).astype(np.float32)
    direction = np.deg2rad(_num("drct", 0.0, 360.0))
    speed = _num("sknt", 0.0, 120.0) * KT_MPH
    direction = np.where(speed == 0.0, 0.0, direction)
    u = (-np.sin(direction) * speed).astype(np.float32)
    v = (-np.cos(direction) * speed).astype(np.float32)
    vals = np.column_stack((mslp, alt, tmpf, dwpf, u, v)).astype(np.float32)
    return hours, indices, vals


def parse_raob_csv(source: io.BytesIO | bytes, site_idx: int, start_hour: int, n_12h: int) -> np.ndarray:
    """Decode IEM cgi-bin/request/raob.py CSV for one station into (n_12h, 2, 3) float32."""
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    out = np.full((n_12h, len(RAOB_LEVELS), len(RAOB_CHANNELS)), np.nan, dtype=np.float32)
    frame = pd.read_csv(
        buf,
        keep_default_na=False,
        na_values=["M", ""],
        low_memory=False,
        usecols=["validUTC", "pressure_mb", "height_m", "drct", "speed_kts"],
    )
    if frame.empty:
        return out
    p = pd.to_numeric(frame["pressure_mb"], errors="coerce")
    frame = frame[p.isin(RAOB_LEVELS)].copy()
    if frame.empty:
        return out
    frame["pressure_mb"] = p.loc[frame.index].astype(int)
    times = pd.to_datetime(frame["validUTC"], format="%Y-%m-%d %H:%M:%S", utc=True, errors="coerce")
    frame = frame.assign(ts=times).dropna(subset=["ts"])
    # Keep strictly 00/12 UTC synoptic launches
    frame = frame[frame["ts"].dt.hour.isin((0, 12)) & (frame["ts"].dt.minute == 0)]
    if frame.empty:
        return out
    hrs = frame["ts"].to_numpy(dtype="datetime64[h]").astype(np.int64)
    slots = (hrs - start_hour) // 12
    z = bounded(pd.to_numeric(frame["height_m"], errors="coerce").to_numpy(dtype=np.float64), 500.0, 7000.0)
    drct = bounded(pd.to_numeric(frame["drct"], errors="coerce").to_numpy(dtype=np.float64), 0.0, 360.0)
    kts = bounded(pd.to_numeric(frame["speed_kts"], errors="coerce").to_numpy(dtype=np.float64), 0.0, 260.0)
    ang = np.where(kts == 0.0, 0.0, np.deg2rad(drct))
    u = -np.sin(ang) * kts
    v = -np.cos(ang) * kts
    pres = frame["pressure_mb"].to_numpy(dtype=np.int64)
    for k in range(len(frame)):
        s = int(slots[k])
        if 0 <= s < n_12h:
            li = 0 if pres[k] == 500 else 1
            if np.isfinite(z[k]):
                out[s, li, 0] = float(z[k])
            if np.isfinite(u[k]) and np.isfinite(v[k]):
                out[s, li, 1] = float(u[k])
                out[s, li, 2] = float(v[k])
    return out


def _asos_params(station_ids: list[str], start: datetime, end: datetime) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = [("station", sid) for sid in station_ids]
    params.extend(("data", f) for f in ASOS_FIELDS)
    params.extend([
        ("year1", str(start.year)), ("month1", str(start.month)), ("day1", str(start.day)), ("hour1", str(start.hour)),
        ("year2", str(end.year)), ("month2", str(end.month)), ("day2", str(end.day)), ("hour2", str(end.hour)),
        ("tz", "UTC"), ("format", "onlycomma"), ("latlon", "no"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", "3"), ("report_type", "4"),
    ])
    return params


def _get_with_retry(session: requests.Session, url: str, params, timeout=(8, 60), tries: int = 4) -> bytes:
    delay = 1.5
    last_exc: Exception | None = None
    for attempt in range(tries):
        try:
            resp = session.get(url, params=params, headers=AGENT, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 < tries:
                time.sleep(delay)
                delay = min(delay * 2.0, 20.0)
    raise RuntimeError(f"IEM request failed after {tries} attempts: {last_exc}")


def archive_surface_year(year: int, meta: dict, folder: Path = FOLDER, force: bool = False) -> Path:
    dest = folder / f"surface-{year}.npz"
    if dest.is_file() and not force:
        return dest
    sites = meta["surface"]
    start = datetime(year, 1, 1, tzinfo=UTC)
    end = datetime(year + 1, 1, 1, tzinfo=UTC)
    s_hr = hour(start)
    e_hr = hour(end)
    n_hr = e_hr - s_hr
    data = np.full((n_hr, len(sites), len(SURF_CHANNELS)), np.nan, dtype=np.float32)

    batch_size = 15
    with requests.Session() as session:
        for i in range(0, len(sites), batch_size):
            chunk = [s["id"] for s in sites[i : i + batch_size]]
            raw = _get_with_retry(
                session,
                f"{BASE}/cgi-bin/request/asos.py",
                _asos_params(chunk, start, end),
                timeout=(10, 90),
            )
            if not raw.startswith(b"station,valid,"):
                raise ValueError(f"Unexpected ASOS response for {year} batch {i}")
            stamps, idxs, vals = parse_surface_csv(raw, sites)
            ok = (stamps >= s_hr) & (stamps < e_hr)
            data[stamps[ok] - s_hr, idxs[ok]] = vals[ok]
            time.sleep(0.35)

    p_cov = float(np.isfinite(data[..., 0]).mean())
    a_cov = float(np.isfinite(data[..., 1]).mean())
    LOG.info("Arctic surface %d: mslp=%.3f alt=%.3f", year, p_cov, a_cov)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, signature=meta["signature"], first=np.int64(s_hr), observations=data)
    tmp.replace(dest)
    return dest


def archive_raob_year(year: int, meta: dict, folder: Path = FOLDER, force: bool = False) -> Path:
    dest = folder / f"raob-{year}.npz"
    if dest.is_file() and not force:
        return dest
    sites = meta["raob"]
    start = datetime(year, 1, 1, tzinfo=UTC)
    end = datetime(year + 1, 1, 1, tzinfo=UTC)
    s_hr = hour(start)
    e_hr = hour(end)
    n_12h = (e_hr - s_hr) // 12
    data = np.full((n_12h, len(sites), len(RAOB_LEVELS), len(RAOB_CHANNELS)), np.nan, dtype=np.float32)

    sts = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    ets = end.strftime("%Y-%m-%dT%H:%M:%SZ")
    with requests.Session() as session:
        for i, site in enumerate(sites):
            raw = _get_with_retry(
                session,
                f"{BASE}/cgi-bin/request/raob.py",
                {"station": site["id"], "sts": sts, "ets": ets},
                timeout=(10, 90),
            )
            if raw.startswith(b"station,validUTC,"):
                data[:, i] = parse_raob_csv(raw, i, s_hr, n_12h)
            time.sleep(0.25)

    z5_cov = float(np.isfinite(data[:, :, 0, 0]).mean())
    z8_cov = float(np.isfinite(data[:, :, 1, 0]).mean())
    LOG.info("Arctic RAOB %d: z500=%.3f z850=%.3f", year, z5_cov, z8_cov)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, signature=meta["signature"], first=np.int64(s_hr), observations=data)
    tmp.replace(dest)
    return dest


def history(start: int, end: int, folder: Path = FOLDER) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read half-open [start, end) hourly Arctic surface and aligned 12-hourly RAOB."""
    meta = load_stations(folder / "stations.json")
    n_s = len(meta["surface"])
    n_r = len(meta["raob"])
    surf = np.full((end - start, n_s, len(SURF_CHANNELS)), np.nan, dtype=np.float32)
    r_start = (start // 12) * 12
    r_end = ((end + 11) // 12) * 12
    n_r_steps = (r_end - r_start) // 12
    raob = np.full((n_r_steps, n_r, len(RAOB_LEVELS), len(RAOB_CHANNELS)), np.nan, dtype=np.float32)

    for yr in range(instant(start).year, instant(end - 1).year + 1):
        sp = folder / f"surface-{yr}.npz"
        if sp.is_file():
            with np.load(sp, allow_pickle=False) as z:
                if str(z["signature"]) != meta["signature"]:
                    raise ValueError(f"Incompatible Arctic surface archive: {sp}")
                f0 = int(z["first"])
                obs = z["observations"]
                lo, hi = max(f0, start), min(f0 + len(obs), end)
                if hi > lo:
                    surf[lo - start : hi - start] = obs[lo - f0 : hi - f0]
        rp = folder / f"raob-{yr}.npz"
        if rp.is_file():
            with np.load(rp, allow_pickle=False) as z:
                if str(z["signature"]) != meta["signature"]:
                    raise ValueError(f"Incompatible Arctic RAOB archive: {rp}")
                f0 = int(z["first"])
                obs = z["observations"]
                lo, hi = max(f0, r_start), min(f0 + len(obs) * 12, r_end)
                if hi > lo:
                    raob[(lo - r_start) // 12 : (hi - r_start) // 12] = obs[(lo - f0) // 12 : (hi - f0) // 12]
    return surf, raob, meta


def recent(now: int, folder: Path = FOLDER) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fetch recent Arctic surface + RAOB strictly <= `now` with bounded timeout."""
    meta = load_stations(folder / "stations.json")
    s_sites = meta["surface"]
    r_sites = meta["raob"]
    r_idx = {r["id"]: i for i, r in enumerate(r_sites)}

    surf = np.full((SPAN, len(s_sites), len(SURF_CHANNELS)), np.nan, dtype=np.float32)
    raob = np.full((3, len(r_sites), len(RAOB_LEVELS), len(RAOB_CHANNELS)), np.nan, dtype=np.float32)
    s_start = now - SPAN + 1
    deadline = time.monotonic() + 18.0
    n_surf_live = 0
    n_raob_live = 0

    with requests.Session() as session:
        # 1. Single batched ASOS request for all ~105 Arctic stations (~50h window)
        try:
            start_dt = instant(s_start - 1) + timedelta(minutes=1)
            end_dt = instant(now) + timedelta(minutes=1)
            resp = session.get(
                f"{BASE}/cgi-bin/request/asos.py",
                params=_asos_params([s["id"] for s in s_sites], start_dt, end_dt),
                headers=AGENT,
                timeout=(4, 11),
            )
            resp.raise_for_status()
            if resp.content.startswith(b"station,valid,"):
                stamps, idxs, vals = parse_surface_csv(resp.content, s_sites)
                ok = (stamps >= s_start) & (stamps <= now)
                surf[stamps[ok] - s_start, idxs[ok]] = vals[ok]
                latest = surf[-3:]
                n_surf_live = int((np.isfinite(latest[..., 0]) | np.isfinite(latest[..., 1])).any(axis=0).sum())
        except Exception as exc:
            LOG.warning("Arctic live surface fetch unavailable: %.160s", exc)

        # 2. Up to 3 eligible synoptic RAOB cycles via cgi-bin/request/raob.py
        # (json/raob.py omits most AK/CA stations; the CSV endpoint has live data for all 25!)
        issue = (now - BALLOON_LAG) // 12 * 12
        raob_start = int(issue - 24)
        sts = instant(raob_start).strftime("%Y-%m-%dT%H:%M:%SZ")
        ets = (instant(issue) + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for si, r_site in enumerate(r_sites):
            if time.monotonic() > deadline:
                LOG.warning("Arctic live RAOB deadline reached at %d/%d", si, len(r_sites))
                break
            try:
                resp = session.get(
                    f"{BASE}/cgi-bin/request/raob.py",
                    params={"station": r_site["id"], "sts": sts, "ets": ets},
                    headers=AGENT,
                    timeout=(3, 5),
                )
                resp.raise_for_status()
                if resp.content.startswith(b"station,validUTC,"):
                    parsed = parse_raob_csv(resp.content, si, raob_start, 3)
                    # raob[0] = issue (latest), raob[1] = issue-12h, raob[2] = issue-24h
                    raob[0, si] = parsed[2]
                    raob[1, si] = parsed[1]
                    raob[2, si] = parsed[0]
            except Exception as exc:
                LOG.warning("Arctic live RAOB %s unavailable: %.120s", r_site["id"], exc)
        n_raob_live = int(np.isfinite(raob[0, :, 0, 0]).sum())

        # 3. Live Canadian High-Arctic WMO 3-09-057 BUFR supplement (dd.weather.gc.ca)
        # Supplies CYXY, CYEV, CYVQ, CYFB, CYYR, CYBK, CYRB, CYUX, CYCB in real time!
        try:
            import re
            import eccodes as ec

            ca_base = "https://dd.weather.gc.ca/today/bulletins/alphanumeric"
            ca_raob = [r for r in r_sites if r["id"].startswith("CY")]
            for lag_i in range(3):
                if time.monotonic() > deadline + 12.0:
                    break
                nominal = instant(int(issue - 12 * lag_i))
                for r_site in ca_raob:
                    sid = r_site["id"]
                    si = r_idx[sid]
                    if np.isfinite(raob[lag_i, si, 0, 0]):
                        continue
                    for hr_off, code in ((1, "S"), (0, "K")):
                        dir_url = f"{ca_base}/{nominal:%Y%m%d}/IU/{sid}/{nominal.hour + hr_off:02d}/"
                        try:
                            idx_r = session.get(dir_url, headers=AGENT, timeout=(3, 5))
                            if idx_r.status_code != 200:
                                continue
                            files = re.findall(
                                r'href="(IU' + code + r"B\d\d_" + sid + "_"
                                + nominal.strftime("%d%H%M") + r'_[A-Z_]*_\d+)"',
                                idx_r.text,
                            )
                            if not files:
                                continue
                            chosen = max(files, key=lambda nm: ("_CC" in nm, nm))
                            buf_r = session.get(dir_url + chosen, headers=AGENT, timeout=(3, 6))
                            if buf_r.status_code != 200 or b"BUFR" not in buf_r.content:
                                continue
                            raw_b = buf_r.content[buf_r.content.index(b"BUFR") :]
                            sz = int.from_bytes(raw_b[4:7], "big")
                            if sz > len(raw_b) or raw_b[sz - 4 : sz] != b"7777":
                                continue
                            h = ec.codes_new_from_message(raw_b[:sz])
                            try:
                                ec.codes_set(h, "unpack", 1)
                                n = int(ec.codes_get_array(h, "extendedDelayedDescriptorReplicationFactor")[0])
                                p_arr = ec.codes_get_array(h, "pressure")[:n].astype(np.float64)
                                z_arr = ec.codes_get_array(h, "nonCoordinateGeopotentialHeight")[:n].astype(np.float64)
                                wd_arr = ec.codes_get_array(h, "windDirection")[:n].astype(np.float64)
                                ws_arr = ec.codes_get_array(h, "windSpeed")[:n].astype(np.float64)
                                for li, lvl in enumerate(RAOB_LEVELS):
                                    mm = np.flatnonzero(p_arr == lvl * 100)
                                    if mm.size:
                                        mi = int(mm[0])
                                        if np.isfinite(z_arr[mi]) and 500.0 <= z_arr[mi] <= 7000.0:
                                            raob[lag_i, si, li, 0] = float(z_arr[mi])
                                        if np.isfinite(wd_arr[mi]) and np.isfinite(ws_arr[mi]) and abs(ws_arr[mi]) < 200.0:
                                            kts = float(ws_arr[mi]) / 0.514444444
                                            ang = 0.0 if kts == 0.0 else np.deg2rad(float(wd_arr[mi]))
                                            raob[lag_i, si, li, 1] = float(-np.sin(ang) * kts)
                                            raob[lag_i, si, li, 2] = float(-np.cos(ang) * kts)
                            finally:
                                ec.codes_release(h)
                            if np.isfinite(raob[lag_i, si, 0, 0]):
                                break
                        except Exception:
                            continue
            n_raob_live = int(np.isfinite(raob[0, :, 0, 0]).sum())
        except Exception as exc:
            LOG.warning("Arctic Canadian BUFR supplement skipped: %.120s", exc)

    info = {
        "surface_sites": len(s_sites),
        "surface_live": n_surf_live,
        "raob_sites": len(r_sites),
        "raob_live": n_raob_live,
        "signature": meta["signature"][:12],
    }
    return surf, raob, info


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-stations", action="store_true")
    parser.add_argument("--first", type=int, default=2014)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-surface", action="store_true")
    parser.add_argument("--only-raob", action="store_true")
    args = parser.parse_args()

    meta = build_stations() if args.build_stations or not STATIONS_PATH.is_file() else load_stations()
    for yr in range(args.first, args.last + 1):
        if not args.only_raob:
            archive_surface_year(yr, meta, force=args.force)
        if not args.only_surface:
            archive_raob_year(yr, meta, force=args.force)
