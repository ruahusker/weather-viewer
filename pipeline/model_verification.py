"""Rolling ASOS verification comparing FART (plains) against closest NWP/ML peers.

Strict isolation:
  - Read-only access to ``data/plains/conus/sites.json``, ``data/plains/conus/live/surface/``,
    ``data/plains/grids/``, and ``data/grib_cache/``.
  - Writes exclusively to ``data/verification/`` (``forecasts.sqlite`` and ``summary.json``).
  - Never imported by or written into any FART training pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import zlib
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from pipeline.config import DATA_DIR, GRIB_CACHE_DIR
from pipeline.models import nbm
os.environ.setdefault("WX_PLAINS_DOMAIN", "conus")
os.environ.setdefault("WX_PLAINS_EXTENDED", "1")
from pipeline.plains.grids import Reader
from pipeline.processor import FieldProcessor

LOG = logging.getLogger(__name__)

VERIFICATION_DIR = DATA_DIR / "verification"
DB_PATH = VERIFICATION_DIR / "forecasts.sqlite"
SUMMARY_PATH = VERIFICATION_DIR / "summary.json"
SITES_PATH = DATA_DIR / "plains" / "conus" / "sites.json"
OBS_SURFACE_DIR = DATA_DIR / "plains" / "conus" / "live" / "surface"
OBS_COOP_DIR = DATA_DIR / "plains" / "conus" / "live" / "coop"
PLAINS_GRIDS_DIR = DATA_DIR / "plains" / "grids"
COOP_MAX_SNAP_DEG = 0.25  # ~25 km max ASOS-to-COOP snow depth match distance

TARGET_MODELS: tuple[str, ...] = ("plains", "hrrr", "rrfs", "rap", "nbm", "aifs", "aigfs")
TARGET_LEADS: tuple[int, ...] = (1, 3, 6, 12, 18, 24, 36, 48, 60, 72, 84)
WINDOWS: tuple[tuple[str, int], ...] = (("24h", 24), ("7d", 168), ("14d", 336), ("30d", 720))
RETENTION_DAYS = 35
MAX_SNAP_DEG = 0.50  # ~50 km max nearest-grid snap distance; outside domain becomes NaN

# Exact mapping to pipeline/plains/observations.py SURFACE column indices and units.
METRICS: dict[str, dict[str, Any]] = {
    "temp_2m": {
        "label": "2m Temp",
        "unit": "°F",
        "obs_col": 0,
        "obs_offset": 0.0,
        "bounds": (-80.0, 140.0),
    },
    "dewpoint_2m": {
        "label": "Dewpoint",
        "unit": "°F",
        "obs_col": 1,
        "obs_offset": 0.0,
        "bounds": (-90.0, 100.0),
    },
    "wind_speed": {
        "label": "Wind Speed",
        "unit": "mph",
        "obs_col": 4,
        "obs_offset": 0.0,
        "bounds": (0.0, 150.0),
    },
    "mslp": {
        "label": "MSLP",
        "unit": "hPa",
        "obs_col": 6,
        "obs_offset": 1000.0,
        "bounds": (920.0, 1065.0),
    },
    "precip_6h": {
        "label": "Rain 6h",
        "unit": "in",
        "obs_col": 8,
        "obs_offset": 0.0,
        "bounds": (0.0, 15.0),
    },
    "snow_depth": {
        "label": "Snow Depth",
        "unit": "in",
        "obs_col": None,
        "obs_offset": 0.0,
        "bounds": (0.0, 120.0),
    },
}

MODEL_META: dict[str, dict[str, str]] = {
    "plains": {"label": "FART", "color": "#38bdf8", "desc": "Observation-only hourly CONUS AI (0–84h)"},
    "hrrr": {"label": "HRRR", "color": "#f97316", "desc": "NOAA 3 km CONUS hourly (0–18/48h)"},
    "rrfs": {"label": "RRFS", "color": "#a78bfa", "desc": "NOAA 3 km next-gen CONUS (0–84h)"},
    "rap": {"label": "RAP", "color": "#facc15", "desc": "NOAA 13 km hourly rapid refresh (0–21/51h)"},
    "nbm": {"label": "NBM", "color": "#34d399", "desc": "National Blend of Models 2.5 km (no MSLP)"},
    "aifs": {"label": "AIFS", "color": "#fb7185", "desc": "ECMWF AI global 0.25° (6-hourly)"},
    "aigfs": {"label": "AIGFS", "color": "#94a3b8", "desc": "NOAA AI global 0.25° (6-hourly)"},
}

_HRRR_RE = re.compile(r"hrrr\.t(\d{2})z\.wrfsfcf(\d+)\.grib2$")
_RAP_RE = re.compile(r"rap\.t(\d{2})z\.awp130pgrbf(\d+)\.grib2$")
_RRFS_RE = re.compile(r"rrfs_(\d{8})_(\d{2})_f(\d+)\.grib2$")
_AIFS_RE = re.compile(r"(\d{10})0000-(\d+)h-oper-fc\.grib2$")
_AIGFS_RE = re.compile(r"aigfs_(\d{8})_(\d{2})_f(\d+)\.grib2$")
_NBM_RE = re.compile(r"nbm_(\d{8})_(\d{2})_f(\d+)_(temp_2m|dewpoint_2m|wind_speed)\.grib2$")
_RUN_ID_RE = re.compile(r"^\d{10}$")


def normalize_lon(lons: np.ndarray) -> np.ndarray:
    """Wrap longitudes to [-180, 180) so global [0, 360] GRIB grids align with ASOS sites."""
    return ((np.asarray(lons, dtype=np.float64) + 180.0) % 360.0) - 180.0


def load_stations(sites_path: Path = SITES_PATH) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, str]:
    """Return deterministically sorted US ASOS stations and their index/lat/lon arrays."""
    raw = json.loads(sites_path.read_text())["surface"]
    selected: list[dict[str, Any]] = []
    for idx, site in enumerate(raw):
        if site.get("asos") and site.get("country") == "US":
            selected.append({
                "surface_idx": idx,
                "id": str(site["id"]),
                "lat": float(site["lat"]),
                "lon": float(normalize_lon(site["lon"])),
            })
    selected.sort(key=lambda s: s["id"])
    surface_idx = np.array([s["surface_idx"] for s in selected], dtype=np.int32)
    lats = np.array([s["lat"] for s in selected], dtype=np.float64)
    lons = np.array([s["lon"] for s in selected], dtype=np.float64)
    digest = hashlib.sha256(",".join(s["id"] for s in selected).encode()).hexdigest()
    return selected, surface_idx, lats, lons, digest


def valid_utc_str(run_id: str, fxx: int) -> str:
    dt = datetime.strptime(run_id, "%Y%m%d%H").replace(tzinfo=UTC) + timedelta(hours=int(fxx))
    return dt.strftime("%Y%m%d%H")


def pack_values(values: np.ndarray) -> bytes:
    return zlib.compress(np.asarray(values, dtype=np.float32).tobytes(), level=6)


def unpack_values(blob: bytes, expected_len: int) -> np.ndarray:
    arr = np.frombuffer(zlib.decompress(blob), dtype=np.float32)
    if arr.shape[0] != expected_len:
        raise ValueError(f"Expected {expected_len} station values, got {arr.shape[0]}")
    return arr


def _open_db(db_path: Path = DB_PATH, station_hash: str | None = None) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    try:
        os.chmod(db_path.parent, 0o755)
    except OSError:
        pass
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS snapshots (
            model TEXT NOT NULL,
            run_id TEXT NOT NULL,
            fxx INTEGER NOT NULL,
            valid_utc TEXT NOT NULL,
            metric TEXT NOT NULL,
            values_blob BLOB NOT NULL,
            PRIMARY KEY (model, run_id, fxx, metric)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_snapshots_valid ON snapshots(valid_utc)")
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    if station_hash is not None:
        row = conn.execute("SELECT value FROM meta WHERE key='station_hash'").fetchone()
        if row is None:
            conn.execute("INSERT INTO meta(key, value) VALUES ('station_hash', ?)", (station_hash,))
            conn.commit()
        elif row[0] != station_hash:
            LOG.warning("Station list hash changed (%s -> %s); resetting snapshot table", row[0][:12], station_hash[:12])
            conn.execute("DELETE FROM snapshots")
            conn.execute("UPDATE meta SET value=? WHERE key='station_hash'", (station_hash,))
            conn.commit()
    return conn


def _parse_grib_key(model: str, path: Path) -> tuple[str, int] | None:
    name = path.name
    day_dir = path.parent.name
    if model == "hrrr":
        m = _HRRR_RE.search(name)
        if m and re.fullmatch(r"\d{8}", day_dir):
            return f"{day_dir}{m.group(1)}", int(m.group(2))
    elif model == "rap":
        m = _RAP_RE.search(name)
        if m and re.fullmatch(r"\d{8}", day_dir):
            return f"{day_dir}{m.group(1)}", int(m.group(2))
    elif model == "rrfs":
        m = _RRFS_RE.search(name)
        if m:
            return f"{m.group(1)}{m.group(2)}", int(m.group(3))
    elif model == "aifs":
        m = _AIFS_RE.search(name)
        if m:
            return m.group(1), int(m.group(2))
    elif model == "aigfs":
        m = _AIGFS_RE.search(name)
        if m:
            return f"{m.group(1)}{m.group(2)}", int(m.group(3))
    return None


def _build_grid_lookup(
    lats: np.ndarray, lons: np.ndarray, st_lats: np.ndarray, st_lons: np.ndarray, max_deg: float = MAX_SNAP_DEG
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row_idx, col_idx, valid_mask) mapping each station to nearest grid point."""
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = normalize_lon(lons)
    if lat_arr.ndim == 1 and lon_arr.ndim == 1:
        lon_2d, lat_2d = np.meshgrid(lon_arr, lat_arr)
    else:
        lat_2d, lon_2d = lat_arr, lon_arr
    # Scale longitude difference by cos(mean latitude) for isotropic distance checks.
    cos_lat = np.cos(np.deg2rad(np.clip(lat_2d, -85.0, 85.0)))
    st_cos = np.cos(np.deg2rad(st_lats))
    pts = np.column_stack((lat_2d.ravel(), (lon_2d * cos_lat).ravel()))
    query = np.column_stack((st_lats, st_lons * st_cos))
    # For global wraparound grids near +-180, US ASOS is strictly within [-172, -65], so no seam issue.
    tree = cKDTree(pts)
    dists, flat_idx = tree.query(query, k=1)
    rows, cols = np.unravel_index(flat_idx, lat_2d.shape)
    valid = np.isfinite(dists) & (dists <= max_deg)
    return rows.astype(np.int32), cols.astype(np.int32), valid


def _sample_field(
    data: np.ndarray, rows: np.ndarray, cols: np.ndarray, valid: np.ndarray, metric: str
) -> np.ndarray:
    out = np.full(rows.shape[0], np.nan, dtype=np.float32)
    vals = np.asarray(data[rows[valid], cols[valid]], dtype=np.float32)
    lo, hi = METRICS[metric]["bounds"]
    vals = np.where(np.isfinite(vals) & (vals >= lo) & (vals <= hi), vals, np.nan)
    out[valid] = vals
    return out


def _existing_keys(conn: sqlite3.Connection) -> set[tuple[str, str, int, str]]:
    return {
        (r[0], r[1], int(r[2]), r[3])
        for r in conn.execute("SELECT model, run_id, fxx, metric FROM snapshots").fetchall()
    }


def collect_snapshots(
    db_path: Path = DB_PATH,
    sites_path: Path = SITES_PATH,
    plains_dir: Path = PLAINS_GRIDS_DIR,
    grib_root: Path = GRIB_CACHE_DIR,
) -> dict[str, int]:
    """Snapshot available un-recorded model frames at US ASOS sites."""
    _, _, st_lats, st_lons, st_hash = load_stations(sites_path)
    conn = _open_db(db_path, st_hash)
    existing = _existing_keys(conn)
    lead_set = set(TARGET_LEADS)
    added: dict[str, int] = defaultdict(int)
    rows_to_insert: list[tuple[str, str, int, str, str, bytes]] = []
    now_cutoff = (datetime.now(UTC) - timedelta(days=RETENTION_DAYS)).strftime("%Y%m%d%H")

    # 1. FART (plains)
    if plains_dir.is_dir():
        station_cells: np.ndarray | None = None
        for rd in sorted(plains_dir.iterdir()):
            if not rd.is_dir() or not _RUN_ID_RE.fullmatch(rd.name):
                continue
            run_id = rd.name
            if not (rd / "index.json").is_file():
                continue
            try:
                reader = Reader(plains_dir, run_id)
            except Exception as exc:
                LOG.warning("Skipping plains run %s: %s", run_id, exc)
                continue
            if station_cells is None:
                station_cells = np.array(
                    [
                        -1 if (idx := reader.cell_index(float(la), float(lo))) is None else int(idx)
                        for la, lo in zip(st_lats, st_lons)
                    ],
                    dtype=np.int32,
                )
            ok = station_cells >= 0
            for fxx in TARGET_LEADS:
                if fxx > reader.ready:
                    continue
                v_utc = valid_utc_str(run_id, fxx)
                if v_utc < now_cutoff:
                    continue
                for metric in METRICS:
                    if ("plains", run_id, fxx, metric) in existing:
                        continue
                    hours = reader.hours.get(metric)
                    if not hours or fxx not in hours:
                        continue
                    try:
                        full = reader._row(metric, fxx)
                    except Exception as exc:
                        LOG.warning("Failed reading plains %s %s f%02d: %s", run_id, metric, fxx, exc)
                        continue
                    out = np.full(len(st_lats), np.nan, dtype=np.float32)
                    lo, hi = METRICS[metric]["bounds"]
                    vals = full[station_cells[ok]].astype(np.float32)
                    out[ok] = np.where(np.isfinite(vals) & (vals >= lo) & (vals <= hi), vals, np.nan)
                    rows_to_insert.append(("plains", run_id, fxx, v_utc, metric, pack_values(out)))
                    existing.add(("plains", run_id, fxx, metric))
                    added["plains"] += 1

    # 2. GRIB2 models (hrrr, rrfs, rap, aifs, aigfs)
    proc = FieldProcessor()
    lookup_cache: dict[tuple[str, tuple[int, ...]], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    metric_names = list(METRICS.keys())

    for model in ("hrrr", "rrfs", "rap", "aifs", "aigfs"):
        mdir = grib_root / model
        if not mdir.is_dir():
            continue
        files: dict[tuple[str, int], Path] = {}
        for fp in sorted(mdir.rglob("*.grib2")):
            parsed = _parse_grib_key(model, fp)
            if parsed is None:
                continue
            run_id, fxx = parsed
            if fxx not in lead_set or not _RUN_ID_RE.fullmatch(run_id):
                continue
            # Prefer newer/larger file if duplicates exist for same (run_id, fxx)
            prev = files.get((run_id, fxx))
            if prev is None or fp.stat().st_size > prev.stat().st_size:
                files[(run_id, fxx)] = fp

        # Group files by run_id so cumulative models (hrrr, rap, aifs, aigfs) can compute exact 6h diffs.
        by_run: dict[str, dict[int, Path]] = defaultdict(dict)
        for (run_id, fxx), fp in files.items():
            by_run[run_id][fxx] = fp

        for (run_id, fxx), fp in sorted(files.items()):
            v_utc = valid_utc_str(run_id, fxx)
            if v_utc < now_cutoff:
                continue
            needed = [
                m for m in metric_names
                if (model, run_id, fxx, m) not in existing and not (m == "precip_6h" and fxx < 6)
            ]
            if not needed:
                continue
            direct_needed = [m for m in needed if m != "precip_6h"]
            want_p6 = "precip_6h" in needed
            if direct_needed:
                try:
                    fields = proc.process_for_render(fp, direct_needed, fxx=fxx)
                except Exception as exc:
                    LOG.warning("Failed decoding %s %s f%02d (%s): %s", model, run_id, fxx, fp.name, exc)
                    fields = {}
            else:
                fields = {}

            if want_p6:
                try:
                    p6_res = proc.process_for_render(fp, ["precip_6h"], fxx=fxx)
                    e6 = p6_res.get("precip_6h")
                    if e6 is not None and e6.get("start_step") == fxx - 6:
                        fields["precip_6h"] = e6
                    else:
                        cur_res = proc.process_for_render(fp, ["precip"], fxx=fxx)
                        ec = cur_res.get("precip")
                        if ec is not None and ec.get("start_step") == 0:
                            if fxx == 6:
                                fields["precip_6h"] = ec
                            elif (fxx - 6) in by_run[run_id]:
                                prev_res = proc.process_for_render(by_run[run_id][fxx - 6], ["precip"], fxx=fxx - 6)
                                ep = prev_res.get("precip")
                                if ep is not None and ep.get("start_step") == 0 and ep["data"].shape == ec["data"].shape:
                                    diff_arr = np.maximum(
                                        ec["data"].astype(np.float32) - ep["data"].astype(np.float32), 0.0
                                    )
                                    fields["precip_6h"] = {**ec, "data": diff_arr, "start_step": fxx - 6}
                        elif ec is not None and ec.get("start_step") == fxx - 1:
                            # Hourly-reset model (e.g. RRFS): sum all 6 consecutive hourly files
                            hrs = list(range(fxx - 5, fxx + 1))
                            if all(h_i in by_run[run_id] for h_i in hrs):
                                acc = np.zeros_like(ec["data"], dtype=np.float32)
                                ok_sum = True
                                for h_i in hrs:
                                    eh = ec if h_i == fxx else proc.process_for_render(by_run[run_id][h_i], ["precip"], fxx=h_i).get("precip")
                                    if eh is None or eh.get("start_step") != h_i - 1 or eh["data"].shape != acc.shape:
                                        ok_sum = False
                                        break
                                    acc += np.maximum(np.nan_to_num(eh["data"].astype(np.float32), nan=0.0), 0.0)
                                if ok_sum:
                                    fields["precip_6h"] = {**ec, "data": acc, "start_step": fxx - 6}
                except Exception as exc:
                    LOG.warning("Skipping precip_6h %s %s f%02d: %s", model, run_id, fxx, exc)

            for metric in needed:
                entry = fields.get(metric)
                if entry is None or "data" not in entry or "lat" not in entry or "lon" not in entry:
                    continue
                data = entry["data"]
                key = (model, tuple(data.shape))
                lookup = lookup_cache.get(key)
                if lookup is None:
                    lookup = _build_grid_lookup(entry["lat"], entry["lon"], st_lats, st_lons)
                    lookup_cache[key] = lookup
                vals = _sample_field(data, *lookup, metric)
                if np.isfinite(vals).any():
                    rows_to_insert.append((model, run_id, fxx, v_utc, metric, pack_values(vals)))
                    existing.add((model, run_id, fxx, metric))
                    added[model] += 1

    # 3. NBM (one GRIB2 file per metric)
    nbm_dir = grib_root / "nbm"
    if nbm_dir.is_dir():
        for rd in sorted(nbm_dir.iterdir()):
            if not rd.is_dir() or not _RUN_ID_RE.fullmatch(rd.name):
                continue
            run_id = rd.name
            for fxx in TARGET_LEADS:
                v_utc = valid_utc_str(run_id, fxx)
                if v_utc < now_cutoff:
                    continue
                for metric in ("temp_2m", "dewpoint_2m", "wind_speed", "precip_6h", "snow_depth"):
                    if metric == "precip_6h" and fxx < 6:
                        continue
                    if ("nbm", run_id, fxx, metric) in existing:
                        continue
                    fp = nbm.cache_path(grib_root, run_id, fxx, metric)
                    if not fp.is_file():
                        continue
                    try:
                        fields = proc.process_for_render(fp, [metric], fxx=fxx)
                    except Exception as exc:
                        LOG.warning("Failed decoding nbm %s f%02d %s: %s", run_id, fxx, metric, exc)
                        continue
                    entry = fields.get(metric)
                    if entry is None:
                        continue
                    data = entry["data"]
                    key = ("nbm", tuple(data.shape))
                    lookup = lookup_cache.get(key)
                    if lookup is None:
                        lookup = _build_grid_lookup(entry["lat"], entry["lon"], st_lats, st_lons)
                        lookup_cache[key] = lookup
                    vals = _sample_field(data, *lookup, metric)
                    if np.isfinite(vals).any():
                        rows_to_insert.append(("nbm", run_id, fxx, v_utc, metric, pack_values(vals)))
                        existing.add(("nbm", run_id, fxx, metric))
                        added["nbm"] += 1

    if rows_to_insert:
        conn.executemany(
            "INSERT OR REPLACE INTO snapshots(model, run_id, fxx, valid_utc, metric, values_blob) VALUES (?, ?, ?, ?, ?, ?)",
            rows_to_insert,
        )
    deleted = conn.execute("DELETE FROM snapshots WHERE valid_utc < ?", (now_cutoff,)).rowcount
    conn.commit()
    conn.close()
    if deleted:
        LOG.info("Pruned %d snapshots older than %s", deleted, now_cutoff)
    LOG.info("Collected snapshots: %s", dict(added) or "none new")
    return dict(added)


def _load_coop_snow(
    coop_dir: Path, st_lats: np.ndarray, st_lons: np.ndarray, cutoff_utc: str
) -> dict[str, np.ndarray]:
    """Map 6-hourly COOP snow depth snapshots to nearest reporting US ASOS site within ~25 km."""
    out: dict[str, np.ndarray] = {}
    if not coop_dir.is_dir():
        return out
    try:
        from pipeline.plains.ground import inventory

        _, pts, sig = inventory()
    except Exception as exc:
        LOG.warning("Skipping COOP snow depth observations: %s", exc)
        return out

    # pts is (N_coop, 2) = [lon, lat]
    c_lons = normalize_lon(pts[:, 0])
    c_lats = np.asarray(pts[:, 1], dtype=np.float64)
    c_cos = np.cos(np.deg2rad(np.clip(c_lats, -85.0, 85.0)))
    s_cos = np.cos(np.deg2rad(st_lats))
    tree = cKDTree(np.column_stack((c_lats, c_lons * c_cos)))
    # Pre-fetch up to 8 nearest COOP stations per ASOS site so missing reports fall through cleanly
    dists, idxs = tree.query(np.column_stack((st_lats, st_lons * s_cos)), k=8)
    valid_nb = dists <= COOP_MAX_SNAP_DEG
    lo, hi = METRICS["snow_depth"]["bounds"]

    for fp in sorted(coop_dir.glob("*.npz")):
        stem = fp.stem
        if not _RUN_ID_RE.fullmatch(stem) or stem < cutoff_utc:
            continue
        try:
            with np.load(fp, allow_pickle=False) as z:
                if str(z["signature"]) != sig:
                    LOG.warning("COOP signature mismatch in %s", fp.name)
                    continue
                depth_in = np.expm1(z["data"][:, 0].astype(np.float32))
        except Exception as exc:
            LOG.warning("Skipping COOP %s: %s", fp.name, exc)
            continue
        depth_in = np.where(np.isfinite(depth_in) & (depth_in >= lo) & (depth_in <= hi), depth_in, np.nan)
        vals = np.full(len(st_lats), np.nan, dtype=np.float32)
        cand = np.where(valid_nb, depth_in[idxs], np.nan)
        has_any = np.isfinite(cand).any(axis=1)
        if has_any.any():
            first_ok = np.argmax(np.isfinite(cand[has_any]), axis=1)
            vals[has_any] = cand[has_any, first_ok]
            out[stem] = vals
    return out


def _load_obs(
    obs_dir: Path,
    surface_idx: np.ndarray,
    cutoff_utc: str,
    st_lats: np.ndarray | None = None,
    st_lons: np.ndarray | None = None,
    coop_dir: Path = OBS_COOP_DIR,
) -> dict[str, dict[str, np.ndarray]]:
    """Load live ASOS observations, exact 6h ASOS rain sums, and 6-hourly COOP snow depth."""
    obs: dict[str, dict[str, np.ndarray]] = {}
    hourly_rain: dict[str, np.ndarray] = {}
    if obs_dir.is_dir():
        rain_cut = (datetime.strptime(cutoff_utc, "%Y%m%d%H").replace(tzinfo=UTC) - timedelta(hours=6)).strftime("%Y%m%d%H")
        for fp in sorted(obs_dir.glob("*.npy")):
            stem = fp.stem
            if not _RUN_ID_RE.fullmatch(stem) or stem < rain_cut:
                continue
            try:
                raw = np.load(fp, allow_pickle=False)
            except Exception as exc:
                LOG.warning("Skipping obs %s: %s", fp.name, exc)
                continue
            if raw.ndim != 2 or raw.shape[0] <= int(surface_idx.max()):
                continue
            rows = raw[surface_idx]
            p_raw = rows[:, 8].astype(np.float32)
            hourly_rain[stem] = np.where(np.isfinite(p_raw) & (p_raw >= 0.0) & (p_raw <= 10.0), p_raw, np.nan)
            if stem < cutoff_utc:
                continue
            entry: dict[str, np.ndarray] = {}
            for metric, cfg in METRICS.items():
                if cfg["obs_col"] is None or metric == "precip_6h":
                    continue
                vals = rows[:, cfg["obs_col"]].astype(np.float32) + np.float32(cfg["obs_offset"])
                lo, hi = cfg["bounds"]
                entry[metric] = np.where(np.isfinite(vals) & (vals >= lo) & (vals <= hi), vals, np.nan)
            obs[stem] = entry

    # Exact 6-hour ASOS rain sums (require all 6 consecutive hourly observations present)
    lo_p, hi_p = METRICS["precip_6h"]["bounds"]
    for stem, entry in obs.items():
        dt = datetime.strptime(stem, "%Y%m%d%H").replace(tzinfo=UTC)
        keys = [(dt - timedelta(hours=k)).strftime("%Y%m%d%H") for k in range(6)]
        if all(k in hourly_rain for k in keys):
            stk = np.stack([hourly_rain[k] for k in keys], axis=0)
            ok6 = np.isfinite(stk).all(axis=0)
            tot = np.full(len(surface_idx), np.nan, dtype=np.float32)
            s_vals = np.where(ok6, stk, 0.0).sum(axis=0)
            tot[ok6] = np.clip(s_vals[ok6], lo_p, hi_p)
            entry["precip_6h"] = tot

    # 6-hourly COOP snow depth matched to nearest ASOS site within ~25 km
    if st_lats is not None and st_lons is not None:
        coop = _load_coop_snow(coop_dir, st_lats, st_lons, cutoff_utc)
        for stem, vals in coop.items():
            obs.setdefault(stem, {})["snow_depth"] = vals
    return obs


def _compute_stats(diff: np.ndarray, metric: str = "") -> dict[str, float]:
    digits = 4 if metric in ("precip_6h", "snow_depth") else 3
    return {
        "mae": round(float(np.mean(np.abs(diff))), digits),
        "bias": round(float(np.mean(diff)), digits),
        "rmse": round(float(np.sqrt(np.mean(diff * diff))), digits),
    }


def _score_window(
    data: dict[tuple[str, int, str], dict[str, np.ndarray]],
    obs: dict[str, dict[str, np.ndarray]],
    window_start: str,
) -> dict[str, Any]:
    matched_out: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in METRICS}
    all_out: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in METRICS}
    valid_hours_used: set[str] = set()

    for metric in METRICS:
        for model in TARGET_MODELS:
            model_matched: dict[str, Any] = {}
            model_all: dict[str, Any] = {}
            for fxx in TARGET_LEADS:
                m_map = data.get((model, fxx, metric))
                if not m_map:
                    continue
                p_map = data.get(("plains", fxx, metric), {})

                # All pairs in window
                a_diffs: list[np.ndarray] = []
                a_cycles = 0
                # Matched pairs against FART (identical valid_utc, lead, and station)
                m_diffs: list[np.ndarray] = []
                f_diffs: list[np.ndarray] = []
                m_cycles = 0

                for v_utc, fcst in m_map.items():
                    if v_utc < window_start:
                        continue
                    ob_entry = obs.get(v_utc)
                    if ob_entry is None or metric not in ob_entry:
                        continue
                    ob = ob_entry[metric]
                    mask_all = np.isfinite(fcst) & np.isfinite(ob)
                    if mask_all.any():
                        a_diffs.append(fcst[mask_all] - ob[mask_all])
                        a_cycles += 1
                        valid_hours_used.add(v_utc)

                    fart = p_map.get(v_utc)
                    if fart is not None:
                        mask_m = mask_all & np.isfinite(fart)
                        if mask_m.any():
                            m_diffs.append(fcst[mask_m] - ob[mask_m])
                            f_diffs.append(fart[mask_m] - ob[mask_m])
                            m_cycles += 1

                if a_diffs:
                    d_all = np.concatenate(a_diffs)
                    st = _compute_stats(d_all, metric)
                    st["n_pairs"] = int(d_all.size)
                    st["n_cycles"] = a_cycles
                    model_all[str(fxx)] = st
                if m_diffs:
                    d_m = np.concatenate(m_diffs)
                    d_f = np.concatenate(f_diffs)
                    digits = 4 if metric in ("precip_6h", "snow_depth") else 3
                    st = _compute_stats(d_m, metric)
                    fart_mae = float(np.mean(np.abs(d_f)))
                    st["fart_mae"] = round(fart_mae, digits)
                    st["delta_vs_fart"] = round(st["mae"] - fart_mae, digits)
                    st["n_pairs"] = int(d_m.size)
                    st["n_cycles"] = m_cycles
                    model_matched[str(fxx)] = st

            if model_matched:
                matched_out[metric][model] = model_matched
            if model_all:
                all_out[metric][model] = model_all

    return {
        "verified_hours": len(valid_hours_used),
        "matched": matched_out,
        "all": all_out,
    }


def build_summary(
    db_path: Path = DB_PATH,
    sites_path: Path = SITES_PATH,
    obs_dir: Path = OBS_SURFACE_DIR,
    summary_path: Path = SUMMARY_PATH,
) -> dict[str, Any]:
    """Score stored snapshots against ASOS observations and write summary.json atomically."""
    stations, surface_idx, st_lats, st_lons, _ = load_stations(sites_path)
    n_st = len(stations)
    now = datetime.now(UTC)
    max_hours = max(h for _, h in WINDOWS)
    cutoff_utc = (now - timedelta(hours=max_hours + 24)).strftime("%Y%m%d%H")
    obs = _load_obs(obs_dir, surface_idx, cutoff_utc, st_lats=st_lats, st_lons=st_lons)

    conn = _open_db(db_path)
    cur = conn.execute(
        "SELECT model, fxx, metric, valid_utc, values_blob FROM snapshots WHERE valid_utc >= ?",
        (cutoff_utc,),
    )
    data: dict[tuple[str, int, str], dict[str, np.ndarray]] = defaultdict(dict)
    valid_set: set[str] = set()
    for model, fxx, metric, v_utc, blob in cur:
        if model not in TARGET_MODELS or metric not in METRICS:
            continue
        if v_utc in obs:
            valid_set.add(v_utc)
        try:
            data[(model, int(fxx), metric)][v_utc] = unpack_values(blob, n_st)
        except Exception as exc:
            LOG.warning("Skipping corrupt snapshot %s f%s %s %s: %s", model, fxx, metric, v_utc, exc)
    snapshot_count = int(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])
    conn.close()

    windows_out: dict[str, Any] = {}
    for wname, hours in WINDOWS:
        wstart = (now - timedelta(hours=hours)).strftime("%Y%m%d%H")
        windows_out[wname] = _score_window(data, obs, wstart)

    verified_sorted = sorted(valid_set)
    summary: dict[str, Any] = {
        "collecting": len(verified_sorted) == 0,
        "updated_utc": now.isoformat().replace("+00:00", "Z"),
        "stations_count": n_st,
        "snapshots_count": snapshot_count,
        "earliest_valid_utc": verified_sorted[0] if verified_sorted else None,
        "latest_valid_utc": verified_sorted[-1] if verified_sorted else None,
        "hours_collected": len(verified_sorted),
        "leads": list(TARGET_LEADS),
        "models": MODEL_META,
        "metrics": {k: {"label": v["label"], "unit": v["unit"]} for k, v in METRICS.items()},
        "windows": windows_out,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    tmp_path = summary_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, separators=(",", ":")))
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, summary_path)
    if summary_path == SUMMARY_PATH:
        from pipeline.fart_scorecard import publish
        publish(summary_path.parent, now, WINDOWS, stations, data, obs, summary)
    LOG.info(
        "Wrote %s (%d snapshots, %d verified valid hours, %d US ASOS sites)",
        summary_path,
        snapshot_count,
        len(verified_sorted),
        n_st,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Collect ASOS forecast snapshots and/or write summary.json.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect-only", action="store_true", help="Only snapshot new model forecasts into SQLite.")
    group.add_argument("--summarize-only", action="store_true", help="Only recompute and write summary.json.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.summarize_only:
        collect_snapshots()
    if not args.collect_only:
        build_summary()


if __name__ == "__main__":
    main()
