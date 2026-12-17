"""Read-only HTTP API exposing precomputed wx-cubes forecasts, ensembles, bundles, and verification."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse

router = APIRouter(prefix="/api/cubes", tags=["wx-cubes"])

CUBES_DIR = Path(os.getenv("WX_CUBES_DIR", "/home/main/wx-cubes"))

MODELS = ("aifs", "ecmwf", "gdps", "gefs", "gfs", "hrrr", "rap", "refs", "rrfs")
ENSEMBLE_SOURCES = ("grand", "gefs", "ecens", "aifsens")
CITIES = (
    "Lincoln",
    "Omaha",
    "Grand Island",
    "Kearney",
    "North Platte",
    "Kansas City",
    "Des Moines",
    "Sioux Falls",
    "Denver",
)
SITE_TO_CITY = {
    "KLNK": "Lincoln",
    "KOMA": "Omaha",
    "KGRI": "Grand Island",
    "KLBF": "North Platte",
    "KFSD": "Sioux Falls",
    "KDSM": "Des Moines",
}

RUN_RE = re.compile(r"^[0-9]{10}$")
SITE_RE = re.compile(r"^[A-Z0-9]{3,5}$")

EWMA_A = 2.0 / 21.0
MAX_LEAD_DAYS = 8


def _data_dir() -> Path:
    return CUBES_DIR / "data"


def _validate_model(model: str) -> str:
    m = model.strip().lower()
    if m not in MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model}")
    return m


def _validate_ensemble_source(source: str) -> str:
    s = source.strip().lower()
    if s not in ENSEMBLE_SOURCES:
        raise HTTPException(status_code=404, detail=f"Unknown ensemble source: {source}")
    return s


def _validate_site(site: str) -> str:
    s = site.strip().upper()
    if not SITE_RE.fullmatch(s):
        raise HTTPException(status_code=400, detail=f"Invalid site ID: {site}")
    return s


def _list_runs(directory: Path, suffix: str = ".json") -> list[str]:
    if not directory.is_dir():
        return []
    runs = []
    for entry in directory.iterdir():
        if entry.is_file() and entry.name.endswith(suffix):
            stem = entry.name[: -len(suffix)]
            if RUN_RE.fullmatch(stem):
                runs.append(stem)
    runs.sort(reverse=True)
    return runs


def _resolve_run_id(directory: Path, run_id: str, suffix: str = ".json") -> tuple[str, bool]:
    """Return (resolved_10digit_id, is_mutable_latest)."""
    if run_id == "latest":
        runs = _list_runs(directory, suffix=suffix)
        if not runs:
            raise HTTPException(status_code=404, detail="No runs available")
        return runs[0], True
    if not RUN_RE.fullmatch(run_id):
        raise HTTPException(status_code=400, detail=f"Invalid run/cycle ID: {run_id}")
    return run_id, False


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Not found: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read {path.name}") from exc


def _read_text(path: Path) -> str:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Not found: {path.name}")
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read {path.name}") from exc


def _cache_headers(mutable: bool) -> dict[str, str]:
    max_age = 60 if mutable else 3600
    return {"Cache-Control": f"public, max-age={max_age}"}


def _open_verify_ro() -> sqlite3.Connection:
    db_path = _data_dir() / "verify" / "verify.db"
    if not db_path.is_file():
        raise HTTPException(status_code=404, detail="Verification database not available")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)


def _query_baseline(site: str) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: dict[str, Any] = {}
    con = _open_verify_ro()
    try:
        for src in ("baseline", "consensus"):
            row = con.execute(
                "SELECT max(issued_at) FROM fc WHERE source=? AND site=? AND issued_at<=?",
                (src, site, now_iso),
            ).fetchone()
            if not row or not row[0]:
                continue
            issued_at = row[0]
            rows = con.execute(
                "SELECT element, valid_date, start_utc, end_utc, value, version, meta "
                "FROM fc WHERE source=? AND site=? AND issued_at=?",
                (src, site, issued_at),
            ).fetchall()
            ctx = con.execute(
                "SELECT cycle, kind, runs FROM fc_ctx WHERE source=? AND issued_at=?",
                (src, issued_at),
            ).fetchone()
            out[src] = {
                "issued_at": issued_at,
                "cycle": ctx[0] if ctx else None,
                "kind": ctx[1] if ctx else None,
                "runs": json.loads(ctx[2]) if ctx and ctx[2] else None,
                "version": rows[0][5] if rows else None,
                "rows": [
                    {
                        "element": r[0],
                        "valid_date": r[1],
                        "start_utc": r[2],
                        "end_utc": r[3],
                        "value": r[4],
                        "meta": json.loads(r[6] or "{}"),
                    }
                    for r in rows
                ],
            }
    finally:
        con.close()
    return out


def _query_bias(site: str) -> dict[str, dict[str, Any]]:
    biases: dict[str, dict[str, Any]] = {}
    con = _open_verify_ro()
    try:
        for model in MODELS:
            for element in ("tmax", "tmin"):
                for lead in range(1, MAX_LEAD_DAYS + 1):
                    rows = con.execute(
                        "SELECT f.valid_date, f.value - w.value "
                        "FROM fc f JOIN obs_win w "
                        "ON w.site=f.site AND w.element=f.element "
                        "AND w.start_utc=f.start_utc AND w.end_utc=f.end_utc "
                        "WHERE f.source=? AND f.site=? AND f.element=? AND f.lead_day=? "
                        "AND w.value IS NOT NULL ORDER BY f.valid_date",
                        (f"model:{model}", site, element, lead),
                    ).fetchall()
                    if not rows:
                        continue
                    by_date: dict[str, list[float]] = {}
                    for valid_date, err in rows:
                        by_date.setdefault(valid_date, []).append(err)
                    ewma = 0.0
                    for valid_date in sorted(by_date):
                        errs = by_date[valid_date]
                        ewma = (1.0 - EWMA_A) * ewma + EWMA_A * (sum(errs) / len(errs))
                    biases[f"{model}:{element}:d{lead}"] = {
                        "bias": round(ewma, 2),
                        "days": len(by_date),
                    }
    finally:
        con.close()
    return biases


def _load_grand_latest() -> tuple[dict[str, Any] | None, Path | None]:
    grand_dir = _data_dir() / "ens" / "grand"
    latest_path = grand_dir / "latest.json"
    if latest_path.is_file():
        return _read_json(latest_path), latest_path
    runs = _list_runs(grand_dir)
    if not runs:
        return None, None
    fallback = grand_dir / f"{runs[0]}.json"
    return _read_json(fallback), fallback


@router.get("")
async def get_cubes_index() -> JSONResponse:
    """Discovery index of available wx-cubes forecasts, ensembles, bundles, and verification."""
    data_dir = _data_dir()
    available = data_dir.is_dir()
    cycles = _list_runs(data_dir / "cycles")

    models_info: dict[str, Any] = {}
    for m in MODELS:
        digest_runs = _list_runs(data_dir / "digests" / m)
        bundle_runs = _list_runs(data_dir / "bundles" / m)
        models_info[m] = {
            "latest_digest": digest_runs[0] if digest_runs else None,
            "latest_bundle": bundle_runs[0] if bundle_runs else None,
            "has_dprog": (data_dir / "bundles" / m / "dprog_KLNK.json").is_file(),
        }

    ensembles_info: dict[str, str | None] = {}
    for src in ENSEMBLE_SOURCES:
        if src == "grand":
            grand_data, _ = _load_grand_latest() if (data_dir / "ens" / "grand").is_dir() else (None, None)
            ensembles_info[src] = grand_data.get("run") if isinstance(grand_data, dict) else None
        else:
            ens_runs = _list_runs(data_dir / "ens" / src)
            ensembles_info[src] = ens_runs[0] if ens_runs else None

    sites: list[str] = []
    if available:
        grand_data, _ = _load_grand_latest() if (data_dir / "ens" / "grand").is_dir() else (None, None)
        if isinstance(grand_data, dict) and isinstance(grand_data.get("sites"), dict):
            sites = sorted(grand_data["sites"].keys())
        else:
            for m in MODELS:
                b_runs = _list_runs(data_dir / "bundles" / m)
                if b_runs:
                    b_data = _read_json(data_dir / "bundles" / m / f"{b_runs[0]}.json")
                    if isinstance(b_data.get("sites"), dict):
                        sites = sorted(b_data["sites"].keys())
                        break

    payload = {
        "available": available,
        "latest_cycle": cycles[0] if cycles else None,
        "models": models_info,
        "ensembles": ensembles_info,
        "sites": sites,
        "cities": list(CITIES),
        "endpoints": {
            "index": "/api/cubes",
            "brief": "/api/cubes/brief?site=KLNK&models=ecmwf,gfs,aifs,gdps,hrrr,rrfs",
            "cycles": "/api/cubes/cycles",
            "cycle": "/api/cubes/cycles/{cycle}?format=json|txt (cycle='latest' or YYYYMMDDHH)",
            "digests": "/api/cubes/digests/{model}",
            "digest": "/api/cubes/digests/{model}/{run_id}?format=json|txt",
            "bundles": "/api/cubes/bundles/{model}",
            "bundle_dprog": "/api/cubes/bundles/{model}/dprog",
            "bundle": "/api/cubes/bundles/{model}/{run_id}?site=KLNK&include_soundings=true&include_profile=true",
            "ensemble": "/api/cubes/ensemble/{source}?run_id=latest&site=KLNK",
            "verify_baseline": "/api/cubes/verify/baseline?site=KLNK",
            "verify_bias": "/api/cubes/verify/bias?site=KLNK",
            "setup_matrix": "/api/cubes/setup-matrix",
        },
    }
    return JSONResponse(content=payload, headers=_cache_headers(mutable=True))


@router.get("/cycles")
async def list_cycles() -> JSONResponse:
    """List available cross-model cycle IDs (newest first)."""
    cycles = _list_runs(_data_dir() / "cycles")
    return JSONResponse(
        content={"latest": cycles[0] if cycles else None, "cycles": cycles},
        headers=_cache_headers(mutable=True),
    )


@router.get("/cycles/{cycle}")
async def get_cycle(
    cycle: str,
    format: Literal["json", "txt"] = Query(default="json"),
):
    """Return cross-model consensus/spread table for a cycle ('latest' or YYYYMMDDHH)."""
    cycles_dir = _data_dir() / "cycles"
    resolved, is_latest = _resolve_run_id(cycles_dir, cycle, suffix=f".{format}")
    headers = _cache_headers(mutable=is_latest)
    if format == "txt":
        return PlainTextResponse(content=_read_text(cycles_dir / f"{resolved}.txt"), headers=headers)
    return JSONResponse(content=_read_json(cycles_dir / f"{resolved}.json"), headers=headers)


@router.get("/digests/{model}")
async def list_digests(model: str) -> JSONResponse:
    """List available synoptic digest runs for a model (newest first)."""
    m = _validate_model(model)
    runs = _list_runs(_data_dir() / "digests" / m)
    return JSONResponse(
        content={"model": m, "latest": runs[0] if runs else None, "runs": runs},
        headers=_cache_headers(mutable=True),
    )


@router.get("/digests/{model}/{run_id}")
async def get_digest(
    model: str,
    run_id: str,
    format: Literal["json", "txt"] = Query(default="json"),
):
    """Return per-run synoptic digest (tracks, 500 mb lows, cities, severe, extremes, anomalies)."""
    m = _validate_model(model)
    digest_dir = _data_dir() / "digests" / m
    resolved, is_latest = _resolve_run_id(digest_dir, run_id, suffix=f".{format}")
    headers = _cache_headers(mutable=is_latest)
    if format == "txt":
        return PlainTextResponse(content=_read_text(digest_dir / f"{resolved}.txt"), headers=headers)
    return JSONResponse(content=_read_json(digest_dir / f"{resolved}.json"), headers=headers)


@router.get("/bundles/{model}")
async def list_bundles(model: str) -> JSONResponse:
    """List available native station/sounding bundle runs for a model."""
    m = _validate_model(model)
    bundle_dir = _data_dir() / "bundles" / m
    runs = _list_runs(bundle_dir)
    return JSONResponse(
        content={
            "model": m,
            "latest": runs[0] if runs else None,
            "has_dprog": (bundle_dir / "dprog_KLNK.json").is_file(),
            "runs": runs,
        },
        headers=_cache_headers(mutable=True),
    )


@router.get("/bundles/{model}/dprog")
async def get_bundle_dprog(model: str) -> JSONResponse:
    """Return the last 4 runs side-by-side at KLNK (dprog/dt)."""
    m = _validate_model(model)
    path = _data_dir() / "bundles" / m / "dprog_KLNK.json"
    return JSONResponse(content=_read_json(path), headers=_cache_headers(mutable=True))


@router.get("/bundles/{model}/{run_id}")
async def get_bundle(
    model: str,
    run_id: str,
    site: str | None = Query(default=None),
    include_soundings: bool = Query(default=True),
    include_profile: bool = Query(default=True),
) -> JSONResponse:
    """Return native-grid station, neighborhood, feature, and sounding bundle for a run."""
    m = _validate_model(model)
    bundle_dir = _data_dir() / "bundles" / m
    resolved, is_latest = _resolve_run_id(bundle_dir, run_id, suffix=".json")
    data = _read_json(bundle_dir / f"{resolved}.json")

    if site is not None:
        s = _validate_site(site)
        sites_map = data.get("sites") or {}
        if s not in sites_map:
            raise HTTPException(status_code=404, detail=f"Site {s} not found in {m}/{resolved} bundle")
        data["sites"] = {s: sites_map[s]}
        if isinstance(data.get("profile"), dict):
            data["profile"] = {s: data["profile"][s]} if s in data["profile"] else {}
        if isinstance(data.get("neighbourhood"), dict):
            data["neighbourhood"] = {s: data["neighbourhood"][s]} if s in data["neighbourhood"] else {}
        if isinstance(data.get("features"), dict):
            data["features"] = {s: data["features"][s]} if s in data["features"] else {}
        if isinstance(data.get("soundings"), dict):
            snd = data["soundings"]
            filtered_snd: dict[str, Any] = {}
            for meta_key in ("schema", "note"):
                if meta_key in snd:
                    filtered_snd[meta_key] = snd[meta_key]
            if s in snd:
                filtered_snd[s] = snd[s]
            data["soundings"] = filtered_snd

    if not include_soundings:
        data.pop("soundings", None)
    if not include_profile:
        data.pop("profile", None)

    return JSONResponse(content=data, headers=_cache_headers(mutable=is_latest))


@router.get("/ensemble/{source}")
async def get_ensemble(
    source: str,
    run_id: str = Query(default="latest"),
    site: str | None = Query(default=None),
) -> JSONResponse:
    """Return ensemble summary and 500 mb clusters (grand, gefs, ecens, or aifsens)."""
    src = _validate_ensemble_source(source)
    ens_dir = _data_dir() / "ens" / src

    if src == "grand" and run_id == "latest":
        data, _ = _load_grand_latest()
        if data is None:
            raise HTTPException(status_code=404, detail="No grand ensemble data available")
        is_latest = True
    else:
        resolved, is_latest = _resolve_run_id(ens_dir, run_id, suffix=".json")
        data = _read_json(ens_dir / f"{resolved}.json")

    if site is not None:
        s = _validate_site(site)
        sites_map = data.get("sites") or {}
        if s not in sites_map:
            raise HTTPException(status_code=404, detail=f"Site {s} not found in {src} ensemble")
        data["sites"] = {s: sites_map[s]}

    return JSONResponse(content=data, headers=_cache_headers(mutable=is_latest))


@router.get("/verify/baseline")
async def get_verify_baseline(site: str = Query(default="KLNK")) -> JSONResponse:
    """Return latest EWMA bias-corrected baseline and raw consensus for a site."""
    s = _validate_site(site)
    result = _query_baseline(s)
    if not result:
        raise HTTPException(status_code=404, detail=f"No baseline/consensus rows for {s}")
    return JSONResponse(content={"site": s, **result}, headers=_cache_headers(mutable=True))


@router.get("/verify/bias")
async def get_verify_bias(site: str = Query(default="KLNK")) -> JSONResponse:
    """Return per-model, per-lead EWMA temperature biases for a site."""
    s = _validate_site(site)
    biases = _query_bias(s)
    return JSONResponse(
        content={"site": s, "biases": biases},
        headers=_cache_headers(mutable=True),
    )


@router.get("/setup-matrix")
async def get_setup_matrix() -> JSONResponse:
    """Return synoptic regime model-weighting matrix."""
    return JSONResponse(
        content=_read_json(CUBES_DIR / "setup_matrix.json"),
        headers=_cache_headers(mutable=False),
    )


@router.get("/brief")
async def get_forecast_brief(
    site: str = Query(default="KLNK"),
    models: str = Query(default="ecmwf,gfs,aifs,gdps,hrrr,rrfs"),
) -> JSONResponse:
    """One-shot compact forecast brief combining cycle, grand ensemble, verification, digests, and bundles."""
    s = _validate_site(site)
    city = SITE_TO_CITY.get(s)

    requested_models: list[str] = []
    for raw_m in models.split(","):
        cleaned = raw_m.strip().lower()
        if not cleaned:
            continue
        m = _validate_model(cleaned)
        if m not in requested_models:
            requested_models.append(m)
    if not requested_models:
        raise HTTPException(status_code=400, detail="At least one model must be specified")

    data_dir = _data_dir()

    # 1. Latest cross-model cycle
    cycle_payload: dict[str, Any] | None = None
    cycle_runs = _list_runs(data_dir / "cycles")
    if cycle_runs:
        c_id = cycle_runs[0]
        c_data = _read_json(data_dir / "cycles" / f"{c_id}.json")
        tables = c_data.get("tables") or {}
        cycle_payload = {
            "cycle": c_data.get("cycle", c_id),
            "members": c_data.get("members"),
            "city": city,
            "city_table": tables.get(city) if city else None,
        }

    # 2. Grand ensemble
    ensemble_payload: dict[str, Any] | None = None
    grand_data, _ = _load_grand_latest() if (data_dir / "ens" / "grand").is_dir() else (None, None)
    if isinstance(grand_data, dict):
        ensemble_payload = {
            "run": grand_data.get("run"),
            "created": grand_data.get("created"),
            "parts": grand_data.get("parts"),
            "weighting": grand_data.get("weighting"),
            "site_data": (grand_data.get("sites") or {}).get(s),
            "clusters": grand_data.get("clusters"),
        }

    # 3. Verification baseline + bias (graceful if DB missing)
    verify_payload: dict[str, Any] | None = None
    try:
        verify_payload = {
            "baseline": _query_baseline(s),
            "biases": _query_bias(s),
        }
    except HTTPException:
        verify_payload = None

    # 4. Per-model digests + dprog + neighbourhood + 12h features
    models_payload: dict[str, Any] = {}
    for m in requested_models:
        entry: dict[str, Any] = {}
        digest_dir = data_dir / "digests" / m
        d_runs = _list_runs(digest_dir, suffix=".txt")
        if d_runs:
            entry["run"] = d_runs[0]
            txt_path = digest_dir / f"{d_runs[0]}.txt"
            if txt_path.is_file():
                entry["digest_text"] = _read_text(txt_path)

        bundle_dir = data_dir / "bundles" / m
        if s == "KLNK" and (bundle_dir / "dprog_KLNK.json").is_file():
            entry["dprog_klnk"] = _read_json(bundle_dir / "dprog_KLNK.json")

        b_runs = _list_runs(bundle_dir)
        if b_runs:
            b_data = _read_json(bundle_dir / f"{b_runs[0]}.json")
            entry.setdefault("run", b_data.get("run", b_runs[0]))
            nb = (b_data.get("neighbourhood") or {}).get(s)
            if nb is not None:
                entry["neighbourhood"] = nb
            feats = (b_data.get("features") or {}).get(s)
            if isinstance(feats, list):
                entry["features"] = [fr for fr in feats if isinstance(fr, dict) and fr.get("fxx", 0) % 12 == 0]

        models_payload[m] = entry

    payload = {
        "site": s,
        "city": city,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle": cycle_payload,
        "ensemble": ensemble_payload,
        "verify": verify_payload,
        "models": models_payload,
    }
    return JSONResponse(content=payload, headers=_cache_headers(mutable=True))
