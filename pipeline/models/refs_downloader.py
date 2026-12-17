"""Download REFS (RRFS Ensemble Forecast System) CONUS ensemble products.

REFS replaced HREF on 2026-11-03 (NWS SCN 26-47/26-48). Products come from
NOMADS production:
  refs/prod/refs.YYYYMMDD/CC/ensprod/refs.tCCz.{mean,prob,pmmn}.fFF.conus.grib2
Cycles 00/06/12/18 UTC, forecast hours 1-60. The mean, prob and pmmn subsets
are written into one GRIB so the renderer sees a single file, as with HREF.
"""

import logging
import os
import re
from datetime import datetime
from pathlib import Path

from ..config import GRIB_CACHE_DIR
from . import nomads
from .refs import (
    MEAN_PARAM_SEARCH_STRINGS,
    PMMN_PARAM_SEARCH_STRINGS,
    PROB_PARAM_SEARCH_STRINGS,
)

logger = logging.getLogger(__name__)

BASE_URL = f"{nomads.NOMADS_BASE}/refs/prod"

PRODUCTS = (
    ("mean", MEAN_PARAM_SEARCH_STRINGS),
    ("prob", PROB_PARAM_SEARCH_STRINGS),
    ("pmmn", PMMN_PARAM_SEARCH_STRINGS),
)

_ACC_RE = re.compile(r":(\d+)-(\d+) hour acc fcst:")


def _build_url(run_dt: datetime, fxx: int, product: str) -> str:
    date_str = run_dt.strftime("%Y%m%d")
    hh = run_dt.strftime("%H")
    return (f"{BASE_URL}/refs.{date_str}/{hh}/ensprod/"
            f"refs.t{hh}z.{product}.f{fxx:02d}.conus.grib2")


def _keep_hourly_precip(fxx: int):
    """REFS carries several APCP windows per hour; keep only (fxx-1)-fxx."""
    def keep(line: str) -> bool:
        if ":APCP:" not in line:
            return True
        m = _ACC_RE.search(line)
        return bool(m) and int(m.group(1)) == fxx - 1 and int(m.group(2)) == fxx
    return keep


def check_availability(run_dt: datetime, fxx: int = 1) -> bool:
    """True when every product's .idx exists for this forecast hour."""
    fxx = max(fxx, 1)
    return all(nomads.url_exists(_build_url(run_dt, fxx, p) + ".idx", "REFS")
               for p, _ in PRODUCTS)


def download_forecast_hour(run_dt: datetime, fxx: int) -> Path | None:
    """Download the mean+prob+pmmn subset for one forecast hour."""
    date_str = run_dt.strftime("%Y%m%d")
    hh = run_dt.strftime("%H")
    output_dir = GRIB_CACHE_DIR / "refs" / date_str
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"refs_{date_str}_{hh}_f{fxx:02d}.grib2"
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    keep = _keep_hourly_precip(fxx)
    plan = []
    for product, search in PRODUCTS:
        idx_text = nomads.fetch_text(_build_url(run_dt, fxx, product) + ".idx", "REFS")
        if idx_text is None:
            return None
        records = nomads.parse_idx(idx_text)
        if not records:
            logger.warning("[REFS] Empty %s idx for fxx=%02d", product, fxx)
            return None
        plan.append((product, nomads.match_ranges(records, list(search.values()), keep)))

    if not any(r for _, r in plan):
        logger.warning("[REFS] No matching records for fxx=%02d", fxx)
        return None

    partial = output_path.with_suffix(".grib2.part")
    partial.unlink(missing_ok=True)
    try:
        for product, ranges in plan:
            if not ranges:
                continue
            logger.info("[REFS] Downloading %s fxx=%02d (%d ranges)", product, fxx, len(ranges))
            if not nomads.append_ranges(_build_url(run_dt, fxx, product), ranges, partial, "REFS"):
                return None
        os.replace(partial, output_path)
        logger.info("[REFS] Downloaded fxx=%02d -> %s", fxx, output_path.name)
        return output_path
    finally:
        partial.unlink(missing_ok=True)
