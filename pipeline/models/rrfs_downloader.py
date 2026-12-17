"""Download deterministic RRFS CONUS fields.

RRFS became operational on 2026-11-03 (NWS SCN 26-48). The primary source is
NOMADS production; the NOAA S3 bucket has the same layout and is the
fallback (NOMADS keeps only about two days of data):
  rrfs.YYYYMMDD/CC/rrfs.tCCz.{prslev,2dfld}.3km.fFFF.conus.grib2
Pressure-level and 2D fields live in separate indexed GRIBs; both are needed
for the viewer's RRFS parameters.
"""

import logging
import os
from datetime import datetime
from pathlib import Path

from ..config import GRIB_CACHE_DIR
from . import nomads

logger = logging.getLogger(__name__)

SOURCES = (
    ("nomads", f"{nomads.NOMADS_BASE}/rrfs/prod"),
    ("aws", "https://noaa-rrfs-ops-pds.s3.amazonaws.com"),
)

PRODUCTS = ("prslev", "2dfld")

# Available run hours
RUN_HOURS = [0, 6, 12, 18]


def _build_url(base: str, run_dt: datetime, fxx: int, product: str = "prslev") -> str:
    """Build the URL for an RRFS CONUS GRIB file under one source base."""
    date_str = run_dt.strftime("%Y%m%d")
    hour_str = run_dt.strftime("%H")
    filename = f"rrfs.t{hour_str}z.{product}.3km.f{fxx:03d}.conus.grib2"
    return f"{base}/rrfs.{date_str}/{hour_str}/{filename}"


def check_availability(run_dt: datetime, fxx: int = 0) -> bool:
    """True when both products' .idx exist for this hour on any source."""
    for _, base in SOURCES:
        if all(nomads.url_exists(_build_url(base, run_dt, fxx, p) + ".idx", "RRFS")
               for p in PRODUCTS):
            return True
    return False


def _download_from(source: str, base: str, run_dt: datetime, fxx: int,
                   search_patterns: list[str], output_path: Path) -> bool:
    plan = []
    for product in PRODUCTS:
        idx_text = nomads.fetch_text(_build_url(base, run_dt, fxx, product) + ".idx", "RRFS")
        if idx_text is None:
            return False
        records = nomads.parse_idx(idx_text)
        if not records:
            logger.warning("[RRFS] Empty %s idx for fxx=%03d from %s", product, fxx, source)
            return False
        plan.append((product, nomads.match_ranges(records, search_patterns)))

    if not any(ranges for _, ranges in plan):
        logger.warning("[RRFS] No matching records for fxx=%03d from %s", fxx, source)
        return False

    partial = output_path.with_suffix(".grib2.part")
    partial.unlink(missing_ok=True)
    try:
        for product, ranges in plan:
            if not ranges:
                continue
            logger.info("[RRFS] Downloading %s fxx=%03d from %s (%d ranges)",
                        product, fxx, source, len(ranges))
            if not nomads.append_ranges(_build_url(base, run_dt, fxx, product),
                                        ranges, partial, "RRFS"):
                return False
        os.replace(partial, output_path)
        logger.info("[RRFS] Downloaded fxx=%03d from %s -> %s", fxx, source, output_path.name)
        return True
    finally:
        partial.unlink(missing_ok=True)


def download_forecast_hour(run_dt: datetime, fxx: int,
                           search_patterns: list[str]) -> Path | None:
    """Download an RRFS subset for one forecast hour using idx-based ranging.

    search_patterns: list of wgrib2 search regexes (e.g. ":TMP:2 m above ground:")
    Returns local Path to the subset GRIB, or None on failure.
    """
    date_str = run_dt.strftime("%Y%m%d")
    hour_str = run_dt.strftime("%H")

    output_dir = GRIB_CACHE_DIR / "rrfs" / date_str
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"rrfs_{date_str}_{hour_str}_f{fxx:03d}.grib2"

    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    for source, base in SOURCES:
        if _download_from(source, base, run_dt, fxx, search_patterns, output_path):
            return output_path
    return None
