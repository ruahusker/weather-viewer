"""Incremental six-hourly NBM ingestion, isolated from operational model pools."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import fcntl
import json
import logging
from pathlib import Path
import shutil
import threading

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .cleanup import enforce_retention
from .config import DATA_DIR, GRIB_CACHE_DIR, RENDERED_DIR
from .models.nbm import CORE_HOURS, PRODUCTS, cache_path, decode, inventory
from .palettes import CURRENT_PALETTE_VERSION
from .raster import publish
from .renderer import OverlayRenderer

logger = logging.getLogger(__name__)
BASE = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=.5, status_forcelist=(429, 500, 502, 503, 504))))
        _local.session = session
    return _local.session


def _url(run: str, hour: int, source: str) -> str:
    cycle = run[8:]
    return (f"{BASE}/blend.{run[:8]}/{cycle}/{source}/"
            f"blend.t{cycle}z.{source}.f{hour:03d}.co.grib2")


def _download(url: str, path: Path, span: tuple[int, int | None]) -> None:
    """Avoid a full-file download even if an upstream server ignores Range."""
    if path.is_file():
        return
    start, end = span
    headers = {"Range": f"bytes={start}-{end if end is not None else ''}"}
    with _session().get(url, headers=headers, timeout=(5, 30), stream=True) as res:
        res.raise_for_status()
        size = int(res.headers["Content-Length"])
        if (res.status_code != 206 or not 20 < size <= 16_000_000 or
                not res.headers.get("Content-Range", "").startswith(f"bytes {start}-{start+size-1}/") or
                (end is not None and size != end-start+1)):
            raise ValueError("Invalid NBM byte range")
        raw = res.content
        if (raw[:4] != b"GRIB" or raw[-4:] != b"7777" or len(raw) != size
                or int.from_bytes(raw[8:16], "big") != size):
            raise ValueError("Invalid NBM message")
        publish(path, raw)


def _process(renderer: OverlayRenderer, pool: ThreadPoolExecutor, run: str,
             hour: int, source: str, output: Path) -> bool:
    url = _url(run, hour, source)
    index = cache_path(GRIB_CACHE_DIR, run, hour, source).with_suffix(".idx")
    index.parent.mkdir(exist_ok=True, parents=True)
    if not index.exists():
        response = _session().get(url + ".idx", timeout=(5, 15))
        if response.status_code in (403, 404):
            return False
        response.raise_for_status()
        records = inventory(response.text, run, hour, source)
        if not records:
            raise ValueError("No matching grids")
        publish(index, response.content)
    else:
        records = inventory(index.read_text(), run, hour, source)

    def frame(key: str) -> Path:
        return output / key / f"f{hour:02d}.webp"

    required = [key for key in PRODUCTS if key in records and not frame(key).is_file()]
    if any(key in required for key in ("wind_speed", "wind_gusts")):
        required.insert(0, "_direction")
    paths = {key: cache_path(GRIB_CACHE_DIR, run, hour, key) for key in required}
    pending = {key: pool.submit(_download, url, paths[key], records[key]) for key in required}
    if "snow_6h" in records and hour >= 12 and not frame("snow_12h").is_file():
        previous = cache_path(GRIB_CACHE_DIR, run, hour - 6, "snow_6h")
        if not previous.is_file():
            raise FileNotFoundError(previous)
        paths["snow_12h"] = cache_path(GRIB_CACHE_DIR, run, hour, "snow_6h")
        pending["snow_12h"] = pending.get("snow_6h")
    for key, future in pending.items():
        if future is not None:
            future.result()
        if key == "_direction":
            continue
        field = decode(paths[key], key, hour)
        target = frame(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        if "u" in field:
            ok = renderer._render_wind_overlay(key, field, {"data": field["u"]},
                                               {"data": field["v"]}, target)
        else:
            ok = renderer.render_overlay(PRODUCTS[key].style, field, target)
        if not ok:
            raise RuntimeError(f"Render failed for {key}")
        if not (output / "bounds.json").is_file():
            bounds = renderer.get_data_bounds(field["lat"], field["lon"])
            publish(output / "bounds.json", json.dumps(dict(zip(
                ("south", "north", "west", "east"), bounds))).encode())
    return True


def update(run: str, hours: tuple[int, ...] = CORE_HOURS) -> None:
    init = datetime.strptime(run, "%Y%m%d%H")
    output = RENDERED_DIR / "nbm" / run
    meta_path = output / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    # Revisit completed hours when a new field is added, reusing existing frames.
    if meta.get("catalog") != list(PRODUCTS):
        meta = {}
    done = {source: set(meta.get(source + "_hours", [])) for source in ("core", "qmd")}
    renderer = OverlayRenderer()
    renderer._current_model_name = "nbm"
    waiting = set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for hour in hours:
            if shutil.disk_usage(DATA_DIR).free < 20 * 1024**3:
                logger.warning("Delaying NBM under disk pressure")
                return
            changed = False
            for source in done:
                if source in waiting or hour in done[source]:
                    continue
                try:
                    if not _process(renderer, pool, run, hour, source, output):
                        logger.info("%s %s F%03d not published yet", run, source, hour)
                        waiting.add(source)
                        continue
                except (OSError, ValueError, RuntimeError, KeyError):
                    logger.exception("%s %s F%03d failed, will retry", run, source, hour)
                    continue
                done[source].add(hour)
                changed = True
            if changed:
                logger.info("%s F%03d · Core %d QMD %d", run, hour, len(done["core"]), len(done["qmd"]))
                meta = {
                    "run_id": run, "model": "nbm", "init_time": init.isoformat() + "Z",
                    "catalog": list(PRODUCTS),
                    "parameters": [key for key in PRODUCTS if (output / key).is_dir()],
                    "forecast_hours": CORE_HOURS, "completed_fxx": sorted(done["core"] & done["qmd"]),
                    "core_hours": sorted(done["core"]), "qmd_hours": sorted(done["qmd"]),
                    "is_complete": all(set(CORE_HOURS) <= seen for seen in done.values()),
                    "palette_version": CURRENT_PALETTE_VERSION,
                }
                publish(meta_path, json.dumps(meta).encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--hours", nargs="+", type=int, choices=CORE_HOURS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with (DATA_DIR / ".nbm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.run:
            update(args.run, tuple(args.hours or CORE_HOURS))
            return
        now = datetime.now(timezone.utc)
        cycle = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
        # QMD can arrive hours after Core. Revisit the previous cycle too.
        for dt in (cycle - timedelta(hours=6), cycle):
            update(dt.strftime("%Y%m%d%H"))
        enforce_retention(model="nbm")


if __name__ == "__main__":
    main()
