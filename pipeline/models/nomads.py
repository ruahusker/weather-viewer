"""Shared helpers for idx-subset downloads from NOMADS (and S3 mirrors).

NOMADS temporarily blocks client IPs that exceed roughly 120 requests per
minute, and a block would also break the other models that probe NOMADS.
Every request made through this module goes through one process-wide
limiter, and adjacent idx records are fetched as one byte range.
"""

import logging
import re
import threading
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError

logger = logging.getLogger(__name__)

NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
NOMADS_MAX_REQUESTS_PER_MINUTE = 60

_rate_lock = threading.Lock()
_request_times: list[float] = []


def _throttle(url: str) -> None:
    """Block until a request to NOMADS fits under the per-minute limit."""
    if "nomads.ncep.noaa.gov" not in url:
        return
    while True:
        with _rate_lock:
            now = time.monotonic()
            while _request_times and now - _request_times[0] >= 60:
                _request_times.pop(0)
            if len(_request_times) < NOMADS_MAX_REQUESTS_PER_MINUTE:
                _request_times.append(now)
                return
            wait = 60 - (now - _request_times[0]) + 0.05
        time.sleep(wait)


def open_url(url: str, *, method: str = "GET", headers: dict | None = None,
             timeout: int = 30):
    """urlopen with the NOMADS limiter applied."""
    _throttle(url)
    req = urllib.request.Request(url, method=method,
                                 headers={"User-Agent": "weather-viewer/1.0", **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def url_exists(url: str, tag: str, timeout: int = 10) -> bool:
    """HEAD a URL; False on 404 or any error."""
    try:
        with open_url(url, method="HEAD", timeout=timeout) as resp:
            return resp.status == 200
    except HTTPError as exc:
        if exc.code != 404:
            logger.warning("[%s] Availability check failed for %s: %s", tag, url, exc)
        return False
    except Exception as exc:
        logger.warning("[%s] Availability check failed for %s: %s", tag, url, exc)
        return False


def fetch_text(url: str, tag: str, timeout: int = 15) -> str | None:
    """GET a small text file (an .idx); None on 404 or error."""
    try:
        with open_url(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8")
    except HTTPError as exc:
        if exc.code != 404:
            logger.warning("[%s] idx fetch failed for %s: %s", tag, url, exc)
        return None
    except Exception as exc:
        logger.warning("[%s] idx fetch failed for %s: %s", tag, url, exc)
        return None


def parse_idx(idx_text: str) -> list[tuple[int, int, str]]:
    """Parse a wgrib2 .idx into (byte_start, byte_end, line); end -1 = to EOF."""
    records = []
    for line in (l.strip() for l in idx_text.strip().splitlines()):
        parts = line.split(":")
        if len(parts) < 3:
            continue
        try:
            records.append((int(parts[1]), line))
        except ValueError:
            continue
    result = []
    for i, (start, line) in enumerate(records):
        end = next((records[j][0] - 1 for j in range(i + 1, len(records)) if records[j][0] > start), -1)
        result.append((start, end, line))
    return result


def match_ranges(records: list[tuple[int, int, str]], patterns: list[str],
                 keep=None) -> list[tuple[int, int]]:
    """Byte ranges of records matching any pattern, adjacent ones merged.

    keep: optional predicate on the idx line, applied after pattern matching.
    """
    compiled = [re.compile(p) for p in patterns if p]
    picked = [(s, e) for s, e, line in records
              if any(r.search(line) for r in compiled) and (keep is None or keep(line))]
    merged: list[list[int]] = []
    for s, e in picked:
        if merged and merged[-1][1] != -1 and merged[-1][1] + 1 == s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def append_ranges(grib_url: str, ranges: list[tuple[int, int]], output_path: Path,
                  tag: str, timeout: int = 120) -> bool:
    """Append the given byte ranges of grib_url to output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "ab") as f:
        for start, end in ranges:
            rng = f"bytes={start}-" if end == -1 else f"bytes={start}-{end}"
            try:
                with open_url(grib_url, headers={"Range": rng}, timeout=timeout) as resp:
                    f.write(resp.read())
            except Exception as exc:
                logger.warning("[%s] Range download failed %s %s: %s", tag, grib_url, rng, exc)
                return False
    return output_path.exists() and output_path.stat().st_size > 0
