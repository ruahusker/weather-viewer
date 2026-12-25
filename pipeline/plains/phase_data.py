"""Direct, identifiable ASOS precipitation types at routine report time.

The class records what was falling at the station at observation time.
Amounts in the preceding hour cannot identify that type. Reserve negative
values for missing, unknown or unsupported reports throughout the builder.
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .archive import ROOT, batches, catalog
from .coverage import BASE, NATIONAL
from .observations import hour
from .records import target_ids

LOG = logging.getLogger(__name__)
CLASSES = ("dry", "rain", "snow", "freezing_or_mix")
FOLDER = ROOT / "phase" / "v1"
WX_PATTERN = re.compile(r"^(?:TS|SH)?(FZ)?((?:RA|DZ|SN|SG|PL|UP|GR|GS|IC){1,3})$")


def phase(codes: str) -> int:
    """Map a METAR present-weather group to a mutually exclusive class."""
    ice = liquid = snow = unknown = False
    for token in codes.upper().split():
        group = token.lstrip("+-")
        # Drifting, blowing and vicinity groups do not establish falling snow.
        if group.startswith(("VC", "DR", "BL")):
            continue
        m = WX_PATTERN.fullmatch(group)
        if m is None:
            if re.search(r"RA|DZ|SN|SG|PL|UP", group):
                unknown = True
            continue
        precip = m[2]
        ice |= "PL" in precip or bool(m[1] and ("RA" in precip or "DZ" in precip))
        liquid |= "RA" in precip or "DZ" in precip
        snow |= "SN" in precip or "SG" in precip
        unknown |= any(code in precip for code in ("UP", "GS", "GR", "IC"))
    if ice or (liquid and snow):
        return 3
    if snow:
        return 2
    if liquid:
        return 1
    return -1 if unknown else 0


def path(year: int) -> Path:
    return FOLDER / f"{year}.npz"


def build(year: int) -> None:
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    idx = {sites[i]["id"]: j for j, i in enumerate(ids) if sites[i]["asos"]}
    first = hour(datetime(year, 1, 1, tzinfo=UTC))
    end = hour(datetime(year + 1, 1, 1, tzinfo=UTC))
    labels = np.full((end - first + 1, len(ids)), -1, np.int8)
    sources = [(ROOT, "", sites)]
    if NATIONAL:
        import json

        from .national_history import PRIOR

        n = len(json.loads(PRIOR.read_text())["surface"])
        sources = [(BASE, "", sites[:n]), (ROOT, "extra-", sites[n:])]
    files = [
        base / "archive" / str(year) / f"{prefix}{i:03d}.csv.gz"
        for base, prefix, group in sources
        for i, names in enumerate(batches(group))
        if idx.keys() & set(names)
    ]
    for source in files:
        frame = pd.read_csv(
            source,
            usecols=["station", "valid", "vsby", "wxcodes"],
            keep_default_na=False,
            na_values=["M", ""],
            dtype={"station": str, "wxcodes": str},
        )
        frame = frame[frame["station"].isin(idx)].copy()
        times = pd.to_datetime(frame["valid"], format="%Y-%m-%d %H:%M", utc=True, errors="coerce")
        frame["hour"] = times.dt.ceil("h")
        frame = frame.dropna(subset=["hour"]).sort_values("valid", kind="stable")
        frame = frame.drop_duplicates(["hour", "station"], keep="last")
        vis = pd.to_numeric(frame["vsby"], errors="coerce")
        frame = frame[vis.between(0, 150)]
        t = frame["hour"].to_numpy(dtype="datetime64[h]").astype(np.int64) - first
        columns = frame["station"].map(idx).to_numpy(dtype=np.int32)
        codes = frame["wxcodes"].fillna("")
        valid = (t >= 0) & (t <= end - first)
        labels[t[valid], columns[valid]] = codes.map(
            {code: phase(code) for code in codes.unique()}
        ).to_numpy()[valid]
    dest = path(year)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, labels=labels, ids=ids, first=first, names=np.array([sites[i]["id"] for i in ids])
        )
    tmp.replace(dest)
    LOG.info("%d ASOS reports for %s stations stored in %s", year, len(idx), dest)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=2020)
    parser.add_argument("--last", type=int, default=2025)
    args = parser.parse_args()
    for yr in range(args.first, args.last + 1):
        build(yr)
