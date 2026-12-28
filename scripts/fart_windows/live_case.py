"""Snapshot published FART fields privately for the single 20Z gauge example.

This diagnostic reads only FART's own precipitation fields. It never changes
a product or writes in the viewer's active directories.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from pipeline.plains import grids
from scripts.fart_agent import files as f
from scripts.fart_astra import prospective, reference, score
from scripts.fart_windows import extract as ex
from scripts.fart_windows import fit, verify

LOG = logging.getLogger(__name__)
CONTROL = "f994912f9bcee18ebf3873f531c7d5868d7f3ad993b1f393536e298979906865"
FIELDS = {"pop_1h": 1, "pop_6h": 6, "precip": 1}


def names(catalog: Path, ids: np.ndarray) -> tuple:
    all_sites = json.loads(catalog.read_text())["surface"]
    sites = [all_sites[i] for i in ids]
    book = {}
    hashes = {}
    for origin in (catalog.parent.parent, catalog.parent):
        for state in sorted({v["state"] for v in sites}):
            path = origin / "networks" / (state + "_ASOS.json")
            if not path.exists():
                continue
            hashes[str(path.relative_to(catalog.parent.parent))] = f.hash_file(path)
            for o in json.loads(path.read_text()):
                book[state, o["id"]] = o["properties"]
    out = []
    for v in sites:
        item = book[v["state"], v["id"]]
        name = item["sname"].strip()
        if not name:
            raise ValueError("Missing station label")
        tz = ZoneInfo(item["tzname"])
        out.append(
            {
                "site": v["id"],
                "label": name,
                "state": v["state"],
                "zone": str(tz.key),
                "gauge": bool(v["gauge"]),
            }
        )
    return out, hashes


def run(root: Path) -> str:
    w = ex.home(root)
    out = w / "current"
    out.mkdir(exist_ok=True)
    src = w.parent / "astra/20"
    match = f.check(src / "reference.json", CONTROL)
    if match["issue"] != prospective.ISSUE or match["release"] != reference.R29A:
        raise ValueError("Different reference")
    ref = grids.Reader(src / "reference", prospective.ISSUE)
    site = grids.Reader(Path("data/plains/grids"), prospective.ISSUE)
    if site.ready != 84 or ref.ready != 84 or not site.extended or not ref.extended:
        raise ValueError("Incomplete site forecast")
    issued = f.check(w / "issued.json", verify.ISSUE)
    roster = ex.sites(root)
    catalog = Path("data/plains/conus/sites.json")
    ids, idx, gauges = score.indices(catalog, roster["catalog"])
    if not np.array_equal(ids, roster["station_ids"]) or not np.array_equal(
        gauges, roster["gauges"]
    ):
        raise ValueError("Different inventory")
    stations, hashes = names(catalog, ids)
    values = {}
    source = {}
    for k, start in FIELDS.items():
        p = site.storage.path(k)
        sig = f.hash_file(p)
        series = np.stack([site._row(k, h)[idx] for h in range(start, 61)]).astype("d")
        if f.hash_file(p) != sig or not np.isfinite(series).all() or series.min() < 0:
            raise ValueError("Bad grid")
        if k == "precip" and (
            sig != match["files"][p.name] or sig != f.hash_file(ref.storage.path(k))
        ):
            raise ValueError("Wrong precipitation reference")
        source[k] = sig
        values[k] = series if k == "precip" else series / 100
    low, high = fit.endpoints(values["pop_1h"][None], 3)
    x = np.zeros_like(low)
    for a, b in fit.PARTS:
        ix = np.s_[:, a // 3 : b // 3]
        coef = issued["weights"]["3"][fit.key(a, b)]["weight"]
        x[ix] = low[ix] * (1 - coef) + high[ix] * coef
    if not np.isfinite(x).all() or (values["pop_6h"] > 1).any():
        raise ValueError("Bad public chances")
    store = f.arrays(out / "sample.npz", {"ids": ids, "chance": x[0], **values})
    return f.record(
        out / "sample.json",
        {
            "fit": verify.ISSUE,
            "control": CONTROL,
            "stamp": prospective.ISSUE,
            "time": datetime.now(UTC).isoformat(),
            "source": f.hash_file(Path(__file__)),
            "inventory": hashes,
            "sites": stations,
            "files": source,
            "sample": store,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Sample %s", run(**vars(p.parse_args())))
