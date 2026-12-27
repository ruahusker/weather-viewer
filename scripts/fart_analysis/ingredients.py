"""Align competing forecast signals, without access to any verification scans.

Store r29 and the wetter r29 realization as float32 to preserve the reference
exactly. Preserve the separate 15 km columns so that pressure, vapor and the
independent gauge and station forecast can each be evaluated on the same days.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import balance, band_net, column_replay, expanded, resolution
from scripts.fart_analysis import band_issue as band
from scripts.fart_analysis import rain_fields as rain
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
META = ("name", "at", "lead", "valid", "offset", "support", "coarse")


def records(root: Path, year: int) -> Path:
    if year == 2025:
        return root / expanded.SUB
    if year == 2026:
        return root
    raise ValueError("Unknown year")


def source(root: Path, year: int) -> Path:
    return root / "ingredients" / str(year)


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def load_physics(root: Path, year: int, km: int) -> dict:
    folder = root / "resolution" / str(year) / str(km)
    meta = folder / "identity.json"
    rec = read(folder / "receipt.json")
    sig = read(meta)
    if (
        rec["identity"] != digest(meta)
        or sig["code"] != digest(Path(resolution.__file__))
        or sig["physics"] != digest(Path(balance.__file__))
        or sig["year"] != year
        or sig["km"] != km
    ):
        raise ValueError("Different solver")
    result = {}
    for key, sha in rec["files"].items():
        path = folder / key
        if digest(path) != sha:
            raise ValueError("Corrupt forecast")
        with np.load(path, allow_pickle=False) as f:
            t = int(f["t"])
            pairs = list(zip(f["site"].tolist(), f["lead"].tolist(), strict=True))
            if (
                str(f["identity"]) != rec["identity"]
                or key != f"{t}.npz"
                or pairs != list(map(tuple, sig["entries"][str(t)]))
            ):
                raise ValueError("Unmatched issue")
            for (s, h), v in zip(pairs, f["low"], strict=True):
                if (s, t, h) in result or v.shape != (25, 25, len(balance.LABELS)):
                    raise ValueError("Incompatible atmospheric data")
                result[s, t, h] = v
    if len(result) != rec["count"]:
        raise ValueError("Incomplete physics run")
    return result


def load_bands(root: Path, year: int, issues: list) -> dict:
    folder = band.folder(root, year, band_net.SEEDS)
    index = read(folder / "receipt.json")
    method = folder / "method.json"
    identity = read(method)
    if (
        index["method"] != digest(method)
        or identity["code"] != digest(Path(band.__file__))
        or identity["seeds"] != list(band_net.SEEDS)
    ):
        raise ValueError("Changed band method")
    result = {}
    for t in issues:
        path = folder / f"{t}.npz"
        if digest(path) != index["files"][str(t)]:
            raise ValueError("Unverified bands")
        with np.load(path, allow_pickle=False) as f:
            if (
                int(f["issue"]) != t
                or str(f["method"]) != index["method"]
                or np.max(f["surface"]) > t
                or np.max(f["air"]) + 2 > t
            ):
                raise ValueError("Incompatible issue time")
            result[t] = f["bands"]
    return result


def forecast(d: dict, maps: np.ndarray, bands: dict, physics: dict) -> dict:
    z = {k: d[k] for k in META}
    b = []
    p = []
    for i, (s, v, h) in enumerate(zip(z["name"], z["valid"], z["lead"], strict=True)):
        t = int(v - h)
        s = str(s)
        h = int(h)
        at = center(s)
        if tuple(z["at"][i]) != at:
            raise ValueError("Wrong patch")
        q = bands[t]
        b.append(
            np.stack(
                [band.remap(band.hour(q, j), at) for j in (h - 3, h, min(h + 3, 60))]
            )
        )
        p.append(physics[s, t, h])
    return dict(
        **z,
        base=maps[:, 0],
        potential=maps[:, 2],
        prob=d["prob"][:, 1].mean(axis=1, dtype="f"),
        bands=np.stack(b).astype("f2"),
        physics=np.stack(p),
        surface=d["weather"][:, resolution.SUBSET[0], resolution.SUBSET[1], :],
        layers=d["supply"][:, 0, ..., 12:32],
    )


def load(folder: Path, key: str, rec: dict) -> dict:
    return rain.read(folder / key, rec["files"][key], rec["manifest"])


def run(root: Path, year: int) -> None:
    start = time.monotonic()
    r = records(root, year)
    if shutil.disk_usage(root).free < 25 * 1024**3:
        raise RuntimeError("Storage margin")
    path, cols = rain.source(r, year)
    y = r / "rain" / str(year)
    fc = read(y / "receipt.json")
    info = read(y / "manifest.json")
    plan = resolution.jobs(root, year)
    work = column_replay.groups(plan)
    if (
        info["code"] != digest(Path(rain.__file__))
        or fc["manifest"] != digest(y / "manifest.json")
        or info["columns"] != digest(path / "receipt.json")
        or set(fc["files"]) != set(cols["files"])
        or set(work) != set(cols["files"])
    ):
        raise ValueError("Forecast methods inconsistent")
    bands = load_bands(root, year, sorted({t for s, t, h, n in plan}))
    fields = load_physics(root, year, 15)
    folder = source(root, year)
    folder.mkdir(parents=True, exist_ok=True)
    sig = freeze(
        folder / "manifest.json",
        {
            "year": year,
            "code": digest(Path(__file__)),
            "maps": digest(y / "receipt.json"),
            "pressure": digest(root / "resolution" / str(year) / "15/receipt.json"),
            "bands": digest(band.folder(root, year, band_net.SEEDS) / "receipt.json"),
        },
    )
    files = {}
    count = 0
    for i, (key, group) in enumerate(work.items(), 1):
        out = folder / key
        if not out.exists():
            d = rain.read(
                path / key,
                cols["files"][key],
                cols["manifest"],
                META + ("prob", "weather", "supply"),
            )
            a = forecast(d, load(y, key, fc)["maps"], bands, fields)
            with out.with_suffix(".part").open("wb") as f:
                np.savez(f, identity=sig, **a)
            out.with_suffix(".part").replace(out)
        with np.load(out, allow_pickle=False) as f:
            pairs = list(
                zip(f["name"], f["valid"], f["lead"], f["offset"], strict=True)
            )
            if str(f["identity"]) != sig or pairs != [
                (s, t + h + j, h + j, j) for s, t, h, n in group for j in range(n)
            ]:
                raise ValueError("Frame index")
        files[key] = digest(out)
        count += len(pairs)
        if i == 1 or i % 80 == 0 or i == len(work):
            LOG.info(
                "%d %d/%d %d frames %.1fs",
                year,
                i,
                len(work),
                count,
                time.monotonic() - start,
            )
    if count != len(fields) or count != fc["count"]:
        raise ValueError("Forecast count")
    LOG.info(
        "Forecast receipt %s",
        freeze(
            folder / "receipt.json", {"manifest": sig, "count": count, "files": files}
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, choices=(2025, 2026), required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a.root, a.year)
