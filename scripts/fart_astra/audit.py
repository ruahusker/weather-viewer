"""Independent validation and sealing of the complete issue-specific Astra forecast."""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.fart_agent import files as f
from scripts.fart_astra.observations import SIZE, N

LOG = logging.getLogger(__name__)
ISSUE = "2026122818"
ORIGINAL = "8e5efdd68cc20332e13336765778665c8b7e70ba1bd4e40110d78d0766ec603c"
OBS = "00df7666137942925c33c9a416bc2bb39deba9a4ce6943b7d24f5453e52de8f0"
FIELDS = [
    "refl",
    "refl1",
    "temp",
    "dew",
    "u",
    "v",
    "gust",
    "mslp",
    "rain",
    "qpf",
    "snow10",
    "kuchera",
    "snowfrac",
]
MAPS = (1, 3, 6, 12, 24, 36, 48, 60, 84)
TOTALS = ("qpf", "snow10", "kuchera")


def bounds(a: dict, prev: dict, h: int) -> None:
    if set(a) != set(FIELDS) or not 0 <= h <= 84:
        raise ValueError("Unexpected keys or lead")
    if not all(np.isfinite(a[k]).all() for k in FIELDS):
        raise ValueError("Nonfinite point")
    if np.any(a["temp"] < a["dew"]) or np.any(
        a["gust"] + 1e-5 < np.hypot(a["u"], a["v"])
    ):
        raise ValueError("Water or wind inconsistency")
    if np.any(a["refl1"] > a["refl"]) or a["refl1"].min() < -32 or a["refl"].max() > 85:
        raise ValueError("Vertical inconsistency or out of bounds")
    for key in ("rain", "snowfrac", *TOTALS):
        if a[key].min() < 0 or (h == 0 and a[key].max() != 0):
            raise ValueError("Water bounds")
    if a["snowfrac"].max() > 1:
        raise ValueError("Snow fraction above unity")
    snow = a["rain"] * a["snowfrac"]
    increments = [a[k] - prev[k] for k in TOTALS]
    if any(i.min() < 0 for i in increments):
        raise ValueError("Decreasing accumulation")
    if not np.allclose(increments[0], a["rain"], rtol=1e-6, atol=0.00002):
        raise ValueError("QPF inconsistency")
    if not np.allclose(increments[1], 10 * snow, rtol=1e-6, atol=0.0002):
        raise ValueError("10:1 mass mismatch")
    if np.any(
        (increments[2] < snow * 5 - 0.0002) | (increments[2] > snow * 27 + 0.0002)
    ):
        raise ValueError("Kuchera bounds")


def take(p: Path, mask: np.ndarray, fields: list[str] = FIELDS) -> dict:
    with np.load(p, allow_pickle=False) as z:
        if set(z.files) != set(FIELDS) or len(z.files) != len(FIELDS):
            raise ValueError("Missing or duplicated product")
        a = {}
        for k in fields:
            v = z[k]
            if (
                v.shape != mask.shape
                or v.dtype.kind != "f"
                or not np.isnan(v[~mask]).all()
            ):
                raise ValueError(f"Invalid mask or data type {k}")
            a[k] = v[mask].astype("f", copy=False)
    return a


def verify(home: Path, dest: Path) -> str:
    sig = dest / "sha256"
    if f.hash_file(sig) != ORIGINAL:
        raise ValueError("Not the original delivered files")
    receipt = f.check(home / "raw" / ISSUE / "receipt.json", OBS)
    src = home / "raw" / ISSUE / "weather.npz"
    if receipt["packet"] != f.hash_file(src):
        raise ValueError("Observation packet changed")
    with np.load(src, allow_pickle=False) as z:
        active = z["active"]
    if active.dtype != bool or active.shape != SIZE or int(active.sum()) != N:
        raise ValueError("Unexpected grid")
    lab = home / "lab"
    records = {
        name: digest
        for digest, name in (s.split("  ") for s in sig.read_text().splitlines())
    }
    if len(records) != 100 or any(
        f.hash_file(lab / p) != v for p, v in records.items()
    ):
        raise ValueError("Delivery changed after first seal")
    frames = {}
    prev = {k: np.zeros(N, "f") for k in TOTALS}
    for h in range(85):
        a = take(lab / "out" / f"f{h:03}.npz", active)
        bounds(a, prev, h)
        prev = {k: a[k] for k in TOTALS}
        frames[str(h)] = {k: [float(v.min()), float(v.max())] for k, v in a.items()}
    for h in MAPS:
        with Image.open(lab / "out/maps" / f"f{h:03}.png") as im:
            im.load()
            if im.size != (2000, 2625):
                raise ValueError("Wrong map size")
    prompt = home / "astra-complete.md"
    reply = home / "astra-complete.txt"
    events = home / "astra-complete.events"
    end = json.loads(events.read_text().splitlines()[-1])
    if end.get("type") != "turn.completed":
        raise ValueError("Incomplete invocation")
    text = (lab / "run.log").read_text()
    xyz = re.search(r"(?m)^84 ([\d.]+) ", text)
    runtime = float(text.split("elapsed seconds ")[-1].strip())
    if not xyz or runtime < float(xyz[1]):
        raise ValueError("Invalid runtime record")
    return f.record(
        dest / "sealed.json",
        {
            "issue": ISSUE,
            "checked": datetime.now(UTC).isoformat(),
            "delivery": ORIGINAL,
            "obs": OBS,
            "input": receipt["packet"],
            "program": records["forecast.py"],
            "audit": f.hash_file(Path(__file__)),
            "model_requested": "gpt-6.3-astra",
            "effort": "medium",
            "prompt": f.hash_file(prompt),
            "reply": f.hash_file(reply),
            "start": datetime.fromtimestamp(prompt.stat().st_mtime, UTC).isoformat(),
            "finish": datetime.fromtimestamp(reply.stat().st_mtime, UTC).isoformat(),
            "usage": end["usage"],
            "hours": 85,
            "active": N,
            "fields": len(FIELDS),
            "seconds_numeric": float(xyz[1]),
            "seconds_with_maps_and_checks": runtime,
            "maps": list(MAPS),
            "extremes": frames,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("dest", type=Path)
    LOG.info("Forecast audit %s", verify(**vars(p.parse_args())))
