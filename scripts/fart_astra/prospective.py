"""Separate issue-specific direct forecast at 20 UTC. No simulation and no tuning.

Timestamp and hash the delivered artifacts before any verification. The station
and radar scorer is shared with the 18 UTC replay. Both controls stay separate.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.plains import grids
from scripts.fart_agent import files as f
from scripts.fart_astra import audit, observations, reference, score

LOG = logging.getLogger(__name__)
ISSUE = "2026122820"
START = datetime.strptime(ISSUE, observations.LEX).replace(tzinfo=UTC)
PROMPT = "1fa13d9fecd865338548b64e36cc02ce8ad829c817f0a5594cc6fcd30401db78"
TAG = "astra-fresh"
NOTE = (
    "\nLaunch note. Use /home/main/weather-viewer/.venv/bin/python as python. "
    "For temporary files use ./tmp, for matplotlib use ./tmp/mpl. \n"
)


def timestamp(file: Path) -> datetime:
    return datetime.fromtimestamp(file.stat().st_mtime, UTC)


def issue_inputs(lab: Path, pin: str) -> dict:
    folder = lab / "raw" / ISSUE
    rec = f.check(folder / "receipt.json", pin)
    if (
        rec["stamp"] != ISSUE
        or datetime.fromisoformat(rec["cutoff"]) != START + timedelta(minutes=25)
        or rec["packet"] != f.hash_file(folder / "weather.npz")
        or rec["fields"]["volume"] != [3, 2, *observations.SIZE]
    ):
        raise ValueError("Changed launch data")
    return rec


def fingerprint(lab: Path, home: Path, obs: str) -> str:
    source = issue_inputs(lab, obs)
    prompt = lab / (TAG + ".md")
    reply = lab / (TAG + ".txt")
    template = Path("docs/fart-astra-prospective-instructions.md")
    if (
        f.hash_file(template) != PROMPT
        or prompt.read_bytes() != template.read_bytes() + NOTE.encode()
        or not reply.stat().st_size
    ):
        raise ValueError("Order or outcome missing")
    completed = json.loads((lab / (TAG + ".events")).read_text().splitlines()[-1])
    if completed["type"] != "turn.completed" or not START + timedelta(
        minutes=25
    ) <= timestamp(prompt) < timestamp(reply):
        raise ValueError("No completed issue")
    home.mkdir(parents=True, exist_ok=True)
    folder = lab / "lab"
    files = [folder / "forecast.py", folder / "RUN.md"]
    files.extend(
        p
        for p in sorted(folder.rglob("*.py"))
        if p not in files and "tmp" not in p.relative_to(folder).parts
    )
    files.extend(folder / "out" / f"f{h:03}.npz" for h in range(85))
    files.extend(folder / "out/maps" / f"f{h:03}.png" for h in audit.MAPS)
    records = {}
    for p in files:
        if (
            not p.is_file()
            or p.resolve() != p.absolute()
            or not timestamp(prompt) <= timestamp(p) <= timestamp(reply)
        ):
            raise ValueError(f"Missing, linked or changed delivery {p.name}")
        records[p.relative_to(folder).as_posix()] = f.hash_file(p)
    listing = home / "sha256"
    text = "".join(f"{sig}  {key}\n" for key, sig in sorted(records.items()))
    if not listing.exists():
        with listing.open("x") as out:
            out.write(text)
    if listing.read_text() != text:
        raise ValueError("Delivery changed")
    return f.record(
        home / "manifest.json",
        {
            "issue": ISSUE,
            "inputs": obs,
            "packet": source["packet"],
            "delivery": f.hash_file(listing),
            "program": records["forecast.py"],
            "files": records,
            "requested_model": "gpt-6.3-astra",
            "effort": "medium",
            "start": timestamp(prompt).isoformat(),
            "finish": timestamp(reply).isoformat(),
            "fixed": datetime.now(UTC).isoformat(),
            "usage": completed["usage"],
            "instruction": f.hash_file(prompt),
            "prompt": PROMPT,
            "reply": f.hash_file(reply),
        },
    )


def physics(g: dict, state: tuple, h: int) -> tuple:
    """Use the fresh program's 4–30 bounds and float32 accumulation tolerance."""
    if (
        not 0 <= h <= 84
        or set(g) != set(audit.FIELDS)
        or any(not np.isfinite(v).all() for v in g.values())
    ):
        raise ValueError("Missing or invalid values")
    if np.any(g["dew"] > g["temp"] + 1e-5) or np.any(
        np.hypot(g["u"], g["v"]) > g["gust"] + 1.0e-5
    ):
        raise ValueError("Inconsistent dewpoint or wind")
    if np.any(g["refl1"] > g["refl"]) or g["refl1"].min() < -32 or g["refl"].max() > 85:
        raise ValueError("Inconsistent radar levels")
    q, s, k = state
    rain, frac = g["rain"], g["snowfrac"]
    if (
        not 0 <= frac.min() <= frac.max() <= 1
        or rain.min() < 0
        or (
            h == 0
            and (rain.max() > 0 or any(g[name].max() > 0 for name in audit.TOTALS))
        )
    ):
        raise ValueError("Precipitation or snow fraction")
    frozen = rain * frac
    dq = g["qpf"] - q
    ds = g["snow10"] - s
    dk = g["kuchera"] - k
    if min(dq.min(), ds.min(), dk.min()) < 0:
        raise ValueError("Decreasing storm total")
    for actual, expected, field in ((dq, rain, "qpf"), (ds, 10 * frozen, "snow10")):
        if (np.abs(actual - expected) > 2 * np.spacing(g[field]) + 1.0e-6).any():
            raise ValueError(f"Accumulation mismatch {field} at {h}")
    tol = 2 * np.spacing(g["kuchera"]) + 1.0e-6
    if np.any(dk > 30 * frozen + tol) or np.any(dk < 4 * frozen - tol):
        raise ValueError("Kuchera ratio mismatch")
    return tuple(g[name] for name in audit.TOTALS)


def verify(lab: Path, home: Path, manifest: str) -> str:
    receipt = f.check(home / "manifest.json", manifest)
    if receipt["issue"] != ISSUE or receipt["delivery"] != f.hash_file(home / "sha256"):
        raise ValueError("Missing original inventory")
    issue_inputs(lab, receipt["inputs"])
    with np.load(lab / "raw" / ISSUE / "weather.npz", allow_pickle=False) as z:
        mask = z["active"]
        if (
            mask.dtype != np.bool_
            or not np.array_equal(mask, score.grid.mask())
            or int(z["epoch"]) != int(START.timestamp())
        ):
            raise ValueError("Wrong domain or launch time")
    folder = lab / "lab"
    frames = {}
    state = (np.zeros(audit.N, "f"),) * 3
    required = {"forecast.py", "RUN.md", *(f"out/maps/f{h:03}.png" for h in audit.MAPS)}
    if not required.issubset(receipt["files"]):
        raise ValueError("Missing code, record or maps")
    for n, pin in receipt["files"].items():
        p = folder / n
        if (
            not re.fullmatch(r"[a-zA-Z0-9_/.-]+", n)
            or ".." in n
            or Path(n).is_absolute()
            or p.resolve() != p.absolute()
            or f.hash_file(p) != pin
        ):
            raise ValueError("Inventory mismatch")
        if p.suffix == ".png":
            with Image.open(p) as im:
                im.load()
                if im.format != "PNG" or min(im.size) < 600:
                    raise ValueError("Unreadable forecast sheet")
    for h in range(85):
        name = f"out/f{h:03}.npz"
        if name not in receipt["files"]:
            raise ValueError("Missing forecast hour")
        with np.load(folder / name, allow_pickle=False) as z:
            for field in set(audit.FIELDS) - {"refl", "refl1"}:
                if z[field].dtype != np.float32:
                    raise ValueError(f"Wrong precision for {field}")
        fields = audit.take(folder / name, mask)
        state = physics(fields, state, h)
        frames[str(h)] = {
            k: [float(a.min()), float(a.max())] for k, a in fields.items()
        }
        if h % 12 == 0:
            LOG.info("Checked F%02d", h)
    return f.record(
        home / "sealed.json",
        {
            "issue": ISSUE,
            "manifest": manifest,
            "delivery": receipt["delivery"],
            "prospective_from": next(
                (
                    h
                    for h in range(1, 85)
                    if datetime.fromisoformat(receipt["fixed"])
                    < START + timedelta(hours=h)
                ),
                None,
            ),
            "checked": datetime.now(UTC).isoformat(),
            "hours": 85,
            "active": int(mask.sum()),
            "frames": frames,
            "audit": f.hash_file(Path(__file__)),
        },
    )


def capture(home: Path, sig: str) -> str:
    proof = f.check(home / "sealed.json", sig)
    receipt = f.check(home / "manifest.json", proof["manifest"])
    if proof["delivery"] != receipt["delivery"] or proof["audit"] != f.hash_file(
        Path(__file__)
    ):
        raise ValueError("Changed delivery or checker")
    return reference.store(home, Path("data/plains"), ISSUE, sig)


def measure(lab: Path, home: Path, catalog: str, hours: int, tag: str) -> str:
    if not 1 <= hours <= 84 or tag not in ("provisional", "revised"):
        raise ValueError("Invalid request")
    if tag == "revised" and datetime.now(UTC) < START + timedelta(
        hours=hours + 1, minutes=17
    ):
        raise ValueError("Station reports still being revised")
    ref = f.check(home / "reference.json", catalog)
    seal = f.check(home / "sealed.json", ref["seal"])
    receipt = f.check(home / "manifest.json", seal["manifest"])
    if (
        ref["issue"] != ISSUE
        or ref["release"] != reference.R29A
        or seal["issue"] != ISSUE
        or receipt["issue"] != ISSUE
        or seal["audit"] != f.hash_file(Path(__file__))
        or receipt["delivery"] != seal["delivery"]
        or seal["delivery"] != f.hash_file(home / "sha256")
    ):
        raise ValueError("Incomplete provenance")
    root = home / "reference"
    if any(f.hash_file(root / ISSUE / k) != v for k, v in ref["files"].items()):
        raise ValueError("Changed reference")
    sensors = issue_inputs(lab, receipt["inputs"])
    data = Path("data/plains/conus")
    idx = score.indices(data / "sites.json", sensors["sources"]["catalog"])
    radar = home.parents[1] / "handoff-20261228/radar"
    reader = grids.Reader(root, ISSUE)
    items = [
        score.one(
            lab / "lab",
            receipt["files"],
            reader,
            h,
            idx,
            radar,
            data / "live/surface",
            start=START,
        )
        for h in range(1, hours + 1)
    ]
    times, counts, weather = zip(*items, strict=True)
    scores, stations = score.aggregate(list(counts), list(weather))
    return f.record(
        home / f"{tag}-{hours}.json",
        {
            "seal": ref["seal"],
            "control": catalog,
            "issue": ISSUE,
            "hours": hours,
            "tag": tag,
            "sources": times,
            "radar": scores,
            "stations": stations,
            "prospective_from": seal["prospective_from"],
            "scorer": f.hash_file(Path(score.__file__)),
            "driver": f.hash_file(Path(__file__)),
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("freeze", "check", "capture", "provisional", "revised")
    )
    p.add_argument("lab", type=Path)
    p.add_argument("home", type=Path)
    p.add_argument("pin")
    p.add_argument("--hours", type=int, default=1)
    args = p.parse_args()
    if args.stage == "freeze":
        result = fingerprint(args.lab, args.home, args.pin)
    elif args.stage == "check":
        result = verify(args.lab, args.home, args.pin)
    elif args.stage == "capture":
        result = capture(args.home, args.pin)
    else:
        result = measure(args.lab, args.home, args.pin, args.hours, args.stage)
    LOG.info("%s %s", args.stage, result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
