"""Require a common generator on the 3,159 overlapping 2025 forecasts.

Only forecast arrays and calendar keys are used. This checks against the
previous FART patch replay, not against the published national rasters.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis import ingredients, moist_learn, rain_fields
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, reference, weather

LOG = logging.getLogger(__name__)


def read_control(root: Path, info: dict, pin: str, receipt: str) -> tuple:
    folder = root / "storm" / info["group"] / "control"
    index = archive.read(folder / "receipt.json", receipt)
    method = archive.read(folder / "method.json", index["method"])
    if (
        method["r29a"] != cases.REF
        or method["plan"] != pin
        or method["code"] != digest(Path(reference.__file__))
        or method["generator"] != weather.GEN
        or method["weights"] != reference.PINS[reference.SHARP]
        or method["replay"] != digest(Path(reference.replay.__file__))
    ):
        raise ValueError("Incompatible control")
    wx = archive.complete(root, info, pin, "weather", method["weather"])
    if set(wx) != set(index["files"]):
        raise ValueError("Different dates")
    return folder, index, wx


def run(root: Path, pin: str, receipt: str) -> str:
    info = cases.load(root, "fit", pin)
    new, index, files = read_control(root, info, pin, receipt)
    plan = root / "extended-dev/plan.json"
    allowed = {
        (s, t, h) for s, t, h, n in archive.read(plan, cases.PLAN)["jobs"] if n == 3
    }
    match = {}
    for t in cases.launches(info):
        p, _, _ = archive.check(root, info, pin, t, "weather", files[str(t)])
        f = new / f"{t}.npz"
        if digest(f) != index["files"][str(t)]:
            raise ValueError("Changed reference")
        with np.load(p) as z, np.load(f) as out:
            archive.aligned(out, info, t, index["method"])
            entries = [
                (k, (s, t, h))
                for k, (s, h) in enumerate(cases.pairs(info, t))
                if (s, t, h) in allowed
            ]
            ii = [k for k, _ in entries]
            common = (z["weather"][ii], z["noise"][ii], z["mask"][ii], out["base"][ii])
            for k, (_, key) in enumerate(entries):
                match[key] = tuple(x[k] for x in common)
    if len(match) != 1053:
        raise ValueError("Unexpected common group")
    path, cols = rain_fields.source(ingredients.records(root, 2025), 2025)
    old = ingredients.source(root, 2025)
    previous = archive.read(old / "receipt.json", moist_learn.BASE)
    mismatches = {k: 0 for k in ("weather", "noise", "mask", "base", "5", "20", "35")}
    peak = 0.0
    seen = set()
    for name, sha in cols["files"].items():
        a = rain_fields.read(
            path / name,
            sha,
            cols["manifest"],
            ("name", "lead", "offset", "valid", "support", "weather", "noise"),
        )
        b = rain_fields.read(
            old / name,
            previous["files"][name],
            previous["manifest"],
            ("base", "name", "offset", "lead", "valid"),
        )
        if not all(
            np.array_equal(a[k], b[k]) for k in ("name", "offset", "lead", "valid")
        ):
            raise ValueError("Previous keys changed")
        for i, (site, h, k, v) in enumerate(
            zip(a["name"], a["lead"], a["offset"], a["valid"], strict=True)
        ):
            ident = (site, int(v - h), int(h - k))
            if ident not in match:
                continue
            if (ident, k) in seen:
                raise ValueError("Duplicate overlap")
            seen.add((ident, k))
            x, n, m, dbz = match[ident]
            for key, pa, pb in (
                ("weather", x[k], a["weather"][i]),
                ("noise", n[k], a["noise"][i]),
                ("mask", m, a["support"][i]),
                ("base", dbz[k], b["base"][i]),
            ):
                mismatches[key] += int(
                    np.count_nonzero(~((pa == pb) | (np.isnan(pa) & np.isnan(pb))))
                )
            peak = max(peak, float(np.max(np.abs(dbz[k] - b["base"][i]))))
            for cut in (5, 20, 35):
                mismatches[str(cut)] += int(
                    np.count_nonzero((dbz[k] >= cut) != (b["base"][i] >= cut))
                )
    LOG.info(
        "Shared %d maps, differences %s, peak %.8f dBZ", len(seen), mismatches, peak
    )
    if (
        len(seen) != 3159
        or any(mismatches[k] for k in mismatches if k != "base")
        or peak > 1e-3
    ):
        raise ValueError("Investigate control drift")
    return freeze(
        new / "overlap.json",
        {
            "plan": pin,
            "control": receipt,
            "previous": moist_learn.BASE,
            "maps": len(seen),
            "differences": mismatches,
            "peak": peak,
            "code": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", required=True)
    p.add_argument("--control", required=True)
    a = p.parse_args()
    LOG.info("Matches %s", run(a.root, a.plan, a.control))
