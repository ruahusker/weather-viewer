"""Transport forecast-only late wind and echo inputs for the 2025 experiment.

Use the existing F36–60 final frames in both development samples. Verify each
prior frame against the 3 km training representation. Do not reopen any labels.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import detail_bundle as history
from scripts.fart_unified import history_maps, lagged, wind_archive

LOG = logging.getLogger(__name__)
PINS = {
    "fit": (
        "c9f5e8c83600605ea3840ebd4cdcab2ca3177241dbe4054ef3dc98e3ce8ee8bb",
        "f3fc2dee59628d5941b5a3aaf6ac426c9093044bbf9955f6647ef6e04b19059f",
    ),
    "triplets": (
        "e3f459fa32f27b139e01263c4dc964d7cbd9e1c19dddf38be43978fb57a47182",
        "8e0ae96d80f771f40e19f349163c3f0f255265c5ed1609d6f2d3d6542eaba216",
    ),
}
FIELDS = ("issue", "site", "lead", "current", "v", "ok")


def folder(root: Path, group: str) -> Path:
    return history.folder(root, group) / "steering"


def method(group: str) -> dict:
    return {
        "group": group,
        "code": digest(Path(__file__)),
        "pins": list(PINS[group]),
        "prior": history_maps.PRIOR[group],
        "start": wind_archive.START,
        "modules": {
            a.__name__: digest(Path(a.__file__))
            for a in [history, history_maps, lagged, wind_archive]
        },
    }


def validate(previous: dict, data: dict) -> np.ndarray:
    idx = np.flatnonzero(previous["lead"] >= wind_archive.START)
    rows = len(idx)
    x, v, m = data["current"], data["v"], data["ok"]
    if (
        not rows
        or rows != len(x)
        or x.shape != (rows, 128, 128)
        or x.dtype != np.uint8
        or np.any((x > 0) & (x < 20))
        or v.shape != (rows, 32, 32, 2)
        or m.shape != v.shape[:-1]
        or v.dtype != np.float32
        or m.dtype != bool
        or not np.isfinite(v).all()
        or (v[~m] != 0).any()
    ):
        raise ValueError("Invalid development wind and reflectivity fields")
    if not np.array_equal(
        previous["prior"][idx, 0] == lagged.UNKNOWN, x == lagged.UNKNOWN
    ) or not all(
        np.array_equal(previous[name][idx], data[name])
        for name in ("issue", "lead", "site")
    ):
        raise ValueError("Wrong site, launch, lead or mask")
    return idx


def data(root: Path, g: str, pin: str) -> tuple:
    dest = folder(root, g)
    rec = archive.read(dest / "receipt.json", pin)
    if archive.read(dest / "method.json", rec["method"]) != method(g):
        raise ValueError("Unregistered speed input")
    path = dest / "inputs.npz"
    if path.is_symlink() or digest(path) != rec["maps"]:
        raise ValueError("Different forecast files")
    prior = history.read(root, g, PINS[g][0], True)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"method", *FIELDS} or str(z["method"]) != rec["method"]:
            raise ValueError("Changed portable bundle")
        d = {name: z[name] for name in FIELDS}
    i = validate(prior, d)
    x = np.concatenate([prior["prior"][i], d["current"][:, None]], 1)
    return d["issue"], d["lead"], d["site"], x, d["v"], d["ok"], i


def pack(root: Path, g: str) -> None:
    dest = folder(root, g)
    dest.mkdir(exist_ok=True, parents=True)
    sig = freeze(dest / "method.json", method(g))
    reader = history_maps.Forecasts(root, g)
    src = wind_archive.Source(root, g, PINS[g][1], reader.issues)
    earlier = history.read(root, g, PINS[g][0], True)
    blocks = []
    for t in reader.issues:
        row, prior = reader.get(t)
        idx, v, ok = src.get(row)
        end = idx % 3 == 2
        chosen = idx[end]
        if not len(chosen):
            continue
        before = np.flatnonzero(
            (earlier["issue"] == t) & (earlier["lead"] >= wind_archive.START)
        )
        if not np.array_equal(earlier["prior"][before], prior[chosen]):
            raise ValueError("Two earlier forecasts disagree")
        current = lagged.encode(row.b[chosen], row.mask[chosen])
        blocks.append(
            (
                np.full(len(chosen), t, "i8"),
                row.s[chosen],
                row.h[chosen],
                current,
                v[end],
                ok[end],
            )
        )
    d = dict(
        zip(FIELDS, (np.concatenate(a) for a in zip(*blocks, strict=True)), strict=True)
    )
    validate(earlier, d)
    pin = history.store(dest / "inputs.npz", d, FIELDS, sig)
    LOG.info(
        "Packed %d late samples %s",
        len(d["issue"]),
        freeze(dest / "receipt.json", {"method": sig, "maps": pin}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=PINS)
    args = parser.parse_args()
    pack(args.root, args.group)
