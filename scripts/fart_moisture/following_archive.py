"""Verified access to the 6,000 new three-hour FART predictor paths.

All launch times were fixed before selecting a method. This reader has no
access to a radar target through its API. Missing radar is a later question.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.fart_moisture import episode_cache, following_inputs, sequence_run
from scripts.fart_moisture.forecasts import sha

IDENTITY = "3635f662fcad991b45cfdcaec9c0f4281efecbcc82841e5a29084afa1faffb4e"
SIZE = 6000
BATCH = 4
WINDOW = 3


def validate(rows: list[dict], site: str, job: dict) -> None:
    """Require a single forecast from the same site, initial hour and grid."""
    at = np.array(following_inputs.center(site))
    if len(rows) != WINDOW or job["offset"] != WINDOW - 1:
        raise ValueError("Missing weather hour")
    for offset, a in enumerate(rows):
        h = job["lead"] + offset - WINDOW + 1
        if (
            str(a["name"]) != site
            or a["valid"] != job["issue"] + h
            or a["lead"] != h
            or a["offset"] != offset
            or not np.array_equal(a["at"], at)
        ):
            raise ValueError("Wrong pressure window")
        if (
            a["support"].shape != (128, 128)
            or a["support"].dtype != bool
            or not np.array_equal(a["support"], rows[0]["support"])
            or not a["support"].any()
            or a["reference"].shape != (3, 128, 128)
            or not np.isfinite(a["reference"]).all()
        ):
            raise ValueError("Mismatched reference map")


@dataclass
class Archive:
    folder: Path
    schedule: list
    identity: str
    receipt: dict

    @classmethod
    def open(cls, root: Path, digest: str) -> Archive:
        folder = root / "episodes/future"
        key = folder / "identity.json"
        seal = folder / "receipt.json"
        if sha(key) != IDENTITY or sha(seal) != digest:
            raise ValueError("Unrecognized weather archive")
        record = json.loads(key.read_bytes())
        identity = sequence_run.digest(record)
        receipt = json.loads(seal.read_bytes())
        if (
            receipt["identity"] != identity
            or record["split"] != "future"
            or record["calendar"] != following_inputs.CALENDAR
            or record["batch"] != BATCH
            or record["count"] != SIZE
            or record["limit"]
            or set(receipt["files"]) != {f"b{i:04d}.npz" for i in range(0, SIZE, BATCH)}
        ):
            raise ValueError("Incomplete independent archive")
        return cls(
            folder,
            episode_cache.roster(root / "following", "future"),
            identity,
            receipt["files"],
        )

    def batch(self, i: int) -> list[list[dict]]:
        if not 0 <= i < SIZE or i % BATCH:
            raise ValueError("Unexpected batch position")
        file = self.folder / f"b{i:04d}.npz"
        if sha(file) != self.receipt[file.name]:
            raise ValueError("Changed weather record")
        group = self.schedule[i : i + BATCH]
        episode_cache.check(file, self.identity, group)
        with np.load(file, allow_pickle=False) as z:
            payload = {k: z[k] for k in z if k != "identity"}
        if any(len(x) != BATCH * WINDOW for x in payload.values()):
            raise ValueError("Truncated weather record")
        result = []
        for k, (site, job, length) in enumerate(group):
            if length != WINDOW:
                raise ValueError("Incorrect forecast length")
            rows = [
                {name: x[WINDOW * k + offset] for name, x in payload.items()}
                for offset in range(WINDOW)
            ]
            validate(rows, site, job)
            result.append(rows)
        return result
