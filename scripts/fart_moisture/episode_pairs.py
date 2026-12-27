"""Join forecast-only development tiles and the two observed radar hours."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import digest

FORECAST = "d06c7b1ccb913862fd180c310cf7bc43dce60c404d5ba9041f68959234d58417"
OBSERVED = "98faf03b234c268a91b66e7197f9659c9a2ff73ad793fc62ea67a91a28ff9811"
RECEIPT = "cfb03cb118490ea59c80af6e7e4a67cc6eb872064e8e3be5b594876635899796"


def development(
    root: Path, limit: int = 0, step: int = 1
) -> Iterator[tuple[list[dict], np.ndarray]]:
    """The full run requires an intact M1 receipt. Bounded pilots can run early."""
    forecast = root / "dev"
    obs = root / "observed" / "paired.npz"
    description = forecast / "identity.json"
    if (
        not 0 <= limit <= 6584
        or not 1 <= step <= 100
        or sha(description) != FORECAST
        or sha(obs) != OBSERVED
    ):
        raise ValueError("Unknown development comparison")
    model = digest(json.loads(description.read_bytes()))
    seal = forecast / "receipt.json"
    if seal.exists():
        if sha(seal) != RECEIPT:
            raise ValueError("Changed M1 development receipt")
        receipt = json.loads(seal.read_bytes())
        if receipt["identity"] != model or len(receipt["files"]) != 1646:
            raise ValueError("Incomplete forecasts")
        proofs = receipt["files"]
    elif not limit:
        raise ValueError("Only bounded pilots until the complete receipt arrives")
    else:
        proofs = {}
    with np.load(obs, allow_pickle=False) as z:
        lookup = {
            (str(s), int(h)): i
            for i, (s, h) in enumerate(zip(z["site"], z["valid"], strict=True))
        }
        at, observed = z["at"], z["dbz"]
    if len(lookup) != 1644 or observed.shape != (1644, 2, 128, 128):
        raise ValueError("Wrong observation roster")
    seen = set()
    done = 0
    for index in range(0, 6584, 4):
        file = forecast / f"b{index:04d}.npz"
        if proofs and sha(file) != proofs[file.name]:
            raise ValueError("Altered weather forecasts")
        with np.load(file, allow_pickle=False) as z:
            if str(z["identity"]) != model or len(z["valid"]) != 8:
                raise ValueError("Incorrect forecast source")
            group = {k: z[k] for k in z if k != "identity"}
        for j in range(0, 8, 2):
            rows = [{k: v[q] for k, v in group.items()} for q in (j, j + 1)]
            a, b = rows
            site, valid, h = str(b["name"]), int(b["valid"]), int(b["lead"])
            key = (site, valid, h)
            if (
                h not in (24, 36, 48, 60)
                or a["lead"] != h - 1
                or a["valid"] != valid - 1
                or instant(valid).year != 2025
                or a["offset"] != 0
                or b["offset"] != 1
                or str(a["name"]) != site
                or key in seen
            ):
                raise ValueError("Invalid pair")
            seen.add(key)
            k = lookup.get((site, valid))
            if k is None:
                continue
            for t, row in enumerate(rows):
                if not np.array_equal(row["at"], at[k]) or np.any(
                    np.isfinite(observed[k, t]) & ~row["support"]
                ):
                    raise ValueError("Mismatched radar footprint")
            done += 1
            if (done - 1) % step == 0:
                yield rows, observed[k]
            if limit and done >= limit:
                return
    if done != 6576:
        raise ValueError("Unexpected missing measurements")
