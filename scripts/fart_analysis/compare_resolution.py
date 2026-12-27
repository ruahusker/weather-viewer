"""Compare four pressure calculations on identical 2025 radar windows.

Hold the 3 km rendering, verification grid and rule fixed. The pressure and
moisture calculation runs at different resolutions, then all branches
sample the same points at 15 km intervals for the echo predictor.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import development, growth, saturation
from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring

LOG = logging.getLogger(__name__)
KM = (15, 9, 6, 3)


def run(root: Path) -> None:
    begin = time.monotonic()
    folder = data.source(root, 2025)
    rec = data.read(folder / "receipt.json")
    cases = development.read(root)
    model = saturation.Moisture(saturation.load(root))
    rule = growth.candidates()["balance"]
    pressure = {km: data.load_physics(root, 2025, km) for km in KM}
    forecasts = set(pressure[3])
    if len(forecasts) != 1296 or any(
        not forecasts.issubset(p) for p in pressure.values()
    ):
        raise ValueError("Unpaired grid")
    single = {k: [] for k in KM}
    pair = {k: [] for k in KM}
    changes = []
    for name in sorted(rec["files"]):
        d = data.load(folder, name, rec)
        for i in range(0, len(d["lead"]), 3):
            keys = [
                (
                    str(d["name"][j]),
                    int(d["valid"][j] - d["lead"][j]),
                    int(d["lead"][j]),
                )
                for j in range(i, i + 3)
            ]
            keep = [k in forecasts for k in keys]
            if not any(keep):
                continue
            if not all(keep):
                raise ValueError("Partial sequence")
            batch = {k: v[i : i + 3] for k, v in d.items()}
            measured = [cases.get((s, t + h)) for s, t, h in keys]
            masks = []
            for km in KM:
                batch["physics"] = np.stack([pressure[km][k] for k in keys])
                if km == 15:
                    np.testing.assert_array_equal(
                        batch["physics"], d["physics"][i : i + 3]
                    )
                rows = []
                for j, e in enumerate(growth.weather(batch, model)):
                    row = {k: batch[k][j] for k in data.META}
                    row["maps"] = np.stack([e.original, rule.apply(e)])
                    row["primary"] = True
                    rows.append(row)
                    if measured[j] is not None:
                        single[km].append(scoring.single(row, measured[j]))
                masks.append(np.stack([x["maps"][1] >= 20 for x in rows]))
                for a, b in scoring.SPANS:
                    if measured[a] is not None and measured[b] is not None:
                        pair[km].append(
                            scoring.pair(rows[a], rows[b], measured[a], measured[b])
                        )
            common = np.stack(
                [
                    np.isfinite(v) if v is not None else np.zeros((128, 128), bool)
                    for v in measured
                ]
            )
            changes.append(
                [common.sum(), *[np.sum((q != masks[0]) & common) for q in masks]]
            )
            forecasts.difference_update(keys)
    if forecasts:
        raise ValueError("Missing comparison frames")
    report = {}
    out = data.records(root, 2025) / "effects"
    for km in KM:
        values = {**scoring.pack(single[km]), **scoring.pack(pair[km], "pair_")}
        np.savez_compressed(out / f"maps-{km}.npz", **values)
        report[km] = scoring.card(values, draws=8000)
        LOG.info(
            "%d km %d measured F13–35 %.7f F36–60 %.7f",
            km,
            len(single[km]),
            *[
                report[km][p]["thresholds"]["20"]["fss33"]["candidate"]
                for p in ("earlier", "late")
            ],
        )
    stats = np.sum(changes, axis=0)
    result = {
        "script": digest(Path(__file__)),
        "source": digest(folder / "receipt.json"),
        "rule": digest(Path(growth.__file__)),
        "pressure": {k: digest(root / f"resolution/2025/{k}/receipt.json") for k in KM},
        "reports": report,
        "measured": int(stats[0]),
        "changed_vs15": dict(zip(KM, stats[1:].tolist(), strict=True)),
    }
    LOG.info(
        "%.1fs %s %s",
        time.monotonic() - begin,
        result["changed_vs15"],
        freeze(out / "maps.json", result),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    cv2.setNumThreads(1)
    run(p.parse_args().root)
