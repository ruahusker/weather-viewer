"""Apply the locked liquid precipitation tests and compare complete periods.

Save the daily probability forecasts before reading their matching totals.
The fixed hourly forecast function uses only fields produced before the
verification hour. Missing rain reports are not assigned a dry label.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import rain_amount, rain_lock, rain_score
from scripts.fart_moisture import rain_dist_dev as daily
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.sequence_run import write

PIN = "c36cfa81de8be5d246327dce299dbb94e29ff752a850d0aeed500021b49ac336"
LOG = logging.getLogger(__name__)
TRIALS = {k: rain_amount.ALTERNATIVES[k] for k in rain_lock.TRIALS}


def hourly(base: Path) -> None:
    rain_lock.check(base, PIN)
    dest = base / "hourly-result.npz"
    x = rain_score.Scores(2026, TRIALS)
    source = rain_score.hourly(base, x)
    x.save(dest, {"lock": PIN, "raw": source, "code": sha(Path(__file__))})
    write(dest.with_suffix(".json"), rain_score.report(dest))
    LOG.info("Hourly cases %s, %s", source["total"], sha(dest))


def predict(base: Path, source: str) -> None:
    calibration = rain_lock.check(base, PIN)
    root = base / f"{source}-2026"
    path = root / "predictions.npz"
    if source not in rain_lock.SOURCES or path.exists():
        raise ValueError("Unexpected water source or existing test")
    rows = daily.summarize(base, 2026, source, TRIALS[rain_lock.CHOSEN])
    forecasts = daily.predictions(rows, {rain_lock.METHOD: calibration})
    dayfiles = {
        file.name: sha(file) for file in sorted((root / "weather").glob("*.npz"))
    }
    config = {
        "lock": PIN,
        "plan": sha(root / "selection.json"),
        "code": sha(Path(__file__)),
        "files": dayfiles,
    }
    archive(
        path,
        methods=list(forecasts),
        outputs=np.stack(list(forecasts.values())),
        info=json.dumps(config, sort_keys=True),
        **rows,
    )
    LOG.info("Packed %s forecasts for %s %s", len(rows["valid"]), source, sha(path))


def score(base: Path, source: str, receipt: str) -> None:
    calibration = rain_lock.check(base, PIN)
    root = base / f"{source}-2026"
    path = root / "predictions.npz"
    if source not in rain_lock.SOURCES or sha(path) != receipt:
        raise ValueError("Wrong water forecasts")
    with np.load(path, allow_pickle=False) as z:
        config = json.loads(str(z["info"]))
        if (
            config["lock"] != PIN
            or config["plan"] != sha(root / "selection.json")
            or config["code"] != sha(Path(__file__))
            or any(sha(root / "weather" / k) != v for k, v in config["files"].items())
        ):
            raise ValueError("Changed water forecasts")
        rows = daily.summarize(base, 2026, source, TRIALS[rain_lock.CHOSEN])
        for k, v in rows.items():
            np.testing.assert_array_equal(z[k], v)
        forecasts = daily.predictions(rows, {rain_lock.METHOD: calibration})
        if tuple(z["methods"]) != tuple(forecasts):
            raise ValueError("Changed methods")
        np.testing.assert_array_equal(z["outputs"], np.stack(list(forecasts.values())))
    truth = daily.reports(base, 2026, source, rows)
    results = daily.block_scores(rows, 2026, truth, forecasts)
    archive(root / "wet.npz", lock=PIN, receipt=receipt, **results)
    totals = rain_score.Scores(2026, TRIALS)
    raw = rain_score.daily(base, totals, source)
    dest = root / "amount.npz"
    totals.save(
        dest, {"raw": raw, "lock": PIN, "code": config["code"], "receipt": receipt}
    )
    write(dest.with_suffix(".json"), rain_score.report(dest))
    LOG.info(
        "Matched %d forecast totals, %s %s",
        np.isfinite(truth).sum(),
        sha(dest),
        sha(root / "wet.npz"),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("action", choices=("hourly", "predict", "score"))
    p.add_argument("--source", choices=rain_lock.SOURCES)
    p.add_argument("--receipt")
    args = p.parse_args()
    if args.action == "hourly":
        hourly(args.base)
    elif args.action == "predict":
        predict(args.base, args.source)
    else:
        score(args.base, args.source, args.receipt)
