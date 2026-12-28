"""Repeat wet-window and timing scores for additional FART launches."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import check_instruments as ci
from scripts.fart_windows import coherence, fit, verify
from scripts.fart_windows import consistency_check as cc
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import replay_metrics as rm

LOG = logging.getLogger(__name__)


def verify_pair(
    y: np.ndarray,
    start: np.ndarray,
    prob: np.ndarray,
    whole: np.ndarray,
    weights: dict,
    times: np.ndarray,
    history: np.ndarray,
    boot: np.ndarray,
) -> dict:
    fc = {"issues": times, "launch": start, "prob": prob, "six": whole}
    three = fit.make(fc, 3, weights, history)
    six = fit.make(fc, 6, weights, history)
    adjusted, total, stats = coherence.project(prob, three["forecast"], six["forecast"])
    six["forecast"] = total
    three["raw"] = three["forecast"]
    three["forecast"] = adjusted
    prior = np.concatenate([start[:, None], y[:, 11:-1:12]], axis=1)
    results = {}
    for w, table in ((3, three), (6, six)):
        target = fit.evaluate_target(y, start, w)
        all_bands = {}
        for a, b in fit.BANDS:
            window = np.s_[:, a // w : b // w]
            v = target[window]
            forecasts = {k: r[window] for k, r in table.items()}
            counts = verify.probability(v, forecasts, boot)
            hours = {}
            if w == 3:
                timing = verify.timing(v, forecasts, prior[:, a // 12 : b // 12], boot)
                timing.pop("groups")
                hours["order"] = timing
                hours["states"] = cc.check_groups(
                    v, forecasts["forecast"], total[:, a // 6 : b // 6]
                )
            hours["scores"] = counts
            all_bands[fit.key(a, b)] = hours
        results[str(w)] = all_bands
    return {
        "active": int(np.isfinite(y).any((0, 1)).sum()),
        "correction": stats,
        "windows": results,
    }


def run(root: Path) -> str:
    m, z, truth, boot = rm.values(root)
    original = f.check(nd.ex.home(root) / "issued.json", verify.ISSUE)
    rates = fit.history(root, z)
    reference = f.check(nd.ex.home(root) / "independent/report.json", cc.CRN)
    idx = np.searchsorted(z["ids"], np.asarray(reference["proxy_ids"]))
    if (
        not np.array_equal(z["ids"][idx], reference["proxy_ids"])
        or m["external"] != ci.instruments.inventory()
    ):
        raise ValueError("Incorrect proxy locations")
    report = {}
    for name, index in rm.NETWORKS.items():
        logs = truth["wet"][:, :, index]
        fields = z["fields"][:, :, :, index]
        climate = rates if name == "asos" else rates[..., idx]
        report[name] = verify_pair(
            logs[:, 1:],
            logs[:, 0],
            fields[:, 5],
            nd.six(fields),
            original["weights"],
            z["issues"],
            climate,
            boot,
        )
        LOG.info("Checked %s", name)
    return rm.receipt(root, "rain", report, Path(__file__))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Rain score %s", run(parser.parse_args().root))
