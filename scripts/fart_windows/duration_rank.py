"""Post-score check at equal numbers of wet station calls for each launch and lead."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import duration_check as dc
from scripts.fart_windows import fit, verify
from scripts.fart_windows import new_observations as obs
from scripts.fart_windows import replay_metrics as rm

LOG = logging.getLogger(__name__)
INITIAL = "20fdbc87a74667965eda40eceaa14e03aed5ec8b9309d42082586b2dee24116d"


def best(values: np.ndarray, target: np.ndarray, count: int) -> float:
    if (
        values.ndim != 1
        or values.shape != target.shape
        or not np.isfinite(values).all()
        or not np.isin(target, [0, 1]).all()
        or not 0 <= count <= len(target)
    ):
        raise ValueError("Need measured paired station calls")
    if count == 0:
        return 0.0
    boundary = np.partition(values, -count)[-count]
    high = values > boundary
    equal = values == boundary
    return float(target[high].sum() + (count - high.sum()) * target[equal].mean())


def matched(
    old: np.ndarray, new: np.ndarray, y: np.ndarray, threshold: float, boot: np.ndarray
) -> dict:
    if (
        old.shape != new.shape
        or old.shape != y.shape
        or not np.isfinite(old + new).all()
        or y.ndim != 3
        or y.shape[1] % 2
    ):
        raise ValueError("Inconsistent windows")
    valid = np.isfinite(y)
    ok = valid & valid[:, np.arange(y.shape[1]) ^ 1]
    n = np.zeros((len(y), 5))
    for i, j in np.ndindex(y.shape[:2]):
        mask = ok[i, j]
        target = y[i, j, mask].astype("d")
        previous = old[i, j, mask]
        proposed = new[i, j, mask]
        selected = previous >= threshold
        count = int(selected.sum())
        before = target[selected].sum()
        if not np.isclose(best(previous, target, count), before):
            raise ValueError("Did not recover the prior selection")
        after = best(proposed, target, count)
        n[i] += [len(target), target.sum(), count, before, after]
    valid, event, total, hits, paired = n.T
    return {
        "n": int(valid.sum()),
        "wet": int(event.sum()),
        "calls": int(total.sum()),
        "previous_hits": int(hits.sum()),
        "equal_calls_hits": float(paired.sum()),
        "change_in_detection": verify.interval(paired - hits, event, boot),
        "change_in_false_share": verify.interval(hits - paired, total, boot),
        "gain_issues": int((paired > hits).sum()),
        "loss_issues": int((paired < hits).sum()),
    }


def run(root: Path) -> str:
    base = dc.dur.replay.location(root)
    prior = f.check(base / "scores.json", INITIAL)
    if (
        prior["issued"] != dc.PIN
        or prior["source"] != f.hash_file(Path(dc.__file__))
        or prior["reader"] != f.hash_file(Path(obs.__file__))
    ):
        raise ValueError("Changed original scorer")
    m, z, p, _ = dc.issued(root)
    _, asos, sig = obs.surface(root, z)
    if prior["observations"] != sig:
        raise ValueError("Changed ASOS archive")
    _, crn = obs.reference(root, m["external"], z["issues"])
    boot = rm.blocks(z["issues"])
    data = {}
    for k, x in (("asos", asos), ("crn", crn)):
        y = fit.evaluate_target(x[:, 1:], x[:, 0], 3)
        by_band = {}
        for a, b in fit.BANDS:
            sl = np.s_[:, a // 3 : b // 3, rm.NETWORKS[k]]
            source = prior["network"][k][fit.key(a, b)]
            table = {
                str(h): matched(
                    p["previous"][sl],
                    p["new"][sl],
                    y[:, a // 3 : b // 3],
                    h / 100,
                    boot,
                )
                for h in (50, 20)
            }
            prev = source["fields"]["old"]
            q = table["50"]
            if (
                q["n"] != 2 * source["complete"]
                or q["wet"] != source["wet_halves"]
                or q["calls"] != prev["hits"] + prev["false"]
                or q["previous_hits"] != prev["hits"]
            ):
                raise ValueError("Mismatch on paired population")
            by_band[fit.key(a, b)] = table
        data[k] = by_band
    return f.record(
        base / "rank.json",
        {"initial": INITIAL, "source": f.hash_file(Path(__file__)), "networks": data},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Ranking %s", run(p.parse_args().root))
