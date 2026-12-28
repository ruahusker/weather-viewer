"""Paired verification of a fixed, observation-only wet-spell forecast."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import coherence as coh
from scripts.fart_windows import duration as dur
from scripts.fart_windows import fit, verify
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import new_observations as obs
from scripts.fart_windows import replay_metrics as rm

LOG = logging.getLogger(__name__)
PIN = "5dd91cb3b9c65dc5d1ecc244f33ac0e4f08cb14d46a6492f722325318642f4cc"
NET = verify.reduce_by_issue


def issued(root: Path) -> tuple:
    folder = dur.replay.location(root)
    signed = f.check(folder / "issued.json", PIN)
    fit0 = f.check(folder / "coefficients.json", signed["fit"])
    m, z = dur.weather(root, signed["forecast"])
    if (
        signed["data"] != f.hash_file(folder / "issued.npz")
        or signed["coherence"] != f.hash_file(Path(coh.__file__))
        or signed["source"] != f.hash_file(Path(dur.__file__))
        or fit0["source"] != signed["source"]
        or fit0["measurements"] != fit.EARLY
        or signed["old"] != verify.ISSUE
        or fit0["inputs"] != dur.cooling.TRAIN
    ):
        raise ValueError("Changed model source")
    rule = f.check(nd.ex.home(root) / "issued.json", verify.ISSUE)
    with np.load(folder / "issued.npz", allow_pickle=False) as a:
        p = dict(a)
    np.testing.assert_array_equal(z["issues"], p["dates"])
    old, six = dur.classic(z["fields"], rule["weights"]["3"])
    new, _ = dur.generate(z["fields"], six, np.asarray(fit0["weights"]))
    diff = {}
    for name, v in (("previous", old), ("total", six), ("new", new)):
        diff[name] = float(np.abs(p[name] - v).max())
        np.testing.assert_allclose(v, p[name], atol=1.0e-11, rtol=0)
    return m, z, p, diff


def loss_ratio(
    old: np.ndarray, new: np.ndarray, n: np.ndarray, boot: np.ndarray
) -> dict:
    if new.shape != n.shape or old.shape != n.shape or not np.isfinite(old + new).all():
        raise ValueError("Improper paired sample")
    return {
        "old": verify.divide(old.sum(), n.sum()),
        "new": verify.divide(new.sum(), n.sum()),
        "difference": verify.interval(new - old, n, boot),
        "skill": verify.interval(old - new, old, boot),
        "won": int((new < old).sum()),
        "lost": int((new > old).sum()),
    }


def check(
    y: np.ndarray, old: np.ndarray, new: np.ndarray, total: np.ndarray, boot: np.ndarray
) -> dict:
    state = dur.state(y)
    ypair = coh.matrix(y)
    complete = np.isfinite(state)
    n = NET(complete)
    yes = complete & (state > 0)
    solo = (state == 1) | (state == 2)
    actual = (state[:, :, None] == np.arange(4)[None, None, :, None]).astype("d")
    fields = {}
    losses = {}
    for k, p in (("old", old), ("new", new)):
        joint = coh.joint(p, total)
        pair = coh.matrix(p)
        on = complete[:, :, None]
        both = joint[:, :, 3]
        first_diff = pair[:, :, 0] - pair[:, :, 1]
        credit = (
            (first_diff > 0) * (state == 1)
            + (first_diff < 0) * (state == 2)
            + 0.5 * (first_diff == 0) * solo
        )
        called = (pair >= 0.50) & on
        wet = (ypair == 1) & on
        false = int((called & ~wet).sum())
        win = NET(credit)
        fields[k] = {
            "predicted_wet_halves": float(np.where(on, pair, 0).sum()),
            "predicted_both": float(both[complete].sum()),
            "wins_on_single": verify.interval(win, NET(solo), boot),
            "hits": int((wet & called).sum()),
            "misses": int((wet & ~called).sum()),
            "false": false,
            "false_share": verify.divide(false, int(called.sum())),
            "zeros_when_both": int(((both < 1.0e-10) & (state == 3)).sum()),
        }
        losses[k] = {
            "halves": NET(np.where(on, np.square(pair - ypair), 0)) / 2,
            "joint": NET(np.where(on, np.square(joint - actual), 0)),
            "both": NET(np.where(complete, np.square(both - (state == 3)), 0)),
            "position": win,
        }
    scores = {
        key: loss_ratio(losses["old"][key], losses["new"][key], n, boot)
        for key in ("halves", "joint", "both")
    }
    yes_count = NET(state == 3)
    return {
        "complete": int(n.sum()),
        "wet": int(yes.sum()),
        "both": int(yes_count.sum()),
        "one": int(solo.sum()),
        "wet_halves": int(yes.sum() + yes_count.sum()),
        "fields": fields,
        "scores": scores,
        "position_change": verify.interval(
            losses["new"]["position"] - losses["old"]["position"], NET(solo), boot
        ),
        "launches": {
            "counts": n.astype(int).tolist(),
            "losses": {
                name: {measure: value.tolist() for measure, value in z.items()}
                for name, z in losses.items()
            },
        },
    }


def run(root: Path) -> str:
    m, z, p, err = issued(root)
    _, asos, sources = obs.surface(root, z)
    _, crn = obs.reference(root, m["external"], z["issues"])
    boot = rm.blocks(z["issues"])
    if any(x < 85 for x in np.diff(z["issues"])):
        raise ValueError("Nonindependent windows")
    report = {}
    for k, v in (("asos", asos), ("crn", crn)):
        sites = rm.NETWORKS[k]
        y = fit.evaluate_target(v[:, 1:], v[:, 0], 3)
        tab = {}
        for a, b in fit.BANDS:
            ix = np.s_[:, a // 3 : b // 3, sites]
            tab[fit.key(a, b)] = check(
                y[:, a // 3 : b // 3],
                p["previous"][ix],
                p["new"][ix],
                p["total"][:, a // 6 : b // 6, sites],
                boot,
            )
        report[k] = tab
    return f.record(
        dur.replay.location(root) / "scores.json",
        {
            "issued": PIN,
            "network": report,
            "reproduction": err,
            "source": f.hash_file(Path(__file__)),
            "observations": sources,
            "other_sensors": obs.consistency_check.CRN,
            "reader": f.hash_file(Path(obs.__file__)),
            "resamples": verify.N,
            "seed": verify.SEED,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Duration scores %s", run(parser.parse_args().root))
