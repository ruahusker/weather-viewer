"""Paired replay of choosing the driest displayed slot using rain gauges only."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import consistency_check as cc
from scripts.fart_windows import duration_check as dc
from scripts.fart_windows import duration_rank as dr
from scripts.fart_windows import extra_audit as audit
from scripts.fart_windows import fit, gauges, instruments, preview, verify
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import new_observations as obs
from scripts.fart_windows import replay_metrics as rm

LOG = logging.getLogger(__name__)


def exposure(wet: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Chance the chosen slot was wet when choosing uniformly among all minima."""
    if (
        score.ndim < 2
        or score.shape[-1] != 4
        or wet.shape != score.shape
        or not np.isin(wet, [0, 1]).all()
        or not np.isfinite(score).all()
        or (score < 0).any()
        or (score > 1).any()
    ):
        raise ValueError("Expected four binary outcomes and four risks")
    chosen = score == score.min(-1, keepdims=True)
    return (chosen * wet).sum(-1, dtype="d") / chosen.sum(-1)


def compare(y: np.ndarray, risks: dict, boot: np.ndarray) -> dict:
    """Work in full 12-hour blocks and keep missing gauges out of all scores."""
    if (
        np.isinf(y).any()
        or not np.isin(y[np.isfinite(y)], [0, 1]).all()
        or any(x.shape != y.shape for x in risks.values())
    ):
        raise ValueError("Unpaired slots")
    obs4 = verify.slots(y)
    ok = np.isfinite(obs4).all(-1)
    wet = np.where(ok[..., None], obs4, 0)
    p = verify.slots(risks["display"])
    spread = np.rint(np.ptp(p, axis=-1) * 100)
    scores = {name: exposure(wet, verify.slots(v)) for name, v in risks.items()}
    scores["random"] = wet.mean(-1, dtype="d")
    scores["earliest"] = wet[..., 0]
    scores["unavoidable"] = wet.min(-1)
    result = {}
    for key, use in (("all", ok), ("spread20", ok & (spread >= 20))):
        count = verify.reduce_by_issue(use)
        calls = {k: verify.reduce_by_issue(v * use) for k, v in scores.items()}
        forecast = verify.reduce_by_issue(p.min(-1) * use)
        result[key] = {
            "blocks": int(count.sum()),
            "mixed": int(((wet.min(-1) != wet.max(-1)) & use).sum()),
            "ties": int((((p == p.min(-1, keepdims=True)).sum(-1) > 1) & use).sum()),
            "stated": verify.interval(forecast, count, boot),
            "risk": {
                k: verify.interval(value, count, boot) for k, value in calls.items()
            },
            "avoided": {
                k: verify.interval(value - calls["display"], count, boot)
                for k, value in calls.items()
                if k not in ("display", "unavoidable")
            },
            "understatement": verify.interval(calls["display"] - forecast, count, boot),
            "launch_counts": count.astype(int).tolist(),
            "launch_wet": {k: v.tolist() for k, v in calls.items()},
        }
    return result


def evaluate(
    root: Path, m: dict, z: dict, readings: dict, three: np.ndarray, six: np.ndarray
) -> dict:
    ref = f.check(nd.ex.home(root) / "independent/report.json", cc.CRN)
    rates = fit.history(root, z)
    proxy = np.searchsorted(z["ids"], ref["proxy_ids"])
    if (
        not np.array_equal(z["ids"][proxy], ref["proxy_ids"])
        or m["external"] != instruments.inventory()
    ):
        raise ValueError("Unmatched station climate")
    past = np.concatenate([rates, rates[..., proxy]], axis=-1)
    times = fit.closes(z["issues"], 3)
    climate = past[gauges.WIDTHS.index(3)][gauges.buckets(times)]
    displayed, whole = preview.percent(three, six)
    raw = fit.endpoints(z["fields"][:, 5], 3)[0]
    risks = {
        "display": displayed / 100,
        "whole": np.repeat(whole / 100, 2, axis=1),
        "climate": climate,
        "peak": raw,
        "exact": three,
    }
    boot = rm.blocks(z["issues"])
    report = {}
    for name, sites in rm.NETWORKS.items():
        v = readings[name]
        y = fit.evaluate_target(v[:, 1:], v[:, 0], 3)
        bands = {}
        for a, b in fit.PARTS:
            ix = np.s_[:, a // 3 : b // 3]
            bands[fit.key(a, b)] = compare(
                y[ix], {k: x[ix][:, :, sites] for k, x in risks.items()}, boot
            )
        report[name] = bands
        LOG.info("Scored %d launches at %s", len(v), name)
    return {
        "issues": z["issues"].tolist(),
        "days": len(np.unique(z["issues"] // 24)),
        "networks": report,
    }


def replay(root: Path) -> dict:
    m, z, readings, _ = rm.values(root)
    r = f.check(nd.folder(root, "separate") / "rain.json", audit.RAINFALL)
    if r["observations"] != rm.LABELS:
        raise ValueError("Original rain sample changed")
    v = {k: readings["wet"][:, :, i] for k, i in rm.NETWORKS.items()}
    x = z["fields"]
    a, s = audit.issuance(root, x[:, 5], x[:, 6])
    for k, i in rm.NETWORKS.items():
        for w, prob in ((3, a), (6, s)):
            audit.check_rain(prob[:, :, i], v[k], r["networks"][k]["windows"], w)
    return evaluate(root, m, z, v, a, s)


def additional(root: Path) -> dict:
    prior = f.check(dc.dur.replay.location(root) / "scores.json", dr.INITIAL)
    m, z, p, _ = dc.issued(root)
    _, asos, pin = obs.surface(root, z)
    _, crn = obs.reference(root, m["external"], z["issues"])
    if (
        prior["observations"] != pin
        or prior["issued"] != dc.PIN
        or prior["reader"] != f.hash_file(Path(obs.__file__))
        or prior["other_sensors"] != cc.CRN
    ):
        raise ValueError("Second comparison changed")
    return evaluate(root, m, z, {"asos": asos, "crn": crn}, p["previous"], p["total"])


def run(root: Path) -> str:
    first = replay(root)
    second = additional(root)
    if any(abs(a - b) <= 60 for a in first["issues"] for b in second["issues"]):
        raise ValueError("Shared validation windows")
    return f.record(
        nd.ex.home(root) / "choices.json",
        {
            "replay": first,
            "separate": second,
            "checks": [audit.RAINFALL, dr.INITIAL],
            "climate": fit.CLIMATE,
            "seed": verify.SEED,
            "resamples": verify.N,
            "sources": {
                mod: f.hash_file(Path(path))
                for mod, path in [
                    ("choice", __file__),
                    ("preview", preview.__file__),
                    ("recount", audit.__file__),
                    ("scoring", verify.__file__),
                    ("sampling", rm.__file__),
                ]
            },
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Choice assessment %s", run(parser.parse_args().root))
