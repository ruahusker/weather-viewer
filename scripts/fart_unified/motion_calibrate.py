"""Calibrate 1/2 hour survival on only the old calendar, then audit 2025.

Recheck all probability bytes against the frozen M1 path forecasts.
The temperature fit is deliberately separate from issuance. No observation
or measured mask is passed to the inference interface.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.special import expit, logit

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import motion_score as score
from scripts.fart_unified import region_fit

LOG = logging.getLogger(__name__)
DELAYS = (1, 2)
ARMS = ("still", "wind", "reverse")
CALIBRATION = "survival-temperature.json"


def odds(p: np.ndarray) -> np.ndarray:
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Probability outside [0,1]")
    return logit(p.astype("d").clip(1e-5, 1 - 1e-5))


def adjust(x: np.ndarray, pair: list) -> np.ndarray:
    scale, bias = pair
    if not (0.25 <= scale <= 3 and -3 <= bias <= 3):
        raise ValueError("Unregistered scaling")
    return expit(scale * odds(x) + bias).astype("f")


def plan(models: str, check: str) -> dict:
    return {
        "code": digest(Path(__file__)),
        "models": models,
        "check": check,
        "scoring": digest(Path(score.__file__)),
        "temperature": digest(Path(region_fit.__file__)),
        "delays": list(DELAYS),
        "arms": list(ARMS),
    }


def read(root: Path, models: str, check: str, sig: str) -> dict:
    values = archive.read(score.fit.folder(root) / CALIBRATION, sig)
    info = archive.read(score.fit.folder(root) / "check-report.json", check)
    if (
        values["method"] != plan(models, check)
        or info["models"] != models
        or info["group"] != "check"
    ):
        raise ValueError("Unregistered temperature method")
    out = {}
    for k in ARMS:
        # Apply the forward fit unchanged to the reverse control.
        out[k] = []
        for d in DELAYS:
            cfg = values["parameters"]["wind" if k == "reverse" else k][str(d)]
            if info["all"]["hit" + str(d)]["n"] != cfg["count"]:
                raise ValueError("Wrong matched-hit population")
            adjust(np.array([0.5]), cfg["coefficients"])
            out[k].append(cfg["coefficients"])
    return out


def evidence(root: Path, group: str, models: str, check: str, pin: str) -> tuple:
    home = score.fit.folder(root)
    if group not in score.GROUPS or (group == "check") != (check == pin):
        raise ValueError("Unregistered calendar")
    note = archive.read(home / (group + "-report.json"), pin)
    report = archive.read(home / (group + "-forecast.json"), note["issue"])
    if (
        note["group"] != group
        or report["group"] != group
        or note["models"] != models
        or report["models"] != models
        or report["code"] != digest(Path(score.__file__))
        or report["check"] != (None if group == "check" else check)
        or report["methods"] != list(score.METHODS)
    ):
        raise ValueError("Unmatched forecasts")
    nets, train = score.networks(root, models)
    selected = {}
    if group == "check":
        if train != report["inputs"]:
            raise ValueError("Wrong calibration origin")
        (t, h, _s, x, v, m, ids), y = score.check_data(root, train)
    else:
        t, h, _s, x, v, m, ids = score.motion_bundle.data(root, group, report["inputs"])
        input_ref = score.motion_bundle.PINS[group][0]
        raw = score.detail_bundle.read(root, group, input_ref, True)
        truth = score.detail_bundle.read(root, group, input_ref, False)
        score.detail_bundle.validate({**raw, **truth}, True)
        y = truth["radar"][ids]
        if group == "triplets":
            selected["separated"] = truth["far"][ids]
    selected["all"] = np.ones(len(t), bool)
    year = (t + h).astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    if (
        (h < 36).any()
        or (h > 60).any()
        or (group == "check" and (year != 2024).any())
        or (group != "check" and (year != 2025).any())
    ):
        raise ValueError("Invalid labels for calendar")
    out = {lag: [] for lag in DELAYS}
    a = score.fields.pack(x, v, m)
    rev = score.fields.pack(x, v, m, True)
    when = score.detail_model.clock(t, h)
    hashes = []
    for start in range(0, len(x), score.BATCH):
        block = slice(start, start + score.BATCH)
        z = score.forecast(nets, x[block], a[block], rev[block], when[block])
        hashes.append(hashlib.sha256(z.tobytes()).hexdigest())
        for i, r in enumerate(z, start):
            masks = score.subsets(x[i], y[i])
            for lag in DELAYS:
                ok = masks[1 + lag]
                out[lag].append(
                    (np.repeat(i, int(ok.sum())), y[i, 2, ok] == 2, r[:, lag][:, ok])
                )
    if hashes != report["hashes"]:
        raise ValueError("Motion probabilities changed")
    for lag, values in out.items():
        i, wet, p = zip(*values, strict=True)
        out[lag] = (np.concatenate(i), np.concatenate(wet), np.concatenate(p, axis=1))
        for label, pick in selected.items():
            idx, yes, _ = out[lag]
            info = note[label]["hit" + str(lag)]
            if (
                int(pick[idx].sum()) != info["n"]
                or int(yes[pick[idx]].sum()) != info["wet"]
            ):
                raise ValueError("Inconsistent matched forecast cells")
    return out, selected


def run(root: Path, models: str, check: str, audit: list | None) -> str:
    home = score.fit.folder(root)
    method = plan(models, check)
    if not audit:
        data, _ = evidence(root, "check", models, check, check)
        params = {}
        for k in ("still", "wind"):
            params[k] = {}
            for d, (idx, y, p) in data.items():
                x = odds(p[score.METHODS.index(k)])
                cfg = region_fit.scaling(x, np.ones_like(x), y.astype("d"))
                params[k][str(d)] = {**cfg, "scenes": len(np.unique(idx))}
                LOG.info("%s %d hours %s", k, d, cfg)
        return freeze(home / CALIBRATION, {"method": method, "parameters": params})
    sig, g, pin = audit
    if g not in score.motion_bundle.PINS:
        raise ValueError("Use a 2025 development group")
    settings = read(root, models, check, sig)
    data, selected = evidence(root, g, models, check, pin)
    result = {}
    for scope, ok in selected.items():
        result[scope] = {}
        for d, (idx, y, p) in data.items():
            valid = ok[idx]
            obs = y[valid].astype("d")
            review = {"n": len(obs), "truth": float(obs.mean())}
            for k in ARMS:
                before = p[score.METHODS.index(k), valid]
                after = adjust(before, settings[k][d - 1])
                review[k] = [
                    [float(j.mean()), float(np.mean((j - obs) ** 2))]
                    for j in (before, after)
                ]
            result[scope][str(d)] = review
            LOG.info("%s %s %s wind %s", g, scope, d, review["wind"])
    return freeze(
        home / f"scaling-{g}.json",
        {
            "method": method,
            "calibration": sig,
            "group": g,
            "reference": pin,
            "checks": result,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("models")
    ap.add_argument("check")
    ap.add_argument("--audit", nargs=3)
    args = ap.parse_args()
    LOG.info(
        "Calibration receipt %s", run(args.root, args.models, args.check, args.audit)
    )
