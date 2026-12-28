"""Secondary recheck of the adjusted three-hour product on the same gauges."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import check_instruments as ci
from scripts.fart_windows import coherence as coh
from scripts.fart_windows import extract as ex
from scripts.fart_windows import fit, gauges, instruments, verify

LOG = logging.getLogger(__name__)
LOCK = "31e7cb5841926afbacba12d3684a7431a4d6e4ce70cfee6f910c91a4344969b9"
ASOS = "a709c212c5f18d0a6b95edbd71e164100ab16faa1a305a949d3331069d7e61f7"
CRN = "718d04beec3b5c5807d446fc8f0d4030ad73f75aa2a7eca47b00562f9553971b"


def predictions(home: Path) -> dict:
    receipt = f.check(home / "aligned/prediction.json", LOCK)
    path = home / "aligned/prediction.npz"
    if receipt["data"] != f.hash_file(path) or receipt["source"] != f.hash_file(
        Path(coh.__file__)
    ):
        raise ValueError("Changed window forecast")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def check_groups(target: np.ndarray, forecast: np.ndarray, six: np.ndarray) -> dict:
    """Diagnostic only. The two halves can both be wet during one moving system."""
    y = coh.matrix(target)
    ok = np.isfinite(y).all(2)
    when = (y[:, :, 0] + 2 * y[:, :, 1])[ok].astype(int)
    classes = coh.joint(forecast, six).swapaxes(-1, 2)[ok]
    labels = ["neither", "first_only", "second_only", "both"]
    return {
        k: {
            "cases": int(ok.sum()),
            "observed": int(np.sum(when == i)),
            "expected": float(classes[:, i].sum()),
            "issued_zero_but_observed": int(
                np.sum((when == i) & (classes[:, i] < 1.0e-10))
            ),
        }
        for i, k in enumerate(labels)
    }


def results(
    y: np.ndarray,
    start: np.ndarray,
    oldd: np.ndarray,
    new: np.ndarray,
    six: np.ndarray,
    loc: np.ndarray,
    reference: dict,
) -> dict:
    boot = verify.draws(len(y))
    target = fit.evaluate_target(y, start, 3)
    previous = np.concatenate((start[:, None], y[:, 11:-1:12]), axis=1)
    data = {}
    for a, b in fit.BANDS:
        tag = fit.key(a, b)
        ix = np.s_[:, a // 3 : b // 3]
        raw = oldd[ix]
        fresh = new[ix]
        v = target[ix]
        forecasts = {"forecast": fresh, "old": raw, "climate": loc[ix]}
        prob = verify.probability(v, forecasts, boot)
        baseline = reference[tag]
        if (
            prob["n"] != baseline["n"]
            or prob["wet"] != baseline["wet"]
            or not np.isclose(
                prob["arms"]["old"]["brier"],
                baseline["arms"]["forecast"]["brier"],
                atol=1.0e-13,
                rtol=0,
            )
        ):
            raise ValueError("Lost the original forecast comparison")
        time = verify.timing(
            v, dict(forecasts, max=raw), previous[:, a // 12 : b // 12], boot
        )
        # Secondary timing code uses the supplied additional arm. Give it its real name.
        for part in time["top_slot"].values():
            part["top"]["old"] = part["top"].pop("max")
        time["timing"]["old"] = time["timing"].pop("max")
        for k in ("any", "dry_at_start"):
            sub = time["groups"][k]["correct"]
            sub["old"] = sub.pop("max")
        sub = time["groups"]["loss"]
        sub["old"] = sub.pop("max")
        data[tag] = {
            "scores": prob,
            "order": time,
            "states": check_groups(v, fresh, six[:, a // 6 : b // 6]),
        }
    return data


def run(root: Path) -> str:
    w = ex.home(root)
    records = predictions(w)
    dates = records["dates"]
    one = f.check(w / "report.json", ASOS)
    two = f.check(w / "independent/report.json", CRN)
    fc = gauges.forecasts(root, 2026)
    if (
        not np.array_equal(fc["issues"], dates)
        or f.hash_file(Path(verify.__file__)) != one["code"]
        or two["metric"] != one["code"]
    ):
        raise ValueError("Reference time or metric")
    target = fit.verified(root, 2026, verify.LABELS, fc)
    table = fit.history(root, fc)[gauges.WIDTHS.index(3)]
    normal = table[gauges.buckets(fit.closes(dates, 3))]
    original = f.check(w / "issued.json", verify.ISSUE)
    if f.hash_file(w / "issued.npz") != original["forecast"]:
        raise ValueError("Different ASOS grid")
    with np.load(w / "issued.npz", allow_pickle=False) as z:
        before = z["w3_forecast"]
    asos = results(
        target,
        gauges.wet(fc["launch"]),
        before,
        records["asos"],
        records["asos6"],
        normal,
        one["probability"]["3"],
    )
    reference = f.check(w / "independent/forecast.json", coh.REFERENCE)
    roster = instruments.inventory()
    if reference["instruments"] != roster or reference["data"] != f.hash_file(
        w / "independent/forecast.npz"
    ):
        raise ValueError("Changed reference gauges")
    truth, sig = ci.measured(roster, dates)
    if sig != two["sources"]:
        raise ValueError("Different external archive")
    with np.load(w / "independent/forecast.npz", allow_pickle=False) as z:
        before = z["chance"]
    ids = np.array(two["proxy_ids"])
    index = np.searchsorted(fc["ids"], ids)
    if not np.array_equal(fc["ids"][index], ids):
        raise ValueError("Different climate sites")
    crn = results(
        truth[:, 1:],
        truth[:, 0],
        before,
        records["crn"],
        records["crn6"],
        normal[:, :, index],
        two["windows"],
    )
    return f.record(
        w / "aligned/checked.json",
        {
            "input": LOCK,
            "original": [ASOS, CRN],
            "asos": asos,
            "crn": crn,
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Aligned check %s", run(**vars(p.parse_args())))
