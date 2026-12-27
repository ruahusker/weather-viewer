"""Lock eleven prospective forecasts and check the same 12 UTC balloon flight.

This is one deployment check on future primary observations. Keep repeated
forecasts for a particular station together and report their dependence.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains.products import rh
from scripts.fart_moisture import humidity_curve as curve
from scripts.fart_moisture import humidity_pilot as pilot
from scripts.fart_moisture import orbit_pairs
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
STAMPS = tuple(f"20261227{i:02d}" for i in range(11))
STUDY = "99b20880b84227e00ab7655ae62f7b298f616a2fe21b5bd2a181b2e7494127c9"
FOLDER = Path("data/plains/conus/live/balloons")
TARGET = FOLDER / "2026122712.npy"
ORDER = ["published", "blind", "microwave"]
# One flight is a check for operational harm, never a new independent
# season. Keep the historical validation as the primary source of evidence.
GUARD = {
    "measured_stations": 35,
    "changed_stations": 20,
    "max_RH_loss_pp": 0.5,
    "max_dew_loss_C": 0.20,
}


def dossier(root: Path, stamp: str) -> dict:
    if stamp not in STAMPS:
        raise ValueError("Unscheduled issue")
    live = root / "humidity/live"
    station = live / "projected" / (stamp + ".npz")
    envelope = live / "curve" / station.name
    raw = live / station.name
    with (
        np.load(raw, allow_pickle=False) as a,
        np.load(station, allow_pickle=False) as b,
        np.load(envelope, allow_pickle=False) as c,
    ):
        stored = datetime.fromisoformat(str(b["generated"]))
        lead = pilot.verify_clock(stamp, stored)
        if (
            str(a["selection"]) != STUDY
            or str(a["code"]) != sha(Path(pilot.live.__file__))
            or str(b["code"]) != sha(Path(pilot.__file__))
            or str(c["code"]) != sha(Path(curve.__file__))
            or str(b["source"]) != sha(raw)
            or str(c["source"]) != sha(station)
            or any(str(z["stamp"]) != stamp or int(z["lead"]) != lead for z in (b, c))
            or json.loads(str(b["sites"])) != pilot.live.sites()
            or datetime.fromisoformat(str(a["generated"])) > stored
            or a["issue"] + lead != pilot.hour(pilot.FLIGHT)
        ):
            raise ValueError("Different issue or trial")
        init = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
        for entries in json.loads(str(a["receipt"])).values():
            for g in entries:
                if datetime.fromisoformat(g["local_receipt"]) > init:
                    raise ValueError("Late observation")
        for k in ("dew", "humidity", "eligible"):
            if (
                not np.array_equal(b[k][lead], c[k][lead])
                or not np.isfinite(c[k]).all()
            ):
                raise ValueError("Changed verifying forecasts")
        return {
            "stamp": stamp,
            "lead": lead,
            "created": stored.isoformat(),
            "raw": sha(raw),
            "projected": sha(station),
            "curve": sha(envelope),
            "anchors": int((a["met"][lead - 1, :, 0] > 0).sum()),
        }


def lock(root: Path) -> dict:
    records = [dossier(root, stamp) for stamp in STAMPS]
    now = datetime.now(UTC)
    if (
        now >= pilot.CUTOFF
        or TARGET.exists()
        or any(datetime.fromisoformat(m["created"]) > now for m in records)
    ):
        raise ValueError("Past verification cutoff")
    return {
        "created": now.isoformat(),
        "flight": pilot.FLIGHT.isoformat(),
        "records": records,
        "code": sha(Path(__file__)),
        "checks": GUARD,
        "order": ORDER,
        "study": STUDY,
        "aggregation": "Average absolute errors across eligible launches per station, then equally across stations. This is one flight.",
    }


def score(y: np.ndarray, f: np.ndarray, valid: np.ndarray) -> dict:
    if (
        f.shape != (*valid.shape, 3)
        or y.shape != (valid.shape[1],)
        or not np.isfinite(f[valid]).all()
        or not np.isfinite(y[valid.any(0)]).all()
    ):
        raise ValueError("Incorrect eligible verification points")
    used = valid.any(0)
    err = np.where(valid[..., None], f.astype(float) - y[None, :, None], 0.0)
    diff = np.abs(err)
    mean = (diff.sum(0) / valid.sum(0)[:, None].clip(1))[used]
    if not len(mean):
        return {"n": 0, "sites": 0}
    mae = mean.mean(0)
    return {
        "n": int(valid.sum()),
        "sites": int(used.sum()),
        "mae": mae.tolist(),
        "gain": (mae[:2] - mae[-1]).tolist(),
        "bias": (err.sum(0)[used] / valid.sum(0)[used, None]).mean(0).tolist(),
        "better": (mean[:, :2] > mean[:, 2:]).sum(0).tolist(),
        "worse": (mean[:, :2] < mean[:, 2:]).sum(0).tolist(),
    }


def evaluate(y: np.ndarray, positions: dict, pred: dict) -> dict:
    if y.shape != (88, 8, 5) or np.isinf(y).any():
        raise ValueError("Missing or inconsistent observation layout")
    ids = np.asarray(positions["ids"])
    elevation = np.asarray(positions["coordinates"])[:, 2]
    k = pilot.LEVEL
    t, d = y[ids, k, :2].T
    eligible = orbit_pairs.measured(y, elevation, k)[ids][None, :] & pred["eligible"]
    change = pred["dew"][..., 2] != pred["dew"][..., 0]
    masks = {
        "all": eligible,
        "changed": eligible & change,
        "direct": eligible & pred["use"],
        "neighbor": eligible & change & ~pred["use"],
    }
    results = {}
    for field, target in (("humidity", rh(t, d)), ("dew", d)):
        x = pred[field]
        report = {name: score(target, x, mask) for name, mask in masks.items()}
        report["runs"] = {
            s: score(target, x[i : i + 1], eligible[i : i + 1])
            for i, s in enumerate(STAMPS)
        }
        results[field] = report
    h, dew = results["humidity"]["all"], results["dew"]["all"]
    results["measured"] = int(eligible.any(0).sum())
    results["changed"] = int(np.count_nonzero((eligible & change).any(0)))
    results["passed"] = bool(
        results["measured"] >= GUARD["measured_stations"]
        and results["changed"] >= GUARD["changed_stations"]
        and h["gain"][0] >= -GUARD["max_RH_loss_pp"]
        and dew["gain"][0] >= -GUARD["max_dew_loss_C"]
    )
    return results


def verify(root: Path, decision: Path, digest: str) -> dict:
    if sha(decision) != digest or datetime.now(UTC) < pilot.FLIGHT:
        raise ValueError("Different decision or premature access")
    chosen = json.loads(decision.read_bytes())
    if (
        chosen["code"] != sha(Path(__file__))
        or chosen["checks"] != GUARD
        or datetime.fromisoformat(chosen["created"]) >= pilot.CUTOFF
        or chosen["records"] != [dossier(root, s) for s in STAMPS]
    ):
        raise ValueError("Changed prediction lock")
    ready = {k: [] for k in ("humidity", "dew", "eligible", "use")}
    for entry in chosen["records"]:
        path = root / "humidity/live/projected" / (entry["stamp"] + ".npz")
        with np.load(path, allow_pickle=False) as z:
            for k, container in ready.items():
                container.append(z[k] if k == "use" else z[k][entry["lead"]])
    p = {k: np.stack(v) for k, v in ready.items()}
    frozen = sha(TARGET)
    obs = np.load(TARGET, allow_pickle=False)
    if sha(TARGET) != frozen:
        raise ValueError("Observation being refreshed")
    report = evaluate(obs, pilot.live.sites(), p)
    return {
        **report,
        "decision": digest,
        "time": datetime.now(UTC).isoformat(),
        "observed": frozen,
        "order": ORDER,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock", action="store_true")
    mode.add_argument("--score", nargs=2)
    args = p.parse_args()
    data = (
        lock(args.root)
        if args.lock
        else verify(args.root, Path(args.score[0]), args.score[1])
    )
    with args.output.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    LOG.info("Saved %s %s", args.output, sha(args.output))
