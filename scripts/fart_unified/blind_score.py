"""One-shot paired verification after both independent forecasts are complete.

The precommit binds the forecast receipt and both development replays before
requesting a single verification volume. The final lock also binds the actual
observation inventory. The only outputs are private records and scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, evaluation, radar, score
from scripts.fart_unified import (
    arrays,
    compare,
    dry_diagnosis,
    portable_pairs,
    portable_score,
    verification,
)
from scripts.fart_unified import blind_inputs as launch
from scripts.fart_unified import blind_run as run

LOG = logging.getLogger(__name__)


def replay(root: Path, group: str, pin: str) -> None:
    if group not in ("extra", "fit"):
        raise ValueError("Unrecognized replay")
    path = root / "unified/portable-pairs-v3" / group
    item = archive.read(path / "report.json", pin)
    run.passed(item)
    out = path / "verification"
    spec = archive.read(out / "method.json", item["signature"])
    expected = {
        "maps": digest(path / "receipt.json"),
        "group": group,
        "labels": arrays.OUTCOMES[group],
        "criteria": score.rules(),
        "reader": digest(Path(portable_score.__file__)),
        "assessment": digest(Path(verification.__file__)),
        "prior_control": compare.CONTROLS[group],
        "prior_candidate": dry_diagnosis.PINS[group],
        "independent": False,
    }
    if spec != json.loads(json.dumps(expected)):
        raise ValueError("Unmatched replay settings")
    _, _, receipt = portable_score.validate(root, group, spec["maps"])
    if set(item["files"]) != set(receipt["files"]):
        raise ValueError("Incomplete development run")
    for key, record in item["files"].items():
        if (
            record["issue"] != int(key)
            or record["signature"] != item["signature"]
            or digest(out / f"{key}.npz") != record["sha"]
        ):
            raise ValueError("Changed development scores")
    recalc = evaluation.decision(
        verification.join(out, item["files"]), independent=False
    )
    if any(item[k] != v for k, v in json.loads(json.dumps(recalc)).items()):
        raise ValueError("Replay does not reproduce its published result")


def read_maps(root: Path, pin: str) -> tuple:
    directory = run.folder(root)
    rec = archive.read(directory / "receipt.json", pin)
    info, _ = run.validate(root, rec["method"])
    if rec != run.require_all(directory, info, rec["method"]):
        raise ValueError("Incomplete forecast set")
    return info, rec


def reserve(root: Path) -> Path:
    return root / "storm/reserve"


def precommit(root: Path, maps: str, extra: str, fit: str) -> str:
    directory = run.folder(root)
    with run.exclusive(directory):
        run.require_blind(root)
        info, rec = read_maps(root, maps)
        checks = {"extra": extra, "fit": fit}
        for g, pin in checks.items():
            replay(root, g, pin)
        run.require_blind(root)
        return freeze(
            directory / "precommit.json",
            {
                "plan": launch.PLAN,
                "pairs": maps,
                "method": rec["method"],
                "cpu": checks,
                "frames": info["frames"],
                "source": digest(Path(__file__)),
            },
        )


def committed(root: Path, pin: str) -> tuple:
    row = archive.read(run.folder(root) / "precommit.json", pin)
    if (
        row["source"] != digest(Path(__file__))
        or row["plan"] != launch.PLAN
        or set(row["cpu"]) != {"extra", "fit"}
        or row["frames"] != 10080
    ):
        raise ValueError("Different independent test")
    for g, expected in row["cpu"].items():
        if digest(root / "unified/portable-pairs-v3" / g / "report.json") != expected:
            raise ValueError("Replay receipt changed")
    info, rec = read_maps(root, row["pairs"])
    if rec["method"] != row["method"]:
        raise ValueError("Unexpected forecast recipe")
    return info, rec


def gather(root: Path, pin: str, workers: int) -> None:
    with run.exclusive(run.folder(root)):
        committed(root, pin)
        parent = reserve(root)
        if (parent / "locked").exists() or (parent / "labels").exists():
            raise ValueError("Independent comparison already locked")
        if shutil.disk_usage(root).free < 25 * 2**30 or workers not in (1, 2, 3):
            raise ValueError("Insufficient space or invalid worker count")
        radar.gather(root, "reserve", launch.PLAN, workers)


def verify_radar(root: Path, info: dict, record: str) -> int:
    folder = reserve(root) / "truth"
    r = archive.read(folder / "receipt.json", record)
    raw = archive.read(folder / "plan.json", r["method"])
    if (
        r["plan"] != launch.PLAN
        or raw
        != {
            "plan": launch.PLAN,
            "group": "reserve",
            "fetch": digest(Path(radar.radar.__file__)),
            "archive": digest(Path(radar.radar.storm_archive.__file__)),
            "code": digest(Path(radar.__file__)),
            "frames": info["frames"],
        }
        or r["count"] != len(r["files"])
        or r["count"] < 0.9 * info["frames"]
    ):
        raise ValueError("Unexpected independent scan inventory")
    actual = {}
    for (s, t), location in radar.locations(root, "reserve", info).items():
        if location != folder:
            raise ValueError("Unexpected verification source")
        path = radar.radar.target(folder, s, t)
        if path.is_symlink():
            raise ValueError("Unexpected verification link")
        if path.is_file():
            actual[f"{s}-{t}"] = digest(path)
    if actual != r["files"]:
        raise ValueError("Verification archive changed")
    return r["count"]


def lock(root: Path, pin: str, observations: str) -> str:
    with run.exclusive(run.folder(root)):
        parent = reserve(root)
        if (parent / "labels").exists():
            raise ValueError("Cannot relock after opening observations")
        info, rec = committed(root, pin)
        n = verify_radar(root, info, observations)
        dest = parent / "locked"
        dest.mkdir(exist_ok=True)
        data = {
            "plan": launch.PLAN,
            "precommit": pin,
            "method": rec["method"],
            "radar": observations,
            "scans": n,
        }
        return freeze(dest / "receipt.json", data)


def locked(root: Path, pin: str) -> tuple:
    spec = archive.read(reserve(root) / "locked/receipt.json", pin)
    info, rec = committed(root, spec["precommit"])
    if (
        spec["method"] != rec["method"]
        or spec["plan"] != launch.PLAN
        or verify_radar(root, info, spec["radar"]) != spec["scans"]
    ):
        raise ValueError("Inconsistent independent lock")
    return info, rec, spec


def labels(root: Path, pin: str) -> None:
    with run.exclusive(run.folder(root)):
        _, _, spec = locked(root, pin)
        radar.labels(root, "reserve", launch.PLAN, spec["radar"], pin)


def observations(path: Path, meta: dict, info: dict, t: int) -> np.ndarray:
    p = path / f"{t}.npz"
    if p.is_symlink() or digest(p) != meta["files"][str(t)]:
        raise ValueError("Changed observed values")
    with np.load(p, allow_pickle=False) as z:
        archive.aligned(z, info, t, meta["method"])
        y = z["y"]
    if (
        y.shape != (len(cases.pairs(info, t)), 3, 128, 128)
        or y.dtype != np.float32
        or np.isinf(y).any()
    ):
        raise ValueError("Wrong aligned radar dimensions")
    return y.reshape(-1, 128, 128)


def outcome(root: Path, pin: str, fields: str, rec: dict, spec: dict) -> dict:
    path = reserve(root) / "labels"
    meta = archive.read(path / "receipt.json", fields)
    source = archive.read(path / "method.json", meta["method"])
    if (
        source
        != {
            "plan": launch.PLAN,
            "radar": spec["radar"],
            "code": digest(Path(radar.__file__)),
            "forecast": pin,
        }
        or set(meta["files"]) != set(rec["files"])
        or meta["scans"] != spec["scans"]
    ):
        raise ValueError("Labels are from a different run")
    return meta


def counts(
    directory: Path, info: dict, rec: dict, obs: Path, meta: dict, out: Path, sig: str
) -> dict:
    done = {}
    for key, forecast in sorted(rec["files"].items()):
        t = int(key)
        dest = out / f"{key}.npz"
        row, dry = portable_pairs.read_pair(
            directory / dest.name, forecast, info, t, rec["method"]
        )
        y = observations(obs, meta, info, t)
        values = verification.assess(
            info, t, row.s, row.h, row.mask[::3], row.b, row.m, y, dry
        )
        if not dest.exists():
            with dest.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, **values)
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            if set(z.files) != set(values) or any(
                not np.array_equal(z[k], v) for k, v in values.items()
            ):
                raise ValueError("Recount disagrees with previous scores")
        done[key] = {
            "issue": t,
            "signature": sig,
            "sha": digest(dest),
            "frames": len(values["base"]),
        }
        freeze(dest.with_suffix(".json"), done[key])
        LOG.info("Verified launch %d/%d", len(done), len(rec["files"]))
    if sum(v["frames"] for v in done.values()) != meta["scans"]:
        raise ValueError("Incomplete radar verification")
    return done


def compare_all(fields: dict, retained: list) -> dict:
    primary = evaluation.decision(fields, independent=True, draws=8000)
    subset = score.restricted(fields, retained)
    check = evaluation.decision(subset, independent=True, draws=8000, detail=False)
    return {
        "independent": True,
        "main": primary,
        "sensitivity": check,
        "sensitivity_frames": len(subset["base"]),
    }


def evaluate(root: Path, pin: str, fields: str) -> str:
    directory = run.folder(root)
    with run.exclusive(directory):
        info, rec, spec = locked(root, pin)
        meta = outcome(root, pin, fields, rec, spec)
        out = directory / "verification"
        out.mkdir(exist_ok=True)
        sig = freeze(
            out / "method.json",
            {"forecast": pin, "fields": fields, "reader": digest(Path(__file__))},
        )
        files = counts(directory, info, rec, reserve(root) / "labels", meta, out, sig)
        report = compare_all(verification.join(out, files), run.selected(root, info))
        checksum = freeze(
            directory / "report.json", {"signature": sig, "files": files, **report}
        )
        for group in ("main", "sensitivity"):
            score.show(group, report[group])
        return checksum


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cmd = parser.add_subparsers(dest="action", required=True)

    def step(name: str, *args: str) -> argparse.ArgumentParser:
        op = cmd.add_parser(name)
        for k in args:
            op.add_argument(k)
        return op

    step("precommit", "maps", "extra", "fit")
    step("gather", "pin").add_argument(
        "--workers", type=int, choices=(1, 2, 3), default=2
    )
    step("lock", "pin", "observations")
    step("labels", "pin")
    step("evaluate", "pin", "fields")
    opts = vars(parser.parse_args())
    fn = {
        "precommit": precommit,
        "gather": gather,
        "lock": lock,
        "labels": labels,
        "evaluate": evaluate,
    }[opts.pop("action")]
    result = fn(**opts)
    if result is not None:
        LOG.info("Receipt %s", result)
