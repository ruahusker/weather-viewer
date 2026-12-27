"""Bind the comparison before verification, then score the sealed forecasts once."""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring
from scripts.fart_storm import (
    archive,
    cases,
    evaluation,
    legacy,
    parity,
    product,
    radar,
    render,
    signals,
    targets,
)

LOG = logging.getLogger(__name__)
SENSITIVITY = "d0e1bf7e72191af5d8fa977e065f175a37d3f8ac6227c93dc9272d9e464464eb"


def rules() -> dict:
    modules = (
        evaluation,
        legacy,
        archive,
        cases,
        radar,
        render,
        signals,
        targets,
        product,
        *evaluation.signature(),
    )
    return {
        "sources": {m.__name__: digest(Path(m.__file__)) for m in modules},
        "scoring": digest(Path(__file__)),
        "draws": 8000,
        "allowance": 3,
        "primary": [36, 60, 20, 33],
        "bands": evaluation.BANDS,
        "release": cases.REF,
        "sensitivity": SENSITIVITY,
    }


def seal(
    root: Path, group: str, name: str, design: str, maps: str, truth: str
) -> tuple:
    spec, config = product.settings(root, group, name, design)
    if group == "reserve":
        previous = archive.read(root / "storm/rosters/legacy.json", SENSITIVITY)
        if previous["plan"] != spec["plan"] or previous["code"] != digest(
            Path(legacy.__file__)
        ):
            raise ValueError("Changed sensitivity cohort")
    info = cases.load(root, group, spec["plan"])
    output = product.folder(root, group, name)
    rec = archive.read(output / "receipt.json", maps)
    settings = archive.read(output / "method.json", rec["method"])
    if (
        settings["code"] != digest(Path(product.__file__))
        or settings["renderer"] != digest(Path(render.__file__))
        or settings["design"] != design
        or rec["plan"] != spec["plan"]
        or settings["plan"] != spec["plan"]
        or settings["arms"] != list(config)
        or settings["release"] != cases.REF
        or sorted(settings["forecasts"]) != sorted(map(int, rec["files"]))
    ):
        raise ValueError("Unexpected maps")
    controls = parity.read_control(root, info, spec["plan"], spec["control"])
    risks = product.risks(root, spec, info)
    if risks[2]["forecasts"] != settings["forecasts"]:
        raise ValueError("Mismatched predictions")
    parent = root / "storm" / group
    raw = archive.read(parent / "truth/receipt.json", truth)
    if raw["plan"] != spec["plan"] or raw["method"] != digest(
        parent / "truth/plan.json"
    ):
        raise ValueError("Other observations")
    if group != "fit":
        if set(rec["files"]) != set(controls[1]["files"]) or set(rec["files"]) != set(
            risks[1]["files"]
        ):
            raise ValueError("Missing forecasts")
        for t, sha in rec["files"].items():
            f = output / f"{t}.npz"
            if (
                digest(f) != sha
                or digest(controls[0] / f.name) != controls[1]["files"][t]
                or risks[1]["files"][t] != digest(risks[0] / f"{t}.json")
            ):
                raise ValueError("Unsealed input")
    return {
        "group": group,
        "plan": spec["plan"],
        "name": name,
        "design": design,
        "products": maps,
        "rule": rules(),
        "control": spec["control"],
        "probabilities": spec["predictions"],
        "radar": truth,
    }, (info, spec, rec, settings, controls, risks)


def lock(root: Path, group: str, name: str, design: str, maps: str, truth: str) -> str:
    if group not in ("reserve", "audit"):
        raise ValueError("Only for independent forecasts")
    parent = root / "storm" / group
    if (parent / "labels").exists():
        raise ValueError("Cannot relock after opening observations")
    payload, _ = seal(root, group, name, design, maps, truth)
    folder = parent / "locked"
    folder.mkdir(exist_ok=True)
    return freeze(folder / "receipt.json", payload)


def selected(names: list) -> dict:
    pairs = {k: (0, j + 1) for j, k in enumerate(names)}
    if set(names) == {"alone", "physics", "opposite"}:
        for x in ("alone", "opposite"):
            pairs["versus_" + x] = (names.index(x) + 1, names.index("physics") + 1)
    return pairs


def setup() -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def measure(job: tuple) -> dict:
    folder, t, sig, data, labels, with_risk = job
    info, spec, rec, settings, controls, risks = data
    output = folder / "verification"
    dest = output / f"{t}.npz"
    done = output / f"{t}.json"
    if done.exists():
        a = archive.read(done)
        if a["signature"] != sig or a["issue"] != t or a["sha"] != digest(dest):
            raise ValueError("Verification altered")
        return a
    root = folder.parents[3]
    g = info["group"]
    weather_file, _, _ = archive.check(
        root, info, spec["plan"], t, "weather", controls[2][str(t)]
    )
    path = folder / f"{t}.npz"
    original = controls[0] / path.name
    truth = folder.parent.parent / "labels" / path.name
    if (
        digest(path) != rec["files"][str(t)]
        or digest(original) != controls[1]["files"][str(t)]
        or digest(truth) != labels["files"][str(t)]
    ):
        raise ValueError("Changed forecast or measurement")
    with (
        np.load(path) as z,
        np.load(original) as b,
        np.load(truth) as y,
        np.load(weather_file) as w,
    ):
        archive.aligned(z, info, t, rec["method"])
        archive.aligned(b, info, t, controls[1]["method"])
        archive.aligned(y, info, t, labels["method"])
        obs = y["y"]
        mask = w["mask"]
        base = b["base"]
        dry = b["dry"]
        m = z["maps"]
        if with_risk:
            states = w["states"]
    if with_risk:
        loc, index, _ = risks
        meta = archive.read(loc / f"{t}.json", index["files"][str(t)])
        if digest(loc / path.name) != meta["file"]:
            raise ValueError("Different probability fields")
        with np.load(loc / path.name) as risk:
            archive.aligned(risk, info, t, index["method"])
            p = risk["p"]
    stations, h, at = archive.order(info, t)
    for k in range(m.shape[2]):
        product.protect(m[:, :, k], base, mask, h)
    comparisons = selected(settings["arms"])
    per = {name: ([], []) for name in comparisons}
    reliability = []
    for j, (site, lead, center) in enumerate(zip(stations, h, at, strict=True)):
        seq = np.concatenate((base[j, :, None], m[j]), axis=1)
        for name, pair in comparisons.items():
            frames, steps = evaluation.compare(
                obs[j], seq[:, pair], int(lead), t, site, center, mask[j], dry[j]
            )
            per[name][0].extend(frames)
            per[name][1].extend(steps)
        if with_risk:
            c = tuple(map(int, center))
            motion = signals.weather_motion(
                states[j, 2:].astype("f"), signals.geometry(c)
            )
            events = targets.make(obs[j], motion, c)
            for k, truths in enumerate(events):
                if not truths[..., 0].any():
                    continue
                q, hist = evaluation.probabilistic(truths, p[j, k])
                reliability.append(
                    {
                        "issue": t,
                        "lead": int(lead) + k,
                        "probability": q,
                        "histogram": hist,
                    }
                )
    results = {}
    count = int(np.isfinite(obs).any(axis=(2, 3)).sum())
    for name, lists in per.items():
        if len(lists[0]) != count:
            raise ValueError("Missing radar date")
        fields = evaluation.aggregate(*lists)
        results.update({name + "." + k: x for k, x in fields.items()})
    if with_risk:
        if len(reliability) != count:
            raise ValueError("Missing probability check")
        results.update({"risk." + k: v for k, v in scoring.pack(reliability).items()})
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **results)
    tmp.replace(dest)
    report = {
        "group": g,
        "issue": t,
        "signature": sig,
        "frames": count,
        "sha": digest(dest),
    }
    freeze(done, report)
    return report


def show(name: str, report: dict) -> None:
    late = report["late"]
    v = late["thresholds"]["20"]
    LOG.info(
        "%s late FSS %.5f -> %.5f, equal %+0.5f, false %+0.3f per thousand, stale %+0.2f pp, retained %+0.2f pp, failed %s",
        name,
        v["fss33"]["reference"],
        v["fss33"]["candidate"],
        late["equal_area20"]["change"] or 0,
        v["false_per_1000"]["change"],
        100 * (late["movement20"]["stale"]["change"] or 0),
        100 * (late["movement20"]["retained"]["change"] or 0),
        report["summary"]["failed"],
    )


def join(directory: Path, files: dict) -> dict:
    sections = {}
    for key, r in sorted(files.items()):
        f = directory / f"{key}.npz"
        if digest(f) != r["sha"]:
            raise ValueError("Different daily counts")
        with np.load(f, allow_pickle=False) as z:
            for name in z.files:
                arm, field = name.split(".")
                sections.setdefault(arm, {}).setdefault(field, []).append(z[name])
    return {
        name: {k: np.concatenate(rows) for k, rows in fields.items()}
        for name, fields in sections.items()
    }


def restricted(fields: dict, retained: list) -> dict:
    selected = set(map(tuple, retained))
    keep = {}
    for prefix in ("", "pair_"):
        source = [fields[prefix + k] for k in ("site", "start", "base", "offset")]
        keep[prefix] = np.array(
            [(s, t, h - k) in selected for s, t, h, k in zip(*source, strict=True)]
        )
    return {
        k: v[keep["pair_" if k.startswith("pair_") else ""]] for k, v in fields.items()
    }


def evaluate(a: argparse.Namespace) -> None:
    payload, data = seal(a.root, a.group, a.name, a.design, a.maps, a.truth)
    independent = a.group != "fit"
    if not a.labels or (independent and not a.lock):
        raise ValueError("Require verified forecasts and measurements")
    path = a.root / "storm" / a.group
    if independent:
        import json

        if (
            archive.read(path / "locked/receipt.json", a.lock)
            != json.loads(json.dumps(payload))
            or a.quick
        ):
            raise ValueError("Changed independent decision")
    elif a.lock:
        raise ValueError("Do not score held-out labels on training")
    labels = archive.read(path / "labels/receipt.json", a.labels)
    method = archive.read(path / "labels/method.json", labels["method"])
    if (
        method["radar"] != a.truth
        or method["forecast"] != a.lock
        or method["plan"] != payload["plan"]
    ):
        raise ValueError("Mismatched verification")
    work = data[3]["forecasts"]
    parent = product.folder(a.root, a.group, a.name)
    folder = parent / "verification"
    folder.mkdir(exist_ok=True)
    signature = freeze(
        folder / "method.json",
        {
            "registration": payload,
            "forecast": a.lock,
            "labels": a.labels,
            "quick": a.quick,
        },
    )
    jobs = [(parent, t, signature, data, labels, not a.quick) for t in work]
    start = time.monotonic()
    files = {}
    with ProcessPoolExecutor(max_workers=a.workers, initializer=setup) as pool:
        for j, row in enumerate(pool.map(measure, jobs), 1):
            files[str(row["issue"])] = row
            LOG.info("Checked %d/%d in %.1fs", j, len(work), time.monotonic() - start)
    arrays = join(folder, files)
    count = sum(r["frames"] for r in files.values())
    if independent and count != labels["scans"]:
        raise ValueError("Missing test cases")
    draws = 500 if a.quick else 8000
    report = {
        "count": count,
        "signature": signature,
        "files": files,
        "independent": independent,
        "arms": {},
    }
    for name, fields in arrays.items():
        if name == "risk":
            report["probabilities"] = evaluation.risk_report(fields, draws)
            continue
        card = evaluation.decision(fields, independent, draws, not a.quick)
        report["arms"][name] = card
        if a.group == "reserve" and name == "physics":
            eligible = archive.read(a.root / "storm/rosters/legacy.json", SENSITIVITY)[
                "retained"
            ]
            report["sensitivity"] = evaluation.decision(
                restricted(fields, eligible), True, draws, False
            )
        show(name, card)
    LOG.info("Report %s", freeze(folder / "report.json", report))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "reserve", "audit"))
    p.add_argument("name")
    p.add_argument("--design", required=True)
    p.add_argument("--maps", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--labels")
    p.add_argument("--lock")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    args = p.parse_args()
    if args.seal:
        LOG.info(
            "Forecast seal %s",
            lock(args.root, args.group, args.name, args.design, args.maps, args.truth),
        )
    else:
        evaluate(args)
