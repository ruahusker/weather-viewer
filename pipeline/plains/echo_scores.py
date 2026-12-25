"""Calibrate on 2025, then verify radar-independent forecasts against 2026 scans.

A case supplies only the FART station forecast and the two contemporaneous
satellite images to the network. Radar targets are used for scoring only.
Compute the matched weather-only baseline by withholding both satellite views.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from . import echo_background as model
from . import echo_environment as env
from . import echo_reliability
from . import echo_texture as texture
from .coverage import EXTENDED, ROOT
from .echo_domain import LOCAL_DETAIL, REMOTE_DETAIL
from .echo_examples import COAST, EAST, STORE, section
from .storm_cases import CONTEXT, sha
from .storm_dates import schedule
from .storm_features import ECHO_KEYS
from .storm_model import LEVELS
from .train_echo_background import OUT

LOG = logging.getLogger(__name__)
PARENT = ROOT / "releases" / "fart-conus-v2a"
NGRID = 512
EDGES = np.geomspace(1e-5, 1, NGRID + 1)
DETAIL = (LOCAL_DETAIL, 0.0, REMOTE_DETAIL)
FILES = ("network-1.pt", "network-2.pt", "cutoffs.npy", "response.npy")
FROZEN = (
    *FILES,
    "selection.json",
    "scores.jsonl",
    "development.json",
    "compare-development.json",
)
DEPENDENCIES = (
    "echo_environment",
    "echo_background",
    "echo_reliability",
    "echo_scores",
    "echo_compare",
    "echo_examples",
    "echo_holdout",
    "echo_holdout_cases",
    "echo_metrics",
    "train_echo_background",
    "train_storm_growth",
    "storm_features",
    "storm_model",
    "motion",
    "echo_domain",
    "echo_texture",
    "echo_full_disk",
    "echo_blend",
    "echo_anchor",
    "storm_track",
    "storm_detail",
    "storm_live",
)


def source_files() -> dict:
    return {name: sha(Path(__file__).with_name(name + ".py")) for name in DEPENDENCIES}


def receipt(folder: Path) -> str:
    """Verify the selection record locked before the reserved evaluation."""
    path = folder / "before-check.sha256"
    expected = "".join(f"{sha(folder / name)}  {name}\n" for name in FROZEN)
    if path.read_text() != expected:
        raise ValueError("Model or development scores changed after selection")
    return sha(path)


def save(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2, sort_keys=True))
    tmp.replace(path)


def combined_signature(records: list[dict], key: str) -> str:
    return hashlib.sha256("".join(r[key] for r in records).encode()).hexdigest()


def cases(split: str, info: dict, pilot: bool = False) -> Iterator[dict]:
    """Keep the two new launch times together as one predeclared evaluation."""
    if (
        split not in ("development", "check", "holdout", "challenge")
        or pilot
        and split != "development"
    ):
        raise ValueError("Unknown evaluation split")
    if split != "challenge":
        yield from cohort(split, info, pilot)
        return
    from .echo_holdout import PAIRED

    records, booked, stations, dates = [], set(), set(), set()
    for sample in PAIRED:
        record = {"sample": sample}
        for case in cohort("holdout", record, False, sample):
            if case["issue"] in booked:
                raise ValueError("Duplicate launch in the pooled evaluation")
            booked.add(case["issue"])
            stations.update(case["sites"])
            dates.add(case["day"])
            yield case
        records.append(record)
    info.update(
        cohorts=records,
        context=combined_signature(records, "context"),
        hash=combined_signature(records, "hash"),
        first_issue=min(r["first_issue"] for r in records),
        last_valid=max(r["last_valid"] for r in records),
        dates_by_lead=np.sum([r["dates_by_lead"] for r in records], axis=0).tolist(),
        sites=len(stations),
        days=len(booked),
        calendar_days=len(dates),
        rows=sum(r["rows"] for r in records),
    )


def cohort(split: str, info: dict, pilot: bool, sample: str = "v1") -> Iterator[dict]:
    """Require distinct sites and forecast dates and preserve no-data labels."""
    eligible = {}
    if split == "holdout":
        from . import echo_holdout as plan
        from . import echo_holdout_cases as archive

        info["replay"] = archive.evidence(sample)
        base = plan.folder(sample)
        context = sha(base / archive.CONTEXT.name)
        design, folder = plan.schedule(sample), base / archive.FEATURES.name
        eligible = {int(d.strftime("%Y%m%d")): group for d, _, _, group in plan.calendar(sample)}
    else:
        context, design, folder = sha(CONTEXT), schedule(), STORE / split
    signature = hashlib.sha256()
    count = np.zeros(12, int)
    starts, ends, sites = [], [], set()
    rows = 0
    for day, issue, h in design:
        if section(day) != ("check" if split == "holdout" else split):
            continue
        path = folder / f"{day}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            if (
                int(z["version"]) != env.VERSION
                or int(z["day"]) != day
                or int(z["issue"]) != issue
                or int(z["lead"]) != h
                or str(z["context"]) != context
            ):
                raise ValueError(f"Inconsistent case {path}")
            names = z["sites"].tolist()
            x, y, sizes = z["x"], z["y"], z["sizes"]
            if (
                len(set(names)) != len(names)
                or len(sizes) != len(names)
                or (split == "development" and set(names).intersection(COAST))
                or (split == "holdout" and not set(names).issubset(eligible[day]))
                or x.shape != (len(y), env.CHANNELS)
                or y.shape != (sum(sizes), 3)
                or not np.isfinite(x).all()
                or np.isinf(y).any()
                or (sizes <= 0).any()
            ):
                raise ValueError("Invalid independent case")
            yield {
                "x": x,
                "y": y,
                "sites": names,
                "sizes": sizes,
                "h": h,
                "day": day,
                "sample": sample,
                "issue": issue,
                "row": z["rows"],
                "col": z["cols"],
            }
        sites.update(names)
        rows += len(y)
        count[h - 1] += 1
        starts.append(int(issue))
        ends.append(int(issue + h))
        signature.update(f"{day} {sha(path)}\n".encode())
        if len(starts) % 50 == 0:
            LOG.info("%s %s %d dates, %d cells", split, sample, len(starts), rows)
    if not starts or not pilot and count.min() < 18:
        raise ValueError(f"Insufficient verification dates {count}")
    info.update(
        context=context,
        hash=signature.hexdigest(),
        first_issue=min(starts),
        last_valid=max(ends),
        dates_by_lead=count.tolist(),
        sites=len(sites),
        days=len(starts),
        rows=rows,
    )


def predictions(
    models: list[model.Background], x: np.ndarray, response: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Compare all observations, stations only and satellite only."""
    chunks = [x[i : i + 16384] for i in range(0, len(x), 16384)]
    joint, air = zip(*(model.paired(models, batch) for batch in chunks), strict=True)
    base = np.concatenate(air)
    support = model.support(x)
    yield model.shrink(np.concatenate(joint), base, response), support
    yield base, np.zeros_like(support)
    yield np.concatenate([model.predict(models, b, offshore=True) for b in chunks]), support


def choose(positive: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Fit a lead-dependent dBZ scale with a penalty for excessive echo area.

    Pool nearby leads and borrow a little support from the whole day for the
    rarer intense storms. Forecasting individual intense cores is less certain
    at long range. Prefer a smaller credible area to bright speculative returns.
    """
    hours = np.arange(1, 13)
    width = np.maximum(1.3, hours * 0.45)
    mix = np.exp(-0.5 * ((hours[:, None] - hours) / width[:, None]) ** 2) + 0.10

    def accumulate(hist: np.ndarray) -> np.ndarray:
        pooled = np.einsum("ab,ubijk->uaijk", mix, hist)
        return np.cumsum(pooled[..., ::-1], -1)[..., ::-1]

    hit, forecast = accumulate(positive), accumulate(total)
    observed = hit[..., :1]
    csi = hit / np.maximum(1, forecast + observed - hit)
    bias = np.log((forecast + 1) / (observed + 1))
    target = (0.98 - 0.15 * (hours - 1) / 11)[:, None] * np.interp(
        LEVELS, (5, 20, 35, 45, 55), (1.0, 0.92, 0.62, 0.40, 0.20)
    )
    target = np.broadcast_to(target, (len(positive), *target.shape)).copy()
    # Remote storms lack a local vertical profile. Prefer a smaller area of
    # intense echoes there, but use the observed frequency at each lead to
    # choose the probability cutoff. A fixed high cutoff erased late cores.
    if len(positive) == 3:
        target[2] *= np.interp(LEVELS, (5, 20, 35, 45, 55), (1, 1, 0.8, 0.4, 0.3))
    quality = csi - 0.16 * (bias - np.log(target)[:, :, None, :, None]) ** 2
    cuts = np.where(observed[..., 0] >= 1, EDGES[quality.argmax(-1)], 0.98)
    return np.clip(cuts, 1e-5, 0.995).astype("f")


def calibrate(folder: Path, pilot: bool = False) -> None:
    """Train display cutoffs on the designated intermediate year only."""
    models = model.read_models(folder, pilot=pilot)
    provenance = {}
    response, reliability = echo_reliability.fit(models, cases("development", provenance, pilot))
    LOG.info("Blocked development scores %s", reliability)
    shape = (3, 12, len(ECHO_KEYS), len(LEVELS), NGRID)
    observed, all_cells = np.zeros(shape), np.zeros(shape)
    dev = {}
    for case in cases("development", dev, pilot):
        h, y = case["h"], case["y"]
        for m, (p, _) in enumerate(predictions(models, case["x"], response[h - 1])):
            ranked = texture.ordered(p, texture.cloud_rank(case["x"]), DETAIL[m])
            bins = np.floor((1 + np.log10(np.maximum(ranked, 1e-6)) / 5) * NGRID)
            bins = bins.clip(0, NGRID - 1).astype("i4")
            for j in range(3):
                use = np.isfinite(y[:, j])
                ids, truth = bins[use, j], y[use, j]
                for k, level in enumerate(LEVELS):
                    all_cells[m, h - 1, j, k] += np.bincount(ids[:, k], minlength=NGRID)
                    observed[m, h - 1, j, k] += np.bincount(ids[truth >= level, k], minlength=NGRID)
    network = torch.load(folder / FILES[0], map_location="cpu", weights_only=True)
    if provenance != dev or not pilot and network["dev"]["hash"] != dev["hash"]:
        raise ValueError("Development dates changed after training")
    cuts = choose(observed, all_cells)
    np.save(folder / "cutoffs.npy", cuts, allow_pickle=False)
    np.save(folder / "response.npy", response, allow_pickle=False)
    names = (FILES[0], *FILES[2:]) if pilot else FILES
    selection = {
        "version": model.VERSION,
        "dev": dev,
        "train": network["train"],
        "parent": sha(PARENT / "manifest.json"),
        "files": {k: sha(folder / k) for k in names},
        "reserved": list(COAST),
        "dependencies": source_files(),
        "pilot": pilot,
        "detail": list(DETAIL),
        "reliability": reliability,
    }
    save(folder / "selection.json", selection)
    LOG.info(
        "Fitted on %d days, %d cells. F01 composite cutoffs %s",
        dev["days"],
        dev["rows"],
        cuts[0, 0, 0].round(4),
    )


def slices(sizes: np.ndarray) -> list[slice]:
    bounds = np.r_[0, np.cumsum(sizes)]
    return [slice(a, b) for a, b in itertools.pairwise(bounds)]


def view(
    case: dict,
    p: np.ndarray,
    coverage: np.ndarray,
    mode: int,
    cuts: np.ndarray,
) -> tuple[str, np.ndarray]:
    rank = texture.cloud_rank(case["x"])
    if mode == 0:
        return "both", model.decode(p, cuts, coverage, rank, LOCAL_DETAIL)
    fields = texture.intensity(p, cuts[mode], rank, DETAIL[mode])
    fields[:, 1] = np.minimum(fields[:, 0], fields[:, 1])
    return ("air" if mode == 1 else "cloud"), np.around(fields, 2)


def score(folder: Path, split: str, pilot: bool = False) -> None:
    from . import echo_metrics as metrics

    selection = json.loads((folder / "selection.json").read_bytes())
    final = split in ("check", "holdout", "challenge")
    if any(sha(folder / name) != sig for name, sig in selection["files"].items()):
        raise ValueError("Weights changed after development")
    if final and (
        pilot
        or selection["pilot"]
        or selection["dependencies"] != source_files()
        or selection["parent"] != sha(PARENT / "manifest.json")
    ):
        raise ValueError("Unverified model")
    if selection["detail"] != list(DETAIL):
        raise ValueError("Recalibrate the deterministic echo mapping")
    models, cuts = model.read_models(folder, pilot=pilot), model.read_cuts(folder)
    response = model.read_response(folder)
    info, dates, statistics = {}, [], {}
    if split in ("holdout", "challenge"):
        info["receipt"] = receipt(folder)
    for case in cases(split, info, pilot):
        h = case["h"]
        if final and case["issue"] <= selection["dev"]["last_valid"]:
            raise ValueError("Overlapping selection and verification dates")
        spans = slices(case["sizes"])
        dates.extend((int(case["issue"]), int(h), s) for s in case["sites"])
        for m, (prob, coverage) in enumerate(predictions(models, case["x"], response[h - 1])):
            name, field = view(case, prob, coverage, m, cuts[:, h - 1])
            if not np.isfinite(field).all() or (field[:, 1] > field[:, 0]).any():
                raise ValueError("Invalid forecast")
            for a in spans:
                counts = metrics.counts(
                    case["row"][a], case["col"][a], case["y"][a], field[a], prob[a]
                )
                statistics.setdefault(name, []).append(counts)
    if not pilot and not final and selection["dev"] != info:
        raise ValueError("Inconsistent development calendar")
    leads = np.array([h for _, h, _ in dates])
    weeks = np.array([issue // 168 for issue, _, _ in dates])
    sites = np.array([station for _, _, station in dates])
    report = dict(**info, selection=selection, site_dates=len(dates), summary={}, skill={})
    baseline = np.stack(statistics["air"])
    for name, results in statistics.items():
        data = np.stack(results)
        report["summary"][name] = metrics.groups(data, leads, hourly=final)
        if name != "air":
            report["skill"][name] = metrics.gain(data, baseline, weeks)
        if final:
            for group, subset in (("coastal", COAST), ("atlantic", EAST)):
                use = np.isin(sites, subset)
                region = report.setdefault(
                    group,
                    {
                        "sites": sorted(set(sites[use].tolist())),
                        "site_dates": int(use.sum()),
                        "summary": {},
                        "skill": {},
                    },
                )
                region["summary"][name] = metrics.groups(data[use], leads[use])
                if name != "air":
                    region["skill"][name] = metrics.gain(data[use], baseline[use], weeks[use])
        row = report["summary"][name]["1-12"]["reflectivity"]["20"]
        LOG.info(
            "%s 20 dBZ CSI %.4f FSS %.4f bias %.3f, edges %.3f actual %.3f",
            name,
            row["csi"],
            row["fss_33km"],
            row["bias"],
            row["forecast_edges"],
            row["observed_edges"],
        )
    save(folder / (split + ".json"), report)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("calibrate", "development", "check", "holdout", "challenge")
    )
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not EXTENDED:
        raise ValueError("Use the continental forecast grid")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = OUT.with_name("echo_continental_v3_pilot") if args.pilot else OUT
    if args.action == "calibrate":
        calibrate(folder, args.pilot)
    else:
        score(folder, args.action, args.pilot)


if __name__ == "__main__":
    main()
