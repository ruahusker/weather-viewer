"""Freeze paired r29 and challenger maps before opening any radar outcomes.

The working directory contains the fixed forecast roster and M1-generated
r29 weather. A single protocol is fixed before the first forecast. A run can
be resumed only for an identical protocol, down to the source and weights.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_lifetime import (
    inventory,
    lifecycle,
    long_fit,
    render,
    review,
    roster,
    weather,
)
from scripts.fart_moisture import following_inputs, sequence_run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
FIELDS = ("name", "valid", "lead", "offset", "at", "support", "primary", "maps")
SCAN = "b942d045ccde116e1c4a714cd4660f64fe86a63ed2c2e32ae49646f10f0a722c"
MATERIAL = {
    "scripts/fart_lifetime": (
        "issue",
        "weather",
        "roster",
        "calendar",
        "review",
        "render",
        "lifecycle",
        "response",
        "predict",
        "physics",
        "train",
        "long_fit",
        "inventory",
        "archive",
        "labels",
        "history",
    ),
    "scripts/fart_moisture": (
        "episode_cache",
        "following_archive",
        "following_inputs",
        "sequence_run",
        "distribution",
        "dry_wake",
        "echo_tables",
        "column_change",
        "storm_fit",
        "storm_labels",
        "storm_motion",
        "echo_response",
        "echo_training",
        "spatial_air",
        "spatial_tiles",
        "diagnostics",
        "lift",
    ),
    "pipeline/plains": ("refl_gen", "moisture_echo"),
}
ROOT = Path(__file__).resolve().parents[2]
_session = None


def signatures(files: dict) -> dict:
    return {
        f"{folder}/{name}.py": sha(ROOT / folder / (name + ".py"))
        for folder, names in files.items()
        for name in names
    }


def recipe(mode: str, history: str, seal: str, source: str) -> dict:
    rule = lifecycle.options()[mode]
    if (
        history not in (*long_fit.MODES, "none", "supply")
        or bool(rule.keep) != (history != "none")
        or (history in long_fit.MODES) != (len(seal) == 64)
        or (history not in long_fit.MODES and seal)
        or len(source) != 64
    ):
        raise ValueError("Unidentified model, history or weather")
    return {
        "control": "r29",
        "generator": weather.GENERATOR,
        "methods": ["r29", mode],
        "settings": asdict(rule),
        "mode": mode,
        "history": history,
        "seal": seal,
        "field": inventory.FIELD,
        "supply": inventory.SUPPLY if history == "supply" else "",
        "weather": source,
        "calendar": roster.LOCK,
        "scans": SCAN,
        "windows": roster.N,
        "frames": roster.FRAMES,
        "source": signatures(MATERIAL),
    }


def inspect(rows: list[dict], case: tuple[str, dict, int]) -> None:
    name, job, n = case
    if n != 3 or len(rows) != n or job["lead"] != job["base"] + 2:
        raise ValueError("Invalid forecast path")
    at = following_inputs.center(name)
    for i, row in enumerate(rows):
        if set(row) != set(FIELDS) or (
            str(row["name"]),
            int(row["lead"]),
            int(row["valid"]),
            int(row["offset"]),
            bool(row["primary"]),
        ) != (name, job["base"] + i, job["issue"] + job["base"] + i, i, job["primary"]):
            raise ValueError("Forecast does not follow registered calendar")
        support = row["support"]
        maps = row["maps"]
        if (
            not np.array_equal(row["at"], at)
            or support.shape != (128, 128)
            or support.dtype != bool
            or not support.any()
            or not np.array_equal(support, rows[0]["support"])
            or maps.shape != (2, 128, 128)
            or maps.dtype != np.float32
            or not np.isfinite(maps).all()
        ):
            raise ValueError("Changed support, precision or grid")
        if row["lead"] <= 15 and not np.array_equal(*maps):
            raise ValueError("Edited protected handoff")
        render.check(maps[0], maps[1], support)


def frames(
    rows: list[dict], case: tuple, model: lifecycle.Learner, rule: lifecycle.Rule
) -> list[dict]:
    result = []
    for row in rows:
        frame = review.frame(row, model.patch(row), rule)
        frame["primary"] = case[1]["primary"]
        if not np.array_equal(frame["maps"][0], row["reference"][0]):
            raise ValueError("Replaced r29")
        result.append(frame)
    inspect(result, case)
    return result


def read(path: Path, batch: list, code: str, signature: str) -> list[list[dict]]:
    if path.is_symlink() or sha(path) != signature:
        raise ValueError("Changed issued file")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"identity", *FIELDS} or str(z["identity"]) != code:
            raise ValueError("Unexpected issuance metadata")
        payload = {k: z[k] for k in FIELDS}
    if (
        any(len(a) != 3 * len(batch) for a in payload.values())
        or payload["primary"].dtype != bool
    ):
        raise ValueError("Wrong number of maps")
    paths = []
    for k, case in enumerate(batch):
        group = [
            {key: values[i] for key, values in payload.items()}
            for i in range(3 * k, 3 * k + 3)
        ]
        inspect(group, case)
        paths.append(group)
    return paths


def save(path: Path, batch: list, code: str, groups: list[list[dict]]) -> str:
    if len(groups) != len(batch) or path.exists():
        raise ValueError("Duplicate or incomplete issuance")
    temp = path.with_suffix(".part")
    flat = [row for rows in groups for row in rows]
    arrays = {k: np.stack([z[k] for z in flat]) for k in FIELDS}
    with temp.open("wb") as file:
        np.savez_compressed(file, identity=code, **arrays)
    digest = sha(temp)
    checked = read(temp, batch, code, digest)
    if any(
        not np.array_equal(before["maps"], after["maps"])
        for a, b in zip(groups, checked, strict=True)
        for before, after in zip(a, b, strict=True)
    ):
        raise ValueError("Lossy issuance")
    temp.replace(path)
    return digest


def setup(folder: Path, info: dict, source: str) -> None:
    global _session
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = lifecycle.Learner.open(
        folder, info["history"], development=False, seal=info["seal"]
    )
    _session = (
        folder,
        net,
        lifecycle.options()[info["mode"]],
        sequence_run.digest(info),
        source,
    )


def process(item: tuple) -> tuple[str, str]:
    i, batch, signature = item
    folder, model, rule, code, source = _session
    root = folder / "sample"
    name = weather.filename(i)
    path = root / "issued" / name
    journal = path.with_suffix(".json")
    if journal.exists():
        record = json.loads(journal.read_bytes())
        if record["code"] != code or record["source"] != signature:
            raise ValueError("Attempted to change an issued batch")
        read(path, batch, code, record["digest"])
        return name, record["digest"]
    cases = weather.read(root / "weather" / name, batch, source, signature)
    output = [
        frames(rows, case, model, rule) for rows, case in zip(cases, batch, strict=True)
    ]
    if path.exists():
        # Interrupted between saving and recording. Recompute the entire
        # batch before accepting a pre-existing forecast without a receipt.
        digest = sha(path)
        existing = read(path, batch, code, digest)
        if any(
            not np.array_equal(b["maps"], a["maps"])
            for old, new in zip(existing, output, strict=True)
            for a, b in zip(old, new, strict=True)
        ):
            raise ValueError("Irreproducible issued maps")
    else:
        digest = save(path, batch, code, output)
    weather.keyfile(journal, {"code": code, "source": signature, "digest": digest})
    return name, digest


def run(folder: Path, info: dict, workers: int) -> None:
    root = folder / "sample"
    out = root / "issued"
    if (root / "observed").exists() or (root / "responses.json").exists():
        raise ValueError("Verifying radar must remain off the issuing host")
    if not 1 <= workers <= 8 or (out / "receipt.json").exists():
        raise ValueError("Invalid worker count or already issued")
    files, source = weather.verify(root / "weather", info["weather"])
    plan = roster.order(root)
    out.mkdir(exist_ok=True)
    weather.keyfile(out / "protocol.json", info)
    tasks = [
        (i, plan[i : i + weather.BATCH], files[weather.filename(i)])
        for i in range(0, roster.N, weather.BATCH)
    ]
    start = time.monotonic()
    proofs = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=setup,
        initargs=(folder, info, source),
    ) as pool:
        for index, (name, digest) in enumerate(pool.map(process, tasks), 1):
            proofs[name] = digest
            if index % 100 == 0 or index == len(tasks):
                LOG.info(
                    "%d/%d batches in %.1fs",
                    index,
                    len(tasks),
                    time.monotonic() - start,
                )
    if set(proofs) != set(files) or signatures(MATERIAL) != info["source"]:
        raise ValueError("Code change or missing forecasts")
    weather.keyfile(
        out / "receipt.json", {"protocol": sha(out / "protocol.json"), "files": proofs}
    )
    LOG.info("All %d paired maps sealed %s", roster.FRAMES, sha(out / "receipt.json"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("weather")
    parser.add_argument("mode", choices=list(lifecycle.options()))
    parser.add_argument("--history", default="none")
    parser.add_argument("--seal", default="")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(
        args.folder,
        recipe(args.mode, args.history, args.seal, args.weather),
        args.workers,
    )
