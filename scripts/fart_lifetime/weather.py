"""Render radar-free r29 predictor fields on the fixed 2026 calendar.

Each tile uses forecasts of three successive valid hours from one issue.
Do not create, inspect or require observation files in this stage.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import accelerator
from scripts.fart_lifetime import roster
from scripts.fart_moisture import episode_cache, sequence_run
from scripts.fart_moisture import following_archive as af
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
BATCH = 4
GENERATOR = "ca94dad85ab42577a550962c8dd10e12487fa94c7b11b7f4a642aab938938287"
PREDICTORS = "3635f662fcad991b45cfdcaec9c0f4281efecbcc82841e5a29084afa1faffb4e"


def keyfile(path: Path, data: dict) -> None:
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n"
    if not path.exists():
        tmp = path.with_suffix(".part")
        tmp.write_text(text)
        tmp.replace(path)
    if path.read_text() != text:
        raise ValueError(f"Weather signature changed at {path.name}")


def identity(previous: Path, issuer: episode_cache.Issuer, root: Path) -> dict:
    path = previous / "identity.json"
    if sha(path) != PREDICTORS:
        raise ValueError("Unknown reference predictors")
    prior = json.loads(path.read_bytes())
    sources = sequence_run.methods() | {
        k: sha(Path(episode_cache.__file__).with_name(k + ".py"))
        for k in (
            "episode_cache",
            "episode_weather",
            "column_change",
            "distribution_cache",
            "following_inputs",
        )
    }
    if (
        prior["fits"] != issuer.receipts
        or prior["weights"] != episode_cache.WEIGHTS
        or prior["order"] != list(episode_cache.ORDER)
        or sources != prior["sources"]
        or sources["refl_gen.py"] != GENERATOR
        or prior["device"] != issuer.device
    ):
        raise ValueError("Different predictor recipe or r29 weights")
    return {
        "sources": sources,
        "prior_identity": PREDICTORS,
        "generator": GENERATOR,
        "calendar": roster.LOCK,
        "jobs": sha(root / "main.json"),
        "device": issuer.device,
        "code": sha(Path(__file__)),
        "roster": sha(Path(roster.__file__)),
        "count": roster.N,
        "batch": BATCH,
        "fits": issuer.receipts,
        "weights": episode_cache.WEIGHTS,
        "order": prior["order"],
    }


def filename(i: int) -> str:
    return f"b{i:05d}.npz"


def generate(
    root: Path, context: Path, stop: int, device: str, fits: Path | None = None
) -> None:
    if not 0 < stop <= roster.N or stop % BATCH:
        raise ValueError("Incomplete batch")
    plan = roster.order(root)
    if not all(
        (root / "stations" / (j["key"] + ".npz")).is_file() for j in roster.jobs(root)
    ):
        raise ValueError("Incomplete station replay")
    folder = root / "weather"
    folder.mkdir(exist_ok=True)
    accelerator.training_device(device)
    machine = episode_cache.Issuer(
        root, context / "freezefit/soundings.npz", fits or context / "context", device
    )
    source = identity(context / "episodes/future", machine, root)
    keyfile(folder / "identity.json", source)
    code = sequence_run.digest(source)
    start = time.monotonic()
    receipt = folder / "receipt.json"
    proofs = {}
    for i in range(0, stop, BATCH):
        then = time.monotonic()
        path = folder / filename(i)
        batch = plan[i : i + BATCH]
        if not path.is_file():
            if receipt.exists():
                raise ValueError("Sealed forecast missing")
            if shutil.disk_usage(folder).free < 17 * 2**30:
                raise OSError("Insufficient space for research forecasts")
            data = machine.predict(batch)
            with path.with_suffix(".part").open("wb") as out:
                np.savez_compressed(out, identity=code, **data)
            episode_cache.check(path.with_suffix(".part"), code, batch)
            path.with_suffix(".part").replace(path)
            accelerator.thermal_backoff(time.monotonic() - then)
        else:
            episode_cache.check(path, code, batch)
        proofs[path.name] = sha(path)
        if i % 80 == 0 or i + BATCH >= stop:
            LOG.info(
                "%d/%d paths, %.1fs, %.1f GiB available",
                i + BATCH,
                roster.N,
                time.monotonic() - start,
                shutil.disk_usage(folder).free / 2**30,
            )
    if stop == roster.N:
        keyfile(receipt, {"identity": code, "files": proofs})
        LOG.info("Predictors sealed %s", sha(receipt))


def verify(folder: Path, digest: str) -> tuple[dict, str]:
    path = folder / "receipt.json"
    if sha(path) != digest:
        raise ValueError("Unexpected predictor receipt")
    meta = json.loads((folder / "identity.json").read_bytes())
    receipt = json.loads(path.read_bytes())
    code = sequence_run.digest(meta)
    if (
        code != receipt["identity"]
        or meta["calendar"] != roster.LOCK
        or meta["prior_identity"] != PREDICTORS
        or meta["generator"] != GENERATOR
        or meta["order"][0] != "r27e"
        or meta["count"] != roster.N
        or meta["code"] != sha(Path(__file__))
        or meta["roster"] != sha(Path(roster.__file__))
        or set(receipt["files"]) != {filename(i) for i in range(0, roster.N, BATCH)}
    ):
        raise ValueError("Unrecognized generator or calendar")
    return receipt["files"], code


def read(path: Path, batch: list, code: str, signature: str) -> Iterator[list[dict]]:
    if sha(path) != signature:
        raise ValueError("Changed weather batch")
    episode_cache.check(path, code, batch)
    with np.load(path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z if k != "identity"}
    if any(len(a) != BATCH * 3 for a in payload.values()):
        raise ValueError("Incomplete weather array")
    for offset, (name, job, _) in enumerate(batch):
        rows = [
            {k: a[q] for k, a in payload.items()}
            for q in range(3 * offset, 3 * offset + 3)
        ]
        af.validate(rows, name, job)
        yield rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("context", type=Path)
    p.add_argument(
        "--fits", type=Path, help="Parent of fits, checked against prior hashes"
    )
    p.add_argument("--stop", type=int, default=roster.N)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = p.parse_args()
    generate(args.root, args.context, args.stop, args.device, args.fits)
