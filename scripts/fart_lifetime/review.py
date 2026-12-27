"""Check transfer on the OPENED radar dates from the previous late study.

This is a development diagnostic only. Use the original r29 scores and
checksums as an additional implementation test. This program cannot take
the new reserved calendar or make an operational decision.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_lifetime import inventory, predict, render, scoring
from scripts.fart_moisture import following_archive as archive
from scripts.fart_moisture import following_issue, following_verify, sequence_run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
STUDY = "23cf4533c4d8401359324d5f50bfd45949a52dc42d71e6171fc5bbaf5774d320"


def source(root: Path) -> tuple[archive.Archive, dict, dict]:
    path = root / "following/verified.npz"
    if sha(path) != STUDY:
        raise ValueError("Only the prior completed study is allowed")
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(str(f["info"]))
        if info["methods"][0] != "r27e" or len(info["available"]) != 3512:
            raise ValueError("Unexpected weather controls")
        records = dict(
            zip(
                zip(f["name"], f["valid"], f["lead"], strict=True),
                f["scores"][:, 0],
                strict=True,
            )
        )
        if len(records) != 17560:
            raise ValueError("Wrong number of r29 comparisons")
    return archive.Archive.open(root, following_issue.SEAL), info["available"], records


def frame(row: dict, base: render.Frame, rule: render.Rule) -> dict:
    changed = rule.apply(base, int(row["lead"]))
    maps = np.stack([base.base, changed])
    render.check(maps[0], maps[1], row["support"])
    return {k: row[k] for k in ("name", "valid", "lead", "offset", "at", "support")} | {
        "primary": True,
        "maps": maps,
    }


def compare(
    window: list[dict],
    folder: Path,
    lookup: dict,
    summary: list,
    steps: list,
    controls: dict,
) -> None:
    actual = {}
    for i, item in enumerate(window):
        name = str(item["name"])
        valid = int(item["valid"])
        h = int(item["lead"])
        k = f"{name}-{valid}"
        match = following_verify.observed(
            folder, name, valid, tuple(item["at"].tolist()), 13 + i
        )
        if match is None:
            if k in lookup:
                raise ValueError("Missing prior scan")
            continue
        _, digest, truth = match
        if digest != lookup[k]:
            raise ValueError("Prior radar comparison changed")
        actual[i] = truth
        measures = scoring.single(item, truth)
        if not np.allclose(
            measures["scores"][0], controls[name, valid, h], atol=1e-5, rtol=1e-9
        ):
            raise ValueError("Failed to reproduce control")
        summary.append(measures)
    for i, j in scoring.SPANS:
        if i in actual and j in actual:
            steps.append(scoring.pair(window[i], window[j], actual[i], actual[j]))


def finish(folder: Path, summary: list, steps: list, meta: dict) -> dict:
    if len(summary) != 17560 or len(steps) != 17430:
        raise ValueError("Wrong number of valid scans or changes")
    data = scoring.pack(summary) | scoring.pack(steps, "pair_")
    out = folder.with_suffix(".npz")
    with out.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta, sort_keys=True), **data)
    results = scoring.card(data)
    results["summary"]["decision"] = "opened dates, development only"
    result = {
        "record": meta,
        "digest": sha(out),
        "scores": results,
        "by_window": scoring.detail(data),
    }
    sequence_run.write(folder.with_suffix(".json"), result)
    return results


def run(root: Path, folder: Path, names: list[str], limit: int = 0) -> None:
    if (
        folder.exists()
        or len(set(names)) != len(names)
        or not 0 <= limit <= archive.SIZE
        or limit % 4
    ):
        raise ValueError("New output and unique designs required")
    store, lookup, controls = source(root)
    fit = predict.Model.open(root / "lifetime/fit/field.npz", inventory.FIELD)
    options = {name: render.options()[name] for name in names}
    manifest = {
        "study": STUDY,
        "archive": following_issue.SEAL,
        "fit": fit.tag,
        "implementations": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (render, predict, scoring, archive, following_verify)
                ),
            )
        },
    }
    folder.mkdir()
    results = {name: ([], []) for name in names}
    t = time.monotonic()
    for i in range(0, limit or archive.SIZE, archive.BATCH):
        for rows in store.batch(i):
            states = [render.Frame.patch(x, fit, False) for x in rows]
            for name, rule in options.items():
                frames = [frame(x, s, rule) for x, s in zip(rows, states, strict=True)]
                compare(frames, root / "following", lookup, *results[name], controls)
        if i % 200 == 0 or i + 4 == (limit or archive.SIZE):
            LOG.info("%d paths in %.1fs", i + 4, time.monotonic() - t)
    if limit:
        return
    for name in names:
        card = finish(folder / name, *results[name], manifest | {"rule": name})
        scores = card["late"]
        LOG.info(
            "%s FSS %.5f, separation %.4f %.4f, issues %s",
            name,
            scores["thresholds"]["20"]["fss33"]["change"],
            scores["movement20"]["separation"]["change"],
            scores["two_hour20"]["separation"]["change"],
            card["summary"]["failed"],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--options", nargs="+", default=["timed", "area", "selective"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    run(args.root, args.out, args.options, args.limit)
