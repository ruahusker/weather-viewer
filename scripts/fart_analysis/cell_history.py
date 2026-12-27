"""Export launch-time features only for the 3 km cell-placement test.

Select saved radar and satellite channels explicitly. Never read the verifying
arrays. Cross-check issue, lead, grid order, context and original input hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import echo_environment as env
from pipeline.plains import echo_examples, echo_scores, storm_features
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import tracked_cases as replay

LOG = logging.getLogger(__name__)
SAMPLES = ("development", "v1", "check")
# Composite, coverage, 33 km mean, base change and its support for each view.
RADAR = (0, 1, 3, 22, 24, 25, 26, 28, 47, 49, 90, 91, 92, 93, 94)
# IR, WV, broad cold fraction, track-corrected IR and WV cooling, coverage.
SKY = (0, 1, 9, 10, 11, 15)


def select(features: np.ndarray, x: np.ndarray) -> np.ndarray:
    if (
        features.shape != (len(x), 98)
        or x.shape != (len(x), 74)
        or storm_features.RADAR_CHANNELS != 25
        or env.AIR != 42
        or env.SKY != 16
    ):
        raise ValueError("Unexpected channel schema")
    a = features[:, RADAR].astype("f")
    a[:, [0, 2, 5, 7]] /= 30
    a[:, [3, 8]] /= 8
    a[:, 10:14] /= 6
    z = np.column_stack((a, *(x[:, np.array(SKY) + offset] for offset in (42, 58))))
    if not np.isfinite(z).all():
        raise ValueError("Missing forecast fields")
    return z.clip(-6, 6).astype("f2")


def day_files(part: str, info: tuple, folder: Path, identity: str) -> dict:
    day, t, h, path, context = info
    with np.load(path, allow_pickle=False) as z:
        if (
            int(z["day"]),
            int(z["issue"]),
            int(z["lead"]),
            str(z["context"]),
            int(z["version"]),
        ) != (day, t, h, context, env.VERSION):
            raise ValueError("Wrong sky issue")
        x = z["x"]
        rows, cols = z["rows"], z["cols"]
        names = z["sites"].tolist()
        sizes = z["sizes"]
        cases = str(z["cases"])
    if (
        len(names) != len(set(names))
        or len(x) != sum(sizes)
        or len(names) != len(sizes)
    ):
        raise ValueError("Sky geometry changed")
    blocks = list(echo_scores.slices(sizes))
    parts = hashlib.sha256()
    files = {}
    for f in replay.sources(part, day):
        with np.load(f, allow_pickle=False) as src:
            site = str(src["site"])
            if part == "development" and site in echo_examples.COAST:
                continue
            if (
                names[len(files)],
                int(src["issue"]),
                int(src["lead"]),
                str(src["context"]),
            ) != (site, t, h, context):
                raise ValueError("Wrong radar issue")
            sl = blocks[len(files)]
            if not np.array_equal(src["rows"], rows[sl]) or not np.array_equal(
                src["cols"], cols[sl]
            ):
                raise ValueError("Unaligned pixel order")
            v = select(src["features"], x[sl])
        parts.update(digest(f).encode())
        out = folder / f"{day}-{site}.npz"
        if not out.exists():
            with out.with_suffix(".temp").open("wb") as f:
                np.savez_compressed(
                    f,
                    day=day,
                    site=site,
                    issue=t,
                    lead=h,
                    rows=rows[sl],
                    cols=cols[sl],
                    values=v,
                    identity=identity,
                )
            out.with_suffix(".temp").replace(out)
        with np.load(out, allow_pickle=False) as q:
            if (
                str(q["identity"]) != identity
                or not np.array_equal(q["values"], v)
                or not np.array_equal(q["rows"], rows[sl])
                or not np.array_equal(q["cols"], cols[sl])
            ):
                raise ValueError("Stale launch features")
        files[out.name] = digest(out)
    if parts.hexdigest() != cases or len(files) != len(names):
        raise ValueError("Radar archive differs")
    return files


def run(root: Path, parts: list[str]) -> None:
    folder = root / "histories"
    folder.mkdir(exist_ok=True)
    code = freeze(
        folder / "method.json",
        {
            "code": digest(Path(__file__)),
            "radar": RADAR,
            "sky": SKY,
            "environment": digest(Path(env.__file__)),
            "tracked": digest(Path(replay.__file__)),
        },
    )
    for part in parts:
        dest = folder / part
        dest.mkdir(exist_ok=True)
        files = {}
        for i, info in enumerate(replay.inputs(part)):
            records = day_files(part, info, dest, code)
            if records.keys() & files.keys():
                raise ValueError("Duplicate site and date")
            files.update(records)
            if i % 50 == 0:
                LOG.info("%s %d dates %d patches", part, i + 1, len(files))
        if not files:
            raise ValueError("No issue dates")
        LOG.info(
            "%s %d %s",
            part,
            len(files),
            freeze(dest / "receipt.json", {"code": code, "files": files}),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=SAMPLES)
    a = p.parse_args()
    run(a.root, a.parts)
