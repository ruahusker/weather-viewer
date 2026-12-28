"""Reproduce the two decision alternatives without accessing any truth grids.

Generate the r29a and matched fixed maps for training and daily development.
Only issue-time forecasts are consumed. Compare both code paths on a complete
archived batch, including the actual hard-threshold decisions.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import PINS, SHARP
from scripts.fart_storm import archive, cases, reference, weather
from scripts.fart_unified import (
    allocation,
    arrays,
    blend,
    budget,
    compare,
    crossfit,
    draft,
    forecast,
    native,
    satellite,
    tendency,
    train,
    transfer,
)

LOG = logging.getLogger(__name__)
DEVELOPMENT = "b364151fac58084bb5098ee616be0fb038f0f7b514f7b6f469318df5ed8a572d"
PROBES = "0bcf2085e1c73595b36d2020fdc930555493c3dac18b2abed67e6fca9a1300e6"
FIXED = "611684f8f2ac9f74b57cf10823b1bca38d9475e1ef08be37a0d9f879aa88b3ea"


class Excluded:
    """Load out-of-year probability forecasts in exactly the original issue order."""

    def __init__(self, root: Path, pin: str) -> None:
        folder = root / "unified" / "train" / "excluded"
        index = archive.read(folder / "receipt.json", pin)
        meta = archive.read(folder / "method.json", index["method"])
        if (
            meta["program"] != digest(Path(crossfit.__file__))
            or meta["gap"] != crossfit.GAP
            or sorted(map(int, index["files"])) != list(crossfit.YEARS)
        ):
            raise ValueError("Unexpected training procedure")
        self.data = {}
        for year in crossfit.YEARS:
            rec = archive.read(folder / f"{year}.json", index["files"][str(year)])
            path = folder / f"{year}.npz"
            if (
                rec["method"] != index["method"]
                or rec["excluded"] != year
                or year in rec["used"]
                or 2024 in rec["used"]
                or digest(path) != rec["output"]
            ):
                raise ValueError("Training row used own verification year")
            with np.load(path, allow_pickle=False) as z:
                p, s, h, t = z["p"], z["site"], z["lead"], z["issue"]
                forecast.check(p)
                if (
                    int(z["excluded"]) != year
                    or str(z["method"]) != index["method"]
                    or len(p) != rec["prediction"]
                ):
                    raise ValueError("Wrong output")
                for issue in np.unique(t):
                    ix = np.flatnonzero(t == issue)
                    if (
                        int(issue) in self.data
                        or arrays.training_split(int(issue), h[ix]) != year
                    ):
                        raise ValueError("Overlapping or invalid years")
                    self.data[int(issue)] = (s[ix], h[ix], p[ix])
        if sum(len(v[0]) for v in self.data.values()) != index["total"]:
            raise ValueError("Incomplete forecast series")

    def get(self, t: int, s: np.ndarray, h: np.ndarray) -> np.ndarray:
        site, leads, p = self.data[t]
        if not np.array_equal(site, s) or not np.array_equal(leads, h):
            raise ValueError("Misaligned guidance")
        return p.astype("f")


class Existing:
    def __init__(self, root: Path, group: str) -> None:
        self.folder = train.folder(root, "pairs-matched") / group
        pin = {"development": DEVELOPMENT, "extra": PROBES}[group]
        self.rec, meta = draft.check_forecasts(self.folder, pin, group)
        self.member = meta["arms"].index("observed-3")

    def get(self, t: int, s: np.ndarray, h: np.ndarray) -> np.ndarray:
        (site, leads), p = arrays.read_file(self.folder, self.rec, t, "p")
        ix = leads >= 13
        if not np.array_equal(s, site[ix]) or not np.array_equal(h, leads[ix]):
            raise ValueError("Different probability dates")
        p = p[ix, self.member].astype("f")
        forecast.check(p)
        return p


def draw(
    net: replay.Generator,
    t: int,
    h: np.ndarray,
    w: np.ndarray,
    noise: np.ndarray,
    mask: np.ndarray,
    p: np.ndarray,
    x: np.ndarray,
) -> tuple:
    n = len(h)
    if (
        noise.shape != (n, 128, 128)
        or mask.shape != noise.shape
        or w.shape != (*mask.shape, 14)
        or x.shape[:3] != (n, 32, 32)
        or p.shape != (n, 32, 32, len(forecast.NAMES))
        or mask.dtype != bool
    ):
        raise ValueError("Unaligned raster inputs")
    base = np.empty_like(noise, dtype="f")
    for i in range(0, n, reference.BATCH):
        sl = slice(i, i + reference.BATCH)
        contexts = [
            reference.context(row.astype("f"), t, int(hour))
            for row, hour in zip(w[sl], h[sl], strict=True)
        ]
        channels, aux = zip(*contexts, strict=True)
        fields = net.apply(channels, aux, noise[sl])
        base[sl] = np.where(mask[sl], fields, gen.CLEAR_DBZ)
        for row, (_, support) in zip(base[sl], channels, strict=True):
            if np.any(row[support[0] <= 0] >= 5):
                raise ValueError("Invalid control support")
    alt = draft.execute(net, t, h, p, w, noise, mask, base)
    expanded = [draft.expand(r, ok) for r, ok in zip(p, mask, strict=True)]
    q = np.stack([draft.guidance(v)[0] for v in expanded])
    area = mask.reshape(-1, 32, 4, 32, 4).mean((2, 4), dtype="f")
    prob = np.stack(
        [
            compare.enlarge(a * row[..., 1]) / np.maximum(compare.enlarge(a), 0.01)
            for a, row in zip(area, p, strict=True)
        ]
    )
    prob = np.where(mask, prob, 0).clip(0, 1)
    m = tendency.render_field(
        base,
        alt,
        q,
        budget.coverage(base, mask, 5.0),
        tendency.support(x),
        mask,
        h,
        "trend",
    )
    fixed, _ = allocation.resolve(
        base, m, prob, allocation.regional(prob, mask), mask, h, "fixed"
    )
    guard = (base >= 35) | (~mask) | (h[:, None, None] <= 15)
    if (
        not np.isfinite(fixed).all()
        or not np.array_equal(base[guard], fixed[guard])
        or not np.array_equal(base >= 35, fixed >= 35)
    ):
        raise ValueError("Unprotected changes")
    return base, fixed


def proof(root: Path, net: replay.Generator) -> list:
    trial = transfer.Fixed(root, "extra", FIXED)
    ref = compare.Reference(root, "extra")
    plan = satellite.PLANS["extra"]
    controls = archive.complete(root, ref.info, plan, "weather", draft.WEATHER["extra"])
    guidance = Existing(root, "extra")
    data = arrays.Forecasts(root, "extra")
    results = []
    for t in cases.launches(ref.info)[:2]:
        path, _, _ = archive.check(root, ref.info, plan, t, "weather", controls[str(t)])
        s, h, b, m, mask = trial.get(t)
        p = guidance.get(t, s, h)
        scene = data.get(t)
        if not np.array_equal(scene.sites, s) or not np.array_equal(scene.leads, h):
            raise ValueError("Wrong proof roster")
        with np.load(path, allow_pickle=False) as z:
            w = z["weather"].reshape(-1, 128, 128, 14)
            noise = z["noise"].reshape(-1, 128, 128)
        # Check a batch with visible changes and a second one at a later lead.
        edits = ((b >= 20) != (m >= 20)).reshape(len(b), -1).sum(1)
        starts = sorted(
            {
                int(edits.argmax()) // reference.BATCH * reference.BATCH,
                len(b) // reference.BATCH * reference.BATCH - reference.BATCH,
            }
        )
        for i in starts:
            sl = slice(i, i + reference.BATCH)
            old, new = draw(
                net, t, h[sl], w[sl], noise[sl], mask[sl], p[sl], scene.data[sl]
            )
            if not np.array_equal(b[sl], old) or not np.array_equal(m[sl], new):
                raise ValueError(
                    f"Map replay changed {t} {i} max {np.max(np.abs(b[sl] - old))}, {np.max(np.abs(m[sl] - new))}"
                )
            results.append([int(t), i, len(old), int(edits[sl].sum())])
    if sum(row[3] for row in results) == 0:
        raise ValueError("No changed decisions in proof")
    return results


def run(root: Path, group: str, pin: str | None, excluded: str | None) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if (
        digest(Path(gen.__file__)) != weather.GEN
        or digest(SHARP / "manifest.json") != PINS[SHARP]
    ):
        raise ValueError("Changed generator")
    net = replay.Generator("mps")
    checks = proof(root, net)
    LOG.info(
        "Reproduced %d maps with %d changed 20 dBZ decisions",
        sum(x[2] for x in checks),
        sum(x[3] for x in checks),
    )
    if group == "proof":
        return
    if not pin or (group == "train") != bool(excluded):
        raise ValueError("Need archive and training pins")
    folder = root / "unified" / group
    data = arrays.Forecasts(root, group)
    pairs = native.roster(root, group)
    home = folder / "native"
    rec = archive.read(home / "receipt.json", pin)
    meta = archive.read(home / "method.json", rec["method"])
    if (
        meta["native"] != digest(Path(native.__file__))
        or meta["group"] != group
        or set(map(int, rec["files"])) != set(pairs)
    ):
        raise ValueError("Different weather calendar")
    forecasts = Excluded(root, excluded) if excluded else Existing(root, group)
    out = folder / "decisions"
    out.mkdir(exist_ok=True)
    method = freeze(
        out / "method.json",
        {
            "group": group,
            "code": digest(Path(__file__)),
            "proof": checks,
            "torch": str(torch.__version__),
            "origin": pin,
            "guidance": excluded or DEVELOPMENT,
            "reference": cases.REF,
            "generator": weather.GEN,
            "weights": PINS[SHARP],
            "source": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    allocation,
                    arrays,
                    blend,
                    budget,
                    tendency,
                    draft,
                    reference,
                    replay,
                )
            },
        },
    )
    start = time.monotonic()
    files = {}
    counts = np.zeros(4, np.int64)
    for j, (t, row) in enumerate(pairs.items(), 1):
        path = home / f"{t}.npz"
        if digest(path) != rec["files"][str(t)]:
            raise ValueError("Unregistered weather")
        s, h = map(np.asarray, zip(*row, strict=True))
        dest = out / f"{t}.npz"
        if not dest.exists():
            if shutil.disk_usage(root).free < 24 * 2**30:
                raise RuntimeError("Storage pressure")
            scene = data.get(t)
            ix = arrays.same_year(t, scene.leads) & (scene.leads >= 13)
            if not np.array_equal(scene.sites[ix], s) or not np.array_equal(
                scene.leads[ix], h
            ):
                raise ValueError("Atmospheric context changed")
            p = forecasts.get(t, s, h)
            with np.load(path, allow_pickle=False) as z:
                native.validate(z, t, row, rec["method"])
                mask = z["mask"]
                b, m = draw(
                    net, t, h, z["weather"], z["noise"], mask, p, scene.data[ix]
                )
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    method=method,
                    issue=t,
                    site=s,
                    lead=h,
                    base=b,
                    fixed=m,
                    mask=mask,
                    p=p.astype("f2"),
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            if (
                str(z["method"]) != method
                or int(z["issue"]) != t
                or not np.array_equal(z["site"], s)
                or not np.array_equal(z["lead"], h)
            ):
                raise ValueError("Inconsistent drawing")
            old = z["base"] >= 20
            new = z["fixed"] >= 20
            counts += np.array(
                [len(row), old.sum(), (new & ~old).sum(), (old & ~new).sum()]
            )
        files[str(t)] = digest(dest)
        if j in (1, 10, len(pairs)) or j % 50 == 0:
            LOG.info(
                "Ready %s %d/%d counts %s %.1fs",
                group,
                j,
                len(pairs),
                counts.tolist(),
                time.monotonic() - start,
            )
    LOG.info(
        "Choices %s",
        freeze(
            out / "receipt.json",
            {"method": method, "files": files, "counts": counts.tolist()},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=(*native.GROUPS, "proof"))
    parser.add_argument("--weather")
    parser.add_argument("--excluded")
    a = parser.parse_args()
    run(a.root, a.group, a.weather, a.excluded)
