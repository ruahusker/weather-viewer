"""Re-score 20 dBZ only on alternate native-gate masks, with fixed forecasts.

Nothing in this program trains a model or changes the original radar target.
The evaluator sees a binary 20 dBZ event and the original missing mask. Other
intensities are deliberately absent from this diagnostic.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, evaluation, score
from scripts.fart_unified import (
    arrays,
    dry_diagnosis,
    scene_audit,
    trio_score,
    window_maps,
)
from scripts.fart_unified import polar_fields as fields
from scripts.fart_unified import surface_witness as ground

LOG = logging.getLogger(__name__)
HITS = {
    "fit": "efa2660f2cd8d61547bb91ca8af2b68e05aaed94f8a923f79e91bb0e50723969",
    "extra": "802c5798fa153e9bc21effbbf413a42afa0947c8cd28382dcc51d8094d6eeb66",
}
TESTS = fields.hits.TESTS
STATIONS = {
    "extra": "920787d1643330c3309d8e4c98c076275415b7cac29d45add68541f46480dd72",
    "fit": "b5de5162d61154f78882a6d602121466e43d1bddb0f967607bc3d5a5b2dee6f0",
}


class Masks:
    def __init__(self, root: Path, g: str, pin: str):
        self.path = fields.folder(root, g)
        self.rec = archive.read(self.path / "receipt.json", pin)
        if archive.read(self.path / "method.json", self.rec["method"]) != fields.method(
            g
        ):
            raise ValueError("Changed sensitivity protocol")
        self.used = set()
        self.visited = set()
        self.measured = 0
        self.requested = 0

    def get(self, site: str, when: int, y: np.ndarray) -> np.ndarray:
        key = f"{site}-{when}"
        if key in self.visited or np.isinf(y).any() or y.shape != (128, 128):
            raise ValueError("Repeated or invalid observation")
        self.visited.add(key)
        self.requested += 1
        self.measured += int(np.isfinite(y).any())
        if not (y >= 20).any():
            return np.zeros((len(TESTS), *y.shape), bool)
        self.used.add(key)
        f = self.path / (key + ".npz")
        if digest(f) != self.rec["files"][key]:
            raise ValueError("Different quality fields")
        return fields.read(f, key, self.rec["method"], y.astype("f"))

    def validate(self) -> None:
        if (
            self.used != set(self.rec["files"])
            or self.requested != self.rec["requested"]
            or self.measured != self.rec["measured"]
        ):
            raise ValueError("Partial quality comparison")


def extract(result: dict) -> dict:
    return {
        **{
            k: result[k]
            for k in (
                "frames",
                "weeks",
                "sites",
                "windows",
                "movement20",
                "two_hour20",
                "equal_area20",
                "weather_support",
            )
        },
        "twenty": result["thresholds"]["20"],
    }


def verify(issued: dict, measured: dict, previous: dict | None) -> None:
    """First reproduce both original maps and all available direct-hit counts."""
    if extract(issued["late"]) != measured["original"]:
        raise ValueError("Re-evaluation disagrees with the signed original scores")
    for name, r in measured.items():
        counts = r["twenty"]["counts"]
        for key in ("measured", "predicted_echo"):
            if counts[key] != measured["original"]["twenty"]["counts"][key]:
                raise ValueError("A measured mask or forecast changed")
        if previous is not None:
            old = previous["overall"][name]
            if counts["hit"] != [old[k]["hits"] for k in ("r29a", "candidate")]:
                raise ValueError("New masks disagree with hit-only screen")


def stations(
    ground_data: ground.Ground, t: int, center: tuple, valid: np.ndarray
) -> list:
    sites, u, v, values = ground_data.reports(t, center)
    return [
        (int(sid), r, c, z)
        for sid, r, c, z in zip(sites, u, v, values, strict=True)
        if valid[r, c]
    ]


def corroborate(rows: dict, totals: np.ndarray, support: np.ndarray) -> None:
    """Same closest-antenna station-hour assignment as surface_witness."""
    for _, (b, m, dry, measured, flags, obs) in rows.values():
        if measured.shape != (5, 5) or not measured.all():
            continue
        support += obs
        for j, event in enumerate(flags):
            subset = ground.flags(b, m, 20 * event, dry)
            totals[j] += subset[:, None] & obs[None]


def collect(root: Path, g: str, pin: str, other: tuple[str, str] | None = None) -> str:
    use = Masks(root, g, pin)
    data = scene_audit.Calendar(root, g)
    ground_data = ground.Ground(g)
    centers = data.reader.ref.info["centers"]
    name = dry_diagnosis.CONTROL
    maps = dry_diagnosis.PINS[g]
    original = data.scores
    previous = None
    if other:
        name = "label90"
        maps, report = other
        path = window_maps.folder(root, g, name)
        meta = archive.read(path / "receipt.json", maps)
        original = archive.read(path / "report.json", report)
        policy = archive.read(path / "verification/method.json", original["signature"])
        if (
            policy["maps"] != maps
            or policy["labels"] != arrays.OUTCOMES[g]
            or set(meta["files"]) != set(data.rec["files"])
        ):
            raise ValueError("Unexpected alternative")
    else:
        report = scene_audit.SCORES[g]
        previous = archive.read(root / f"unified/qc/hits-{g}/report.json", HITS[g])
    dest = root / "unified/qc" / ("rescore-" + g + "-" + name)
    dest.mkdir(exist_ok=True, parents=True)
    sig = freeze(
        dest / "method.json",
        {
            "group": g,
            "radar": pin,
            "source": digest(Path(__file__)),
            "maps": maps,
            "report": report,
            "score": score.rules(),
            "stations": digest(ground_data.file),
            "station_code": digest(Path(ground.__file__)),
            "only": 20,
        },
    )
    frames = {k: [] for k in TESTS}
    moves = {k: [] for k in TESTS}
    nearby = np.zeros((len(TESTS), len(ground.FEATURES), len(ground.MEASURES)), "i8")
    support = np.zeros(len(ground.MEASURES), "i8")
    used = set()
    for idx, t in enumerate(data.reader.issues, 1):
        row, dry, y, _, _ = data.data(t)
        if other:
            row.m = trio_score.additional(path, meta, t, row)
        sites = {}
        for i in range(0, len(row.h), 3):
            h = int(row.h[i])
            if h < 36:
                if h + 2 >= 36:
                    raise ValueError("Split verification window")
                continue
            s = str(row.s[i])
            sl = slice(i, i + 3)
            maps3 = np.stack([row.b[sl], row.m[sl]], axis=1)
            labels = []
            for j in range(i, i + 3):
                valid = np.isfinite(y[j])
                clock = t + int(row.h[j])
                current = use.get(s, clock, y[j])
                labels.append(np.where(valid, 20.0 * current, np.nan).astype("f"))
                for sid, r, c, z in stations(ground_data, clock, centers[s], valid):
                    k = sid, clock
                    rank = ground.proximity(r, c, s)
                    if k in sites and sites[k][0] <= rank:
                        continue
                    f = (slice(r - 2, r + 3), slice(c - 2, c + 3))
                    sites[k] = (
                        rank,
                        (
                            row.b[j][f],
                            row.m[j][f],
                            dry[j][f],
                            valid[f],
                            current[:, f[0], f[1]],
                            z,
                        ),
                    )
            for k, events in zip(TESTS, np.stack(labels, axis=1), strict=True):
                a, b = evaluation.compare(
                    events, maps3, h, t, s, np.array(centers[s]), row.mask[i], dry[sl]
                )
                frames[k].extend(a)
                moves[k].extend(b)
        if used.intersection(sites):
            raise ValueError("Station hour belongs to multiple issues")
        used.update(sites)
        corroborate(sites, nearby, support)
        LOG.info("Rechecked %s %d/%d", g, idx, len(data.reader.issues))
    use.validate()
    cards = {}
    seen = {}
    for j, k in enumerate(TESTS):
        raw = evaluation.aggregate(frames[k], moves[k])
        stats = evaluation.scoring.group(
            raw, raw["base"] >= 36, raw["pair_base"] >= 36, 8000
        )
        stats["weather_support"] = evaluation.summarize_strata(raw, raw["base"] >= 36)
        cards[k] = extract(stats)
        seen[k] = ground.table(nearby[j], support)
    verify(original, cards, previous)
    benchmark = archive.read(root / f"unified/qc/ground-v2-{g}.json", STATIONS[g])[
        "overall"
    ]["5"]
    if not other and benchmark != seen["original"]:
        raise ValueError("Changed station matching or coverage")
    for result in seen.values():
        if result["all"] != benchmark["all"] or result["base"] != benchmark["base"]:
            raise ValueError("Different ASOS sample")
    return freeze(
        dest / "report.json", {"signature": sig, "late20": cards, "asos15": seen}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("g", choices=fields.GROUPS)
    p.add_argument("pin")
    p.add_argument("--other", nargs=2)
    a = p.parse_args()
    LOG.info("Quality rescore %s", collect(a.root, a.g, a.pin, a.other))
