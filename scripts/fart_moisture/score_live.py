"""Private comparisons to measured Level II scans and reporting ASOS gauges.

A retained issued map, a generator replay from saved issuance-time fields and
a full retrospective reconstruction have different scopes. Never pool them
as independent samples. Never import this module into the forecast path.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.archive import catalog
from pipeline.plains.moisture_echo import THRESHOLDS
from pipeline.plains.observations import instant
from scripts.fart_moisture.metrics import TOTALS, Match, scores, values
from scripts.fart_moisture.truth import digest, save

LOG = logging.getLogger(__name__)
GAUGE_COLUMNS = ("sites", "wet", "flagged", "hits")
MOTION_COLUMNS = ("observed", "forecast", "hit", "cross33", "scale33")
MOTION_KINDS = ("onset", "departure")
SOURCES = ("published", "issued_fields", "reconstructed")
CLEAR = -32.0


def utc_hour(stamp: str) -> int:
    return int(
        datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC).timestamp() // 3600
    )


def station_support(ids: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Select 3 km centers within 10 km of each ASOS instrument (great-circle distance)."""
    sites = catalog()["surface"]
    lon, lat = np.deg2rad(np.array([(sites[j]["lon"], sites[j]["lat"]) for j in ids])).T
    dr, dc = np.indices((13, 13)).reshape(2, -1) - 6
    r, c = rows[:, None] + dr, cols[:, None] + dc
    if r.min() < 0 or c.min() < 0 or r.max() >= grid.HEIGHT or c.max() >= grid.WIDTH:
        raise ValueError("Station outside the national domain")
    glon, glat = grid.transform(True).transform(
        grid.LEFT + (c + 0.5) * grid.SPACING, grid.TOP - (r + 0.5) * grid.SPACING
    )
    glon, glat = np.deg2rad(glon), np.deg2rad(glat)
    ds = (
        np.sin(0.5 * (glat - lat[:, None])) ** 2
        + np.cos(glat) * np.cos(lat[:, None]) * np.sin(0.5 * (glon - lon[:, None])) ** 2
    )
    keep = (ds <= np.sin(10.0 / 12742.0) ** 2) & grid.mask()[r, c]
    if np.any(keep.sum(1) < 25) or np.any(keep.sum(1) > 45):
        raise ValueError("ASOS location mismatch")
    return np.where(keep, grid.indices()[r, c], -1)


def gauge_counts(
    fields: list[np.ndarray], near: np.ndarray, amount: np.ndarray
) -> np.ndarray:
    if (
        near.ndim != 2
        or amount.shape != (len(near),)
        or not np.isfinite(amount).all()
        or np.any(amount < 0)
        or np.any((near >= 0).sum(1) == 0)
    ):
        raise ValueError("Invalid station support")
    obs = amount >= 0.01
    counts = []
    for field in fields:
        cells = field[near]
        if not np.isfinite(cells[near >= 0]).all():
            raise ValueError("Missing station forecast")
        flag = ((cells >= 20.0) & (near >= 0)).any(1)
        counts.append([len(obs), obs.sum(), flag.sum(), np.count_nonzero(flag & obs)])
    return np.array(counts, dtype=np.int64)


@lru_cache(maxsize=1)
def domestic() -> np.ndarray:
    return grid.domestic_cells()


def image(compact: np.ndarray) -> np.ndarray:
    """Core and extended forecasts share exactly the same interior cell centers."""
    if compact.shape != (int(grid.mask().sum()),):
        raise ValueError("Incompatible forecast geometry")
    out = np.full(grid.core.mask().shape, np.nan, np.float32)
    out[grid.core.mask()] = compact[domestic()]
    return out


def evolution(
    then: np.ndarray,
    now: np.ndarray,
    previous: list[np.ndarray],
    current: list[np.ndarray],
) -> np.ndarray:
    """Evaluate the changes at 20 dBZ over one hour on common measured support."""
    use = np.isfinite(then) & np.isfinite(now)
    if not use.any() or len(previous) != len(current):
        raise ValueError("Mismatched observation sequence")
    n = cv2.boxFilter(
        use.astype("f"), -1, (11, 11), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    full = use & (n >= 0.90 * 121)

    def feature(start: np.ndarray, stop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (
            start.shape != then.shape
            or stop.shape != then.shape
            or not np.isfinite(start[use] + stop[use]).all()
        ):
            raise ValueError("Incomplete trajectory")
        a, b = start >= 20.0, stop >= 20.0
        flags = np.stack((~a & b, a & ~b), axis=-1) & use[..., None]
        p = cv2.boxFilter(
            flags.astype("f"),
            -1,
            (11, 11),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        return flags, p[full] / n[full, None]

    target, f = feature(then, now)

    def count(v: np.ndarray) -> np.ndarray:
        return np.count_nonzero(v, axis=(0, 1))

    rows = []
    for before, after in zip(previous, current, strict=True):
        active, p = feature(before, after)
        rows.append(
            np.stack(
                (
                    count(target),
                    count(active),
                    count(active & target),
                    2 * np.sum(p * f, axis=0, dtype=float),
                    np.sum(p * p + f * f, axis=0, dtype=float),
                ),
                axis=-1,
            )
        )
    return np.stack(rows)


@dataclass
class Frame:
    fields: list[np.ndarray]
    methods: list[str]
    source: str
    issue: str
    valid: str
    lead: int
    generated: datetime
    digest: str


def load_frame(path: Path, expected: str) -> Frame:
    """Resolve a single realization and certify issuance and observation times."""
    stamp = path.parent.name
    plan = json.loads((path.parent / "complete.json").read_bytes())
    methods = plan["methods"].copy()
    if (
        methods[0] != "r27e"
        or len(set(methods)) != len(methods)
        or plan["stamp"] != stamp
    ):
        raise ValueError("Missing control or wrong issue")
    lead = int(path.stem[1:])
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta not in plan["records"] or meta["hour"] != lead or not 13 <= lead <= 60:
            raise ValueError("Unsealed forecast frame")
        if (
            meta["valid"] != utc_hour(stamp) + lead
            or utc_hour(expected) != meta["valid"]
        ):
            raise ValueError("Wrong verifying time")
        src = "reconstructed" if plan["source"] != "issued" else "issued_fields"
        if "published" in z:
            if src != "issued_fields":
                raise ValueError("Reconstruction called a published forecast")
            src = "published"
            methods.insert(0, "published")
        fields = []
        for name in methods:
            x = z[name]
            if x.dtype != np.int16 or x.min() < -3200 or x.max() > 8500:
                raise ValueError("Unexpected reflectivity code")
            fields.append(x.astype(np.float32) / 100.0)
    ts = datetime.fromisoformat(meta["computed_at"])
    if ts.tzinfo is None or ts <= instant(utc_hour(stamp)):
        raise ValueError("Ambiguous generation time")
    return Frame(fields, methods, src, stamp, expected, lead, ts, digest(path))


def score_radar(path: Path, frame: Frame, root: Path, output: Path) -> None:
    dest = output / f"match-{frame.issue}-{frame.valid}.npz"
    forecast = [image(z) for z in frame.fields]
    with np.load(path, allow_pickle=False) as f:
        if str(f["stamp"]) != frame.valid or len(json.loads(str(f["sites"]))) < 65:
            raise ValueError("Inadequate radar coverage")
        observed = image(f["composite"])
        low = image(f["km"])
        ts = datetime.fromisoformat(str(f["measured"]))
    prev = instant(utc_hour(frame.valid) - 1).strftime("%Y%m%d%H")
    earlier = path.parent / f"radar-{prev}.npz"
    before = root / frame.issue / f"f{frame.lead - 1:02}.npz"
    flow = None
    if frame.lead > 13 and before.exists() and earlier.exists():
        pf = load_frame(before, prev)
        if pf.methods != frame.methods or pf.source != frame.source:
            raise ValueError("Forecast arms changed")
        with np.load(earlier) as f:
            if str(f["stamp"]) != prev:
                raise ValueError("Wrong previous observation")
            last = image(f["composite"])
        flow = evolution(last, observed, [image(x) for x in pf.fields], forecast)
    if ts < instant(utc_hour(frame.valid)):
        raise ValueError("Radar clock mismatch")
    provenance = {
        "issue": frame.issue,
        "valid": frame.valid,
        "lead": frame.lead,
        "generated": frame.generated.isoformat(),
        "measured": ts.isoformat(),
        "prospective": frame.generated < instant(utc_hour(frame.valid)),
        "source": frame.source,
        "radar": digest(path),
        "frame": frame.digest,
        "earlier": digest(earlier) if flow is not None else None,
        "previous_frame": pf.digest if flow is not None else None,
    }
    if dest.exists():
        with np.load(dest) as z:
            if json.loads(str(z["meta"])) == provenance:
                return
        raise ValueError("Scored inputs changed or missing preceding data")
    data = {}
    for key, y in (("composite", observed), ("low", low)):
        pair = Match(y, forecast[0])
        data[key] = np.stack([pair.score(field) for field in forecast])
        del pair
    if flow is not None:
        data["movement"] = flow
    save(
        dest,
        meta=json.dumps(provenance),
        methods=frame.methods,
        columns=TOTALS,
        levels=THRESHOLDS,
        motion=MOTION_COLUMNS,
        **data,
    )


def score_gauges(path: Path, frame: Frame, output: Path) -> None:
    dest = output / f"surface-{frame.issue}-{frame.valid}.npz"
    with np.load(path, allow_pickle=False) as f:
        if str(f["stamp"]) != frame.valid or len(f["ids"]) < 250:
            raise ValueError("Inadequate ASOS observations")
        near = station_support(f["ids"], f["rows"], f["cols"])
        counts = gauge_counts(frame.fields, near, f["amount"])
        ts = datetime.fromisoformat(str(f["measured"]))
    provenance = {
        "issue": frame.issue,
        "valid": frame.valid,
        "frame": frame.digest,
        "gauge": digest(path),
        "measured": ts.isoformat(),
    }
    if dest.exists():
        with np.load(dest) as z:
            if json.loads(str(z["meta"])) == provenance:
                return
        raise ValueError("Gauge check changed")
    save(
        dest,
        meta=json.dumps(provenance),
        methods=frame.methods,
        columns=GAUGE_COLUMNS,
        counts=counts,
    )


def fraction(n: float, d: float) -> float | None:
    return float(n / d) if d > 0 else None


def summarize(root: Path, tag: str = "report") -> dict:
    groups = {}
    cases = []
    for path in sorted(root.glob("match-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arms = z["methods"].tolist()
            if (
                tuple(z["columns"]) != TOTALS
                or tuple(z["levels"]) != THRESHOLDS
                or tuple(z["motion"]) != MOTION_COLUMNS
            ):
                raise ValueError("Score format changed")
            metrics = {
                key: z[key] for key in ("composite", "low", "movement") if key in z
            }
        gauge = path.with_name(path.name.replace("match-", "surface-"))
        if gauge.is_file():
            with np.load(gauge, allow_pickle=False) as s:
                g = json.loads(str(s["meta"]))
                if (
                    any(g[k] != meta[k] for k in ("frame", "issue", "valid"))
                    or s["methods"].tolist() != arms
                    or tuple(s["columns"]) != GAUGE_COLUMNS
                ):
                    raise ValueError("Gauge metadata mismatch")
                metrics["gauge"] = s["counts"]
        cases.append(meta)
        source = meta["source"]
        if source not in SOURCES:
            raise ValueError("Unknown source")
        for label in (
            source,
            source + "_late" if meta["lead"] >= 36 else source + "_short",
            meta["issue"],
            "valid_" + source + "_" + meta["valid"],
        ):
            group = groups.setdefault(
                label,
                {
                    "arms": arms,
                    "issue": set(),
                    "valid": set(),
                    "lead": set(),
                    "totals": {},
                    "count": {},
                    "prospective": 0,
                },
            )
            if group["arms"] != arms:
                raise ValueError("Different forecasts in one assessment")
            for k in ("issue", "valid", "lead"):
                group[k].add(meta[k])
            group["prospective"] += int(meta["prospective"])
            for k, a in metrics.items():
                group["totals"][k] = group["totals"].get(k, 0) + a
                group["count"][k] = group["count"].get(k, 0) + 1
    out = {}
    for label, group in groups.items():
        arms = group["arms"]
        section = {k: sorted(group[k]) for k in ("valid", "issue", "lead")}
        section.update(
            count=group["count"], prospective=group["prospective"], arms=arms
        )
        for name, total in group["totals"].items():
            section[name] = {}
            if name in ("composite", "low"):
                result = scores(total)
                for level, j in zip(THRESHOLDS, range(len(THRESHOLDS)), strict=True):
                    record = {}
                    for i, model in enumerate(arms):
                        line = values(result[i, j])
                        counts = {
                            k: int(v)
                            for k, v in zip(TOTALS, total[i, j], strict=True)
                            if not k.startswith(("cross", "scale"))
                        }
                        line["counts"] = counts
                        line["false_positive_rate"] = fraction(
                            counts["issued"] - counts["hits"],
                            counts["cells"] - counts["observed"],
                        )
                        record[model] = line
                    section[name][str(level)] = record
            elif name == "movement":
                for j, kind in enumerate(MOTION_KINDS):
                    section[name][kind] = {}
                    for i, model in enumerate(arms):
                        observed, forecast, hits, num, den = total[i, j]
                        section[name][kind][model] = {
                            "fss33": fraction(num, den),
                            "csi": fraction(hits, observed + forecast - hits),
                            "bias": fraction(forecast, observed),
                        }
            elif name == "gauge":
                for i, model in enumerate(arms):
                    measured, wet, flagged, hits = map(int, total[i])
                    section[name][model] = {
                        "sites": measured,
                        "wet": wet,
                        "flagged": flagged,
                        "hit": hits,
                        "csi": fraction(hits, wet + flagged - hits),
                        "detection": fraction(hits, wet),
                        "far": fraction(flagged - hits, flagged),
                    }
        out[label] = section
    report = {"cases": cases, "groups": out}
    dest = root / f"{tag}.json"
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(report, allow_nan=False, indent=1))
    tmp.replace(dest)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("truth", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--radar", nargs="+", default=[])
    p.add_argument("--gauge", nargs="+", default=[])
    p.add_argument("--issues", nargs="+")
    p.add_argument("--require-prospective", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(exist_ok=True, parents=True)
    launches = a.issues or sorted(f.parent.name for f in a.root.glob("*/complete.json"))
    for valid in sorted(set(a.radar) | set(a.gauge)):
        n = 0
        for issue in launches:
            lead = utc_hour(valid) - utc_hour(issue)
            if not 13 <= lead <= 60:
                continue
            frame = load_frame(a.root / issue / f"f{lead:02}.npz", valid)
            if a.require_prospective and frame.generated >= instant(utc_hour(valid)):
                raise ValueError("Forecast completed after valid time")
            if valid in a.radar:
                score_radar(a.truth / f"radar-{valid}.npz", frame, a.root, a.output)
            if valid in a.gauge:
                score_gauges(a.truth / f"gauge-{valid}.npz", frame, a.output)
            n += 1
        if n == 0:
            raise ValueError("No matched forecast")
    summary = summarize(a.output)
    for key in SOURCES:
        if key in summary["groups"]:
            g = summary["groups"][key]
            LOG.info(
                "%s %s %s",
                key,
                g["count"],
                {m: v["fss33"] for m, v in g["composite"]["20"].items()},
            )


if __name__ == "__main__":
    main()
