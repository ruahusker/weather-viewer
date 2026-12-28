"""Issue final-hour wind alternatives on known forecasts, then score separately.

The preceding forecast is fixed. Preserve each scene's forecast histogram
within each initial group. No observations enter the forecast or its budget.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, physics
from scripts.fart_unified import (
    arrays,
    compare,
    parcel,
    satellite,
    supply,
    supply_extent,
    timing_paths,
    timing_skill,
    window_maps,
)
from scripts.fart_unified import component_effect as effect
from scripts.fart_unified import continuation_end as end

LOG = logging.getLogger(__name__)
ARMS = ("centered", "fixed", "reverse", "wind", "only", "forward", "both")
START = 36


def arrange(values: np.ndarray, scores: np.ndarray, only: bool = False) -> np.ndarray:
    """Sort candidate intensities by their new rank, with stable ties."""
    if (
        values.ndim != 1
        or values.shape != scores.shape
        or not np.isfinite(values).all()
        or not np.all((scores >= 0) & (scores <= 1))
        or np.any((values < 5) | (values >= 35))
    ):
        raise ValueError("Preserve protected radar intensities")
    if len(values) < 2 or (values >= 20).all() or (values < 20).all():
        return values.copy()
    order = rankdata(scores, method="average")
    if not only:
        order += rankdata(values, method="average")
    ix = np.lexsort((values, order))
    y = np.empty_like(values)
    y[ix] = np.sort(values)
    return y


def project(
    h: int, b: np.ndarray, c: np.ndarray, mask: np.ndarray, pred: tuple
) -> np.ndarray:
    ids, areas, x = pred
    if (
        not 15 <= h <= 60
        or b.shape != (2, 128, 128)
        or b.shape != c.shape
        or mask.shape != c.shape[1:]
        or mask.dtype != bool
        or not np.isfinite(b).all()
        or not np.isfinite(c).all()
        or not np.array_equal(ids, np.flatnonzero(mask & (c[0] >= 20)))
        or areas.shape != (4, len(ids))
        or areas.dtype != bool
        or x.shape != (len(ids), 4)
        or not np.isfinite(x).all()
        or not np.array_equal(x[:, 0], c[1].ravel()[ids])
        or np.any(areas[1] & ~areas[2])
    ):
        raise ValueError("Unmatched earlier forecasts")
    out = np.repeat(c[1, None], len(ARMS), axis=0)
    if h < START or not len(ids):
        return out
    visible = (x[:, 0] >= 5) & (x[:, 0] < 35)
    common = b[0].ravel()[ids] >= 20
    for j, (area, rank) in enumerate(
        ((1, 1), (1, 3), (1, 2), (1, 2), (2, 2), (2, 2)), 1
    ):
        used = visible & areas[area]
        for group in (common, ~common) if ARMS[j] == "both" else (common,):
            valid = used & group
            out[j].flat[ids[valid]] = arrange(
                x[valid, 0], x[valid, rank], ARMS[j] == "only"
            )
    return out


def last(
    x, wind: np.ndarray, known: np.ndarray, at: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    n = len(x.h) // 3
    if (
        len(x.h) != 3 * n
        or not n
        or (np.diff(x.h.reshape(n, 3), axis=1) != 1).any()
        or (x.s.reshape(n, 3) != x.s[::3, None]).any()
        or not np.array_equal(x.mask, x.mask[::3].repeat(3, axis=0))
        or wind.shape != (n, 3, parcel.SIZE, parcel.SIZE, 2)
    ):
        raise ValueError("Unaligned triples")
    x.validate(x.m)
    frames = []
    for i, j in enumerate(range(2, len(x.h), 3)):
        if x.h[j] < START:
            frames.append(np.repeat(x.m[j, None], len(ARMS), axis=0))
            continue
        b, c, mask = x.b[[j - 2, j]], x.m[[j - 2, j]], x.mask[j]
        pred = supply_extent.predict(b, c, mask, wind[i], known[i], at[i], offset[i])
        frames.append(project(int(x.h[j]), b, c, mask, pred))
    out = np.stack(frames)
    original = x.m[2::3]
    if (
        not np.array_equal(out[:, 0], original)
        or np.any((out >= 5) != (original[:, None] >= 5))
        or np.any((out >= 35) != (original[:, None] >= 35))
        or np.any(
            (out != original[:, None])
            & ((original[:, None] >= 35) | ~x.mask[2::3, None])
        )
        or np.any((out >= 20).sum((2, 3)) != (original >= 20).sum((1, 2))[:, None])
    ):
        raise ValueError("Changed protected forecasts")
    return out


def method(group: str, pin: str) -> dict:
    if group not in ("fit", "extra"):
        raise ValueError("Historical physics only")
    return {
        "code": digest(Path(__file__)),
        "group": group,
        "physics": pin,
        "control": compare.CONTROLS[group],
        "gentle": timing_paths.CENTER[group],
        "start": START,
        "arms": list(ARMS),
        "modules": {
            m.__name__: digest(Path(m.__file__))
            for m in (end, effect, physics, supply, supply_extent, parcel, timing_skill)
        },
    }


def folder(root: Path, group: str) -> Path:
    return root / "unified" / "forcing" / group / "supply-forecasts"


def issue(root: Path, g: str, pin: str) -> None:
    ref = compare.Reference(root, g)
    src = window_maps.folder(root, g, "centered")
    meta = archive.read(src / "receipt.json", timing_paths.CENTER[g])
    records = archive.complete(root, ref.info, satellite.PLANS[g], "physics", pin)
    if set(records) != set(meta["files"]):
        raise ValueError("Mismatched issues")
    dest = folder(root, g)
    dest.mkdir(parents=True, exist_ok=True)
    sig = freeze(dest / "method.json", method(g, pin))
    n = 0
    files = {}
    counts = np.zeros(len(ARMS), dtype="i8")
    for k in sorted(records):
        t = int(k)
        x = end.parent(root, g, t, meta, src, ref)
        if arrays.training_split(t, x.h) != (2024 if g == "extra" else 2025):
            raise ValueError("Changed year")
        path, _, m = archive.check(
            root, ref.info, satellite.PLANS[g], t, "physics", records[k]
        )
        with np.load(path, allow_pickle=False) as a:
            archive.aligned(a, ref.info, t, m)
            if not np.array_equal(a["site"], x.s[::3]) or not np.array_equal(
                a["lead"], x.h[::3]
            ):
                raise ValueError("Changed site or lead")
            values = last(
                x,
                a["x"][:, -3:, ..., supply.WIND].astype("f"),
                a["mask"],
                a["at"],
                a["offset"],
            )
        fp = dest / f"{t}.npz"
        if not fp.exists():
            with fp.with_suffix(".part").open("wb") as fh:
                np.savez_compressed(
                    fh, issue=t, method=sig, lead=x.h[2::3], site=x.s[2::3], maps=values
                )
            fp.with_suffix(".part").replace(fp)
        with np.load(fp, allow_pickle=False) as a:
            if (
                str(a["method"]) != sig
                or int(a["issue"]) != t
                or not np.array_equal(a["maps"], values)
                or not np.array_equal(a["site"], x.s[2::3])
                or not np.array_equal(a["lead"], x.h[2::3])
            ):
                raise ValueError("Forecast changed")
        n += len(values)
        counts += ((values >= 20) & (values[:, :1] < 20)).sum((0, 2, 3))
        files[k] = digest(fp)
        if len(files) % 4 == 0:
            LOG.info("%s issued %s/%s", g, len(files), len(records))
    if n != end.COUNTS[g]:
        raise ValueError("Calendar incomplete")
    LOG.info("Changed %s", counts.tolist())
    LOG.info(
        "Forecast %s",
        freeze(
            dest / "receipt.json",
            {"method": sig, "files": files, "n": n, "in": counts.tolist()},
        ),
    )


def verify(root: Path, g: str, pin: str) -> None:
    dest = folder(root, g)
    rec = archive.read(dest / "receipt.json", pin)
    why = archive.read(dest / "method.json", rec["method"])
    if why != method(g, why["physics"]):
        raise ValueError("Mismatched forecasts")
    times = []
    moves = []
    skills = []
    against = []
    seen = set()
    total = 0
    rows, card = timing_skill.read(root, g)
    for t, h, y, b, c in rows:
        path = dest / f"{t}.npz"
        if str(t) in seen or digest(path) != rec["files"][str(t)]:
            raise ValueError("Changed forecast")
        seen.add(str(t))
        with np.load(path, allow_pickle=False) as f:
            m = f["maps"]
            if (
                int(f["issue"]) != t
                or str(f["method"]) != rec["method"]
                or not np.array_equal(f["lead"], h[2::3])
                or not np.array_equal(m[:, 0], c[2::3])
            ):
                raise ValueError("Different endpoints")
        total += len(m)
        for i, j in enumerate(range(2, len(h), 3)):
            if h[j] < START:
                if (m[i] != c[j]).any():
                    raise ValueError("Early forecast changed")
                continue
            times.append(t)
            skills.append([effect.terms(y[j], b[j], c[j], v) for v in m[i]])
            against.append([effect.terms(y[j], b[j], b[j], v) for v in m[i]])
            sl = slice(j - 2, j + 1)
            moves.append([end.coverage(y[sl], b[sl], c[sl], v) for v in m[i]])
    if seen != set(rec["files"]) or total != rec["n"] or total != end.COUNTS[g]:
        raise ValueError("Missing frames")
    a, move, t = np.stack(skills), np.stack(moves), np.array(times)
    summary = {k: end.summary(a[:, i], move[:, i], t) for i, k in enumerate(ARMS)}
    # Placement uses gentle as reference. Timing holds the r29a baseline fixed.
    for k, field in (("stale", "clear"), ("retained", "continue")):
        r = summary["centered"]["2"]["common"]
        ref = card["late"]["two_hour20"][k]
        if r[field] != ref["eligible"] or abs(r[k]["change"] - ref["change"]) > 1e-9:
            raise ValueError("Timing did not reproduce")
    against = np.stack(against)
    result = {
        "forecast": pin,
        "labels": arrays.OUTCOMES[g],
        "timing_vs_r29a_and_placement_vs_gentle": summary,
        "placement_vs_r29a": {
            k: effect.describe(against[:, i], t) for i, k in enumerate(ARMS)
        },
    }
    LOG.info("Comparison %s", freeze(dest / "report.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("extra", "fit"))
    flags = p.add_mutually_exclusive_group(required=True)
    flags.add_argument("--issue")
    flags.add_argument("--verify")
    args = p.parse_args()
    if args.issue:
        issue(args.root, args.group, args.issue)
    else:
        verify(args.root, args.group, args.verify)
