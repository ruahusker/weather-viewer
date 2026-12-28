"""Look for historical evidence of decay after a break in forecast returns.

Use original same-launch forecasts as strata. Use radar only for the final
event and, separately, to check whether the first forecast was correct.
This is a training-era association check. It never changes predicted values.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import detail_archive as history
from scripts.fart_unified import detail_fit, lagged
from scripts.fart_unified import motion_archive as later

LOG = logging.getLogger(__name__)
MOTION = "7e5882725ffe481f88025c15b692c89b0b37e28a6c4149a559c9ddc83dad18b9"
WINDOW = (36, 60)
DRAWS = 8000
COMPARISONS = ("weak", "wet")
MASKS = ("measured", "first_hit")
MATCHES = ("scene", "local", "fine")
CUT = int(np.datetime64("2024-01-01T00", "h").astype(int))


def policy() -> dict:
    return {
        "code": digest(Path(__file__)),
        "prior": detail_fit.PIN,
        "current": MOTION,
        "hours": list(WINDOW),
        "exclude": CUT,
        "comparison": list(COMPARISONS),
        "masks": list(MASKS),
        "match": list(MATCHES),
        "samples": DRAWS,
        "use": "diagnostic only",
        "source": {
            m.__name__: digest(Path(m.__file__))
            for m in (history, later, lagged, surface_scores, late_decision)
        },
    }


def cases(root: Path):
    a, b = history.home(root), later.folder(root)
    past = archive.read(a / "receipt.json", detail_fit.PIN)
    now = archive.read(b / "receipt.json", MOTION)
    if (
        archive.read(a / "method.json", past["method"]) != history.policy()
        or archive.read(b / "method.json", now["method"]) != later.method()
        or len(past["chunks"]) != len(range(0, history.STARTS, history.BATCH))
        or sorted(now["files"])
        != [f"{i:04d}.npz" for i in range(0, history.STARTS, history.BATCH)]
    ):
        raise ValueError("Training histories changed")
    total = 0
    seen = set()
    for i, stamp in enumerate(past["chunks"]):
        file = f"{i * history.BATCH:04d}.npz"
        if (
            (a / file).is_symlink()
            or (b / file).is_symlink()
            or digest(a / file) != stamp
            or digest(b / file) != now["files"][file]
        ):
            raise ValueError("Changed training file")
        t, h, s, x, y = history.read_file(a / file, past["method"])
        u, l, r, z, _, _ = later.read(b / file, now["method"])
        if not all(
            np.array_equal(v, w) for v, w in [(t, u), (h, l), (s, r)]
        ) or not np.array_equal(x[:, 0] == lagged.UNKNOWN, z == lagged.UNKNOWN):
            raise ValueError("Unpaired forecasts")
        total += len(t)
        for j in np.flatnonzero((t + h < CUT) & (h >= WINDOW[0]) & (h <= WINDOW[1])):
            key = (int(t[j]), int(h[j]), str(s[j]))
            if key in seen:
                raise ValueError("Repeated historical case")
            seen.add(key)
            yield key, x[j], z[j], y[j]
    if total != history.TOTAL or not seen:
        raise ValueError("Incomplete archived histories")


def compare(strata: np.ndarray, state: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """For each middle forecast group compare gap minus group within strata.

    Use n0*n1/(n0+n1) per matched stratum. Columns are weight, sum of
    weighted non-gap events, sum of weighted gap events and both group sizes.
    """
    if (
        strata.ndim != 1
        or strata.shape != state.shape
        or wet.shape != state.shape
        or np.any(state > 2)
        or np.any(state < 0)
        or wet.dtype != bool
    ):
        raise ValueError("Wrong matching arrays")
    _, k = np.unique(strata, return_inverse=True)
    p = k * 3 + state
    n = np.bincount(p).astype("d")
    size = ((len(n) + 2) // 3) * 3
    count = np.bincount(p, minlength=size).reshape(-1, 3).astype("d")
    wins = np.bincount(p, weights=wet.astype("d"), minlength=size).reshape(-1, 3)
    c0, c1 = count[:, :1], count[:, 1:]
    denom = np.maximum(c0 + c1, 1)
    return np.stack(
        (
            (c0 * c1 / denom).sum(0),
            (c0 * wins[:, 1:] / denom).sum(0),
            (c1 * wins[:, :1] / denom).sum(0),
            np.where(c1 > 0, c0, 0).sum(0),
            np.where(c0 > 0, c1, 0).sum(0),
        ),
        axis=-1,
    )


def scene(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> tuple:
    if (
        x.shape != (2, 128, 128)
        or z.shape != (128, 128)
        or y.shape != (3, 128, 128)
        or y.dtype != np.uint8
        or x.dtype != np.uint8
        or z.dtype != np.uint8
        or np.any(y > 2)
        or not np.array_equal(
            x != lagged.UNKNOWN, np.broadcast_to(z != lagged.UNKNOWN, x.shape)
        )
        or np.any((z == lagged.UNKNOWN) & (y > 0).any(0))
    ):
        raise ValueError("Invalid same-issue sequence")
    valid = (x[0] >= 80) & (z < 80) & (y[2] > 0)
    totals = np.zeros((len(MASKS), 3, 2), "i8")
    out = np.zeros((len(MASKS), len(MATCHES), len(COMPARISONS), 5), "d")
    for i, mask in enumerate((valid, valid & (y[0] == 2))):
        if not mask.any():
            continue
        a, b = x[:, mask]
        current = z[mask]
        state = np.searchsorted([20, 80], b, side="right")
        event = y[2, mask] == 2
        totals[i, :, 0] = np.bincount(state, minlength=3)
        totals[i, :, 1] = np.bincount(state[event], minlength=3)
        row, col = np.nonzero(mask)
        block = (row // 32) * 4 + col // 32
        band = 3 * np.searchsorted([100, 140], a, side="right") + np.searchsorted(
            [20, 60], current, side="right"
        )
        exact = a.astype("i8") // 4 * 20 + current // 4
        for j, code in enumerate((band, 16 * band + block, exact)):
            out[i, j] = compare(code, state, event)
    return totals, out


def describe(
    d: np.ndarray, group: np.ndarray, draw: np.ndarray, times: np.ndarray
) -> dict:
    sampled = late_decision.combine(d, group, draw)
    p = np.full((len(sampled), 2), np.nan)
    np.divide(sampled[:, 1:3], sampled[:, 0:1], out=p, where=sampled[:, 0:1] > 0)
    result = late_decision.paired(p)
    weeks = np.zeros((draw.shape[1], 3), "d")
    np.add.at(weeks, group, d[:, :3])
    active = weeks[:, 0] > 0
    w = weeks[active]
    result.update(
        scenes=int((d[:, 0] > 0).sum()),
        weeks=int(active.sum()),
        gap=int(sampled[0, 3]),
        control=int(sampled[0, 4]),
        weight=float(sampled[0, 0]),
    )
    if len(w) > 1:
        drop = w.sum(0) - w
        dif = (drop[:, 2] - drop[:, 1]) / drop[:, 0]
        result["without_week"] = [float(dif.min()), float(dif.max())]
        result["largest_weight"] = float(w[:, 0].max() / w[:, 0].sum())
        result["dominant_week_first"] = str(
            np.datetime64(int(times[group == int(weeks[:, 0].argmax())].min()), "h")
        )
        result["direction"] = [
            int(((w[:, 2] - w[:, 1]) * sign > 0).sum()) for sign in (-1, 1)
        ]
    return result


def study(root: Path) -> str:
    folder = history.home(root).parent / "gap"
    folder.mkdir(exist_ok=True)
    method = freeze(folder / "method.json", policy())
    samples = []
    events = []
    times = []
    for (t, h, _), x, z, y in cases(root):
        n, m = scene(x, z, y)
        samples.append(m)
        events.append(n)
        times.append(t + h)
    clock = np.array(times, "i8")
    if not len(clock) or clock.max() >= CUT:
        raise ValueError("Out of training range")
    group, draw = surface_scores.records(clock, draws=DRAWS)
    year = clock.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    if set(year) != {2020, 2021, 2022, 2023}:
        raise ValueError("Incomplete training years")
    events = np.stack(events)
    matches = np.stack(samples)
    out = {
        "method": method,
        "cases": len(samples),
        "weeks": draw.shape[1],
        "results": {},
    }
    for i, m in enumerate(MASKS):
        row = {"total": events[:, i].sum(0).tolist()}
        for j, q in enumerate(MATCHES):
            row[q] = {}
            for k, c in enumerate(COMPARISONS):
                d = matches[:, i, j, k]
                entry = describe(d, group, draw, clock)
                yearly = {}
                for yr in sorted(set(year)):
                    n, r, g, _, _ = d[year == yr].sum(0)
                    yearly[str(yr)] = None if n == 0 else float((g - r) / n)
                row[q][c] = {**entry, "years": yearly}
        out["results"][m] = row
    return freeze(folder / "receipt.json", out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Historical signal %s", study(parser.parse_args().root))
