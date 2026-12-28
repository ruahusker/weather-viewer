"""Evaluate the last frame independently, with the initial hit groups held fixed.

Two previous forecasts are present in every signed three-hour window. This
uses no estimated spinup or radar to issue a prediction. The separate reader
only scores the final decision. It cannot replace a complete release score.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    arrays,
    choices,
    compare,
    daily,
    formation_fit,
    lagged,
    region_preds,
    satellite,
    timing_paths,
    timing_skill,
    timing_stability,
    transition_inputs,
    trio_maps,
    trio_score,
    window_maps,
)
from scripts.fart_unified import component_effect as effect
from scripts.fart_unified import continuation_fit as fit
from scripts.fart_unified import continuation_maps as maps

LOG = logging.getLogger(__name__)
PINS = {
    "half": "9836447bca233401b4a9d72229735b68a67f985fb5a083e2083ed45bccc9e16a",
    "tenth": "300ef2ea9c75504defb919d2cf9ced5ae63d9a0704d0dfedc21f6a9d60803525",
    "area": "a7caa7da9f5dd2ea2c2853ba49e8002354c387c02dfede6de8cdec2cdc68eee6",
    "area-rotated": "ff8e18668cd5c459702417971ecbfa1c1ef99079933988ae7e77516303435a71",
}
ARMS = ("centered", *maps.ECHO)
COUNTS = {"extra": 1344, "fit": 2688, "triplets": 2835}
ORIGINS = ("common", "original", "additional")


def folder(root: Path, group: str) -> Path:
    return fit.folder(root, False) / "endpoints" / group


def method(group: str, pin: str) -> dict:
    return {
        "control": region_preds.TRIPLETS
        if group == "triplets"
        else compare.CONTROLS[group],
        "gentle": timing_paths.CENTER[group],
        "fit": pin,
        "program": digest(Path(__file__)),
        "arms": list(ARMS),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                maps,
                fit,
                effect,
                lagged,
                transition_inputs,
                trio_maps,
                trio_score,
            )
        },
    }


def parent(root: Path, g: str, t: int, meta: dict, home: Path, control) -> choices.Pair:
    if g == "triplets":
        path = home.parent / f"{t}.npz"
        if digest(path) != control["files"][str(t)]:
            raise ValueError("Wrong original maps")
        with np.load(path, allow_pickle=False) as z:
            pairs = list(zip(z["site"][::3], z["lead"][::3], strict=True))
            x = trio_maps.validate(z, t, control["method"], pairs)
    else:
        s, h, b, _ = control.load(t)
        valid = np.stack([transition_inputs.geography(str(k)) for k in s])
        x = choices.Pair(t, s, h, b, b, valid, np.empty((len(h), 0), "f"))
    x.m = trio_score.additional(home, meta, t, x)
    return x


def last(x: choices.Pair, model: dict) -> np.ndarray:
    """Reconstruct each pair of predecessor maps without reading another sequence."""
    if (
        len(x.s) % 3
        or not len(x.h)
        or not (x.s.reshape(-1, 3) == x.s[::3, None]).all()
        or not (np.diff(x.h.reshape(-1, 3), axis=1) == 1).all()
        or not np.array_equal(x.mask, x.mask[::3].repeat(3, 0))
    ):
        raise ValueError("Expected aligned sites and geography")
    x.validate(x.m)
    old = lagged.encode(x.b, x.mask).reshape(-1, 3, 128, 128)[:, :2]
    j = slice(2, None, 3)
    end = choices.Pair(x.t, x.s[j], x.h[j], x.b[j], x.m[j], x.mask[j], x.p[j])
    out = maps.forecasts(end, old, model, maps.ECHO)
    return np.stack([end.m, *(out[k] for k in maps.ECHO)], axis=1)


def issue(root: Path, g: str, pin: str) -> None:
    fits = fit.read(root, False, pin)
    src = window_maps.folder(root, g, "centered")
    meta = archive.read(src / "receipt.json", timing_paths.CENTER[g])
    control = (
        archive.read(src.parent / "receipt.json", region_preds.TRIPLETS)
        if g == "triplets"
        else compare.Reference(root, g)
    )
    dest = folder(root, g)
    dest.mkdir(exist_ok=True, parents=True)
    sig = freeze(dest / "method.json", method(g, pin))
    full = {}
    if g == "extra":
        for k, p in PINS.items():
            d = window_maps.folder(root, g, "stay-" + k)
            full[k] = (d, archive.read(d / "receipt.json", p))
    files = {}
    n = 0
    for key in sorted(meta["files"]):
        t = int(key)
        x = parent(root, g, t, meta, src, control)
        if arrays.training_split(t, x.h) != (2024 if g == "extra" else 2025):
            raise ValueError("Invalid year")
        model = fits[str(formation_fit.split(t)) if g == "extra" else "-1"]
        values = last(x, model)
        for k, (d, s) in full.items():
            complete = trio_score.additional(d, s, t, x)[2::3]
            if not np.array_equal(complete, values[:, ARMS.index(k)]):
                raise ValueError("Partial and full predictions differ")
        fp = dest / f"{t}.npz"
        if not fp.exists():
            with fp.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, t=t, method=sig, h=x.h[2::3], values=values)
            fp.with_suffix(".part").replace(fp)
        with np.load(fp, allow_pickle=False) as z:
            if (
                str(z["method"]) != sig
                or int(z["t"]) != t
                or not np.array_equal(z["values"], values)
                or not np.array_equal(z["h"], x.h[2::3])
            ):
                raise ValueError("Frozen forecast changed")
        files[key] = digest(fp)
        n += len(values)
    if n != COUNTS[g]:
        raise ValueError("Missing endpoints")
    LOG.info(
        "Endpoints %s %d %s",
        g,
        n,
        freeze(dest / "receipt.json", {"method": sig, "files": files}),
    )


def coverage(y: np.ndarray, b: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Never change the initial hit set when evaluating the final decision."""
    if (
        y.shape != (3, 128, 128)
        or y.shape != b.shape
        or y.shape != c.shape
        or v.shape != y.shape[1:]
        or np.isinf(y).any()
        or not all(np.isfinite(x).all() for x in (b, c, v))
    ):
        raise ValueError("Invalid frames")
    total = []
    for i in (1, 0):
        original = b[i] >= 20
        gentle = c[i] >= 20
        hits = (original & gentle, original, gentle & ~original)
        total.append(
            [effect.tracking(y[i], y[-1], np.where(k, 20, 0), b[-1], v) for k in hits]
        )
    return np.array(total)


def summary(scores: np.ndarray, movement: np.ndarray, ticks: np.ndarray) -> dict:
    result = effect.describe(scores, ticks)
    for i in range(2):
        result[str(i + 1)] = {
            key: effect.fixed(movement[:, i, j], ticks) for j, key in enumerate(ORIGINS)
        }
    return result


def verify(root: Path, g: str, pin: str) -> None:
    src = folder(root, g)
    rec = archive.read(src / "receipt.json", pin)
    why = archive.read(src / "method.json", rec["method"])
    if why != method(g, why["fit"]):
        raise ValueError("Unknown endpoint experiment")
    records, card = timing_skill.read(root, g)
    ref = np.array(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    dates, frames, move = [], [], []
    seen = set()
    for t, h, y, b, c in records:
        fp = src / f"{t}.npz"
        if str(t) in seen or digest(fp) != rec["files"][str(t)]:
            raise ValueError("Mismatched endpoint")
        seen.add(str(t))
        with np.load(fp, allow_pickle=False) as z:
            m = z["values"]
            if (
                int(z["t"]) != t
                or str(z["method"]) != rec["method"]
                or not np.array_equal(z["h"], h[2::3])
                or not np.array_equal(m[:, 0], c[2::3])
            ):
                raise ValueError("Endpoint calendar changed")
        far = daily.distant(t + h, ref).reshape(-1, 3).all(1)
        for j, d in enumerate(range(2, len(h), 3)):
            sl = slice(d - 2, d + 1)
            dates.append((t + h[d] if g == "triplets" else t, h[d], int(far[j])))
            frames.append([effect.terms(y[d], b[d], b[d], v) for v in m[j]])
            move.append([coverage(y[sl], b[sl], c[sl], v) for v in m[j]])
    if seen != set(rec["files"]) or len(dates) != COUNTS[g]:
        raise ValueError("Incomplete endpoint calendar")
    clock, h, away = np.array(dates).T
    raw = np.stack(frames)
    transitions = np.stack(move)
    result = {
        "group": g,
        "forecast": pin,
        "score": timing_stability.BASELINE[g],
        "code": digest(Path(__file__)),
    }
    for sample in ("all", "separate") if g == "triplets" else ("all",):
        target = card if sample == "all" else card["separate"]
        results = result[sample] = {}
        for band, times in (("late", h >= 36), ("earlier", h < 36)):
            k = times if sample == "all" else times & away.astype(bool)
            table = results[band] = {
                name: summary(raw[k, i], transitions[k, i], clock[k])
                for i, name in enumerate(ARMS)
            }
            base = table["centered"]["2"]
            for grp in ("common", "original"):
                check = target[band]["two_hour20"]
                if grp == "original":
                    check = check["reference_hits"]
                for n, stat in (("clear", "stale"), ("continue", "retained")):
                    if (
                        base[grp][n] != check[stat]["eligible"]
                        or abs(base[grp][stat]["change"] - check[stat]["change"]) > 1e-9
                    ):
                        raise ValueError("Initial hits disagree with official report")
            LOG.info(
                "%s %s two-hour change %.4f",
                sample,
                band,
                base["common"]["stale"]["change"],
            )
    LOG.info("Endpoint report %s", freeze(src / "report.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=COUNTS)
    p = parser.add_mutually_exclusive_group(required=True)
    p.add_argument("--fit")
    p.add_argument("--verify")
    args = parser.parse_args()
    if args.fit:
        issue(args.root, args.group, args.fit)
    else:
        verify(args.root, args.group, args.verify)
