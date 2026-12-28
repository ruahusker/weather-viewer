"""Forecast-only CPU rehearsal of the selected development timing rule.

Run the actual three-expert networks and the scale-aware region model.
The score and forecast steps have separate entry points and input paths.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    allocation,
    arrays,
    budget,
    choices,
    continental_rank,
    draft,
    dry_diagnosis,
    forecast,
    formation_maps,
    lagged,
    motion_amount,
    motion_maps,
    nearby_flow,
    overlap,
    portable_weather,
    protect,
    region_fit,
    region_model,
    risk_maps,
    satellite,
    tendency,
    train,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
NAME = "survival-constant"
PARENTS = ("pairs-matched", "full")


def design() -> dict:
    return {
        "name": NAME,
        "source": portable_weather.programs(),
        "code": digest(Path(__file__)),
        "models": continental_rank.PINS,
        "radar_f13_60": {"pairs-matched": False, "full": True},
        "amount": window_maps.WEIGHT,
        "first": motion_amount.revival.START,
        "components": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                allocation,
                arrays,
                budget,
                choices,
                continental_rank,
                draft,
                forecast,
                formation_maps,
                lagged,
                motion_maps,
                motion_amount,
                nearby_flow,
                overlap,
                protect,
                region_fit,
                region_model,
                risk_maps,
                tendency,
                train,
                window_maps,
                forecast.net,
            )
        },
    }


def defend(
    b: np.ndarray, limited: np.ndarray, valid: np.ndarray, prior: np.ndarray, h: int
) -> np.ndarray:
    if h < 13 or h > 60:
        raise ValueError("Unsupported lead")
    if h < motion_amount.revival.START:
        return limited.copy()
    if prior.shape != (2, *b.shape) or prior.dtype != np.uint8:
        raise ValueError("Expected original FART history")
    state = motion_maps.groups(
        np.concatenate((prior, lagged.encode(b, valid)[None])), valid
    )
    keep = motion_amount.choose(state, b, limited)
    values = limited.copy()
    values[keep] = motion_amount.adjust(
        b[keep], limited[keep], np.full(int(keep.sum()), 0.5, "f")
    )
    return values


def adjust(
    row: choices.Pair, old: np.ndarray, p: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """Combine the two preselected amount responses in linear reflected power."""
    row.validate(row.m)
    local = risk_maps.enlarge(p, row.mask)
    maps = [
        overlap.adjust(row.m, row.mask, row.h, local, q, k)
        for k in ("location", "light")
    ]
    mild = window_maps.centered(*maps)
    values = np.stack(
        [
            defend(base, nearby_flow.limit(base, x, v, int(h)), v, y, int(h))
            for base, x, v, y, h in zip(row.b, mild, row.mask, old, row.h, strict=True)
        ]
    )
    row.validate(values)
    if not np.array_equal(row.m >= 5, values >= 5):
        raise ValueError("Unexpected light echo change")
    return values


def match_sensors(bank: continental_rank.Ensemble) -> None:
    """Apply the registered F13–60 sensor policy in both replay geometries.

    Only the network trained with short-range radar masks those channels.
    Alter its input mask in memory, leaving the shared weather and the full
    generator branch intact. See forecast.run and trio_maps for training cases.
    """
    if tuple(bank.nets) != PARENTS:
        raise ValueError("Unknown storm heads")
    for key, networks in bank.nets.items():
        if len(networks) != 3:
            raise ValueError("Need three trained members per branch")
        for m in networks:
            if (
                m.training
                or not torch.all(m.mask == 1)
                or m.mask.shape != (1, forecast.net.TOTAL, 1, 1)
            ):
                raise ValueError("Expected a fresh observed-input network")
            if key == "pairs-matched":
                m.mask = m.mask.clone()
                m.mask[:, forecast.net.SKY :] = 0


class Model:
    def __init__(self, root: Path):
        self.bank = continental_rank.Ensemble(root)
        self.original = replay.Generator("cpu")
        match_sensors(self.bank)

    def inputs(
        self, root: Path, info: dict, t: int, path: Path, *, check: bool = False
    ) -> portable_weather.Issued:
        return portable_weather.generate(
            root, t, info, self.original, path / "abi", path / "launch", check=check
        )

    @torch.inference_mode()
    def probabilities(self, case: portable_weather.Issued) -> tuple:
        row = case.row
        if not np.all((row.h >= 13) & (row.h <= 60)):
            raise ValueError("Sensor policy applies only to F13–60")
        a = arrays.Launch(row.t, row.s, row.h, case.atmospheric)
        y, _ = forecast.execute(self.bank.nets, a, "cpu")
        row.p = y[:, 0].copy()
        # The selected regional model zeroes all geography inputs internally.
        # Keep identical context and shape even when no orography file is loaded.
        x = region_model.weather(case.atmospheric, row.p, row.mask)
        v = np.zeros((*x.shape[:3], region_model.TOTAL), "f")
        v[..., : region_model.CONTEXT] = x
        z, q = region_fit.ensemble(
            self.bank.scale, torch.from_numpy(v).permute(0, 3, 1, 2)
        )
        z = (
            region_fit.calibrate(z, row.h, self.bank.cal, "point")
            .sigmoid()
            .numpy()
            .astype("f2")
        )
        q = (
            region_fit.calibrate(q, row.h, self.bank.cal, "region")
            .sigmoid()
            .numpy()
            .astype("f2")
        )
        if (
            z.shape != (len(row.h), 32, 32)
            or q.shape != (len(row.h), 4, 4)
            or not all(np.all((a >= 0) & (a <= 1)) for a in (z, q))
        ):
            raise ValueError("Different probability dimensions or scales")
        return y[:, 1], z, q

    def forecast(self, case: portable_weather.Issued) -> np.ndarray:
        full, z, q = self.probabilities(case)
        case.row.m = formation_maps.draw(
            self.original, case.row, full, case.atmospheric, case.wx, case.noise
        )
        return adjust(case.row, case.prior, z, q)


def preflight(root: Path, g: str, offset: int) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    info = cases.load(root, g, satellite.PLANS[g])
    roster = sorted(cases.launches(info))
    if not 0 <= offset < len(roster):
        raise ValueError("Unknown development launch")
    t = roster[offset]
    target = root / "unified" / "portable" / g
    target.mkdir(parents=True, exist_ok=True)
    policy = design()
    start = time.monotonic()
    m = Model(root)
    case = m.inputs(root, info, t, root / "unified", check=True)
    mid = time.monotonic()
    LOG.info("Issued original %d %.1fs", t, mid - start)
    trial = m.forecast(case)
    end = time.monotonic()
    LOG.info("Issued comparison %d %.1fs", t, end - mid)
    control = portable_weather.parity(root, g, case)
    # Access earlier forecasts only after issuing an independent reproduction.
    folder = window_maps.folder(root, g, NAME)
    pin = dry_diagnosis.PINS[g]
    rec = archive.read(folder / "receipt.json", pin)
    reader = portable_weather.history_maps.Forecasts(root, g)
    x, _ = reader.get(t)
    earlier = trio_score.additional(folder, rec, t, x)
    check = portable_weather.differences(earlier, trial, case.row.mask)
    LOG.info(
        "Control %s candidate %s", control["base"]["thresholds"], check["thresholds"]
    )
    record = {
        "case": t,
        "group": g,
        "plan": satellite.PLANS[g],
        "source": policy,
        "candidate": pin,
        "control": control,
        "reproduction": check,
    }
    return freeze(target / f"{t}-model.json", record)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=satellite.PLANS)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    LOG.info("Matched forecast %s", preflight(a.root, a.group, a.offset))
