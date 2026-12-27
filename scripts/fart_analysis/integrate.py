"""Launch the three matched increments and retain their hourly tendencies.

There is no call to verifying radar or balloon reports. Keep the actual
Doppler increment used by r29 for F00–06 in the same sidecar as the
uncorrected pressure profiles. Hash the inputs at issue time.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_analysis import (
    background,
    beams,
    drivers,
    increments,
    reports,
    transport,
    winds,
)
from scripts.fart_analysis.calendar import YEARS, digest, freeze, issues, wind_sites
from scripts.fart_analysis.mapping import Stencil
from scripts.fart_moisture.forecasts import BASE

LOG = logging.getLogger(__name__)
SCALE = np.array([100, 100, 100, 1000, 1000, 100], "f")
COEF = "ea8a46e3e7ffb83daa61144020f931bb8f0ca426a4824b163916f92ccec57c2a"


def encode(x: np.ndarray) -> np.ndarray:
    data = np.rint(x * SCALE)
    if np.max(np.abs(data)) > 32767 or not np.isfinite(data).all():
        raise ValueError("Invalid increment")
    return data.astype("<i2")


def decode(x: np.ndarray) -> np.ndarray:
    return x.astype("f") / SCALE


def file(root: Path, t: int) -> Path:
    return root / "hourly" / f"{t}.npy"


def truth_free(root: Path, t: int) -> Path:
    return root / "hourly" / f"{t}.npz"


def evidence(root: Path, t: int) -> dict:
    issue = instant(t)
    items = {
        "background": background.path(root, t),
        "driver": drivers.archive(root, t),
        "beams": beams.name(root, t),
        "calibration": root / "coefficients.npz",
        "response": BASE / "doppler.npz",
    }
    if (root / "bridge" / f"{t}.npy").exists():
        items["extension"] = root / "bridge" / f"{t}.npy"
    return {k: digest(p) for k, p in items.items()} | {
        s: digest(f)
        if (f := winds.destination(root / "velocity", s, issue)).exists()
        else None
        for s in wind_sites(issue.year)[t]
    }


class Model:
    def __init__(self, root: Path):
        if digest(root / "coefficients.npz") != COEF:
            raise ValueError("Different calibration")
        self.local = reports.Local(background.Mesh.build())
        self.stencil = Stencil.create(self.local.mesh, self.local.mesh.at)
        self.flow = transport.Flow.build(self.local.mesh)
        self.model = increments.Adjustment.load(root)
        self.root = root

    def forecast(self, t: int) -> dict:
        root = self.root
        rec = truth_free(root, t)
        dest = file(root, t)
        hashes = evidence(root, t)
        if rec.exists():
            with np.load(rec, allow_pickle=False) as f:
                receipt = json.loads(str(f["meta"]))
                if receipt["inputs"] != hashes or receipt["hourly"] != digest(dest):
                    raise ValueError("Inconsistent cache")
                return receipt
        mesh = self.local.mesh
        w = background.Weather.load(root, t, True)
        driver = drivers.Driver.load(root, t)
        station = self.local.surface(driver.obs, driver.expected_surface)
        upper = self.local.upper(t, driver.recent, driver.expected_air)
        v = reports.doppler_update(root, t, driver.air[0], mesh)
        measured = beams.load(root, t)
        f = increments.features(mesh, w.ground[0], w.air[0], station, upper, measured)
        full, empty = self.model.predict(f), self.model.predict(f, True)
        for data in (full, empty):
            data[..., 1:] += v.update
            data[:] = reports.visible(w.air[0], w.ground[0], data)
        state = transport.evolve(self.flow, w, full, empty)
        fields = encode(state.fields)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.save(out, fields, allow_pickle=False)
        tmp.replace(dest)
        meta = {
            "inputs": hashes,
            "issue": t,
            "hourly": digest(dest),
            "wind_sites": v.sites,
            "wind_levels": v.levels,
            "microwave": int(measured[:, 0].sum()),
            "nodes": mesh.n,
            "limited": state.limited,
            "valid": state.above,
            "closure": state.maximum_closure,
        }
        leads = background.schedule(t)
        mapped = []
        for lead in leads:
            air = transport.State.at(w, int(lead))
            mapped.append(self.stencil.apply(decode(fields[lead]), air.mask))
        with rec.with_suffix(".part").open("wb") as out:
            np.savez(
                out,
                meta=json.dumps(meta, allow_nan=False),
                update=mapped,
                lead=leads,
                ref_ground=w.ref_ground[1:],
                ref_air=w.ref_air[1:],
                radar=v.reference,
            )
        rec.with_suffix(".part").replace(rec)
        return meta


MODEL: Model | None = None


def init(root: Path) -> None:
    global MODEL
    MODEL = Model(root)


def one(t: int) -> dict:
    if MODEL is None:
        raise ValueError("No model")
    return MODEL.forecast(t)


def run(root: Path, years: list[int], workers: int, limit: int) -> None:
    if shutil.disk_usage(root).free < 30 * 1024**3:
        raise RuntimeError("Check scratch storage")
    folder = root / "hourly"
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root,)
    ) as pool:
        for y in years:
            work = issues(y).tolist()
            if limit:
                work = work[:limit]
            summary = []
            for j, row in enumerate(pool.map(one, work), 1):
                summary.append(row)
                if j == 1 or j % 24 == 0 or j == len(work):
                    LOG.info(
                        "%s %d/%d %.1fs", y, j, len(work), time.monotonic() - start
                    )
            if len(work) == len(issues(y)):
                proof = freeze(
                    folder / f"inventory-{y}.json",
                    {
                        "cases": summary,
                        "files": {str(t): digest(truth_free(root, t)) for t in work},
                    },
                )
                LOG.info("%s %s", y, proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", choices=YEARS, required=True)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.root, a.years, a.workers, a.limit)
