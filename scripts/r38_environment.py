"""Fit a small column-dependent correction strictly on the development year.

The trained decoder gives an initial exceedance score. Fit the remaining
log-odds error to the meteorological state. Leave out one entire season
in each sensitivity fit. Use the median slopes, discarding the intercepts
and replacing them with the usual nested spatial decision rule.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from pipeline.plains import pacific_environment as env
from pipeline.plains import pacific_transport as tr
from pipeline.plains.pacific_boundary import VERSION
from scripts.r38_windows import OBS, indices, issue_hour

LOG = logging.getLogger(__name__)


def state(root: Path, stamp: str) -> np.ndarray:
    if not stamp.startswith("2025"):
        raise ValueError("Only the 2025 development calendar is permitted")
    with (
        np.load(root / "atmos" / f"{stamp}.npz") as a,
        np.load(root / "marine" / f"{stamp}.npz") as b,
    ):
        if (
            int(a["issue"]) != issue_hour(stamp)
            or int(b["issue"]) != int(a["issue"])
            or str(b["version"]) != VERSION
            or str(b.get("station_sha", ""))
        ):
            raise ValueError("Invalid pressure adjustment or analysis clock")
        x = a["state"].astype("f")
        x[..., b["mask"]] = b["state"]
        return x


def sample(root: Path, folder: Path, stamps: list[str]) -> np.ndarray:
    rng = np.random.default_rng(1138)
    support = []
    rows, cols = (a[OBS] for a in indices())
    for i, stamp in enumerate(stamps):
        s = state(root, stamp)
        # Sample independent of outcome or how wet the simulation is.
        ry, rx = rng.integers(0, 7, 2)
        crop = np.s_[..., ry::7, rx::7]
        r, c = (a[crop].reshape(-1, a[crop].shape[-1]) for a in (rows, cols))
        xy = env.grid(r, c)
        with (
            np.load(folder / f"{stamp}.npz") as a,
            np.load(root / "truth" / f"{stamp}.npz") as b,
        ):
            if (
                int(a["issue"]) != issue_hour(stamp)
                or int(b["issue"]) != int(a["issue"])
                or not np.array_equal(a["start"][1], b["times"][0])
            ):
                raise ValueError("Wrong echo clocks")
            p = a["prob"][crop].astype("f")
            y = b["dbz"][1:][crop]
            top = b["ceiling"][1:]
            for h in range(1, 19):
                k = h - 1
                met = (
                    tr.sample(env.predictors(s, h), *xy)
                    .reshape(len(env.FEATURES), -1)
                    .T
                )
                prob = p[k].transpose(0, 2, 3, 1).reshape(-1, 4)
                obs = y[k].ravel()
                cap = np.broadcast_to(top[k, :, None, None], y[k].shape).ravel()
                good = obs > -100
                arr = np.column_stack(
                    (np.full(len(obs), i), np.full(len(obs), h), obs, cap, prob, met)
                )
                support.append(arr[good].astype("f"))
        if not i % 20:
            LOG.info("Prepared %s", stamp)
    return np.concatenate(support)


def slopes(data: np.ndarray, event: int, selected: np.ndarray) -> np.ndarray:
    j = {20: 1, 35: 2}[event]
    a = data[selected & ~((data[:, 3] < event) & (data[:, 2] >= data[:, 3]))]
    h = a[:, 1]
    y = (a[:, 2] >= event).astype("d")
    if y.sum() < 120:
        raise ValueError("Need more events to fit environmental correction")
    p = logit(a[:, 4 + j].clip(1e-6, 1 - 1e-6))
    x = np.ascontiguousarray(
        np.column_stack((h <= 3, (h >= 4) & (h <= 12), h > 12, p, a[:, 8:])), "d"
    )

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x @ w
        # Regularize each meteorological coefficient toward zero.
        l2 = np.r_[np.zeros(4), np.full(x.shape[1] - 4, 0.018)]
        scale = 1 / y.sum()
        cost = (np.logaddexp(0, eta) - y * eta).sum() * scale + 0.5 * np.dot(w, w * l2)
        grad = x.T @ (expit(eta) - y) * scale + w * l2
        return cost, grad

    result = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-9, 9)] * 3 + [(0.4, 2.5)] + [(-1.2, 1.2)] * (x.shape[1] - 4),
    )
    if not result.success:
        raise ValueError(result.message)
    return (result.x[4:] / result.x[3]).clip(-1.5, 1.5)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--inherit", required=True)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--fit", help="Reuse a sensitivity fit on the same inputs")
    p.add_argument("--keep-cores", action="store_true")
    o = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    folder = o.root / "probability" / o.run
    meta = json.loads((folder / "models.json").read_text())
    stamps = sorted(p.stem for p in folder.glob("2025??????.npz"))
    settings = o.root / "settings"
    inherited = json.loads((settings / f"{o.inherit}-weights.json").read_text())
    if (
        not meta["marine"]
        or meta.get("environment")
        or len(stamps) < 64
        or stamps != inherited["stamps"]
        or inherited["run"] != o.run
    ):
        raise ValueError("Invalid development inputs")
    out = o.root / "probability" / o.name
    if out.exists():
        raise FileExistsError(out)
    if o.fit:
        report = json.loads((settings / f"{o.fit}-environment.json").read_text())
        if (
            report["run"] != o.run
            or stamps != report["stamps"]
            or report["version"] != env.VERSION
        ):
            raise ValueError("Incompatible residuals")
        votes = report["votes"]
    else:
        data = sample(o.root, folder, stamps)
        season = np.array([(int(z[4:6]) % 12) // 3 for z in stamps])[
            data[:, 0].astype(int)
        ]
        votes = []
        for skip in (-1, 0, 1, 2, 3):
            w = np.stack([slopes(data, k, season != skip) for k in (20, 35)])
            votes.append(w.tolist())
            LOG.info("Omit %d, weights %s", skip, w.round(3))
    values = o.scale * np.median(votes, axis=0)
    if o.keep_cores:
        values[1] = 0
    weights = env.coefficients(values).tolist()
    with (settings / f"{o.name}-environment.json").open("x") as f:
        json.dump(
            {
                "version": env.VERSION,
                "features": env.FEATURES,
                "stamps": stamps,
                "run": o.run,
                "votes": votes,
                "weights": weights,
            },
            f,
            indent=2,
            allow_nan=False,
        )
    out.mkdir()
    (out / "models.json").write_text(
        json.dumps(dict(meta, environment=weights), indent=2)
    )
    (settings / f"{o.name}-weights.json").write_text(
        json.dumps(dict(inherited, run=o.name, inherited=o.inherit), indent=2)
    )
    xy = env.grid(*(a[OBS].reshape(-1, a[OBS].shape[-1]) for a in indices()))
    for i, stamp in enumerate(stamps):
        s = state(o.root, stamp)
        with np.load(folder / f"{stamp}.npz") as a:
            if int(a["issue"]) != issue_hour(stamp):
                raise ValueError("Forecast clock mismatch")
            prob = a["prob"].astype("f")
            for h in range(1, 19):
                prob[h - 1] = env.adjust(prob[h - 1], s, h, xy, weights)
            np.savez_compressed(
                out / f"{stamp}.npz",
                issue=a["issue"],
                prob=prob.astype("f2"),
                start=a["start"],
                evidence=a["evidence"],
            )
        if not i % 20:
            LOG.info("Adjusted %d of %d", i + 1, len(stamps))
    LOG.info("Complete %s, %d forecasts", o.name, len(stamps))


if __name__ == "__main__":
    main()
