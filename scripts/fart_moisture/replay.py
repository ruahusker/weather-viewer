"""Replay late-hour FART reflectivity with the same texture and support in each arm.

This local experiment uses the actual 128² engine, six steps of correlated
noise spin-up and one radar-centered crop per verification volume. It does
not reproduce the overlapping national tiling. The issued check is separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture_echo import (
    THRESHOLDS,
    Calibration,
    Conditioning,
    Interpolation,
)
from pipeline.plains.observations import instant
from scripts.fart_moisture.diagnostics import SUBSET, diagnostic_file
from scripts.fart_moisture.environment import STRIDE, TILE, WIDTH, environment_file
from scripts.fart_moisture.forecasts import SHARP, check, sha
from scripts.fart_moisture.metrics import (
    BIN_EDGES,
    TOTALS,
    Match,
    largest_echo,
    reliability,
    report,
)
from scripts.fart_moisture.placement import matched
from scripts.fart_moisture.samples import PLAN_HASH, forecast, observed, plan

LOG = logging.getLogger(__name__)


def noise(job: dict, site: str, flow: np.ndarray, seed: int) -> np.ndarray:
    """Use local forecast winds and a reproducible shared innovation sequence."""
    start = int.from_bytes(
        hashlib.sha256(f"{site}:{job['issue']}:{seed}".encode()).digest()[:8], "little"
    )
    state = gen.AdvectedNoise(start, TILE, TILE)
    y, x = np.indices((TILE, TILE), dtype=np.float32)
    x = (x - TILE // 2) / STRIDE + WIDTH // 2
    y = (y - TILE // 2) / STRIDE + WIDTH // 2
    fields = [cv2.remap(np.nan_to_num(a), x, y, cv2.INTER_LINEAR) for a in flow]
    prev = fields[0]
    for count, end in zip((3, 2, 1), fields[1:], strict=True):
        for j in range(1, count + 1):
            wind = (prev + (end - prev) * (j / count)) * (1.852 / 3.0)
            state.step(wind[..., 0].clip(-12, 12), -wind[..., 1].clip(-12, 12))
        prev = end
    return state.field


def channel(
    fine: np.ndarray,
    lead: int,
    base: np.ndarray,
    settings: Conditioning | None = None,
    probabilities: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode identical pressure, surface fields and the r27e smooth guardrail."""
    pop, rate, th, t, td, u, v, a, b, shear, rh, omega, *_ = np.moveaxis(fine, -1, 0)
    if settings is not None:
        base, pop, rate = settings.change(lead, base, pop, rate, probabilities, th)
    cond = gen.build_cond_channels(base, pop, rate, th, t, td, u, v, a, b, shear, 0.0)
    support = gen.dry_envelope_mask(
        torch.from_numpy(cond[None]),
        rh700=torch.from_numpy(rh.copy()),
        omega700=torch.from_numpy(omega.copy()),
    )[0].numpy()
    return cond, support


class Generator:
    def __init__(self, device: str) -> None:
        self.device = device
        check(SHARP)
        self.net = gen.ReflSharpNet()
        self.net.load_state_dict(
            torch.load(SHARP / "sharp_best.pt", weights_only=True, map_location="cpu")[
                "model"
            ]
        )
        self.net.eval().requires_grad_(False).to(
            device, memory_format=torch.channels_last
        )

    @torch.inference_mode()
    def apply(
        self, channels: list[tuple], scalars: list[np.ndarray], random: list[np.ndarray]
    ) -> np.ndarray:
        active = [i for i, item in enumerate(channels) if item[1].any()]
        results = np.full((len(channels), TILE, TILE), gen.CLEAR_DBZ, np.float32)
        if not active:
            return results

        def tensor(a: list) -> torch.Tensor:
            return torch.from_numpy(np.stack(a).astype(np.float32, copy=False)).to(
                self.device
            )

        cond = tensor([channels[i][0] for i in active])
        aux = tensor([scalars[i] for i in active])
        support = tensor([channels[i][1] for i in active])
        z = tensor([random[i][None] for i in active])
        dbz = gen.norm_to_dbz(self.net.sample(cond, aux, z0=z, support=support))[:, 0]
        for i, x in zip(active, dbz, strict=True):
            results[i] = gen.despeckle_output_dbz(x, min_area=12, keep_peak_dbz=22.0)
        return results


def configurations(path: Path) -> tuple[dict, dict]:
    settings = json.loads(path.read_bytes())
    configs = {
        key: (v["mode"], Conditioning(**v["parameters"])) for key, v in settings.items()
    }
    return configs, settings


def roster(root: Path, split: str, divisor: int, index: int, year: int | None) -> list:
    out = []
    for name, items in plan(root, split).items():
        for job, s in items:
            if year is not None and job["year"] != year:
                continue
            # Draw cases by valid time and site. All leads for that target
            # stay together, without consulting any meteorological field.
            tag = hashlib.sha256(f"{job['valid']}/{name}".encode()).digest()
            if int.from_bytes(tag[:4], "little") % divisor == index:
                out.append((job, s))
    if not out:
        raise ValueError("No selected observations")
    return out


def evaluate(a: argparse.Namespace) -> None:
    configs, spec = configurations(a.config)
    methods = ["r27e", *configs]
    modes = sorted({v[0] for v in configs.values()})
    if a.split in ("test", "replication") and (a.divisor != 1 or a.limit or a.year):
        raise ValueError("Use the complete test sample")
    if a.split == "train" and a.year != 2024:
        raise ValueError("Only the 2024 internal comparison is supported")
    weights = {mode: a.fit / f"{mode}.npz" for mode in modes}
    predict = {}
    for key, file in weights.items():
        meta = json.loads(file.with_suffix(".json").read_bytes())
        if sha(file) != meta["sha256"] or meta["last_year"] >= (
            a.year or (2025 if a.split == "dev" else 2026)
        ):
            raise ValueError("Weights postdate the selected split")
        predict[key] = Calibration.load(file, key)
    records = roster(a.root, a.split, a.divisor, a.index, a.year)
    if a.limit:
        records = records[: a.limit]
    missing = [
        (site["site"], job["key"])
        for job, site in records
        if not (
            diagnostic_file(a.root, site["site"], job).is_file()
            and environment_file(a.root, site["site"], job).is_file()
        )
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing atmospheric histories for {len(missing)} cases including {missing[0]}"
        )
    model = Generator(a.device)
    start = time.monotonic()
    vals = []
    alignment = []
    budgets = []
    area_scores = []
    validation_bins, largest, locations = [], [], []
    if a.images:
        a.images.mkdir(exist_ok=True, parents=True)
    LOG.info("scoring %s with %d cases %d methods", a.split, len(records), len(methods))
    for first in range(0, len(records), a.batch):
        chunk = records[first : first + a.batch]
        channels, random, scalars, positions, coverage = [], [], [], [], []
        for job, site in chunk:
            name = site["site"]
            at, fine, features, stats = forecast(
                a.root, job, name, tuple(modes), steering=True
            )
            positions.append(at)
            budgets.append(stats)
            active = np.isfinite(fine[..., 0])
            h = job["lead"]
            t = instant(job["valid"])
            aux = gen.make_scalar_cond(h, 0.0, t.hour, t.timetuple().tm_yday)
            z = noise(job, name, features["steering"], a.seed)
            up = Interpolation(active[SUBSET], (TILE, TILE), TILE // 2 % STRIDE)
            predicted = {
                k: up.interpolate(f.predict(features[k])) for k, f in predict.items()
            }
            coverage.append(predicted)
            fine[~active, :] = np.array(
                [0, 0, 0, 55, 45, 0, 0, 8, -14, 20, 60, 0, 0, 0]
            )
            prior = gen.smooth_prior_from_env(fine[..., 0], fine[..., 1], fine[..., 2])
            channels.append(channel(fine, h, prior))
            for mode, setting in configs.values():
                channels.append(channel(fine, h, prior, setting, predicted[mode]))
            scalars.extend([aux] * len(methods))
            random.extend([z] * len(methods))
        results = model.apply(channels, scalars, random).reshape(
            len(chunk), len(methods), TILE, TILE
        )
        # Keep truth downstream of the complete model calculation.
        for i, (job, site) in enumerate(chunk):
            truth = observed(job, site, positions[i])
            pair = Match(truth, results[i, 0])
            locations.append(positions[i])
            largest.append(largest_echo(truth))
            vals.append(np.stack([pair.score(v) for v in results[i]]))
            alignment.append(matched(pair, results[i]))
            validation_bins.append(
                np.stack(
                    [
                        reliability(coverage[i][m][pair.valid], pair.target[pair.valid])
                        for m in modes
                    ]
                )
            )
            area_scores.append(
                np.stack(
                    [
                        np.square(
                            coverage[i][k][pair.valid]
                            - pair.target[pair.valid].astype(np.float32)
                        ).sum(0, dtype=float)
                        for k in modes
                    ]
                )
            )
            if a.images:
                np.savez_compressed(
                    a.images / f"{site['site']}-{job['key']}.npz",
                    forecast=results[i].astype("f2"),
                    at=positions[i],
                    reference=truth.astype("f2"),
                    methods=methods,
                )
        n = len(vals)
        if first == 0 or n % (a.batch * 25) == 0 or n == len(records):
            secs = time.monotonic() - start
            LOG.info(
                "%d/%d in %.2fs %.2fms per method and site",
                n,
                len(records),
                secs,
                1000 * secs / n / len(methods),
            )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    metadata = {
        "calibration": {k: sha(v) for k, v in weights.items()},
        "conditions": spec,
        "split": a.split,
        "seed": a.seed,
        "device": a.device,
        "rosters": PLAN_HASH,
    }
    with a.out.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            methods=methods,
            scores=np.stack(vals),
            placement=np.stack(alignment),
            levels=THRESHOLDS,
            columns=TOTALS,
            valid=[j["valid"] for j, s in records],
            leads=[j["lead"] for j, s in records],
            sites=[s["site"] for j, s in records],
            brier=np.stack(area_scores),
            reliability=np.stack(validation_bins),
            bin_edges=BIN_EDGES,
            largest=np.asarray(largest, dtype=np.int32),
            at=np.asarray(locations, dtype=np.int32),
            modes=modes,
            budget=np.array(budgets),
            meta=json.dumps(metadata),
        )
    a.out.with_suffix(".part").replace(a.out)
    data = report(a.out, full=a.divisor == 1 and not a.limit)
    for subset in ("all", "late"):
        if subset not in data:
            continue
        for key in methods:
            row = [data[subset][str(k)][key] for k in THRESHOLDS]
            LOG.info(
                "%s %s FSS, frequency bias %s",
                subset,
                key,
                [(r["fss33"], r["bias"]) for r in row],
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fit", "config", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--split", choices=["train", "dev", "test", "replication"], required=True
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--divisor", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seed", type=int, default=438)
    p.add_argument("--year", type=int)
    p.add_argument("--images", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    evaluate(a)


if __name__ == "__main__":
    main()
