"""Train the r38 rain occurrence and conditional intensity network on the M5.

Only station windows with reliable ocean targets enter training. Include dry
conditions. A withheld year selects a checkpoint by proper probabilistic
scores. No forecast from r37 or r36c is ever read by this trainer.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_decoder as dec
from pipeline.plains import pacific_lift as lift
from pipeline.plains import pacific_moisture as moisture
from pipeline.plains import pacific_spin as spin
from scripts.r38_examples import NC, NF, PIXELS, N, inputs, read_pack
from scripts.r38_parcels import read as read_parcels
from scripts.r38_water import read as read_water

LOG = logging.getLogger(__name__)


class Examples:
    """Read-only indexed launch windows without any cross-year future targets."""

    def __init__(
        self,
        root: Path,
        years: tuple[int, ...],
        folder: str = "features",
        manifest: list[str] | None = None,
        *,
        storms: bool = False,
        parcels: bool = False,
        water: bool = False,
        transitions: bool = False,
        extra_clocks: bool = False,
    ) -> None:
        if not years or not set(years).issubset(set(range(2021, 2026))):
            raise ValueError("This trainer does not open reserved years")
        self.files = []
        self.sources = []
        self.extra = []
        targets = []
        prior = []
        ceilings = []
        indices = []
        if (storms or extra_clocks) and max(years) > 2024:
            raise ValueError("Storm enrichment is training only")
        roots = [root, root / "storms"] if storms else [root]
        if extra_clocks:
            roots.append(root / "train06")
        definitions = set()
        for year in years:
            for path in sorted(p for r in roots for p in inputs(r / folder, year)):
                if manifest is not None and path.stem not in manifest:
                    continue
                truth = path.parent.parent / "truth" / f"{path.stem}.npz"
                if not truth.is_file():
                    continue
                meta = json.loads(path.with_suffix(".json").read_text())
                definitions.add((meta.get("hydro"), meta.get("source")))
                if len(definitions) > 1:
                    raise ValueError("Mixed physical predictor versions")
                with np.load(truth, allow_pickle=False) as f:
                    if (
                        int(f["issue"]) != meta["issue"]
                        or meta["version"] != bands.VERSION
                        or not np.array_equal(f["times"][0], meta["start"][1])
                    ):
                        raise ValueError(f"Wrong observations for {path.stem}")
                    scans = f["dbz"]
                    tile = scans[1:].reshape(-1, PIXELS, PIXELS)
                    ceiling = f["ceiling"][1:].reshape(-1)
                a = read_pack(path)
                if a.shape != (18, N, NF + NC):
                    raise ValueError("Unexpected dataset")
                ids = np.flatnonzero((tile > -100).sum((1, 2)) > 512)
                if not len(ids):
                    continue
                indices.extend((len(self.files), i) for i in ids)
                self.files.append(path.stem)
                self.sources.append(a.reshape(-1, NF + NC))
                if parcels:
                    self.extra.append(read_parcels(path))
                if water:
                    if (
                        meta.get("wave") != spin.VERSION
                        or not meta.get("marine")
                        or meta.get("balanced")
                    ):
                        raise ValueError(
                            "Water layers require the same marine circulation"
                        )
                    self.extra.append(read_water(path))
                targets.append(tile[ids])
                if transitions:
                    prior.append(scans[:-1].reshape(-1, PIXELS, PIXELS)[ids])
                ceilings.append(ceiling[ids])
        if not indices:
            raise ValueError("No supervised tiles")
        if len(set(self.files)) != len(self.files):
            raise ValueError("Duplicate training issue")
        self.hydro, self.source = next(iter(definitions))
        self.index = np.array(indices)
        self.y = np.concatenate(targets)
        self.prior = np.concatenate(prior) if prior else None
        self.ceiling = np.concatenate(ceilings)
        self.samples = len(indices)
        LOG.info("%s %d issues %d tiles", years, len(self.files), self.samples)

    def batch(
        self,
        ids: np.ndarray,
        device: str,
        rng: np.random.Generator | None = None,
        radar_drop: float = 0.25,
        rotate: bool = False,
        microwave_drop: float = 0.0,
    ) -> tuple:
        buf = np.stack([self.sources[i][j] for i, j in self.index[ids]])
        extra = (
            np.stack([self.extra[i][j] for i, j in self.index[ids]])
            if self.extra
            else None
        )
        target = self.y[ids, None]
        previous = self.prior[ids, None] if self.prior is not None else None
        if rng is not None:
            # Drop entire radar inputs on a subset of launches to represent the
            # surrounding ocean. Do not substitute observed clear for missing.
            drop = rng.random(len(ids)) < radar_drop
            buf[drop, 10 * PIXELS**2 : NF] = 0
            if microwave_drop:
                # Simulate a missing swath. Mask temperatures, age AND validity.
                missing = rng.random(len(ids)) < microwave_drop
                buf[missing, NF + 38 * 32**2 : NF + 45 * 32**2] = 0
            if rotate:
                flip = rng.random(len(ids)) < 0.5
                rotate_half_turn(buf, target, flip)
                if previous is not None:
                    previous[flip] = previous[flip, :, ::-1, ::-1]
                if extra is not None:
                    # Pressure velocity, LCL deficits and moisture masses are scalars.
                    extra[flip] = extra[flip, :, ::-1, ::-1]
        fine, coarse = tensors(buf, device, extra)
        radar = torch.from_numpy(target).to(device).float()
        ceiling = (
            torch.from_numpy(self.ceiling[ids, None, None, None]).to(device).float()
        )
        if previous is not None:
            return (
                fine,
                coarse,
                radar,
                ceiling,
                torch.from_numpy(previous).to(device).float(),
            )
        return fine, coarse, radar, ceiling


def rotate_half_turn(buf: np.ndarray, target: np.ndarray, selected: np.ndarray) -> None:
    """Rotate whole scenes by 180 degrees, preserving the sign of vorticity.

    Under a half turn each vector and gradient reverses. The scalar fields,
    shear magnitude and two second-rank deformation components keep their sign.
    """
    a = buf[selected]
    x = a[:, :NF].reshape(-1, bands.FINE, PIXELS, PIXELS)
    z = a[:, NF:].reshape(-1, bands.COARSE, PIXELS // 4, PIXELS // 4)
    # Surface wind, vertical wind difference, pressure gradient and motion.
    z[:, [6, 7, 23, 24, 30, 31, 45, 46]] *= -1
    buf[selected, :NF] = x[:, :, ::-1, ::-1].reshape(len(a), NF)
    buf[selected, NF:] = z[:, :, ::-1, ::-1].reshape(len(a), NC)
    target[selected] = target[selected, :, ::-1, ::-1]


def tensors(
    buf: np.ndarray, device: str, extra: np.ndarray | None = None
) -> tuple[Tensor, Tensor]:
    a = torch.from_numpy(buf).to(device).float() / bands.SCALE
    fine = a[:, :NF].reshape(-1, bands.FINE, PIXELS, PIXELS)
    coarse = a[:, NF:].reshape(-1, bands.COARSE, PIXELS // 4, PIXELS // 4)
    if extra is not None:
        if extra.shape not in [
            (len(buf), n, PIXELS // 4, PIXELS // 4)
            for n in (lift.CHANNELS, moisture.CHANNELS)
        ]:
            raise ValueError("Inconsistent parcel features")
        additional = torch.from_numpy(extra).to(device).float() / bands.SCALE
        coarse = torch.cat([coarse, additional], 1)
    return (
        fine.contiguous(memory_format=torch.channels_last),
        coarse.contiguous(memory_format=torch.channels_last),
    )


def supervision(y: Tensor, ceil: Tensor) -> tuple[Tensor, Tensor]:
    mask = y > -100
    strong = mask & ~((ceil < 35) & (y >= ceil))
    valid = torch.cat([mask, mask, strong], 1).float()
    events = torch.cat([y >= k for k in dec.EVENTS], 1).float()
    return events, valid


def intensity_targets(y: Tensor, ceil: Tensor) -> tuple[Tensor, Tensor]:
    """Higher bins above a saturated clear-air code have unknown outcomes."""
    k = y.new_tensor(dec.LEVELS)[None, :, None, None]
    return (y >= k).float(), ((y > -100) & ~((ceil < k) & (y >= ceil))).float()


def distribution_loss(
    raw: Tensor,
    y: Tensor,
    ceil: Tensor,
    structure: float,
    placement: float,
    *,
    previous: Tensor | None = None,
    within: float = 0.0,
    centered: float = 0.0,
) -> Tensor:
    """Separate ordinary rain, storm cores and the sparse upper tail.

    Estimate the likelihood of each transition on cells eligible for it.
    Penalize departures in local coverage fractions as well as individual
    cells. The last head sees only *observed* high-intensity echoes.
    """
    target, valid = intensity_targets(y, ceil)
    prob = dec.exceedance(raw)
    w = raw.new_tensor(dec.TAIL_WEIGHTS)[None, :, None, None]
    eligible = valid * torch.cat([valid[:, :1], target[:, :-1]], 1)
    dims = (0, 2, 3)
    bce = F.binary_cross_entropy_with_logits(raw, target, reduction="none")
    cost = eligible * bce * (1 + (w - 1) * target)
    denom = eligible.sum(dims).clamp_min(128)
    loss = ((cost.sum(dims) / denom) * raw.new_tensor([0.44, 0.31, 0.18, 0.07])).sum()
    # Score estimated rain area on 12 km and 60 km scales. Keep these
    # probabilistic coverage estimates separate from hard map decisions.
    err = F.avg_pool2d(torch.cat([(prob - target) * valid, valid], 1), 4)
    for batch in (err, F.avg_pool2d(err, 5, 1, 2)):
        d, v = batch.chunk(2, 1)
        term = (d.square() / v.clamp_min(0.25)).sum(dims) / v.sum(dims).clamp_min(1)
        loss = loss + (term * raw.new_tensor([0.15, 0.32, 1.05, 1.4])).sum()
    if structure:
        loss = loss + structure * gap_loss(prob, target, valid)
    if placement:
        loss = loss + placement * placement_loss(prob, target, valid)
    if within:
        if previous is None:
            raise ValueError("Missing radar transition labels")
        loss = loss + within * location_loss(prob, target, valid, previous)
    if centered:
        loss = loss + centered * centered_loss(prob, target, valid)
    return loss


def centered_loss(prob: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Place strong and weak bands within a scene, independent of scene mean.

    Subtract the area-weighted mean separately for each radar, lead and
    threshold. A spatially constant shield has zero covariance, even when
    it predicts the right area. Variation on dry scenes costs skill. Keep
    the ordinary coverage and transition losses for absolute frequency.
    """
    fields = torch.cat((prob * valid, target * valid, valid), 1)
    fine = F.avg_pool2d(fields, 4)

    def score(z: Tensor) -> Tensor:
        a, b, coverage = z.chunk(3, 1)
        weight = coverage * (coverage >= 0.25)
        total = weight.sum((2, 3), keepdim=True).clamp_min(1.0e-5)

        def center(mass: Tensor) -> Tensor:
            q = mass / coverage.clamp_min(0.25)
            return q - (q * weight).sum((2, 3), keepdim=True) / total

        p, o = center(a), center(b)
        overlap = (2 * p * o * weight).sum((0, 2, 3))
        scale = ((p.square() + o.square()) * weight).sum((0, 2, 3))
        # Bound gradients when just one pixel in the batch reaches 45 dBZ.
        skill = overlap / scale.clamp_min(0.25)
        return 1 - (skill * z.new_tensor([0.10, 0.50, 0.30, 0.10])).sum()

    return 0.4 * score(fine) + 0.6 * score(F.avg_pool2d(fine, 3, 1, 1))


def location_loss(
    prob: Tensor, target: Tensor, valid: Tensor, previous: Tensor
) -> Tensor:
    """Learn the locations of echoes within each observed storm, regardless of area.

    A coverage-only improvement leaves the normalized spatial distribution
    unchanged. Use relative entropy on 12 and 36 km neighborhoods and
    separate the regions of previous clear and previous moderate echoes.
    Prior-hour scans here are labels only. They are never sent to the model.
    """
    if previous.shape != prob[:, :1].shape:
        raise ValueError("Unsynchronized radar pair")
    clear = ((previous > -100) & (previous < 5)).float()
    wet = (previous >= 20).float()
    p = torch.cat([prob[:, 1:], prob[:, 1:2], prob[:, 1:2]], 1)
    obs = torch.cat([target[:, 1:], target[:, 1:2], target[:, 1:2]], 1)
    v = torch.cat([valid[:, 1:], valid[:, 1:2] * clear, valid[:, 1:2] * wet], 1)
    # A minute probability floor keeps a finite derivative at a miss.
    # No extra score or location is assigned to missing observations.
    pooled = F.avg_pool2d(torch.cat([(p + 1e-6) * v, obs * v], 1), 4)

    def relative(z: Tensor) -> Tensor:
        forecast, measured = z.chunk(2, 1)
        count = measured.sum((2, 3), keepdim=True)
        pred = forecast / forecast.sum((2, 3), keepdim=True).clamp_min(1e-8)
        actual = measured / count.clamp_min(1e-8)
        value = (
            actual * (actual.clamp_min(1e-10).log() - pred.clamp_min(1e-10).log())
        ).sum((2, 3))
        # Balance widespread systems against small and rare cores.
        w = count.flatten(1).sqrt()
        cost = (value * w).sum(0) / w.sum(0).clamp_min(1)
        return (cost * z.new_tensor([0.34, 0.26, 0.09, 0.19, 0.12])).sum()

    return 0.4 * relative(pooled) + 0.6 * relative(F.avg_pool2d(pooled, 3, 1, 1))


def gap_loss(prob: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Alongside pixel accuracy, reward correct spatial changes in echo fraction.

    Compare the local 12 km coverage with its 60 km surroundings. Partial or
    missing observations are normalized separately at both scales.
    """
    v = valid[:, :2]
    fractions = F.avg_pool2d(torch.cat([(prob[:, :2] - target[:, :2]) * v, v], 1), 4)
    large = F.avg_pool2d(fractions, 5, 1, 2)

    def error(a: Tensor) -> Tensor:
        return a[:, :2] / a[:, 2:].clamp_min(0.1)

    w = fractions[:, 2:] * (large[:, 2:] > 0.15)
    return ((error(fractions) - error(large)).square() * w).sum() / w.sum().clamp_min(1)


def placement_loss(prob: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Neighborhood skill of moderate and strong echoes, ignoring radar holes.

    Include dry tiles in the forecast penalty. A completely dry mini-batch
    leaves the coverage to the per-cell cross entropy. A two-step average
    makes the auxiliary scales 12 and 36 km at the 3 km cell spacing.
    """
    v = valid[:, 1:3]
    z = torch.cat([prob[:, 1:3] * v, target[:, 1:3] * v, v], 1)
    small = F.avg_pool2d(z, 4)

    def score(a: Tensor) -> Tensor:
        P, O, m = a.chunk(3, 1)
        w = (m >= 0.25).float() / m.clamp_min(0.25)
        dims = (0, 2, 3)
        hits = (2 * P * O * w).sum(dims)
        scale = ((P.square() + O.square()) * w).sum(dims)
        skill = hits / scale.clamp_min(2.0)
        return 1.0 - (0.6 * skill[0] + 0.4 * skill[1])

    return 0.35 * score(small) + 0.65 * score(F.avg_pool2d(small, 3, 1, 1))


def objective(
    raw: Tensor,
    y: Tensor,
    ceil: Tensor,
    structure: float,
    *,
    conditional: bool = False,
    placement: float = 0.0,
) -> Tensor:
    target, valid = supervision(y, ceil)
    prob = dec.interpret(raw, conditional=conditional)
    strength = prob[:, 3:4]
    w = raw.new_tensor(dec.CONDITIONAL if conditional else dec.WEIGHT)[
        None, :, None, None
    ]
    bce = F.binary_cross_entropy_with_logits(raw[:, :3], target, reduction="none")
    loss = bce * (1 + (w - 1) * target) * valid
    if conditional:
        ok = torch.cat([valid[:, :1], target[:, :2]], 1)
        dims = (0, 2, 3)
        units = (valid * ok).sum(dims).clamp_min(512)
        relative = (loss * ok).sum(dims) / units
        p = (relative * raw.new_tensor([0.48, 0.32, 0.20])).sum()
    else:
        p = loss.sum() / valid.sum().clamp_min(1)
    wet = target[:, :1] * valid[:, 2:]
    mag = F.smooth_l1_loss(
        strength / 20, y.clamp(0, 65) / 20, beta=0.25, reduction="none"
    )
    level = (mag * wet).sum() / wet.sum().clamp_min(500.0)
    score = p + 0.16 * level
    if structure:
        score = score + structure * gap_loss(prob, target, valid)
    if placement:
        score = score + placement * placement_loss(prob, target, valid)
    return score


@torch.inference_mode()
def validate(net: dec.BandNet, dev: Examples, batch: int, device: str) -> dict:
    net.eval()
    if net.distribution:
        total = torch.zeros(12, device=device)
        dims = (0, 2, 3)
        for i in range(0, dev.samples, batch):
            x, c, y, ceil = dev.batch(np.arange(i, min(i + batch, dev.samples)), device)
            p = net.forecast(x, c)
            t, m = intensity_targets(y, ceil)
            total += torch.cat(
                [((p - t).square() * m).sum(dims), m.sum(dims), (t * m).sum(dims)]
            )
        a = total.cpu().numpy().astype(float)
        brier = a[:4] / a[4:8].clip(1)
        freq = a[8:] / a[4:8].clip(1)
        relative = brier / (freq * (1 - freq)).clip(1e-6)
        return {
            "brier": brier.tolist(),
            "relative": relative.tolist(),
            "score": float(np.average(relative, weights=[0.25, 0.45, 0.23, 0.07])),
        }
    counts = torch.zeros(11, device=device)
    for i in range(0, dev.samples, batch):
        ids = np.arange(i, min(i + batch, dev.samples))
        x, c, y, ceil = dev.batch(ids, device)
        p = net.forecast(x, c)
        event, m = supervision(y, ceil)
        wet = event[:, :1] * m[:, 2:]
        dims = (0, 2, 3)
        counts += torch.cat(
            [
                ((p[:, :3] - event).square() * m).sum(dims),
                m.sum(dims),
                (event * m).sum(dims),
                (wet * (p[:, 3:] - y).abs()).sum(dims),
                wet.sum(dims),
            ]
        )
    a = counts.cpu().numpy().astype(float)
    brier = a[:3] / np.maximum(a[3:6], 1.0)
    freq = a[6:9] / np.maximum(a[3:6], 1.0)
    relative = brier / np.maximum(freq * (1 - freq), 0.0005)
    score = float(np.average(relative, weights=[0.3, 0.6, 0.1]))
    return {
        "score": score,
        "brier": brier.tolist(),
        "relative": relative.tolist(),
        "wet_mae": a[9] / max(1, a[10]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="mps")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--seed", type=int, default=3801)
    p.add_argument("--structure", type=float, default=0.55)
    p.add_argument("--placement", type=float, default=0.0)
    p.add_argument("--centered", type=float, default=0.0)
    p.add_argument(
        "--within",
        type=float,
        default=0.0,
        help="Within-storm location loss using successive observation labels",
    )
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--drop", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--features", default="features")
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--distribution", action="store_true")
    p.add_argument("--parcels", action="store_true")
    p.add_argument("--water", action="store_true")
    p.add_argument("--omit-water", action="store_true")
    p.add_argument("--microwave-drop", type=float, default=0.0)
    p.add_argument(
        "--omit-wet",
        action="store_true",
        help="Train the decoder without the direct atmospheric wet-probability feature",
    )
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--storms", action="store_true")
    p.add_argument("--extra-clocks", action="store_true")
    opt = p.parse_args()
    if (opt.water and opt.parcels) or (opt.omit_water and not opt.water):
        p.error("Select one diagnostic setup")
    if not 0 <= opt.microwave_drop <= 1:
        p.error("Invalid microwave dropout")
    if not 0 <= opt.centered <= 1 or (opt.centered and not opt.distribution):
        p.error("Centered loss needs a distribution model and a weight in [0,1]")
    if not 0 <= opt.within <= 1 or (opt.within and not opt.distribution):
        p.error(
            "Within-storm training requires a distribution model and a weight in [0,1]"
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    device = opt.device
    folder = opt.root / "work" / opt.name
    folder.mkdir(parents=True, exist_ok=False)
    train = Examples(
        opt.root,
        (2021, 2022, 2023, 2024),
        opt.features,
        storms=opt.storms,
        extra_clocks=opt.extra_clocks,
        parcels=opt.parcels,
        water=opt.water,
        transitions=bool(opt.within),
    )
    dev = Examples(
        opt.root, (2025,), opt.features, parcels=opt.parcels, water=opt.water
    )
    if (train.hydro, train.source) != (dev.hydro, dev.source) or (
        (train.hydro or train.source) and (not opt.omit_wet or opt.water or opt.parcels)
    ):
        raise ValueError("Mismatched physical predictors")
    config = {
        "hydro": train.hydro,
        "source": train.source,
        "model_version": dec.VERSION,
        "scene_version": bands.VERSION,
        "width": opt.width,
        "conditional": opt.conditional,
        "distribution": opt.distribution,
        "omit_wet": opt.omit_wet,
        "parcels": opt.parcels,
        "lift_version": lift.VERSION if opt.parcels else None,
        "water": opt.water,
        "omit_water": opt.omit_water,
        "water_version": moisture.VERSION if opt.water else None,
        "wave": spin.VERSION if opt.water else None,
        "train": train.files,
        "dev": dev.files,
        "options": {k: str(v) for k, v in vars(opt).items()},
    }
    (folder / "manifest.json").write_text(json.dumps(config, indent=2))
    net = dec.BandNet(
        opt.width,
        conditional=opt.conditional,
        distribution=opt.distribution,
        omit_wet=opt.omit_wet,
        parcels=opt.parcels,
        water=opt.water,
        omit_water=opt.omit_water,
    ).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=opt.lr, weight_decay=0.01)
    steps = train.samples // opt.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=opt.lr,
        epochs=opt.epochs,
        steps_per_epoch=steps,
        pct_start=0.12,
        div_factor=6.0,
        final_div_factor=20.0,
    )
    record = []
    best = np.inf
    t0 = time.monotonic()
    for epoch in range(1, opt.epochs + 1):
        net.train()
        ids = rng.permutation(train.samples)[: steps * opt.batch].reshape(
            steps, opt.batch
        )
        total = torch.zeros((), device=device)
        for j, group in enumerate(ids):
            x, c, y, ceiling, *prior = train.batch(
                group, device, rng, opt.drop, opt.rotate, opt.microwave_drop
            )
            optimizer.zero_grad(set_to_none=True)
            raw = net(x, c)
            loss = (
                distribution_loss(
                    raw,
                    y,
                    ceiling,
                    opt.structure,
                    opt.placement,
                    previous=prior[0] if prior else None,
                    within=opt.within,
                    centered=opt.centered,
                )
                if opt.distribution
                else objective(
                    raw,
                    y,
                    ceiling,
                    opt.structure,
                    conditional=opt.conditional,
                    placement=opt.placement,
                )
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.detach()
            if (epoch == 1 and j in (0, 19)) or (j + 1) % 200 == 0:
                LOG.info(
                    "epoch %d batch %d/%d loss %.5f elapsed %.1fs",
                    epoch,
                    j + 1,
                    steps,
                    float(total) / (j + 1),
                    time.monotonic() - t0,
                )
        info = validate(net, dev, opt.batch, device)
        score = info["score"]
        loss = float(total) / steps
        if not np.isfinite(loss + score):
            raise ValueError("Non-finite network training")
        if score < best:
            best = score
            selected = epoch
            tmp = folder / "saving.pt"
            torch.save(
                {
                    **config,
                    "model": {k: t.detach().cpu() for k, t in net.state_dict().items()},
                    "epoch": epoch,
                    "score": score,
                },
                tmp,
            )
            tmp.replace(folder / "best.pt")
        record.append(
            {
                "epoch": epoch,
                "loss": loss,
                **info,
                "elapsed": time.monotonic() - t0,
                "selected": selected,
            }
        )
        (folder / "epochs.json").write_text(json.dumps(record, indent=2))
        LOG.info(
            "epoch %d loss %.5f val %.5f relative %s dBZ MAE %s best %d %.1fs",
            epoch,
            loss,
            score,
            np.round(info["relative"], 4),
            round(info["wet_mae"], 2) if "wet_mae" in info else "n/a",
            selected,
            time.monotonic() - t0,
        )
        if epoch - selected >= opt.patience:
            break


if __name__ == "__main__":
    main()
