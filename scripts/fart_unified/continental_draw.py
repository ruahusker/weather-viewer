"""One-issue test of the pre-generator conditioning on contiguous maps.

Apply the same FART weather-to-reflectivity network and random field to both
choices. Give the initiation head a chance to raise the pre-sampling support.
This module has no access to observations, verification files or published
forecast writers. The private runner supplies read-only FART inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.grids import pack, unpack
from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import replay
from scripts.fart_storm import weather
from scripts.fart_unified import allocation, budget, draft, forecast, revival, tendency
from scripts.fart_unified import continental_rank as cr


def expanded(raw: np.ndarray, valid: np.ndarray) -> tuple:
    """6 forecast fields and an untrimmed estimate for coverage confidence."""
    s = cr.pool(valid)
    forecast.check(raw)
    if raw.shape != (*s.shape, len(forecast.NAMES)):
        raise ValueError("Different forecast mask")
    weight = cr.resize(s, valid.shape)
    data = np.empty((*valid.shape, len(forecast.NAMES)), "f")
    for i, v in enumerate(raw.astype("f").transpose(2, 0, 1)):
        data[..., i] = cr.resize(v * s, valid.shape) / np.maximum(0.01, weight)
    prob = np.where(valid, data[..., 1], 0).clip(0, 1)
    data[~valid | (weight < 0.25)] = 0
    return data, prob


def support(wx: np.ndarray) -> np.ndarray:
    h, w, _ = wx.shape
    x = np.tanh(wx[..., tendency.COLUMNS].astype("f") / 0.15)
    rain = (x[..., 0] + x[..., 1]) / 2
    vapor = (x[..., 2] + x[..., 3] + x[..., 4]) / 3
    z = (rain + vapor + x[..., 5]) / 3
    if not np.isfinite(z).all():
        raise ValueError("Missing trends")
    return cr.resize(z, (h * 4, w * 4))


def fixed(
    b: np.ndarray,
    alt: np.ndarray,
    q: np.ndarray,
    prob: np.ndarray,
    wx: np.ndarray,
    mask: np.ndarray,
    h: int,
) -> np.ndarray:
    """The same-launch fixed allocation used in the matched retrospective study."""
    if not 16 <= h <= 60 or b.shape != mask.shape or mask.dtype != bool or b.ndim != 2:
        raise ValueError("Unexpected native field")
    v = mask[None]
    prior = b[None]
    step = np.array([h])
    blended = tendency.render_field(
        prior,
        alt[None],
        q[None],
        budget.coverage(prior, v, 5.0),
        support(wx)[None],
        v,
        step,
        "trend",
    )
    out, _ = allocation.resolve(
        prior, blended, prob[None], allocation.regional(prob[None], v), v, step, "fixed"
    )
    if (
        not np.array_equal(out >= 35, prior >= 35)
        or not np.array_equal(out[prior >= 35], prior[prior >= 35])
        or not np.array_equal(out[~v], prior[~v])
    ):
        raise ValueError("Changed high returns or boundary")
    return out[0]


@torch.inference_mode()
def sample(
    model: torch.nn.Module,
    channels: np.ndarray,
    scalar: np.ndarray,
    noise: np.ndarray,
    weight: np.ndarray,
    stride: int,
    batch: int,
) -> tuple:
    """Same tiles and Hann overlap as r29a. Supply the continuous support explicitly."""
    k = gen.TILE
    h, w = noise.shape
    if (
        not 0 < stride <= k
        or batch < 1
        or channels.shape != (gen.COND_CH, h, w)
        or weight.shape != (h, w)
        or not np.isfinite(channels).all()
        or not np.isfinite(noise).all()
        or not np.all((weight >= 0) & (weight <= 1))
        or model.training
    ):
        raise ValueError("Invalid generator inputs")
    pads = [
        (0, k + max(0, (s - k + stride - 1) // stride) * stride - s) for s in (h, w)
    ]
    full = np.pad(weight, pads, mode="edge")
    met = np.pad(channels, [(0, 0), *pads], mode="edge")
    tex = np.pad(noise, pads, mode="wrap")
    pred = np.zeros_like(full, dtype="f")
    covered = np.zeros_like(pred)
    window = gen._hann2d(k)
    positions = [
        np.s_[i : i + k, j : j + k]
        for i in range(0, full.shape[0] - k + 1, stride)
        for j in range(0, full.shape[1] - k + 1, stride)
    ]
    active = [s for s in positions if full[s].any()]
    for start in range(0, len(active), batch):
        group = active[start : start + batch]
        x = torch.from_numpy(np.stack([met[(slice(None), *s)] for s in group]))
        z = torch.from_numpy(np.stack([tex[s] for s in group]))[:, None]
        sc = torch.as_tensor(scalar, dtype=torch.float32)[None].expand(len(group), -1)
        domain = torch.from_numpy(np.stack([full[s] for s in group]))[:, None]
        values = model.sample(x, sc, z0=z, support=domain)[:, 0].cpu().numpy()
        for area, value in zip(group, values, strict=True):
            pred[area] += value * window
            covered[area] += window
    raw = np.where(covered > 1.0e-5, pred / np.maximum(covered, 1.0e-5), gen.CLEAR_VAL)[
        :h, :w
    ]
    return gen.norm_to_dbz(raw), len(active), len(positions)


def clean(b: np.ndarray) -> np.ndarray:
    return gen.despeckle_output_dbz(b, min_area=12, keep_peak_dbz=22.0)


def pair(
    sharp: gen.ReflGenCompanion,
    t: int,
    h: int,
    fine: np.ndarray,
    z: np.ndarray,
    probability: np.ndarray,
    wx: np.ndarray,
    b: np.ndarray,
    valid: np.ndarray,
    control: bool,
) -> tuple:
    """Match r29a support, conditioning, generator and noise without using future data."""
    if digest(Path(gen.__file__)) != weather.GEN or not 16 <= h <= 60:
        raise ValueError("Unknown r29a generator or lead")
    shape = z.shape
    s = np.s_[: shape[0], : shape[1]]
    if (
        fine.shape != (*shape, 14)
        or not np.array_equal(valid[s], sharp.mask)
        or np.any(valid.sum() != sharp.mask.sum())
    ):
        raise ValueError("Mismatched input footprint")
    end = instant(t + h)
    sc = gen.make_scalar_cond(h, 0.0, end.hour, end.timetuple().tm_yday)
    prior = gen.smooth_prior_from_env(*np.moveaxis(fine[..., :3], -1, 0))
    before, w = replay.channel(fine, h, prior)
    report = {"supported": int(((w[0] > 0) & sharp.mask).sum())}
    if control:
        trial, c, n = sample(
            sharp.model, before, sc, z, w[0], sharp.stride, sharp.batch_size
        )
        # Independent public operator with the same reconstructed (rounded)
        # inputs. An exact match here does not imply identity with historical
        # full-precision weather.
        copy, stats = gen.run_conus_tiles(
            sharp.model,
            before,
            sc,
            z,
            stride=sharp.stride,
            batch_size=sharp.batch_size,
            rh700=fine[..., 10].copy(),
            omega700=fine[..., 11].copy(),
        )
        if (c, n) != (stats.active_tiles, stats.total_tiles) or not np.array_equal(
            trial, copy
        ):
            raise ValueError("Tile and public generator differ")
        ref = clean(trial)
        output = serialized(ref, ref, sharp.mask, None)
        report.update(
            control_active=c,
            control_tiles=n,
            reconstruction20=int(np.sum(((output >= 20) != (b[s] >= 20)) & sharp.mask)),
            reconstruction5=int(np.sum(((output >= 5) != (b[s] >= 5)) & sharp.mask)),
        )
    del before
    values, prob = expanded(probability, valid)
    q, guide = draft.guidance(values)
    del values
    if guide[0].any():
        tempered = draft.render.temper(tuple(row[s] for row in guide), w[0], 0.56)
        channels, field = draft.render.condition(fine, prior, h, tempered)
        if np.any((field[0] < 0) | (field[0] > 1)):
            raise ValueError("Invalid continuous support")
        new = (field[0] > 0) & (w[0] == 0) & sharp.mask
        v, k, n = sample(
            sharp.model, channels, sc, z, field[0], sharp.stride, sharp.batch_size
        )
        alt = np.full_like(b, gen.CLEAR_DBZ)
        alt[s] = np.where(sharp.mask, clean(v), gen.CLEAR_DBZ)
        report.update(
            active=k,
            tiles=n,
            new_support=int(new.sum()),
            new_wet=int(np.sum(new & (alt[s] >= 20))),
        )
        del channels, field, new
    else:
        alt = b
        report.update(active=0, tiles=0, new_support=0, new_wet=0)
    out = fixed(b, alt, q, prob, wx, valid, h)
    return out, report


def half(
    old: tuple, b: np.ndarray, x: np.ndarray, mask: np.ndarray, h: int
) -> np.ndarray:
    """Use only the two previous original forecasts on this same issuance."""
    if h < revival.START:
        return x.copy()
    if len(old) != 2 or any(
        z.shape != x.shape or not np.isfinite(z).all() for z in old
    ):
        raise ValueError("Missing earlier original forecast")
    ok = (
        mask
        & (old[0] >= 20)
        & (old[1] < 5)
        & (b < 20)
        & (x < 35)
        & (x > np.maximum(5, b))
    )
    out = x.copy()
    out[ok] = revival.adjust(b[ok], x[ok], np.zeros_like(x[ok]))
    return out


def serialized(
    x: np.ndarray, base: np.ndarray, mask: np.ndarray, lead: int | None
) -> np.ndarray:
    """Preserve category membership on the viewer's two-decimal dBZ grid."""
    if (
        x.shape != mask.shape
        or base.shape != mask.shape
        or mask.dtype != bool
        or not np.isfinite(x).all()
        or np.any((x < 5) & (x != gen.CLEAR_DBZ))
        or not np.array_equal(x >= 35, base >= 35)
    ):
        raise ValueError("Bad reflectivity or strong mask")
    values = np.where(mask, x, gen.CLEAR_DBZ)
    for cutoff in (20, 35):
        values = np.where(values < cutoff, np.minimum(values, cutoff - 0.01), values)
    y = unpack("reflectivity", pack("reflectivity", values))
    if any(not np.array_equal(y >= cut, (x >= cut) & mask) for cut in (5, 20, 35)):
        raise ValueError("Serialization changed a category")
    if lead is not None:
        fixed = mask & ((base >= 35) | (lead <= 15))
        if not np.array_equal(base[fixed], x[fixed]) or not np.array_equal(
            y[fixed], base[fixed]
        ):
            raise ValueError("Protected forecast changed")
    return y
