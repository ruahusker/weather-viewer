"""Compare native summary arms before the 3 km draw with shared weather and noise."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_storm import archive, reference
from scripts.fart_unified import (
    allocation,
    arrays,
    budget,
    choices,
    compare,
    draft,
    patch_store,
    risk_maps,
    satellite,
    tendency,
    train,
    verification,
)
from scripts.fart_unified import formation as f
from scripts.fart_unified import formation_fit as fit

LOG = logging.getLogger(__name__)


class Drawing:
    """Take a verified same-launch input bundle with a known r29a dry mask."""

    def __init__(self, root: Path, g: str) -> None:
        self.root = root
        self.source = risk_maps.Parents(root, g)
        self.issues = self.source.issues
        self.ref = self.source.parent.ref
        self.plan = satellite.PLANS[g]
        self.files = archive.complete(
            root, self.ref.info, self.plan, "weather", draft.WEATHER[g]
        )

    def weather(self, t: int, pair: choices.Pair) -> tuple:
        file, _, _ = archive.check(
            self.root, self.ref.info, self.plan, t, "weather", self.files[str(t)]
        )
        with np.load(file, allow_pickle=False) as z:
            w = z["weather"].reshape(*pair.b.shape, 14)
            noise = z["noise"].reshape(pair.b.shape)
            if (
                int(z["issue"]) != pair.t
                or not np.array_equal(np.repeat(z["mask"], 3, axis=0), pair.mask)
                or not np.array_equal(z["site"], pair.s[::3])
                or not np.array_equal(z["lead"], pair.h[::3])
            ):
                raise ValueError("Different draw")
        return w, noise


def draw(
    net: replay.Generator,
    row: choices.Pair,
    p: np.ndarray,
    wx: np.ndarray,
    w: np.ndarray,
    noise: np.ndarray,
    *,
    capture: list | None = None,
) -> np.ndarray:
    """Exactly the matched fixed policy. Probability is set before neural sampling."""
    if p.shape != row.p.shape:
        raise ValueError("Incorrect probabilities")
    b, h, mask = row.b, row.h, row.mask
    alt = draft.execute(net, row.t, h, p, w, noise, mask, b)
    fields = [draft.expand(z, use) for z, use in zip(p, mask, strict=True)]
    q = np.stack([draft.guidance(v)[0] for v in fields])
    # Match allocation.Forecast.get, including partially covered edge blocks.
    area = mask.reshape(-1, 32, 4, 32, 4).mean((2, 4), dtype="f")
    prob = np.stack(
        [
            compare.enlarge(a * r[..., 1]) / np.maximum(compare.enlarge(a), 0.01)
            for a, r in zip(area, p, strict=True)
        ]
    )
    prob = np.where(mask, prob, 0).clip(0, 1)
    m = tendency.render_field(
        b, alt, q, budget.coverage(b, mask, 5.0), tendency.support(wx), mask, h, "trend"
    )
    fixed, _ = allocation.resolve(
        b, m, prob, allocation.regional(prob, mask), mask, h, "fixed"
    )
    row.validate(fixed)
    if capture is not None:
        capture.append((alt, m))
    return fixed


def sample(
    raw: np.ndarray,
    blended: np.ndarray,
    fixed: np.ndarray,
    dry: np.ndarray,
    mask: np.ndarray,
    lead: np.ndarray,
) -> dict:
    """Keep raw 3 km intensity only in unsupported locations. No added scoring."""
    if (
        dry.shape != mask.shape
        or dry.shape != (len(lead), 128, 128)
        or dry.dtype != bool
        or mask.dtype != bool
        or any(
            v.shape != dry.shape or not np.all(np.isfinite(v))
            for v in (raw, blended, fixed)
        )
    ):
        raise ValueError("Unmatched generator inputs")
    area = dry & mask & (lead[:, None, None] >= 16)
    if np.any(area & (fixed >= 20) & (blended < 20)) or np.any(
        area & (blended >= 20) & (raw < 20)
    ):
        raise ValueError("Unexplained transition")
    out = np.where(area & (raw >= 5), raw, 0).astype("f")
    phase = np.where(
        area,
        (blended >= 5).astype("u1")
        + 2 * (blended >= 20).astype("u1")
        + 4 * (fixed >= 5).astype("u1")
        + 8 * (fixed >= 20).astype("u1"),
        0,
    ).astype("u1")
    return {"raw": out, "phase": phase}


def capture_file(
    path: Path,
    pair: choices.Pair,
    arm: str,
    sig: str,
    dry: np.ndarray,
    data: list,
    m: np.ndarray,
) -> str:
    """Store an independent trace so forecast maps keep their existing schema."""
    if len(data) != 1 or arm not in f.MODES:
        raise ValueError("Missing generator trace")
    fields = sample(*data[0], m, dry, pair.mask, pair.h)
    entries = dict(
        method=sig, issue=pair.t, site=pair.s, lead=pair.h, arm=arm, **fields
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if any(not np.array_equal(old[k], v) for k, v in entries.items()):
                raise ValueError("Changed generator trace")
    else:
        with path.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(fp, **entries)
        path.with_suffix(".part").replace(path)
    return digest(path)


def check_parent(
    net: replay.Generator,
    row: choices.Pair,
    wx: np.ndarray,
    w: np.ndarray,
    noise: np.ndarray,
    dry: np.ndarray,
) -> None:
    for i, (state, h) in enumerate(zip(w, row.h, strict=True)):
        (_, support), _ = reference.context(state.astype("f"), row.t, int(h))
        if not np.array_equal(support[0] <= 0, dry[i]):
            raise ValueError("Not the same dry envelope")
    actual = draw(net, row, row.p.astype("f"), wx, w, noise)
    if not np.array_equal(actual, row.m):
        raise ValueError(f"Matched control differs by {np.max(np.abs(actual - row.m))}")


class Learners:
    def __init__(self, root: Path, pin: str) -> None:
        path = train.folder(root, fit.HOME)
        rec = archive.read(path / "receipt.json", pin)
        policy = archive.read(path / "method.json", rec["method"])
        if policy != fit.policy(policy["forcing"]):
            raise ValueError("Change in training recipe")
        self.extra = policy["forcing"]
        self.nets = {}
        for mode in f.ARMS:
            for k in range(fit.FOLDS):
                for seed in f.SEEDS:
                    name = fit.key(mode, k, seed)
                    self.nets[name] = fit.restore(
                        path, name, rec["method"], rec["models"][name]
                    ).to(fit.DEVICE, memory_format=torch.channels_last)

    @torch.inference_mode()
    def apply(self, t: int, g: str, x: np.ndarray, values: np.ndarray) -> np.ndarray:
        keys = [fit.split(t)] if g == "extra" else list(range(fit.FOLDS))
        result = []
        for arm in f.MODES:
            mode = "tail" if arm == "rotated" else arm
            src = torch.from_numpy(f.join(x, values, arm))
            models = [self.nets[fit.key(mode, k, s)] for k in keys for s in f.SEEDS]
            rows = []
            for j in range(0, len(x), fit.BATCH):
                idx = np.arange(j, min(j + fit.BATCH, len(x)))
                tile = fit.tensor(src, idx)
                rows.append(
                    torch.stack([net(tile).sigmoid() for net in models])
                    .mean(0)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
            result.append(np.concatenate(rows))
        return np.stack(result, 1).astype("f2")


def spec(g: str, source: str, weights: str) -> dict:
    return {
        "group": g,
        "source": source,
        "weights": weights,
        "program": digest(Path(__file__)),
        "control": compare.CONTROLS[g],
        "parent": risk_maps.PARENTS[g],
        "inputs": arrays.INPUTS[g],
        "arms": list(f.MODES),
        "weather": draft.WEATHER[g],
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (allocation, budget, draft, f, fit, risk_maps, tendency)
        },
    }


def forecast(root: Path, g: str, weights: str, source: str) -> None:
    model = Learners(root, weights)
    if g == "extra" and model.extra != source:
        raise ValueError("Wrong 2024 roster")
    env = Drawing(root, g)
    physical = patch_store.Source(root, g, source)
    net = replay.Generator(fit.DEVICE)
    path = train.folder(root, fit.HOME) / g
    path.mkdir(exist_ok=True)
    cfg = spec(g, source, weights)
    method = freeze(path / "method.json", cfg)
    signatures = {}
    files = {arm: {} for arm in f.MODES}
    guide = {}
    traces = {arm: {} for arm in f.MODES}
    for arm in f.MODES:
        folder = path / arm
        folder.mkdir(exist_ok=True)
        (folder / "before").mkdir(exist_ok=True)
        signatures[arm] = freeze(
            folder / "method.json", {**cfg, "name": arm, "reference": method}
        )
    start = time.monotonic()
    for j, t in enumerate(env.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research capacity")
        pair, wx = env.source.get(t)
        cache = physical.read(t, pair.s, pair.h)
        core, summaries, dry = fit.index(
            t, pair.h, pair.s, cache, env.ref, pair.p, wx, pair.mask
        )
        w, noise = env.weather(t, pair)
        if j == 1:
            check_parent(net, pair, wx, w, noise, dry)
        dest = path / f"{t}.npz"
        if not dest.exists():
            vals = model.apply(t, g, core, summaries)
            with dest.with_suffix(".part").open("wb") as fp:
                np.savez_compressed(
                    fp, method=method, issue=t, site=pair.s, lead=pair.h, prob=vals
                )
            dest.with_suffix(".part").replace(dest)
        guide[str(t)] = digest(dest)
        _, probs = arrays.read_file(
            path, {"method": method, "files": guide}, t, "prob", (pair.s, pair.h)
        )
        if probs.shape != (
            len(pair.s),
            len(f.MODES),
            32,
            32,
            len(f.TARGETS),
        ) or not np.all((probs >= 0) & (probs <= 1)):
            raise ValueError("Invalid conditional probabilities")
        for i, arm in enumerate(f.MODES):
            folder = path / arm
            fp = folder / dest.name
            trace = folder / "before" / dest.name
            if fp.is_file() and trace.is_file():
                with np.load(fp, allow_pickle=False) as old:
                    m = old["maps"]
                with np.load(trace, allow_pickle=False) as prior:
                    if (
                        str(prior["method"]) != signatures[arm]
                        or str(prior["arm"]) != arm
                        or int(prior["issue"]) != t
                        or not np.array_equal(prior["site"], pair.s)
                        or not np.array_equal(prior["lead"], pair.h)
                    ):
                        raise ValueError("Different proposal trace")
                traces[arm][str(t)] = digest(trace)
            else:
                p = f.modify(pair.p, probs[:, i, ..., 0].astype("f"), dry, pair.mask)
                data = []
                m = draw(net, pair, p, wx, w, noise, capture=data)
                traces[arm][str(t)] = capture_file(
                    trace, pair, arm, signatures[arm], dry, data, m
                )
                del data
            pair.validate(m)
            files[arm][str(t)] = tendency.store_file(
                fp, t, signatures[arm], pair.s, pair.h, pair.mask, pair.b, m
            )
        LOG.info(
            "%s %d/%d paired forecasts %.1fs",
            g,
            j,
            len(env.issues),
            time.monotonic() - start,
        )
    pins = {
        k: freeze(
            path / k / "receipt.json", {"method": signatures[k], "files": files[k]}
        )
        for k in f.MODES
    }
    LOG.info(
        "Formation %s %s",
        g,
        freeze(
            path / "receipt.json",
            {"method": method, "files": guide, "maps": pins, "proposals": traces},
        ),
    )


def lock(root: Path, g: str, pin: str) -> tuple:
    path = train.folder(root, fit.HOME) / g
    rec = archive.read(path / "receipt.json", pin)
    cfg = archive.read(path / "method.json", rec["method"])
    if (
        cfg != spec(g, cfg["source"], cfg["weights"])
        or set(rec["maps"]) != set(f.MODES)
        or rec["files"].keys() != compare.Reference(root, g).meta["files"].keys()
    ):
        raise ValueError("Unregistered formation study")
    return path, rec, cfg


def verify(root: Path, g: str, pin: str, workers: int) -> None:
    path, rec, cfg = lock(root, g, pin)
    items = {
        k: verification.lock(
            root,
            g,
            path / k,
            rec["maps"][k],
            {**cfg, "name": k, "reference": rec["method"]},
        )
        for k in f.MODES
    }
    verification.verify(root, g, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=patch_store.GROUPS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", nargs=2, metavar=("TRAINED", "FORCING"))
    mode.add_argument("--verify")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.verify:
        verify(a.root, a.group, a.verify, a.workers)
    else:
        forecast(a.root, a.group, *a.build)
