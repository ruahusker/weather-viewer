"""Make out-of-year neural map guidance without in-sample target feedback.

A correction learner should see mistakes by the preceding model. Exclude a
whole calendar year and an additional seven days either side from all fitting,
including estimation of match scales. Never select checkpoints on that year.
Use the median four epochs from the previous matched calibration experiment.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, contrast, forecast, lookalikes, network, train

LOG = logging.getLogger(__name__)
YEARS = tuple(range(2020, 2025))
EPOCHS = 4
GAP = 7 * 24
DEVICE = "mps"


def boundary(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp() // 3600)


def split(d: arrays.Corpus, year: int) -> tuple:
    if (
        year not in YEARS
        or not np.isin(d.year, YEARS).all()
        or np.any((d.lead < 1) | (d.lead > 60))
    ):
        raise ValueError("Only training years and forecast leads")
    start, end = boundary(year), boundary(year + 1)
    t = d.hour
    valid = t + d.lead
    held = (t >= start) & (valid < end)
    if (
        not np.array_equal(held, d.year == year)
        or np.any((valid >= start) & (t < start))
        or np.any((t < end) & (valid >= end))
    ):
        raise ValueError("An issue crosses the excluded year")
    use = (d.year < 2024) & ((valid < start - GAP) | (t >= end + GAP))
    ix = np.flatnonzero(use)
    test = np.flatnonzero(held & (d.lead >= 13))
    if not len(ix) or not len(test) or np.any(use & held):
        raise ValueError("Invalid cross-fit")
    return ix, test


def fit_model(
    d: arrays.Corpus, src: tuple, index: lookalikes.Index, year: int, seed: int
) -> nn.Module:
    cfg = train.Fit("observed", 3, seed)
    rng = np.random.default_rng(seed)
    control = np.random.default_rng(seed + 90210)
    torch.manual_seed(seed)
    model = network.Storm(cfg.heads, cfg.source, cfg.width).to(
        DEVICE, memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    start = time.monotonic()
    for epoch in range(EPOCHS):
        model.train()
        for group in opt.param_groups:
            group["lr"] = 0.00018 + 0.00212 * (
                0.5 + 0.5 * math.cos(math.pi * epoch / cfg.epochs)
            )
        losses = []
        order = rng.permutation(len(d.lead))
        for i in range(0, len(order), cfg.batch):
            ix = order[i : i + cfg.batch]
            pairs = index.pairs(ix, control)
            x, y, h = train.batch(src, ix, DEVICE)
            opt.zero_grad(set_to_none=True)
            p, each = model(x, h)
            proper = network.objective(p, each, x, h, y)
            delta = (
                lookalikes.loss(p, y, pairs.indices("matched"))
                if len(pairs.wet)
                else 0.0
            )
            loss = proper + contrast.COEFFICIENT * delta
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(loss.detach())
        mean = float(torch.stack(losses).mean())
        if not np.isfinite(mean):
            raise ValueError("Nonfinite optimization")
        LOG.info(
            "Exclude %d seed %d step %d/%d loss %.5f %.1fs",
            year,
            seed,
            epoch + 1,
            EPOCHS,
            mean,
            time.monotonic() - start,
        )
    return model.eval().requires_grad_(False)


def fold(home: Path, method: str, d: arrays.Corpus, year: int) -> tuple:
    rows, test = split(d, year)
    key = str(year)
    path = home / f"{year}.npz"
    rec = home / f"{year}.json"
    if not rec.exists():
        sub = arrays.Corpus(
            d.x[rows],
            d.target[rows],
            d.hour[rows],
            d.lead[rows],
            d.year[rows],
            d.site[rows],
        )
        src = train.tensors(sub, DEVICE)
        index = lookalikes.Index.fit(sub)
        models = []
        checks = {}
        for seed in contrast.SEEDS:
            model = fit_model(sub, src, index, year, seed)
            models.append(model)
            ckpt = home / f"{year}-{seed}.pt"
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                ckpt.with_suffix(".part"),
            )
            ckpt.with_suffix(".part").replace(ckpt)
            checks[ckpt.name] = digest(ckpt)
        ps = []
        for start in range(0, len(test), forecast.BATCH):
            ix = test[start : start + forecast.BATCH]
            x = (
                torch.from_numpy(d.x[ix])
                .to(device=DEVICE, dtype=torch.float32)
                .permute(0, 3, 1, 2)
            )
            h = torch.from_numpy(d.lead[ix].astype("f")).to(DEVICE)
            p, _ = forecast.predict(x, h, models)
            ps.append(p.cpu().numpy().astype("f2"))
        p = np.concatenate(ps)
        forecast.check(p)
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                issue=d.hour[test],
                site=d.site[test],
                lead=d.lead[test],
                p=p,
                method=method,
                excluded=year,
            )
        path.with_suffix(".part").replace(path)
        freeze(
            rec,
            {
                "method": method,
                "excluded": year,
                "used": sorted(map(int, np.unique(d.year[rows]))),
                "cases": len(rows),
                "prediction": len(test),
                "weights": checks,
                "output": digest(path),
            },
        )
    meta = archive.read(rec)
    if (
        meta["method"] != method
        or meta["excluded"] != year
        or year in meta["used"]
        or 2024 in meta["used"]
        or meta["output"] != digest(path)
        or meta["prediction"] != len(test)
        or meta["cases"] != len(rows)
        or len(meta["weights"]) != len(contrast.SEEDS)
        or any(digest(home / k) != v for k, v in meta["weights"].items())
    ):
        raise ValueError("Wrong exclusion or files changed")
    with np.load(path, allow_pickle=False) as z:
        if not (
            np.array_equal(z["site"], d.site[test])
            and np.array_equal(z["issue"], d.hour[test])
            and np.array_equal(z["lead"], d.lead[test])
            and z["p"].shape == (len(test), 32, 32, len(forecast.NAMES))
        ):
            raise ValueError("Mismatched predictions")
    LOG.info("Ready %d training %d predictions %d", year, len(rows), len(test))
    return key, digest(rec), len(test)


def run(root: Path) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 required")
    torch.set_num_threads(1)
    home = root / "unified" / "train" / "excluded"
    home.mkdir(exist_ok=True)
    method = freeze(
        home / "method.json",
        {
            "program": digest(Path(__file__)),
            "source": {
                m.__name__: digest(Path(m.__file__))
                for m in (train, network, lookalikes, arrays, forecast, contrast)
            },
            "epochs": EPOCHS,
            "gap": GAP,
            "years": list(YEARS),
            "seeds": list(contrast.SEEDS),
            "inputs": arrays.INPUTS["train"],
            "radar": arrays.EARLY["train"],
            "labels": arrays.OUTCOMES["train"],
            "torch": str(torch.__version__),
            "device": DEVICE,
        },
    )
    d = arrays.Corpus.load(root, "train")
    files = {}
    n = 0
    for year in YEARS:
        y, r, k = fold(home, method, d, year)
        files[y] = r
        n += k
        torch.mps.empty_cache()
    if n != np.count_nonzero(d.lead >= 13):
        raise ValueError("Incomplete exclusion")
    LOG.info(
        "Excluded all %d %s",
        n,
        freeze(home / "receipt.json", {"method": method, "files": files, "total": n}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    run(ap.parse_args().root)
