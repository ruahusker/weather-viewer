"""Portable 2020–24 native forecast pairs and strictly separate supervision.

Use the already checked radar calendar and require the original same-launch
FART forecast pairs. No inputs at the target hour. No development dates.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center
from scripts.fart_moisture.following_verify import observed
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, lagged, transition_archive
from scripts.fart_unified import transition_audit as audit
from scripts.fart_unified import transition_inputs as features

LOG = logging.getLogger(__name__)
LAG = "5566aaf760070a5547a20fc9f956011dc3fe05bbd30777ba71d181ee80493523"
VOLUMES = "c8d94ef14fdcb9afc434fffbd64437ab148b15158dacddf43000e64d413264ab"
CHECK = "5d97c2551ad5fd290b33b8190374cd699376f71abbfa48e752c3b579eeaabb13"
TOTAL = 16650
STARTS = 1720
BATCH = 40


def home(root: Path) -> Path:
    return root / "unified" / "detail" / "train"


def policy() -> dict:
    return {
        "source": digest(Path(__file__)),
        "forecasts": LAG,
        "outcomes": arrays.OUTCOMES["train"],
        "previous": VOLUMES,
        "audit": CHECK,
        "plan": features.PLAN,
        "kind": "F15-60",
        "starts": STARTS,
        "count": TOTAL,
        "step": BATCH,
        "modules": {
            m.__name__: digest(Path(m.__file__))
            for m in (arrays, lagged, transition_archive, audit, features)
        },
    }


def validate(
    t: np.ndarray, h: np.ndarray, s: np.ndarray, x: np.ndarray, y: np.ndarray
) -> None:
    n = len(t)
    if (
        not n
        or t.shape != (n,)
        or h.shape != t.shape
        or s.shape != t.shape
        or not np.issubdtype(t.dtype, np.integer)
        or not np.issubdtype(h.dtype, np.integer)
        or (np.diff(t) < 0).any()
        or not ((h >= 15) & (h <= 60)).all()
        or len(set(zip(t, h, s, strict=True))) != n
        or x.shape != (n, 2, 128, 128)
        or y.shape != (n, 3, 128, 128)
        or x.dtype != np.uint8
        or y.dtype != np.uint8
        or np.any(y > 2)
        or not np.array_equal(x[:, 0] == lagged.UNKNOWN, x[:, 1] == lagged.UNKNOWN)
        or np.any((x[:, 0:1] == lagged.UNKNOWN) & (y > 0))
        or np.any((x > 0) & (x < 20))
        or not np.all(y[:, 2].any((1, 2)))
    ):
        raise ValueError("Broken pairs or labels")
    start = t.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    end = (t + h).astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    if np.any((start < 2020) | (start > 2024) | (start != end)):
        raise ValueError("Training calendar only")


def schedule(series: dict) -> dict:
    table = {}
    for t, v in sorted(series.items()):
        cases = [(site, h + 2) for site, h in v if h + 2 >= 15]
        if cases:
            table[t] = cases
    if len(table) != STARTS or sum(map(len, table.values())) != TOTAL:
        raise ValueError("Changed native timing calendar")
    return table


def read_file(path: Path, sig: str) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        if str(z["method"]) != sig:
            raise ValueError("Wrong method")
        values = tuple(z[k] for k in ("issue", "lead", "site", "prior", "label"))
    validate(*values)
    return values


def collect(root: Path) -> None:
    path = home(root)
    path.mkdir(parents=True, exist_ok=True)
    sig = freeze(path / "method.json", policy())
    series = audit.plan(root)
    plan = schedule(series)
    files = audit.labels(root, series, VOLUMES, None)
    verified = archive.read(
        transition_archive.base(root) / "audit" / "complete.json", CHECK
    )
    if (
        verified["source"] != digest(Path(audit.__file__))
        or verified["labels"] != VOLUMES
        or verified["plan"] != features.PLAN
        or verified["outcomes"] != arrays.OUTCOMES["train"]
        or verified["paired"]["checks"] != 24513
        or sum(verified["volumes"].values()) != len(files)
    ):
        raise ValueError("Missing earlier audit")
    base = transition_archive.base(root) / "radar"
    lead = audit.recorded(series)
    forecasts = features.Previous(root, "train", LAG)
    if (
        sorted(map(int, forecasts.rec["files"])) != list(plan)
        or forecasts.rec["frames"] != TOTAL
    ):
        raise ValueError("Different forecast file list")
    targets = arrays.receipt(root, "train", "outcomes", arrays.OUTCOMES["train"])
    chunks = []
    issues = list(plan)
    for i in range(0, len(plan), BATCH):
        pathout = path / f"{i:04d}.npz"
        rows = []
        for t in issues[i : i + BATCH]:
            (names, h), y = arrays.read_file(
                root / "unified/train/outcomes", targets, t, "y"
            )
            ok = arrays.same_year(t, h) & (h >= 15)
            s, h, selected = names[ok], h[ok], y[ok]
            if list(zip(s, h, strict=True)) != plan[t]:
                raise ValueError("Unknown forecast calendar")
            mask = np.stack([features.geography(str(site)) for site in s])
            prior = forecasts.rows(t, s, h, mask)
            label = np.zeros((len(s), 3, 128, 128), "u1")
            for j, (site, offset) in enumerate(plan[t]):
                label[j, 2] = audit.state(selected[j], mask[j])
                for k in (0, 1):
                    v = t + offset - 2 + k
                    key = site, v
                    if key not in files:
                        continue
                    value = observed(base, site, v, center(site), lead[key])
                    if value is None or value[1] != files[key]:
                        raise ValueError("Unverified earlier measurement")
                    label[j, k] = audit.state(value[2], mask[j])
            rows.append((np.full(len(s), t), h, s, prior, label))
        a = tuple(np.concatenate(p) for p in zip(*rows, strict=True))
        validate(*a)
        if not pathout.exists():
            with pathout.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    method=sig,
                    issue=a[0],
                    lead=a[1],
                    site=a[2],
                    prior=a[3],
                    label=a[4],
                )
            pathout.with_suffix(".part").replace(pathout)
        if not all(
            np.array_equal(c, d)
            for c, d in zip(a, read_file(pathout, sig), strict=True)
        ):
            raise ValueError("Archived examples changed")
        chunks.append(digest(pathout))
        if len(chunks) % 5 == 0 or i == 0:
            LOG.info("Native details %s/%s", i + len(rows), len(plan))
    LOG.info(
        "Details %s", freeze(path / "receipt.json", {"method": sig, "chunks": chunks})
    )


def load(root: Path, pin: str) -> tuple:
    path = home(root)
    rec = archive.read(path / "receipt.json", pin)
    if archive.read(path / "method.json", rec["method"]) != policy() or len(
        rec["chunks"]
    ) != len(range(0, STARTS, BATCH)):
        raise ValueError("Incomplete training data")
    t = np.empty(TOTAL, "i8")
    h = np.empty_like(t)
    s = np.empty(TOTAL, "U4")
    x = np.empty((TOTAL, 2, 128, 128), "u1")
    y = np.empty((TOTAL, 3, 128, 128), "u1")
    offset = 0
    for k, sha in enumerate(rec["chunks"]):
        p = path / f"{k * BATCH:04d}.npz"
        if p.is_symlink() or digest(p) != sha:
            raise ValueError("Training file changed")
        chunk = read_file(p, rec["method"])
        stop = offset + len(chunk[0])
        for dst, src in zip((t, h, s, x, y), chunk, strict=True):
            dst[offset:stop] = src
        offset = stop
    if (
        offset != TOTAL
        or len(np.unique(t)) != STARTS
        or (np.diff(t) < 0).any()
        or (h >= 36).sum() != 10272
    ):
        raise ValueError("Incomplete series")
    return t, h, s, x, y


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    collect(parser.parse_args().root)
