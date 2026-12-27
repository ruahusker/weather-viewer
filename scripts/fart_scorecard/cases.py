"""Export verified FART and radar pairs to a one-way comparison directory.

Use the unchanged FART control only. Require its published research decision
and every input hash. External verification files must never enter FART.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.fart_analysis import cell_score, confirm, locked
from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
DECISION = "f7ea18cf81768370337cbfed973d776d1e759a7f20b30ad3b40b25cfb2fd81ed"
REGISTRATION = "536fd4ba89c7703087de846860dae4ce6e5ee41da7c90b12da495100d368eb82"
RADAR = "0e6052fc3c3f792390742a535eef6c6a7b57fb8670a6c1d9bfa1661f0c568b77"
SHORT = "b33281c3b9d9bbb75d370946c3dfe1d2746fd712054a27ecf481160e5743598c"


def scheduled(t: int, h: int) -> bool:
    return 1 <= h <= (48 if t % 6 == 0 else 18)


def short(root: Path):
    p = root / "early/outflow/report.json"
    if digest(p) != SHORT:
        raise ValueError("Require the completed early-hour comparison first")
    for job in cell_score.jobs(root / "early", parts=("v2a", "v2b")):
        a, y, x, _ = cell_score.unpack(job)
        yield int(a["issue"]), int(a["lead"]), str(a["site"]), tuple(a["at"]), x[0], y


def late(root: Path):
    p = root / "final/review/decision.json"
    if digest(p) != DECISION or data.read(p)["lock"] != REGISTRATION:
        raise ValueError("Require completed FART decision")
    rec = confirm.verify(root, REGISTRATION)
    files = confirm.inventory(root, RADAR)
    n = 0
    for name, jobs in locked.plan(root).items():
        a = data.load(root / "final/issued", name, rec)
        locked.validate(a, jobs)
        for i, j in enumerate(a["lead"]):
            h = int(j)
            t = int(a["valid"][i]) - h
            radar = confirm.observe(root, files, a, i)
            if radar is not None:
                n += 1
                yield (
                    t,
                    h,
                    str(a["name"][i]),
                    tuple(a["at"][i]),
                    a["maps"][i, 0],
                    radar[2],
                )
    if n != 13500:
        raise ValueError("Missing measured forecast")


def run(root: Path, target: Path) -> None:
    if root.resolve().is_relative_to(
        target.resolve()
    ) or target.resolve().is_relative_to(root.resolve().parent.parent):
        raise ValueError("Comparison must stay separate from the forecast directory")
    output = target / "cases"
    output.mkdir(exist_ok=True)
    proof = freeze(
        target / "inputs.json",
        {
            "code": digest(Path(__file__)),
            "short": SHORT,
            "late": DECISION,
            "registration": REGISTRATION,
            "observation": RADAR,
            "arms": ["FART r29 replay", "HRRR"],
        },
    )
    rec = {}
    count = Counter()
    for kind, iterator in (("early", short), ("late", late)):
        queues = defaultdict(dict)
        for t, h, site, at, forecast, y in iterator(root):
            count[kind + "_input"] += 1
            if not scheduled(t, h):
                count[kind + "_unscheduled"] += 1
                continue
            if not np.isfinite(y).any():
                count[kind + "_empty"] += 1
                continue
            part = queues[t, h]
            if (
                site in part
                or at != center(site)
                or forecast.shape != (128, 128)
                or y.shape != forecast.shape
                or not np.isfinite(forecast).all()
                or not 4 <= h <= 48
            ):
                raise ValueError("Incompatible forecast")
            part[site] = (at, forecast, y)
            count[kind + "_cases"] += 1
        for (t, h), part in sorted(queues.items()):
            path = output / f"{t}-{h:02d}.npz"
            at, x, y = zip(*part.values(), strict=True)
            z = {
                "identity": proof,
                "time": t,
                "lead": h,
                "phase": kind,
                "site": list(part),
                "centers": np.array(at),
                "fart": np.stack(x),
                "radar": np.stack(y),
            }
            if not path.exists():
                with path.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f, **z)
                path.with_suffix(".part").replace(path)
            with np.load(path, allow_pickle=False) as f:
                if any(
                    not np.array_equal(f[k], v, equal_nan=f[k].dtype.kind == "f")
                    for k, v in z.items()
                ):
                    raise ValueError("Changed sample")
            rec[path.name] = digest(path)
        LOG.info("%s %d forecast hours %s", kind, len(queues), dict(count))
    LOG.info(
        "Verified comparison sample %s",
        freeze(
            target / "manifest.json",
            {"files": rec, "source": proof, "counts": dict(count)},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.root, a.target)
