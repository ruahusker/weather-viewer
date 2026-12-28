"""Issue complete three-hour forecasts for the transition comparison.

Keep forecast generation disjoint from the verification commands. Negative
controls reverse the wind without changing any other forecast input.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_unified import lagged, path_model, window_maps
from scripts.fart_unified import transition_forecast as pred
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_model as net

LOG = logging.getLogger(__name__)
SPEC = {
    **{k: (k, "advect", "joint") for k in net.ARMS},
    **{k: (k, "advect", "joint") for k in path_model.ARMS},
    **{k + "-off": (k, "none", "joint") for k in path_model.ARMS},
    **{k + "-reverse": (k, "reverse", "joint") for k in path_model.ARMS},
    **{k + "-place": (k, "advect", "place") for k in path_model.ARMS},
    **{k + "-only": (k, "advect", "condition") for k in path_model.ARMS},
    "reverse": ("both", "reverse", "joint"),
    "off": ("both", "none", "joint"),
    "observed-reverse": ("observed", "reverse", "joint"),
    "observed-off": ("observed", "none", "joint"),
    **{k + "-place": (k, "advect", "place") for k in ("both", "observed")},
    **{k + "-only": (k, "advect", "condition") for k in ("advect", "both", "observed")},
}
PREFIX = "shift-"


def arguments(keys: list[str]) -> tuple:
    if not keys or len(set(keys)) != len(keys) or any(k not in SPEC for k in keys):
        raise ValueError("Select distinct transition models")
    arms = sorted({SPEC[k][0] for k in keys})
    if set(arms) & set(path_model.ARMS) and not set(arms) <= set(path_model.ARMS):
        raise ValueError("Separate the paired forecasts")
    if "observed" in arms and len(arms) != 1:
        raise ValueError("Keep separate training receipts")
    return arms, arms == ["observed"]


def specification(key: str, model: str, prior: str) -> dict:
    return {
        "map": list(SPEC[key]),
        "weights": model,
        "priors": prior,
        "center": window_maps.WEIGHT,
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (pred, src, net, lagged, src.transport, path_model)
        },
        "code": digest(Path(__file__)),
    }


def run(root: Path, group: str, prior: str, model: str, keys: list[str]) -> None:
    lagged.setup()
    arms, radar = arguments(keys)
    ensemble = pred.Ensemble(root, model, arms, radar)
    source = src.Windows(root, group, prior)
    parents = window_maps.Reader(root, group)
    targets = {
        k: window_maps.Writer(
            root, group, PREFIX + k, specification(k, model, prior), source.issues
        )
        for k in keys
    }
    start = time.monotonic()
    for j, t in enumerate(source.issues, 1):
        a = source.get(t)
        if a.pair is None:
            raise ValueError("No baseline")
        base = window_maps.centered(*parents.get(a.pair))
        for flow in sorted({SPEC[k][1] for k in keys}):
            probabilities = ensemble.issue(a, flow)
            for key, writer in targets.items():
                arm, move, method = SPEC[key]
                if move != flow:
                    continue
                offset = pred.correction(probabilities, arm, method, a.mask)
                z = pred.translate(base, offset, a.mask, a.h)
                if not np.array_equal(base >= 5, z >= 5):
                    raise ValueError("Changed full-radar footprint")
                writer.save(a.pair, z)
        if j in (1, 10, len(source.issues)) or j % 80 == 0:
            LOG.info(
                "Transition %s %d/%d %.1fs",
                group,
                j,
                len(source.issues),
                time.monotonic() - start,
            )
    for w in targets.values():
        w.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=window_maps.SOURCE)
    ap.add_argument("prior")
    ap.add_argument("model")
    ap.add_argument("keys", nargs="+", choices=SPEC)
    a = ap.parse_args()
    run(a.root, a.group, a.prior, a.model, a.keys)
