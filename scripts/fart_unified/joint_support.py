"""Use native physics for new rain and the paired network for continuing rain.

Prediction uses FART's own forecast histories only. The joint terms refer
to the prior state at the fixed ground point, matching the onset targets.
The paired network sees both fixed and 700–500 hPa transported echoes.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import replay
from scripts.fart_unified import (
    arrays,
    formation,
    formation_maps,
    lagged,
    path_model,
    transition_forecast,
    transition_inputs,
    transition_model,
    transport,
    window_maps,
)

LOG = logging.getLogger(__name__)
MODES = ("weather", "point", "tail", "rotated")
GROUPS = ("extra", "fit")
PREFIX = "joint-"


def masses(z: torch.Tensor) -> torch.Tensor:
    """P(previously clear), P(previously wet and still wet), by fixed path."""
    start = transition_model.PREDICT
    n = path_model.N
    if z.shape[1:] != (start + 2 * path_model.AUX, 32, 32):
        raise ValueError("Expected hidden histories and conditional logits")
    shape = (len(z), n, n, 32 * 32)

    def fixed(i: int) -> torch.Tensor:
        return z[:, i : i + n * n].reshape(shape)

    weights = fixed(start).exp()
    p = fixed(start + path_model.AUX).sigmoid()
    # History=2*older+recent. Both 00 and 10 are dry one hour ago.
    clear = weights[:, :, 0] + weights[:, :, 2]
    continuing = weights[:, :, 1] * p[:, :, 1] + weights[:, :, 3] * p[:, :, 3]
    return torch.stack((clear, continuing), 1).reshape(len(z), 2, n, 32, 32)


def combine(
    q: np.ndarray,
    state: np.ndarray,
    code: np.ndarray,
    dry: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Mix predicted states over dry 3 km cells only, retaining unknowns."""
    n = len(q)
    if (
        q.shape != (n, 32, 32, len(formation.TARGETS))
        or dry.shape != (n, 128, 128)
        or valid.shape != dry.shape
        or code.shape != dry.shape
        or dry.dtype != bool
        or valid.dtype != bool
        or code.dtype != np.uint8
        or np.any(code > path_model.MISSING)
        or state.shape != (n, 2, path_model.N, 32, 32)
        or not np.all((q >= 0) & (q <= 1))
        or not np.all((state >= 0) & (state <= 1.000002))
        or np.any(state.sum(1) > 1.000002)
    ):
        raise ValueError("Unpaired physical and path estimates")
    blocked = dry & valid
    support = transport.pool(blocked)
    marginal = q[..., formation.TARGETS.index("no_support")].astype("f")
    onset = q[..., formation.TARGETS.index("onset")].astype("f")
    weighted = transport.pool(blocked & (code == path_model.MISSING)) * marginal
    for k in range(path_model.N):
        clear, continuing = state[:, 0, k], state[:, 1, k]
        weighted += transport.pool(blocked & (code == k)) * (clear * onset + continuing)
    return np.where(support > 0, weighted / support.clip(min=1), marginal).clip(0, 1)


@torch.inference_mode()
def posterior(
    frame: transition_inputs.Frame, nets: transition_forecast.Ensemble
) -> tuple:
    history = frame.history()
    code = path_model.states(history[0])
    x = path_model.inputs(frame, history)
    basis = transition_model.weights(frame.h)
    seeds = nets.members["latent"]
    if len(seeds) != len(transition_model.SEEDS):
        raise ValueError("Incomplete paired model")
    result = []
    for i in range(0, len(x), 64):
        sl = slice(i, i + 64)
        a = (
            torch.from_numpy(x[sl])
            .to(device=nets.device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
        )
        h = torch.from_numpy(basis[sl]).to(nets.device)
        # Average joint probabilities, never multiply seed-averaged terms.
        joint = torch.stack([masses(net(a, h)) for net in seeds]).mean(0)
        result.append(joint.cpu().numpy())
    return np.concatenate(result), code


def settings(g: str, prior: str, forecasts: str, model: str, arm: str) -> dict:
    if g not in GROUPS or arm not in MODES:
        raise ValueError("No unregistered experiments")
    return {
        "group": g,
        "mode": arm,
        "prior": prior,
        "support": forecasts,
        "paired": model,
        "code": digest(Path(__file__)),
        "source": {
            mod.__name__: digest(Path(mod.__file__))
            for mod in (
                formation,
                formation_maps,
                transition_forecast,
                transition_inputs,
                path_model,
                transition_model,
                transport,
            )
        },
    }


def run(root: Path, g: str, prior: str, forecasts: str, model: str) -> None:
    if g not in GROUPS:
        raise ValueError("Development weather only")
    lagged.setup()
    signals, rec, _ = formation_maps.lock(root, g, forecasts)
    net = replay.Generator("mps")
    paired = transition_forecast.Ensemble(root, model, ["latent"])
    source = transition_inputs.Windows(root, g, prior)
    reference = formation_maps.Drawing(root, g)
    if source.issues != reference.issues:
        raise ValueError("Calendar changed")
    targets = {
        arm: window_maps.Writer(
            root,
            g,
            PREFIX + arm,
            settings(g, prior, forecasts, model, arm),
            source.issues,
        )
        for arm in MODES
    }
    start = time.monotonic()
    for j, t in enumerate(source.issues, 1):
        frame = source.get(t)
        pair = frame.pair
        if pair is None:
            raise ValueError("No matched three-head forecast")
        _, q = arrays.read_file(signals, rec, t, "prob", (pair.s, pair.h))
        baseline, dry = reference.ref.aligned(t, pair.s, pair.h)
        if not np.array_equal(pair.b, baseline) or q.shape != (
            len(pair.s),
            len(formation.MODES),
            32,
            32,
            len(formation.TARGETS),
        ):
            raise ValueError("Different control or support head")
        w, noise = reference.weather(t, pair)
        if j == 1:
            formation_maps.check_parent(net, pair, frame.wx, w, noise, dry)
        state, code = posterior(frame, paired)
        for arm, output in targets.items():
            estimate = combine(
                q[:, formation.MODES.index(arm)], state, code, dry, pair.mask
            )
            corrected = formation.modify(pair.p, estimate, dry, pair.mask)
            z = formation_maps.draw(net, pair, corrected, frame.wx, w, noise)
            output.save(pair, z)
        LOG.info(
            "Joint initiation %s %d/%d %.1fs",
            g,
            j,
            len(source.issues),
            time.monotonic() - start,
        )
    for writer in targets.values():
        writer.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("prior")
    ap.add_argument("forecasts")
    ap.add_argument("model")
    arg = ap.parse_args()
    run(arg.root, arg.group, arg.prior, arg.forecasts, arg.model)
