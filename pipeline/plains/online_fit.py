"""Small bounded weather-dependent residual fit for a trusted Mac trainer.

The pipe carries fixed-length arrays of normalized examples and parameters.
Neither endpoint deserializes executable model objects or remote file paths.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

ROWS = 65536
INPUTS, WIDTH, OUTPUTS = 52, 40, 5
COLUMNS = INPUTS + OUTPUTS * 2
SHAPES = ((WIDTH, INPUTS), (WIDTH,), (WIDTH, WIDTH), (WIDTH,), (OUTPUTS, WIDTH), (OUTPUTS,))
SIZE = sum(int(np.prod(shape)) for shape in SHAPES)
WIRE = np.dtype("<f4")


@dataclass(frozen=True)
class Network:
    weights: tuple[np.ndarray, ...]

    @staticmethod
    def load(payload: bytes) -> Network:
        if len(payload) != WIRE.itemsize * SIZE:
            raise ValueError("Unexpected online network dimensions")
        params = np.frombuffer(payload, dtype=WIRE)
        if not np.isfinite(params).all() or np.abs(params).max() > 8:
            raise ValueError("Unsafe online network weights")
        offset = 0
        weights = []
        for shape in SHAPES:
            last = offset + int(np.prod(shape))
            weights.append(params[offset:last].reshape(shape))
            offset = last
        return Network(tuple(weights))

    def predict(self, x: np.ndarray) -> np.ndarray:
        values = x.reshape(-1, INPUTS)
        for matrix, bias in zip(self.weights[::2], self.weights[1::2], strict=True):
            values = np.tanh(values @ matrix.T + bias)
        return values.reshape(*x.shape[:-1], OUTPUTS)


def validate(examples: np.ndarray) -> None:
    if examples.shape != (ROWS, COLUMNS) or not np.isfinite(examples).all() or np.abs(examples).max() > 6:
        raise ValueError("Invalid normalized training sample")
    mask = examples[:, -OUTPUTS:]
    if not ((mask == 0) | (mask == 1)).all() or not mask.any():
        raise ValueError("Missing or invalid observation mask")


def fit(examples: np.ndarray, device: str = "mps") -> bytes:
    """Fit from scratch each day. Abandon optional work if the Mac is hot."""
    import torch
    from torch import nn

    from .accelerator import thermal_reader, training_device

    validate(examples)
    target = training_device(device)
    thermal = thermal_reader()
    if thermal() >= 2:
        raise RuntimeError("Mac is too warm for optional training")
    torch.set_num_threads(1)
    torch.manual_seed(7127)
    net = nn.Sequential(
        nn.Linear(INPUTS, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, OUTPUTS),
        nn.Tanh(),
    ).to(target)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    rows = torch.from_numpy(np.ascontiguousarray(examples, dtype=np.float32)).to(target)
    rng = np.random.default_rng(7127)
    for _ in range(5):
        if thermal() >= 2:
            raise RuntimeError("Pausing optional fit under thermal pressure")
        order = torch.from_numpy(rng.permutation(ROWS).astype(np.int32)).to(target)
        for batch in rows.index_select(0, order).split(1024):
            x, labels, weight = batch.split((INPUTS, OUTPUTS, OUTPUTS), dim=-1)
            pred = net(x)
            loss = ((torch.sqrt((labels - pred).square() + 0.05) + 0.10 * pred.square()) * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    payload = b"".join(p.detach().cpu().numpy().astype(WIRE).tobytes() for p in net.parameters())
    Network.load(payload)
    return payload


def remote(host: str, examples: np.ndarray) -> bytes:
    """No host-specific configuration or credentials are shipped with the viewer."""
    if not re.fullmatch(r"[a-zA-Z0-9_.][a-zA-Z0-9_.-]*(@[a-zA-Z0-9_.][a-zA-Z0-9_.-]*)?", host):
        raise ValueError("Invalid trainer host")
    validate(examples)
    cmd = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=6",
        "-oStrictHostKeyChecking=yes",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        host,
        "cd ~/plains-ai && PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m pipeline.plains.online_fit",
    ]
    result = subprocess.run(
        cmd, input=examples.astype(WIRE, copy=False).tobytes(), timeout=40, check=True, capture_output=True
    )
    Network.load(result.stdout)
    return result.stdout


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    expected = ROWS * COLUMNS * WIRE.itemsize
    raw = sys.stdin.buffer.read(expected + 1)
    if len(raw) != expected:
        raise ValueError("Unexpected training request size")
    values = np.frombuffer(raw, dtype=WIRE).reshape(ROWS, COLUMNS).copy()
    sys.stdout.buffer.write(fit(values))
