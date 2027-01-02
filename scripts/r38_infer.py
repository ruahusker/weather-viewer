"""Write deterministic Pacific event forecasts without opening a verification file."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_decoder as dec
from pipeline.plains.pacific_echo import moisture_support
from scripts.r38_examples import NC, NF, N, inputs, read_pack
from scripts.r38_parcels import read as read_parcels
from scripts.r38_train import tensors
from scripts.r38_transfer import send
from scripts.r38_water import read as read_water

LOG = logging.getLogger(__name__)


@torch.inference_mode()
def infer(
    a: np.ndarray,
    nets: list,
    device: str,
    omit: str = "none",
    *,
    moisture: float = 0.0,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    if not nets or len({net.distribution for net in nets}) != 1:
        raise ValueError("Incompatible decoder heads")
    if nets[0].distribution and moisture:
        raise ValueError("Legacy moisture transform requires a mean-intensity head")
    if any((net.parcels or net.water) != (extra is not None) for net in nets):
        raise ValueError("Incompatible parcel channels")
    if a.shape != (18, N, NF + NC):
        raise ValueError("Unexpected input windows")
    inputs = a.reshape(-1, NF + NC)
    out = []
    for start in range(0, len(inputs), 30):
        scalars = extra[start : start + 30].copy() if extra is not None else None
        x, c = tensors(inputs[start : start + 30].copy(), device, scalars)
        if omit == "radar":
            x[:, bands.RADAR] = 0
        if omit == "cloud":
            c[:, bands.CLOUD] = 0
        if omit == "atms":
            c[:, 38:45] = 0
        if omit == "wet":
            c[:, 14] = 0
        if omit == "spectral":
            x[:, :10] = 0
        if omit == "physics":
            c[:, 2:33] = 0
        if omit in ("physics", "parcels"):
            c[:, bands.COARSE :] = 0
        r = torch.stack([net.forecast(x, c) for net in nets]).mean(0)
        out.append(r.cpu().numpy())
    pred = np.concatenate(out).reshape(18, N, 4, 128, 128)
    if moisture and omit != "physics":
        wet = a[:, :, NF:].reshape(18, N, bands.COARSE, 32, 32)[:, :, 14].astype(
            "f"
        ) / (2 * bands.SCALE)
        for i, field in enumerate(wet):
            pred[i] = moisture_support(pred[i], field, i + 1, moisture)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite forecast")
    return pred


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("--years", type=int, nargs="+", default=[2025])
    p.add_argument("--nets", nargs="+")
    p.add_argument("--device", default="mps")
    p.add_argument("--features", default="features")
    p.add_argument(
        "--stream", action="store_true", help="Send 2025 predictions to stdout"
    )
    p.add_argument("--moisture", type=float, default=0.0)
    p.add_argument(
        "--omit",
        choices=(
            "none",
            "radar",
            "cloud",
            "atms",
            "spectral",
            "physics",
            "wet",
            "parcels",
        ),
        default="none",
    )
    opt = p.parse_args()
    if opt.stream and tuple(opt.years) != (2025,):
        p.error("Streaming is for development only")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    files = [opt.root / "work" / n / "best.pt" for n in opt.nets or [opt.run]]
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
    nets = [dec.load(path, opt.device) for path in files]
    dest = opt.root / "probability" / opt.run
    manifest = dest / "models.json"
    args = {"hashes": hashes, "omit": opt.omit, "features": opt.features}
    if nets[0].distribution:
        args["distribution"] = True
    if opt.moisture:
        args["moisture"] = opt.moisture
    if opt.stream:
        send(sys.stdout.buffer, manifest.name, json.dumps(args, indent=2).encode())
    else:
        dest.mkdir(exist_ok=True, parents=True)
        if manifest.exists() and json.loads(manifest.read_text()) != args:
            raise ValueError("Cached probabilities are from a different model")
        manifest.write_text(json.dumps(args, indent=2))
    n = 0
    t = time.monotonic()
    for year in opt.years:
        for path in inputs(opt.root / opt.features, year):
            file = dest / path.with_suffix(".npz").name
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["version"] != bands.VERSION or any(
                getattr(k, field, None) != meta.get(field)
                for k in nets
                for field in ("hydro", "source")
            ):
                raise ValueError("Feature mismatch")
            if not opt.stream and file.exists():
                with np.load(file) as old:
                    if np.array_equal(old["start"], meta["start"]):
                        continue
            a = read_pack(path)
            scalars = read_parcels(path) if nets[0].parcels else None
            if nets[0].water:
                scalars = read_water(path)
            pred = infer(
                a, nets, opt.device, opt.omit, moisture=opt.moisture, extra=scalars
            )
            src = path.parent / "evidence" / path.with_suffix(".npy").name
            extra = {"evidence": np.load(src)} if src.is_file() else {}
            tmp = file.with_suffix(".tmp.npz")
            buf = io.BytesIO()
            np.savez_compressed(
                buf if opt.stream else tmp,
                prob=pred.astype("float16"),
                start=meta["start"],
                issue=meta["issue"],
                **extra,
            )
            if opt.stream:
                send(sys.stdout.buffer, file.name, buf.getvalue())
            else:
                tmp.replace(file)
            n += 1
            if n == 1 or n % 20 == 0:
                LOG.info("%s %d %.1fs", path.stem, n, time.monotonic() - t)
    if opt.stream:
        send(sys.stdout.buffer, "end", str(n).encode())
    LOG.info("Complete %d %.1fs", n, time.monotonic() - t)


if __name__ == "__main__":
    main()
