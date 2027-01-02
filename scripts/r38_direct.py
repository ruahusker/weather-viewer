"""Replay the whole Pacific decoder, retaining only paired verification windows.

No truncation of native-grid motion, context, filtering or neural convolutions
at individual windows. Only the old V4 background is local to each radar.
The old windows overlap, so composite separately *after* extracting each one.
No verifying observation is needed to run this program.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_decoder as decoder
from pipeline.plains import pacific_echo as echo
from pipeline.plains import pacific_refl as pac
from pipeline.plains import pacific_structure as spatial
from scripts.r38_examples import initial
from scripts.r38_marine_archive import restore, station_key, station_signature
from scripts.r38_transfer import send
from scripts.r38_variant import Variant
from scripts.r38_windows import OBS, indices, issue_hour

LOG = logging.getLogger(__name__)


def select(
    field: np.ndarray, rows: np.ndarray, cols: np.ndarray, water: np.ndarray
) -> np.ndarray:
    """Take the exact national-grid coordinates. Never replicate out-of-window edges."""
    if field.ndim != 2 or water.shape != rows.shape or cols.shape != rows.shape:
        raise ValueError("Invalid Pacific window")
    inside = (
        (rows >= 0) & (cols >= 0) & (rows < field.shape[0]) & (cols < field.shape[1])
    )
    if np.any(~inside & (water > 0)):
        raise ValueError("Missed eligible cells")
    sample = np.full_like(water, -32.0, dtype=np.float32)
    sample[inside] = field[rows[inside], cols[inside]]
    return sample


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def ensure_manifest(dest: Path, definition: dict) -> None:
    """Publish one immutable, complete definition shared by parallel workers."""
    manifest = dest / "run.json"
    payload = json.dumps(definition, indent=2, allow_nan=False)
    if not manifest.exists():
        with tempfile.NamedTemporaryFile(dir=dest, mode="w", prefix=".run-") as tmp:
            tmp.write(payload)
            tmp.flush()
            try:
                manifest.hardlink_to(tmp.name)
            except FileExistsError:
                pass
    if json.loads(payload) != json.loads(manifest.read_text()):
        raise ValueError("Cached forecasts use a different definition")


class Run:
    """Shared weights and geometry across forecast starts."""

    def __init__(self, opt: argparse.Namespace) -> None:
        self.root = opt.root / "offhours" if opt.offhours else opt.root
        self.variant = Variant(
            opt.root,
            opt.front,
            opt.spectral,
            opt.marine,
            opt.device,
            coherent=opt.coherent,
            wave=opt.wave,
            steering=opt.steering,
            balanced=opt.balanced,
            rain_motion=opt.rain_motion,
            gradient=opt.gradient,
            renewal=opt.renewal,
            coupled=opt.coupled,
            hydro=opt.hydro,
            passive=opt.passive,
            finite_rate=opt.finite_rate,
        )
        self.settings = echo.Settings.read(opt.settings)
        names = [opt.root / "work" / k / "best.pt" for k in opt.nets]
        self.nets = [decoder.load(path, opt.device) for path in names]
        self.water = pac.ocean_grid().astype("f")
        r, c = indices()
        self.r, self.c = r[OBS], c[OBS]
        self.weights = self.water[self.r, self.c]
        self.definition = {
            **self.variant.metadata,
            "decoder": {
                k: digest(path) for k, path in zip(opt.nets, names, strict=True)
            },
            "calibration": digest(opt.settings),
            "device": opt.device,
        }
        self.life = None
        self.lifetime = None
        self.innovation = opt.innovation
        if opt.innovation:
            if not opt.life:
                raise ValueError("A radar increment requires a transition model")
            self.definition["innovation"] = True
        self.boundary = station_key(opt.station_model)
        self.station_sha = station_signature(opt.root, opt.station_model)
        if self.station_sha:
            if not opt.marine:
                raise ValueError("Mooring model requires the marine boundary")
            self.definition.update(mooring=self.station_sha)
        if opt.life:
            from pipeline.plains import pacific_lifecycle as life

            path = opt.root / "work" / opt.life / "lifecycle.pt"
            self.life = life.load(path, opt.device)
            self.life_gain = opt.life_gain
            self.definition.update(lifecycle=digest(path), life_gain=opt.life_gain)
        if self.settings.lifetime is not None:
            if not opt.innovation or opt.life != "seedChange" or opt.stream:
                raise ValueError(
                    "Paired r38 requires both growth and radar-change heads"
                )
            partner = opt.root / "work/seedDrift/lifecycle.pt"
            self.lifetime = life.load(partner, opt.device)
            self.definition.update(lifetime=digest(partner))

    def initialize(self, stamp: str) -> tuple[echo.Forecast, np.ndarray]:
        v = self.variant
        raw = initial(self.root, stamp)
        with ExitStack() as stack:

            def read(key: str):
                return stack.enter_context(np.load(self.root / key / f"{stamp}.npz"))

            goes = read("archive/goes")
            data = read("atmos")
            if v.marine:
                data = restore(data, read(self.boundary), station_sha=self.station_sha)
            history = (
                read("archive/history") if v.flow or v.steering or self.life else None
            )
            scene = bands.Scene(issue_hour(stamp), data, goes, raw, v.cloud)
            guidance = None
            lifetime = None
            if self.life is not None:
                from pipeline.plains.pacific_lifecycle import Guidance

                guidance = Guidance(
                    self.life,
                    scene,
                    goes,
                    history,
                    self.life_gain,
                    innovation=self.innovation,
                )
                if self.lifetime is not None:
                    lifetime = Guidance(
                        self.lifetime, scene, goes, history, self.life_gain
                    )
            model = spatial.Structure(
                scene,
                goes,
                history,
                v.flow,
                v.local,
                use_growth=v.growth,
                coherent=v.coherent,
                wave=v.wave,
                steering=v.steering,
                balanced=v.balanced,
                rain_motion=v.rain_motion,
                gradient=v.gradient,
                renewal=v.renewal,
                coupled=v.coupled,
            )
        if v.hydro:
            from pipeline.plains.pacific_hydro import Hydro

            model = Hydro(model, v.hydro)
        return echo.Forecast(
            model, self.nets, self.settings, self.water, guidance, lifetime
        ), raw.seconds

    @torch.inference_mode()
    def stream(self, stamp: str) -> tuple[float, float]:
        """Transfer development predictions made with full spatial context.

        Only the launch and its observations are read. Later verification
        scans and old FART outputs are never opened for this calculation.
        """
        if (
            not stamp.startswith("2025")
            or self.settings.response != "distribution"
            or not self.variant.local
        ):
            raise ValueError("Only development-year spectral models may be streamed")
        t = time.monotonic()
        model, times = self.initialize(stamp)
        started = time.monotonic()
        prob = np.empty((18, self.r.shape[0], 4, *self.r.shape[1:]), np.float16)
        support = np.empty((18, *self.r.shape), np.int8)
        for h in range(1, 19):
            score = model.scores(h, apply_structure=False)
            for j in range(4):
                prob[h - 1, :, j] = select(score[j], self.r, self.c, self.weights).clip(
                    0, 1
                )
            s = model.scene.support(h, model.target)
            z = select(s, self.r, self.c, self.weights)
            outside = (
                (self.r < 0)
                | (self.c < 0)
                | (self.r >= s.shape[0])
                | (self.c >= s.shape[1])
            )
            support[h - 1] = np.where(outside, 0, z)
        data = io.BytesIO()
        np.savez_compressed(
            data, issue=issue_hour(stamp), prob=prob, start=times, evidence=support
        )
        send(sys.stdout.buffer, stamp + ".npz", data.getvalue())
        return started - t, time.monotonic() - started

    @torch.inference_mode()
    def run(self, stamp: str, path: Path) -> tuple[float, float]:
        t = time.monotonic()
        model, clocks = self.initialize(stamp)
        clock = clocks[1]
        issue = issue_hour(stamp)
        with np.load(self.root / "controls" / path.name) as ctrl:
            if issue != int(ctrl["issue"]) or not np.array_equal(clock, ctrl["t0"]):
                raise ValueError(f"Inconsistent clocks {stamp}")
            arm = list(ctrl["arms"]).index(self.settings.background)
            base = ctrl["dbz"][:, arm].astype("f") / 100.0
        elapsed = time.monotonic() - t
        if base.shape != (18, *self.weights.shape):
            raise ValueError(f"Missing forecasts at {stamp}")
        output = np.empty_like(base)
        times = []
        for h in range(1, 19):
            start = time.monotonic()
            native = model.intensity(h)
            window = select(native, self.r, self.c, self.weights)
            w = self.settings.region(h, self.weights)
            out = self.settings.combine(base[h - 1], window, w)
            if not np.isfinite(out).all() or not np.array_equal(
                out[w == 0], base[h - 1][w == 0]
            ):
                raise ValueError("Invalid Pacific boundary")
            times.append(time.monotonic() - start)
            output[h - 1] = out
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            issue=issue,
            t0=clock,
            dbz=np.rint(output * 100).astype("i2"),
            initialize=elapsed,
            seconds=times,
        )
        tmp.replace(path)
        return elapsed, sum(times)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("settings", type=Path)
    p.add_argument("--nets", nargs="+", required=True)
    p.add_argument("--year", type=int, choices=[2025, 2026], default=2025)
    p.add_argument("--front")
    p.add_argument("--spectral")
    p.add_argument("--marine", action="store_true")
    p.add_argument("--station-model")
    p.add_argument("--coherent", action="store_true")
    p.add_argument("--wave", action="store_true")
    p.add_argument("--steering")
    p.add_argument("--life")
    p.add_argument("--innovation", action="store_true")
    p.add_argument("--life-gain", type=float, default=0.55)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--rain-motion")
    p.add_argument("--gradient", action="store_true")
    p.add_argument("--renewal", choices=("flow", "fade", "both", "phase", "source"))
    p.add_argument("--coupled", action="store_true")
    p.add_argument(
        "--hydro", help="Issued liquid-water regression name, or cold for a dry start"
    )
    p.add_argument(
        "--passive",
        action="store_true",
        help="Disable latent heat and evaporative pressure feedback",
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--stamps", nargs="+")
    p.add_argument("--offhours", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument(
        "--finite-rate",
        action="store_true",
        help="Use the subcloud droplet diffusion trial",
    )
    opt = p.parse_args()
    if opt.offhours and opt.year != 2025:
        p.error("The secondary clock study has its own development calendar")
    if opt.stream and (opt.year != 2025 or opt.offhours):
        p.error("Calibrate only on the main development sample")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(opt.threads)
    decoder = Run(opt)
    dest = decoder.root / "fixed" / opt.name
    if opt.stream:
        send(
            sys.stdout.buffer,
            "models.json",
            json.dumps(
                {**decoder.definition, "distribution": True, "native": True}, indent=2
            ).encode(),
        )
    else:
        dest.mkdir(parents=True, exist_ok=True)
        ensure_manifest(dest, decoder.definition)
    count = 0
    before = time.monotonic()
    for entry in json.loads(
        (decoder.root / "obs" / f"origins-{opt.year}.json").read_text()
    ):
        stamp = entry["stamp"]
        if not stamp.startswith(str(opt.year)):
            raise ValueError("Unexpected calendar")
        if opt.stamps and stamp not in opt.stamps:
            continue
        file = dest / f"{stamp}.npz"
        if not opt.stream and file.exists():
            continue
        if not all(
            (decoder.root / k / file.name).exists()
            for k in ("atmos", "archive/goes", "controls")
        ):
            LOG.info("%s missing launch inputs or control", stamp)
            continue
        init, decode = decoder.stream(stamp) if opt.stream else decoder.run(stamp, file)
        count += 1
        LOG.info(
            "direct %s %d init %.2fs decode %.2fs total %.1fs",
            stamp,
            count,
            init,
            decode,
            time.monotonic() - before,
        )
        if opt.limit and count >= opt.limit:
            break
    if opt.stream:
        send(sys.stdout.buffer, "end", str(count).encode())


if __name__ == "__main__":
    main()
