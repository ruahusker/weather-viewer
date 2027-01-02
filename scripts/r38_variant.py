"""Prepare one versioned set of Pacific forecast evidence, without viewing radar outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_cloud as cloud
from pipeline.plains import pacific_front as front
from pipeline.plains import pacific_rain_motion as rain
from pipeline.plains import pacific_spectrum as spectrum
from pipeline.plains import pacific_steering as steer
from pipeline.plains import pacific_structure as spatial
from scripts.r38_examples import N, initial, pack_scene, write_pack
from scripts.r38_marine_archive import restore
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


class Variant:
    def __init__(
        self,
        root: Path,
        flow: str | None,
        local: str | None,
        marine: bool,
        device: str,
        *,
        growth: bool = True,
        coherent: bool = False,
        wave: bool = False,
        steering: str | None = None,
        balanced: bool = False,
        rain_motion: str | None = None,
        gradient: bool = False,
        coupled: bool = False,
        renewal: str | None = None,
        hydro: str | None = None,
        passive: bool = False,
        finite_rate: bool = False,
        model_dir: Path | None = None,
    ):
        self.root = root
        if model_dir is not None:
            root = model_dir
        self.flow = front.load(root / "work" / flow / "front.pt") if flow else None
        self.cloud = cloud.load(root / "work/cloud.pt")
        self.local = (
            spectrum.load(root / "work" / local / "spectral.pt", device)
            if local
            else None
        )
        self.marine = marine
        self.growth = growth
        self.coherent = coherent
        self.wave = wave
        self.balanced = balanced
        self.gradient = gradient
        self.coupled = coupled
        self.renewal = renewal
        self.rain_motion = rain.open_model(root / "work", rain_motion)
        self.steering = (
            steer.load(root / "work" / steering / "steer.pt") if steering else None
        )
        files = [root / "work/cloud.pt"]
        if steering:
            files.append(root / "work" / steering / "steer.pt")
        if rain_motion and rain_motion != "prior":
            files.append(root / "work" / rain_motion / "motion.pt")
        if flow:
            files.append(root / "work" / flow / "front.pt")
        if local:
            files.append(root / "work" / local / "spectral.pt")
        self.hydro = None
        if hydro:
            from pipeline.plains import pacific_hydro as hyd

            if not (
                coupled and steering and growth and marine and local and rain_motion
            ):
                raise ValueError(
                    "Hydrometeor solver needs coupled marine winds and launch observations"
                )
            self.hydro = hyd.Options.read(
                root, hydro, feedback=not passive, finite_rate=finite_rate
            )
            if hydro != "cold":
                files.append(root / "work" / hydro / "liquid.pt")
        elif passive or finite_rate:
            raise ValueError("Feedback ablation requires the hydrometeor solver")
        self.metadata = {
            "front": flow,
            "spectral": local,
            "marine": marine,
            "growth": growth,
            "variant": spatial.VERSION,
            "hashes": [hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
        }
        if hydro:
            self.metadata.update(hydro=hyd.VERSION, loading=hydro, passive=passive)
            if finite_rate:
                self.metadata["drop_law"] = "warm-D2-1"
        if coherent:
            self.metadata["coherent"] = True
        if renewal:
            from pipeline.plains import pacific_renewal

            if renewal not in pacific_renewal.OPTIONS or not rain_motion:
                raise ValueError("Invalid pattern experiment")
            self.metadata["renewal"] = [renewal, pacific_renewal.VERSION]
            if renewal == "source":
                if hydro:
                    raise ValueError("Select one physical predictor set")
                self.metadata["source"] = pacific_renewal.SOURCE_VERSION
        if rain_motion:
            self.metadata["rain_motion"] = rain_motion
            self.metadata["motion_version"] = rain.VERSION
        if coupled:
            from pipeline.plains import pacific_pv

            if not wave or balanced:
                raise ValueError("Select one PV solver")
            self.metadata["coupled"] = pacific_pv.VERSION
        if gradient:
            from pipeline.plains import pacific_gradient

            self.metadata["gradient"] = pacific_gradient.VERSION
        if steering:
            self.metadata["steering"] = steering

        if wave:
            from pipeline.plains.pacific_spin import VERSION

            self.metadata["wave"] = VERSION
        if balanced:
            from pipeline.plains import pacific_balance

            if not wave:
                raise ValueError("Full wind inversion requires circulation")
            self.metadata["balanced"] = pacific_balance.VERSION

    def prepare(self, stamp: str, dest: Path, *, compact: bool = False) -> bool:
        root = self.root
        resolved = self.marine and root.name == "train06"
        inputs = ["resolved" if resolved else "atmos", "archive/goes"]
        if self.marine and not resolved:
            inputs.append("marine")
        if self.flow is not None or self.steering is not None:
            inputs.append("archive/history")
        if not all((root / name / f"{stamp}.npz").exists() for name in inputs):
            return False
        if not (root / "ncr" / stamp).is_dir():
            return False
        raw = initial(root, stamp)
        meta = {
            "version": bands.VERSION,
            "issue": issue_hour(stamp),
            "start": raw.seconds.tolist(),
            **self.metadata,
        }
        info = dest / f"{stamp}.json"
        data = dest / (f"{stamp}.npz" if compact else f"{stamp}.npy")
        support = dest / "evidence" / f"{stamp}.npy"
        if (
            info.exists()
            and data.exists()
            and (not self.local or support.exists())
            and json.loads(info.read_text()) == meta
        ):
            return False
        with ExitStack() as stack:
            files = {
                k: stack.enter_context(np.load(root / k / f"{stamp}.npz"))
                for k in inputs
            }
            if resolved:
                from pipeline.plains import pacific_boundary, pacific_column

                z = files["resolved"]
                if (
                    not 2021 <= int(stamp[:4]) <= 2024
                    or stamp[-2:] not in ("06", "18")
                    or str(z["boundary"]) != pacific_boundary.VERSION
                    or str(z["version"]) != pacific_column.VERSION
                ):
                    raise ValueError("Incompatible extra training issue")
            else:
                z = (
                    restore(files["atmos"], files["marine"])
                    if self.marine
                    else files["atmos"]
                )
            scene = bands.Scene(
                issue_hour(stamp), z, files["archive/goes"], raw, self.cloud
            )
            new = spatial.Structure(
                scene,
                files["archive/goes"],
                files.get("archive/history"),
                self.flow,
                self.local,
                use_growth=self.growth,
                coherent=self.coherent,
                wave=self.wave,
                steering=self.steering,
                balanced=self.balanced,
                rain_motion=self.rain_motion,
                gradient=self.gradient,
                renewal=self.renewal,
                coupled=self.coupled,
            )
        if self.hydro:
            from pipeline.plains.pacific_hydro import Hydro

            new = Hydro(new, self.hydro)
        values = np.empty((18, N, 128, 128), np.int8) if self.local else None
        buf = pack_scene(new, evidence=values)
        write_pack(data, buf)
        if values is not None:
            temp = support.with_suffix(".tmp.npy")
            np.save(temp, values)
            temp.replace(support)
        info.write_text(json.dumps(meta))
        return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--front")
    p.add_argument("--spectral")
    p.add_argument("--marine", action="store_true")
    p.add_argument("--no-growth", action="store_true")
    p.add_argument("--coherent", action="store_true")
    p.add_argument("--wave", action="store_true")
    p.add_argument("--steering")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--rain-motion")
    p.add_argument("--gradient", action="store_true")
    p.add_argument("--renewal", choices=("flow", "fade", "both", "phase", "source"))
    p.add_argument(
        "--finite-rate",
        action="store_true",
        help="Use the subcloud droplet diffusion trial",
    )
    p.add_argument("--coupled", action="store_true")
    p.add_argument(
        "--hydro", help="Issued liquid-water regression name, or cold for a dry start"
    )
    p.add_argument(
        "--passive",
        action="store_true",
        help="Disable latent heat and evaporative pressure feedback",
    )
    p.add_argument("--compact", action="store_true")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument(
        "--min-free", type=float, default=0.0, help="Required GiB of free space"
    )
    p.add_argument("--device", default="mps")
    opt = p.parse_args()
    if not 0 <= opt.shard[0] < opt.shard[1]:
        p.error("Invalid shard")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dest = opt.root / opt.name
    (dest / "evidence").mkdir(exist_ok=True, parents=True)
    net = Variant(
        opt.root,
        opt.front,
        opt.spectral,
        opt.marine,
        opt.device,
        growth=not opt.no_growth,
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
        model_dir=opt.model_dir,
    )
    manifest = dest / "definition.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != net.metadata:
        raise ValueError("Different experiment folder required")
    manifest.write_text(json.dumps(net.metadata, indent=2))
    count = 0
    start = time.monotonic()
    for year in opt.years:
        items = json.loads((opt.root / "obs" / f"origins-{year}.json").read_text())
        for item in items[opt.shard[0] :: opt.shard[1]]:
            if opt.min_free:
                import shutil

                if shutil.disk_usage(dest).free < opt.min_free * 2**30:
                    raise RuntimeError("Scratch storage reserve reached")
            if net.prepare(item["stamp"], dest, compact=opt.compact):
                count += 1
                if count == 1 or count % 10 == 0:
                    LOG.info(
                        "%s %d %.1fs", item["stamp"], count, time.monotonic() - start
                    )
                if opt.limit and count >= opt.limit:
                    return
    LOG.info("Complete %d in %.1fs", count, time.monotonic() - start)


if __name__ == "__main__":
    main()
