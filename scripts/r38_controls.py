"""Historical r36c and r37 detail replays on matching Pacific radar windows.

Use each released detail pathway, in 160-cell single tiles rather than the
overlapping national lattice. Initialize both from the same observed NCR sweep.
Per-site paired noise seeds are reproducible, independent of model or outcome.
These are controls for historical testing, not archived operational forecasts.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_refl as pac
from pipeline.plains import refl_flow_v4 as flow
from pipeline.plains.archive import ROOT
from scripts.r38_windows import CENTERS, SIZE, at_launch, issue_hour, layout

LOG = logging.getLogger(__name__)
FOLDER = ROOT / "releases" / "fart-refl-flow-v4b"
VERSION = "r38-compare-1"
N = len(CENTERS)


def grid(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(
        field.astype("f"), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


class ReferenceDecoder:
    def __init__(self, device: str) -> None:
        self.device = device
        cfg = json.loads((FOLDER / "config.json").read_text())
        self.rho = float(cfg["rho"])
        self.noise = float(cfg["noise_scale"])
        if cfg["tile"] != SIZE or cfg["halo"] != 16:
            raise ValueError("Unexpected V4 geometry")
        self.net = flow.ReflDetailNetV4(
            widths=tuple(cfg["widths"]), padding_mode=cfg["padding_mode"]
        )
        ck = torch.load(
            FOLDER / "detail_v4_best.pt", weights_only=True, map_location="cpu"
        )
        self.net.load_state_dict(ck["model"])
        self.net = self.net.eval().to(device, memory_format=torch.channels_last)

    @torch.inference_mode()
    def render(
        self,
        root: Path,
        stamp: str,
        *,
        replacement: dict | None = None,
        packets: tuple[dict, dict] | None = None,
    ) -> dict:
        issue = issue_hour(stamp)
        with ExitStack() as stack:
            if packets is None:
                a, f = (
                    stack.enter_context(np.load(root / k / f"{stamp}.npz"))
                    for k in ("atmos", "reference")
                )
            else:
                a, f = packets
            if (
                int(a["issue"]) != issue
                or int(f["issue"]) != issue
                or list(f["sites"]) != list(CENTERS)
            ):
                raise ValueError("Control issue mismatch")
            fields = f["maps"].astype("f")
            driver = a["driver"][:2].astype("f")
            surface = a["surface"].astype("f")
            syn = a["syn"].astype("f")
        if replacement is not None:
            # Preserve identical surface, upper-air, observation, seed, and
            # V4 detail inputs except the coupled atmosphere and its response.
            if int(replacement["issue"]) != issue:
                raise ValueError("Wrong atmospheric replacement time")
            for key, target in (("driver", driver), ("syn", syn)):
                value = replacement[key]
                if value.shape != target[1].shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {key} replacement")
                target[1] = value
        _, _, _, _, xx, yy, water, _ = layout()
        radar = at_launch(root, stamp)
        seed = radar.dbz[1].astype("f")
        prior = np.repeat(np.where(seed >= 5, seed, -32)[None], 2, axis=0)
        # Match the paired noise process. Independent instances evolve under
        # their own wind fields from identical initial draws and innovations.
        noise = [
            [
                flow.AdvectedNoise(seed=issue * N + i, height=SIZE, width=SIZE)
                for i in range(N)
            ]
            for _ in range(2)
        ]
        maps = []
        for h in range(1, 19):
            dt = datetime.fromtimestamp((issue + h) * 3600, UTC)
            sc = flow.make_scalar_cond_v2(
                h, float(dt.hour), float(dt.timetuple().tm_yday)
            )
            pos = np.clip((h - 3) / 3, 0, len(syn[0]) - 1)
            left = int(pos)
            right = min(len(syn[0]) - 1, left + 1)
            knot = syn[:, left] + (syn[:, right] - syn[:, left]) * (pos - left)
            changes = np.concatenate(
                [
                    (surface[1, h] - surface[0, h])[[0, 3, 4]],
                    (driver[1, h] - driver[0, h])[14:16],
                ]
            )
            conds = []
            innovations = []
            for arm in range(2):
                for i, (x, y, w) in enumerate(zip(xx, yy, water, strict=True)):
                    temp, dew, u, v, p, pop, th, qpf, u700, v700, um, vm, pm = fields[
                        h, i
                    ]
                    if arm:
                        dp, du, dv, du7, dv7 = [
                            grid(c, x, y) * w.astype("f") for c in changes
                        ]
                        u = np.where(w > 0, um + du * 2.2369363, u)
                        v = np.where(w > 0, vm + dv * 2.2369363, v)
                        p = np.where(w > 0, pm + dp, p)
                        u700 = u700 + du7 * 1.9438445
                        v700 = v700 + dv7 * 1.9438445
                    ux = np.clip(u700 * (1.852 / 3), -12, 12)
                    vy = np.clip(v700 * (-1.852 / 3), -12, 12)
                    prior[arm, i] = flow.advect_f00_radar(prior[arm, i], ux, vy)
                    innovations.append(noise[arm][i].step(ux, vy, rho=self.rho))
                    phys = {
                        key: grid(driver[arm, h, j], x, y)
                        for j, key in enumerate(flow.ATMOS_PHYS_KEYS)
                    }
                    detail = flow.build_cond_channels_v2(
                        prior[arm, i],
                        h,
                        pop,
                        qpf.clip(0, 8),
                        th,
                        temp,
                        dew,
                        u,
                        v,
                        p + 1000,
                        phys,
                    )
                    large = flow.build_synoptic_tile_features(
                        *(grid(t, x, y) for t in knot[arm])
                    )
                    both = np.concatenate((detail, large))
                    conds.append(pac.condition(both, w, h) if arm else both)
            cpu = torch.from_numpy(np.stack(conds)).float()
            sup = flow.continuous_support_v2(cpu[:, : flow.COND_V2_CH])
            cc = flow.COND_V2_CH + 1
            syn_sup = ((cpu[:, cc : cc + 1] - 0.45) / 0.30).clamp(0, 1) * (
                cpu[:, 14:15] >= 0.20
            )
            sb = (
                torch.from_numpy(sc[None])
                .expand(N * 2, -1)
                .contiguous()
                .to(self.device)
            )
            z = torch.from_numpy(np.stack(innovations)[:, None]).to(self.device)
            prediction = self.net.sample(
                cpu.to(self.device),
                sb,
                z,
                noise_scale=self.noise,
                support=torch.maximum(sup, syn_sup).to(self.device),
            )
            values = flow.norm_to_dbz(prediction[:, 0].cpu().numpy())
            clean = np.stack(
                [
                    flow.despeckle_output_dbz(r, min_area=12, keep_peak_dbz=22.0)
                    for r in values
                ]
            ).reshape(2, N, SIZE, SIZE)
            clean[1] = pac.combine(clean[0], clean[1], water)
            maps.append(clean[:, :, 16:-16, 16:-16])
        data = np.stack(maps)
        if not np.isfinite(data).all():
            raise ValueError("Bad control output")
        return {
            "issue": issue,
            "version": VERSION,
            "arms": ["r36c", "r37"],
            "dbz": np.rint(data * 100).astype(np.int16),
            "t0": radar.times[1],
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(opt.threads)
    dest = opt.root / "controls"
    dest.mkdir(exist_ok=True)
    engine = ReferenceDecoder(opt.device)
    done = 0
    for year in opt.years:
        for path in sorted((opt.root / "reference").glob(f"{year}??????.npz")):
            stamp = path.stem
            file = dest / path.name
            if (
                not (opt.root / "atmos" / path.name).is_file()
                or not (opt.root / "ncr" / stamp).is_dir()
            ):
                continue
            if file.is_file():
                with np.load(file) as f:
                    if str(f["version"]) == VERSION and np.array_equal(
                        f["t0"], at_launch(opt.root, stamp).times[1]
                    ):
                        continue
            now = time.monotonic()
            data = engine.render(opt.root, stamp)
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(file)
            done += 1
            LOG.info("decoded %s %d in %.2fs", stamp, done, time.monotonic() - now)
            if opt.limit and done >= opt.limit:
                return


if __name__ == "__main__":
    main()
