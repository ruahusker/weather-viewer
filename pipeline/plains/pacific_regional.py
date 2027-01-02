"""Opt-in FART Pacific reflectivity. An issue either has all 18 leads or none.

Keep the national simulation and the r37 surface branch independent. Only
archived or live observations from the issue and FART's own atmospheric state
enter this module. Verification inputs are deliberately absent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import pacific_bands as bands
from . import pacific_boundary as boundary
from . import pacific_cloud as cloud
from . import pacific_column as column
from . import pacific_confidence as confidence
from . import pacific_decoder as decoder
from . import pacific_echo as echo
from . import pacific_feed as feed
from . import pacific_lifecycle as life
from . import pacific_rain_motion as motion
from . import pacific_refl as pac
from . import pacific_spectrum as spectrum
from . import pacific_steering as steer
from . import pacific_structure as spatial
from . import pacific_survival as survival
from . import refl_flow_v4 as flow

LOG = logging.getLogger(__name__)
VERSION = "r38-pacific-1"
FILES = (
    "cloud.pt",
    "steer.pt",
    "motion.pt",
    "spectral.pt",
    "decoder.pt",
    "settings.json",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Bundle:
    path: Path
    spec: dict
    settings: echo.Settings

    @classmethod
    def open(cls, path: Path, pin: str) -> Bundle:
        """Verify the complete issued model before deserializing any weights."""
        manifest = path / "release.json"
        if len(pin) != 64 or sha(manifest) != pin:
            raise ValueError("Wrong Pacific release")
        cfg = json.loads(manifest.read_text())
        if cfg["version"] != VERSION or cfg["renewal"] not in (
            "phase",
            "source",
            "both",
            "fade",
            None,
        ):
            raise ValueError("Unsupported Pacific forecast")
        names = set(FILES)
        if cfg["lifecycle"]:
            names.add("lifecycle.pt")
        if "lifetime.pt" in cfg["files"]:
            names.add("lifetime.pt")
        if cfg["graph"]:
            names.add("graph.pt")
        if "survival" in cfg:
            params = cfg["survival"]
            if (
                params["version"] != survival.VERSION
                or params["features"] != confidence.VERSION
                or len(params["point"]) != 4
                or "lifetime.pt" not in names
            ):
                raise ValueError("Unrecognized echo survival configuration")
            survival.shift(np.zeros((1, 3), "f"), np.ones(1, "f"), *params["point"])
            names.add("survival.pt")
        if set(cfg["files"]) != names or any(
            sha(path / n) != cfg["files"][n] for n in names
        ):
            raise ValueError("Incomplete or changed Pacific bundle")
        settings = echo.Settings.read(path / "settings.json")
        if ("lifetime.pt" in names) != (settings.lifetime is not None) or (
            settings.lifetime is not None
            and (not cfg.get("innovation") or cfg["lifecycle"] != "seedChange")
        ):
            raise ValueError("Invalid lifetime head")
        if settings.background != "r36c" or settings.response != "distribution":
            raise ValueError(
                "Expected the national FART boundary and four echo thresholds"
            )
        if not 0 <= cfg["life_gain"] <= 1:
            raise ValueError("Invalid transition weight")
        if (
            not isinstance(cfg.get("innovation", False), bool)
            or (cfg.get("innovation") and not cfg["lifecycle"])
            or (settings.core_only and not cfg.get("innovation"))
        ):
            raise ValueError("Invalid radar increment")
        return cls(path, cfg, settings)

    def series(
        self, issue: int, forecast: echo.Forecast, iy: np.ndarray, ix: np.ndarray
    ) -> Series:
        params = self.spec.get("survival")
        if params is None:
            return Series.compute(issue, forecast, iy, ix)
        head = survival.load(self.path / "survival.pt")
        return Series.compute(issue, forecast, iy, ix, head, tuple(params["point"]))

    def forecast(self, data: dict, obs: feed.Samples) -> echo.Forecast:
        issue = int(data["issue"])
        obs.check(issue)
        path = self.path
        scene = bands.Scene(
            issue, data, obs.current, obs.radar, cloud.load(path / "cloud.pt")
        )
        guide = None
        lifetime = None
        if self.spec["lifecycle"]:
            guide = life.Guidance(
                life.load(path / "lifecycle.pt"),
                scene,
                obs.current,
                obs.history,
                self.spec["life_gain"],
                innovation=self.spec.get("innovation", False),
            )
            if self.settings.lifetime:
                lifetime = life.Guidance(
                    life.load(path / "lifetime.pt"),
                    scene,
                    obs.current,
                    obs.history,
                    self.spec["life_gain"],
                )
        predictor = spatial.Structure(
            scene,
            obs.current,
            obs.history,
            None,
            spectrum.load(path / "spectral.pt"),
            coherent=True,
            wave=True,
            steering=steer.load(path / "steer.pt"),
            balanced=True,
            rain_motion=motion.load(path / "motion.pt"),
            gradient=True,
            renewal=self.spec["renewal"],
        )
        return echo.Forecast(
            predictor,
            [decoder.load(path / "decoder.pt")],
            self.settings,
            pac.ocean_grid(),
            guide,
            lifetime,
        )


@dataclass(frozen=True)
class Series:
    """Fully computed native Pacific echoes in the national active-cell order."""

    issue: int
    values: np.ndarray
    settings: echo.Settings
    offsets: np.ndarray | None = None

    @classmethod
    def compute(
        cls,
        issue: int,
        forecast: echo.Forecast,
        iy: np.ndarray,
        ix: np.ndarray,
        head: survival.Survival | None = None,
        point: tuple = (),
    ) -> Series:
        if (
            forecast.scene.scene.issue != issue
            or iy.ndim != 1
            or iy.shape != ix.shape
            or not iy.size
        ):
            raise ValueError("Misaligned Pacific series")
        water = forecast.water[forecast.region]
        if (
            iy.min() < 0
            or ix.min() < 0
            or iy.max() >= len(water)
            or ix.max() >= water.shape[1]
            or (water[iy, ix] <= 0).any()
        ):
            raise ValueError("Unexpected Pacific grid")
        frames = np.empty((18, len(iy)), dtype="f")
        if head is not None:
            cells = np.unique(np.stack((iy // 4, ix // 4), 1), axis=0).T
            history = []
        for h in range(1, 19):
            if head is None:
                intensity = forecast.intensity(h)
            else:
                intensity, features = confidence.evaluate(forecast, h)
                history.append(features[:, cells[0], cells[1]].T)
            frames[h - 1] = intensity[iy, ix]
        if not np.isfinite(frames).all() or frames.max() > 60 or frames.min() < -32:
            raise ValueError("Invalid regional intensity")
        frames.setflags(write=False)
        offsets = None
        if head is not None:
            wet = water[iy, ix].astype("f")
            weights = np.stack([survival.taper(h, wet) for h in range(1, 19)])
            evidence = survival.evidence(head, np.stack(history))
            signal = survival.reconstruct(cells, evidence, iy, ix, wet)
            offsets = survival.shift(signal, weights, *point)
            if offsets.shape != frames.shape or not np.isfinite(offsets).all():
                raise ValueError("Invalid survival fields")
            offsets.setflags(write=False)
        return cls(issue, frames, forecast.settings, offsets)

    def merge(
        self, issue: int, h: int, base: np.ndarray, idx: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """No modification to land, the radar analysis or later hours."""
        if (
            issue != self.issue
            or self.values.shape != (18, idx.size)
            or idx.shape != w.shape
            or (self.offsets is not None and self.offsets.shape != self.values.shape)
        ):
            raise ValueError("Pacific time or domain mismatch")
        if 1 <= h <= 18:
            values = self.settings.combine(
                base[idx], self.values[h - 1], self.settings.region(h, w)
            )
            values = np.round(values, 2)
            if self.offsets is not None:
                values = np.round(survival.correct(values, self.offsets[h - 1]), 2)
            base[idx] = values
        return base


@dataclass
class Initial:
    """Temporary inputs scoped to the time between analysis and marine preparation."""

    issue: int
    core: object
    context: torch.Tensor
    original: torch.Tensor
    prescribed: torch.Tensor
    control: np.ndarray
    weight: np.ndarray
    ir: np.ndarray
    motion: np.ndarray
    mw: np.ndarray

    @torch.inference_mode()
    def integrate(self, config: tuple, raw: np.ndarray) -> dict:
        ticks = torch.tensor([self.issue])
        operator = boundary.Boundary(self.core.grid, config)
        fixed = operator.apply(
            raw, self.issue, torch.from_numpy(self.control[None]), self.prescribed
        )
        evolved = column.integrate(
            self.core, self.original, fixed, self.context, ticks, self.weight
        )
        del fixed
        drivers = flow.extract_synoptic_refl_driver(
            self.core, evolved.state, self.context, evolved.wet, evolved.sat
        )

        def crop(a: np.ndarray) -> np.ndarray:
            return a[(..., *cloud.WEST)]

        return {
            "issue": self.issue,
            "state": crop(evolved.state[0].numpy()).astype("f2"),
            "driver": crop(drivers[0].numpy()).astype("f2"),
            "ir": crop(self.ir),
            "motion": crop(self.motion),
            "mw": crop(self.mw),
        }


class Trial:
    """The public r37 branch stays valid until the whole member succeeds."""

    def __init__(self, pool, issue: int, path: Path, pin: str) -> None:
        self.issue = issue
        self.bundle = Bundle.open(path, pin)
        self.samples = pool.submit(feed.observe, issue)
        self.initial = None
        self.info = {
            "state": "observations",
            "version": VERSION,
            "pin": pin,
            "first": 1,
            "last": 18,
        }

    def prepare(
        self,
        core,
        ctx,
        original,
        updated,
        control,
        weight,
        ir,
        motion,
        mw,
        reports,
        deepening,
    ) -> None:
        """Do not feed the private surface trajectory to published fields."""
        if self.bundle.spec["graph"]:
            from . import pacific_cyclone, pacific_mooring

            net = pacific_mooring.load(self.bundle.path / "graph.pt")
            prediction = pacific_mooring.at_issue(
                net, self.issue, reports, motion, ir, mw
            )
            updated = pacific_cyclone.constrain_forecast(
                core.grid, original[0].numpy(), weight, prediction, deepening[0]
            )
        self.initial = Initial(
            self.issue,
            core,
            ctx,
            original,
            torch.from_numpy(updated[None]),
            control[:, :3],
            weight,
            ir,
            motion,
            mw,
        )
        self.info["state"] = "atmosphere"

    @torch.inference_mode()
    def compute(
        self, config: tuple, raw: np.ndarray, iy: np.ndarray, ix: np.ndarray
    ) -> Series:
        if self.initial is None or not self.samples.done():
            raise ValueError("Pacific observations unavailable at launch")
        obs = self.samples.result()
        obs.check(self.issue)
        t = time.monotonic()
        data = self.initial.integrate(config, raw)
        self.initial = None
        t1 = time.monotonic()
        net = self.bundle.forecast(data, obs)
        t2 = time.monotonic()
        out = self.bundle.series(self.issue, net, iy, ix)
        self.info.update(
            state="active",
            scans=int((obs.radar.seconds > 0).sum()),
            input_s=obs.elapsed,
            atmosphere_s=round(t1 - t, 2),
            prepare_s=round(t2 - t1, 2),
            decode_s=round(time.monotonic() - t2, 2),
        )
        LOG.info("Pacific r38 prepared %s", self.info)
        return out
