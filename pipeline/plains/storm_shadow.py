"""Run research radar fields offline from immutable launch data.

Reproduce the current forecast before scoring any proposed change. Only the
launch scans, FART atmospheric trajectory and trained observation-only weights
are read by this module. Observations of the outcome live in a separate study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import storm_calibration_v4 as v4
from . import storm_ensemble_v3 as v3
from .echo_blend import combine
from .grids import pack, unpack
from .storm_features import ECHO_KEYS, STEPS, RadarHistory, atmosphere, projection
from .storm_model import forecast, probabilities, read_cuts, read_models
from .storm_track import Tracked
from .storm_unet import ENV_KEEP, TILE, load_checkpoint, time_features
from .storm_unet_live import DEFAULT_STRIDE, _nearest_radar_km, predict_tiled, tile_origins

LOG = logging.getLogger(__name__)
NAMES = ("reflectivity", "refl_1km")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrays(path: Path, expected: str) -> dict:
    if digest(path) != expected:
        raise ValueError(f"Changed input {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def selection(path: Path) -> dict:
    """Use the selection that actually went through the separate tile audit."""
    report = json.loads(path.with_name("verification.json").read_bytes())
    if report["selection_sha256"] != digest(path):
        raise ValueError("Research selection changed after audit")
    return json.loads(path.read_bytes())


class Spatial:
    """Reuse the same scan footprint and projection for every forecast hour."""

    def __init__(self, launch: dict, device: str, folder: Path, pins: list[str]) -> None:
        self.launch = launch
        self.device = device
        if len(pins) != 2:
            raise ValueError("Expected two research networks")
        self.models = []
        for i, pin in enumerate(pins, 1):
            path = folder / f"network-{i}.pt"
            if digest(path) != pin:
                raise ValueError("Unexpected research network")
            network, _ = load_checkpoint(path, device)
            self.models.append(self._apply(network))
        lon, lat = launch["lon"], launch["lat"]
        if not Path(__file__).with_name("nexrad_locations.json").is_file():
            raise ValueError("Missing radar locations")
        self.km = _nearest_radar_km(lon, lat)
        self.valid = np.zeros(lon.shape, bool)
        self.valid[launch["rows"], launch["cols"]] = True
        y, x = tile_origins(*lon.shape, TILE, DEFAULT_STRIDE)
        centers = np.array([
            (lon[min(i + TILE // 2, lon.shape[0] - 1), min(j + TILE // 2, lon.shape[1] - 1)],
             lat[min(i + TILE // 2, lat.shape[0] - 1), min(j + TILE // 2, lat.shape[1] - 1)], 0.0)
            for i in y for j in x
        ], np.float32)
        self.weights = projection(launch["sites"], centers)
        self.index = {(i, j): k for k, (i, j) in enumerate((i, j) for i in y for j in x)}

    def _apply(self, model: torch.nn.Module):
        def infer(x: torch.Tensor, env: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return model(x.to(self.device), env.to(self.device), t.to(self.device)).cpu()
        return infer

    def infer(self, h: int, site_weather: np.ndarray, moved: np.ndarray) -> tuple[np.ndarray, int]:
        a = self.launch
        features = (self.weights @ site_weather).astype(np.float32)[:, list(ENV_KEEP)]
        z = a["initial"]
        field, weight, tiles = predict_tiled(
            self.models, a["prev"], z[..., 2], z[..., 0], z[..., 1], moved.transpose(2, 0, 1),
            a["flow"], self.km, self.valid, lambda y, x: features[self.index[y, x]],
            time_features(int(a["hour"]), h), a["abi"], threads=1, batch_size=8,
        )
        rows, cols = a["rows"], a["cols"]
        probabilities = field[:, :, rows, cols].transpose(2, 0, 1)
        if (
            not np.all(weight[rows, cols] > 0)
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < -1e-5) | (probabilities > 1 + 1e-5))
            or np.any(np.diff(probabilities, axis=-1) > 1e-5)
        ):
            raise ValueError("Uncovered grid cell or invalid nested exceedance probabilities")
        return probabilities, tiles


def continental(launch: dict, case: dict, radar: np.ndarray, h: int) -> dict:
    """Use exactly the live confidence, continental blend, and published precision."""
    use = launch["use"]
    sky = case["sky"]
    values = combine(radar, sky[use], launch["confidence"], h, case["contrast"][use])
    if not np.isfinite(values).all() or (values[:, 1] > values[:, 0]).any():
        raise ValueError("Invalid blended radar values")
    result = {}
    for key in NAMES:
        k = ECHO_KEYS.index(key)
        field = sky[:, k].copy()
        field[use] = values[:, k]
        result[key] = unpack(key, pack(key, field[launch["selected"]]))
    return result


def verify_baseline(field: dict, reference: dict) -> None:
    """Fail before producing a candidate if the baseline cannot be reproduced."""
    for name in NAMES:
        if field[name].shape != reference[name].shape:
            raise ValueError(f"Baseline shape mismatch for {name}")
        if not np.array_equal(field[name], reference[name], equal_nan=True):
            n = (~np.isclose(field[name], reference[name], rtol=0, atol=0, equal_nan=True)).sum()
            raise ValueError(f"Baseline mismatch for {name} at {n} cells")


def simulate(
    study: Path, stamp: str, model_path: Path, device: str, *, save_tracked: bool = False
) -> None:
    hour = int(datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC).timestamp()) // 3600
    launch_dir = study / "launches" / stamp
    ref = study / "forecasts" / stamp / "r22"
    source = study / "inputs" / stamp
    archive = source / "data/plains/conus/releases/fart-echo-12-track-v1"
    tape = json.loads((launch_dir / "receipt.json").read_bytes())
    release = json.loads((ref / "receipt.json").read_bytes())
    if (
        tape["stamp"] != stamp or release["stamp"] != stamp
        or release["branch"] != "r22" or tape["sealed"] != release["inputs"]
        or release["inputs"] != digest(source / "sealed.json")
    ):
        raise ValueError("Unpaired forecast launch")
    output = study / "storm" / stamp
    output.mkdir(exist_ok=True, parents=True)
    result = output / "receipt.json"
    if result.exists():
        raise FileExistsError(result)
    a = arrays(launch_dir / "launch.npz", tape["files"]["launch.npz"])
    if int(a["hour"]) != hour or len(a["selected"]) != 867071:
        raise ValueError("Invalid launch timestamp or domain")
    selections = {k: model_path / k / "selection.json" for k in ("storm_v3", "storm_v4")}
    config = {k: selection(p) for k, p in selections.items()}
    pins = config["storm_v3"]["frozen"]
    if pins != config["storm_v4"]["frozen"]["training"]:
        raise ValueError("Candidates use different source models")
    here = Path(__file__)
    sources = {
        "storm_calibration_v4.py": config["storm_v4"]["frozen"]["source"],
        "storm_ensemble_v3.py": pins["source"],
        "storm_unet.py": pins["inference"],
        "storm_model.py": pins["decoder"],
        "storm_track.py": pins["tracking"],
    }
    for filename, pin in sources.items():
        if digest(here.with_name(filename)) != pin:
            raise ValueError(f"Changed research code {filename}")
    for filename, pin in zip(("network-1.pt", "network-2.pt", "cutoffs.npy"), pins["base"][1:], strict=True):
        if digest(archive / filename) != pin:
            raise ValueError(f"Unexpected parent model {filename}")
    models = read_models(archive)
    cuts = read_cuts(archive)
    spatial = Spatial(a, device, model_path / "storm_v3", pins["weights"])
    history = RadarHistory(a["prev"], a["initial"][..., 2], a["flow"], a["initial"][..., 0], a["initial"][..., 1])
    y, x = a["rows"], a["cols"]
    initial = history.initial[y, x]
    projection_weights = projection(a["sites"], a["points"])
    tracker = Tracked.load(json.loads(str(a["detail"])))
    tab = {}
    for h in range(1, 13):
        name = f"f{h:02d}.npz"
        case = arrays(launch_dir / name, tape["files"][name])
        if int(case["hour"]) != h:
            raise ValueError("Disordered forecast hours")
        start = time.monotonic()
        moved = history.advance(h)
        env = atmosphere(hour, h, a["first"], case["core"], case["upper"], a["sites"])
        weather = projection_weights @ env
        probs = np.empty((*initial.shape, cuts.shape[2]), np.float32)
        baseline = np.empty_like(initial)
        for region, features in history.features(y, x, weather, moved, size=16384):
            probs[region] = probabilities(models, features.astype("f2"))
            baseline[region] = forecast(probs[region], cuts[h-1], initial[region])
        delta = (history.pos[y, x] - history.origin[y, x]) / (h * STEPS)
        tracked = tracker.apply(y, x, delta, h, initial, moved[y, x], baseline)
        original = continental(a, case, tracked, h)
        verify_baseline(original, arrays(ref / name, release["fields"][name]))
        checked = time.monotonic()
        record = {}
        if save_tracked:
            # Preserve the exact radar contribution before the satellite blend.
            # Separate tests can change upstream coverage with all else fixed.
            record["tracked"] = tracked.copy()
        tiles = 0
        if h > 3:
            neural, tiles = spatial.infer(h, env, moved)
        for k, decoder in (("storm_v3", v3.combine), ("storm_v4", v4.predict)):
            field = original
            if h > 3:
                item = dict(
                    p_unet=neural, p_r12=probs, f_r12=tracked, rows=y, cols=x, init=initial,
                    lead=h, motion=moved[y, x], delta=delta,
                )
                band = config[k]["bands"]["4-6" if h <= 6 else "7-12"]
                blended, _ = decoder(item, band, tracker)
                field = continental(a, case, blended, h)
            record.update({f"{k}_{key}": arr for key, arr in field.items()})
        done = time.monotonic()
        with (output / name).open("wb") as dst:
            np.savez_compressed(dst, **record)
        tab[name] = dict(tiles=tiles, baseline_s=checked-start, research_s=done-checked, sha256=digest(output / name))
        LOG.info("%s F%02d baseline reproduced, %d tiles, %.2f s for both candidates", stamp, h, tiles, done-checked)
    result.write_text(json.dumps(dict(
        stamp=stamp, release=digest(ref / "receipt.json"), inputs=digest(launch_dir / "receipt.json"),
        files=tab, device=device, saved_tracked=save_tracked,
        completed=datetime.now(UTC).isoformat(), source=digest(Path(__file__)),
        selections={k: digest(p) for k, p in selections.items()}, production_approved=False,
        support={k: digest(here.with_name(k)) for k in (
            "storm_unet_live.py", "storm_features.py", "echo_blend.py", "echo_anchor.py",
            "nexrad_locations.json", "grids.py",
        )},
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("stamp")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--save-tracked", action="store_true", help="Save pre-blend radar values for offline checks.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    simulate(args.study, args.stamp, args.model_path, args.device, save_tracked=args.save_tracked)
