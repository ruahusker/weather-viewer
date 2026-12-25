"""Package a reproducible, immutable FART release from local artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .air import AirBlend
from .archive import ROOT
from .calibration import Calibration
from .ceiling import Ceiling
from .cloud import Correction
from .columns import Interpolator
from .coverage import HORIZON, NATIONAL
from .cwop import Response as CommunityResponse
from .cwop import validation_summary
from .daily import Daily
from .doppler import Response as DopplerResponse
from .echo_strength import Strength
from .echo_window import EchoWindow
from .flash_potential import Potential
from .forecast import Forecaster
from .fusion import BASELINE, DIRECT, KINDS, Module
from .ground_response import Response
from .gusts import GustModel
from .immediate import Immediate
from .interpolation import SURFACE_PROJECTION
from .layer_calibration import LayerCalibration
from .observations import instant
from .ocean import Marine
from .phase import Phase
from .precip import Precipitation
from .products import (
    ECHO_WINDOW,
    ENERGY,
    FLASH_ACTIVITY,
    GUSTS,
    INTENSITY,
    RANGE_PRODUCTS,
    SNOW_6H,
    SNOWPACK,
    STRENGTH,
)
from .ranges import Ranges
from .records import GAUGE_QC
from .road_adjustment import Adjustment
from .snow_interval import SnowInterval
from .snow_water import SnowWater
from .snowpack import Snow
from .surface_response import SurfaceResponse
from .tracking import INTENSITY_WEIGHTS, Refinement
from .training import site_signature

LOG = logging.getLogger(__name__)


def preview_digest(manifest: dict) -> str:
    """Identify the exact preview, including all its weight and report hashes."""
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def public_preview(manifest: dict) -> bool:
    """Only an explicitly pinned preview may be served by the live publisher."""
    if manifest.get("preview") is not True:
        return False
    try:
        pinned = (ROOT / "public-preview.sha256").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return False
    return pinned == preview_digest(manifest)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def layer_scores(report: dict, h: str) -> dict:
    """Keep the sensor tests separate from the station and sounding cohorts."""
    levels = report.get("columns", {})
    band = next(
        k
        for k in ("1-6", "7-12", "13-24", "25-36", "37-48", "49-60")
        if int(h) <= int(k.split("-")[1])
    )
    column = levels.get("groups", {}).get(band, {})
    keys = (
        "frzlvl",
        "srh_01km",
        "srh_03km",
        "shear_06km",
        "cape",
        "cin",
        *ENERGY,
        "lcl",
        "pwat",
    )
    indices = ("wet_bulb_2m", "apparent_temp", "rh_2m")
    row = report["by_hour"][h]
    output = {
        "thermal": {k: row[k] for k in indices if k in row},
        "profiles": {k: column[k] for k in keys if k in column},
        "pressure": {
            mb: {
                name: {
                    k: v
                    for k, v in values.items()
                    if k in ("n", "mae", "previous_mae", "bias")
                }
                for name, values in variables.items()
            }
            for mb, variables in levels.get("pressure", {}).get(band, {}).items()
        },
        "launches": len(levels.get("sites", [])),
        "band": band,
    }
    sensors = report.get("sensors", {})
    beams = {}
    for key in ("echo", "radar", "flash", "glm"):
        cells = sensors.get(key, {}).get("by_hour", {}).get(h, {})
        for name in ("echo_20dbz", "echo_35dbz", "flash_40km"):
            if name in cells:
                beams[key + "/" + name] = cells[name]
    strength = report.get("strength", {})
    for key in ("direct", "radar"):
        data = strength.get(key, {}).get("by_hour", {}).get(h)
        if data and "echo_45dbz" in strength["products"]:
            beams[("echo" if key == "direct" else key) + "/echo_45dbz"] = data["strong"]
        if data and "echo_p90" in strength["products"]:
            output[key + "_p90"] = {
                k: data[k] for k in ("n", "observed_above", "skill")
            }
    output["sensor_scores"] = beams
    return output


def scorecard(report: dict) -> dict:
    result = {
        "first": report["first"],
        "last": report["last"],
        "starts": report["starts"],
        "sites": report["sites"],
    }
    reference = report.get("reference", {})
    if reference:
        result["reference_sites"] = len(reference["stations"])
        distances = [s["nearest_input_km"] for s in reference["stations"]]
        result["distance_km"] = [min(distances), max(distances)]
    if report.get("cwop"):
        result["cwop"] = validation_summary(report["cwop"])
    if report.get("motion"):
        result["motion"] = report["motion"]
    if report.get("doppler", {}).get("bands"):
        result["doppler"] = {
            k: report["doppler"][k]
            for k in ("attempted", "volumes", "applied", "bands", "distance")
        }
    if report.get("gusts", {}).get("products"):
        wind = report["gusts"]
        result["gusts"] = {
            k: wind[k] for k in ("sites", "products", "earliest", "last")
        }
        result["gusts"]["groups"] = {
            name: {
                key: {k: v for k, v in row.items() if k != "reliability"}
                for key, row in group.items()
            }
            for name, group in wind["groups"].items()
        }
    if report.get("daily"):
        result["daily"] = {
            key: {k: v for k, v in row.items() if k != "reliability"}
            for key, row in report["daily"]["combined"].items()
            if key in report["daily"]["products"]
        }
    if report.get("interval", {}).get("products"):
        snow = report["interval"]
        result["interval"] = {
            "sites": snow["sites"],
            "products": snow["products"],
            "by_hour": {
                h: {
                    key: {k: v for k, v in values.items() if k != "reliability"}
                    for key, values in row.items()
                    if key in snow["products"]
                }
                for h, row in snow["by_hour"].items()
                if h in ("6", "12", "24", "48", "60")
            },
        }
    if report.get("phase", {}).get("products"):
        result["phase"] = {
            h: r
            for h, r in report["phase"]["by_hour"].items()
            if h in ("1", "6", "12", "24", "48", "60")
        }
        result["phase_radar"] = report["phase"].get("radar", {})
    if report.get("immediate"):
        result["immediate"] = report["immediate"]["groups"]
    if report.get("echo_window", {}).get("products"):
        radar = report["echo_window"]
        result["echo_window"] = {
            "groups": {
                name: {
                    key: {k: v for k, v in item.items() if k != "reliability"}
                    for key, item in group.items()
                }
                for name, group in radar["groups"].items()
            },
            "starts": radar["starts"],
            "radar_starts": radar["radar_starts"],
        }
    if report.get("ocean"):
        result["ocean"] = report["ocean"]["groups"]
    if report.get("snow", {}).get("products"):
        result["snow"] = {
            mode: {
                key: row.get(key)
                for key in (
                    "n",
                    "snow",
                    "snow_weeks",
                    "mae",
                    "persistence",
                    "snow_or_initial_mae",
                    "snow_or_initial_persistence",
                    "rmse",
                    "persistence_rmse",
                )
            }
            for mode in ("sparse", "full")
            for row in (report["snow"][mode][f"0-{HORIZON}"],)
        }
    result["by_hour"] = {}
    for h in ("1", "3", "6", "12", "24", "36", "48", "54", "60"):
        if h not in report["by_hour"] and int(h) > 48:
            continue
        row = report["by_hour"][h]
        t = row["temp_f"]
        result["by_hour"][h] = {
            **layer_scores(report, h),
            **({"change": report["comparison"]["leads"][h]} if "comparison" in report else {}),
            "pairs": t["pairs"],
            "temp_mae": t["paired_mae"],
            "persistence": t["persistence"],
            "coverage": t["p10_p90_coverage"],
            "ranges": row.get("ranges", {}),
            "pop_skill": row["pop"]["brier_skill"],
            "dew_mae": row["dew_f"]["mae"],
            "wind_mae": row["wind_mph"]["mae"],
            "daily_cycle": t.get("daily_cycle"),
            "interval": t.get("interval95", {}).get("mae"),
            "by_state": row.get("states"),
            "extremes": t.get("extremes"),
            "freezing": row.get("prob_freeze", {}).get("brier_skill"),
            "heat": row.get("prob_heat", {}).get("brier_skill"),
            "rain": {
                k: row["pop"].get(k)
                for k in ("n", "observed", "predicted", "reliability")
            },
            "rain_six": row.get("pop6", {}).get("brier_skill"),
            "rain_amount": row.get("rain_24h_in"),
            "events": {
                k: v["seasonal"]
                for k, v in row.items()
                if isinstance(v, dict)
                and "seasonal" in v
                and (
                    k not in INTENSITY
                    or k in report.get("precip", {}).get("products", [])
                )
            },
            "reference": reference.get("by_hour", {}).get(h),
        }
    return result


def check_selection(meta: dict, info: dict, name: str) -> None:
    """Training examples must be out of sample. Development uses the exact shipping core."""
    train = info["train"]
    selection = info["selection"]
    if (
        train["selection"]
        or train["trained_until"] > train["start"]
        or train["start"] >= train["end"]
        or train["end"] > selection["start"]
        or selection["start"] >= selection["end"]
        or not selection["selection"]
        or instant(selection["end"])
        > datetime.fromisoformat(meta["evaluation"]["first"])
        or selection["members"] != [meta["files"][m] for m in meta["members"]]
        or selection["calibration"] != meta["files"]["calibration.npz"]
        or selection["terrain"] != meta["files"]["terrain.npy"]
        or selection["softness"] != meta["softness"]
        or selection.get("projection") != SURFACE_PROJECTION
        or train.get("projection") != SURFACE_PROJECTION
        or train.get("gauge_qc") != [GAUGE_QC] * len(train["members"])
        or selection.get("gauge_qc") != [GAUGE_QC] * len(meta["members"])
    ):
        raise ValueError(
            f"{name} selection and forecast periods or weights do not match"
        )


def check_verification(
    meta: dict, name: str, filename: str, info: dict, report: dict
) -> None:
    """Verify component identity, time coverage and all selected products."""
    check_selection(meta, info, name)
    record = report[name]
    if (
        record["model"] != meta["files"][filename]
        or info["selection"]["end"] > record["first"]
        or instant(record["first"])
        < datetime.fromisoformat(meta["evaluation"]["first"]) - timedelta(days=2)
        or instant(record["first"])
        > datetime.fromisoformat(meta["evaluation"]["first"])
        or instant(record["end"]) <= datetime.fromisoformat(meta["evaluation"]["last"])
        or record.get("products", []) != info.get("products", [])
    ):
        raise ValueError(f"Independent verification required for {name}")


@dataclass
class Release:
    path: Path
    manifest: dict
    forecaster: Forecaster
    calibration: Calibration
    terrain: np.ndarray
    sensors: dict[str, Module]
    vertical: Interpolator | None
    daily: Daily | None = None
    cloud: Correction | None = None
    roads: Adjustment | None = None
    precip: Precipitation | None = None
    ground: Response | None = None
    snow: Snow | None = None
    strength: Strength | None = None
    tracking: Refinement | None = None
    air: AirBlend | None = None
    gusts: GustModel | None = None
    residual: SurfaceResponse | None = None
    rural: Adjustment | None = None
    interval: SnowInterval | None = None
    doppler: DopplerResponse | None = None
    layers: LayerCalibration | None = None
    phase: Phase | None = None
    ocean: Marine | None = None
    immediate: Immediate | None = None
    echo_window: EchoWindow | None = None
    ranges: Ranges | None = None
    cwop: CommunityResponse | None = None
    ceiling: Ceiling | None = None
    water: SnowWater | None = None
    activity: Potential | None = None

    @classmethod
    def load(cls, path: Path) -> Release:
        path = path.resolve(strict=True)
        meta = json.loads((path / "manifest.json").read_text())
        if meta.get("horizon", 48) != HORIZON:
            raise ValueError("Wrong forecast length")
        if meta["inventory"] != site_signature():
            raise ValueError("Incompatible station registry")
        if not meta["preview"] and meta.get("projection") != SURFACE_PROJECTION:
            raise ValueError("Incompatible surface projection")
        for filename, expected in meta["files"].items():
            if Path(filename).name != filename or digest(path / filename) != expected:
                raise ValueError("Plains release failed integrity check")
        for filename, expected in meta["geography"].items():
            if digest(ROOT / filename) != expected:
                raise ValueError("Changed state mask or topography")
        activity = None
        if meta.get("activity") or {"flash_potential.pt", "flash_short.test.json"} & meta["files"].keys():
            from .short_flashes import verify_bundle

            required = {"flash.pt", "glm.pt", "flash_potential.pt", "flash_short.test.json"}
            if (
                meta.get("activity") != [FLASH_ACTIVITY]
                or not required <= meta["files"].keys()
                or not {"flash", "glm"} <= set(meta["sensors"])
            ):
                raise ValueError("Incomplete lightning activity bundle")
            verify_bundle(path, json.loads((path / "flash_short.test.json").read_text()))
            activity = Potential.load(path / "flash_potential.pt")
        model = Forecaster([path / filename for filename in meta["members"]])
        if not meta["preview"] and any(
            m.get("gauge_qc") != GAUGE_QC for m in model.meta
        ):
            raise ValueError(
                "Missing gauge coverage check for core precipitation training"
            )
        calibration = Calibration.load(path / "calibration.npz")
        if any(m["split"] > calibration.first for m in model.meta):
            raise ValueError("Calibration overlaps model training")
        terrain = np.load(path / "terrain.npy", allow_pickle=False)
        if terrain.shape != (13, 2) or not np.isfinite(terrain).all():
            raise ValueError("Invalid lapse-rate coefficients")
        sensors = {}
        test_start = datetime.fromisoformat(meta["evaluation"]["first"])
        community = None
        if "cwop.json" in meta["files"]:
            community = CommunityResponse.load(path / "cwop.json")
            validation = json.loads((path / "cwop.test.json").read_text())
            expected = [
                meta["files"][f]
                for f in [*meta["members"], "terrain.npy", "calibration.npz"]
            ]
            if (
                not NATIONAL
                or "cwop.test.json" not in meta["files"]
                or community.info.get("test") is not False
                or not validation.get("test")
                or community.info["last"] + 6 >= validation["first"]
                or community.info["inputs"] != expected
                or validation["inputs"] != expected
                or community.info["gain"] != validation["gain"]
                or validation["verification_issues"] < 80
                or community.info["heldout_asos_folds"] != 4
                or community.info.get("year") != 2025
                or validation.get("year") != 2026
                or validation.get("version") != community.info["version"]
                or instant(validation["first"]).year != 2026
                or instant(validation["last"] + 6).year != 2026
                or validation["last"] <= validation["first"]
                or calibration.cutoff >= validation["first"]
                or any(m["end"] > validation["first"] for m in model.meta)
                # A preview shows development scores for the core. The community
                # response always requires a separate, later ASOS test.
                or (
                    not meta["preview"]
                    and instant(community.info["last"] + 6) >= test_start
                )
                or meta["evaluation"].get("cwop") != validation_summary(validation)
                or json.loads((path / "verification.json").read_text()).get("cwop")
                != validation
            ):
                raise ValueError("Inconsistent CWOP validation")
        for name in meta.get("sensors", {}):
            if name not in KINDS:
                raise ValueError("Unknown sensor component")
            sensor = Module.load(path / f"{name}.pt", name)
            if not meta["preview"]:
                check_selection(meta, sensor.info, "sensor")
            sensors[name] = sensor
        for child, parent in BASELINE.items():
            if child in sensors and parent not in sensors:
                raise ValueError(f"Missing {parent} baseline for {child}")
        strength = (
            Strength.load(path / "strength.pt")
            if "strength.pt" in meta["files"]
            else None
        )
        if strength:
            links = strength.info["weights"]
            if "echo" not in sensors or any(
                links.get(k) != meta["files"][k + ".pt"]
                for k in ("echo", "radar")
                if k in sensors
            ):
                raise ValueError("Incompatible radar intensity components")
        if not meta["preview"] and (
            instant(calibration.cutoff) >= test_start
            or any(instant(m["end"]) > test_start for m in model.meta)
        ):
            raise ValueError("The evaluation overlaps selection or calibration")
        vertical = None
        if "vertical.npz" in meta["files"]:
            vertical = Interpolator.load(path / "vertical.npz")
            if not meta["preview"] and instant(vertical.cutoff) >= test_start:
                raise ValueError("Vertical interpolation selection overlaps evaluation")
        daily = None
        if "daily.pt" in meta["files"]:
            daily = Daily.load(path / "daily.pt")
            if (
                not daily.info["products"]
                or list(daily.info["products"]) != meta["daily"]
            ):
                raise ValueError("Wrong daily product list")
            if not meta["preview"]:
                check_selection(meta, daily.info, "daily")
        cloud = None
        tracking = None
        if "tracking.pt" in meta["files"]:
            tracking = Refinement.load(path / "tracking.pt")
            info = tracking.info
            selected = info["selected"]
            if (
                not selected
                or selected != [h for h in (1, 2, 3) if h in selected]
                or info["intensity"] != INTENSITY_WEIGHTS
            ):
                raise ValueError("Incompatible NEXRAD correction")
            if not meta["preview"]:
                from .train_tracking import acceptable

                tests = meta["evaluation"]["motion"]
                report_radar = tests["radar"]
                windows = info["windows"]
                if (
                    f"{max(info['years']) + 1}-01-01" > windows["selection"][0]
                    or windows["selection"][1] > tests["first"]
                    or tests["end_exclusive"] <= meta["evaluation"]["last"][:10]
                    or report_radar["model"] != meta["files"]["tracking.pt"]
                    or report_radar["selection"]
                    or report_radar["hours"] != selected
                    or not all(
                        acceptable(info["development"]["by_hour"][str(h)])
                        for h in selected
                    )
                ):
                    raise ValueError("Independent echo tracking verification required")
        if "cloud.pt" in meta["files"]:
            cloud = Correction.load(path / "cloud.pt")
            windows = cloud.info["windows"]
            if not meta["preview"]:
                tests = meta["evaluation"]["motion"]
                if (
                    windows["train"][1] > windows["selection"][0]
                    or windows["selection"][1] > tests["first"]
                    or tests["cloud"]["model"] != meta["files"]["cloud.pt"]
                    or tests["cloud"]["selection"]
                    or cloud.info["training_scenes"] < 300
                    or not cloud.weight.any()
                ):
                    raise ValueError("Ineligible cloud training, dates or evaluation")
        networks = {}
        for network in ("roads", "rural"):
            filename = network + ".npz"
            if filename not in meta["files"]:
                continue
            component = Adjustment.load(path / filename)
            if component.rural != (network == "rural"):
                raise ValueError("Inconsistent thermometer network")
            networks[network] = component
            if not meta["preview"]:
                test = json.loads((path / "verification.json").read_text())[network]
                selected = component.info["forecast"]
                sources = {
                    "members": [meta["files"][m] for m in meta["members"]],
                    "terrain": meta["files"]["terrain.npy"],
                    "calibration": meta["files"]["calibration.npz"],
                    "projection": SURFACE_PROJECTION,
                }
                if component.rural:
                    sources["roads"] = meta["files"].get("roads.npz")
                if (
                    not selected["selection"]
                    or test["selection"]
                    or not component.gain.any()
                    or instant(component.info["training_end"])
                    > datetime.fromisoformat(selected["first"])
                    or instant(component.info["selection_end"]) > test_start
                    or datetime.fromisoformat(test["first"])
                    < instant(component.info["selection_end"])
                    or datetime.fromisoformat(test["first"]) > test_start
                    or datetime.fromisoformat(test["end"])
                    <= datetime.fromisoformat(meta["evaluation"]["last"])
                    or test["model"] != meta["files"][filename]
                    or selected["sources"] != sources
                    or test["sources"] != sources
                    or meta["softness"] != 0.4
                ):
                    raise ValueError(
                        "Incompatible thermometer adjustment or evaluation"
                    )
        precip = (
            Precipitation.load(path / "precip.pt")
            if "precip.pt" in meta["files"]
            else None
        )
        gusts = (
            GustModel.load(path / "gusts.pt") if "gusts.pt" in meta["files"] else None
        )
        residual = (
            SurfaceResponse.load(path / "residual.pt")
            if "residual.pt" in meta["files"]
            else None
        )
        interval = (
            SnowInterval.load(path / "interval.npz")
            if "interval.npz" in meta["files"]
            else None
        )
        echo_window = (
            EchoWindow.load(path / "echo_window.pt")
            if "echo_window.pt" in meta["files"]
            else None
        )
        ranges = (
            Ranges.load(path / "ranges.npz") if "ranges.npz" in meta["files"] else None
        )
        if bool(meta.get("ranges")) != bool(ranges):
            raise ValueError("Prediction intervals do not match bundled weights")
        ceiling = None
        if "ceiling.npz" in meta["files"]:
            if "ceiling.test.json" not in meta["files"]:
                raise ValueError("Missing ASOS ceiling test")
            ceiling = Ceiling.load(path / "ceiling.npz")
            ceiling.check_replay(meta, json.loads((path / "ceiling.test.json").read_text()))
        if bool(meta.get("ceiling")) != bool(ceiling):
            raise ValueError("Ceiling availability does not match bundled weights")
        water = None
        if "water.npz" in meta["files"]:
            if "water.test.json" not in meta["files"] or "snow.pt" not in meta["files"]:
                raise ValueError("Snow water requires verified depth and water weights")
            water = SnowWater.load(path / "water.npz")
            water.check_replay(meta, json.loads((path / "water.test.json").read_text()))
        if meta.get("water", []) != (["weasd"] if water else []):
            raise ValueError("Snow water availability does not match bundled weights")
        if bool(meta.get("echo_window")) != bool(echo_window):
            raise ValueError("Six-hour radar products do not match bundled weights")
        phase = Phase.load(path / "phase.npz") if "phase.npz" in meta["files"] else None
        immediate = (
            Immediate.load(path / "immediate.npz")
            if "immediate.npz" in meta["files"]
            else None
        )
        if immediate and not immediate.gain.any():
            raise ValueError("Inactive recent error response")
        ocean = (
            Marine.load(path / "ocean.npz") if "ocean.npz" in meta["files"] else None
        )
        if ocean and not ocean.gain:
            raise ValueError("Inactive ocean response")
        doppler = (
            DopplerResponse.load(path / "doppler.npz")
            if "doppler.npz" in meta["files"]
            else None
        )
        ground = (
            Response.load(path / "ground.npz")
            if "ground.npz" in meta["files"]
            else None
        )
        snow = Snow.load(path / "snow.pt") if "snow.pt" in meta["files"] else None
        air = AirBlend.load(path / "air.pt") if "air.pt" in meta["files"] else None
        layers = (
            LayerCalibration.load(path / "layers.npz")
            if "layers.npz" in meta["files"]
            else None
        )
        if layers and (not air or not vertical):
            raise ValueError(
                "Pressure-level adjustments need the selected balloon networks"
            )
        if doppler and (not air or not vertical or not doppler.gain.any()):
            raise ValueError(
                "Velocity corrections require a selected upper-air blend and profiles"
            )
        if not meta["preview"]:
            report = json.loads((path / "verification.json").read_text())
            if ranges:
                metrics = {
                    p.removesuffix("_p10")
                    for p in ranges.products()
                    if p.endswith("_p10")
                }
                if any(
                    set(row.get("ranges", {})) != metrics
                    or any(
                        not (
                            m.get("n", 0) > 0
                            and 0 <= m["coverage"] <= 1
                            and m["width"] > 0
                        )
                        for m in row["ranges"].values()
                    )
                    for row in report["by_hour"].values()
                ):
                    raise ValueError("Missing hourly interval verification")
            if echo_window:
                test = report["echo_window"]
                dependencies = {
                    f: meta["files"][f]
                    for f in ("echo.pt", "radar.pt", "strength.pt")
                    if f in meta["files"]
                }
                if (
                    test.get("selection", True)
                    or test.get("weights") != dependencies
                    or test.get("leads") != list(range(6, HORIZON + 1))
                    or test.get("starts") != report["starts"]
                    or not all(
                        set(row) == set(meta["echo_window"])
                        for row in test["groups"].values()
                    )
                    or set(test["groups"])
                    != (
                        {"6-12", "13-24", "25-36", "37-48", f"{HORIZON}-{HORIZON}"}
                        | ({"49-60"} if NATIONAL else set())
                    )
                ):
                    raise ValueError(
                        "Six-hour radar verification did not cover the published system"
                    )
            source = {
                "members": [meta["files"][m] for m in meta["members"]],
                "inventory": meta["inventory"],
                "terrain": meta["files"]["terrain.npy"],
                "softness": meta["softness"],
                "projection": SURFACE_PROJECTION,
                "calibration": meta["files"]["calibration.npz"],
            }
            if doppler:
                test = report["doppler"]
                dev = doppler.info
                expected = {
                    "members": source["members"],
                    "air": meta["files"]["air.pt"],
                    "inventory": source["inventory"],
                }
                if layers:
                    expected["layers"] = meta["files"]["layers.npz"]
                if (
                    dev["sources"] != expected
                    or test["sources"] != expected
                    or test["model"] != meta["files"]["doppler.npz"]
                    or dev["year"] >= test["year"]
                    or datetime.fromisoformat(dev["last"]) + timedelta(hours=6)
                    > test_start
                    or datetime.fromisoformat(test["first"]) < test_start
                    # Both test sets must finish within the same verification window.
                    # Wind starts need at most 6 future hours, core starts need the full horizon.
                    or datetime.fromisoformat(test["last"]) + timedelta(hours=6)
                    > datetime.fromisoformat(meta["evaluation"]["last"])
                    + timedelta(hours=HORIZON)
                    or any(
                        r["volumes"] < 750 or r["applied"]["n"] < 25
                        for r in (test, dev)
                    )
                    or dev["bands"].keys() != test["bands"].keys()
                ):
                    raise ValueError(
                        "Incompatible Doppler calibration or independent verification"
                    )
            if (
                report.get("development", True)
                or report.get("source", {}).get("ranges")
                != meta["files"].get("ranges.npz")
                or report.get("source", {}).get("residual")
                != meta["files"].get("residual.pt")
                or report.get("source", {}).get("immediate")
                != meta["files"].get("immediate.npz")
                or report.get("source", {}).get("ocean")
                != meta["files"].get("ocean.npz")
                or any(
                    report.get("source", {}).get(key) != expected
                    for key, expected in source.items()
                )
                or set(report["by_hour"]) != {str(h) for h in range(1, HORIZON + 1)}
            ):
                raise ValueError(
                    "A complete independent combined evaluation is required"
                )
            if vertical:
                columns = report["columns"]
                expected = dict(
                    source,
                    vertical=meta["files"]["vertical.npz"],
                    air=meta["files"].get("air.pt"),
                    layers=meta["files"].get("layers.npz"),
                )
                if (
                    columns.get("source") != expected
                    or columns["selection"]
                    or not columns.get("pressure")
                    or datetime.fromisoformat(columns["first"]) != test_start
                    or columns["starts"] != report["starts"]
                ):
                    raise ValueError(
                        "Independent verification of the published profiles is required"
                    )
            if layers:
                dev = layers.info
                if (
                    dev["source"] != dict(source, air=meta["files"]["air.pt"])
                    or dev["start"] < air.info["source"]["start"]
                    or not dev["start"] <= dev["first"] < dev["last"] < dev["end"]
                    or instant(dev["end"]) > test_start
                ):
                    raise ValueError(
                        "Invalid pressure-level calibration dates or inputs"
                    )
            if air:
                dev = air.info["source"]
                if (
                    vertical is None
                    or any(
                        dev.get(key) != val
                        for key, val in source.items()
                        if key != "calibration"
                    )
                    or instant(dev["end"]) > test_start
                    or any(
                        m["split"] > dev["start"] or m["end"] > dev["end"]
                        for m in air.info["models"]
                    )
                    or air.info["validation"]["starts"] < 500
                    or not air.enabled
                ):
                    raise ValueError("Unexpected upper-air blend or validation window")
            for name, sensor in sensors.items():
                if name in DIRECT and not sensor.info.get("eligible"):
                    raise ValueError(f"Missing development skill for {name}")
                if (
                    name in BASELINE
                    and sensor.info.get("parent")
                    != meta["files"][BASELINE[name] + ".pt"]
                ):
                    raise ValueError(f"Incompatible {name} baseline")
                record = report["sensors"][name]
                first = datetime.fromisoformat(record["first"])
                last = datetime.fromisoformat(record["end_exclusive"])
                if (
                    record.get("model") != meta["files"][name + ".pt"]
                    or instant(sensor.info["selection"]["end"]) > first
                    or not test_start - timedelta(days=2) <= first <= test_start
                    or last <= datetime.fromisoformat(meta["evaluation"]["last"])
                    or not record["by_hour"]
                ):
                    raise ValueError(f"Missing independent {name} evaluation")
        for name, filename, component, allowed in (
            ("precip", "precip.pt", precip, INTENSITY),
            ("gusts", "gusts.pt", gusts, GUSTS),
            ("residual", "residual.pt", residual, ()),
            ("interval", "interval.npz", interval, SNOW_6H),
            ("echo_window", "echo_window.pt", echo_window, ECHO_WINDOW),
            ("ranges", "ranges.npz", ranges, RANGE_PRODUCTS),
            ("phase", "phase.npz", phase, ("precip_phase",)),
            ("ocean", "ocean.npz", ocean, ()),
            ("immediate", "immediate.npz", immediate, ()),
            ("ground", "ground.npz", ground, ()),
            ("snow", "snow.pt", snow, SNOWPACK),
            ("strength", "strength.pt", strength, STRENGTH),
        ):
            if component is None:
                continue
            products = component.info.get("products", [])
            if products != [
                p for p in allowed if p in products
            ] or products != meta.get(name, []):
                raise ValueError(f"Invalid {name} product list")
            if not meta["preview"]:
                if (
                    name in ("ground", "precip")
                    and report["source"].get(name) != meta["files"][filename]
                ):
                    raise ValueError(f"Mismatched forecast evaluation for {name}")
                check_verification(meta, name, filename, component.info, report)
        if ground and not ground.info.get("both_networks"):
            raise ValueError(
                "Ground adjustments require sparse and dense network checks"
            )
        if phase and phase.echo and not meta["preview"]:
            for h, gain in enumerate(phase.echo.gains, 1):
                matched = report["phase"].get("radar", {}).get(str(h), {})
                if gain and (matched.get("n", 0) < 100 or matched.get("gain") != gain):
                    raise ValueError("Missing matched precipitation radar verification")
        return cls(
            path,
            meta,
            model,
            calibration,
            terrain,
            sensors,
            vertical,
            daily,
            cloud,
            networks.get("roads"),
            precip,
            ground,
            snow,
            strength,
            tracking,
            air,
            gusts,
            residual,
            networks.get("rural"),
            interval,
            doppler,
            layers,
            phase,
            ocean,
            immediate,
            echo_window,
            ranges,
            community,
            ceiling,
            water,
            activity,
        )


def package(
    folder: Path,
    name: str,
    members: list[Path],
    terrain: Path,
    calibration: Path,
    report: Path,
    softness: float = 0.40,
    preview: bool = False,
    sensors: Path | None = None,
    vertical: Path | None = None,
    daily: Path | None = None,
    cloud: Path | None = None,
    roads: Path | None = None,
    precip: Path | None = None,
    ground: Path | None = None,
    snow: Path | None = None,
    tracking: Path | None = None,
    air: Path | None = None,
    gusts: Path | None = None,
    residual: Path | None = None,
    rural: Path | None = None,
    interval: Path | None = None,
    doppler: Path | None = None,
    layers: Path | None = None,
    phase: Path | None = None,
    ocean: Path | None = None,
    immediate: Path | None = None,
    echo_window: Path | None = None,
    ranges: Path | None = None,
    cwop: Path | None = None,
    ceiling: Path | None = None,
    water: Path | None = None,
    flash_check: Path | None = None,
) -> Path:
    """Keep the neural weights, grid settings and their verification together."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", name):
        raise ValueError("Invalid release name")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        stage = Path(work) / "release"
        stage.mkdir()
        files = {
            "calibration.npz": calibration,
            "terrain.npy": terrain,
            "verification.json": report,
        }
        checkpoints = {f"member-{i + 1}.pt": ckpt for i, ckpt in enumerate(members)}
        model = Forecaster(members)
        data = Calibration.load(calibration)
        test = json.loads(report.read_text())
        if not preview:
            start = datetime.fromisoformat(test["first"])
            if instant(data.cutoff) >= start or any(
                instant(m["end"]) > start for m in model.meta
            ):
                raise ValueError(
                    "Test data overlap training, model selection, or calibration"
                )
        files.update(checkpoints)
        if cwop and CommunityResponse.load(cwop).gain.any():
            files["cwop.json"] = cwop
            files["cwop.test.json"] = cwop.with_suffix(".test.json")
            if test.get("cwop") != json.loads(files["cwop.test.json"].read_text()):
                raise ValueError("Report omits or changes the CWOP comparison")
        elif test.get("cwop"):
            raise ValueError("Unmatched CWOP scores")
        if immediate:
            if Immediate.load(immediate).gain.any():
                files["immediate.npz"] = immediate
            else:
                LOG.warning("No recent error response met the development threshold")
        if ocean:
            if Marine.load(ocean).gain:
                files["ocean.npz"] = ocean
            else:
                LOG.warning("No buoy adjustment met the development threshold")
        if doppler:
            if DopplerResponse.load(doppler).gain.any():
                files["doppler.npz"] = doppler
            else:
                LOG.warning(
                    "Omitting Doppler adjustment because development skill was insufficient"
                )
        if layers:
            files["layers.npz"] = layers
        if roads:
            if Adjustment.load(roads).gain.any():
                files["roads.npz"] = roads
            else:
                LOG.warning(
                    "Omitting road adjustment because development skill was insufficient"
                )
        if rural:
            if Adjustment.load(rural).gain.any():
                files["rural.npz"] = rural
            else:
                LOG.warning(
                    "Omitting rural observations because development skill was insufficient"
                )
        if tracking:
            tracker = Refinement.load(tracking)
            if tracker.info["selected"]:
                files["tracking.pt"] = tracking
            else:
                LOG.warning(
                    "Omitting NEXRAD adjustment because development skill was insufficient"
                )
        if cloud:
            thermal = Correction.load(cloud)
            if thermal.weight.any():
                files["cloud.pt"] = cloud
                if not preview and digest(cloud) != test.get("motion", {}).get(
                    "cloud", {}
                ).get("model"):
                    raise ValueError("Independent cloud verification required")
        if vertical:
            if not preview and (
                test.get("columns", {}).get("selection", True)
                or not test.get("vertical")
            ):
                raise ValueError("Independent sounding evaluation required")
            files["vertical.npz"] = vertical
        if air:
            if not vertical:
                raise ValueError(
                    "The upper-air blend requires the matching vertical interpolator"
                )
            files["air.pt"] = air
        daily_names = []
        if daily:
            products = Daily.load(daily).info["products"]
            daily_names = list(products)
            if not preview and (
                test.get("daily", {}).get("selection", True)
                or test["daily"].get("products") != products
            ):
                raise ValueError("Independent daily verification required")
            files["daily.pt"] = daily
        precip_names = []
        if precip:
            rain = Precipitation.load(precip)
            precip_names = rain.info["products"]
            if rain.weights.any() or precip_names:
                files["precip.pt"] = precip
        gust_names = []
        if gusts:
            gust_names = GustModel.load(gusts).info["products"]
            if gust_names:
                files["gusts.pt"] = gusts
        snow_names = []
        if snow:
            snow_names = Snow.load(snow).info["products"]
            if snow_names:
                files["snow.pt"] = snow
        if ground and Response.load(ground).gain.any():
            files["ground.npz"] = ground
        if residual and SurfaceResponse.load(residual).gain.any():
            files["residual.pt"] = residual
        range_names = []
        if ceiling:
            files["ceiling.npz"] = ceiling
            files["ceiling.test.json"] = ceiling.with_suffix(".test.json")
        if water:
            if "snow_depth" not in snow_names:
                raise ValueError("Water equivalent requires forecast snow depth")
            files["water.npz"] = water
            files["water.test.json"] = water.with_suffix(".test.json")
        if ranges:
            range_names = Ranges.load(ranges).products()
            if range_names:
                files["ranges.npz"] = ranges
        echo_window_names = []
        if echo_window:
            echo_window_names = EchoWindow.load(echo_window).info["products"]
            if echo_window_names:
                files["echo_window.pt"] = echo_window
        interval_names = []
        phase_names = []
        if phase:
            phase_names = Phase.load(phase).info["products"]
            if phase_names:
                files["phase.npz"] = phase
        if interval:
            interval_names = SnowInterval.load(interval).info["products"]
            if interval_names:
                files["interval.npz"] = interval
        components = {}
        strength_names = []
        if sensors:
            for kind in KINDS:
                checkpoint = sensors / f"{kind}.pt"
                if not checkpoint.is_file():
                    continue
                if not preview and kind not in test.get("sensors", {}):
                    raise ValueError(f"Independent verification missing for {kind}")
                component = Module.load(checkpoint, kind)
                if not preview and (
                    (kind in DIRECT and not component.info.get("eligible"))
                    or (kind in BASELINE and BASELINE[kind] not in components)
                ):
                    LOG.warning(
                        "Omitting %s because development skill was insufficient", kind
                    )
                    continue
                if not component.weights.any():
                    continue
                files[checkpoint.name] = checkpoint
                details = component.info
                components[kind] = {
                    "rows": details.get("training_rows"),
                    "weights": component.weights.tolist(),
                    "channels": list(component.network.channels),
                }
                if details.get("train"):
                    components[kind].update(
                        first=instant(details["train"]["start"]).isoformat(),
                        end_exclusive=instant(details["train"]["end"]).isoformat(),
                    )
            if not components:
                raise ValueError("No trained sensor components in supplied directory")
            intensity = sensors / "strength.pt"
            if "echo" in components and intensity.is_file():
                strength_names = Strength.load(intensity).info["products"]
                if strength_names:
                    files["strength.pt"] = intensity
        if flash_check is not None:
            if sensors is None or not {"flash", "glm"} <= set(components):
                raise ValueError("Lightning activity requires both verified occurrence networks")
            files["flash_potential.pt"] = sensors / "flash_potential.pt"
            files["flash_short.test.json"] = flash_check
        for key, source in files.items():
            shutil.copyfile(source, stage / key)
        manifest = {
            "version": name,
            "inventory": site_signature(),
            "softness": softness,
            "projection": SURFACE_PROJECTION,
            "horizon": HORIZON,
            "generated": datetime.now(UTC).isoformat(),
            "members": list(checkpoints),
            "preview": preview,
            "evaluation": scorecard(test),
            "sensors": components,
            "strength": strength_names,
            "daily": daily_names,
            "precip": precip_names,
            "gusts": gust_names,
            "interval": interval_names,
            "echo_window": echo_window_names,
            "activity": [FLASH_ACTIVITY] if flash_check is not None else [],
            "ranges": range_names,
            "ceiling": ["ceil"] if ceiling else [],
            "water": ["weasd"] if water else [],
            "phase": phase_names,
            "snow": snow_names,
            "training": [
                {
                    "start": instant(m["start"]).isoformat(),
                    "end_exclusive": instant(m["split"]).isoformat(),
                    "step": m["step"],
                    "samples": m["starts"],
                    "gauge_qc": m.get("gauge_qc"),
                }
                for m in model.meta
            ],
            "calibration": {
                "first": instant(data.first).isoformat(),
                "last": instant(data.cutoff).isoformat(),
                "local_response": bool(data.spatial),
            },
            "files": {f: digest(stage / f) for f in files},
            "geography": {
                f: digest(ROOT / f)
                for f in (
                    (
                        "topography.tif",
                        "footprint.wkb",
                        "cells.npy",
                        "display.npy",
                        "timezones.npz",
                    )
                    if NATIONAL
                    else ("topography.tif", "footprint.wkb", "mountain.npy")
                )
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False)
        )
        Release.load(stage)
        stage.rename(dest)
    LOG.info("Packaged %s", dest)
    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("members", type=Path, nargs="+")
    ap.add_argument("--folder", type=Path, default=ROOT / "releases")
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--sensors", type=Path, help="Validated fusion checkpoints")
    ap.add_argument(
        "--daily", type=Path, help="Verified daily snow and precipitation weights"
    )
    ap.add_argument(
        "--vertical", type=Path, help="Terrain-relative column interpolator"
    )
    ap.add_argument(
        "--cloud", type=Path, help="Correction for GOES brightness temperature"
    )
    ap.add_argument("--tracking", type=Path, help="Correction for radar echo motion")
    ap.add_argument("--air", type=Path, help="Selected upper-air forecast blend")
    ap.add_argument(
        "--rural", type=Path, help="Verified GOES-transmitted air observation response"
    )
    ap.add_argument(
        "--interval", type=Path, help="Six-hour snowfall report probabilities"
    )
    ap.add_argument("--ranges", type=Path, help="Calibrated surface forecast intervals")
    ap.add_argument("--ceiling", type=Path, help="Checked ASOS ceiling network with adjacent .test.json")
    ap.add_argument("--water", type=Path, help="Snow density network with adjacent .test.json")
    ap.add_argument(
        "--echo-window", type=Path, help="Six-hour radar threshold probabilities"
    )
    ap.add_argument(
        "--phase", type=Path, help="Precipitation type and occurrence at reporting time"
    )
    ap.add_argument("--immediate", type=Path, help="Recent station error correction")
    ap.add_argument(
        "--ocean",
        type=Path,
        help="Day-two temperature response to offshore observations",
    )
    ap.add_argument(
        "--doppler",
        type=Path,
        help="Local wind adjustments learned from Level II velocity",
    )
    ap.add_argument(
        "--layers",
        type=Path,
        help="Calibrated links between the surface and pressure maps",
    )
    ap.add_argument("--roads", type=Path, help="Verified RWIS air observation response")
    ap.add_argument(
        "--precip", type=Path, help="Verified precipitation adjustment and thresholds"
    )
    ap.add_argument(
        "--gusts", type=Path, help="Hourly wind maxima trained from ASOS minutes"
    )
    ap.add_argument(
        "--residual",
        type=Path,
        help="Surface corrections from regional gradients and profiles",
    )
    ap.add_argument(
        "--ground",
        type=Path,
        help="Verified temperature response to observed ground cover",
    )
    ap.add_argument(
        "--snow", type=Path, help="Verified snow depth and cover probabilities"
    )
    ap.add_argument("--flash-check", type=Path, help="Independent GLM activity verification for hours 1–3")
    ap.add_argument("--softness", type=float, default=0.40)
    ap.add_argument(
        "--cwop", type=Path, help="Observation-only CWOP response and later ASOS checks"
    )
    ap.add_argument("--preview", action="store_true")
    package(**vars(ap.parse_args()))
