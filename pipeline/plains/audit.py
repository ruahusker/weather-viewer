"""Independently check a published cycle, including maps, masks, source times and numerical fields."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from . import phase
from .archive import STATES
from .ceiling import HEIGHTS
from .coverage import BASE, NATIONAL
from .domain import mask
from .grids import TYPE, Reader, unpack, validate
from .observations import BALLOON_LAG
from .products import (
    ACCUMULATIONS,
    ALOFT,
    COLUMN,
    COMPOSITES,
    DIAGNOSTICS,
    ECHO,
    ECHO_WINDOW,
    ENERGY,
    EVOLVING_RADAR,
    FLASH_ACTIVITY,
    FLASH_LEADS,
    LEVELS,
    LIGHTNING,
    METERS,
    MODEL,
    PARAMETERS,
    RADAR_PRODUCTS,
    SENSORS,
    SHADED,
    SURFACE,
    WET_DAY,
    WINDS,
    WINTER,
    first_hour,
    last_hour,
)
from .profiles import sounding
from .records import GAUGE_QC, LAGS
from .release import public_preview

LOG = logging.getLogger(__name__)
CITIES = ((40.82, -96.68), (41.59, -93.62), (39.05, -95.68), (38.58, -92.17))
OUTSIDE = ((36.4, -100.1), (43.70, -94.2), (40.8, -89.3), (40.2, -104.8))


if NATIONAL:
    CITIES += (
        (47.61, -122.33),
        (34.05, -118.24),
        (25.78, -80.2),
        (44.31, -69.78),
        (39.74, -104.99),
        (40.71, -74.00),
        (38.90, -77.04),
    )
    OUTSIDE = (
        (49.3, -123.12),
        (21.31, -157.86),
        (20.66, -103.35),
        (43.65, -79.38),
        (28.0, -86.5),
    )


def require(ok: bool | np.bool_, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def provenance(directory: Path, meta: dict, preview: bool, grid: Reader) -> None:
    source = json.loads((directory / "observations.json").read_text())
    run = meta["plains"]
    details = run["observations"]
    manifest = source["release"]
    cutoff = datetime.strptime(directory.name, "%Y%m%d%H").replace(tzinfo=UTC)
    require(manifest["version"] == run["version"], "Mismatched model version")
    require(manifest["preview"] == run["preview"], "Wrong release type")
    require(run["horizon"] == grid.horizon, "Grid and published forecast length disagree")
    require(("extension" in run) == (grid.horizon == 84), "Wrong forecast extension")
    require(
        ("wet_day" in run) == (WET_DAY in grid.hours) == ("wet_day" in source),
        "Inconsistent 24-hour wet probability inventory",
    )
    if WET_DAY in grid.hours:
        config = run["wet_day"]
        require(
            config["field"] == WET_DAY and config["first"] == 24
            and config["last"] == 60 and config["period_hours"] == 24
            and config["threshold_in"] == 0.01
            and config["version"] == source["wet_day"]["version"]
            and source["wet_day"]["kind"] == "wet_day"
            and {"liquid_ge05", "liquid_ge1", "pop_6h"} <= grid.hours.keys(),
            "Invalid 24-hour wet probability",
        )
    simulation = "echo_domain" in run
    refl_ext = "refl_gen" in run
    if simulation:
        config = run["echo_domain"]
        require(
            "echo_evolution" in run and config["domain"] == "continental"
            and config["cells"] == grid.cells and set(config["fields"]) == EVOLVING_RADAR
            and set(details["echo_simulation"]) == set(map(str, range(1, 13))),
            "Missing continental simulation",
        )
        for h in range(1, 13):
            for field in ("base_echo", "reflectivity", "refl_1km"):
                counts = details["echo_simulation"][str(h)][field]
                require(
                    counts["cells"] == grid.cells and 0 <= counts["radar_context"] <= grid.cells
                    and 0 <= counts["outside_20"] <= counts["outside_5"] <= grid.cells - counts["radar_context"],
                    "Inconsistent simulation coverage",
                )
        disk = source.get("echo_abi")
        require(bool(disk) == config["full_disk"], "Missing full disk provenance")
        if disk:
            from .echo_full_disk import select

            folder = f"ABI-L2-CMIPF/{cutoff - timedelta(hours=1):%Y/%j/%H}/"
            keys = [folder + key for key in disk["files"]]
            require(
                config["uses_satellite"] and 0.95 <= disk["coverage"] <= 1
                and len(keys) == len(disk["ends"]) == 4
                and [key for pair in select(keys, cutoff) for key in pair] == keys
                and all(
                    0 <= (cutoff - timedelta(minutes=lag) - datetime.fromisoformat(end)).total_seconds() < 1200
                    for lag, end in zip((20, 20, 0, 0), disk["ends"], strict=True)
                ),
                "Ineligible full disk satellite measurements",
            )
    for key, name, first, last in (
        ("extension", "extension.json", 61, 84),
        ("echo_evolution", "growth.json", 1, 12),
        ("echo_domain", "simulation.json", 1, 12),
    ):
        if key not in run:
            continue
        info = run[key]
        model = source[key]
        data = (directory / name).read_bytes()
        score = json.loads(data)
        require(
            grid.extended and info["version"] == model["version"]
            and (info["first"], info["last"]) == (first, last)
            and info["verification"] == name
            and hashlib.sha256(data).hexdigest() == model["files"]["verification.json"]
            and score["approved"] is True
            and score["last_valid"] * 3600 < cutoff.timestamp(),
            f"Unverified {key}",
        )
        if key == "echo_evolution":
            allowed_ext = refl_ext
            require(
                set(info["fields"]) == EVOLVING_RADAR
                and set(details["echo_changes"]) == set(map(str, range(1, 13)))
                and all(
                    (
                        grid.hours.get(k) in (list(range(13)), list(range(1, 13)), list(range(61)), list(range(1, 61)))
                        if (allowed_ext and k in ("reflectivity", "precip_type"))
                        else (
                            grid.hours.get(k) == list(range(13))
                            or (simulation and grid.hours.get(k) == list(range(1, 13)))
                        )
                    )
                    for k in EVOLVING_RADAR
                ),
                "Missing growth and decay output",
            )
        if key == "echo_domain":
            require(
                score["reference"] == source["echo_evolution"]["files"]["verification.json"]
                and model["parent"] == source["echo_evolution"]["parent"],
                "Unmatched radar and cloud forecasts",
            )
    if preview:
        require(manifest["preview"], "Expected a development preview")
    elif manifest["preview"]:
        require(public_preview(manifest), "Unapproved public preview")
    require(
        tuple(run["states"]) == STATES and run["cells"] == grid.cells,
        "Wrong footprint",
    )
    require(
        json.loads((directory / "bounds.json").read_text()) == grid.bounds,
        "Wrong bounds",
    )
    require(
        (run.get("map_domain") == "continental") == grid.extended, "Wrong map domain"
    )
    if grid.extended:
        require(
            run["geometry_sha256"] == grid.projected.verify(),
            "Wrong continental geography",
        )
    for date in (source["cutoff"], meta["init_time"], run["learning"]["cutoff"]):
        require(
            datetime.fromisoformat(date) == cutoff,
            "Issue/observation cutoff disagreement",
        )
    if not preview:
        from .service import publication_window

        issued = datetime.fromisoformat(meta["published_at"])
        started = datetime.fromisoformat(meta.get("started_at", meta["published_at"]))
        require(publication_window(cutoff, started, issued, national=grid.national), "Backdated forecast")
    if not manifest["preview"]:
        require(
            all(m["gauge_qc"] == GAUGE_QC for m in run["training"]),
            "Missing gauge coverage gate",
        )
        require(
            datetime.fromisoformat(run["calibration"]["last"])
            < datetime.fromisoformat(run["evaluation"]["first"])
            <= datetime.fromisoformat(run["evaluation"]["last"])
            < cutoff,
            "Overlapping verification periods",
        )
    checksum = hashlib.sha256(
        (directory / "verification.json").read_bytes()
    ).hexdigest()
    require(
        checksum == manifest["files"]["verification.json"],
        "Verification report digest mismatch",
    )
    require(source["station_lags"] == LAGS.tolist(), "Unexpected surface history")
    require(
        len(set(source["surface"])) == details["surface"],
        "Missing or duplicated surface stations",
    )
    require(
        len(set(source["radiosondes"])) == details["balloons"],
        "Missing or duplicated balloon sites",
    )
    cycle = datetime.fromisoformat(details["balloon_cycle"])
    require(
        BALLOON_LAG <= source["balloon_age"] < BALLOON_LAG + 12
        and cycle + timedelta(hours=source["balloon_age"]) == cutoff,
        "Ineligible launch cycle",
    )
    for scene in source["motion"].values():
        if not scene:
            continue
        stamp = datetime.fromisoformat(scene["time"])
        require(stamp <= cutoff, "Future sensor time")
        for sweep in scene["radar"].values():
            require(
                datetime.fromisoformat(sweep["end"]) <= stamp, "Future radar volume"
            )
        if scene["goes"]:
            require(
                datetime.fromisoformat(scene["goes"]["end"]) <= stamp,
                "Future satellite scan",
            )
    glm = source.get("lightning") or {}
    if glm.get("end"):
        require(datetime.fromisoformat(glm["end"]) <= cutoff, "Future GLM record")
    winds = source.get("velocity", [])
    volumes = source.get("volumes", {})
    require(len(volumes) == details.get("volume_sites", 0), "Inconsistent volume count")
    for site, volume in volumes.items():
        start, end = (datetime.fromisoformat(volume[k]) for k in ("start", "end"))
        require(
            start < end <= cutoff and 450 <= (cutoff - start).total_seconds() <= 1200,
            "Reflectivity volume outside eligible observation window",
        )
        require(
            volume["tilts"] >= 3 and volume["file"].startswith(f"Level2_{site}_")
            and volume["file"].endswith(".ar2v"),
            "Incomplete radar volume",
        )
    coverage = details.get("volume_coverage", {})
    refl_ext = "refl_gen" in run
    for key in RADAR_PRODUCTS:
        reference = "reflectivity" if key == "precip_type" else key
        for h in grid.hours.get(key, []):
            if (simulation or (refl_ext and key in ("reflectivity", "precip_type"))) and h and key in EVOLVING_RADAR:
                continue
            require(
                bool(volumes) and 0.20 <= coverage.get(str(h), {}).get(reference, 0) <= 1,
                f"Missing {key} source coverage at F{h:02}",
            )
    require(
        grid.hours.get("precip_type") == grid.hours.get("reflectivity"),
        "Typed echoes without corresponding composite reflectivity",
    )
    require(
        len(winds) == details.get("doppler_sites", 0), "Inconsistent Doppler site count"
    )
    for lead, cells in details.get("phase_radar_cells", {}).items():
        require(
            lead in ("1", "2", "3")
            and 0 <= cells <= run["cells"]
            and (not cells or ("precip_phase" in run["phase"] and details["radars"])),
            "Inconsistent precipitation radar support",
        )
    community = details.get("cwop", {})
    if community.get("available"):
        require(
            0
            <= community["accepted"]
            <= community["distinct"]
            <= community["reported"],
            "Inconsistent CWOP counts",
        )
        if community.get("accepted"):
            require(
                0 < cutoff.timestamp() - community["through"] <= 1800,
                "Ineligible CWOP observation",
            )
        require(
            0 <= community["pressure"] <= community.get("pressure_pairs", 0),
            "Inconsistent pressure observations",
        )
    for site in winds:
        begin, end = (datetime.fromisoformat(site[k]) for k in ("start", "end"))
        require(
            begin < end <= cutoff and 450 <= (cutoff - begin).total_seconds() <= 1200,
            "Doppler observation outside time window",
        )
        require(
            site["levels"]
            and all(
                v["mb"] in (925, 850, 700)
                and 0 <= v["kt"] < 100
                and 0 <= v["through"] <= 6
                for v in site["levels"]
            ),
            "Invalid Doppler wind layer",
        )
    if details.get("coop", {}).get("through"):
        require(
            datetime.fromisoformat(details["coop"]["through"]) <= cutoff,
            "Future ground report",
        )
    offshore = details.get("buoys") or {}
    supplied = source["network"].get("buoys", [])
    require(
        len(supplied) == (offshore["available"] if offshore.get("used") else 0),
        "Incorrect buoy count",
    )
    for site in supplied:
        require(
            1 <= site["age"] <= 3 and 900 <= site["pressure_hpa"] <= 1060,
            "Invalid buoy measurement",
        )
    for name, label, lo, hi in (("roads", "road", 4, 30), ("rural", "rural", 15, 75)):
        entries = source["network"].get(name, ())
        require(
            len(entries) == details.get(label + "_sites", 0),
            f"Inconsistent {name} count",
        )
        require(
            all(lo <= s["age"] <= hi for s in entries),
            f"Invalid {name} observation age",
        )


def maps(directory: Path, grid: Reader, full: bool) -> int:
    if grid.national:
        area, scale = grid.projected.display() >= 0, 2
    else:
        area, scale = mask(), 3
    scaled = area.repeat(scale, 0).repeat(scale, 1)
    count = 0
    for name, hours in grid.hours.items():
        if grid.storage:
            grid.storage.verify(name, hours)
        else:
            require(
                (grid.folder / (name + ".i16")).stat().st_size
                == len(hours) * TYPE.itemsize * grid.cells,
                f"Incomplete array {name}",
            )
        if name.endswith("_dir"):
            require(
                name[:-4] in WINDS and grid.hours[name[:-4]] == hours,
                f"Unmatched bearings {name}",
            )
            continue
        require(name in PARAMETERS, f"Unknown layer {name}")
        if name == FLASH_ACTIVITY:
            require(hours == list(FLASH_LEADS), "Invalid lightning activity horizon")
        elif name in SENSORS:
            evolving = name in EVOLVING_RADAR and max(hours, default=0) > 3
            require(
                hours in (list(range(13)), list(range(1, 13)), list(range(61)), list(range(1, 61))) if evolving else bool(hours) and set(hours) <= {0, 1, 2, 3},
                f"Invalid sensor horizon {name}",
            )
        else:
            require(
                hours == list(range(first_hour(name), last_hour(name, grid.horizon) + 1)),
                f"Missing hours for {name}",
            )
        for h in hours:
            path = directory / name / f"f{h:02}.webp"
            require(path.stat().st_size > 20, f"Empty {path}")
            vector = None
            if name in SHADED | WINDS:
                vector = path.with_suffix(
                    ".level.svg" if name in SHADED else ".wind.svg"
                )
            if name in METERS or name == "mslp":
                vector = path.with_suffix(".contours.json")
            if vector:
                require(vector.stat().st_size > 10, f"Empty overlay {vector}")
            count += 1
            if not full and h not in {hours[0], hours[-1], 24}:
                continue
            with Image.open(path) as im:
                a = np.asarray(im.convert("RGBA").getchannel("A"))
                expected = scaled if name in METERS or name == "mslp" else area
                require(
                    a.shape == expected.shape and not a[~expected].any(),
                    f"Escaped footprint {path}",
                )
            if vector and vector.suffix == ".svg":
                raw = vector.read_bytes()
                require(
                    raw.endswith(b"</svg>")
                    and base64.b64encode(path.read_bytes()) in raw,
                    f"Mismatched shading {vector}",
                )
            elif vector:
                require(
                    json.loads(vector.read_text())["type"] == "FeatureCollection",
                    f"Bad contours {vector}",
                )
    return count


def profiles(grid: Reader, h: int) -> None:
    for lat, lon in CITIES:
        profile = sounding(grid, h, lat, lon)
        diag = profile["diagnostics"]
        for level, wet in zip(
            profile["levels"], diag["plot_data"]["wetbulb_profile"], strict=True
        ):
            require(
                level["dewpoint_c"] <= wet["temp_c"] <= level["temp_c"],
                "Inconsistent wet bulb",
            )
        for name, key in (
            ("frzlvl", "freezing_agl_ft"),
            ("srh_01km", "srh_1km_m2s2"),
            ("srh_03km", "srh_3km_m2s2"),
            ("cape", "sbcape_jkg"),
            ("cin", "sbcin_jkg"),
            *((key, key + "_jkg") for key in ENERGY if key in grid.hours),
            ("pwat", "pwat_in"),
        ):
            actual = grid.point(name, h, lat, lon)["value"]
            require(
                abs(actual - diag[key]) < (0.012 if name == "pwat" else 0.75),
                f"Grid and profile disagree at {lat},{lon} F{h:02} {name}",
            )


def _numerical_part(grid: Reader, first: int, stop: int, simulation: bool = False, refl_gen: bool = False) -> None:
    frames = {}
    start, end = 0, grid.cells
    if grid.storage:
        from .compressed import BLOCK

        start, end = first * BLOCK, min(grid.cells, stop * BLOCK)
        for key, hours in grid.hours.items():
            codes = grid.storage.stripe(key, hours, first, stop)
            frames[key] = dict(zip(hours, codes, strict=True))

    def read(name: str, hour: int) -> np.ndarray:
        return unpack(name, frames[name][hour]) if frames else grid._row(name, hour)

    totals = [np.zeros(end - start, np.float32)]
    last_temp = last_wind = None
    previous_snow = {}
    six_windows: deque[np.ndarray] = deque(maxlen=19)
    phase_data = None
    if "precip_phase" in grid.hours:
        file = grid.folder / phase.FILE
        phase_hours = len(grid.hours["precip_phase"])
        require(
            file.stat().st_size == phase_hours * grid.cells * 6,
            "Wrong number of phase probabilities",
        )
        phase_data = np.memmap(
            file, mode="r", dtype="<u2", shape=(phase_hours, grid.cells, 3)
        )[:, start:end]
    for h in range(grid.horizon + 1):
        values = {
            key: read(key, h) for key, hours in grid.hours.items() if h in hours
        }

        def check(condition: np.ndarray, label: str, h: int = h) -> None:
            require(
                condition.all(),
                f"F{h:02} {label} failed for {int((~condition).sum())} cells",
            )

        t = values["temp_2m"]
        check(
            (t >= values["wet_bulb_2m"])
            & (values["wet_bulb_2m"] >= values["dewpoint_2m"]),
            "t/td/tw",
        )
        check(values["wind_speed"] <= values["wind_gusts"], "reported wind")
        check((values["rh_2m"] >= 0) & (values["rh_2m"] <= 100), "RH")
        if "dewpoint_depression_2m" in values:
            deficit = t - values["dewpoint_2m"]
            check(
                (values["dewpoint_depression_2m"] >= 0)
                & (abs(deficit - values["dewpoint_depression_2m"]) <= 0.011),
                "dew point depression",
            )
            d850, t850 = values["dewpoint_850mb"], values["temp_850mb"]
            check(
                (np.isnan(d850) & np.isnan(t850)) | (d850 <= t850), "850 mb dew point"
            )
            mixing = values["pbl_height"]
            check(np.isnan(mixing) | (mixing >= 0), "mixing height")
            if h:
                wind = values["wind_speed"]
                check(values["max_temp_1h"] == np.maximum(last_temp, t), "hourly high")
                check(values["min_temp_1h"] == np.minimum(last_temp, t), "hourly low")
                check(values["max_wind"] == np.maximum(last_wind, wind), "hourly wind")
            last_temp, last_wind = t, values["wind_speed"]
            for name in COMPOSITES:
                if name in values:
                    check(~np.isinf(values[name]), name)
        if FLASH_ACTIVITY in values:
            index = values[FLASH_ACTIVITY]
            check(np.isfinite(index) & (index >= 0), "lightning activity")
            # Conditional positive intensity is at least ln(2). Allow rounding of both grids.
            check(index + 0.0006 >= np.log(2) * values[LIGHTNING] / 100, "flash occurrence bound")
        if "efhl" in values:
            check(np.isfinite(values["efhl"]), "effective helicity")
        if simulation and 1 <= h <= 12:
            for key in ("reflectivity", "refl_1km", "base_echo"):
                dbz = values[key]
                check((dbz == -32) | ((dbz >= 5) & (dbz <= 75)), key + " simulation")
        if refl_gen and 13 <= h <= 60 and "reflectivity" in values:
            dbz = values["reflectivity"]
            check((dbz == -32) | ((dbz >= 5) & (dbz <= 75)), "reflectivity realization")
        if "precip_type" in values:
            from ..config import (
                PTYPE_BINS,
                PTYPE_CATEGORIES,
                PTYPE_DBZ_MIN,
                PTYPE_DBZ_STEP,
            )

            typed = values["precip_type"]
            dbz = values["reflectivity"]
            if h and "refl_1km" in values and 12 in grid.hours.get("reflectivity", []):
                layer = values["refl_1km"]
                check(np.isnan(dbz) | np.isnan(layer) | (layer <= dbz), "Column maximum")
            bucket = np.floor((dbz - PTYPE_DBZ_MIN) / PTYPE_DBZ_STEP).clip(0, PTYPE_BINS - 1)
            check(
                np.isnan(typed)
                | ((typed >= 0) & (typed < len(PTYPE_CATEGORIES) * PTYPE_BINS)
                   & (dbz >= PTYPE_DBZ_MIN) & (typed % PTYPE_BINS == bucket + 0.5)),
                "precipitation types and reflectivity bins",
            )
        for key in ("echo_tops", "vil", "hail"):
            if key in values:
                check(np.isnan(values[key]) | (values[key] >= 0), key)
        if "weasd" in values:
            water = values["weasd"]
            check(
                (water >= 0) & (water <= values["snow_depth"]), "snow water equivalent"
            )
        if "ceil" in values:
            ceiling = values["ceil"]
            bins = np.searchsorted(HEIGHTS, ceiling).clip(0, len(HEIGHTS) - 1)
            check(ceiling == HEIGHTS[bins], "ceiling observation bins")
        if "frozen_pct" in values:
            snow, rain = values["frozen_pct"], values["precip"]
            # QPF has already been rounded for storage. Accept either side
            # of the display threshold only in the boundary bin.
            check(
                (np.isnan(snow) & (rain <= 0.01))
                | ((rain >= 0.01) & (snow >= 0) & (snow <= 100)),
                "hourly snow share",
            )
            for name in WINTER:
                if name != "frozen_pct" and name in values:
                    check(values[name] >= 0, name)
            if h >= 12:
                scenario = values["snow10_12hr"]
                check(
                    abs(scenario - values["precip_12h"] * 10) <= 0.011,
                    "all-snow amount",
                )
                check(values["snow_10to1_12hr"] <= scenario + 0.011, "snow share limit")
            for method in ("kuchera", "snow_10to1"):
                previous = 0.0
                for width in (6, 12, 24):
                    if f"{method}_{width}hr" in values:
                        amount = values[f"{method}_{width}hr"]
                        check(amount >= previous, f"{width}h {method} snowfall")
                        previous = amount
                if f"{method}_total" in values:
                    total = values[f"{method}_total"]
                    check(total >= previous, f"{method} total below rolling amount")
                    check(
                        total >= previous_snow.get(method, 0),
                        f"{method} cumulative snowfall",
                    )
                    previous_snow[method] = total
        for p in LEVELS:
            valid = np.isfinite(values[f"gh_{p}mb"])
            for key in ("temp", "wind", "rh"):
                check(
                    np.isfinite(values[f"{key}_{p}mb"]) == valid,
                    f"underground {key} {p}",
                )
            humidity = values[f"rh_{p}mb"]
            check(~valid | ((humidity >= 0) & (humidity <= 100)), f"{p} mb RH")
        for name in SURFACE:
            if name in values:
                check(np.isfinite(values[name]), name)
        if "frzlvl" in values:
            for key in ("cape", "mlcape", "mucape", "cape_03km", "dcape"):
                check(values[key] >= 0, f"Negative energy {key}")
            for key in ("cin", "mlcin", "mucin"):
                check(values[key] <= 0, f"Positive inhibition {key}")
            freezing = values["frzlvl"]
            check((freezing >= 0) & ((t > 31.99) | (freezing == 0)), "freezing height")
            if first == 0 and h in (0, 3, 12, 24, 48, 60, 61, 72, 84):
                profiles(grid, h)
        if not h:
            continue
        check(
            (values["temp_2m_p10"] <= t) & (values["temp_2m_p90"] >= t),
            "temperature intervals",
        )
        for key in ("dewpoint_2m", "wind_speed"):
            if key + "_p10" in values or key + "_p90" in values:
                low, high = values[key + "_p10"], values[key + "_p90"]
                check((low <= values[key]) & (values[key] <= high), key + " intervals")
                if key == "dewpoint_2m":
                    check(
                        (low <= values["temp_2m_p10"])
                        & (high <= values["temp_2m_p90"]),
                        "dew point bounds",
                    )
                else:
                    check(low >= 0, "nonnegative wind intervals")
        totals.append(values["precip_total"])
        check(totals[-1] >= totals[-2], "monotone precipitation")
        for name, period in ACCUMULATIONS.items():
            if h >= period:
                check(
                    abs(totals[-1] - totals[-1 - period] - values[name]) <= 0.0011, name
                )
        if h >= 6:
            check(values["pop_6h"] >= values["pop_1h"], "wet-hour union")
            if WET_DAY in grid.hours and h <= 60:
                six_windows.append(values["pop_6h"])
                if h >= 24:
                    require(len(six_windows) == 19, "Incomplete six-hour windows")
                    for six in six_windows:
                        check(values[WET_DAY] >= six, "wet-day subset")
        if phase_data is not None and "precip_phase" in values:
            check(phase_data[h - 1].sum(1) <= 1000, "precipitation phase sum")
            check(
                values["precip_phase"] == phase.category(phase_data[h - 1]),
                "precipitation type",
            )
        for keys in (
            ("pop_1h", "rain_ge010", "rain_ge050"),
            ("echo_20dbz", "echo_35dbz", "echo_45dbz"),
            ECHO_WINDOW,
            ("gust_ge40", "gust_ge50"),
            ("new_snow_ge1", "new_snow_ge3"),
            ("snow_6h_ge01", "snow_6h_ge05"),
            (WET_DAY, "liquid_ge05", "liquid_ge1"),
        ):
            previous = 100.0
            for name in keys:
                if name in values:
                    a = values[name]
                    check((a >= 0) & (a <= previous), name)
                    previous = a
        if {"gust_p50", "gust_p90"} <= values.keys():
            check(values["gust_p50"] <= values["gust_p90"], "gust intervals")
        if "rain_ge010" in values:
            minimum = (
                0.01 * values["pop_1h"]
                + 0.09 * values["rain_ge010"]
                + 0.40 * values.get("rain_ge050", 0)
            )
            check(minimum / 100 <= values["precip"] + 0.0006, "rain thresholds")
        if {"snow_depth", "snow_depth_ge1"} <= values.keys():
            check(
                values["snow_depth_ge1"] <= values["snow_depth"] * 100 + 0.51,
                "snow cover",
            )
        for name in ECHO_WINDOW:
            hourly = name.removesuffix("_6h")
            if name in values and hourly in values:
                for k in range(h - 5, h + 1):
                    check(values[name] >= read(hourly, k), f"{name} below F{k:02}")
        if "echo_p90" in values:
            peak = values["echo_p90"]
            check((peak == 0) | ((peak >= 5) & (peak <= 65)), "echo quantile")
            for dbz in (20, 35, 45):
                key = f"echo_{dbz}dbz"
                if key in values:
                    prob = values[key]
                    check(
                        ((prob <= 10.01) | (peak >= dbz))
                        & ((prob >= 9.99) | (peak <= dbz)),
                        key + " vs P90",
                    )


def numerical(grid: Reader, *, simulation: bool = False, refl_gen: bool = False) -> None:
    """Check all cells and leads, scanning national grids in time-series order."""
    if grid.storage:
        for first in range(0, grid.storage.blocks, 4):
            _numerical_part(grid, first, min(first + 4, grid.storage.blocks), simulation, refl_gen)
    else:
        _numerical_part(grid, 0, 1, simulation, refl_gen)
    for lat, lon in CITIES:
        require(
            grid.point("temp_2m", grid.horizon, lat, lon) is not None,
            "Missing state output",
        )
    outside = OUTSIDE
    if grid.extended:
        for lat, lon in (
            (49.3, -123.12),
            (43.65, -79.38),
            (28.0, -86.5),
            (25.7, -100.3),
            (45.0, -126.0),
            (44.0, -86.7),
            (38.0, -70.0),
        ):
            require(
                grid.point("temp_2m", grid.horizon, lat, lon) is not None,
                "Coverage gap across border",
            )
        outside = (
            (55.0, -99.0),
            (21.31, -157.86),
            (20.66, -103.35),
            (45.0, -55.0),
            (30.0, -140.0),
        )
    for lat, lon in outside:
        require(
            grid.point("temp_2m", grid.horizon, lat, lon) is None,
            "Returned value outside domain",
        )


def audit(run: str, full: bool = False, preview: bool = False) -> dict:
    """Validate the exact published pair of map and grid directories, without changing them."""
    validate(run)
    base = BASE / "preview/data" if preview else BASE.parent
    return audit_pair(
        base / "rendered" / MODEL / run, base / MODEL / "grids", full, preview
    )


def audit_pair(
    directory: Path, grids: Path, full: bool = False, preview: bool = False
) -> dict:
    """Check a pair of staged directories before swapping a publication."""
    run = directory.name
    validate(run)
    meta = json.loads((directory / "run_meta.json").read_text())
    grid = Reader(grids, run)
    require(
        meta["is_complete"] and meta["run_id"] == run and meta["model"] == MODEL,
        "Incomplete cycle",
    )
    require(
        meta["forecast_hours"]
        == meta["completed_fxx"]
        == list(range(grid.horizon + 1)),
        "Incomplete forecast horizon",
    )
    layers = set(meta["parameters"])
    require(
        layers == {k for k in grid.hours if not k.endswith("_dir")},
        "Inventory mismatch",
    )
    info = meta["plains"]
    require(
        ("echo_evolution" in info) == any(max(grid.hours.get(k, []), default=0) > 3 for k in EVOLVING_RADAR),
        "Unexpected reflectivity range",
    )
    require(
        (info.get("pressure_calibration") is not None)
        == ("layers.npz" in grid.profile_components),
        "Pressure-level adjustment missing or unexpected",
    )
    require(
        bool(info["observations"].get("doppler_sites"))
        == ("velocity.npy" in grid.profile_components),
        "Doppler wind adjustment missing or unexpected",
    )
    required = set(SURFACE + ALOFT + DIAGNOSTICS)
    if "wet_day" in info:
        required.add(WET_DAY)
    required.update(info.get("comparisons", ()))
    required.update(info.get("winter", ()))
    required.update(info.get("ceiling", ()))
    required.update(info.get("inflow", ()))
    if info["profiles"]:
        required.update(COLUMN)
    for key in (
        "gusts",
        "daily",
        "interval",
        "precip",
        "snow",
        "strength",
        "phase",
        "echo_window",
        "ranges",
    ):
        required.update(info.get(key, ()))
    if "echo" in info["components"]:
        required.update(ECHO)
    if "flash" in info["components"]:
        required.add(LIGHTNING)
    if info.get("activity"):
        require("flash" in info["components"] and "glm" in info["components"], "Missing GLM networks")
        required.add(FLASH_ACTIVITY)
    require((FLASH_ACTIVITY in layers) == bool(info.get("activity")), "Unexpected flash activity")
    require(required <= layers, f"Missing products {required - layers}")
    provenance(directory, meta, preview, grid)
    count = maps(directory, grid, full)
    numerical(grid, simulation="echo_domain" in info, refl_gen="refl_gen" in info)
    return {
        "run": run,
        "layers": len(layers),
        "maps": count,
        "hours": grid.horizon + 1,
        "all_rasters_decoded": full,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="UTC initialization YYYYMMDDHH")
    parser.add_argument(
        "--preview", action="store_true", help="Check the private development sandbox"
    )
    parser.add_argument(
        "--full", action="store_true", help="Decode and mask-check every raster"
    )
    LOG.info("Verified %s", audit(**vars(parser.parse_args())))
