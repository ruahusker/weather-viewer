"""Build, check and atomically publish one observation-only FART cycle."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from pipeline.config import CURRENT_PALETTE_VERSION, DATA_DIR, RENDERED_DIR
from pipeline.raster import configure_webp_verification

from . import cwop, feedback, ground, hads, immediate, lightning, ocean, pressure, rwis
from .archive import STATES, catalog
from .cloud import CloudState
from .companions import configured
from .conditions import Conditions, observing_sites
from .coverage import BASE, EXTENDED, HORIZON, NATIONAL
from .daily import Rolling
from .domain import BOUNDS, HEIGHT, WIDTH, mask
from .echo_window import Windows
from .forecast import constrain, interpolate_profiles
from .fusion import MAX_LEAD, Fusion
from .grids import Writer, indices
from .history_buffer import HistoryBuffer
from .imaging import live as image_features
from .interpolation import Analysis
from .live import LIVE, collect
from .long_range import FIRST, LAST, OVERLAP, Continuation, join_profiles, offset
from .motion import STEP_MINUTES, Nowcast, scenes
from .observations import hour, instant
from .products import (
    ALOFT,
    COLUMN,
    COMPARISONS,
    DIAGNOSTICS,
    ECHO,
    EVOLVING_RADAR,
    FLASH_ACTIVITY,
    FLASH_LEADS,
    LIGHTNING,
    MODEL,
    PARAMETERS,
    SURFACE,
    WET_DAY,
    WINTER,
    Derive,
    first_hour,
    last_hour,
)
from .profiles import Columns
from .records import FORECAST_HOURS, LAGS, Window, target_ids
from .release import Release, public_preview
from .render import Maps
from .render_hours import RenderHours
from .retention import prune
from .road_adjustment import Correction as RoadCorrection
from .sensors import CORE, SENSOR_DIR, domestic_coverage
from .service import publication_window, record
from .streaming import Updating, assets, recover, released_observations
from .tracking import EchoState
from .verification import station_pixels

if TYPE_CHECKING:
    from .echo_blend import Continental
    from .storm_live import Evolution

LOG = logging.getLogger(__name__)
PRIVATE = DATA_DIR / MODEL
PUBLIC = RENDERED_DIR / MODEL
GRIDS = PRIVATE / "grids"
FEEDBACK = PRIVATE / "feedback"
ACTIVE = PRIVATE / "active"
IS_LIVE = PUBLIC.resolve() == (BASE.parent / "rendered" / MODEL).resolve()


def save_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def progress(stamp: str, phase: str, frames: int = 0) -> None:
    if IS_LIVE:
        record(PRIVATE / "progress.json", stamp=stamp, phase=phase, frames=frames)


def sample_tracked_echo(stamp: str, h: int, growth: dict, composite: np.ndarray) -> None:
    """Preserve pre-sharpening forecasts only for explicitly reserved private issues.

    Research directories must already exist. Samples never feed back into
    the issue and a full disk or missing experiment must not block a forecast.
    """
    if not IS_LIVE or not 4 <= h <= 12 or len(stamp) != 10 or not stamp.isdecimal():
        return
    try:
        folder = PRIVATE / "experiments" / "tracked" / stamp
        if not folder.is_dir() or folder.is_symlink():
            return
        dest = folder / f"f{h:02d}.npz"
        if dest.exists() or shutil.disk_usage(folder).free < 32 << 30:
            return
        with tempfile.NamedTemporaryFile(dir=folder) as f:
            np.savez(
                f, issue=stamp, lead=h, tracked=growth["reflectivity"],
                low=growth["refl_1km"], composite=composite,
            )
            f.flush()
            dest.hardlink_to(f.name)
    except Exception as error:  # noqa: BLE001 - isolate this optional diagnostic from publication
        LOG.warning("Skipped private echo sample %s F%02d: %s", stamp, h, error)


def validate_cycle(
    staged: Path,
    writer: Writer,
    echo: bool = False,
    profiles: bool = False,
    optional: tuple[str, ...] = (),
    flash: bool = False,
    evolving: bool = False,
    refl_gen: bool = False,
    through: int | None = None,
) -> None:
    """Reject incomplete cycles. The optional sensor products have shorter windows."""
    for name in (
        *SURFACE,
        *ALOFT,
        *DIAGNOSTICS,
        *optional,
        *(ECHO if echo else ()),
        *(COLUMN if profiles else ()),
        *((LIGHTNING,) if flash else ()),
        *(EVOLVING_RADAR if evolving else ()),
    ):
        end_hour = last_hour(name, writer.horizon, evolving=evolving)
        if refl_gen and name in ("reflectivity", "precip_type"):
            end_hour = min(writer.horizon, 60)
        expected = list(range(first_hour(name), end_hour + 1))
        actual = writer.hours.get(name, [])
        if name in EVOLVING_RADAR and getattr(writer, "simulated_echoes", False) and 0 not in actual:
            expected = expected[1:]
        if through is not None:
            expected = [h for h in expected if h <= through]
            actual = sorted(h for h in actual if h <= through)
        if actual != expected:
            raise ValueError(f"Incomplete required field {name}")
    if through is None:
        for name in PARAMETERS:
            for h in writer.hours.get(name, []):
                assets(staged, name, h)


def local_cells() -> np.ndarray:
    sites = catalog()["surface"]
    stations = target_ids(sites, in_state=True)
    pixels = station_pixels(sites, stations)
    return indices()[pixels]


def history_workers(overlap: bool) -> int:
    """Reserve one extra slot for independent gusts only with CPU and heap headroom."""
    if not overlap or os.getenv("WX_PLAINS_GUST_WORKER") != "1":
        return 1
    from .refl_flow_v4 import tile_workers

    # Same single-threaded math and conservative memory reservation as
    # paired reflectivity. The two passes never run concurrently.
    return tile_workers(2)


def time_fields(
    h: int, daily: Rolling | None, release: Release, core: np.ndarray,
    upper: np.ndarray, elevation: np.ndarray, evolution: Evolution | Continental | None, local: np.ndarray,
) -> tuple[dict, dict | None]:
    """Advance ordered histories once on pristine calibrated station and grid fields."""
    totals = daily.append(h, core, upper, elevation) if daily and h else {}
    if release.interval and h >= 6:
        totals.update(release.interval.fields(list(daily.past), h))
    growth = evolution.fields(h, core[local], upper[local]) if evolution is not None else None
    return totals, growth


def attach_pacific(
    evolution: Continental, strip: np.ndarray | None, full_disk: np.ndarray | None
) -> dict[str, int]:
    """Supplement offshore inputs without changing the issue's observation record."""
    radar = evolution.radar
    if strip is None or full_disk is None or radar is None or evolution.open.clouds is None:
        return {}
    from . import extended_grid
    from .echo_pacific import Offshore

    radar_coverage = np.zeros(extended_grid.mask().shape, dtype=bool)
    radar_coverage[radar.y, radar.x] = np.isfinite(radar.launch).any(axis=1)
    supplement = Offshore(evolution.open, strip, full_disk, radar_coverage)
    evolution.open = supplement
    return supplement.recovered


def network(window: Window, sites: dict) -> dict:
    """Describe the latest measured inputs separately from the forecast grid."""
    import shapely

    from .domain import footprint
    from .observations import LEVELS

    def place(site: dict) -> dict:
        return {key: site.get(key) for key in ("id", "lat", "lon", "state", "country")}

    def reading(x: float) -> float | None:
        return round(float(x), 2) if np.isfinite(x) else None

    surface = []
    for site, row in zip(sites["surface"], window.surface[0, 0], strict=True):
        if np.isfinite(row[:2]).all():
            surface.append(
                dict(
                    place(site),
                    temp_f=reading(row[0]),
                    dew_f=reading(row[1]),
                    wind_mph=reading(row[4]),
                    gauge_in=reading(row[8]),
                )
            )
    balloon = []
    for site, profile in zip(sites["balloons"], window.upper[0, 0], strict=True):
        temp, dew, u, v, height = profile[LEVELS.index(500)]
        if np.isfinite(temp):
            balloon.append(
                dict(
                    place(site),
                    temp_c=reading(temp),
                    dew_c=reading(dew),
                    wind_kt=reading(np.hypot(u, v)),
                    height_m=reading(height),
                )
            )
    outline = shapely.set_precision(footprint().simplify(0.025), 0.001)
    return {"surface": surface, "balloons": balloon, "outline": json.loads(shapely.to_geojson(outline))}


def thermometers(
    window: Window, stats: dict, release: Release, analysis: Analysis, now: int
) -> tuple[list[RoadCorrection], dict]:
    """Use only the networks and lead times supported by independent sensor tests."""
    support = {}
    corrections = []
    for key, name, obs, model in (
        ("road", "roads", rwis, release.roads),
        ("rural", "rural", hads, release.rural),
    ):
        if model is None:
            continue
        measurements = obs.current(now)
        sites = []
        if np.isfinite(measurements[:, 0]).any():
            correction = RoadCorrection(
                model,
                window.surface[:, 0],
                measurements[None],
                window.hours,
                analysis.layout.points,
                previous=window.surface[:, 1] if model.rural else None,
            )
            corrections.append(correction)
            for j in np.flatnonzero(correction.usable[0]):
                site = obs.STATIONS[j]
                sites.append(
                    {
                        "id": site["id"],
                        "state": site["state"],
                        "lon": site["lon"],
                        "lat": site["lat"],
                        "age": round(float(measurements[j, 2]), 1),
                        "temp_f": round(float(measurements[j, 0]), 1),
                    }
                )
        if sites:
            support[name] = sites
        stats[key + "_sites"] = len(sites)
        stats[key + "_leads"] = np.flatnonzero(model.gain.any(1)).tolist()
        LOG.info("Accepted %d thermometers (%s)", len(sites), name)
    return corrections, support


def air_profiles(
    release: Release, window: Window, anchors: np.ndarray, now: int, geometry: dict
) -> np.ndarray:
    """Apply the optional upper-air blend only to the published profiles."""
    if not release.air:
        raise ValueError("An upper-air network is required")
    air_cfg = configured("air_v3", release.path, now) or configured("air_v2", release.path, now)
    if air_cfg is None:
        return interpolate_profiles(window, release.air.predict(window, anchors))[0]
    from .conditions import AirEnsembleCompanion

    companion = AirEnsembleCompanion(*air_cfg)
    profiles = companion.predict(window, anchors, release.air)
    geometry["air_v2"] = {
        "version": air_cfg[1]["version"],
        "kind": air_cfg[1]["kind"],
        "members": len(companion.models),
        "channel_weights": [round(float(x), 3) for x in companion.channel_weights.tolist()],
    }
    LOG.info(
        "Loaded AirEnsemble companion %s (kind=%s, members=%d, weights=%s)",
        air_cfg[1]["version"], air_cfg[1]["kind"], len(companion.models), geometry["air_v2"]["channel_weights"],
    )
    return interpolate_profiles(window, profiles)[0]


def stage(
    now: int, release: Release, workspace: Path, render: Path, refresh: bool, updating: Updating | None = None
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Issue from stations, balloons, radar, ABI and GLM observations."""
    started_at = datetime.now(UTC)
    init = instant(now)
    stamp = init.strftime("%Y%m%d%H")
    manifest = release.manifest
    version = manifest["version"]
    geometry = {}
    if EXTENDED:
        from . import extended_grid

        geometry = {"map_domain": "continental", "geometry_sha256": extended_grid.verify()}
        # Use the same cross-worker lossless WebP sampling as the other
        # operational models. The isolated service owns a private counter.
        # WX_WEBP_VERIFY_ALL=1 restores a full decode for every frame.
        if IS_LIVE:
            configure_webp_verification(PRIVATE)
    if instant(release.calibration.cutoff) >= init:
        raise ValueError("Cannot issue a forecast prior to calibration")
    if manifest["preview"] and IS_LIVE and not public_preview(manifest):
        raise ValueError("These trial weights are restricted to the preview server")
    progress(stamp, "observations")
    # Fetch each state's COOP reports in series, in parallel with the other
    # feeds. The thread must be joined before forking any radar or map workers.
    pacific = None
    enable_pacific = EXTENDED and refresh and os.getenv("WX_PLAINS_PACIFIC_R37") == "1"
    with ThreadPoolExecutor(max_workers=7 if enable_pacific else 1, thread_name_prefix="coop") as reports:
        if enable_pacific:
            try:
                from .pacific_live import PacificCycle
                pacific = PacificCycle(reports, PRIVATE / "pacific-r37", now)
                geometry["pacific_r37"] = pacific.meta
            except Exception:  # noqa: BLE001 - optional experimental path
                LOG.exception("Pacific r37 setup failed, using the national forecast")
                geometry["pacific_r37"] = {"version": "r37", "state": "fallback"}
        coop = (
            reports.submit(ground.current, now, refresh=refresh)
            if release.ground or release.snow else None
        )
        window, stats = collect(now, refresh=refresh)
        LOG.info("Reports for %s: %s", stamp, stats)
        motion = Nowcast(*scenes(init))
        observed = motion.audit()
        cloud_state = CloudState(motion) if release.cloud and motion.cloud is not None else None
        echo_state = (
            EchoState(motion.previous.dbz, motion.latest.dbz, motion.radar, STEP_MINUTES)
            if release.tracking and motion.radar is not None
            else None
        )
        tracking_hours = []
        progress(stamp, "forecast")
        base_series, anchors = release.forecaster.predict(window)
        raw_buoys = None
        na2_phys_traj = None
        na2_phys_grid = None
        na3_phys_traj = None
        na3_phys_grid = None
        na3_knot_leads = None
        na3_refl_driver = None
        na3_f00_refl_u8 = None
        core_cfg = (
            configured("core24_v9", release.path, now)
            or configured("core21_v8", release.path, now)
            or configured("core18_v7", release.path, now)
            or configured("core15_v6", release.path, now)
            or configured("core12_v5", release.path, now)
            or configured("core9_v5", release.path, now)
            or configured("core9", release.path, now)
            or configured("core6", release.path, now)
        )
        if core_cfg is not None:
            from .conditions import CoreEnsembleCompanion

            core_companion = CoreEnsembleCompanion(*core_cfg)
            core_companion.pacific = pacific
            base_series, anchors, core_info = core_companion.blend(
                window, base_series, anchors, now, refresh=refresh
            )
            raw_buoys = getattr(core_companion, "last_raw_buoys", None)
            na2_phys_traj = getattr(core_companion, "last_na2_phys", None)
            na2_phys_grid = getattr(core_companion, "na2_grid", None)
            na3_phys_traj = getattr(core_companion, "last_na3_phys", None)
            na3_phys_grid = getattr(core_companion, "na3_grid", None)
            na3_knot_leads = getattr(core_companion, "last_na3_knot_leads", None)
            na3_refl_driver = getattr(core_companion, "last_na3_refl_driver", None)
            na3_f00_refl_u8 = getattr(core_companion, "last_f00_refl_u8", None)
            core_info["total_members"] = len(release.forecaster.models) + core_info["members"]
            geometry["core_ensemble"] = core_info
            stats["core_ensemble"] = core_info
            LOG.info(
                "Loaded CoreEnsemble companion %s (members=%d, buoys=%d, arctic=%s, goes=%s, atl=%s, f00_refl=%s, atms=%s)",
                core_info["version"], core_info["members"], core_info["buoys_live"],
                core_info.get("arctic"), core_info.get("goes"),
                core_info.get("atlantic_buoys"), core_info.get("f00_refl"), core_info.get("atms"),
            )
            del core_companion
        mslp_cfg = configured("mslp_v2", release.path, now) or configured("mslp_v1", release.path, now)
        if mslp_cfg is not None:
            if raw_buoys is None and refresh:
                try:
                    from . import buoys

                    raw_buoys, _ = buoys.recent(now)
                except Exception as exc:
                    LOG.warning("MSLPCompanion buoy fallback fetch failed: %s", exc)
            from .conditions import MSLPCompanion

            mslp_companion = MSLPCompanion(*mslp_cfg)
            mslp_companion.pacific = pacific
            base_series, mslp_info = mslp_companion.apply(window, base_series, raw_buoys, now, refresh=refresh)
            geometry["mslp_specialist"] = mslp_info
            stats["mslp_specialist"] = mslp_info
            LOG.info(
                "Loaded MSLPCompanion %s (members=%d, buoys=%d, arctic=%s)",
                mslp_info["version"], mslp_info["members"], mslp_info["buoys_live"], mslp_info.get("arctic"),
            )
            del mslp_companion
        base = base_series[0]
        profiles = interpolate_profiles(window, anchors)[0]
        published_profiles = profiles
        if release.air:
            published_profiles = air_profiles(release, window, anchors, now, geometry)
        continuation = Continuation.load(release.path, workspace, now, window, base, profiles)
        horizon = len(FORECAST_HOURS) - 1
        profile_join = None
        if continuation:
            horizon = LAST
            published_profiles, profile_join = join_profiles(published_profiles, continuation.upper, now)
            geometry["extension"] = {
                "version": continuation.manifest["version"],
                "first": FIRST, "last": LAST,
                "join_adjusted": continuation.scores["join"]["adjust"],
                "profile_join": profile_join,
                "verification": "extension.json",
            }
        images = image_features(motion) if release.sensors or (release.phase and release.phase.echo) else {}
        glm = {}
        if "glm" in release.sensors:
            flash_features, glm = lightning.current(init)
            if flash_features is not None:
                images["glm"] = flash_features
            del flash_features
        stats["fusion"] = {
            kind: round(float(np.isfinite(data).all(axis=-1).mean()), 5)
            for kind, data in images.items()
            if kind in release.sensors
        }
        fusion = Fusion(release.sensors, now, images)
        analysis = Analysis(release.forecaster.ids, softness=manifest["softness"])
        corrections, support = thermometers(window, stats, release, analysis, now) if refresh else ([], {})
        community = None
        if release.cwop and refresh:
            community, stats["cwop"] = cwop.current(
                release.cwop, now, window.surface[0], analysis.layout.points
            )
            if community is not None:
                corrections.append(community)
            LOG.info("CWOP reports %s", stats["cwop"])
        offshore = None
        if release.ocean and refresh:
            offshore, stations, ocean_raw = release.ocean.live(now, return_raw=True)
            if ocean_raw is not None:
                raw_buoys = ocean_raw
            stats["buoys"] = {"available": len(stations), "used": offshore is not None}
            if offshore is not None:
                support["buoys"] = stations
                ocean_weights = ocean.spatial(analysis.layout.points, release.ocean.centers)
            LOG.info("Buoy coverage %s", stats["buoys"])
        ids = target_ids(catalog()["surface"], in_state=True)
        recent = None
        if release.immediate:
            recent, stats["recent_errors"] = release.immediate.current(now, version, ids, FEEDBACK)
            LOG.info("Recent error history %s", stats["recent_errors"])
        initial = window.surface[0, 0, ids][:, feedback.LINEAR]
        adapt = feedback.current(now, version, FEEDBACK, initial=initial)
        adjustments = feedback.projection() if adapt.info["adopted"] else None
        local = local_cells()
        depths = None
        if coop is not None:
            depths, info = coop.result()
            stats["coop"] = dict(info, used=depths is not None)
            LOG.info("COOP coverage %s", stats["coop"])
    qpf_na3_fast_cfg = configured("qpf_na3_fast", release.path, now)
    qpf_fast_cfg = None if qpf_na3_fast_cfg is not None else configured("qpf_fast", release.path, now)
    qpf_cfg = None if (qpf_na3_fast_cfg is not None or qpf_fast_cfg is not None) else configured("qpf", release.path, now)
    qpf_companion = None
    if qpf_na3_fast_cfg is not None:
        from .conditions import QPFNA3FastCompanion

        qpf_companion = QPFNA3FastCompanion(*qpf_na3_fast_cfg)
        geometry["qpf_distribution"] = {
            "version": qpf_na3_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": qpf_companion.FIRST,
            "last": qpf_companion.LAST,
            "soft_lo": qpf_companion.soft_lo,
            "soft_hi": qpf_companion.soft_hi,
            "scale_factor": qpf_companion.scale_factor,
            "has_na3_phys": na3_phys_traj is not None,
            "p_wet_brier_delta": 0.0,
        }
        LOG.info("Loaded QPF companion %s [numpy, na3_phys=%s] (lo=%.2f hi=%.2f scale=%.2f)",
                 qpf_na3_fast_cfg[1]["version"], na3_phys_traj is not None,
                 qpf_companion.soft_lo, qpf_companion.soft_hi, qpf_companion.scale_factor)
    elif qpf_fast_cfg is not None:
        from .conditions import QPFFastCompanion

        qpf_companion = QPFFastCompanion(*qpf_fast_cfg)
        geometry["qpf_distribution"] = {
            "version": qpf_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": qpf_companion.FIRST,
            "last": qpf_companion.LAST,
            "soft_lo": qpf_companion.soft_lo,
            "soft_hi": qpf_companion.soft_hi,
            "scale_factor": qpf_companion.scale_factor,
            "p_wet_brier_delta": 0.0,
        }
        LOG.info("Loaded QPF companion %s [numpy] (lo=%.2f hi=%.2f scale=%.2f)",
                 qpf_fast_cfg[1]["version"], qpf_companion.soft_lo, qpf_companion.soft_hi, qpf_companion.scale_factor)
    elif qpf_cfg is not None:
        from .conditions import QPFCompanion

        qpf_companion = QPFCompanion(*qpf_cfg)
        geometry["qpf_distribution"] = {
            "version": qpf_cfg[1]["version"],
            "engine": "torch",
            "first": qpf_companion.FIRST,
            "last": qpf_companion.LAST,
            "soft_lo": qpf_companion.soft_lo,
            "soft_hi": qpf_companion.soft_hi,
            "scale_factor": qpf_companion.scale_factor,
            "p_wet_brier_delta": 0.0,
        }
        LOG.info("Loaded QPF companion %s (lo=%.2f hi=%.2f scale=%.2f)",
                 qpf_cfg[1]["version"], qpf_companion.soft_lo, qpf_companion.soft_hi, qpf_companion.scale_factor)
    gusts_na3_fast_cfg = configured("gusts_na3_fast", release.path, now)
    gusts_fast_cfg = None if gusts_na3_fast_cfg is not None else configured("gusts_fast", release.path, now)
    gusts_cfg = None if (gusts_na3_fast_cfg is not None or gusts_fast_cfg is not None) else configured("gusts", release.path, now)
    gust_companion = None
    if gusts_na3_fast_cfg is not None:
        from .conditions import GustNA3FastCompanion

        gust_companion = GustNA3FastCompanion(*gusts_na3_fast_cfg)
        geometry["gust_distribution"] = {
            "version": gusts_na3_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": gust_companion.FIRST,
            "last": gust_companion.LAST,
            "has_na3_phys": na3_phys_traj is not None,
        }
        LOG.info("Loaded Gust companion %s [numpy, na3_phys=%s]",
                 gusts_na3_fast_cfg[1]["version"], na3_phys_traj is not None)
    elif gusts_fast_cfg is not None:
        from .conditions import GustFastCompanion

        gust_companion = GustFastCompanion(*gusts_fast_cfg)
        geometry["gust_distribution"] = {
            "version": gusts_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": gust_companion.FIRST,
            "last": gust_companion.LAST,
        }
        LOG.info("Loaded Gust companion %s [numpy]", gusts_fast_cfg[1]["version"])
    elif gusts_cfg is not None:
        from .conditions import GustCompanion

        gust_companion = GustCompanion(*gusts_cfg)
        geometry["gust_distribution"] = {
            "version": gusts_cfg[1]["version"],
            "engine": "torch",
            "first": gust_companion.FIRST,
            "last": gust_companion.LAST,
            "weights_by_band": gust_companion.weights_by_band,
        }
        LOG.info("Loaded Gust companion %s (weights=%s)",
                 gusts_cfg[1]["version"], gust_companion.weights_by_band)
    residual_fast_cfg = configured("residual_fast", release.path, now)
    residual_cfg = None if residual_fast_cfg is not None else configured("residual", release.path, now)
    residual_companion = None
    if residual_fast_cfg is not None:
        from .conditions import SurfaceResponseFastCompanion

        residual_companion = SurfaceResponseFastCompanion(*residual_fast_cfg)
        geometry["surface_response_v2"] = {
            "version": residual_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": residual_companion.FIRST,
            "last": residual_companion.LAST,
        }
        LOG.info("Loaded SurfaceResponse companion %s [numpy]", residual_fast_cfg[1]["version"])
    elif residual_cfg is not None:
        from .conditions import SurfaceResponseCompanion

        residual_companion = SurfaceResponseCompanion(*residual_cfg)
        geometry["surface_response_v2"] = {
            "version": residual_cfg[1]["version"],
            "engine": "torch",
            "first": residual_companion.FIRST,
            "last": residual_companion.LAST,
        }
        LOG.info("Loaded SurfaceResponse companion %s", residual_cfg[1]["version"])
    ceiling_fast_cfg = configured("ceiling_fast", release.path, now)
    ceiling_cfg = None if ceiling_fast_cfg is not None else configured("ceiling", release.path, now)
    ceiling_companion = None
    if ceiling_fast_cfg is not None:
        from .conditions import CeilingFastCompanion

        ceiling_companion = CeilingFastCompanion(*ceiling_fast_cfg)
        geometry["ceiling_v2"] = {
            "version": ceiling_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": ceiling_companion.FIRST,
            "last": ceiling_companion.LAST,
        }
        LOG.info("Loaded Ceiling companion %s [numpy]", ceiling_fast_cfg[1]["version"])
    elif ceiling_cfg is not None:
        from .conditions import CeilingCompanion

        ceiling_companion = CeilingCompanion(*ceiling_cfg)
        geometry["ceiling_v2"] = {
            "version": ceiling_cfg[1]["version"],
            "engine": "torch",
            "first": ceiling_companion.FIRST,
            "last": ceiling_companion.LAST,
        }
        LOG.info("Loaded Ceiling companion %s", ceiling_cfg[1]["version"])
    ranges_fast_cfg = configured("ranges_fast", release.path, now)
    ranges_cfg = None if ranges_fast_cfg is not None else configured("ranges", release.path, now)
    ranges_companion = None
    if ranges_fast_cfg is not None:
        from .conditions import RangesFastCompanion

        ranges_companion = RangesFastCompanion(*ranges_fast_cfg)
        geometry["ranges_v2"] = {
            "version": ranges_fast_cfg[1]["version"],
            "engine": "numpy",
            "first": ranges_companion.FIRST,
            "last": ranges_companion.LAST,
        }
        LOG.info("Loaded Ranges companion %s [numpy]", ranges_fast_cfg[1]["version"])
    elif ranges_cfg is not None:
        from .conditions import RangesCompanion

        ranges_companion = RangesCompanion(*ranges_cfg)
        geometry["ranges_v2"] = {
            "version": ranges_cfg[1]["version"],
            "engine": "torch",
            "first": ranges_companion.FIRST,
            "last": ranges_companion.LAST,
        }
        LOG.info("Loaded Ranges companion %s", ranges_cfg[1]["version"])
    snow_cfg = configured("snow_fast", release.path, now)
    snow_companion = None
    if snow_cfg is not None:
        from .snow_fast import SnowFast

        if release.snow is None:
            raise ValueError("Snow companion requires an existing snow release")
        snow_companion = SnowFast(snow_cfg[0])
        geometry["snow_depth_model"] = {
            "version": snow_cfg[1]["version"], "first": 0, "last": HORIZON,
            "active": depths is not None,
        }
        LOG.info("Loaded snow depth companion %s (COOP available=%s)",
                 snow_cfg[1]["version"], depths is not None)
    terrain_cfg = configured("terrain_v2b", release.path, now)
    terrain_companion = None
    if terrain_cfg is not None:
        from .conditions import TerrainPhysicsV2bCompanion

        terrain_companion = TerrainPhysicsV2bCompanion(
            *terrain_cfg, analysis.layout.points, release.forecaster.ids
        )
        geometry["terrain_physics"] = {
            "version": terrain_cfg[1]["version"],
            "d0_km": terrain_companion.d0_km,
            "s_km": terrain_companion.s_km,
            "clamp_f": terrain_companion.clamp_f,
            "active_cells": int(len(terrain_companion.keep)),
        }
        LOG.info(
            "Loaded TerrainPhysicsV2b companion %s (d0=%.0fkm s=%.0fkm cells=%d)",
            terrain_cfg[1]["version"], terrain_companion.d0_km, terrain_companion.s_km,
            len(terrain_companion.keep),
        )
    refl_flow_v4_cfg = configured("refl_flow_v4", release.path, now)
    refl_gen_v2_cfg = None if refl_flow_v4_cfg is not None else configured("refl_gen_v2", release.path, now)
    refl_gen_cfg = None if (refl_flow_v4_cfg is not None or refl_gen_v2_cfg is not None) else configured("refl_gen", release.path, now)
    refl_gen_v2_companion = None
    refl_gen_companion = None
    if refl_flow_v4_cfg is not None:
        from .refl_flow_v4 import ReflFlowV4Companion

        v4_companion = ReflFlowV4Companion(*refl_flow_v4_cfg, seed=now)
        if na3_phys_traj is not None and na3_phys_grid is not None:
            v4_companion.set_na3_physics(na3_phys_traj, na3_phys_grid, knot_leads=na3_knot_leads)
            has_phys_lbl = "na3"
        elif na2_phys_traj is not None and na2_phys_grid is not None:
            v4_companion.set_na2_physics(na2_phys_traj, na2_phys_grid)
            has_phys_lbl = "na2"
        else:
            has_phys_lbl = "none"
        syn_info = None
        if na3_refl_driver is not None and na3_phys_grid is not None:
            goes_flow_u8 = None
            try:
                from . import goes_flow_v1

                goes_flow_u8 = goes_flow_v1.fetch_live_goes_flow_u8(
                    instant(now), timeout_s=15.0, allow_network=refresh
                )
            except Exception as exc:  # noqa: BLE001 - graceful zero-flow fallback
                LOG.warning("ReflFlowV4 live goes_flow_v1 fetch failed (using zero flow): %s", exc)
            syn_info = v4_companion.run_synoptic_from_driver(
                na3_refl_driver, na3_f00_refl_u8, goes_flow_u8, now, na3_phys_grid
            )
            if pacific is not None:
                try:
                    pacific.initialize(v4_companion, na3_f00_refl_u8, goes_flow_u8)
                except Exception:  # noqa: BLE001 - keep r36c active on missing inputs
                    LOG.exception("Pacific r37 rollout failed, using national forecast")
                    pacific.meta["state"] = "fallback"
                    pacific = None
            del goes_flow_u8
            na3_refl_driver = None
            na3_f00_refl_u8 = None
        refl_gen_v2_companion = v4_companion
        geometry["refl_gen"] = {
            "version": refl_flow_v4_cfg[1]["version"],
            "first": v4_companion.FIRST,
            "last": v4_companion.LAST,
            "fields": ["reflectivity", "precip_type"],
            "edge_taper": "synoptic-flow-v4",
            "has_na3_phys": na3_phys_traj is not None,
            "has_synoptic": syn_info is not None,
            "synoptic": syn_info,
        }
        LOG.info(
            "Loaded ReflFlowV4 companion %s (F%02d-F%02d, phys=%s, synoptic=%s)",
            refl_flow_v4_cfg[1]["version"], v4_companion.FIRST, v4_companion.LAST,
            has_phys_lbl, syn_info,
        )
    elif refl_gen_v2_cfg is not None:
        from .refl_gen_v2 import ReflGenV2Companion

        refl_gen_v2_companion = ReflGenV2Companion(*refl_gen_v2_cfg, seed=now)
        if na2_phys_traj is not None and na2_phys_grid is not None:
            refl_gen_v2_companion.set_na2_physics(na2_phys_traj, na2_phys_grid)
        geometry["refl_gen"] = {
            "version": refl_gen_v2_cfg[1]["version"],
            "first": refl_gen_v2_companion.FIRST,
            "last": refl_gen_v2_companion.LAST,
            "fields": ["reflectivity", "precip_type"],
            "edge_taper": "continuous-v2",
            "has_na2_phys": na2_phys_traj is not None,
        }
        LOG.info(
            "Loaded ReflGenV2 companion %s (F%02d-F%02d, na2_phys=%s)",
            refl_gen_v2_cfg[1]["version"], refl_gen_v2_companion.FIRST, refl_gen_v2_companion.LAST,
            na2_phys_traj is not None,
        )
    elif refl_gen_cfg is not None:
        from .refl_gen import ReflGenCompanion

        refl_gen_companion = ReflGenCompanion(*refl_gen_cfg, seed=now)
        geometry["refl_gen"] = {
            "version": refl_gen_cfg[1]["version"],
            "first": refl_gen_companion.FIRST,
            "last": refl_gen_companion.LAST,
            "fields": ["reflectivity", "precip_type"],
            "edge_taper": "environment-v1",
        }
        LOG.info(
            "Loaded ReflGen companion %s (F%02d-F%02d)",
            refl_gen_cfg[1]["version"], refl_gen_companion.FIRST, refl_gen_companion.LAST,
        )
    if pacific is not None and pacific.meta["state"] != "active":
        pacific.meta["state"] = "fallback"
        pacific = None
    marine_cfg = configured("marine_v1", release.path, now)
    marine_companion = None
    if marine_cfg is not None and refresh:
        if raw_buoys is None:
            try:
                from . import buoys

                raw_buoys, _ = buoys.recent(now)
            except Exception as exc:
                LOG.warning("MarineV1 buoy fallback fetch failed: %s", exc)
        if raw_buoys is not None:
            from .conditions import MarineV1Companion

            marine_companion = MarineV1Companion(*marine_cfg, analysis.index)
            n_pac = marine_companion.prepare(raw_buoys, now)
            if pacific is not None:
                try:
                    pacific.extend_marine(marine_cfg, raw_buoys)
                except Exception:  # noqa: BLE001 - preserve the original marine blend
                    LOG.exception("Pacific r37 coastal extension unavailable")
                    pacific.marine = None
            geometry["marine_v1"] = {
                "version": marine_cfg[1]["version"],
                "pressure_radius_km": marine_companion.pressure_radius_km,
                "pacific_buoys": n_pac,
                "offshore_cells": int(len(marine_companion.off_idx)),
                "first": 0,
                "last": 18,
            }
            LOG.info(
                "Loaded MarineV1 companion %s (buoys=%d offshore_cells=%d radius=%.0fkm)",
                marine_cfg[1]["version"], n_pac, len(marine_companion.off_idx),
                marine_companion.pressure_radius_km,
            )
    conditions = Conditions(
        release,
        analysis.layout.points,
        local,
        analysis.elev,
        qpf=qpf_companion,
        gusts=gust_companion,
        residual=residual_companion,
        snow_fast=snow_companion,
    )
    conditions.start(now, window.surface[0], depths)
    if na3_phys_traj is not None and na3_phys_grid is not None and na3_knot_leads is not None:
        conditions.set_na3_physics(na3_phys_traj, na3_phys_grid, na3_knot_leads)
    wet_cfg = configured("wet_day", release.path, now)
    wet_history = None
    if wet_cfg is not None:
        from .wet_release import open_history

        wet_history = open_history(
            wet_cfg[0], workspace, manifest, core_cfg, qpf_na3_fast_cfg or qpf_fast_cfg, residual_fast_cfg, terrain_cfg
        )
        conditions.wet_day_enabled = True
        geometry["wet_day"] = {
            "version": wet_cfg[1]["version"], "field": WET_DAY, "first": 24,
            "last": 60, "period_hours": 24, "threshold_in": 0.01,
        }
        LOG.info("Loaded 24-hour precipitation probabilities %s", wet_cfg[1]["version"])
    check, issued, unmodified = [], [], []
    writer = Writer(updating.grid if updating else workspace / "grids", horizon=horizon)
    velocity, wind_sites = None, []
    volumes, radar_columns = None, None
    storm = configured("storm", release.path, now)
    continental = configured("background", release.path, now)
    if continental and (
        not storm or continental[2]["reference"] != storm[1]["files"]["verification.json"]
    ):
        raise ValueError("The continental echo calibration requires the verified radar companion")
    evolution = None
    growth = None
    volume_sources = {}
    if (
        EXTENDED and release.vertical is not None
        and os.environ.get("WX_PLAINS_COMPARISONS") == "1"
        and os.environ.get("WX_PLAINS_VOLUMES") == "1"
    ):
        from .volume import Volumes

        volumes = Volumes(init)
    if release.doppler:
        velocity, wind_sites = release.doppler.current(
            init, published_profiles[0], analysis.layout.points, volumes=volumes
        )
        if velocity is not None:
            np.save(writer.folder / "velocity.npy", velocity)
            np.save(writer.folder / "velocity_gain.npy", release.doppler.gain)
        stats["doppler_sites"] = len(wind_sites)
        stats["doppler_levels"] = sum(len(s["levels"]) for s in wind_sites)
        stats["doppler_last"] = max((v["through"] for s in wind_sites for v in s["levels"]), default=None)
    elif volumes is not None:
        from .doppler import observe

        observe(init, volumes, velocity_data=False)
    if volumes is not None:
        volume_sources = {site: stack.meta for site, stack in volumes.sites.items()}
        stats["volume_sites"] = len(volume_sources)
        LOG.info("Usable Level II reflectivity volumes: %d", len(volume_sources))
    full_disk = disk_scan = pacific_strip = None
    if continental:
        from .echo_full_disk import collect as collect_disk

        if volumes is None:
            raise ValueError("The continental echo forecast requires profile rendering")
        pair = collect_disk(init) if refresh else None
        if pair is not None:
            full_disk, disk_scan = pair
            del pair
            if EXTENDED:
                from .echo_pacific import collect_strip

                pacific_strip = collect_strip(init, disk_scan)
        writer.simulated_echoes = True
    moisture = None
    humidity_cfg = configured("humidity", release.path, now)
    if humidity_cfg is not None:
        from . import atms_adjust
        from .records import coordinates

        if (
            not (release.air and release.vertical and release.layers and geometry.get("air_v2"))
            or os.getenv("WX_PLAINS_AIR_V3_SHA256") != atms_adjust.AIR
            or os.getenv("WX_PLAINS_CORE12_V5_SHA256") != atms_adjust.CORE
        ):
            raise ValueError("ATMS requires the verified national air ensemble")
        moisture, observations = atms_adjust.predict(
            humidity_cfg[0], DATA_DIR / "observations" / "atms", init,
            published_profiles, coordinates(catalog()["balloons"]),
        )
        geometry["humidity500"] = {
            "version": humidity_cfg[1]["version"],
            **{k: v for k, v in observations.items() if k != "pass_files"},
        }
        LOG.info("500 hPa ATMS observations for %s: %s", stamp, geometry["humidity500"])
    columns = (
        Columns(
            writer.folder,
            release.vertical,
            analysis.aloft,
            analysis.elev,
            published_profiles,
            release.layers,
            horizon=horizon,
            profile_join=profile_join,
            moisture=moisture,
        )
        if release.vertical is not None
        else None
    )
    maps = Maps(render, writer)
    products = Derive(analysis.elev)
    adjacent = None
    if EXTENDED and columns is not None and os.environ.get("WX_PLAINS_COMPARISONS") == "1":
        from .comparison import AdjacentHours
        from .kinematics import geometry as derivative_geometry

        derivative_geometry()
        adjacent = AdjacentHours()
    daily = Rolling(release.daily, scratch=workspace if EXTENDED else None) if release.daily or release.interval else None
    windows = Windows(release.echo_window) if release.echo_window else None
    if windows and EXTENDED:
        windows.buffer = HistoryBuffer(workspace, 7)
    range_init = None
    winter = adjacent is not None and os.environ.get("WX_PLAINS_WINTER") == "1"
    inflow = adjacent is not None and os.environ.get("WX_PLAINS_INFLOW") == "1"
    parallel = EXTENDED and os.getenv("WX_PLAINS_PARALLEL_HISTORY") == "1"
    overlap_gusts = parallel and os.getenv("WX_PLAINS_OVERLAP_GUSTS") == "1"
    stations = network(window, catalog())
    stations.update(support)
    if depths is not None:
        stations["coop"] = observing_sites(depths, now)

    def manifest_for(through: int) -> dict:
        """Write one self-contained description, with only the available hours visible."""
        complete = through == horizon
        validate_cycle(
            render,
            writer,
            "echo" in release.sensors,
            columns is not None,
            (
                *(COMPARISONS if adjacent is not None else ()),
                *(WINTER if winter else ()),
                *(("efhl",) if inflow else ()),
                *manifest.get("ceiling", []),
                *manifest.get("daily", []),
                *((WET_DAY,) if wet_cfg is not None else ()),
                *conditions.snow,
                *conditions.intensity,
                *manifest.get("strength", []),
                *manifest.get("gusts", []),
                *manifest.get("interval", []),
                *manifest.get("echo_window", []),
                *manifest.get("activity", []),
                *manifest.get("ranges", []),
                *manifest.get("phase", []),
            ),
            flash="flash" in release.sensors,
            evolving="echo_evolution" in geometry,
            refl_gen="refl_gen" in geometry,
            through=None if complete else through,
        )
        current = observed["latest"] or {}
        stats.update(
            radars=len(current.get("radar", {})),
            radar_coverage=current.get("coverage"),
            glm_end=glm.get("end"),
            satellite_end=(current.get("goes") or {}).get("end"),
        )
        stats["phase_radar_cells"] = conditions.echo_counts
        if radar_columns is not None:
            stats["volume_coverage"] = radar_columns.coverage
        available = {
            key: sorted(h for h in writer.hours[key] if h <= through)
            for key in PARAMETERS if key in writer.hours and min(writer.hours[key]) <= through
        }
        report = {
            "model": MODEL,
            "run_id": stamp,
            "init_time": init.strftime("%Y-%m-%dT%H:00:00Z"),
            "forecast_hours": list(range(horizon + 1)),
            "completed_fxx": list(range(through + 1)),
            "parameters": list(available),
            "is_complete": complete,
            "palette_version": CURRENT_PALETTE_VERSION,
            "started_at": started_at.isoformat(),
            "published_at": datetime.now(UTC).isoformat(),
            "plains": {
                "version": version,
                "name": "FART",
                "description": "Forecasts from Atmospheric Reports and Trends",
                "states": STATES,
                "horizon": horizon,
                "domain": "conus" if NATIONAL else "regional",
                **geometry,
                "spacing_m": 3000 if NATIONAL else None,
                "projection": "EPSG:5070" if NATIONAL else "EPSG:3857",
                "width": WIDTH,
                "height": HEIGHT,
                "cells": int(mask().sum()),
                "observations": released_observations(stats, through),
                "experimental": True,
                "learning": adapt.info,
                "evaluation": manifest["evaluation"],
                "training": manifest["training"],
                "calibration": manifest["calibration"],
                "preview": manifest["preview"],
                "profiles": columns is not None,
                "comparisons": list(COMPARISONS) if adjacent is not None else [],
                "winter": list(WINTER) if winter else [],
                "ceiling": manifest.get("ceiling", []),
                "inflow": ["efhl"] if inflow else [],
                "air_networks": (
                    len(release.air.models) + geometry.get("air_v2", {}).get("members", 0)
                    if release.air else 0
                ),
                "pressure_calibration": release.layers.gains.astype(bool).tolist() if release.layers else None,
                "network": True,
                "components": list(release.sensors),
                "strength": manifest.get("strength", []),
                "daily": manifest.get("daily", []),
                "snow": conditions.snow,
                "precip": conditions.intensity,
                "gusts": manifest.get("gusts", []),
                "interval": manifest.get("interval", []),
                "echo_window": manifest.get("echo_window", []),
                "activity": manifest.get("activity", []),
                "ranges": manifest.get("ranges", []),
                "phase": manifest.get("phase", []),
                "cloud_adjustments": release.cloud.weight.tolist() if release.cloud else [],
                "tracking_hours": tracking_hours,
            },
        }
        if not complete:
            report.update(updating=True, available=available)
        save_json(render / "bounds.json", BOUNDS)
        save_json(render / "run_meta.json", report)
        provenance = {
            "cutoff": init.isoformat(),
            "motion": observed,
            "volumes": volume_sources,
            "velocity": wind_sites,
            "lightning": glm,
            "network": stations,
            "surface": [row["id"] for row in stations["surface"]],
            "radiosondes": [row["id"] for row in stations["balloons"]],
            "station_lags": LAGS.tolist(),
            "balloon_age": int(window.age[0]),
            "release": manifest,
        }
        if humidity_cfg is not None:
            provenance["humidity500"] = {**observations, "extension": humidity_cfg[1]}
        if wet_cfg is not None:
            provenance["wet_day"] = wet_cfg[1]
        if continuation:
            provenance["extension"] = continuation.manifest
            if not (render / "extension.json").exists():
                shutil.copyfile(continuation.folder / "verification.json", render / "extension.json")
        if "echo_evolution" in geometry:
            provenance["echo_evolution"] = storm[1]
            if not (render / "growth.json").exists():
                shutil.copyfile(storm[0] / "verification.json", render / "growth.json")
        if "echo_domain" in geometry:
            provenance["echo_domain"] = continental[1]
            provenance["echo_abi"] = disk_scan
            if not (render / "simulation.json").exists():
                shutil.copyfile(continental[0] / "verification.json", render / "simulation.json")
        save_json(render / "observations.json", provenance)
        if not (render / "verification.json").exists():
            shutil.copyfile(release.path / "verification.json", render / "verification.json")
        if updating:
            if not publication_window(init, started_at, datetime.now(UTC), national=NATIONAL):
                raise ValueError("Cycle missed its publication window")
            updating.commit(render, writer, maps.cities, report, through)
        return report

    def rendered(count: int) -> None:
        if updating:
            end = updating.next_ready(writer)
            if end > updating.through:
                manifest_for(end)
            count = updating.through + 1
        progress(stamp, "render", count)

    with RenderHours(workspace, maps, now, rendered, columns) as workers:
        if winter:
            from .winter import SnowWindows

            workers.winter = SnowWindows(writer.cells)
            render.mkdir(parents=True, exist_ok=True)
            (render / ".kuchera-v1").touch()
        for h in range(HORIZON + 1):
            interpolated = analysis.surface(base[h : h + 1], np.array([now + h]), release.terrain)[0]
            fields = release.calibration.apply(constrain(interpolated), h, now + h, analysis.layout)
            if terrain_companion is not None and h >= 1:
                fields = terrain_companion.apply(fields, now + h)
            del interpolated
            if h == OVERLAP and continuation and continuation.scores["join"]["adjust"]:
                extra = continuation.surface(analysis, release.terrain, now, h)
                continuation.change = offset(fields, extra)
                del extra
            upper = (analysis.aloft @ profiles[h].reshape(len(profiles[h]), -1)).reshape(-1, 8, 5)
            core = fields
            if h == 0 and storm:
                storm_initial = core[local].copy()
            if h == 0 and release.ranges:
                range_init = core[:, :9].copy()
            if h in feedback.LEADS:
                unmodified.append(core[local][:, feedback.LINEAR])
            # Both branches read the same core. Join before changing upper
            # fields or forking a render worker. Each history has one writer.
            if parallel and h and (daily or evolution is not None):
                slots = history_workers(overlap_gusts)
                with ThreadPoolExecutor(max_workers=slots, thread_name_prefix="history") as pool:
                    pending = pool.submit(time_fields, h, daily, release, core, upper, analysis.elev, evolution, local)
                    background, local_products = conditions.apply(
                        h, core, upper, radar=images.get("radar"),
                        history=(pool, pending if slots == 1 else None) if overlap_gusts else None,
                    )
                    fields, echo, flash = fusion.apply(h, core, background=background)
                    totals, growth = pending.result()
                del pending
            else:
                totals, growth = time_fields(h, daily, release, core, upper, analysis.elev, evolution, local)
                background, local_products = conditions.apply(h, core, upper, radar=images.get("radar"))
                fields, echo, flash = fusion.apply(h, core, background=background)
            del background
            # Preserve each trained input through its final supported lead only.
            for source in tuple(images):
                if h >= MAX_LEAD[source]:
                    del images[source]
            for adjustment in corrections:
                fields = adjustment.apply(fields, h)
            if recent is not None and 0 < h < immediate.END:
                fields = immediate.apply(fields, analysis.layout.weights @ recent[h])
            if offshore is not None and h > 24:
                fields = ocean.apply(fields, ocean_weights @ offshore[h])
            if marine_companion is not None and 0 <= h <= 18:
                fields = marine_companion.apply(fields, h)
            weather = adapt.apply(fields, h, adjustments, station_rows=local)
            if pacific is not None and h <= 18:
                try:
                    pacific.surface(h, weather)
                except Exception:  # noqa: BLE001 - no partial surface updates
                    LOG.exception("Pacific r37 surface failed at F%02d", h)
                    pacific.meta["state"] = "fallback"
                    pacific = None
            if not np.isfinite(weather).all():
                raise ValueError(f"Non-finite forecast F{h:02d}")
            if h in feedback.LEADS:
                check.append(fields[local])
                issued.append(weather[local])
            del fields
            # Hydro and snow components were trained on core profiles. The upper-air
            # blend is evaluated independently for maps, columns and parcel diagnostics.
            if release.air or (profile_join and h > profile_join[0]):
                layer = published_profiles[h]
                del upper
                upper = (analysis.aloft @ layer.reshape(len(layer), -1)).reshape(-1, 8, 5)
            column_ground = None
            if columns:
                column_ground = columns.prepare(now + h, weather, upper)
                if h == 0 and volumes is not None and volumes.sites:
                    from .radar_columns import RadarColumns, mosaic

                    radar_columns = RadarColumns(mosaic(volumes, column_ground, upper), {})
                    volumes.sites.clear()
                    if storm:
                        from .storm_live import Evolution

                        evolution = Evolution.create(
                            storm[0], motion, radar_columns, now, analysis.layout.points,
                            local, storm_initial,
                        )
                        if evolution is not None:
                            echo_state = None
                            geometry["echo_evolution"] = {
                                "version": storm[1]["version"], "first": 1, "last": 12,
                                "fields": sorted(EVOLVING_RADAR),
                                "verification": "growth.json",
                            }
                            if "detail" in storm[2]:
                                from .storm_track import restore

                                evolution.detail = restore(storm[2]["detail"])
                                geometry["echo_evolution"]["detail"] = storm[2]["detail"]["method"]
                if h == 0 and continental:
                    from .echo_blend import Continental

                    echo_state = None
                    geometry.setdefault("echo_evolution", {
                        "version": storm[1]["version"], "first": 1, "last": 12,
                        "fields": sorted(EVOLVING_RADAR), "verification": "growth.json",
                    })
                    evolution = Continental(
                        continental[0], motion, full_disk, now, analysis.layout.points,
                        local, storm_initial, evolution,
                    )
                    pacific_samples = attach_pacific(evolution, pacific_strip, full_disk)
                    del pacific_strip
                    geometry["echo_domain"] = {
                        "version": continental[1]["version"], "first": 1, "last": 12,
                        "fields": sorted(EVOLVING_RADAR), "verification": "simulation.json",
                        "domain": "continental", "cells": writer.cells,
                        "uses_radar": evolution.radar is not None,
                        "uses_satellite": evolution.open.clouds is not None,
                        "full_disk": disk_scan is not None,
                        "pacific_samples": pacific_samples,
                    }
                    del full_disk
                if h == 0 and storm:
                    del storm_initial
            if velocity is not None and h < len(release.doppler.gain):
                upper[:, :3, 2:4] += velocity * release.doppler.gain[h, :, None]
            frame = products.hour(h, weather, upper, precip_rate=conditions.qpf_rate)
            if h and release.ceiling:
                frame.fields["ceil"] = (
                    ceiling_companion.forecast(now + h, h, core, analysis.elev)
                    if ceiling_companion is not None and ceiling_companion.FIRST <= h <= ceiling_companion.LAST
                    else release.ceiling.forecast(now + h, h, core, analysis.elev)
                )
            if adjacent is not None:
                adjacent.attach(h, frame, column_ground)
                frame.inflow = inflow
            if h == 0 and community is not None and community.pressure is not None:
                frame.fields[pressure.FIELD] = community.pressure
            if h and release.ranges:
                frame.fields.update(
                    ranges_companion.fields(
                        now + h, h, analysis.layout.points, range_init, core, weather,
                        products=release.ranges.info.get("products"),
                    )
                    if ranges_companion is not None and ranges_companion.FIRST <= h <= ranges_companion.LAST
                    else release.ranges.fields(now + h, h, analysis.layout.points, range_init, core, weather)
                )
            frame.phase = conditions.phase
            frame.fields.update(totals)
            frame.fields.update(local_products)
            frame.fields.update(conditions.probabilities(weather))
            if wet_history is not None and h:
                probability = wet_history.append(
                    h, weather[:, 10], conditions.wet_input(h, weather), frame.fields
                )
                if probability is not None:
                    frame.fields[WET_DAY] = probability
                if h == 60:
                    wet_history = None
                del probability
            if h:
                risk = release.calibration.temperature_events(weather, h)
                frame.fields.update(prob_freeze=risk[:, 0] * 100, prob_heat=risk[:, 1] * 100)
                del risk
            if echo is not None:
                frame.fields.update(zip(ECHO, (echo * 100).T))
                if release.strength:
                    frame.fields.update(release.strength.fields(now + h, h, core, echo))
            if windows:
                frame.fields.update(windows.append(h, now, core, frame.fields))
            if flash is not None:
                frame.fields[LIGHTNING] = flash * 100
                if release.activity is not None and h in FLASH_LEADS:
                    frame.fields[FLASH_ACTIVITY] = release.activity.forecast(now, h, core, flash)
            if refl_gen_v2_companion is not None and refl_gen_v2_companion.FIRST <= h <= refl_gen_v2_companion.LAST:
                options = {"control_surface": pacific.previous} if pacific is not None and h <= 18 else {}
                sharp_refl = refl_gen_v2_companion.apply(
                    h, now, weather, upper, precip_rate=conditions.qpf_rate, **options,
                )
                if pacific is not None and h <= 18:
                    try:
                        sharp_refl = pacific.echo(h, weather, upper, conditions.qpf_rate, sharp_refl)
                    except Exception:  # noqa: BLE001 - the national engine continues advancing
                        LOG.exception("Pacific r37 echoes failed at F%02d", h)
                        pacific.meta["state"] = "fallback"
                        pacific = None
                    if h == 18:
                        pacific = None
                if growth is not None and h <= 12:
                    sample_tracked_echo(stamp, h, growth, sharp_refl)
                    growth["reflectivity"] = sharp_refl
                    if "refl_1km" in growth:
                        r1 = growth["refl_1km"]
                        m1 = np.isfinite(r1)
                        clamped = np.minimum(r1, sharp_refl)
                        growth["refl_1km"] = np.where(m1, np.where(clamped >= 5.0, clamped, -32.0), r1).astype(np.float32)
                else:
                    frame.fields["reflectivity"] = sharp_refl
                if h == 60:
                    stats["refl_gen"] = refl_gen_v2_companion.summary()
                    refl_gen_v2_companion = None
                    na2_phys_traj = None
            elif refl_gen_companion is not None and refl_gen_companion.FIRST <= h <= refl_gen_companion.LAST:
                smooth_in = growth.get("reflectivity") if (growth is not None and h <= 12) else None
                # Compute the same continuity estimate used on the 700 mb map
                # before echo generation. The render worker reuses this array.
                if h > 12 and adjacent is not None:
                    frame.fields["omega_700mb"] = derivative_geometry().pressure_motion(
                        column_ground, upper, frame.previous_pressure
                    )
                sharp_refl = refl_gen_companion.apply(
                    h, now, weather, upper, smooth_refl=smooth_in, precip_rate=conditions.qpf_rate,
                    rh700=frame.fields.get("rh_700mb"), omega700=frame.fields.get("omega_700mb"),
                )
                if growth is not None and h <= 12:
                    sample_tracked_echo(stamp, h, growth, sharp_refl)
                    growth["reflectivity"] = sharp_refl
                    if "refl_1km" in growth:
                        r1 = growth["refl_1km"]
                        m1 = np.isfinite(r1)
                        clamped = np.minimum(r1, sharp_refl)
                        growth["refl_1km"] = np.where(m1, np.where(clamped >= 5.0, clamped, -32.0), r1).astype(np.float32)
                else:
                    frame.fields["reflectivity"] = sharp_refl
                if h == 60:
                    stats["refl_gen"] = refl_gen_companion.summary()
                    refl_gen_companion = None
            del core, echo, flash, weather, totals, local_products
            movement = motion.fields(h) if motion is not None else {}
            if radar_columns is not None and h <= 3:
                movement.update(radar_columns.fields(h, motion))
                if h == 3:
                    radar_columns.data.clear()
            if refl_gen_v2_companion is not None:
                if h == 0:
                    f00_r = movement.get("reflectivity")
                    if f00_r is None:
                        f00_r = movement.get("base_echo")
                    if f00_r is not None:
                        refl_gen_v2_companion.seed_f00_radar(f00_r)
                        if pacific is not None:
                            pacific.engine.seed_f00_radar(f00_r)
                elif growth is None and "reflectivity" in frame.fields:
                    movement.pop("reflectivity", None)
            if echo_state and "base_echo" in movement and h in release.tracking.info["selected"]:
                refined = release.tracking.predict(echo_state, h)[CORE][mask()]
                if domestic_coverage(refined) >= 0.60:
                    movement["base_echo"] = refined
                    tracking_hours.append(h)
                del refined
            if release.cloud and h <= 3:
                release.cloud.apply(movement, cloud_state, h)
            if growth is not None:
                if continental:
                    stats["echo_simulation"] = evolution.extent
                else:
                    radar_columns.coverage.setdefault(str(h), {}).update(
                        {key: round(domestic_coverage(field), 5) for key, field in growth.items()}
                    )
                movement.update(growth)
                growth = None
                stats["echo_changes"] = evolution.stats
                if h == 12:
                    evolution = None
            frame.fields.update(movement)
            del movement
            if h == 3:
                motion = cloud_state = echo_state = None
            workers.submit(h, frame, column_ground, upper)
            # The forked renderer has its own view. Do not retain the entire
            # previous issue's column and map arrays while preparing the next.
            del frame, column_ground, upper
        if continuation:
            # Reuse ordered totals and previous-hour fields across F60/F61.
            # The specialist networks have no training examples past F60.
            from .render_hours import release_specialist_memory

            conditions.blocks.clear()
            conditions.clear_na3_physics()
            na3_phys_traj = None
            conditions.initial = conditions.predicted = conditions.qpf_rate = conditions.phase = None
            del corrections, community, range_init, daily, windows, fusion, adjustments, velocity
            del terrain_companion, marine_companion
            if offshore is not None:
                del ocean_weights
            release_specialist_memory()
            for h in range(FIRST, LAST + 1):
                # Three late renderers can fill the memory budget. Avoid
                # preparing a fourth national field set while all are busy.
                if workers.tail_limit > 2:
                    workers.wait_for_slot(h)
                weather = continuation.surface(analysis, release.terrain, now, h)
                if h == OVERLAP + 5:
                    continuation.change = None
                layer = published_profiles[h]
                upper = (analysis.aloft @ layer.reshape(len(layer), -1)).reshape(-1, 8, 5)
                column_ground = columns.prepare(now + h, weather, upper) if columns else None
                frame = products.hour(h, weather, upper, precip_rate=conditions.qpf_rate)
                if adjacent is not None:
                    adjacent.attach(h, frame, column_ground)
                    frame.inflow = inflow
                risk = continuation.calibration.temperature_events(weather, h)
                frame.fields.update(prob_freeze=risk[:, 0] * 100, prob_heat=risk[:, 1] * 100)
                del risk, weather
                workers.submit(h, frame, column_ground, upper)
                del frame, column_ground, upper
    progress(stamp, "check", horizon + 1)
    writer.finish(publish=updating is None)
    if not updating:
        maps.cities.write(render, stamp)
    if columns:
        columns.finish()
    report = manifest_for(horizon)
    return report, np.stack(check), np.stack(issued), initial, np.stack(unmodified)


def expire(directory: Path, before: datetime, fmt: str) -> None:
    if not directory.is_dir():
        return
    for path in directory.glob("*.np[yz]"):
        try:
            stamp = datetime.strptime(path.stem, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
        if stamp < before:
            path.unlink(missing_ok=True)


def retain(now: int) -> None:
    """Bound operational disk use independently of the training archive."""
    stamp = instant(now).strftime("%Y%m%d%H")
    record(PRIVATE / "retention.json", **prune(PUBLIC, GRIDS, stamp))
    before = instant(now) - timedelta(days=feedback.DAYS + 3)
    expire(FEEDBACK, before, "%Y%m%d%H")
    if IS_LIVE:
        expire(LIVE / "surface", before, "%Y%m%d%H")
        expire(LIVE / "balloons", before, "%Y%m%d%H")
        expire(LIVE / "cwop", instant(now) - timedelta(days=8), "%Y%m%d%H")
        expire(SENSOR_DIR, instant(now) - timedelta(days=8), "%Y%m%d%H%M")
        expire(lightning.LIVE, instant(now) - timedelta(days=8), "%Y%m%d%H")
        expire(ground.LIVE, before, "%Y%m%d%H")


def publish(now: int, path: Path = ACTIVE, refresh: bool = True) -> Path:
    """Publish checked hours with the complete run committed after all consistency checks."""
    started = time.monotonic()
    stamp = instant(now).strftime("%Y%m%d%H")
    dest = PUBLIC / stamp
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    GRIDS.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recover(PRIVATE, PUBLIC)
        if dest.is_dir():
            LOG.info("%s already published", stamp)
            return dest
        if IS_LIVE and (now != hour(datetime.now(UTC)) or not refresh):
            raise ValueError("Live publication requires the current observation cycle")
        if shutil.disk_usage(PRIVATE).free < (32 if NATIONAL else 6) * 2**30:
            raise OSError("Insufficient disk for a new cycle")
        release = Release.load(path)
        # Each rename stays inside one mount in the isolated production service.
        # The web server cannot traverse .staging or find a runnable directory
        # there. Both trees are still disposable on interruption.
        staging, pending = PRIVATE / "staging", PUBLIC / ".staging"
        for parent in (staging, pending):
            parent.mkdir(exist_ok=True, mode=0o700)
            for prior in parent.glob("build-*"):
                if prior.is_dir() and not prior.is_symlink():
                    shutil.rmtree(prior)
        with (
            tempfile.TemporaryDirectory(dir=staging, prefix="build-") as stage_name,
            tempfile.TemporaryDirectory(dir=pending, prefix="build-") as maps_dir,
        ):
            workspace = Path(stage_name)
            maps = Path(maps_dir) / "maps"
            grid = GRIDS / stamp
            if grid.is_dir() and not dest.exists():
                # An interrupted publication can leave an undiscoverable grid.
                grid.rename(workspace / "orphan")
            progressive = IS_LIVE and NATIONAL and os.getenv("WX_PLAINS_STREAM") == "1"
            updating = Updating(PRIVATE, PUBLIC, stamp) if progressive else None
            try:
                kwargs = {"updating": updating} if updating else {}
                report, before, after, initial, core = stage(now, release, workspace, maps, refresh, **kwargs)
                if not updating:
                    if IS_LIVE and not publication_window(
                        instant(now), datetime.fromisoformat(report["started_at"]), datetime.now(UTC), national=NATIONAL
                    ):
                        raise ValueError("Cycle missed its publication window")
                    (workspace / "grids").rename(grid)
                    maps.rename(dest)
            except BaseException:
                if updating:
                    recover(PRIVATE, PUBLIC)
                raise
        feedback.remember(
            now, release.manifest["version"], before, after, FEEDBACK, initial=initial, core=core
        )
        save_json(PRIVATE / "status.json", report)
        retain(now)
    LOG.info("Published %s through F%02d in %.1fs", stamp, report.get("plains", {}).get("horizon", HORIZON), time.monotonic() - started)
    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path, default=ACTIVE)
    ap.add_argument("--hour", help="YYYYMMDDHH (preview only)")
    ap.add_argument("--cached", action="store_true", help="Use local observations (preview only)")
    args = ap.parse_args()
    init = datetime.strptime(args.hour, "%Y%m%d%H").replace(tzinfo=UTC) if args.hour else datetime.now(UTC)
    publish(hour(init), args.release, not args.cached)
