"""Shared weather index formulas on arrays with the viewer's display units.

Inputs belong to one forecast frame. This module has no I/O, model selection
or forecast-file dependencies.
"""

from __future__ import annotations

import numpy as np


def wind_chill(temp: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """NWS wind chill in °F, defined at or below 50°F and above 3 mph."""
    factor = np.maximum(speed, 0) ** 0.16
    chill = 35.74 + 0.6215 * temp + (0.4275 * temp - 35.75) * factor
    return np.where((temp <= 50) & (speed > 3), chill, np.nan)


def heat_index(temp: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """WPC Rothfusz regression with the NWS screening step and both adjustments."""
    # https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml
    simple = 0.5 * (temp + 61 + (temp - 68) * 1.2 + rh * 0.094)
    active = ((simple + temp) * 0.5 >= 80) & (rh >= 0) & (rh <= 100)
    result = np.full_like(temp, np.nan, dtype=np.float32)
    t, r = temp[active], rh[active]
    index = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * r
        - 0.22475541 * t * r
        - 0.00683783 * t * t
        - 0.05481717 * r * r
        + 0.00122874 * t * t * r
        + 0.00085282 * t * r * r
        - 0.00000199 * t * t * r * r
    )
    dry = (r < 13) & (t >= 80) & (t <= 112)
    index[dry] -= (13 - r[dry]) / 4 * np.sqrt((17 - np.abs(t[dry] - 95)) / 17)
    humid = (r > 85) & (t >= 80) & (t <= 87)
    index[humid] += (r[humid] - 85) / 10 * (87 - t[humid]) / 5
    result[active] = index
    return result


def compute_composites(result: dict, requested: set[str]) -> None:
    """Compute composite severe weather indices from processed fields."""
    # Some diagnostics (ascent, LLMT, visibility) have no parcel inputs.
    ref = next((field for field in result.values() if "data" in field), None)
    if ref is None:
        return

    if "stp" in requested:
        cape_key = next((k for k in ("cape", "mlcape", "mucape") if k in result), None)
        cin_key = next((k for k in ("cin", "mlcin", "mucin") if k in result), None)
        if (
            cape_key
            and cin_key
            and all(k in result for k in ("srh_01km", "shear_06km"))
        ):
            cape = result[cape_key]["data"]
            cin = result[cin_key]["data"]
            srh = result["srh_01km"]["data"]
            shear = result["shear_06km"]["data"]
            cape_term = cape / 1500.0
            srh_term = srh / 150.0
            shear_term = shear / 40.0
            cin_term = np.clip((200.0 + cin) / 150.0, 0.0, 1.0)
            stp = np.maximum(cape_term * srh_term * shear_term * cin_term, 0.0)
            result["stp"] = {
                "data": stp,
                "lat": ref["lat"],
                "lon": ref["lon"],
                "valid_time": ref["valid_time"],
            }

    if "scp" in requested:
        cape_key = next((k for k in ("cape", "mlcape", "mucape") if k in result), None)
        if cape_key and all(k in result for k in ("srh_03km", "shear_06km")):
            cape = result[cape_key]["data"]
            srh = result["srh_03km"]["data"]
            shear = result["shear_06km"]["data"]
            scp = np.maximum((cape / 1000.0) * (srh / 50.0) * (shear / 40.0), 0.0)
            result["scp"] = {
                "data": scp,
                "lat": ref["lat"],
                "lon": ref["lon"],
                "valid_time": ref["valid_time"],
            }

    # Chase Target Index (CTI)
    # Identifies tornado/supercell environments where instability, shear,
    # low-level rotation, low cloud bases, and weak cap converge.
    # Units at this point: CAPE J/kg, CIN J/kg, SRH m²/s², shear kt, LCL ft
    if "cti" in requested:
        cape_key = "mlcape" if "mlcape" in result else "cape"
        cin_key = "mlcin" if "mlcin" in result else "cin"
        reqs = (cape_key, cin_key, "srh_01km", "shear_06km", "lcl")
        if all(k in result for k in reqs):
            cape = result[cape_key]["data"]
            cin = result[cin_key]["data"]
            srh = result["srh_01km"]["data"]
            shear = result["shear_06km"]["data"]  # knots
            lcl = result["lcl"]["data"]  # feet
            cape_term = cape / 2000.0
            srh_term = srh / 200.0
            shear_term = shear / 25.0
            lcl_term = np.clip(1.0 - lcl / 6500.0, 0.0, 1.0)  # 6500 ft
            cin_term = np.clip((200.0 + cin) / 150.0, 0.0, 1.0)
            cti = np.maximum(
                cape_term * srh_term * shear_term * lcl_term * cin_term,
                0.0,
            )
            result["cti"] = {
                "data": cti,
                "lat": ref["lat"],
                "lon": ref["lon"],
                "valid_time": ref["valid_time"],
            }

    # Mesocyclone Strength Index (MSI)
    # Targets persistent rotating supercells using MUCAPE (elevated storms),
    # 0-3km SRH (deeper rotation), and 0-3km CAPE (low-level buoyancy).
    if "msi" in requested and all(
        k in result for k in ("mucape", "mucin", "srh_03km", "shear_06km", "cape_03km")
    ):
        mucape = result["mucape"]["data"]
        mucin = result["mucin"]["data"]
        srh3 = result["srh_03km"]["data"]
        shear = result["shear_06km"]["data"]  # knots
        cape3 = result["cape_03km"]["data"]
        cape_term = mucape / 1500.0
        srh_term = srh3 / 250.0
        shear_term = shear / 35.0
        cape3_term = cape3 / 150.0
        cin_gate = np.clip((150.0 + mucin) / 100.0, 0.0, 1.0)
        msi = np.maximum(
            cape_term * srh_term * shear_term * cape3_term * cin_gate,
            0.0,
        )
        result["msi"] = {
            "data": msi,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Storm Mode Index (SMI)
    # Discriminates discrete supercells (high) vs linear/QLCS (low).
    # Based on 0-1km/0-6km shear ratio (Dial et al. 2010).
    if "smi" in requested and all(
        k in result for k in ("mlcape", "shear_01km", "shear_06km", "lcl")
    ):
        mlcape = result["mlcape"]["data"]
        s1 = result["shear_01km"]["data"]  # knots
        s6 = result["shear_06km"]["data"]  # knots
        lcl = result["lcl"]["data"]  # feet
        shear_ratio = s1 / np.maximum(s6, 1.0)
        discrete = np.clip((s6 - 25.0) / 30.0, 0.0, 1.0)
        linear_pen = np.clip(shear_ratio / 0.5, 0.0, 1.0)
        cape_term = np.clip(mlcape / 1500.0, 0.0, 1.5)
        lcl_bonus = np.clip(1.0 - lcl / 16400.0, 0.0, 1.0)  # 5000m
        smi = cape_term * discrete * (1.0 - 0.7 * linear_pen) * lcl_bonus
        result["smi"] = {
            "data": smi,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Significant Hail Parameter (SHiP)
    # Combines lapse rate, freezing level sweet spot, MUCAPE, and shear.
    if "ship" in requested and all(
        k in result
        for k in ("mucape", "temp_700mb", "temp_500mb", "frzlvl", "shear_06km")
    ):
        mucape = result["mucape"]["data"]
        t700 = result["temp_700mb"]["data"]  # °F
        t500 = result["temp_500mb"]["data"]  # °F
        frzl = result["frzlvl"]["data"]  # feet
        shear = result["shear_06km"]["data"]  # knots
        # Lapse rate (°F delta → °C/km approx)
        lapse_f = t700 - t500
        lapse_c = lapse_f * 5.0 / 9.0
        lapse_term = np.clip((lapse_c - 5.5) / 2.5, 0.0, 1.5)
        # Freezing level sweet spot: 10000-14000 ft optimal for hail
        frzl_term = np.where(
            frzl < 7000,
            0.3,
            np.where(
                frzl < 10000,
                0.7,
                np.where(frzl < 14000, 1.0, np.where(frzl < 16000, 0.6, 0.3)),
            ),
        )
        mucape_term = np.clip(mucape / 2000.0, 0.0, 2.0)
        shear_term = np.clip(shear / 30.0, 0.0, 1.5)
        ship = mucape_term * lapse_term * frzl_term * shear_term
        result["ship"] = {
            "data": ship,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Derecho Composite Parameter (DCP)
    # Identifies damaging wind / bow echo environments.
    # Uses surface-700mb temp difference as downdraft potential proxy.
    if "dcp" in requested and all(
        k in result
        for k in ("mucape", "temp_700mb", "temp_2m", "shear_06km", "wind_gusts")
    ):
        mucape = result["mucape"]["data"]
        t700 = result["temp_700mb"]["data"]  # °F
        t2m = result["temp_2m"]["data"]  # °F
        shear = result["shear_06km"]["data"]  # knots
        gusts = result["wind_gusts"]["data"]  # mph
        downdraft = np.clip((t2m - t700) / 80.0, 0.0, 1.5)
        mucape_term = np.clip(mucape / 2000.0, 0.0, 2.0)
        shear_term = np.clip(shear / 30.0, 0.0, 1.5)
        gust_term = np.clip(gusts / 40.0, 0.0, 1.5)
        dcp = np.maximum(
            mucape_term * downdraft * shear_term * (0.5 + 0.5 * gust_term),
            0.0,
        )
        result["dcp"] = {
            "data": dcp,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Convective Initiation Timing Index (CITI)
    # Shows where cap is weakening and storms are likely to fire.
    if "citi" in requested:
        cin_key = "mlcin" if "mlcin" in result else "cin"
        if all(
            k in result
            for k in ("mlcape", cin_key, "pbl_height", "cloud_cover", "omega_700mb")
        ):
            mlcape = result["mlcape"]["data"]
            cin = result[cin_key]["data"]
            pbl = result["pbl_height"]["data"]  # feet
            cc = result["cloud_cover"]["data"]  # %
            omega = result["omega_700mb"]["data"]  # Pa/s (negative = ascent)
            cap_weakness = np.clip(1.0 - np.abs(cin) / 100.0, 0.0, 1.0)
            pbl_forcing = np.clip((pbl - 6500.0) / 13000.0, 0.0, 1.0)
            instab = np.clip(mlcape / 1000.0, 0.0, 2.0)
            cloud_factor = np.clip(1.0 - cc / 80.0, 0.2, 1.0)
            ascent_factor = np.clip((-omega - 2.0) / 10.0, 0.0, 1.0)
            citi = (
                instab
                * cap_weakness
                * (0.45 + 0.4 * pbl_forcing + 0.35 * ascent_factor)
                * cloud_factor
            )
            result["citi"] = {
                "data": citi,
                "lat": ref["lat"],
                "lon": ref["lon"],
                "valid_time": ref["valid_time"],
            }

    # Chase Visibility Index (CVI)
    # Assesses whether a chaser can visually see and safely chase storms.
    if "cvi" in requested and all(
        k in result for k in ("visibility", "cloud_cover", "pbl_height")
    ):
        vis = result["visibility"]["data"]  # miles
        cc = result["cloud_cover"]["data"]  # %
        pbl = result["pbl_height"]["data"]  # feet
        vis_term = np.clip(vis / 5.0, 0.0, 1.0)
        cloud_term = np.clip(1.0 - cc / 90.0, 0.0, 1.0)
        pbl_term = np.clip(pbl / 13000.0, 0.3, 1.0)
        cvi = vis_term * (0.6 * cloud_term + 0.4 * pbl_term)
        result["cvi"] = {
            "data": cvi,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Low-Level Moisture Transport (LLMT)
    if "llmt" in requested and all(
        k in result for k in ("dewpoint_850mb", "wind_850mb", "rh_850mb")
    ):
        td850 = result["dewpoint_850mb"]["data"]  # °F
        wind850 = result["wind_850mb"]["data"]  # kt
        rh850 = result["rh_850mb"]["data"]  # %
        moisture_term = np.clip((td850 - 45.0) / 20.0, 0.0, 1.5)
        flow_term = np.clip((wind850 - 10.0) / 35.0, 0.0, 1.5)
        sat_term = np.clip((rh850 - 55.0) / 35.0, 0.0, 1.2)
        llmt = moisture_term * (0.65 * flow_term + 0.35 * sat_term)
        result["llmt"] = {
            "data": llmt,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Forcing for Ascent
    if "ascent" in requested and "omega_700mb" in result:
        omega = result["omega_700mb"]["data"]  # Pa/s (negative = ascent)
        ascent_term = np.clip((-omega - 1.0) / 10.0, 0.0, 2.0)
        support = np.full_like(ascent_term, 0.75, dtype=np.float32)
        if "wind_250mb" in result:
            jet250 = result["wind_250mb"]["data"]  # kt
            jet_term = np.clip((jet250 - 50.0) / 80.0, 0.0, 1.5)
            support += 0.45 * jet_term.astype(np.float32)
        ascent = ascent_term * support
        result["ascent"] = {
            "data": ascent,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }

    # Storm Obscuration / HP Risk
    if "hp_risk" in requested and all(
        k in result
        for k in ("visibility", "cloud_cover", "pbl_height", "rh_700mb", "rh_850mb")
    ):
        vis = result["visibility"]["data"]  # miles
        cc = result["cloud_cover"]["data"]  # %
        pbl = result["pbl_height"]["data"]  # feet
        rh700 = result["rh_700mb"]["data"]  # %
        rh850 = result["rh_850mb"]["data"]  # %
        low_vis = np.clip((5.0 - vis) / 4.0, 0.0, 1.5)
        cloud_term = np.clip((cc - 35.0) / 55.0, 0.0, 1.4)
        moisture_term = 0.55 * np.clip(
            (rh700 - 60.0) / 35.0, 0.0, 1.3
        ) + 0.45 * np.clip((rh850 - 65.0) / 30.0, 0.0, 1.3)
        poor_mix = np.clip((4500.0 - pbl) / 3500.0, 0.0, 1.2)
        hp_risk = (
            0.35 * low_vis + 0.3 * cloud_term + 0.25 * moisture_term + 0.1 * poor_mix
        ) * 1.6
        result["hp_risk"] = {
            "data": hp_risk,
            "lat": ref["lat"],
            "lon": ref["lon"],
            "valid_time": ref["valid_time"],
        }


def snow_ratio(maximum_k: np.ndarray) -> np.ndarray:
    """NWS Kuchera SLR. Warm enough profiles cannot yield negative snowfall."""
    delta = 271.16 - maximum_k
    return np.maximum(0.0, 12.0 + np.where(delta < 0, 2.0 * delta, delta))
