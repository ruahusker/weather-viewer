"""The numerical and public product contract for the FART model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODEL = "plains"
TITLE = "FART"
PHASE_TYPES = ("<10%", "Rain", "Snow", "Ice/mix", "Unclear")
# Level order is the same as the measured radiosonde profiles.
LEVELS = (925, 850, 700, 500, 400, 300, 250, 200)
METERS = {f"gh_{p}mb" for p in LEVELS}
SURFACE_WINDS = frozenset(("wind_speed", "wind_gusts", "max_wind"))
WINDS = {*SURFACE_WINDS, *(f"wind_{p}mb" for p in LEVELS)}
SHADED = {f"{key}_{p}mb" for p in LEVELS for key in ("temp", "rh")} | {
    "dewpoint_850mb", "vort_500mb", "omega_700mb"
}
ACCUMULATIONS = {"precip": 1, "precip_6h": 6, "precip_12h": 12, "precip_24h": 24}
SURFACE = (
    "temp_2m",
    "dewpoint_2m",
    "wet_bulb_2m",
    "apparent_temp",
    "rh_2m",
    "wind_speed",
    "wind_gusts",
    "mslp",
    "cloud_cover",
    "visibility",
    "temp_2m_p10",
    "temp_2m_p90",
    "temp_change_24h",
    "pressure_change_6h",
    "pop_1h",
    "pop_6h",
    "prob_snow",
    "thunder_1h",
    "ceiling_lt1000",
    "visibility_lt3",
    "peak_30mph",
    *ACCUMULATIONS,
    "precip_total",
    "temp_max_6h",
    "temp_min_6h",
    "temp_max_24h",
    "temp_min_24h",
    "prob_freeze",
    "prob_heat",
)
ALOFT = tuple(f"{key}_{p}mb" for p in LEVELS for key in ("temp", "wind", "gh", "rh"))
DIAGNOSTICS = ("lapse_rate_850_500", "shear_06km")
ENERGY = ("mlcape", "mlcin", "mucape", "mucin", "dcape", "cape_03km")
COLUMN = (
    "cape",
    "cin",
    *ENERGY,
    "lifted_index",
    "lcl",
    "pwat",
    "shear_01km",
    "shear_03km",
    "frzlvl",
    "srh_01km",
    "srh_03km",
)
RANGE_PRODUCTS = tuple(
    f"{field}_p{q}" for field in ("temp_2m", "dewpoint_2m", "wind_speed") for q in (10, 90)
)
RADAR_PRODUCTS = ("reflectivity", "refl_1km", "echo_tops", "vil", "hail", "precip_type")
SENSORS = ("base_echo", "cloud_ir", "observed_altimeter_change_3h", *RADAR_PRODUCTS)
ECHO = ("echo_20dbz", "echo_35dbz")
ECHO_WINDOW = ("echo_35dbz_6h", "echo_45dbz_6h")
STRENGTH = ("echo_p90", "echo_45dbz")
GUSTS = ("gust_p50", "gust_p90", "gust_ge40", "gust_ge50")
LIGHTNING = "flash_40km"
FLASH_ACTIVITY = "lightning"
FLASH_LEADS = (1, 2, 3)
FLASH_PALETTE = "plains_flash_activity"
DAILY = ("new_snow_24h", "new_snow_ge1", "new_snow_ge3", "liquid_ge05", "liquid_ge1")
WET_DAY = "pop_24h"
INTENSITY = ("prob_ice", "rain_ge010", "rain_ge050")
SNOWPACK = ("snow_depth", "snow_depth_ge1")
SNOW_6H = ("snow_6h_ge01", "snow_6h_ge05")
SNOW_TOTALS = ("snow_10to1_total", "kuchera_total")
WINTER = {
    "frozen_pct": 1,
    **{name: 1 for name in SNOW_TOTALS},
    "snow_10to1_6hr": 6,
    "snow_10to1_12hr": 12,
    "snow_10to1_24hr": 24,
    "snow10_12hr": 12,
    "kuchera_6hr": 6,
    "kuchera_12hr": 12,
    "kuchera_24hr": 24,
}
COMPOSITES = ("stp", "scp", "cti", "msi", "smi", "ship", "dcp", "citi", "cvi", "llmt", "ascent", "hp_risk")
HOURLY_COMPARISONS = ("max_temp_1h", "min_temp_1h", "max_wind", "omega_700mb", "ascent", "citi")
COMPARISONS = (
    "wind_chill", "heat_index", "dewpoint_depression_2m",
    "max_temp_1h", "min_temp_1h", "max_wind",
    "dewpoint_850mb", "vort_500mb", "omega_700mb", "pbl_height",
    *COMPOSITES,
)
EXTENDED_FIELDS = frozenset(
    (*SURFACE, *ALOFT, *DIAGNOSTICS, *COLUMN, *COMPARISONS, *WINTER, "efhl")
)
EVOLVING_RADAR = frozenset(("base_echo", "reflectivity", "refl_1km", "precip_type"))

# The same parameter names appear in other viewers with linear 0–100 scales.
# Use the regional palette only when rendering or reading this model.
REGIONAL_PROBABILITIES = frozenset(
    (
        "pop_1h",
        "pop_6h",
        "prob_snow",
        "thunder_1h",
        "ceiling_lt1000",
        "visibility_lt3",
        "peak_30mph",
        "prob_freeze",
        "prob_heat",
    )
)
PARAMETERS = (
    "precip_phase",
    *WINTER,
    "ceil",
    "efhl",
    "weasd",
    *COMPARISONS,
    *SURFACE,
    *ALOFT,
    *DIAGNOSTICS,
    *COLUMN,
    *SENSORS,
    *ECHO,
    *STRENGTH,
    *GUSTS,
    LIGHTNING,
    FLASH_ACTIVITY,
    *DAILY,
    WET_DAY,
    *INTENSITY,
    *SNOWPACK,
    *SNOW_6H,
    *ECHO_WINDOW,
    *RANGE_PRODUCTS[2:],
)
LABELS = {
    "ceil": "Median ceiling · 12,000 ft or clear at the top (ft AGL)",
    "efhl": "Effective storm-relative helicity (m²/s²)",
    "frozen_pct": "1 h snow share · wet-bulb estimate (%)",
    "snow10_12hr": "12 h all-snow scenario · 10:1 (in)",
    "kuchera_total": "Estimated snowfall since initialization · Kuchera (in)",
    "snow_10to1_total": "Estimated snowfall since initialization · 10:1 (in)",
    **{f"snow_10to1_{h}hr": f"{h} h estimated new snow · 10:1 (in)" for h in (6, 12, 24)},
    **{f"kuchera_{h}hr": f"{h} h estimated new snow · Kuchera (in)" for h in (6, 12, 24)},
    "max_temp_1h": "Higher temperature at the two hourly endpoints (°F)",
    "min_temp_1h": "Lower temperature at the two hourly endpoints (°F)",
    "max_wind": "Higher 10 m wind at the two hourly endpoints (mph)",
    "pbl_height": "Boundary layer height · bulk Richardson estimate (ft AGL)",
    "vort_500mb": "500 mb absolute vorticity (10⁻⁵ s⁻¹)",
    "omega_700mb": "700 mb vertical motion · continuity estimate (Pa/s)",
    "dewpoint_850mb": "850 mb dew point (°F)",
    "dewpoint_depression_2m": "2 m dew point depression (°F)",
    "heat_index": "Heat index where applicable (°F)",
    "wind_chill": "Wind chill where applicable (°F)",
    "observed_altimeter_change_3h": "Observed 3 h altimeter change (hPa)",
    "precip_phase": "Precipitation type at report time",
    "wet_bulb_2m": "2 m wet-bulb temperature (°F)",
    "apparent_temp": "Feels-like temperature (°F)",
    "wind_gusts": "Report-time wind or gust (mph)",
    "gust_p50": "1 h maximum gust · P50 (mph)",
    "gust_p90": "1 h maximum gust · P90 (mph)",
    "gust_ge40": "Chance of a gust ≥40 mph within 1 h (%)",
    "gust_ge50": "Chance of a gust ≥50 mph within 1 h (%)",
    "cloud_cover": "Station sky cover (%)",
    "visibility": "Visibility up to 10 mi",
    "pop_1h": "Chance of at least 0.01 in in one hour (%)",
    "pop_6h": "Chance of a measurable hour in 6 h (%)",
    WET_DAY: "Chance of at least 0.01 in of precipitation in 24 h (%)",
    "prob_snow": "Chance of reported snow (%)",
    "thunder_1h": "Chance of reported thunder (%)",
    "ceiling_lt1000": "Chance of ceiling below 1,000 ft (%)",
    "visibility_lt3": "Chance of visibility below 3 mi (%)",
    "precip": "Expected 1 h precipitation (in)",
    "precip_6h": "Expected 6 h precipitation (in)",
    "precip_12h": "Expected 12 h precipitation (in)",
    "precip_24h": "Expected 24 h precipitation (in)",
    "temp_2m_p10": "Lower temperature estimate · P10 (°F)",
    "temp_2m_p90": "Upper temperature estimate · P90 (°F)",
    "dewpoint_2m_p10": "Lower dew point estimate · P10 (°F)",
    "dewpoint_2m_p90": "Upper dew point estimate · P90 (°F)",
    "wind_speed_p10": "Lower wind speed estimate · P10 (mph)",
    "wind_speed_p90": "Upper wind speed estimate · P90 (mph)",
    "peak_30mph": "Chance of reported wind ≥30 mph (%)",
    "prob_freeze": "Chance of 32°F or colder (%)",
    "prob_heat": "Chance of 90°F or hotter (%)",
    "temp_max_24h": "24 h maximum hourly temperature (°F)",
    "temp_min_24h": "24 h minimum hourly temperature (°F)",
    "precip_total": "Expected precipitation since initialization (in)",
    "base_echo": "Base reflectivity (dBZ)",
    "reflectivity": "Composite reflectivity (dBZ)",
    "refl_1km": "Reflectivity at 1 km AGL (dBZ)",
    "echo_tops": "18 dBZ echo tops · radar motion (ft AGL)",
    "vil": "Vertically integrated liquid · radar motion (kg/m²)",
    "hail": "Radar hail estimate · MESH (in)",
    "precip_type": "Radar echoes by likely precipitation type (dBZ)",
    "cloud_ir": "Infrared brightness · motion forecast (°C)",
    "echo_20dbz": "Chance of ≥20 dBZ within 20 km (%)",
    "echo_35dbz": "Chance of ≥35 dBZ within 20 km (%)",
    "echo_45dbz": "Chance of ≥45 dBZ within 20 km (%)",
    "echo_35dbz_6h": "6 h chance of ≥35 dBZ within 20 km (%)",
    "echo_45dbz_6h": "6 h chance of ≥45 dBZ within 20 km (%)",
    "echo_p90": "High-end base reflectivity within 20 km · P90 (dBZ)",
    LIGHTNING: "Chance of lightning within 40 km in 10 min (%)",
    FLASH_ACTIVITY: "Lightning activity · 40 km, 10 min (index)",
    "new_snow_24h": "Expected new snowfall over 24 h (in)",
    "new_snow_ge1": "Chance of ≥1 in of new snow in 24 h (%)",
    "new_snow_ge3": "Chance of ≥3 in of new snow in 24 h (%)",
    "liquid_ge05": "Chance of ≥0.50 in of precipitation in 24 h (%)",
    "liquid_ge1": "Chance of ≥1 in of precipitation in 24 h (%)",
    "prob_ice": "Chance of reported freezing rain, freezing drizzle or sleet (%)",
    "rain_ge010": "Chance of ≥0.10 in of precipitation in 1 h (%)",
    "rain_ge050": "Chance of ≥0.50 in of precipitation in 1 h (%)",
    "snow_depth": "Expected snow depth on the ground (in)",
    "weasd": "Estimated snow water on the ground (in)",
    "snow_depth_ge1": "Chance of snow depth ≥1 in (%)",
    "snow_6h_ge01": "Chance of ≥0.1 in of new snow in 6 h (%)",
    "snow_6h_ge05": "Chance of ≥0.5 in of new snow in 6 h (%)",
    "pwat": "Precipitable water to 200 mb (in)",
    "cape": "Surface-based CAPE through 200 mb (J/kg)",
    "cin": "Surface-based CIN (J/kg)",
    "mlcape": "100 mb mixed-layer CAPE through 200 mb (J/kg)",
    "mlcin": "100 mb mixed-layer CIN (J/kg)",
    "mucape": "Most-unstable CAPE through 200 mb (J/kg)",
    "mucin": "Most-unstable CIN (J/kg)",
    "dcape": "Downdraft CAPE (J/kg)",
    "cape_03km": "0–3 km surface-based CAPE (J/kg)",
    "shear_03km": "0–3 km bulk shear (kt)",
    "frzlvl": "Lowest freezing level (ft AGL)",
    "srh_01km": "0–1 km storm-relative helicity (m²/s²)",
    "srh_03km": "0–3 km storm-relative helicity (m²/s²)",
}


def register_scales(scales: dict) -> None:
    """Reuse the WX Viewer visual scales. No weather arrays enter here."""
    scales[FLASH_PALETTE] = {
        "cmap": "discrete",
        "vmin": 0,
        "vmax": 6,
        "unit": "index",
        "label": LABELS[FLASH_ACTIVITY],
        "bounds": [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6],
        "colors": [
            "#182635", "#244963", "#316f96", "#369fc9", "#3bcba8", "#92dc78",
            "#f2e264", "#f7ac42", "#f56644", "#d53871", "#b389ec",
        ],
        "tick_vals": [0, 0.1, 0.5, 1, 2, 3, 4, 6],
    }
    for name in (*SNOW_TOTALS, "snow_10to1_24hr"):
        scales[name] = dict(scales["kuchera_24hr"], label=LABELS[name])
    scales["precip_phase"] = {
        "cmap": "discrete",
        "vmin": -0.5,
        "vmax": 4.5,
        "unit": "",
        "label": LABELS["precip_phase"],
        "bounds": [i - 0.5 for i in range(6)],
        "colors": ["#1a283b", "#3cc885", "#50adff", "#f2579d", "#bb9efb"],
        "tick_vals": list(range(5)),
        "tick_labels": list(PHASE_TYPES),
        "categories": [
            {"name": name, "start": i - 0.5, "end": i + 0.5} for i, name in enumerate(PHASE_TYPES)
        ],
    }
    scales["observed_altimeter_change_3h"] = dict(
        scales["pressure_change_6h"],
        label=LABELS["observed_altimeter_change_3h"],
        unit="hPa",
        vmin=-6,
        vmax=6,
    )
    scales["dcape"] = {
        "cmap": "discrete",
        "vmin": 0,
        "vmax": 2200,
        "unit": "J/kg",
        "label": LABELS["dcape"],
        "bounds": [0, 100, 250, 400, 600, 800, 1000, 1200, 1500, 1800, 2200],
        "colors": [
            "#202937",
            "#2b465c",
            "#316685",
            "#3b98aa",
            "#6ac6b9",
            "#d8dc90",
            "#fdba61",
            "#f78346",
            "#d94648",
            "#9e3660",
        ],
        "tick_vals": [0, 250, 600, 1000, 1500, 2200],
    }
    for pressure in (400, 300, 250, 200):
        scales.setdefault(
            f"rh_{pressure}mb",
            dict(scales["rh_500mb"], label=f"{pressure}mb RH (%)", style_param="rh_500mb"),
        )
    scales.setdefault(
        "wind_400mb",
        dict(scales["wind_300mb"], label="400mb Wind (kt)", style_param="wind_300mb"),
    )
    scales.setdefault(
        "temp_400mb",
        dict(scales["temp_300mb"], label="400mb Temperature (°F)", vmin=-60, vmax=25),
    )
    scales.setdefault("gh_400mb", dict(scales["gh_500mb"], label="400mb Heights (m)", vmin=6800, vmax=7840))
    for name, original in (
        ("wet_bulb_2m", "temp_2m"),
        ("dewpoint_2m_p10", "dewpoint_2m"),
        ("dewpoint_2m_p90", "dewpoint_2m"),
        ("wind_speed_p10", "wind_speed"),
        ("wind_speed_p90", "wind_speed"),
        ("gust_p50", "wind_gusts"),
        ("gust_p90", "wind_gusts"),
        ("precip_total", "precip"),
        ("peak_30mph", "precip_probability"),
        ("prob_freeze", "precip_probability"),
        ("prob_heat", "precip_probability"),
        ("temp_max_24h", "temp_max_6h"),
        ("temp_min_24h", "temp_min_6h"),
        ("shear_03km", "shear_06km"),
        ("base_echo", "reflectivity"),
        ("echo_p90", "reflectivity"),
        ("cloud_ir", "goes_ir_13"),
    ):
        scales[name] = dict(scales[original], label=LABELS[name], style_param=original)
    scales["new_snow_24h"] = {
        "cmap": "discrete",
        "vmin": 0,
        "vmax": 20,
        "unit": "in",
        "label": LABELS["new_snow_24h"],
        "bounds": [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 10, 15, 20],
        "colors": [
            "#1b2736",
            "#264463",
            "#396d93",
            "#5599bf",
            "#77c8e2",
            "#b6eaf5",
            "#f3fcff",
            "#cec1ff",
            "#ab86f0",
            "#8951ce",
            "#cf4fba",
            "#fa719a",
            "#ffba85",
        ],
        "tick_vals": [0, 0.5, 1, 3, 6, 10, 20],
    }
    for name in (
        *ECHO,
        *ECHO_WINDOW,
        STRENGTH[1],
        *GUSTS[2:],
        LIGHTNING,
        *DAILY[1:],
        WET_DAY,
        *INTENSITY,
        *SNOWPACK[1:],
        *SNOW_6H,
    ):
        # Long-lead thunderstorm probabilities are often only a few percent.
        scales[name] = {
            "cmap": "discrete",
            "vmin": 0,
            "vmax": 100,
            "unit": "%",
            "label": LABELS[name],
            "bounds": [0, 1, 2, 5, 10, 20, 35, 50, 65, 80, 100],
            "colors": [
                "#182635",
                "#244963",
                "#316f96",
                "#369fc9",
                "#3bcba8",
                "#92dc78",
                "#f2e264",
                "#f7ac42",
                "#f56644",
                "#d53871",
            ],
            "tick_vals": [0, 2, 10, 35, 65, 100],
        }


def palette(name: str) -> str:
    """Select the same discrete percent bands as the native echo probabilities."""
    if name == FLASH_ACTIVITY:
        return FLASH_PALETTE
    return ECHO[0] if name in REGIONAL_PROBABILITIES else name


def last_hour(name: str, horizon: int, *, evolving: bool = False) -> int:
    """Limit specialist products to the leads covered by their own training."""
    if name == "observed_altimeter_change_3h":
        return 0
    if name in EVOLVING_RADAR and evolving:
        return 12
    if name in SENSORS or name == FLASH_ACTIVITY:
        return 3
    return horizon if name in EXTENDED_FIELDS else min(horizon, 60)


def first_hour(name: str) -> int:
    if name in WINTER:
        return WINTER[name]
    if name in HOURLY_COMPARISONS or name == "ceil":
        return 1
    if name in ACCUMULATIONS:
        return ACCUMULATIONS[name]
    if name in ("pressure_change_6h", "pop_6h", "temp_max_6h", "temp_min_6h", *SNOW_6H, *ECHO_WINDOW):
        return 6
    if name in ("temp_change_24h", "temp_max_24h", "temp_min_24h", *DAILY, WET_DAY):
        return 24
    if name in (
        "precip_phase",
        "pop_1h",
        "prob_snow",
        "thunder_1h",
        "ceiling_lt1000",
        "visibility_lt3",
        "peak_30mph",
        "prob_freeze",
        "prob_heat",
        *RANGE_PRODUCTS,
        "precip_total",
        *ECHO,
        *STRENGTH,
        *GUSTS,
        *INTENSITY,
        LIGHTNING,
        FLASH_ACTIVITY,
    ):
        return 1
    return 0


def rh(temp_c: np.ndarray, dew_c: np.ndarray) -> np.ndarray:
    """Relative humidity over liquid water from our own forecast T and Td."""
    return (100 * np.exp(17.625 * (dew_c / (243.04 + dew_c) - temp_c / (243.04 + temp_c)))).clip(0, 100)


def temperatures(fields: np.ndarray, elevation: np.ndarray) -> dict[str, np.ndarray]:
    """The live maps and verification use exactly the same thermal indices."""
    from .columns import station_pressure
    from .thermo import apparent, wet_bulb

    t, d = ((fields[..., i] - 32) / 1.8 for i in (0, 1))
    humidity = rh(t, d)
    pressure = station_pressure(t, d, fields[..., 6] + 1000, elevation)
    return {
        "rh_2m": humidity,
        "wet_bulb_2m": np.clip(32 + 1.8 * wet_bulb(t, d, pressure), fields[..., 1], fields[..., 0]),
        "apparent_temp": apparent(fields[..., 0], humidity, fields[..., 4]),
    }


def union_probability(raw: np.ndarray, hours: np.ndarray, axis: int = 0) -> np.ndarray:
    """Bounds on the chance of one or more wet hours, irrespective of dependence."""
    return np.clip(raw, hours.max(axis), np.minimum(1.0, hours.sum(axis)))


def direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Meteorological direction from Earth-relative components, undefined in calm air."""
    return np.where(np.hypot(u, v) >= 1.0, (270 - np.degrees(np.arctan2(v, u))) % 360, np.nan)


@dataclass
class Hour:
    fields: dict[str, np.ndarray]
    directions: dict[str, np.ndarray]
    phase: np.ndarray | None = None
    comparisons: bool = False
    previous_pressure: np.ndarray | None = None
    previous_wet_bulb: np.ndarray | None = None
    inflow: bool = False


class Derive:
    """Compute temporal windows sequentially so they can never include future leads."""

    def __init__(self, elevation: np.ndarray) -> None:
        self.elev = elevation
        self.next_hour = 0
        self.temperature: list[np.ndarray] = []
        self.pressure: list[np.ndarray] = []
        self.prob: list[np.ndarray] = []
        self.total = [np.zeros_like(elevation, dtype=np.float32)]

    def surface(self, h: int, s: np.ndarray, *, precip_rate: np.ndarray | None = None) -> Hour:
        if h != self.next_hour:
            raise ValueError("Product hours must be contiguous and start with analysis")
        (
            temp,
            dew,
            u,
            v,
            speed,
            peak,
            p,
            sky,
            vis,
            sigma,
            pop,
            intensity,
            snow,
            thunder,
            low,
            fog,
            wind,
            six,
        ) = s.T
        f = {
            "temp_2m": temp,
            "dewpoint_2m": dew,
            **temperatures(s, self.elev),
            "wind_speed": speed,
            "wind_gusts": peak,
            "mslp": p + 1000,
            "cloud_cover": sky,
            "visibility": vis,
        }
        dirs = direction(u, v)
        if h:
            self.prob.append(pop.copy())
            rate = pop * intensity if precip_rate is None else np.clip(precip_rate, 0.0, 8.0)
            self.total.append(self.total[-1] + rate)
            f.update(
                pop_1h=100 * pop,
                prob_snow=100 * snow,
                thunder_1h=100 * thunder,
                peak_30mph=100 * wind,
                ceiling_lt1000=100 * low,
                visibility_lt3=100 * fog,
                temp_2m_p10=temp - 1.2815515655 * sigma,
                temp_2m_p90=temp + 1.2815515655 * sigma,
                precip_total=self.total[-1],
            )
            for name, width in ACCUMULATIONS.items():
                if h >= width:
                    f[name] = self.total[-1] - self.total[-width - 1]
        if h >= 6:
            # Bounds for a union of hourly events, without assuming independence.
            probs = np.stack(self.prob[-6:])
            f["pop_6h"] = 100 * union_probability(six, probs)
            f["pressure_change_6h"] = p - self.pressure[-6]
        if h >= 24:
            f["temp_change_24h"] = temp - self.temperature[-24]
        for width in (6, 24):
            if h >= width:
                window = np.stack([*self.temperature[-width + 1 :], temp])
                f[f"temp_max_{width}h"] = window.max(0)
                f[f"temp_min_{width}h"] = window.min(0)
        self.pressure.append(p.copy())
        self.temperature.append(temp.copy())
        self.next_hour += 1
        del self.pressure[:-6]
        del self.temperature[:-24]
        del self.prob[:-6]
        del self.total[: -max(ACCUMULATIONS.values())]
        return Hour(f, {"wind_speed": dirs, "wind_gusts": dirs})

    def hour(
        self, h: int, surface: np.ndarray, upper: np.ndarray, *, precip_rate: np.ndarray | None = None
    ) -> Hour:
        out = self.surface(h, surface, precip_rate=precip_rate)
        aloft = dict(zip(LEVELS, upper.transpose(1, 2, 0)))
        for p in LEVELS:
            t, td, u, v, height = aloft[p]
            ok = height > self.elev
            wind = f"wind_{p}mb"
            out.fields[wind] = np.where(ok, np.hypot(u, v), np.nan)
            out.directions[wind] = np.where(ok, direction(u, v), np.nan)
            out.fields[f"temp_{p}mb"] = np.where(ok, t * 1.8 + 32, np.nan)
            out.fields[f"gh_{p}mb"] = np.where(ok, height, np.nan)
            out.fields[f"rh_{p}mb"] = np.where(ok, rh(t, np.minimum(td, t)), np.nan)

        lower, higher = aloft[850], aloft[500]
        depth = higher[4] - lower[4]
        out.fields["lapse_rate_850_500"] = np.where(
            (lower[4] > self.elev) & (depth > 2000),
            1000 * (lower[0] - higher[0]) / depth.clip(2000),
            np.nan,
        )
        # Interpolate to six km above local terrain, not six km above sea level.
        top = self.elev + 6000.0
        wind6 = np.full((2, len(top)), np.nan, np.float32)
        for p, q in ((700, 500), (500, 400), (400, 300), (300, 250)):
            a, b = aloft[p], aloft[q]
            good = (top >= a[4]) & (top <= b[4]) & (b[4] - a[4] > 100)
            fraction = np.clip((top - a[4]) / np.maximum(100, b[4] - a[4]), 0.0, 1.0)
            wind6[:, good] = (a[2:4] + (b[2:4] - a[2:4]) * fraction)[:, good]
        du, dv = wind6 - surface[:, 2:4].T / 1.150779448
        out.fields["shear_06km"] = np.hypot(du, dv)
        return out
