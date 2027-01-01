"""Gate the 24-hour chance on its original FART predictors and two gauge checks."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import wet_day
from .companions import digest

BASE = "3337194ed3b0501c5163734d33525f615b1de90c05abffa7cbc0e190d6b1fc71"
METHOD = "80c94faa984b54d046d4eaa4d19dcb80c3ff7b4e47ea77b24cf800cb8cb907b1"
LAST_VALID = 499237
INPUTS = {
    "fart-core12-v1": "08b0b9116155e4ccd74cc857b981e3e8fda42dd66f0702ce4c97fb11125ef68d",
    "fart-qpf-fast-v1": "197ac931901809ac8b82d8cf0696bf6813059c711f07d4c0be7e74e718575118",
    "fart-response-fast-v1": "c270e078d5c9efe264dd1aa83807e37e0f05866e5f79d20b9f93418d6b77dcab",
    "fart-terrain-v2b": "e795051edd3eb3deb7772c3bb6fb111c0b958ae78cdf0e2a9dfce25122622a7c",
}
APPROVED_CORE_SUPERSETS = {
    "fart-core15-v1": "9a964ce5b0aa29dd16db38da9e2969d3a8e8cd7377a20f39feb9e76660952d1a",
    "fart-core18-v1": "911d60185c247e34c0ad792c48e0aa509be4388d7fcaee20591cefec9053c44f",
    "fart-core21-v1": "aae1f250e6a89f1b79827e4cb74fb7d17cc60a89e5d7df3b51c675f8f5169177",
    "fart-core24-v1": "8c4d0d217e50a04650e58f0cc12622cd2c6c1e9593e0075c4fe906853732bd36",
}
APPROVED_QPF_SUPERSETS = {
    "fart-qpf-na3-v2": "a021f3da676313cd89f968021cf148b5b8bf7004a5fb70eaf03eacbb7bebd4d5",
}
GAUGES = {
    "cooperative": (
        328617,
        "4ca3c1f978f0793ddf2b6b8c307c5d2f50a209167710dd19602112cc91d87c55",
    ),
    "daily": (
        402063,
        "ac91f79e2cc7289ff3624355286339e5412b608aef206ca7af23880037f6c9d9",
    ),
}
Config = tuple[Path, dict, dict] | None


def verify_gauges(data: dict, source: str) -> None:
    """Apply the registered tests to the nested probabilities and original controls."""
    expected = GAUGES[source][0]
    if (
        data["year"] != 2026
        or data["source"] != source
        or data["count"] != expected
        or len(data["worst"]) != 3
        or not all(
            0 <= v <= bound
            for v, bound in zip(data["worst"], (2e-5, 1e-6, 3e-5), strict=True)
        )
    ):
        raise ValueError("Invalid gauge comparisons")
    for label in ("F24", "F42", "F60", "all"):
        scores = data[label]
        control = scores["fixed"]["brier"]
        layer = scores["map"]["brier"]
        if (
            scores["size"] != (expected if label == "all" else expected // 3)
            or not 0.0 <= layer <= control <= 1.0
        ):
            raise ValueError("Ineligible lead or 24-hour precipitation score")
    pooled = data["all"]
    comparison = pooled["fixed"]["comparison"]
    lo, hi = comparison["paired_interval"]
    if (
        not -1.0 <= lo <= hi < 0.0
        or not 0.0 <= pooled["frozen"]["brier"] <= 1.0
        or pooled["map"]["brier"] > pooled["frozen"]["brier"] + 0.0002
        or comparison["n"] != expected
        or comparison["blocks"] != 50
        or not math.isclose(comparison["selected"], pooled["map"]["brier"])
        or not math.isclose(comparison["reference"], pooled["fixed"]["brier"])
    ):
        raise ValueError("Insufficient daily precipitation probability gain")


def verification() -> dict:
    """Return the reproducible verification file used to stage a release."""
    return {
        "parent": BASE,
        "approved": True,
        "last_valid": LAST_VALID,
        "method": METHOD,
        "inputs": INPUTS.copy(),
        "field": wet_day.PRODUCT,
        "leads": [wet_day.FIRST, wet_day.LAST],
        "files": {
            "fit.json": wet_day.DECISION,
            **{k + ".json": v[1] for k, v in GAUGES.items()},
        },
    }


def validate(folder: Path, report: dict, parent: str, hashes: dict) -> None:
    """Fail closed for unscored predictors, unverified weights or a different parent."""
    if (
        parent != BASE
        or report != verification()
        or digest(Path(wet_day.__file__)) != METHOD
        or {k: v for k, v in hashes.items() if k != "verification.json"}
        != report["files"]
    ):
        raise ValueError("Unverified 24-hour probability")
    for source in GAUGES:
        verify_gauges(json.loads((folder / f"{source}.json").read_bytes()), source)


def open_history(
    folder: Path,
    scratch: Path,
    manifest: dict,
    core: Config,
    qpf: Config,
    response: Config,
    terrain: Config,
) -> wet_day.Rolling:
    """Require the predictors used in the replay. No substitute model is allowed."""
    if (
        manifest.get("version") != "fart-conus-v2a"
        or not {"rain_ge010", "rain_ge050"}.issubset(manifest.get("precip", ()))
        or not {"liquid_ge05", "liquid_ge1"}.issubset(manifest.get("daily", ()))
    ):
        raise ValueError("Incomplete wet-day forecast inventory")
    for cfg, (name, key) in zip(
        (core, qpf, response, terrain), INPUTS.items(), strict=True
    ):
        if cfg is None:
            raise ValueError(f"24-hour wet chance requires {name}")
        ver = cfg[1]["version"]
        sha_m = digest(cfg[0] / "manifest.json")
        exact_ok = ver == name and sha_m == key
        superset_ok = (
            (name == "fart-core12-v1" and APPROVED_CORE_SUPERSETS.get(ver) == sha_m)
            or (name == "fart-qpf-fast-v1" and APPROVED_QPF_SUPERSETS.get(ver) == sha_m)
        )
        if not (exact_ok or superset_ok):
            raise ValueError(f"24-hour wet chance requires {name}")
    return wet_day.Rolling(wet_day.Probability.load(folder / "fit.json"), scratch)
