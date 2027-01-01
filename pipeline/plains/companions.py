"""Verify optional observation-trained extensions against an exact FART release."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .coverage import EXTENDED, HORIZON, ROOT

EXTRA_FILES = {
    "wet_day": ("fit.json", "cooperative.json", "daily.json"),
    "humidity": ("atms.npz", "holdout.json"),
    "long": (
        "member-1.pt",
        "member-2.pt",
        "member-3.pt",
        "calibration.npz",
        "terrain.npy",
    ),
    "storm": ("network-1.pt", "network-2.pt", "cutoffs.npy"),
    "background": ("network-1.pt", "network-2.pt", "cutoffs.npy", "response.npy"),
    "qpf": ("qpf-1.pt", "qpf-2.pt", "calibration_v13c.json"),
    "gusts": ("gust-1.pt", "gust-2.pt", "gust-3.pt", "calibration_v21.json"),
    "residual": ("resp-1.pt", "resp-2.pt", "resp-3.pt", "gain.npy"),
    "ceiling": ("ceil-1.pt", "ceil-2.pt", "ceil-3.pt"),
    "ranges": ("ranges-1.pt", "ranges-2.pt", "ranges-3.pt", "gain.npy"),
    "qpf_fast": ("qpf_student.npz", "calibration_fast_v1.json"),
    "qpf_na3_fast": ("qpf_na3_student.npz", "calibration_na3_v2.json"),
    "gusts_fast": ("gust_student.npz", "calibration_fast_v1.json"),
    "gusts_na3_fast": ("gust_na3_student.npz", "calibration_na3_v3.json"),
    "residual_fast": ("resp_student.npz", "gain.npy"),
    "ceiling_fast": ("ceil_student.npz",),
    "ranges_fast": ("ranges_student.npz", "gain.npy"),
    "snow_fast": ("snow_student.npz", "metadata.json"),
    "core6": ("member-1.pt", "member-2.pt", "member-3.pt", "normals.npy", "blend.json"),
    "core9": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "normals.npy", "blend.json",
    ),
    "core9_v5": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "normals.npy", "mslp_normals.npy", "alt_cal.npz", "nqg_v2.pt", "blend.json",
    ),
    "core12_v5": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "member-7.pt", "member-8.pt", "member-9.pt",
        "normals.npy", "mslp_normals.npy", "alt_cal.npz", "nqg_v2.pt", "blend.json",
    ),
    "core15_v6": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "member-7.pt", "member-8.pt", "member-9.pt",
        "member-10.pt", "member-11.pt", "member-12.pt",
        "normals.npy", "mslp_normals.npy", "alt_cal.npz",
        "nqg_v2.pt", "neural_atmos_v1.pt", "blend.json",
    ),
    "core18_v7": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "member-7.pt", "member-8.pt", "member-9.pt",
        "member-10.pt", "member-11.pt", "member-12.pt",
        "member-13.pt", "member-14.pt", "member-15.pt",
        "normals.npy", "mslp_normals.npy", "alt_cal.npz",
        "nqg_v2.pt", "neural_atmos_v1.pt", "neural_atmos_v2.pt", "blend.json",
    ),
    "core21_v8": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "member-7.pt", "member-8.pt", "member-9.pt",
        "member-10.pt", "member-11.pt", "member-12.pt",
        "member-13.pt", "member-14.pt", "member-15.pt",
        "member-16.pt", "member-17.pt", "member-18.pt",
        "normals.npy", "mslp_normals.npy", "alt_cal.npz",
        "nqg_v2.pt", "neural_atmos_v1.pt", "neural_atmos_v2.pt", "neural_atmos_v3.pt", "blend.json",
    ),
    "core24_v9": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "member-4.pt", "member-5.pt", "member-6.pt",
        "member-7.pt", "member-8.pt", "member-9.pt",
        "member-10.pt", "member-11.pt", "member-12.pt",
        "member-13.pt", "member-14.pt", "member-15.pt",
        "member-16.pt", "member-17.pt", "member-18.pt",
        "member-19.pt", "member-20.pt", "member-21.pt",
        "normals.npy", "mslp_normals.npy", "alt_cal.npz",
        "nqg_v2.pt", "neural_atmos_v1.pt", "neural_atmos_v2.pt", "neural_atmos_v3.pt",
        "neural_atmos_v4_nest.pt", "blend.json",
    ),
    "air_v2": (
        "member-1.pt", "member-2.pt", "member-3.pt", "member-4.pt", "blend.json",
    ),
    "air_v3": (
        "member-1.pt", "member-2.pt", "member-3.pt", "member-4.pt",
        "member-5.pt", "member-6.pt", "member-7.pt", "member-8.pt",
        "blend.json",
    ),
    "terrain_v2b": ("terrain_physics_v2b.npz",),
    "marine_v1": ("member-303.pt", "member-498.pt", "selection.json"),
    "refl_gen": ("sharp_best.pt", "config.json"),
    "refl_gen_v2": ("sharp_v2_best.pt", "config.json"),
    "refl_flow_v4": ("synoptic_v4_best.pt", "detail_v4_best.pt", "config.json"),
    "mslp_v1": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "nqg.pt", "normals.npy", "mslp_normals.npy", "alt_cal.npz", "blend.json",
    ),
    "mslp_v2": (
        "member-1.pt", "member-2.pt", "member-3.pt",
        "nqg.pt", "normals.npy", "mslp_normals.npy", "alt_cal.npz", "blend.json",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check(
    folder: Path, kind: str, parent: Path, expected: str, now: int
) -> tuple[dict, dict]:
    """Verify the service's pinned manifest, its base model and held-out scores."""
    manifest = folder / "manifest.json"
    if digest(manifest) != expected:
        raise ValueError(f"Incorrect {kind} release digest")
    info = json.loads(manifest.read_bytes())
    if (
        info["parent"] != digest(parent / "manifest.json")
        or info["version"] != folder.name
        or info["kind"] != kind
        or set(info["files"]) != {"verification.json", *EXTRA_FILES[kind]}
        or any(
            (folder / name).is_symlink() or digest(folder / name) != checksum
            for name, checksum in info["files"].items()
        )
    ):
        raise ValueError(f"Mismatched {kind} release contents")
    report = json.loads((folder / "verification.json").read_bytes())
    if report["approved"] is not True or not 0 < report["last_valid"] < now:
        raise ValueError(f"{kind} verification is ineligible at this issue time")
    hashes = info["files"]
    if kind == "wet_day":
        from .wet_release import validate

        validate(folder, report, info["parent"], hashes)
    if kind == "humidity":
        from .atms_adjust import validate

        validate(report, info["parent"], hashes)
    if kind == "background":
        from .echo_verify import validate

        validate(report, info["parent"], {k: hashes[k] for k in EXTRA_FILES[kind]})
    if kind == "long":
        files = json.loads((parent / "manifest.json").read_bytes())["files"]
        members = [f"member-{k}.pt" for k in range(1, 4)]
        if (
            report["first"] != 61
            or report["last"] != 84
            or report["starts"] < 180
            or report["stations"] < 900
            or set(report["by_hour"]) != {str(h) for h in range(61, 85)}
            or report["summary"]["temperature_F"]["interval"][0] <= 0
            or report["summary"]["temperature_F"]["n"] <= 2_000_000
            or report["summary"]["dewpoint_F"]["gain"] <= 0
            or report["summary"]["mslp_hPa"]["gain"] <= 0
            or report["summary"]["wet_brier"]["gain"] < 0
            or report["air"]["500"]["height_m"]["gain"] <= 0
            or report["members"] != [hashes[name] for name in members]
            or report["reference_members"] != [files[name] for name in members]
            or report["terrain"] != hashes["terrain.npy"]
            or report["terrain"] != files["terrain.npy"]
            or report["calibration"] != hashes["calibration.npz"]
            or report["join"]["last_valid"] >= report["first_issue"]
            or report["join"]["members"] != report["members"]
            or report["join"]["calibration"] != report["calibration"]
            or not isinstance(report["join"]["adjust"], bool)
        ):
            raise ValueError("Mismatched extended forecast and validation")
    elif kind == "qpf":
        cal = json.loads((folder / "calibration_v13c.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("p_wet_brier_delta") != 0.0
            or report.get("calibration", {}).get("scale_factor") != cal.get("scale_factor")
            or report.get("calibration", {}).get("soft_lo") != cal.get("soft_lo")
            or report.get("calibration", {}).get("soft_hi") != cal.get("soft_hi")
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched QPF distribution and validation")
    elif kind == "gusts":
        cal = json.loads((folder / "calibration_v21.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("calibration", {}).get("weights_by_band") != cal.get("weights_by_band")
            or report.get("calibration", {}).get("tails_by_band") != cal.get("tails_by_band")
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched gust ensemble and validation")
    elif kind == "residual":
        import numpy as np

        gain = np.load(folder / "gain.npy", allow_pickle=False)
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or gain.shape != (HORIZON + 1, 9)
            or bool(gain[0].any())
            or not bool(np.all((gain >= 0) & (gain <= 1)))
            or not bool(np.array_equal(gain[:, 2], gain[:, 3]))
        ):
            raise ValueError("Mismatched surface response and validation")
    elif kind == "ceiling":
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched ceiling ensemble and validation")
    elif kind == "ranges":
        import numpy as np

        gain = np.load(folder / "gain.npy", allow_pickle=False)
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or gain.shape != (3,)
            or not bool(np.isfinite(gain).all())
            or not bool(np.all((gain >= 0.5) & (gain <= 1.5)))
        ):
            raise ValueError("Mismatched ranges ensemble and validation")
    elif kind == "qpf_fast":
        cal = json.loads((folder / "calibration_fast_v1.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("p_wet_brier_delta") != 0.0
            or report.get("calibration", {}).get("scale_factor") != cal.get("scale_factor")
            or report.get("calibration", {}).get("soft_lo") != cal.get("soft_lo")
            or report.get("calibration", {}).get("soft_hi") != cal.get("soft_hi")
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched fast QPF student and validation")
    elif kind == "qpf_na3_fast":
        cal = json.loads((folder / "calibration_na3_v2.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("p_wet_brier_delta") != 0.0
            or report.get("calibration", {}).get("scale_factor") != cal.get("scale_factor")
            or report.get("calibration", {}).get("soft_lo") != cal.get("soft_lo")
            or report.get("calibration", {}).get("soft_hi") != cal.get("soft_hi")
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched NA3 QPF student and validation")
    elif kind == "gusts_fast":
        cal = json.loads((folder / "calibration_fast_v1.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("calibration", {}).get("tails_by_band") != cal.get("tails_by_band")
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched fast gust student and validation")
    elif kind == "gusts_na3_fast":
        cal = json.loads((folder / "calibration_na3_v3.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("calibration", {}).get("tails_by_band") != cal.get("tails_by_band")
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched NA3 gust student and validation")
    elif kind == "residual_fast":
        import numpy as np

        gain = np.load(folder / "gain.npy", allow_pickle=False)
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or gain.shape != (HORIZON + 1, 9)
            or bool(gain[0].any())
            or not bool(np.all((gain >= 0) & (gain <= 1)))
            or not bool(np.array_equal(gain[:, 2], gain[:, 3]))
        ):
            raise ValueError("Mismatched fast surface response student and validation")
    elif kind == "ceiling_fast":
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
        ):
            raise ValueError("Mismatched fast ceiling student and validation")
    elif kind == "ranges_fast":
        import numpy as np

        gain = np.load(folder / "gain.npy", allow_pickle=False)
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or gain.shape != (3,)
            or not bool(np.isfinite(gain).all())
            or not bool(np.all((gain >= 0.5) & (gain <= 1.5)))
        ):
            raise ValueError("Mismatched fast ranges student and validation")
    elif kind == "snow_fast":
        meta = json.loads((folder / "metadata.json").read_bytes())
        base_files = json.loads((parent / "manifest.json").read_bytes())["files"]
        scores = report["by_band"]
        if (
            report["checks"] != dict(lower_errors=True, paired_weeks=True, parity=True, all_bands=True)
            or report["parent"] != info["parent"]
            or report["files"] != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or meta["parent"] != base_files["snow.pt"]
            or meta["student_sha256"] != hashes["snow_student.npz"]
            or meta["teacher_selection_sha256"] != report["teacher_selection_sha256"]
            or not 0 <= meta["torch_numpy_max_abs_diff"] < 1e-4
            or report["weeks"] < 40
            or report["fast"]["n"] != report["v2a"]["n"]
            or report["fast"]["n"] < 1_000_000
            or not all(report["fast"][k] < report["v2a"][k] for k in ("depth_mae", "depth_rmse", "brier"))
            or not all(report["ci95_fast_minus_v2a"][k][2] < 0 for k in ("depth_mae", "brier"))
            or set(scores) != {"0-3", "4-12", "13-24", "25-36", "37-48", "49-60"}
            or not all(
                row["fast"][k] <= row["v2a"][k] * 1.005
                for row in scores.values() for k in ("depth_mae", "brier")
            )
        ):
            raise ValueError("Mismatched fast snow network and validation")
    elif kind in ("core6", "core9", "core9_v5", "core12_v5", "core15_v6", "core18_v7", "core21_v8", "core24_v9"):
        import math

        blend = json.loads((folder / "blend.json").read_bytes())
        weights = blend.get("weights_by_band") or {}
        expected_bands = {"1-3", "4-12", "13-24", "25-36", "37-48", "49-60"}
        checks = report.get("gate_checks") or {}
        if (
            (kind == "core9" and report.get("beats_core6") is not True)
            or (kind in ("core9_v5", "core12_v5") and report.get("beats_core9_v3") is not True)
            or (kind == "core15_v6" and report.get("beats_core12_v5") is not True)
            or (kind == "core18_v7" and report.get("beats_core15_v6") is not True)
            or (kind == "core21_v8" and report.get("beats_core18_v7") is not True)
            or (kind == "core24_v9" and report.get("beats_core21_v8") is not True)
            or not checks
            or not 0.0 <= blend.get("anchor_weight", 0.5) <= 1.0
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or report.get("blend") != blend
            or set(weights) != expected_bands
            or any(
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(float(v))
                or not (0.0 <= float(v) <= 1.0)
                for v in weights.values()
            )
        ):
            raise ValueError(f"Mismatched {kind} core ensemble and validation")
    elif kind in ("air_v2", "air_v3"):
        import math

        b_cfg = json.loads((folder / "blend.json").read_bytes())
        cw = b_cfg.get("channel_weights")
        checks = report.get("checks") or {}
        if (
            (kind == "air_v3" and report.get("beats_air_v2") is not True)
            or not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or not isinstance(cw, list)
            or len(cw) != 5
            or any(
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(float(v))
                or not (0.0 <= float(v) <= 1.0)
                for v in cw
            )
            or report.get("channel_weights") != cw
        ):
            raise ValueError(f"Mismatched {kind} ensemble and validation")
    elif kind == "terrain_v2b":
        import numpy as np

        with np.load(folder / "terrain_physics_v2b.npz", allow_pickle=False) as z:
            coef_t = z["coef_t"]
            clamp_f = float(z["clamp_f"])
            d0_km = float(z["d0_km"])
            s_km = float(z["s_km"])
        checks = report.get("checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or coef_t.shape != (14,)
            or not bool(np.isfinite(coef_t).all())
            or not (0.0 < clamp_f <= 3.0)
            or not (0.0 <= d0_km <= 80.0)
            or not (1.0 <= s_km <= 60.0)
        ):
            raise ValueError("Mismatched terrain_v2b physics companion and validation")
    elif kind == "marine_v1":
        checks = report.get("checks") or {}
        pr = float(report.get("pressure_radius_km", 0.0))
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or not (100.0 <= pr <= 800.0)
            or report.get("conus_land_max_abs_diff") != 0.0
        ):
            raise ValueError("Mismatched marine_v1 Pacific buoy companion and validation")
    elif kind == "refl_gen":
        cfg = json.loads((folder / "config.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or not (0.1 <= float(cfg.get("noise_scale", 0.0)) <= 1.5)
            or not (0.5 <= float(cfg.get("rho", 0.0)) <= 0.98)
        ):
            raise ValueError("Mismatched refl_gen reflectivity realization companion and validation")
    elif kind == "refl_gen_v2":
        cfg = json.loads((folder / "config.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or cfg.get("version") != "refl-gen-v2"
            or not (0.1 <= float(cfg.get("noise_scale", 0.0)) <= 1.5)
            or not (0.5 <= float(cfg.get("rho", 0.0)) <= 0.98)
        ):
            raise ValueError("Mismatched refl_gen_v2 reflectivity realization companion and validation")
    elif kind == "refl_flow_v4":
        cfg = json.loads((folder / "config.json").read_bytes())
        checks = report.get("gate_checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or cfg.get("version") != "refl-flow-v4"
            or not (0.1 <= float(cfg.get("noise_scale", 0.0)) <= 1.5)
            or not (0.5 <= float(cfg.get("rho", 0.0)) <= 0.98)
        ):
            raise ValueError("Mismatched refl_flow_v4 synoptic reflectivity companion and validation")
    elif kind in ("mslp_v1", "mslp_v2"):
        import math

        blend = json.loads((folder / "blend.json").read_bytes())
        weights = blend.get("weights_by_band") or {}
        expected_bands = {"1-3", "4-12", "13-24", "25-36", "37-48", "49-60"}
        checks = report.get("checks") or {}
        if (
            not checks
            or not all(v is True for v in checks.values())
            or report.get("parent") != info["parent"]
            or report.get("files") != {k: hashes[k] for k in EXTRA_FILES[kind]}
            or report.get("blend") != blend
            or set(weights) != expected_bands
            or report.get("non_mslp_max_abs_diff") != 0.0
            or any(
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(float(v))
                or not (0.0 <= float(v) <= 1.0)
                for v in weights.values()
            )
        ):
            raise ValueError(f"Mismatched {kind} synoptic specialist and validation")
    elif kind == "storm" and (
        report["leads"] != list(range(1, 13))
        or report["files"] != {k: hashes[k] for k in EXTRA_FILES[kind]}
        or report["parent"] != info["parent"]
    ):
        raise ValueError("Mismatched radar forecast and validation")
    if kind == "storm" and (
        "detail" in report or "detail" in report.get("selection", {})
    ):
        from .storm_track import METHOD, restore

        frozen = report.get("selection", {})
        if (
            "detail" not in report
            or frozen.get("detail") != report["detail"]
            or frozen.get("method") != digest(Path(__file__).with_name("storm_detail.py"))
            or frozen.get("files") != report["files"]
            or frozen.get("parent") != info["parent"]
            or frozen["last_valid"] >= report["first_issue"]
            or sum(report["dates_by_lead"]) != report["cases"]
            or len(report["dates_by_lead"]) != 12
            or min(report["dates_by_lead"]) < 15
        ):
            raise ValueError("Mismatched radar detail and validation")
        restore(report["detail"])
        if report["detail"]["method"] == METHOD and (
            frozen.get("tracking") != digest(Path(__file__).with_name("storm_track.py"))
            or any(
                frozen.get("dependencies", {}).get(name) != digest(Path(__file__).with_name(name))
                for name in ("storm_features.py", "storm_model.py")
            )
        ):
            raise ValueError("Unverified radar tracking method")
    return info, report


def package(source: Path, kind: str, parent: Path, version: str, now: int) -> str:
    """Stage only the exact validated payload, with a separate deployment pin."""
    if kind not in EXTRA_FILES or not re.fullmatch(r"fart-[a-z0-9-]+", version):
        raise ValueError("Invalid extension name")
    dest = ROOT / "releases" / version
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / version
        staging.mkdir()
        files = {}
        for name in (*EXTRA_FILES[kind], "verification.json"):
            weights = source / "bundle" if kind == "long" and name != "verification.json" else source
            shutil.copyfile(weights / name, staging / name)
            files[name] = digest(staging / name)
        info = {
            "version": version,
            "kind": kind,
            "parent": digest(parent / "manifest.json"),
            "files": files,
        }
        path = staging / "manifest.json"
        path.write_text(json.dumps(info, sort_keys=True, indent=2))
        key = digest(path)
        check(staging, kind, parent, key, now)
        staging.rename(dest)
    return key


def configured(kind: str, parent: Path, now: int) -> tuple[Path, dict, dict] | None:
    prefix = f"WX_PLAINS_{kind.upper()}"
    version = os.getenv(prefix + "_VERSION")
    key = os.getenv(prefix + "_SHA256")
    if not version and not key:
        return None
    if (
        not EXTENDED
        or HORIZON != 60
        or not re.fullmatch(r"fart-[a-z0-9-]+", version or "")
        or not re.fullmatch(r"[a-f0-9]{64}", key or "")
    ):
        raise ValueError(f"Invalid {kind} extension configuration")
    folder = ROOT / "releases" / version
    return folder, *check(folder, kind, parent, key, now)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("kind", choices=tuple(EXTRA_FILES))
    args.add_argument("source", type=Path)
    args.add_argument("version")
    args.add_argument("--parent", type=Path, default=ROOT / "releases" / "fart-conus-v2a")
    options = args.parse_args()
    pin = package(options.source, options.kind, options.parent, options.version, int(time.time()) // 3600)
    logging.getLogger(__name__).info("Verified %s SHA-256 %s", options.version, pin)
