"""Mesoscale environment and upstream cloud production from the FART water budget.

Use the same finite stencils for historical tiles and national forecasts.
At 15 km between centers the longest radius is 180 km. The flow-relative
average uses the previous three hours already present in the water state.
"""

from __future__ import annotations

import cv2
import numpy as np

from .kinematics import KNOT
from .moisture import HISTORY_NAMES, NAMES
from .moisture_lift import air, surfaces

MEAN_FIELDS = (
    "neighborhood_pw",
    "neighborhood_low",
    "neighborhood_mid",
    "neighborhood_lift",
    "neighborhood_instability",
    "neighborhood_tail",
    "neighborhood_mid_variance",
    "upstream_pw",
    "upstream_low",
    "upstream_mid",
    "upstream_lift",
    "upstream_tail",
)
PRECIP_FIELDS = (
    "neighborhood_fall",
    "neighborhood_condensation",
    "neighborhood_evaporation",
    "neighborhood_cloud",
    "neighborhood_deep",
    "neighborhood_peak",
    "neighborhood_transport",
    "neighborhood_water_change",
    "upstream_fall",
    "upstream_cloud",
    "upstream_deep",
    "upstream_peak",
)
FIELDS = MEAN_FIELDS + PRECIP_FIELDS
ALL = NAMES + tuple(x + "_3h" for x in HISTORY_NAMES)


def steer(
    raw: np.ndarray, metric: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One hour back along the steering wind with a smooth 60 km displacement limit."""
    if raw.shape != (*mask.shape, 31) or metric.shape != (*mask.shape, 4):
        raise ValueError("Wrong steering coordinates")
    valid = mask & air(raw, 2, 700)
    fallback = mask & air(raw, 3, 500)
    wind = np.where(
        valid[..., None],
        surfaces(raw, 2)[..., 2:4],
        np.where(fallback[..., None], surfaces(raw, 3)[..., 2:4], 0.0),
    )
    u, v = np.moveaxis(wind * KNOT * 3600.0, -1, 0)
    x = metric[..., 0] * u + metric[..., 1] * v
    y = metric[..., 2] * u + metric[..., 3] * v
    reduction = 1.0 / np.sqrt(1.0 + (x * x + y * y) / 16.0)
    return (
        (np.arange(mask.shape[1], dtype="f")[None, :] - reduction * x).astype("f"),
        (np.arange(mask.shape[0], dtype="f")[:, None] - reduction * y).astype("f"),
    )


def diagnose(
    current: np.ndarray, metric: np.ndarray, active: np.ndarray, evidence: np.ndarray
) -> np.ndarray:
    """Pair a local area mean with a lagged upstream mean, normalizing observed land edges."""
    ok = active.astype(bool)
    if evidence.shape != (*ok.shape, len(ALL)) or not ok.any():
        raise ValueError("Wrong water history for neighborhood")
    mx, my = steer(current, metric, ok)
    # Use one set of bilinear weights for fields and mask. Some OpenCV
    # builds take different optimized paths for two and four channels.
    # Clip at the outermost grid center where no upwind cell exists.
    lx, ly = cv2.convertMaps(
        mx.clip(0, ok.shape[1] - 1), my.clip(0, ok.shape[0] - 1), cv2.CV_16SC2
    )
    state = dict(zip(ALL, np.moveaxis(evidence, -1, 0), strict=True))

    def gather(
        names: tuple[str, ...], sigma: float, shift: bool = False
    ) -> list[np.ndarray]:
        radius = 8 if shift else 12
        kernel = (2 * radius + 1,) * 2
        buffer = []
        for name in names:
            buffer.append(state[name] if name != "square" else state["mid_rh"] ** 2)
        pack = np.stack([*buffer, ok], axis=-1)
        pack[~ok] = 0.0
        a = cv2.GaussianBlur(pack, kernel, sigma, borderType=cv2.BORDER_CONSTANT)
        if shift:
            # OpenCV's linear map handles up to four channels per call on all supported builds.
            a = np.concatenate(
                [
                    cv2.remap(
                        a[..., i : i + 4],
                        lx,
                        ly,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                    ).reshape(*ok.shape, -1)
                    for i in range(0, a.shape[-1], 4)
                ],
                axis=-1,
            )
        result = a[..., :-1] / np.maximum(1.0e-4, a[..., -1:])
        return list(np.moveaxis(result, -1, 0))

    (
        pw,
        low,
        mid,
        lift,
        buoy,
        tail,
        square,
        fall,
        cond,
        evap,
        cloud,
        deep,
        peak,
        net,
        vapor,
    ) = gather(
        (
            "initial_pw",
            "low_rh",
            "mid_rh",
            "lift",
            "buoyancy",
            "tail_fraction",
            "square",
            "fall",
            "condensation",
            "rain_evaporation",
            "cloud",
            "deep_fraction",
            "peak_rate",
            "transport",
            "vapor",
        ),
        5.0,
    )
    (upw, ulow, umid, ulift, utail, ufall, ucloud, udeep, upeak) = gather(
        (
            "initial_pw",
            "low_rh_3h",
            "mid_rh_3h",
            "lift_3h",
            "tail_fraction",
            "fall_3h",
            "cloud_3h",
            "deep_fraction_3h",
            "peak_rate_3h",
        ),
        3.0,
        True,
    )

    def rate(x: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(x, 0.0) * 20.0)

    out = np.stack(
        [
            np.log1p(pw),
            low,
            mid,
            np.arcsinh(lift * 4.0),
            np.log1p(buoy * 0.01),
            tail,
            np.sqrt(np.maximum(0.0, square - mid * mid)),
            np.log1p(upw),
            ulow,
            umid,
            np.arcsinh(ulift * 4.0),
            utail,
            rate(fall),
            rate(cond),
            rate(evap),
            rate(cloud),
            deep,
            rate(peak),
            np.arcsinh(net),
            np.arcsinh(vapor - pw),
            rate(ufall),
            rate(ucloud),
            udeep,
            rate(upeak),
        ],
        axis=-1,
    )
    out[~ok] = 0.0
    if not np.isfinite(out).all() or out.shape != (*ok.shape, len(FIELDS)):
        raise ValueError("Unusable neighborhood evidence")
    return out.astype(np.float32, copy=False)
