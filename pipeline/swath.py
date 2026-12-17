"""
Running-max UH swath computation.

After each fxx renders, update the swath images so that swath/fNN.webp
always shows the pixel-wise maximum UH seen from fxx=1 through fxx=NN.
This creates the classic storm-track streak that builds up as the run
progresses — viewable immediately, not just after the run completes.

Older frames encode strength in alpha. For opaque frames use the position
of the painted RGB in the model UH color table.

Call order:
  update_running_max(run_dir, source_param, swath_param, new_fxx)
    — after each fxx source frame is written (called from handle_result)

  finalize_swath(run_dir, source_param, swath_param)
    — after run completes, fills any gaps from out-of-order rendering
"""
from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from .model_webp import frame_files, frame_path
from .raster import write_frame

logger = logging.getLogger(__name__)


def _source_map(source_dir: Path) -> dict[int, Path]:
    """Return hourly sources, excluding subhourly frames and obsolete previews."""
    return {int(stem[1:]): path for stem, path in frame_files(source_dir).items()
            if stem[1:].isdigit()}


def _load_rgba(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"), dtype=np.uint8)


def _pack_rgb(rgb: np.ndarray) -> np.ndarray:
    """Encode only overlapping pixels, independent of platform endianness."""
    return rgb.astype(np.int32) @ np.array([65536, 256, 1], dtype=np.int32)


@lru_cache(maxsize=2)
def _uh_ranks(source_param: str) -> tuple[np.ndarray, np.ndarray]:
    from .renderer import OverlayRenderer

    cmap, _ = OverlayRenderer()._make_cmap_norm(source_param)
    colors = _pack_rgb(cmap(np.arange(256), bytes=True)[:, :3])
    keys, ranks = np.unique(colors, return_index=True)
    return keys, ranks


def _max_merge(acc: np.ndarray, frame: np.ndarray, source_param: str) -> np.ndarray:
    """Resolve opaque ties by color and retain the legacy alpha ordering."""
    replace = frame[:, :, 3] > acc[:, :, 3]
    overlap = (frame[:, :, 3] == 255) & (acc[:, :, 3] == 255)
    if overlap.any():
        keys, ranks = _uh_ranks(source_param)

        def strength(image: np.ndarray) -> np.ndarray:
            rgb = _pack_rgb(image[overlap, :3])
            idx = np.minimum(np.searchsorted(keys, rgb), len(keys) - 1)
            return np.where(keys[idx] == rgb, ranks[idx], -1)

        replace[overlap] = strength(frame) > strength(acc)
    result = acc.copy()
    result[replace] = frame[replace]
    return result


def update_running_max(
    run_dir: Path,
    source_param: str,
    swath_param: str,
    new_fxx: int,
) -> None:
    """
    Called after source_param/fNN.webp is written.

    Writes/updates swath_param/fNN.webp = running max from fxx=1..NN,
    then cascades forward through any already-rendered subsequent frames
    so later swath frames also benefit from the newly added fxx.
    """
    source_dir = run_dir / source_param
    swath_dir = run_dir / swath_param

    src_map = _source_map(source_dir)
    if new_fxx not in src_map:
        return

    swath_dir.mkdir(parents=True, exist_ok=True)

    # All source fxx >= new_fxx that exist — cascade through these
    fxx_to_update = [f for f in src_map if f >= new_fxx]
    if not fxx_to_update:
        return

    # Seed the accumulator from the swath frame just before new_fxx
    acc: np.ndarray | None = None
    for prev_fxx in sorted((f for f in src_map if f < new_fxx), reverse=True):
        prev_swath = frame_path(swath_dir, f"f{prev_fxx:02d}")
        if prev_swath.exists():
            try:
                acc = _load_rgba(prev_swath)
            except Exception:
                pass
            break

    try:
        for fxx in sorted(fxx_to_update):
            frame = _load_rgba(src_map[fxx])
            swath = frame if acc is None else _max_merge(acc, frame, source_param)
            out_path = swath_dir / f"f{fxx:02d}.webp"
            write_frame(Image.fromarray(swath, "RGBA"), out_path)
            acc = swath
    except Exception:
        logger.exception("Swath: failed updating %s -> %s at fxx=%02d",
                         source_param, swath_param, new_fxx)


def finalize_swath(
    run_dir: Path,
    source_param: str,
    swath_param: str,
) -> None:
    """
    Called after run completes. Fills in any swath frames that were missed
    due to out-of-order rendering or pipeline restarts.
    """
    source_dir = run_dir / source_param
    swath_dir = run_dir / swath_param

    src_map = _source_map(source_dir)
    if not src_map:
        return

    # Find first source fxx with no swath image
    first_missing = min(
        (fxx for fxx in src_map if not frame_path(swath_dir, f"f{fxx:02d}").exists()),
        default=None,
    )
    if first_missing is not None:
        update_running_max(run_dir, source_param, swath_param, first_missing)
