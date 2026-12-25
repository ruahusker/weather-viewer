"""Accelerated training only. Checkpoints stay portable to CPU forecast workers."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch

LOG = logging.getLogger(__name__)


def training_device(name: str | None = None) -> torch.device:
    """Require an explicit destination, never silently switch an MPS job to CPU."""
    default = "mps" if sys.platform == "darwin" else "cpu"
    choice = name or os.environ.get("WX_PLAINS_TRAIN_DEVICE", default)
    if choice not in {"cpu", "mps"}:
        raise ValueError("Use cpu or mps for training")
    if choice == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("The requested Metal GPU is unavailable")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Disable silent fallback before running an MPS training job")
    LOG.info("Neural network training device %s", choice)
    return torch.device(choice)


def portable(obj: Any) -> Any:
    """Stage the weights and optimizer buffers on CPU for checkpoint transport."""
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: portable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(portable(x) for x in obj)
    return obj


@lru_cache(maxsize=1)
def thermal_reader() -> Callable[[], int]:
    """Read the process thermal state on the Mac without polling a privileged tool."""
    if sys.platform != "darwin":
        return lambda: 0
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    for name in ("objc_getClass", "sel_registerName"):
        f = getattr(objc, name)
        f.restype = ctypes.c_void_p
        f.argtypes = [ctypes.c_char_p]
    send = objc.objc_msgSend
    send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    send.restype = ctypes.c_void_p
    info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    status = objc.sel_registerName(b"thermalState")
    send.restype = ctypes.c_long
    return lambda: int(send(info, status))


def thermal_backoff(elapsed: float) -> None:
    """Pause through serious readings and require sustained cooling before resuming."""
    current = thermal_reader()
    state = current()
    if state >= 2:
        LOG.warning("Pausing training on macOS thermal state %d", state)
        # On wake the first reading can be nominal for just a moment. Three
        # cool samples also prevent several concurrent readers from immediately
        # resuming work during a brief reduction in thermal pressure.
        cool = 0
        while cool < 3:
            time.sleep(10)
            state = current()
            cool = cool + 1 if state < 2 else 0
        LOG.info("Thermal pause ended at state %d", state)
    if state == 1:
        time.sleep(min(6.0, elapsed * 1.25))
