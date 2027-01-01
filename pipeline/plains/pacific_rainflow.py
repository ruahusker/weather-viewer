"""Estimate rain motion separately from cloud-top and surface motion.

All wind vectors are from the buoy-coupled FART column, the associated
pressure gradient and the launch GOES motion. The analysis lattice uses
12 km cells per hour, with southward rows. The wind packets are reduced
to 24 km for the motion experiment without changing the velocity units.
"""

from __future__ import annotations

import numpy as np

from . import pacific_front as pf
from . import pacific_lift as lift
from . import pacific_spin as spin
from . import pacific_transport as tr

VERSION = "r38-rainflow-1"
LAYERS = ("surface", "925", "850", "700", "500", "pressure")
QUANTUM = 6.0


def vectors(state: np.ndarray) -> np.ndarray:
    """Return horizontal velocities, including the balanced pressure contribution."""
    p, wind = lift.project(state)
    pressure = spin.balanced(p, spin.environment()[0])
    # The pressure estimate is a broad guide. Suppress large imbalances and
    # land-related artifacts by referencing the local 925 hPa airflow.
    reference = spin.filter_wind(wind[:, 1], 5.0)
    guide = reference + tr.bounded(pressure - reference, 5.0)
    return np.concatenate([wind[:, :5].swapaxes(0, 1), guide[None]])


def pack(states: np.ndarray) -> np.ndarray:
    if states.shape != (19, 27, 128, 144) or not np.isfinite(states).all():
        raise ValueError("Incomplete wind column")
    raw = np.stack([pf.reduce(vectors(z), 2) for z in states])
    return np.rint(raw * QUANTUM).clip(-127, 127).astype("i1")


# Fraction of flow from the six levels above and the measured cloud motion.
# This is also the untrained comparator. The blend is spatial and time-varying.
PRIOR = (0.025, 0.075, 0.28, 0.36, 0.08, 0.03, 0.15)
