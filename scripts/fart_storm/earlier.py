"""Export only site and clock keys for earlier short-range experiments on the M5."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis import cell_data, cell_extra
from scripts.fart_analysis.calendar import digest, freeze


def clocks(root: Path) -> str:
    prior = {**cell_extra.EXTRA, **{g: cell_data.FORECASTS[g] for g in ("v2a", "v2b")}}
    groups = {}
    for name, pin in prior.items():
        directory = root if name.startswith("v2") else root / "cell-test"
        forecasts = directory / "early" / name / "sharpen-2574"
        info = forecasts / "receipt.json"
        if digest(info) != pin:
            raise ValueError("Incompatible earlier test")
        keys = []
        for f, checksum in sorted(json.loads(info.read_bytes())["files"].items()):
            path = forecasts / f
            if digest(path) != checksum:
                raise ValueError("Forecast receipt mismatch")
            with np.load(path, allow_pickle=False) as z:
                h = int(z["lead"])
                if not 4 <= h <= 12:
                    raise ValueError("Unexpected early lead")
                keys.append([int(z["issue"]), h, str(z["site"])])
        groups[name] = keys
    return freeze(root / "storm/rosters/short.json", {"source": prior, "jobs": groups})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    logging.getLogger(__name__).info("Exclusions %s", clocks(p.parse_args().root))
