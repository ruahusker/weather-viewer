"""Try preserving peak texture as the weather prior changes peak strength."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from scripts.fart_analysis.cell_policy import Policy
from scripts.fart_analysis.cell_screen import evaluate


def proposals() -> dict:
    return {
        f"{group}-{name}": Policy(
            group=group, strong=strong, weak=2.5, support=s, mix=mix
        )
        for group in ("history", "dynamics")
        for name, strong, s, mix in (
            ("peak", 5, 0.85, 0),
            ("muted", 3, 0.85, 0),
            ("soft", 5, 0.85, 0.2),
            ("retain", 7, 0.8, 0.2),
            ("lift", 7, 0.8, 0),
            ("very_wet", 7, 0.65, 0.2),
            ("weak", 2, 0.75, 0),
            ("zero", 0, 1, 0),
        )
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    evaluate(a.root, proposals(), "balance", 7)
