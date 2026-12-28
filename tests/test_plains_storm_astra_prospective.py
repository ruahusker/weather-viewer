"""Integrity checks for an independently issued national forecast."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import audit, score
from scripts.fart_astra import prospective as trial


class Launch(TestCase):
    def test_forecast_and_control_must_be_for_same_instant(self) -> None:
        reader = SimpleNamespace(folder=Path(trial.ISSUE))
        args = (Path("."), {}, reader, 1, (), Path("."), Path("."))
        for bad in (
            score.START,
            trial.START.replace(tzinfo=None),
            trial.START + timedelta(seconds=1),
            trial.START + timedelta(minutes=1),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "clock"):
                score.one(*args, start=bad)

    def test_bad_packet_or_wrong_clock(self) -> None:
        with TemporaryDirectory() as name:
            lab = Path(name)
            folder = lab / "raw" / trial.ISSUE
            folder.mkdir(parents=True)
            packet = folder / "weather.npz"
            packet.write_bytes(b"stand-in")
            path = folder / "receipt.json"
            receipt = {
                "stamp": trial.ISSUE,
                "cutoff": (trial.START + timedelta(minutes=25)).isoformat(),
                "packet": f.hash_file(packet),
                "fields": {"volume": [3, 2, *trial.observations.SIZE]},
            }
            sig = f.record(path, receipt)
            self.assertEqual(trial.issue_inputs(lab, sig), receipt)
            with self.assertRaisesRegex(ValueError, "Evidence"):
                trial.issue_inputs(lab, "0" * 64)
            packet.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "launch"):
                trial.issue_inputs(lab, sig)
            packet.write_bytes(b"stand-in")
            path.unlink()
            receipt["cutoff"] = (trial.START + timedelta(minutes=26)).isoformat()
            with self.assertRaisesRegex(ValueError, "launch"):
                trial.issue_inputs(lab, f.record(path, receipt))

    def test_order_must_match_preregistered_text(self) -> None:
        self.assertEqual(
            f.hash_file(Path("docs/fart-astra-prospective-instructions.md")),
            trial.PROMPT,
        )


class Totals(TestCase):
    def setUp(self) -> None:
        self.g = {k: np.zeros(2, "f") for k in audit.FIELDS}
        self.state = trial.physics(self.g, (np.zeros(2, "f"),) * 3, 0)
        self.g.update(
            rain=np.array([1, 2], "f"),
            qpf=np.array([1, 2], "f"),
            snowfrac=np.array([0.5, 1], "f"),
            snow10=np.array([5, 20], "f"),
            kuchera=np.array([2, 60], "f"),
        )

    def test_ratios_and_dry_interval_after_snow(self) -> None:
        prev = trial.physics(self.g, self.state, 1)
        self.g["rain"][:] = 0
        self.assertEqual(len(trial.physics(self.g, prev, 2)), 3)
        self.g["qpf"] = self.g["qpf"] - 0.01
        with self.assertRaisesRegex(ValueError, "Decreasing"):
            trial.physics(self.g, prev, 2)

    def test_reject_nonphysical_or_inconsistent_grid(self) -> None:
        for name, value in (
            ("kuchera", 1.9),
            ("kuchera", 15.1),
            ("qpf", 0.98),
            ("rain", -0.1),
            ("snowfrac", 1.2),
            ("snow10", 4.1),
            ("refl1", 12),
            ("refl", 95),
            ("u", 1),
            ("dew", 2),
            ("temp", np.nan),
        ):
            fields = {k: v.copy() for k, v in self.g.items()}
            fields[name][0] = value
            with self.subTest(key=name, value=value), self.assertRaises(ValueError):
                trial.physics(fields, self.state, 1)

    def test_large_totals_tolerate_single_precision_rounding(self) -> None:
        prev = (np.full(2, 490, "f"), np.full(2, 4900, "f"), np.full(2, 7280, "f"))
        self.g["rain"][:] = 0.0001
        snow = self.g["rain"] * self.g["snowfrac"]
        self.g["qpf"] = prev[0] + self.g["rain"]
        self.g["snow10"] = prev[1] + 10 * snow
        self.g["kuchera"] = prev[2] + 20 * snow
        trial.physics(self.g, prev, 84)
        self.g["kuchera"] += 0.05
        with self.assertRaisesRegex(ValueError, "Kuchera"):
            trial.physics(self.g, prev, 84)
