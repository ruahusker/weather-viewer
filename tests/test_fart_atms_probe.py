"""Offline tests of time, identity, decoding and quality screening for ATMS."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np

from scripts.fart_atms_probe import decode, parse


class MicrowaveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            "key": "ATMS-SDR/2026/12/26/SATMS_j02_d20261226_t2359599_e0000312_b21391_c20261227015836564000_oebc_ops.h5",
            "size": 160000,
            "etag": "ok",
            "modified": "2026-12-27T02:00:31Z",
        }

    def test_public_time_is_latest_and_midnight_is_resolved(self) -> None:
        x = parse("n21", self.record)
        self.assertEqual(x.end, datetime(2026, 12, 27, 0, 0, 31, 200000, UTC))
        self.assertEqual(x.available, datetime(2026, 12, 27, 2, 0, 31, tzinfo=UTC))
        with self.assertRaises(ValueError):
            parse("n20", self.record)
        with self.assertRaises(ValueError):
            parse(
                "n21",
                {**self.record, "key": self.record["key"].replace("SATMS", "SOUNDING")},
            )
        with self.assertRaises(ValueError):
            parse("n21", {**self.record, "modified": "2026-12-27T01:50:30"})

    def test_drop_bad_granules_scans_channels_and_beams(self) -> None:
        x = parse("n21", self.record)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sdr, geo = folder / Path(x.path).name, folder / "geo.h5"
            with h5py.File(sdr, "w") as s, h5py.File(geo, "w") as g:
                s.attrs["N_GEO_Ref"] = np.array([geo.name.encode()])
                for file, kind in ((s, "ATMS-SDR"), (g, "ATMS-SDR-GEO")):
                    file.attrs["Platform_Short_Name"] = np.array([b"J02"])
                    obj = file.create_group(f"Data_Products/{kind}/{kind}_Gran_0")
                    obj.attrs["N_Granule_ID"] = np.array([b"ABCD"])
                a = g.create_group("All_Data/ATMS-SDR-GEO_All")
                a["Latitude"] = np.full((12, 96), 45.0)
                a["Longitude"] = np.full((12, 96), -130.0)
                a["SatelliteZenithAngle"] = np.full((12, 96), 30.0)
                a["SatelliteZenithAngle"][0, 1] = 58.0
                a["QF1_ATMSSDRGEO"] = np.eye(1, 12, 1, dtype="u1")[0]
                b = s.create_group("All_Data/ATMS-SDR_All")
                b["QF19_SCAN_ATMSSDR"] = np.eye(1, 12, 2, dtype="u1")[0]
                for i in (20, 21, 22):
                    b[f"QF{i}_ATMSSDR"] = np.zeros((12, 22), dtype="u1")
                b["QF20_ATMSSDR"][3, 17] = 1
                b["QF22_ATMSSDR"][4, 21] = 1
                b["QF21_ATMSSDR"][5, 0] = 1
                b["BrightnessTemperature"] = np.full((12, 96, 22), 48000, dtype="u2")
                b["BrightnessTemperature"][0, 2, 18] = 65535
                b["BrightnessTemperatureFactors"] = np.array([0.005, 3.0], dtype="f")
            v = decode(sdr, geo, x)
            self.assertEqual(v.shape, (8 * 96 - 2, 10))
            np.testing.assert_allclose(v[:, 5:], 243.0)
            with h5py.File(sdr, "r+") as f:
                f.attrs["N_GEO_Ref"] = np.array([b"other.h5"])
            with self.assertRaises(ValueError):
                decode(sdr, geo, x)
