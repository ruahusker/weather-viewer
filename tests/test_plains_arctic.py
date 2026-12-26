"""Unit tests for the 100% obs-only Alaska and northern Canada Arctic archive."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pipeline.plains import arctic
from pipeline.plains.observations import hour


class ArcticArchiveTests(unittest.TestCase):
    def test_station_signature_deterministic(self) -> None:
        surf = [{"id": "PANC", "lat": 61.174, "lon": -149.996}]
        raob = [{"id": "PANC", "lat": 61.174, "lon": -149.996}]
        s1 = arctic.station_signature(surf, raob)
        s2 = arctic.station_signature(surf, raob)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 64)

    def test_parse_surface_csv_causal_units_and_bounds(self) -> None:
        csv_data = (
            b"station,valid,tmpf,dwpf,sknt,drct,mslp,alti\n"
            b"PANC,2025-01-01 00:10,20.0,15.0,10,90,1015.2,29.98\n"
            b"PANC,2025-01-01 00:53,22.0,16.0,20,180,1016.4,30.02\n"
            b"PANC,2025-01-01 01:00,25.0,29.0,10,0,850.0,29.90\n"
            b"PAFA,2025-01-01 00:53,-10.0,-15.0,0,0,M,30.10\n"
        )
        sites = [{"id": "PANC"}, {"id": "PAFA"}]
        hrs, idx, vals = arctic.parse_surface_csv(csv_data, sites)
        expected_h1 = hour(datetime(2025, 1, 1, 1, tzinfo=UTC))
        self.assertEqual(len(hrs), 2)
        self.assertTrue((hrs == expected_h1).all())
        by_site = {int(idx[i]): vals[i] for i in range(len(idx))}
        # PANC: last report in (00:00, 01:00] is 01:00 -> out-of-bounds mslp (850) -> NaN, dew > tmpf+3 -> NaN
        panc = by_site[0]
        self.assertTrue(np.isnan(panc[0]))
        self.assertAlmostEqual(float(panc[1]), 29.90 * 33.8638867, places=2)
        self.assertAlmostEqual(float(panc[2]), 25.0, places=3)
        self.assertTrue(np.isnan(panc[3]))
        # PAFA: mslp missing -> NaN, alt present in absolute hPa
        pafa = by_site[1]
        self.assertTrue(np.isnan(pafa[0]))
        self.assertAlmostEqual(float(pafa[1]), 30.10 * 33.8638867, places=2)
        self.assertAlmostEqual(float(pafa[4]), 0.0, places=4)
        self.assertAlmostEqual(float(pafa[5]), 0.0, places=4)

    def test_parse_raob_csv_500_850(self) -> None:
        csv_data = (
            b"station,validUTC,levelcode,pressure_mb,height_m,tmpc,dwpc,drct,speed_kts,bearing,range_sm\n"
            b"PANC,2025-01-01 00:00:00,4,850.0,1450.0,-5.0,-8.0,270.0,20,M,M\n"
            b"PANC,2025-01-01 00:00:00,4,500.0,5520.0,-25.0,-30.0,270.0,40,M,M\n"
            b"PANC,2025-01-01 06:00:00,4,500.0,5600.0,-24.0,-29.0,180.0,30,M,M\n"
            b"PANC,2025-01-01 12:00:00,4,500.0,5540.0,-23.0,-28.0,90.0,10,M,M\n"
        )
        s_hr = hour(datetime(2025, 1, 1, 0, tzinfo=UTC))
        arr = arctic.parse_raob_csv(csv_data, 0, s_hr, 2)
        self.assertEqual(arr.shape, (2, 2, 3))
        self.assertAlmostEqual(float(arr[0, 0, 0]), 5520.0, places=1)
        self.assertAlmostEqual(float(arr[0, 0, 1]), 40.0, places=2)  # westerly -> +u
        self.assertAlmostEqual(float(arr[0, 0, 2]), 0.0, places=2)
        self.assertAlmostEqual(float(arr[0, 1, 0]), 1450.0, places=1)
        self.assertAlmostEqual(float(arr[1, 0, 0]), 5540.0, places=1)
        self.assertAlmostEqual(float(arr[1, 0, 1]), -10.0, places=2)  # easterly -> -u

    def test_recent_enforces_time_cutoff_and_graceful_fallback(self) -> None:
        with TemporaryDirectory() as td:
            folder = Path(td)
            meta = {
                "surface": [{"id": "PANC", "lat": 61.17, "lon": -150.0}],
                "raob": [{"id": "PANC", "lat": 61.17, "lon": -150.0}],
            }
            meta["signature"] = arctic.station_signature(meta["surface"], meta["raob"])
            import json
            (folder / "stations.json").write_text(json.dumps(meta))
            now = hour(datetime(2025, 1, 10, 12, tzinfo=UTC))

            class _Resp:
                def __init__(self, content: bytes, jdata=None) -> None:
                    self.content = content
                    self._j = jdata

                def raise_for_status(self) -> None:
                    pass

                def json(self):
                    return self._j

            class _Sess:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def get(self, url, **kwargs):
                    if "asos.py" in url:
                        return _Resp(
                            b"station,valid,tmpf,dwpf,sknt,drct,mslp,alti\n"
                            b"PANC,2025-01-10 11:53,20.0,15.0,5,180,1010.0,29.82\n"
                            b"PANC,2025-01-10 12:53,99.0,15.0,5,180,1090.0,29.82\n"
                        )
                    return _Resp(
                        b"station,validUTC,levelcode,pressure_mb,height_m,tmpc,dwpc,drct,speed_kts,bearing,range_sm\n"
                        b"PANC,2025-01-10 00:00:00,4,500.0,5400.0,-25.0,-30.0,270.0,30,M,M\n"
                    )

            with patch.object(arctic.requests, "Session", _Sess):
                surf, raob, info = arctic.recent(now, folder=folder)
            self.assertEqual(surf.shape, (arctic.SPAN, 1, len(arctic.SURF_CHANNELS)))
            self.assertAlmostEqual(float(surf[-1, 0, 0]), 1010.0, places=2)
            self.assertAlmostEqual(float(surf[-1, 0, 2]), 20.0, places=2)
            self.assertEqual(info["surface_live"], 1)
            self.assertEqual(info["raob_live"], 1)
            self.assertAlmostEqual(float(raob[0, 0, 0, 0]), 5400.0, places=1)


if __name__ == "__main__":
    unittest.main()
