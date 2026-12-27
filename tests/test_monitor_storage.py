"""Check the file ownership rules shown in the Vibe Monitor disk breakdown."""

import tempfile
import unittest
from pathlib import Path

from web.disk_usage import breakdown, tree_bytes
from web.plains_monitor import dashboard_html


def allocated(file: Path) -> int:
    st = file.stat()
    return st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size


class MonitorStorage(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.data = self.base / "data"
        self.maps = self.data / "rendered"
        self.radar = self.data / "radar_cache"
        self.work = self.data / "performance"
        self.logs = self.base / "logs"
        self.grids = self.data / "plains" / "grids"

    def write(self, path: Path, size: int = 7777) -> Path:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"g" * size)
        return path

    def linked(self, path: Path, source: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.hardlink_to(source)

    def scan(self) -> dict[str, int]:
        return breakdown(
            self.data,
            self.maps,
            self.data / "grib_cache",
            self.maps / "satellite",
            self.data / "satellite_cache",
            self.maps / "radar",
            self.radar / "level2",
            self.logs,
        )

    def test_grid_shared_across_live_and_replay(self) -> None:
        a = self.write(self.grids / "2026122701" / "pressure.z16")
        b = self.write(self.maps / "plains" / "2026122701" / "surf.webp", 17232)
        x = allocated(a)
        y = allocated(b)
        self.linked(self.work / "fart-one" / "saved.z16", a)
        self.linked(self.work / "plains-two" / "copy-again.z16", a)
        self.linked(self.work / "fart-one" / "scratch.webp", b)
        self.linked(self.maps / "plains" / ".staging" / "frame", b)
        self.linked(self.work / "benchmark" / "cache", a)
        t = self.scan()
        self.assertEqual(
            (
                t["plains_forecasts"],
                t["plains_research"],
                t["benchmarks"],
                t["tracked_total"],
            ),
            (x + y, 0, 0, x + y),
        )
        a.unlink()
        t = self.scan()
        self.assertEqual(
            (
                t["plains_forecasts"],
                t["plains_research"],
                t["benchmarks"],
                t["tracked_total"],
            ),
            (y, x, 0, x + y),
        )

    def test_unique_categories_and_links(self) -> None:
        members = {
            "model_rendered": self.maps / "model" / "f01",
            "plains_work": self.data / "plains" / "training" / "history.npy",
            "satellite_rendered": self.maps / "satellite" / "IR",
            "radar_rendered": self.maps / "radar" / "KABC",
            "grib_cache": self.data / "grib_cache" / "a.dat",
            "radar_cache": self.radar / "level2" / "volume",
            "satellite_cache": self.data / "satellite_cache" / "C13",
            "regrid_cache": self.data / "regrid_cache" / "grid",
            "quarantine": self.data / "quarantine" / "block",
            "plains_research": self.work / "fart-trial" / "old.z16",
            "benchmarks": self.work / "old" / "trial",
            "other_data": self.data / "stations" / "info",
            "logs": self.logs / "recent",
        }
        want = {
            k: allocated(self.write(p, 5000 + 8000 * i))
            for i, (k, p) in enumerate(members.items())
        }
        (self.work / "plains-foreign").symlink_to(
            self.write(self.base / "outside" / "ignored", 10000).parent,
            target_is_directory=True,
        )
        (self.data / "symlink").symlink_to(self.base / "outside" / "ignored")
        self.linked(self.work / "archive" / "other.grib", members["grib_cache"])
        self.linked(self.work / "fart-eval" / "live", members["model_rendered"])
        want["plains_forecasts"] = 0
        want["tracked_total"] = sum(want.values())
        self.assertEqual(self.scan(), want)

    def test_sparse_reservation_not_yet_written(self) -> None:
        f = self.write(self.grids / "hour.f32", 23)
        with f.open("ab") as file:
            file.truncate(8 * 2**20)
        self.assertEqual(tree_bytes(self.data), 8 * 2**20)
        self.assertEqual(self.scan()["plains_forecasts"], allocated(f))
        self.assertEqual(tree_bytes(self.data, (self.grids,)), 0)
        self.assertEqual(tree_bytes(self.data / "missing"), 0)

    def test_shared_page_stays_portable(self) -> None:
        page = (Path(__file__).parents[1] / "web/static/dashboard.html").read_text()
        live = dashboard_html(page)
        for key in ("plains_forecasts", "plains_work", "plains_research", "benchmarks"):
            self.assertNotIn("disk." + key, page)
            self.assertEqual(live.count("disk." + key), 1)
