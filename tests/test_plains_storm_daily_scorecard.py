"""Keep post-decision verification out of the forecast and test shared support."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.fart_scorecard import daily as score
from scripts.fart_scorecard import daily_export as export


def frame() -> export.source.Frame:
    y = np.full((128, 128), -32, dtype="f")
    y[:10] = np.nan
    y[50:54, 54:57] = 37
    maps = np.full((2, 128, 128), -32, dtype="f")
    maps[0, :9] = 44
    maps[1, 50:54, 54:57] = 37
    return export.source.Frame(
        482232,
        20,
        "DMX",
        482253,
        False,
        y,
        maps,
        np.array([[118 * 128, 12, 0, 0], [118 * 128, 12, 12, 12]]),
    )


class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name).resolve()
        self.src = self.base / "work" / "data"
        self.out = self.base / "fart-scorecard-20261228" / "late"
        (self.out / "cases").mkdir(parents=True)
        (self.out / "scores").mkdir()

    def test_no_link_back(self) -> None:
        score.root(self.out)
        export.check(self.src, self.out)
        with self.assertRaises(ValueError):
            export.check(self.src, self.src / self.out.parent.name / "late")
        (self.out / "scores").rmdir()
        (self.out / "scores").symlink_to(self.src, target_is_directory=True)
        with self.assertRaises(ValueError):
            score.root(self.out)

    def test_schedule(self) -> None:
        for t, h in [(482232, 13), (482232, 48), (482233, 18)]:
            score.validate_clock(t, h, f"{t}-{h:02d}.npz")
        for t, h in [
            (482232, 12),
            (482232, 49),
            (482233, 19),
            (491400, 18),
            (473340, 15),
        ]:
            with self.assertRaises(ValueError):
                score.validate_clock(t, h, f"{t}-{h:02d}.npz")
        with self.assertRaises(ValueError):
            score.validate_clock(482232, 13, "482232-14.npz")
        with self.assertRaises(ValueError):
            export.arrays([frame(), frame()], "x")

    def test_no_unlocked_export(self) -> None:
        with (
            mock.patch.object(
                export.archive,
                "read",
                return_value={
                    "name": "survival-constant",
                    "reference": "r29a",
                    "locked": False,
                    "decision": "independent check",
                    "comparison_only": True,
                },
            ),
            self.assertRaises(ValueError),
        ):
            export.decision(self.src, "a" * 64)

    def test_compare_three_and_resume(self) -> None:
        f = frame()
        proof = "t" * 64
        name = "482232-20.npz"
        values = export.arrays([f], proof)
        path = self.out / "cases" / name
        sha = export.put(path, values)
        self.assertEqual(sha, export.put(path, values))
        with self.assertRaises(ValueError):
            export.put(path, {**values, "lead": 19})
        job = self.out, name, sha, proof, "locked"
        field = np.full((score.offline.NY, score.offline.NX), -32, dtype="f")
        with (
            mock.patch.object(
                score.offline, "download", return_value=(b"", {})
            ) as fetch,
            mock.patch.object(score.offline, "decode", return_value=(field, "test")),
        ):
            first = score.compare(job)
            self.assertEqual(score.compare(job), first)
            fetch.assert_called_once()
            with self.assertRaises(ValueError):
                score.compare((*job[:-1], "changed"))
        with np.load(self.out / "scores" / name, allow_pickle=False) as z:
            self.assertEqual(
                set(z),
                set(score.FIELDS) | {"version", "meta", "time", "lead", "source"},
            )
            np.testing.assert_array_equal(z["scores"][0, :, 1, 3], [0, 12, 0])
            with self.assertRaises(ValueError):
                score.validate(z, values["counts"] + 1)
            v = {k: z[k] for k in score.FIELDS}
            v["scores"][0, 2, 1, 1] += 1
            with self.assertRaises(ValueError):
                score.validate(v, values["counts"])

    def test_missing_grid_never_means_clear(self) -> None:
        f = frame()
        field = np.full((score.offline.NY, score.offline.NX), np.nan, dtype="f")
        with self.assertRaises(ValueError):
            score.placement.shared([export.center(f.site)], [f.y], [f.maps], field)

    def test_no_reverse_imports(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for group in (
            "scripts/fart_unified",
            "scripts/fart_storm",
            "scripts/fart_lifetime",
            "scripts/fart_moisture",
            "pipeline/plains",
        ):
            for path in (root / group).rglob("*.py"):
                code = path.read_text()
                if "fart_scorecard" in code:
                    for item in ast.walk(ast.parse(code)):
                        if isinstance(item, (ast.Import, ast.ImportFrom)):
                            self.assertNotIn(
                                "fart_scorecard", ast.unparse(item), str(path)
                            )
