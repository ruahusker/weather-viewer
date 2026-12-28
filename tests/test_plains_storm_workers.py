"""Check one immutable choice, two independent workers and deterministic resume."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.fart_analysis.calendar import freeze
from scripts.fart_unified import blind_run as issue


class ForecastWorkers(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.d = self.root / "unified"
        self.d.mkdir()

    def test_workers_only_get_disjoint_issues(self) -> None:
        for count in range(31):
            work = [20 * j + 4 for j in range(count)]
            for n in (1, 2):
                jobs = issue.partition(work, n)
                self.assertEqual(len(jobs), min(n, count))
                all_ids = [item for row in jobs for item in row]
                self.assertEqual(work, sorted(all_ids))
                self.assertEqual(jobs, issue.partition(work, n))
        for n in (0, 3):
            with self.assertRaises(ValueError):
                issue.partition([1], n)
        with self.assertRaises(ValueError):
            issue.partition([1, 3, 1], 2)

    def test_no_authorization_from_missing_or_failed_decision(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing development choice"):
            issue.register(self.root, "m")
        path = self.d / "selection-20261228.json"
        valid = {
            "locked": True,
            "comparison_only": True,
            "qualified_for_release": False,
            "name": "survival-constant",
            "reference": "r29a",
            "decision": "independent check",
            "maps": issue.dry_diagnosis.PINS["triplets"],
            "daily": issue.DEVELOPMENT["triplets"],
            "development": issue.DEVELOPMENT,
            "concerns": [],
        }
        for k, v in (
            ("locked", False),
            ("decision", "reject"),
            ("name", "label90"),
            ("daily", "wrong"),
            ("concerns", ["quality"]),
            ("reference", "wrong"),
            ("comparison_only", False),
            ("qualified_for_release", True),
        ):
            pin = freeze(path, {**valid, k: v})
            with self.assertRaisesRegex(ValueError, "does not permit"):
                issue.verify_choice(self.root, pin, None)
            path.unlink()
        current = freeze(path, valid)
        issue.verify_choice(self.root, current, None)
        with self.assertRaises(FileNotFoundError):
            issue.verify_choice(self.root, current, "0" * 64)

    def test_skip_completed_forecasts_and_refuse_an_unsigned_worker(self) -> None:
        path = issue.folder(self.root)
        path.mkdir()
        sig = freeze(path / "method.json", {"parallel_check": None})
        with (
            patch.object(issue, "validate", return_value=({}, {})),
            patch.object(issue.cases, "launches", return_value=[511, 522, 533]),
            patch.object(issue.pairs, "completed", side_effect=["done", "", "done"]),
            patch.object(issue, "require_all", return_value={"complete": True}),
            patch.object(issue, "batch", return_value=1) as run,
        ):
            with self.assertRaisesRegex(ValueError, "has not been verified"):
                issue.issue(self.root, sig, workers=2)
            issue.issue(self.root, sig, workers=1)
            self.assertEqual(run.call_args.args[0][-1], [522])

    def test_change_to_receipt_blocks_parallel_issuing(self) -> None:
        folder = self.d / "qc"
        folder.mkdir()
        m = issue.check_workers
        rec = {
            "inputs": m.PINS,
            "source": issue.digest(Path(m.__file__)),
            "records": [],
        }
        sha = freeze(folder / "worker-check.json", rec)
        with self.assertRaisesRegex(ValueError, "different parallel check"):
            issue.check_parallel(self.root, sha)

    def test_cannot_write_once_verification_starts(self) -> None:
        (self.root / "storm/reserve/labels").mkdir(parents=True)
        with (
            patch.object(issue.portable_model, "Model", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "Forecast stage closed"),
        ):
            issue.batch((self.root, "id", {}, {}, [100]))
