import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from inspect_batch import calibration_threshold, check_split, files, main, report


class BatchTests(unittest.TestCase):
    def test_threshold_is_strict_and_filenames_are_escaped(self):
        out = io.StringIO()
        report(
            [0.2, 0.3], [(Path("=formula.png"), 0.3), (Path("part,2.png"), 0.4)], out
        )
        self.assertEqual(
            out.getvalue().splitlines()[1:],
            ["'=formula.png,0.3,0.3,no", '"part,2.png",0.4,0.3,yes'],
        )

    def test_budget_and_ties(self):
        scores = [0.4, 0.1, 0.9, 0.4]
        for budget, cutoff in enumerate([0.9, 0.4, 0.4, 0.1]):
            with self.subTest(budget=budget):
                self.assertEqual(calibration_threshold(scores, budget), cutoff)
                self.assertLessEqual(sum(x > cutoff for x in scores), budget)
        self.assertEqual(calibration_threshold([0.2]), 0.2)

    def test_invalid_calibration(self):
        for scores in ([], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                calibration_threshold(scores)

    def test_budget_changes_review_flags_without_using_query_scores(self):
        out = io.StringIO()
        report([0.2, 0.9, 0.3], [(Path("a.jpg"), 0.3), (Path("b.jpg"), 0.4)],
               out, max_alerts=1)
        self.assertEqual(out.getvalue().splitlines()[1:],
                         ["a.jpg,0.3,0.3,no", "b.jpg,0.4,0.3,yes"])

    def test_bad_budget_stops_before_model_loading(self):
        with TemporaryDirectory() as tmp, patch("inspect_batch.encoder") as encoder:
            (Path(tmp) / "part.jpg").touch()
            for value in ("-1", "1", "0.5"):
                argv = ["inspect_batch.py", tmp, tmp, tmp, "--max-calibration-alerts", value]
                with patch("sys.argv", argv), patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 2)
            encoder.assert_not_called()

    def test_copied_images_cannot_leak_across_groups(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            for p in (a, b):
                p.write_bytes(b"identical")
            with self.assertRaisesRegex(ValueError, "more than one"):
                check_split([a], [], [b])

    def test_empty_directory(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            files(Path(tmp))
