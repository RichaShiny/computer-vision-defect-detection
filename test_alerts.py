import unittest

from compare_alerts import compare_budgets


class AlertComparisonTests(unittest.TestCase):
    def test_per_class_counts_and_strict_cutoff(self):
        rows = compare_budgets(
            [0.1, 0.4, 0.2],
            [("good", 0.2), ("cut", 0.4), ("cut", 0.5), ("good", 0.3)],
        )
        self.assertEqual(rows[0]["alerts"], {"good": [0, 2], "cut": [1, 2]})
        self.assertEqual(rows[1]["alerts"], {"good": [1, 2], "cut": [2, 2]})
        self.assertEqual(rows[2]["alerts"], {"good": [2, 2], "cut": [2, 2]})

    def test_tied_calibration_and_extreme_test_scores(self):
        rows = compare_budgets([0.1, 0.2, 0.2], [("good", 1.0)])
        self.assertEqual([r["threshold"] for r in rows], [0.2, 0.2, 0.1])
        self.assertEqual([r["calibration_alerts"] for r in rows], [0, 0, 2])
