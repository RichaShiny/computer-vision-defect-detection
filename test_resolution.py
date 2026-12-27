import unittest

import numpy as np
import torch

from inspect_parts import compare
from resolution import distances, summarize


class ResolutionTests(unittest.TestCase):
    def test_batched_distances_match_original(self):
        generator = torch.Generator().manual_seed(7)
        tokens = torch.nn.functional.normalize(
            torch.randn(11, 256, 8, generator=generator), dim=-1
        )
        original = compare((tokens, torch.zeros(11, 256, 3)))["DINOv2"]
        np.testing.assert_allclose(distances(tokens), original, atol=1e-6)

    def test_test_scores_do_not_set_threshold(self):
        result = summarize([0.5] * 20 + [0.5, 0.7, 0.99], ["good", "cut", "bent"])
        self.assertEqual(result["threshold"], 0.5)
        self.assertEqual(
            result["alerts"], {"good": [0, 1], "cut": [1, 1], "bent": [1, 1]}
        )

    def test_missing_calibration_score(self):
        with self.assertRaises(ValueError):
            summarize([0.1] * 21, ["good", "cut"])
