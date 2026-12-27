import unittest

import numpy as np
import torch

from inspect_parts import GRID, compare, scores


class InspectionTest(unittest.TestCase):
    def test_moved_patch(self):
        n = GRID**2
        ref = torch.eye(n)
        query = ref.roll(1, 0)
        maps = compare((torch.stack([ref, query]), torch.zeros(2, n, 3)), 1)
        self.assertEqual(maps["DINOv2"].max(), 0)
        self.assertGreater(maps["Spatial"].min(), 0)

    def test_identical_parts(self):
        n = GRID**2
        for heat in compare((torch.ones(5, n, 1), torch.ones(5, n, 3))).values():
            np.testing.assert_array_equal(heat, np.zeros((1, n)))

    def test_top_three(self):
        np.testing.assert_allclose(
            scores(np.array([[9, 0, 2, 1], [0, 0, 0, 9]])), [4, 3]
        )
