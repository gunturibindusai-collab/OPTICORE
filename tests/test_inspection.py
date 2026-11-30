from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from opticore.inspect import Thresholds, calibrate, inspect, load_artifact, measurements, save_artifact
from opticore.models import RadialReference


class InspectionTests(unittest.TestCase):
    def test_decision_boundaries(self):
        thresholds = Thresholds(1, 2, 3)
        self.assertEqual([thresholds.decision(score) for score in (0.5, 1, 2)],
                         ["PASS", "REVIEW", "REJECT"])

    def test_measurements(self):
        mask = np.zeros((20, 30), dtype=np.uint8)
        self.assertEqual(measurements(mask), [])
        mask[3:8, 4:10] = 1
        self.assertEqual(measurements(mask), [{"box": [4, 3, 6, 5], "area_px": 30}])

    def test_radial_round_trip_and_quality_gate(self):
        image = np.zeros((100, 120, 3), dtype=np.uint8)
        cv2.circle(image, (60, 50), 40, (180, 180, 180), -1)
        cv2.circle(image, (60, 50), 15, (0, 0, 0), -1)
        model = RadialReference()
        model.fit([image])
        thresholds = calibrate(model, [image])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "radial.npz"
            save_artifact(path, "radial", model, thresholds)
            restored, frozen = load_artifact(path)
        expected = inspect(model, thresholds, image)
        actual = inspect(restored, frozen, image)
        np.testing.assert_array_equal(actual["mask"], expected["mask"])
        self.assertEqual(actual["heat"].shape, image.shape[:2])
        self.assertEqual(actual["score"], expected["score"])
        self.assertEqual(inspect(restored, frozen, np.zeros_like(image))["decision"], "REVIEW")

    def test_out_of_order_quantiles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "review quantile"):
            calibrate(None, [], review_q=0.99, reject_q=0.97)

    def test_patch_scoring_uses_the_nearest_bank_entry(self):
        import torch

        from opticore.data import SIZE
        from opticore.models import PatchReference

        # Bypass the backbone so the distance calculation is tested offline.
        model = PatchReference.__new__(PatchReference)
        model.torch = torch
        model.bank = torch.tensor([[10.0, 10.0], [0.0, 0.0]])
        model.patches = lambda image: (torch.tensor([[3.0, 4.0]] * 4), (2, 2))
        np.testing.assert_allclose(model.score_map(None), np.full((SIZE, SIZE), 5.0))
