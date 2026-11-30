from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from opticore.data import manifest


class ManifestTests(unittest.TestCase):
    def test_train_calibration_and_test_are_disjoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            training = [f"train/good/{index:03}.png" for index in range(10)]
            test = ["test/good/000.png", "test/scratch/000.png"]
            mask = "ground_truth/scratch/000_mask.png"
            for name in [*training, *test, mask]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            rows = manifest(root)
            self.assertEqual(rows, manifest(root))
            self.assertEqual({row["image"] for row in rows if row["split"] == "test"}, set(test))
            self.assertEqual(sum(row["split"] == "calibration" for row in rows), 2)
            self.assertEqual(sum(row["split"] == "fit" for row in rows), 8)
            self.assertEqual(next(row["mask"] for row in rows if row["label"] == "scratch"), mask)
            (root / mask).unlink()
            with self.assertRaisesRegex(ValueError, "Missing annotation"):
                manifest(root)
