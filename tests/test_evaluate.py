import tempfile
import unittest
from pathlib import Path

import numpy as np

from fedcrack.data import COMPANIES, part_folder
from fedcrack.experiment import METHODS, evaluate


class EvaluateTest(unittest.TestCase):
    def test_threshold_comes_from_validation_not_from_the_exam(self) -> None:
        y = np.array([True, False] * 6)
        photo = np.repeat(["1", "2", "3"], 4)
        val = np.where(y, 0.9, 0.5)
        exam = np.where(y, 0.4, 0.1)  # 0.4 would be perfect here, but validation says 0.9
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            saved = {}
            for company in COMPANIES.values():
                for part in ("val", "exam"):
                    target = part_folder(data / "seed0", company, part)
                    target.mkdir(parents=True)
                    np.save(target / f"{part}_y.npy", y)
                    np.save(target / f"{part}_photo.npy", photo)
                saved |= {f"{company}_val": val, f"{company}_exam": exam}
            for method in METHODS:
                np.savez(data / f"seed0-{method}.npz", **saved)
            rows = evaluate(data, data, (0,), 5)["rows"]
        self.assertEqual({r["ap"] for r in rows}, {1.0})
        self.assertEqual({r["recall"] for r in rows}, {0.0})
