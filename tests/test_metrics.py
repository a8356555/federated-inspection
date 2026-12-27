import unittest

import numpy as np
from sklearn.metrics import average_precision_score

from fedcrack.metrics import Exam, at_threshold, best_f1_threshold, bootstrap_gap, interval, verdict


class MetricsTest(unittest.TestCase):
    def test_threshold_and_scores_by_hand(self) -> None:
        y = np.array([False, False, True, False, True])
        score = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        # Cut at 0.3: 3 flagged, 2 right -> precision 2/3, recall 1, F1 0.8 (cut at 0.5 gives only 2/3).
        self.assertEqual(best_f1_threshold(y, score), 0.3)
        result = at_threshold(y, score, 0.3)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["f1"], 0.8)

    def test_bootstrap_resamples_photos_not_tiles(self) -> None:
        """Copying every tile 20 times adds no new photos, so the interval must not shrink."""
        rng = np.random.default_rng(0)
        y = rng.random(60) < 0.3
        photo = np.repeat([str(i) for i in range(12)], 5)
        scores = {"a": y + rng.normal(0, 0.6, 60), "b": rng.random(60)}
        copied = {k: np.tile(v, 20) for k, v in scores.items()}
        few, _ = bootstrap_gap({"deck": [Exam(y, photo, scores)]}, "a", "b", 200)
        many, _ = bootstrap_gap({"deck": [Exam(np.tile(y, 20), np.tile(photo, 20), copied)]}, "a", "b", 200)
        np.testing.assert_allclose(interval(few), interval(many))
        gap = average_precision_score(y, scores["a"]) - average_precision_score(y, scores["b"])
        self.assertTrue(interval(few)[0] < gap < interval(few)[1])

    def test_same_scores_give_zero_gap_in_every_draw(self) -> None:
        y = np.array([True, False] * 10)
        exam = Exam(y, np.repeat(["1", "2", "3", "4", "5"], 4), {"a": np.arange(20.0), "b": np.arange(20.0)})
        average, _ = bootstrap_gap({"deck": [exam, exam]}, "a", "b", 50)
        self.assertTrue((average == 0).all())

    def test_verdict_follows_the_design(self) -> None:
        up = [0.03, 0.04, 0.05]
        self.assertEqual(verdict(0.04, 0.01, 0.07, up, up), "有用")
        self.assertEqual(verdict(0.04, 0.01, 0.07, up, [0.10, 0.05, -0.03]), "平均有用，但有公司退步")
        self.assertEqual(verdict(0.00, -0.02, 0.019, [0, 0, 0], [0, 0, 0]), "沒用")
        self.assertEqual(verdict(0.04, -0.01, 0.09, up, up), "看不出來")
        self.assertEqual(verdict(0.04, 0.01, 0.07, [-0.01, 0.06, 0.07], up), "看不出來")
        self.assertEqual(verdict(0.015, 0.005, 0.03, up, up), "看不出來")
