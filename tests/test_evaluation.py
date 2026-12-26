import unittest

import numpy as np

from eval.score import score
from eval.benchmark import summary
from eval.diagnostics import compare_phrases
from eval.rejection import assess, compare
from experiments.tiles_probe import metrics


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.labels = [{"id": "q", "video_id": "cam", "ranges_s": [[1, 2], [4, 5]]}]
        self.answer = {"id": "q", "status": "FOUND", "video_id": "cam", "time_s": 1}

    def test_inclusive_windows_and_wrong_clip(self):
        for t in [1, 2, 4, 5]:
            self.assertEqual(score(self.labels, [dict(self.answer, time_s=t)])["window_hits"], 1)
        for bad in [dict(self.answer, time_s=3), dict(self.answer, video_id="other"),
                    {"id": "q", "status": "NOT_FOUND"}]:
            self.assertEqual(score(self.labels, [bad])["window_hits"], 0)

    def test_missing_and_duplicate_predictions_are_errors(self):
        for answers in [[], [self.answer, self.answer]]:
            with self.assertRaises(ValueError):
                score(self.labels, answers)

    def test_warm_summary(self):
        self.assertEqual(summary([1, 2, 3, 4, 10]), {"mean": 4., "median": 3., "p95": 8.8})

    def test_stage3_separates_wrong_time_from_rejection(self):
        labels = {"p": dict(self.labels[0], status="FOUND"), "n": {"status": "NOT_FOUND"},
                  "late": dict(self.labels[0], status="FOUND")}
        good = dict(self.answer, id="p", score=.3)
        late = dict(good, id="late", time_s=3)
        no = {"id": "n", "status": "NOT_FOUND"}
        data = compare(labels, {"p"}, [good, late, dict(good, id="n")],
                       [no, dict(no, id="p"), late])
        self.assertEqual(data["all"]["false_matches_removed"], ["n"])
        self.assertEqual(data["calibration"]["hits_lost"], ["p"])
        self.assertEqual(data["evaluation"]["stage3"]["wrong_moment"], 1)
        self.assertEqual(data["evaluation"]["stage3"]["false_rejection"], 0)
        with self.assertRaises(ValueError):
            assess(labels["n"], dict(no, score=.2))

    def test_rewordings_track_losses_even_when_totals_tie(self):
        good = dict(self.answer, id="q-1")
        bad = dict(self.answer, id="q-2", video_id="other")
        labels = {"q": self.labels[0]}
        result = compare_phrases([{"id": "q-1"}, {"id": "q-2"}], labels,
                                 [good, bad], [dict(good, id="q-2"), dict(bad, id="q-1")])
        self.assertEqual(result["gained"], ["q-2"])
        self.assertEqual(result["lost"], ["q-1"])
        self.assertEqual(result["before"], result["after"])

    def test_rank_metrics_do_not_reward_uniform_score_inflation(self):
        scores = np.array([5., 4., 3., 2., 1., 0.])
        args = (np.array([False, True, True, False, False, False]), ["v"] * 6, np.arange(6))
        result = metrics(scores, *args)
        self.assertEqual(result, metrics(scores + 20, *args))
        self.assertFalse(result["hit_at_1"])
        self.assertEqual(result["precision_at_5"], .4)
        self.assertAlmostEqual(result["average_precision"], .5833)
