"""Synthetic tests for the rejection rule and the public output contract."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from videoseek.query import Hit, search
from videoseek.rejection import COLORS, color_variants, decide, focus_phrase
from videoseek.report import build_contact_sheet


def index():
    return SimpleNamespace(video_ids=["inside", "outside"], video_idx=np.array([0, 0, 1]),
                           times=np.array([0., 5., 0.]), regions=None, embeddings=np.eye(3))


def hit(text, mode="scene"):
    return Hit("demo", text, text, "inside", 0., .95, mode)


class RejectionTests(unittest.TestCase):
    def test_wrong_location_despite_strong_scene(self):
        enc = Mock()
        enc.embed_text.return_value = np.array([.25, .24, .30])
        diag = decide(index(), enc, hit("scooter beside a counter"), np.array([.36, .24, .25]))
        enc.embed_text.assert_called_once_with("scooter")
        self.assertEqual(diag["reasons"], ["subject_stronger_elsewhere"])

    def test_later_moment_cannot_rescue_weak_subject(self):
        enc = Mock()
        enc.embed_text.return_value = np.array([.20, .30, .21])
        diag = decide(index(), enc, hit("dog on a rug"), np.array([.32, .24, .25]))
        self.assertIn("weak_subject", diag["reasons"])

    def test_counterfactual_colors_and_tolerance(self):
        enc = Mock()
        enc.embed_text.return_value = np.array([.29, .27, .28])
        for gap, reject in ((.006, False), (.024, True)):
            matrix = np.full((len(COLORS), 3), .28)
            matrix[COLORS.index("green"), 0] += gap
            enc.embed_texts.return_value = matrix
            diag = decide(index(), enc, hit("blue truck by a fence"), np.array([.34, .30, .3]))
            self.assertEqual("competing_color" in diag["reasons"], reject)

    def test_skip_ambiguous_and_background_colors(self):
        self.assertIsNone(color_variants("red or green cup"))
        self.assertIsNone(color_variants(focus_phrase("mug on a blue desk", "scene")))
        self.assertEqual(focus_phrase("person wearing a brown hat near stairs", "scene"), "brown hat")
        self.assertEqual(focus_phrase("person in red bending over", "bend"), "")

    def test_pose_bonus_cannot_rescue_weak_visual(self):
        diag = decide(index(), None, hit("man standing", "stand"), np.array([.18, .30, .35]))
        self.assertEqual(diag["reasons"], ["weak_visual"])

    def test_temporal_fallback_is_rejected(self):
        candidate = hit("person")
        candidate.constraint = {"fallback": True}
        diag = decide(index(), None, candidate, np.array([.38, .23, .27]))
        self.assertEqual(diag["reasons"], ["no_ordered_candidate"])

    def test_exact_negative_schema_and_no_video_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch("videoseek.query.IndexReader") as reader, \
                patch("videoseek.query.ClipEmbedder") as model:
            root = Path(tmp)
            db = reader.return_value
            db.__len__.return_value = 1
            db.meta = {"model": {"image_text_model": "test"}}
            db.video_ids, db.video_idx = ["hall"], np.array([0])
            db.times, db.embeddings, db.regions = np.array([0.]), np.array([[.15, .98]]), None
            model.return_value.embed_text.return_value = np.array([1., 0.])
            src, dst = root / "input.json", root / "results.json"
            src.write_text(json.dumps([{"id": "other", "text": "kangaroo"}]))
            search(tmp, src, dst, verbose=False)
            self.assertEqual(json.loads(dst.read_text()), [{"id": "other", "status": "NOT_FOUND"}])
            db.video_path.assert_not_called()
            with patch("videoseek.report.IndexReader", return_value=db):
                build_contact_sheet(tmp, dst, root / "sheet.jpg")
                db.video_path.assert_not_called()
