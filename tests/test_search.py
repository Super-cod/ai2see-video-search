"""Search logic tests using controlled similarities, without model weights."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from videoseek import query
from videoseek.temporal import parse_temporal


class SearchTests(unittest.TestCase):
    def run_search(self, text, times, local_times=(), refine=True):
        with tempfile.TemporaryDirectory() as tmp, patch.object(query, "IndexReader") as reader, \
                patch.object(query, "ClipEmbedder") as model, patch.object(query, "frames_in_window") as window:
            index = reader.return_value
            index.meta = {"model": {"image_text_model": "fake"}, "sampling": {"frame_width_px": 640}}
            index.video_ids = ["v"]
            index.video_idx = np.zeros(2, dtype=int)
            index.times = np.array(times)
            index.embeddings = np.array([[1., 0.], [0., .8]])
            index.__len__.return_value = 2
            index.video_path.return_value = "v.mp4"
            encoder = model.return_value
            encoder.embed_text.side_effect = lambda s: np.array([1., 0.] if s == "the bus" else [0., 1.])
            window.return_value = (list(local_times), list(local_times))
            encoder.embed_image_paths.side_effect = lambda paths: np.array([[0., .99] for _ in paths])
            inp = Path(tmp) / "q.json"
            inp.write_text(json.dumps([{"id": "x", "text": text}]))
            result = query.search(tmp, inp, Path(tmp) / "out.json", refine=refine, verbose=False)
            return result["answers"][0]["time_s"], encoder.embed_text.call_count

    def test_subject_encoded_once(self):
        self.assertEqual(self.run_search("Find a person", [0., 2.], refine=False), (2., 1))

    def test_after_margin_survives_refinement(self):
        self.assertEqual(self.run_search("Find a person after the bus leaves", [1., 3.], [2.7, 3.1])[0], 3.1)

    def test_before_boundary_survives_refinement(self):
        self.assertEqual(self.run_search("Find a person before the bus arrives", [3.2, 3.], [3.2, 3.3])[0], 3.)

    def test_place_name(self):
        self.assertIsNone(parse_temporal("Find someone standing before a bus stop"))

    def test_complete_word(self):
        self.assertIsNone(parse_temporal("Find someone standing before a baseball backstop"))

    def test_anchors_share_one_video_timeline(self):
        # Clip A has the strongest bus at 15s, clip B has stronger joint evidence.
        # Taking the latest global peak would incorrectly return A.
        index = Mock()
        index.video_ids = ["A", "B"]
        index.video_idx = np.array([0, 0, 1, 1, 1])
        index.times = np.array([15., 20., 1., 4., 6.])
        index.embeddings = np.array([[1., 0.], [.1, .1], [.9, .1], [0., 1.], [0., 0.]])
        model = Mock()
        model.embed_text.side_effect = [np.array([1., 0.]), np.array([0., 1.])]
        constraint = parse_temporal("Find a person after the bus and bicycle are gone")
        mask, diag = query._anchor_constraint(index, model, constraint, np.zeros(5))
        self.assertEqual({a["video_id"] for a in diag["anchors"]}, {"B"})
        self.assertEqual(np.flatnonzero(mask).tolist(), [4])
        self.assertFalse(diag["fallback"])

    def test_independent_queries_can_share_best_frame(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(query, "IndexReader") as reader, \
                patch.object(query, "ClipEmbedder") as model:
            index = reader.return_value
            index.meta = {"model": {"image_text_model": "fake"}}
            index.video_ids = ["hall"]
            index.video_idx = np.array([0, 0])
            index.times = np.array([1., 5.])
            index.embeddings = np.array([[1., 0.], [.98, .2]])
            index.__len__.return_value = 2
            model.return_value.embed_text.return_value = np.array([1., 0.])
            inp = Path(tmp) / "q.json"
            inp.write_text(json.dumps([{"id": "x", "text": "a bench"}, {"id": "y", "text": "a seat"}]))
            result = query.search(tmp, inp, Path(tmp) / "out.json", refine=False, verbose=False)
            self.assertEqual([a["time_s"] for a in result["answers"]], [1., 1.])

    def test_weak_clip_with_room_after_anchor_cannot_displace_strong_clip(self):
        index = Mock()
        index.video_ids = ["strong", "weak"]
        index.video_idx = np.array([0, 0, 1, 1])
        index.times = np.array([0., 5., 0., 5.])
        index.embeddings = np.array([[0.], [1.], [.1], [0.]])
        model = Mock()
        model.embed_text.return_value = np.array([1.])
        c = parse_temporal("Find a person after the bus leaves")
        mask, diag = query._anchor_constraint(index, model, c, np.zeros(4))
        self.assertEqual(diag["chosen_anchor"]["video_id"], "strong")
        self.assertTrue(diag["fallback"])
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 1])

    def test_close_event_is_valid_for_plain_after(self):
        t, _ = self.run_search("Find someone after the bus arrives", [3., 3.5], [3., 3.25])
        self.assertEqual(t, 3.25)

    def test_pursuit_and_location_are_not_order_queries(self):
        for text in ("Find a dog running after a ball", "Find a car after the bus stop"):
            with self.subTest(text=text):
                self.assertIsNone(parse_temporal(text))

    def test_explicit_event_after_motion_is_still_temporal(self):
        c = parse_temporal("Find a dog running after the bus leaves")
        self.assertEqual(c.anchors, ["the bus"])
        self.assertEqual(c.margin_s, 2.)
        self.assertEqual(parse_temporal("Find a car before a bus arrives").margin_s, 0.)
