"""Stage 4: event order, event extents and refinement from saved vectors."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from videoseek import query
from videoseek.ranking import passing_in_front
from videoseek.rejection import focus_phrase
from videoseek.temporal import parse_temporal


class OrderParsingTests(unittest.TestCase):
    def test_leading_clause(self):
        c = parse_temporal("After kneeling and opening a crate, show the worker upright again.")
        self.assertEqual((c.kind, c.subject, c.anchors, c.boundary),
                         ("after", "worker upright again", ["kneeling", "opening a crate"], "offset"))
        c = parse_temporal("Before the van arrives, find a dog")
        self.assertEqual((c.kind, c.subject, c.anchors, c.boundary), ("before", "dog", ["the van"], "onset"))

    def test_comma_list_stays_in_the_anchor(self):
        c = parse_temporal("After the van, the bus and the bike are gone, show a pedestrian")
        self.assertEqual(c.anchors, ["the van", "the bus", "the bike"])

    def test_there_is_replaced_by_the_place_in_the_subject(self):
        c = parse_temporal("Show a guard walking toward the front desk after someone in green has arrived there")
        self.assertEqual((c.anchors, c.boundary), (["someone in green at the front desk"], "onset"))

    def test_action_before_counts_but_place_does_not(self):
        self.assertEqual(parse_temporal("Find a man before bending over a bag").anchors, ["bending over a bag"])
        self.assertIsNone(parse_temporal("Find a man standing before something large"))

    def test_generic_clothes_are_not_a_checkable_object(self):
        self.assertEqual(focus_phrase("pedestrian wearing dark clothes, by a car", "scene"), "")
        self.assertEqual(focus_phrase("person wearing a purple dress in a hall", "scene"), "purple dress")


class EventExtentTests(unittest.TestCase):
    times = np.arange(12) * .5

    def test_long_event_ends_after_its_peak(self):
        # The strongest frame is early. Later frames still show the event.
        s = np.array([.1, .1, .1, .5, .4, .4, .4, .4, .1, .1, .1, .1])
        self.assertEqual(query._event_extent(self.times, s, 3), [1.5, 3.5])

    def test_separate_repeat_is_not_merged(self):
        s = np.array([.1, .5, .5, .1, .1, .1, .1, .1, .1, .4, .4, .1])
        self.assertEqual(query._event_extent(self.times, s, 1)[1], 1.)


class ClipChoiceTests(unittest.TestCase):
    def make(self, vectors, clips, times):
        return SimpleNamespace(video_ids=["A", "B"], video_idx=np.array(clips), times=np.array(times),
                               embeddings=np.array(vectors), regions=None)

    def test_requested_moment_helps_choose_the_clip(self):
        # A has a slightly better look-alike anchor but nothing like the request.
        index = self.make([[.30], [.1], [.1], [.28], [.1], [.1]], [0, 0, 0, 1, 1, 1], [0., 2., 4.] * 2)
        enc = Mock()
        enc.embed_text.return_value = np.array([1.])
        c = parse_temporal("Find a dog after the van")
        mask, diag = query._anchor_constraint(index, enc, c, np.array([.1, .1, .1, .1, .1, .4]))
        self.assertEqual(diag["chosen_anchor"]["video_id"], "B")
        self.assertEqual(np.flatnonzero(mask).tolist(), [4, 5])

    def test_unchanging_lookalike_cannot_order_a_query(self):
        # Clip A always looks a bit like the van. Only B has one come and go.
        index = self.make([[.29], [.28], [.29], [.28], [.1], [.1]], [0, 0, 0, 1, 1, 1], [0., 2., 4.] * 2)
        enc = Mock()
        enc.embed_text.return_value = np.array([1.])
        c = parse_temporal("Find a dog after the van leaves")
        _, diag = query._anchor_constraint(index, enc, c, np.array([.3, .3, .3, .2, .2, .27]))
        self.assertEqual(diag["chosen_anchor"]["video_id"], "B")

    def test_same_pose_before_the_event_is_excluded(self):
        # The request looks best at t=0, before the event at t=2..3.
        index = self.make([[.1], [.1], [.5], [.45], [.1], [.1]], [0] * 6, np.arange(6.))
        enc = Mock()
        enc.embed_text.return_value = np.array([1.])
        c = parse_temporal("After bending over a bag, show the man upright")
        subject = np.array([.9, .2, .1, .3, .2, .6])
        mask, diag = query._anchor_constraint(index, enc, c, subject)
        self.assertEqual(diag["boundary_s"], 3.)
        self.assertEqual(int(np.argmax(np.where(mask, subject, -1))), 5)


class CrossingTests(unittest.TestCase):
    def test_both_changes_are_needed_in_the_landmark_crop(self):
        # Columns are similarity to the mover and to the landmark.
        base = [.1, .3]
        tiles = np.array([[[.0, .1], base]] * 8, dtype=float)
        tiles[2, 1] = [.3, .3]     # mover arrives, landmark still visible
        tiles[4, 1] = [.3, .1]     # mover hides the landmark
        tiles[6, 1] = [.1, .1]     # landmark hidden by something else
        index = SimpleNamespace(regions={"tiles": tiles}, video_idx=np.zeros(8, int))
        enc = Mock()
        enc.embed_text.side_effect = lambda t: np.array([1., 0.] if t == "tram" else [0., 1.])
        bonus = passing_in_front(index, enc, "tram passing in front of the fountain")
        self.assertEqual(np.flatnonzero(bonus > 1e-9).tolist(), [4])
        self.assertIsNone(passing_in_front(index, enc, "tram parked near the fountain"))


class SavedRefinementTests(unittest.TestCase):
    def test_uses_only_nearby_frames_of_the_clip_on_the_right_side(self):
        full = np.array([[.9], [.5], [.6], [.99]])
        index = SimpleNamespace(video_ids=["A", "B"], dense={
            "full": full, "tiles": np.repeat(full[:, None], 3, axis=1),
            "times": np.array([1.83, 2.17, 2.33, 2.17]), "video_idx": np.array([0, 0, 0, 1])})
        limit = {"fallback": False, "boundary_s": 2., "kind": "after", "margin_s": 0.}
        scores, times = query._saved_window(index, "A", 2., .5, np.array([1.]), limit)
        np.testing.assert_allclose(times, [2.17, 2.33])
        np.testing.assert_allclose(scores, [.5, .6])
        self.assertEqual(len(query._saved_window(index, "A", 2., .5, np.array([1.]), None)[1]), 3)


if __name__ == "__main__":
    unittest.main()
