"""Controlled regressions for the Stage 2 interaction ranker."""
import unittest
from types import SimpleNamespace

import numpy as np

from videoseek.ranking import action_kind, neighbors, rank, smooth


def example():
    # The scene with a black coat and luggage wins on global cosine alone.
    frames = np.array([[.32, .95], [.28, .96]])
    parts = {
        "tiles": np.repeat(frames[:, None], 3, axis=1),
        "people": np.repeat(frames[:, None], 2, axis=1),
        "boxes": np.tile([.3, .2, .6, .8], (2, 2, 1)),
        "joints": np.zeros((2, 2, 17, 3)),
        "rgb": np.zeros((2, 2, 3)),
    }
    j = parts["joints"]
    j[:, :, 0, 1] = .25
    j[:, :, 5:7, 1] = .30
    j[:, :, 11:13, 1] = .50
    j[:, :, 9:11, 1] = .50
    return SimpleNamespace(embeddings=frames, regions=parts, video_idx=np.array([0, 1]))


class DetailTests(unittest.TestCase):
    def test_bending_person_beats_upright_distractor(self):
        idx = example()
        joints = idx.regions["joints"]
        joints[1, 0, 5:7, 1] = .47
        joints[1, 0, 0, 1] = .57
        joints[1, 0, 9:11, 1] = .70
        vec = np.array([1., 0.])
        self.assertEqual(int(np.argmax(idx.embeddings @ vec)), 0)
        scores, mode = rank(idx, vec, "a person bending over luggage")
        self.assertEqual(mode, "bend")
        self.assertEqual(int(np.argmax(scores)), 1)
        without_pose, mode = rank(idx, vec, "someone crouching over luggage", use_pose=False)
        self.assertEqual(mode, "bend")
        self.assertEqual(int(np.argmax(without_pose)), 0)
        with_pose, _ = rank(idx, vec, "someone crouching over luggage")
        np.testing.assert_allclose(with_pose, scores)

    def test_no_pose_bonus_from_another_person(self):
        idx = example()
        # One person lowers their head, the other only lowers their hands.
        j = idx.regions["joints"]
        j[1, 0, 0, 1] = .6
        j[1, 1, 9:11, 1] = .7
        scores, _ = rank(idx, np.array([1., 0.]), "a person bending down")
        self.assertEqual(int(np.argmax(scores)), 0)

    def test_empty_detections_use_scene(self):
        idx = example()
        idx.regions["boxes"][:] = 0.
        scores, _ = rank(idx, np.array([1., 0.]), "a person bending down")
        np.testing.assert_allclose(scores, idx.embeddings[:, 0])

    def test_neighbors_do_not_cross_clip_boundaries(self):
        idx = SimpleNamespace(video_idx=np.array([0, 1]), meta={"sampling": {"fps": 1}})
        x = np.ones((2, 1)) * .5
        for _, _, valid in neighbors(idx, x, x, x):
            self.assertFalse(valid.any())

    def test_smoothing_respects_cut_and_suppresses_isolated_spike(self):
        scores = np.array([.1, 0., .6, 0., .1, .9, .9])
        filtered = smooth(scores, np.array([0, 0, 0, 0, 0, 1, 1]))
        self.assertAlmostEqual(filtered[2], .3)
        self.assertAlmostEqual(filtered[0], filtered[4])
        self.assertAlmostEqual(filtered[5], .9)

    def test_motion_phrase_precedes_static_pose(self):
        self.assertEqual(action_kind("student standing up from a seat"), "rise")
        self.assertEqual(action_kind("student standing by a seat"), "stand")
        self.assertIsNone(action_kind("an orange bag on a chair"))
