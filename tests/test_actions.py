"""Phrase-level regressions for the pose router. No model or footage needed."""
import unittest

from videoseek.ranking import action_kind
from videoseek.temporal import normalise_query


class ActionTests(unittest.TestCase):
    def check_phrases(self, expected, *queries):
        for text in queries:
            with self.subTest(text=text):
                self.assertEqual(action_kind(normalise_query(text)), expected)

    def test_stands_as_a_noun(self):
        self.check_phrases(None, "Table beside the stands", "People in the stands",
                           "Find a person by a fruit stand", "A person near two music stands",
                           "People at the concession stand", "Show a standing desk",
                           "A girl next to standing water", "A giraffe standing in a field")

    def test_standing_person(self):
        self.check_phrases("stand", "An adult stands beside the table",
                           "Find someone standing beside the stands",
                           "The children are on their feet", "A student in blue is upright")

    def test_low_posture(self):
        self.check_phrases("bend", "Someone crouches by the stroller",
                           "A worker leaning down to tie a shoe", "Man leaning forward",
                           "A child picking up a book off the floor", "Crouching near a door")

    def test_arm_extension(self):
        self.check_phrases("reach", "A shopper grabbing a carton",
                           "A woman stretches out her hand", "A man extends his arm",
                           "A girl picking up a cup from a counter", "Someone holds out an arm")

    def test_rise_beats_static_pose(self):
        self.check_phrases("rise", "She gets to her feet", "A boy stood up from the desk",
                           "A man moving from sitting to standing", "A woman rising from a bench",
                           "Someone pushes up out of a chair")

    def test_ambiguous_phrases(self):
        self.check_phrases(None, "A bus picking up passengers", "A runner picking up speed",
                           "The rising sun", "A bend in the road", "A person leaning against a wall",
                           "A man grabbing attention", "A pedestrian walking past a bus stop")
