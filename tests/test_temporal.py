"""Regression tests for query clean-up and order parsing (videoseek/temporal.py).

Run with:  python -m unittest discover -s tests
"""

import unittest

from videoseek.temporal import normalise_query, parse_temporal


class NormaliseQueryTest(unittest.TestCase):
    def test_article_is_removed_as_a_whole_word(self):
        # Before the fix the optional article had no word boundary, so the "a" of
        # "an" was stripped and CLIP was asked about "n orange car".
        cases = {
            "Find an orange car.": "orange car",
            "Show any person waiting": "person waiting",
            "Find a person seated on a bench": "person seated on a bench",
            "Find the indoor waiting area": "indoor waiting area",
            "Show me the white bus": "white bus",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(normalise_query(query), expected)

    def test_words_that_start_with_an_article_are_kept_whole(self):
        cases = {
            "Find another bus": "another bus",
            "Show apples on a table": "apples on a table",
            "Find them walking": "them walking",
            "Show anyone on a bicycle": "anyone on a bicycle",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(normalise_query(query), expected)


class ParseTemporalTest(unittest.TestCase):
    def test_interactions_and_places_are_not_order_constraints(self):
        # Before the fix these became "after a man", "before a large window", ...
        for query in (
            "Find a dog following a man",
            "Show a person following another person across the lot",
            "Find a person standing before a large window",
            "Show the man once more",
            "Find a pedestrian walking left",
        ):
            with self.subTest(query=query):
                self.assertIsNone(parse_temporal(query))

    def test_checkpoint1_query_q05_is_unchanged(self):
        c = parse_temporal(
            "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."
        )
        self.assertIsNotNone(c)
        self.assertEqual(c.kind, "after")
        self.assertEqual(c.subject, "pedestrian walking left across the foreground")
        self.assertEqual(c.anchors, ["the bus", "a bicycle"])
        self.assertEqual(c.margin_s, 2.0)

    def test_after_with_a_plain_noun_is_still_order(self):
        c = parse_temporal("Find someone walking after the car")
        self.assertEqual((c.kind, c.subject, c.anchors), ("after", "someone walking", ["the car"]))

    def test_once_and_before_count_when_the_anchor_is_an_event(self):
        c = parse_temporal("Find someone walking once the bus leaves")
        self.assertEqual((c.kind, c.anchors), ("after", ["the bus"]))
        c = parse_temporal("Show the bus before the cyclist arrives")
        self.assertEqual((c.kind, c.subject, c.anchors), ("before", "bus", ["the cyclist"]))


if __name__ == "__main__":
    unittest.main()
