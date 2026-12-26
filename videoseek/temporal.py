"""Temporal constraints in a query ("... after the bus and bicycle are gone").

A pure CLIP baseline has no notion of order: it scores each frame on its own, so a
query that says "after X" is answered with whichever frame best matches the words,
not the frame that comes after X happened.  This module extracts the ordering
constraint with a small set of rules, so the retriever can restrict the search to
the part of the clip that satisfies it.

What is supported (deliberately narrow, and reported honestly in the run log):
  * one ordering word: "after", or "once" / "before" when the anchor is an event
    ("once the bus leaves", "before the bus arrives"); "following" is not an
    ordering word, because "a dog following a man" is an interaction
  * the anchor may name several things ("the bus and bicycle"), which are split
    on "and" and each retrieved separately; the constraint is then the latest
    anchor for "after" and the earliest anchor for "before"
  * trailing state phrases such as "are gone", "have left", "disappears" are
    treated as "the object is no longer present", implemented as a safety margin
    after the anchor's best frame (see ANCHOR_MARGIN_S)

An unmatched query uses plain semantic search. Nested clauses, "while",
"during" and counting have no explicit support and may be misinterpreted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

ANCHOR_MARGIN_S = 2.0

_ORDER_PATTERNS = (
    ("after", re.compile(r"^(?P<subject>.+?)\s+(?P<word>after|once)\s+(?P<anchor>.+)$", re.I)),
    ("before", re.compile(r"^(?P<subject>.+?)\s+(?P<word>before)\s+(?P<anchor>.+)$", re.I)),
)

# Bare "after" can describe pursuit or a location. Explicit event clauses
# take precedence over the pursuit heuristic.
_PURSUIT = re.compile(r"\b(?:run|runs|running|ran|chase|chasing|go|goes|going|went|dash|dashing|racing|looking|looks)$", re.I)
_EVENT_SUFFIXES = (
    "arrives", "arrive", "has arrived", "have arrived", "appears", "appear",
    "has appeared", "have appeared", "enters", "enter", "comes in", "come in",
    "pulls in", "pull in", "stops", "stop", "starts", "start", "opens", "open",
    "closes", "close", "sits down", "sit down", "stands up", "stand up",
)
_EVENT_WORDS = ("once", "before")

_STATE_SUFFIXES = (
    "are gone", "is gone", "have gone", "has gone", "are no longer visible",
    "is no longer visible", "have left", "has left", "leaves the scene",
    "leave the scene", "leaves", "disappears", "has disappeared", "have disappeared",
    "passes", "has passed", "have passed", "are out of frame", "is out of frame",
)

# The article must end at a word boundary: without `\b`, "Find an orange car"
# lost the "a" of "an" and became "n orange car".
_LEAD = re.compile(r"^(?:find|show|locate|display|get|search for|look for)\s+(?:me\s+)?(?:(?:the|an|any|a)\b\s*)?", re.I)


@dataclass
class TemporalConstraint:
    kind: str                      # "after" | "before"
    subject: str
    anchors: List[str]
    margin_s: float = 0.0
    notes: List[str] = field(default_factory=list)


def normalise_query(text: str) -> str:
    """Drop the instruction verb so the text reads like a description of the moment."""
    out = _LEAD.sub("", text.strip())
    return out.strip().rstrip(".")


def parse_temporal(text: str) -> Optional[TemporalConstraint]:
    raw = normalise_query(text)
    for kind, pattern in _ORDER_PATTERNS:
        m = pattern.match(raw)
        if not m:
            continue
        subject = m.group("subject").strip(" ,")
        anchor_text = m.group("anchor").strip(" .")
        notes = []
        lowered = anchor_text.lower()
        if re.search(r"\bbus stop$", lowered):
            continue
        suffix = next((s for s in _STATE_SUFFIXES + _EVENT_SUFFIXES
                       if lowered.endswith(" " + s)), None)
        if suffix is None and (m.group("word").lower() in _EVENT_WORDS or _PURSUIT.search(subject)):
            continue
        margin = 0.0
        if suffix:
            anchor_text = anchor_text[:-len(suffix)].strip(" ,")
            if kind == "after" and suffix in _STATE_SUFFIXES:
                margin = ANCHOR_MARGIN_S
                notes.append(f"departure phrase '{suffix}' uses a {margin}s margin")
        parts = [p.strip(" ,") for p in re.split(r"\s+and\s+|\s*,\s*", anchor_text) if p.strip(" ,")]
        anchors = [p if p.split()[:1] and p.split()[0].lower() in ("a", "an", "the") else f"a {p}" for p in parts]
        if subject and anchors:
            return TemporalConstraint(kind=kind, subject=subject, anchors=anchors, margin_s=margin, notes=notes)
    return None
