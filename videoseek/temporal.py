"""Temporal constraints in a query ("... after the bus and bicycle are gone").

A pure CLIP baseline has no notion of order: it scores each frame on its own, so a
query that says "after X" is answered with whichever frame best matches the words,
not the frame that comes after X happened.  This module extracts the ordering
constraint with a small set of rules, so the retriever can restrict the search to
the part of the clip that satisfies it.

What is supported (deliberately narrow, and reported honestly in the run log):
  * one ordering word: "after" / "following" / "once"  or  "before"
  * the anchor may name several things ("the bus and bicycle"), which are split
    on "and" and each retrieved separately; the constraint is then the latest
    anchor for "after" and the earliest anchor for "before"
  * trailing state phrases such as "are gone", "have left", "disappears" are
    treated as "the object is no longer present", implemented as a safety margin
    after the anchor's best frame (see ANCHOR_MARGIN_S)

Anything else (nested clauses, "while", "during", counting) is left alone and the
query is answered by plain semantic search, with a note in the diagnostics.
Stage 4 replaces this with a fuller event-graph treatment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

ANCHOR_MARGIN_S = 2.0

_ORDER_PATTERNS = (
    ("after", re.compile(r"^(?P<subject>.+?)\s+(?:after|following|once)\s+(?P<anchor>.+)$", re.I)),
    ("before", re.compile(r"^(?P<subject>.+?)\s+before\s+(?P<anchor>.+)$", re.I)),
)

_STATE_SUFFIXES = (
    "are gone", "is gone", "have gone", "has gone", "are no longer visible",
    "is no longer visible", "have left", "has left", "leaves the scene",
    "leave the scene", "leaves", "disappears", "has disappeared", "have disappeared",
    "passes", "has passed", "have passed", "are out of frame", "is out of frame",
)

_LEAD = re.compile(r"^(?:find|show|locate|display|get|search for|look for)\s+(?:me\s+)?(?:the|a|an|any)?\s*", re.I)


@dataclass
class TemporalConstraint:
    kind: str                      # "after" | "before"
    subject: str
    anchors: List[str]
    margin_s: float = ANCHOR_MARGIN_S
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
        for suffix in _STATE_SUFFIXES:
            if lowered.endswith(suffix):
                anchor_text = anchor_text[: -len(suffix)].strip(" ,")
                notes.append(f"read '{suffix}' as 'the anchor is no longer present' -> +{ANCHOR_MARGIN_S}s margin")
                break
        parts = [p.strip(" ,") for p in re.split(r"\s+and\s+|\s*,\s*", anchor_text) if p.strip(" ,")]
        anchors = [p if p.split()[:1] and p.split()[0].lower() in ("a", "an", "the") else f"a {p}" for p in parts]
        if subject and anchors:
            return TemporalConstraint(kind=kind, subject=subject, anchors=anchors, notes=notes)
    return None
