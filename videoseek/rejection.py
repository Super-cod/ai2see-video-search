"""Check visual evidence on the fixed index grid before local refinement."""
import re

import numpy as np

from .ranking import scene_score

# Heuristic operating point for this CLIP model. See notes/stage3-findings.md.
MIN_VISUAL = 0.230
MAX_SUBJECT_GAP = 0.015
MAX_COLOR_GAP = 0.012
WINDOW_S = 1.0
COLORS = "red green blue yellow white black orange pink brown gray".split()
_BOUNDARY = re.compile(
    r"\s+(?:on|in|near|at|by|with|beside|behind|between|along|across|under|over|"
    r"next to|outside|inside|against|from|through|crossing|passing|driving|riding|parked|"
    r"moving|walking|running|resting|lying|sitting|standing|wearing)\b|[,;.]"
)
_HUMAN = re.compile(r"\b(?:person|someone|people|man|woman|child|pedestrian|customer|student)\b")


# "dark clothes" names no object that a wide view can confirm or deny.
_GENERIC_WEAR = re.compile(r"\b(?:clothes|clothing|outfit|attire)$")


def focus_phrase(text, mode):
    """Extract a simple foreground phrase, avoiding generic human subjects."""
    if mode not in ("scene", "global", "crossing"):
        # Individual pose queries often have a stronger scene match elsewhere.
        return ""
    text = " ".join(text.lower().split())
    phrase = _BOUNDARY.split(text, 1)[0]
    if _HUMAN.search(phrase):
        if " wearing " not in text:
            return ""
        phrase = _BOUNDARY.split(text.split(" wearing ", 1)[1], 1)[0]
        if _GENERIC_WEAR.search(phrase):
            return ""
    return re.sub(r"^(?:an?|the) ", "", phrase).strip()


def color_variants(phrase):
    """Compare only one explicit color with a following noun."""
    words = phrase.split()
    indexes = [i for i, w in enumerate(words) if w in COLORS]
    if len(indexes) != 1 or indexes[0] == len(words) - 1 or "or" in words:
        return None
    pos = indexes[0]
    noun = " ".join(words[pos + 1:])
    return words[pos], [c + " " + noun for c in COLORS]


def visual(index, vector):
    full = index.embeddings @ vector
    if isinstance(index.regions, dict):
        return scene_score(full, index.regions["tiles"] @ vector)
    return full


def decide(index, encoder, hit, vector):
    """Return diagnostics separately from the public answer schema."""
    clip = index.video_ids.index(hit.video_id)
    local = (index.video_idx == clip) & (abs(index.times - hit.time_s) <= WINDOW_S)
    reasons = []
    data = {"id": hit.query_id, "candidate": hit.video_id, "grid_s": hit.time_s,
            "reasons": reasons}
    if hit.constraint and hit.constraint["fallback"]:
        reasons.append("no_ordered_candidate")
    strength = float(visual(index, vector)[local].max())
    data["visual"] = round(strength, 5)
    if strength < MIN_VISUAL:
        reasons.append("weak_visual")

    phrase = focus_phrase(hit.subject_text, hit.mode)
    if phrase and phrase != hit.subject_text.lower():
        scores = visual(index, encoder.embed_text(phrase))
        support = float(scores[local].max())
        gap = float(scores.max()) - support
        data.update(subject=phrase, subject_local=round(support, 5),
                    subject_gap=round(gap, 5))
        if support < MIN_VISUAL:
            reasons.append("weak_subject")
        if gap > MAX_SUBJECT_GAP:
            reasons.append("subject_stronger_elsewhere")

    variants = color_variants(phrase)
    if variants:
        requested, prompts = variants
        vectors = encoder.embed_texts(prompts)
        peaks = [float(visual(index, v)[local].max()) for v in vectors]
        gap = max(peaks) - peaks[COLORS.index(requested)]
        data.update(requested_color=requested, best_color=COLORS[int(np.argmax(peaks))],
                    color_gap=round(gap, 5))
        if gap > MAX_COLOR_GAP:
            reasons.append("competing_color")
    return data
