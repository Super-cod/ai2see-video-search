"""Stage 2 ranking. All evidence comes from the index and the query text."""
import re

import numpy as np


_ACTOR = re.compile(
    r"\b(?:person|people|somebody|someone|anyone|individuals?|he|she|they|"
    r"(?:wo)?m[ae]n|boys?|girls?|child(?:ren)?|kids?|adults?|guys?|lad(?:y|ies)|"
    r"students?|workers?|shoppers?|pedestrians?|customers?|players?|passengers?|"
    r"visitors?|employees?|staff|officers?|guards?|wearing|dressed)\b"
)
_RISE = re.compile(
    r"\b(?:(?:get(?:s|ting)?|got|stand(?:s|ing)?|stood) up|rises?|rising|rose (?:up|from)|"
    r"(?:get(?:s|ting)?|got) to (?:his|her|their) feet|"
    r"(?:seated|sitting) to (?:a )?standing|push(?:es|ing)? up (?:out of|from))\b"
)
_BEND = re.compile(
    r"\b(?:bend(?:s|ing)?|bent|stoop(?:s|ed|ing)?|crouch(?:es|ed|ing)?|"
    r"lean(?:s|ed|ing)? (?:down|over|forward))\b"
)
_REACH = re.compile(
    r"\b(?:reach(?:es|ed|ing)?|(?:extend(?:s|ed|ing)?|stretch(?:es|ed|ing)?(?: out)?|"
    r"hold(?:s|ing)? out) (?:(?:an?|the|his|her|their|one) )?(?:hand|arm)s?)\b"
)
_PICK = re.compile(r"\b(?:pick(?:s|ed|ing)? up|grab(?:s|bed|bing)?)\b(?! (?:speed|attention|passengers)\b)")
_STAND = re.compile(r"\b(?:stands?|standing|stood|upright|on (?:his|her|their) feet)\b")


def action_kind(text):
    """Choose a pose proxy. Preserve the original wording for CLIP."""
    text = " ".join(text.casefold().split())
    # Accept short verb-led captions too. A person detector cannot score
    # the posture of a giraffe or the geometry of a bend in a road.
    if not _ACTOR.search(text) and not re.match(
            r"^(?:bending|stooping|crouching|leaning|reaching|grabbing|picking up|"
            r"getting up|standing (?:by|near|beside|in|on|to|up))\b", text):
        return None
    if _BEND.search(text):
        return "bend"
    if _RISE.search(text):
        return "rise"
    if _REACH.search(text):
        return "reach"
    pick = _PICK.search(text)
    if pick:
        # An object on a counter may require only arm extension.
        low = re.search(r"\b(?:floor|ground)\b", text[pick.end():])
        return "bend" if low else "reach"
    for match in _STAND.finditer(text):
        word = match.group()
        if word in ("stand", "stands"):
            # Skip noun phrases like "the stands" or "by two music stands".
            prefix = text[:match.start()]
            noun = re.search(r"\b(?:(?:the|an?|one|two|some|several|\d+) (?:\w+ )?|"
                             r"(?:in|by|beside|near|at|of|behind) )$", prefix)
            if noun and not _ACTOR.search(noun.group()):
                continue
        if word == "standing" and re.match(r" (?:desk|water|lamp|fan)s?\b", text[match.end():]):
            continue
        return "stand"
    return None


def unit(x):
    return np.clip(x, 0., 1.)


def garment(text, rgb):
    """Weak color evidence from the upper body, independent of shoe/bag colors."""
    match = re.search(r"\b(?:in|wearing|with)\s+(?:an? )?(light |dark )?"
                      r"(red|blue|green|black|white)\b", text, re.I)
    if not match:
        return np.zeros(rgb.shape[:-1])
    shade, color = match.groups()
    color = color.lower()
    gray = rgb.mean(-1)
    if color == "black":
        return unit(1 - gray/80)
    if color == "white":
        return unit((rgb.min(-1)-100)/100)
    primary = rgb[..., ("red", "green", "blue").index(color)]
    value = unit((primary-gray)/12)
    if shade and shade.lower().strip() == "light":
        value *= unit(gray/100)
    return value


def neighbors(index, x, shoulder, height):
    """Local correspondence by position. Never match across a clip boundary."""
    n = len(x)
    result = []
    step = max(1, int(round(index.meta["sampling"]["fps"])))
    rows = np.arange(n)[:, None]
    for direction in (-1, 1):
        other = np.clip(rows[:, 0]+step*direction, 0, n-1)
        same = (index.video_idx[other] == index.video_idx) & (other != rows[:, 0])
        dx = x[:, :, None] - x[other, None, :]
        dy = shoulder[:, :, None] - shoulder[other, None, :]
        d = np.hypot(2*dx, dy)
        d = np.where(height[other, None, :] > 0, d, np.inf)
        j = d.argmin(-1)
        found = same[:, None] & (d.min(-1) < .65*height)
        result.append((x[other[:, None], j], shoulder[other[:, None], j], found))
    return result


def posture(index, kind, text):
    r = index.regions
    boxes, joints = r["boxes"], r["joints"]
    x = (boxes[..., 0] + boxes[..., 2])/2
    height = boxes[..., 3] - boxes[..., 1]
    h = np.maximum(height, .01)
    shoulders = joints[:, :, 5:7, 1].mean(-1)
    hips = joints[:, :, 11:13, 1].mean(-1)
    wrists = joints[:, :, 9:11, 1]
    torso = (hips-shoulders)/h
    if kind == "bend":
        # Forward flexion shortens the vertical torso and lowers the head/hands.
        head = unit(((joints[:, :, 0, 1]-shoulders)/h + .02)/.15)
        low = unit((wrists.max(-1)-hips)/h/.25)
        compressed = unit((.28-torso)/.18)
        pose = low * (.55*head + .45*compressed)
    elif kind == "reach":
        # Include downward reaches. Both axes use fractional frame coordinates.
        arm = joints[:, :, 9:11, :2] - joints[:, :, 5:7, :2]
        extent = np.linalg.norm(arm, axis=-1) / h[..., None]
        pose = unit((extent.max(-1)-.20)/.25)
    else:
        (x0, y0, prev), (x1, y1, nxt) = neighbors(index, x, shoulders, height)
        if kind == "rise":
            # Upward change through the current frame, rather than a standing pose.
            up = unit((y0-y1)/h/.35)
            between = unit(np.minimum(y0-shoulders, shoulders-y1)/h/.08)
            pose = up * between * prev * nxt
        else:
            stable = unit(1-(abs(x0-x)+abs(x1-x))/h/.35)*prev*nxt
            upright = unit((torso-.12)/.12)
            pose = .5*stable + .5*upright
            side = re.search(r"\b(left|right) of\b", text, re.I)
            if side:
                # Approximate frame-side prior. CLIP provides the landmark context.
                sign = 1 if side.group(1).lower() == "right" else -1
                pose *= unit(.5 + sign*(x-.5)*5)
    # Discount tiny, unstable detections.
    return pose*unit(height/.10)


def scene_score(full, tile_scores):
    return .65*full + .35*tile_scores.max(axis=1)


_FRONT = re.compile(
    r"^(?P<mover>.+?) (?:cross|pass|mov|driv|walk|rid|roll|travel|go)\w* (?:by |past )?"
    r"in front of (?P<landmark>[^,]+)", re.I)


def passing_in_front(index, encoder, text):
    """Evidence that a mover hides a landmark, from change over time.

    In the crop that normally shows the landmark, the mover's similarity must
    rise above its clip median while the landmark's falls below its own. The
    smaller of the two changes counts, so neither one alone is enough.
    Returns None for text without this relation.
    """
    m = _FRONT.search(text)
    if not m or not isinstance(index.regions, dict):
        return None
    mover = index.regions["tiles"] @ encoder.embed_text(m.group("mover"))
    landmark = index.regions["tiles"] @ encoder.embed_text(m.group("landmark"))
    bonus = np.zeros(len(mover))
    for v in np.unique(index.video_idx):
        rows = index.video_idx == v
        usual = np.median(landmark[rows], axis=0)
        home = int(np.argmax(usual))
        rise = mover[rows, home] - np.median(mover[rows, home])
        drop = usual[home] - landmark[rows, home]
        bonus[rows] = np.maximum(np.minimum(rise, drop), 0.)
    return bonus


def smooth(scores, video_idx):
    """Attenuate one-frame pose spikes with a [1,2,1] filter within each clip."""
    total = 2.0 * scores
    weight = np.full(len(scores), 2.)
    same = video_idx[1:] == video_idx[:-1]
    total[1:] += scores[:-1]*same
    total[:-1] += scores[1:]*same
    weight[1:] += same
    weight[:-1] += same
    return total / weight


def rank(index, vector, text, *, use_pose=True, use_color=True, use_smoothing=True):
    """Keyword switches let offline evaluation remove one cue at a time."""
    full = index.embeddings @ vector
    r = index.regions
    if not isinstance(r, dict):
        return full, "global"
    tiles = r["tiles"] @ vector
    scene = scene_score(full, tiles)
    kind = action_kind(text)
    if not kind:
        return scene, "scene"
    crop = r["people"] @ vector
    visual = .40*full[:, None] + .25*tiles.max(1)[:, None] + .35*crop
    # Bind all attributes to the same detection before taking a maximum.
    actor = visual
    if use_pose:
        actor = actor + .10*posture(index, kind, text)
    if use_color:
        actor = actor + .04*garment(text, r["rgb"])
    valid = r["boxes"][..., 3] > r["boxes"][..., 1]
    best = np.where(valid, actor, -np.inf).max(axis=1)
    scores = np.where(valid.any(axis=1), best, scene)
    # A rise is a brief transition with its own before/after measurement.
    if use_smoothing and kind != "rise":
        scores = smooth(scores, index.video_idx)
    return scores, kind
