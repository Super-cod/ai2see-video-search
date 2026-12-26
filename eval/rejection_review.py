"""Audit the frozen Stage 3 gate on review examples, before timestamp refinement."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from videoseek.embed import ClipEmbedder
from videoseek.index import IndexReader
from videoseek.query import Hit, load_queries
from videoseek.ranking import rank
from videoseek.rejection import decide
from videoseek.temporal import normalise_query


# Reconstructed wording, separate from the external reviewer's full set.
PROMPTS = [
    "Find a dog in the waiting room.",
    "Find a motorcycle in the parking lot.",
    "Find a volleyball net in the gym.",
    "Find the blue SUV in the parking lot.",
    "Find the red bleachers in the gym.",
    "Find a person standing next to a dog in the waiting room.",
]


def subset(index, videos):
    """Keep original row order and clip IDs. Only the selected frames can score."""
    keep = np.isin(index.video_idx, [index.video_ids.index(v) for v in videos])
    view = copy.copy(index)
    view.embeddings = index.embeddings[keep]
    view.video_idx = index.video_idx[keep]
    view.times = index.times[keep]
    view.regions = {key: array[keep] for key, array in index.regions.items()}
    return view


def probe(index, encoder, qid, text):
    subject = normalise_query(text)
    vec = encoder.embed_text(subject)
    scores, mode = rank(index, vec, subject)
    i = int(np.argmax(scores))
    hit = Hit(qid, text, subject, index.video_ids[index.video_idx[i]],
              float(index.times[i]), float(scores[i]), mode)
    diag = decide(index, encoder, hit, vec)
    return dict(diag, text=text, mode=mode, status="NOT_FOUND" if diag["reasons"] else "FOUND",
                clips=[index.video_ids[k] for k in np.unique(index.video_idx)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = IndexReader(args.index)
    encoder = ClipEmbedder(index.meta["model"]["image_text_model"])
    cyclist = next(q["text"] for q in load_queries("queries.json") if q["id"] == "Q14")
    views = [index, subset(index, ["V1", "V3", "V4"]), subset(index, ["V3"])]
    result = {
        "archive_check": [probe(v, encoder, "Q14", cyclist) for v in views],
        "examples": [probe(index, encoder, f"P{i}", t) for i, t in enumerate(PROMPTS, 1)],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
