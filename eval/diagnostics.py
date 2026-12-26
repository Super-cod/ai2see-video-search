"""Measure changes under rewording and drop one action cue at a time."""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.score import in_window, keyed, score
from videoseek.embed import ClipEmbedder
from videoseek.index import IndexReader
from videoseek.query import load_queries
from videoseek.ranking import action_kind, rank
from videoseek.temporal import normalise_query, parse_temporal


def compare_phrases(phrases, labels, before, after):
    # IDs such as Q06-1 link rewordings to the original window only in evaluation.
    windows = [dict(labels[q["id"].rsplit("-", 1)[0]], id=q["id"]) for q in phrases]
    a = keyed(score(windows, before)["details"])
    b = keyed(score(windows, after)["details"])
    return {
        "count": len(a),
        "before": sum(row["in_window"] for row in a.values()),
        "after": sum(row["in_window"] for row in b.values()),
        "gained": [q for q in a if not a[q]["in_window"] and b[q]["in_window"]],
        "lost": [q for q in a if a[q]["in_window"] and not b[q]["in_window"]],
        "still_missed": [q for q in a if not a[q]["in_window"] and not b[q]["in_window"]],
    }


def ablate(index, encoder, questions, labels):
    """Only unordered actions use all these cues and skip refinement."""
    variants = {"full": {}, "no_pose": {"use_pose": False},
                "no_color": {"use_color": False}, "no_smoothing": {"use_smoothing": False}}
    results = {}
    for q in questions:
        text = normalise_query(q["text"])
        if parse_temporal(q["text"]) or not action_kind(text):
            continue
        vec = encoder.embed_text(text)
        rows = results[q["id"]] = {}
        for name, opts in variants.items():
            scores, mode = rank(index, vec, text, **opts)
            if mode in ("global", "scene"):
                raise ValueError("expected an index with pose and region features")
            i = int(np.argmax(scores))
            video = index.video_ids[index.video_idx[i]]
            t = float(index.times[i])
            rows[name] = {"video_id": video, "time_s": t,
                          "in_window": in_window(labels[q["id"]], video, t)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/stage2"))
    args = parser.parse_args()
    labels = keyed(json.loads(Path("eval/stage2_windows.json").read_text()))
    phrases = load_queries("eval/paraphrases.json")
    before, after = [json.loads((args.out / f"paraphrases-{v}.json").read_text())
                     for v in ("before", "after")]
    index = IndexReader(args.index)
    encoder = ClipEmbedder(index.meta["model"]["image_text_model"])
    results = {"paraphrases": compare_phrases(phrases, labels, before, after),
               "actions": ablate(index, encoder, load_queries("reports/stage2/queries.json"), labels)}
    (args.out / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
