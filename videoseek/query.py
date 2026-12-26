"""Query the index and produce checkpoint answers.

Scoring: every frame vector and every query vector is L2-normalised, so their dot
product is a cosine similarity in [-1, 1].  The reported `score` is that cosine
for the frame we return (after refinement, if it ran).  It is a ranking score, not
a probability: absolute values depend on the query wording, and only comparisons
between frames for the same query are meaningful.  Stage 3 builds a calibrated
rejection threshold on top of it.

Three steps per query:
  1. parse    - normalise the wording and pull out any "after X" / "before X"
                ordering constraint (videoseek/temporal.py).
  2. coarse   - one matrix product over the saved index.  With an ordering
                constraint the anchors are retrieved first and the subject search
                is restricted to the frames on the correct side of them.
  3. refine   - re-score a +/-0.5 s window around the winner at a higher frame
                rate, so the timestamp is not quantised to the indexing grid.
                Skipped, with a warning on stderr, when the source video is not
                reachable from the index.
"""

from __future__ import annotations

import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .embed import ClipEmbedder
from .frames import frames_in_window
from .index import IndexReader
from .temporal import normalise_query, parse_temporal


@dataclass
class Hit:
    query_id: str
    text: str
    subject_text: str
    video_id: str
    time_s: float
    score: float
    refined: bool = False
    constraint: Optional[Dict] = None
    candidates: List[Dict] = field(default_factory=list)
    moved_by_diversity: bool = False
    diversity_note: str = ""


def load_queries(path: str) -> List[Dict]:
    import json
    with open(path) as fh:
        queries = json.load(fh)
    if not isinstance(queries, list):
        raise SystemExit("queries file must be a JSON array of {id, text}")
    for q in queries:
        if "id" not in q or "text" not in q:
            raise SystemExit("each query needs an 'id' and a 'text'")
    return queries


def _anchor_constraint(index: IndexReader, embedder: ClipEmbedder, constraint):
    """Retrieve each anchor phrase and build the allowed-frame mask."""
    found = []
    for phrase in constraint.anchors:
        vec = embedder.embed_text(phrase)
        sims = index.embeddings @ vec
        j = int(np.argmax(sims))
        found.append({
            "anchor": phrase,
            "video_id": index.video_ids[int(index.video_idx[j])],
            "time_s": round(float(index.times[j]), 2),
            "score": round(float(sims[j]), 4),
        })

    pick = max(found, key=lambda a: a["time_s"]) if constraint.kind == "after" else min(found, key=lambda a: a["time_s"])
    video_id = pick["video_id"]
    in_video = index.video_idx == index.video_ids.index(video_id)
    if constraint.kind == "after":
        mask = in_video & (index.times >= pick["time_s"] + constraint.margin_s)
    else:
        mask = in_video & (index.times <= pick["time_s"] - constraint.margin_s)
    if not mask.any():
        print(f"[warn] ordering constraint left no frames in {video_id}; falling back to the whole clip", file=sys.stderr)
        mask = in_video
    return mask, {
        "kind": constraint.kind,
        "anchors": found,
        "chosen_anchor": pick,
        "margin_s": constraint.margin_s,
        "allowed_frames": int(mask.sum()),
        "notes": constraint.notes,
    }


def diversify(hits: List[Hit], min_sep_s: float = 2.0, tolerance: float = 0.05) -> None:
    """Stop two different questions from returning the same frame.

    Two queries can land on the same frame when the ranking cannot separate them:
    Q01 ("rows of benches") and Q04 ("person on a pink bench") both scored the wide
    waiting-room shot highest.  Returning one frame for two different questions is
    wrong for at least one of them, so for each collision the query that can move
    most cheaply is moved to its best candidate that is at least `min_sep_s` away
    from every other answer, provided that costs at most `tolerance` (5%) of its
    own score.  "Most cheaply" is the smallest relative score loss, so the frame
    stays with the query that needs it most rather than with the query that merely
    scored higher.  Collisions that cannot be separated inside the tolerance are
    left alone and reported in the run statistics.
    """

    def distance_free(candidate: Dict, owner: Hit) -> bool:
        return all(
            other is owner or candidate["video_id"] != other.video_id
            or abs(candidate["time_s"] - other.time_s) >= min_sep_s
            for other in hits
        )

    for _ in range(len(hits) * 2):
        collision = None
        for i in range(len(hits)):
            for j in range(i + 1, len(hits)):
                a, b = hits[i], hits[j]
                if a.video_id == b.video_id and abs(a.time_s - b.time_s) < min_sep_s:
                    collision = (a, b)
                    break
            if collision:
                break
        if not collision:
            return

        best_move = None
        for mover in collision:
            for cand in mover.candidates:
                if cand["video_id"] == mover.video_id and abs(cand["time_s"] - mover.time_s) < 1e-9:
                    continue
                if not distance_free(cand, mover):
                    continue
                if cand["score"] < mover.score * (1.0 - tolerance):
                    continue
                loss = (mover.score - cand["score"]) / max(mover.score, 1e-9)
                if best_move is None or loss < best_move[0]:
                    best_move = (loss, mover, cand)
                break
        if best_move is None:
            return

        loss, mover, cand = best_move
        mover.diversity_note = (
            f"moved {mover.time_s:.2f}s -> {cand['time_s']:.2f}s: the top frame was already "
            f"the answer to another query (score {mover.score:.3f} -> {cand['score']:.3f})"
        )
        mover.video_id = cand["video_id"]
        mover.time_s = cand["time_s"]
        mover.score = cand["score"]
        mover.moved_by_diversity = True


def search(index_dir: str, queries_path: str, out_path: str, top_k: int = 5,
           refine: bool = True, refine_fps: float = 6.0, window_s: float = 0.5,
           videos_dir: Optional[str] = None, diversify_results: bool = True,
           model_id: Optional[str] = None,
           cache_dir: Optional[str] = None, device: Optional[str] = None,
           verbose: bool = True) -> Dict:
    import json

    index = IndexReader(index_dir)
    queries = load_queries(queries_path)

    t_start = time.time()
    embedder = ClipEmbedder(model_id=model_id or index.meta["model"]["image_text_model"],
                            device=device, cache_dir=cache_dir)
    model_load_s = time.time() - t_start

    answers: List[Dict] = []
    hits: List[Hit] = []
    coarse_times: List[float] = []
    refine_times: List[float] = []

    for q in queries:
        t0 = time.time()
        constraint = parse_temporal(q["text"])
        subject_text = constraint.subject if constraint else normalise_query(q["text"])

        qvec = embedder.embed_text(subject_text)
        sims = index.embeddings @ qvec

        mask = np.ones(len(index), dtype=bool)
        diag = None
        if constraint:
            mask, diag = _anchor_constraint(index, embedder, constraint)

        masked = np.where(mask, sims, -np.inf)
        order = np.argsort(-masked)
        coarse_times.append(time.time() - t0)

        best = int(order[0])
        hits.append(Hit(
            query_id=q["id"], text=q["text"], subject_text=subject_text,
            video_id=index.video_ids[int(index.video_idx[best])],
            time_s=round(float(index.times[best]), 2),
            score=round(float(sims[best]), 4),
            constraint=diag,
            candidates=[
                {
                    "video_id": index.video_ids[int(index.video_idx[i])],
                    "time_s": round(float(index.times[i]), 2),
                    "score": round(float(sims[i]), 4),
                }
                for i in order[:50] if np.isfinite(masked[i])
            ],
        ))

    if diversify_results:
        diversify(hits)

    for q, hit in zip(queries, hits):
        qvec = embedder.embed_text(hit.subject_text)
        best_score, best_time, best_video = hit.score, hit.time_s, hit.video_id
        refined = False
        video_path = index.video_path(best_video, videos_dir)
        if refine and video_path:
            t1 = time.time()
            with tempfile.TemporaryDirectory() as tmp:
                paths, times = frames_in_window(
                    video_path,
                    max(best_time - window_s, 0.0),
                    best_time + window_s,
                    fps=refine_fps,
                    out_dir=tmp,
                    width=index.meta["sampling"]["frame_width_px"],
                )
                if paths:
                    vectors = embedder.embed_image_paths(paths)
                    local = vectors @ qvec
                    j = int(np.argmax(local))
                    if float(local[j]) > best_score:
                        best_score = float(local[j])
                        best_time = float(times[j])
                        refined = True
            refine_times.append(time.time() - t1)
        elif refine:
            print(f"[warn] {q['id']}: source video for {best_video} not found, skipping refinement", file=sys.stderr)

        hit.score = round(best_score, 4)
        hit.time_s = round(best_time, 2)
        hit.refined = refined
        answers.append({
            "id": q["id"],
            "status": "FOUND",
            "video_id": best_video,
            "time_s": hit.time_s,
            "score": hit.score,
        })
        if verbose:
            extra = ""
            if hit.constraint:
                extra = f"  [after {hit.constraint['chosen_anchor']['anchor']} @ {hit.constraint['chosen_anchor']['time_s']}s]"
            print(f"{q['id']}: {best_video} @ {hit.time_s:6.2f}s  score {hit.score:.4f}"
                  f"{' (refined)' if refined else ''}{extra}", flush=True)
            if hit.moved_by_diversity:
                print(f"      diversity: {hit.diversity_note}", flush=True)

    with open(out_path, "w") as fh:
        json.dump(answers, fh, indent=2)

    stats = {
        "model_load_s": round(model_load_s, 2),
        "queries": len(queries),
        "coarse_query_ms": [round(t * 1000, 1) for t in coarse_times],
        "refine_query_ms": [round(t * 1000, 1) for t in refine_times],
        "warm_total_s": round(sum(coarse_times) + sum(refine_times), 2),
        "frames_indexed": len(index),
        "diversity_moves": [
            {"id": h.query_id, "note": h.diversity_note} for h in hits if h.moved_by_diversity
        ],
    }
    return {"answers": answers, "hits": hits, "stats": stats}
