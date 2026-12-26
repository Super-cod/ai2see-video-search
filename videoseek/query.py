"""Search saved scene and interaction vectors.

Ordinary queries use the same whole-frame / tile formula on the index and
during local refinement. Pose queries stay on the index grid: a new global
cosine cannot be compared to a score that also includes posture and color.
The returned score is a ranking statistic, not a calibrated probability.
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
from .ranking import rank, scene_score
from .rejection import decide
from .regions import detail_views
from PIL import Image
from .temporal import normalise_query, parse_temporal


@dataclass
class Hit:
    query_id: str
    text: str
    subject_text: str
    video_id: str
    time_s: float
    score: float
    mode: str = "global"
    refined: bool = False
    constraint: Optional[Dict] = None
    candidates: List[Dict] = field(default_factory=list)
    moved_by_diversity: bool = False
    diversity_note: str = ""


def load_queries(path: str) -> List[Dict]:
    import json
    with open(path, encoding="utf-8-sig") as fh:
        queries = json.load(fh)
    if not isinstance(queries, list):
        raise SystemExit("queries file must be a JSON array of {id, text}")
    for q in queries:
        if "id" not in q or "text" not in q:
            raise SystemExit("each query needs an 'id' and a 'text'")
    return queries


def _in_order(times, pivot, after, margin):
    delta = times - pivot if after else pivot - times
    return (delta > 0) & (delta >= margin)


def _anchor_constraint(index: IndexReader, embedder: ClipEmbedder, constraint):
    """Score all anchors per clip. Never compare times from separate videos."""
    phrases = constraint.anchors
    scores = np.stack([index.embeddings @ embedder.embed_text(p) for p in phrases])
    after = constraint.kind == "after"
    candidates = []
    for vi, video_id in enumerate(index.video_ids):
        rows = np.flatnonzero(index.video_idx == vi)
        if not rows.size:
            continue
        best = rows[np.argmax(scores[:, rows], axis=1)]
        peaks = scores[np.arange(len(phrases)), best]
        # A viable clip needs time on the requested side of every anchor.
        boundary = int(np.argmax(index.times[best]) if after else np.argmin(index.times[best]))
        pivot = float(index.times[best[boundary]])
        valid = rows[_in_order(index.times[rows], pivot, after, constraint.margin_s)]
        candidates.append((float(peaks.mean()), bool(valid.size), video_id,
                           best, peaks, boundary, valid, rows))

    # Rank by visual evidence. Available time breaks exact ties only.
    _, feasible, video_id, best, peaks, boundary, valid, rows = max(
        candidates, key=lambda c: c[:2]
    )
    found = [
        {"anchor": phrase, "video_id": video_id, "time_s": float(index.times[j]),
         "score": round(float(score), 4)}
        for phrase, j, score in zip(phrases, best, peaks)
    ]
    pick = found[boundary]
    mask = np.zeros(len(index.times), dtype=bool)
    fallback = not feasible
    if fallback:
        print(f"[warn] no ordered sample in strongest anchor clip {video_id}", file=sys.stderr)
    mask[valid if feasible else rows] = True
    return mask, {
        "kind": constraint.kind,
        "anchors": found,
        "chosen_anchor": pick,
        "margin_s": constraint.margin_s,
        "fallback": fallback,
        "allowed_frames": int(mask.sum()),
        "notes": constraint.notes,
    }


def diversify(hits: List[Hit], min_sep_s: float = 2.0, tolerance: float = 0.05) -> None:
    """Optional batch experiment. Move the cheapest near-duplicate within tolerance.

    Different questions can share the same visual evidence. Independent ranking
    is the default, so a query's result does not depend on other questions.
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


def search(index_dir: str, queries_path: str, out_path: str, top_k: int = 50,
           refine: bool = True, refine_fps: float = 6.0, window_s: float = 0.5,
           videos_dir: Optional[str] = None, diversify_results: bool = False,
           model_id: Optional[str] = None,
           cache_dir: Optional[str] = None, device: Optional[str] = None,
           verbose: bool = True) -> Dict:
    import json

    index = IndexReader(index_dir)
    queries = load_queries(queries_path)

    t_start = time.perf_counter()
    embedder = ClipEmbedder(model_id=model_id or index.meta["model"]["image_text_model"],
                            device=device, cache_dir=cache_dir)
    model_load_s = time.perf_counter() - t_start

    answers: List[Dict] = []
    hits: List[Hit] = []
    coarse_times: List[float] = []
    refine_times: List[float] = []

    subject_vectors = []
    warm_start = time.perf_counter()
    for q in queries:
        t0 = time.perf_counter()
        constraint = parse_temporal(q["text"])
        subject_text = constraint.subject if constraint else normalise_query(q["text"])

        qvec = embedder.embed_text(subject_text)
        subject_vectors.append(qvec)
        sims, mode = rank(index, qvec, subject_text)

        mask = np.ones(len(index), dtype=bool)
        diag = None
        if constraint:
            mask, diag = _anchor_constraint(index, embedder, constraint)

        masked = np.where(mask, sims, -np.inf)
        order = np.argsort(-masked, kind="stable") if diversify_results else [int(np.argmax(masked))]
        coarse_times.append(time.perf_counter() - t0)

        best = int(order[0])
        hits.append(Hit(
            query_id=q["id"], text=q["text"], subject_text=subject_text,
            video_id=index.video_ids[int(index.video_idx[best])],
            time_s=float(index.times[best]),
            score=float(sims[best]), mode=mode,
            constraint=diag,
            candidates=[
                {
                    "video_id": index.video_ids[int(index.video_idx[i])],
                    "time_s": round(float(index.times[i]), 2),
                    "score": round(float(sims[i]), 4),
                }
                for i in order[:top_k] if np.isfinite(masked[i])
            ],
        ))

    if diversify_results:
        diversify(hits)

    decisions = []
    for i, (q, hit, qvec) in enumerate(zip(queries, hits, subject_vectors)):
        t0 = time.perf_counter()
        decision = decide(index, embedder, hit, qvec)
        decisions.append(decision)
        coarse_times[i] += time.perf_counter() - t0
        if decision["reasons"]:
            answers.append({"id": q["id"], "status": "NOT_FOUND"})
            refine_times.append(0.)
            if verbose:
                print(f"{q['id']}: NOT_FOUND ({', '.join(decision['reasons'])})", flush=True)
            continue
        best_score, best_time, best_video = hit.score, hit.time_s, hit.video_id
        refined = False
        video_path = index.video_path(best_video, videos_dir)
        local_search = refine and hit.mode in ("global", "scene")
        if local_search and video_path:
            t1 = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                paths, times = frames_in_window(
                    video_path,
                    max(best_time - window_s, 0.0),
                    best_time + window_s,
                    fps=refine_fps,
                    out_dir=tmp,
                    width=index.meta["sampling"]["frame_width_px"],
                )
                if hit.constraint and not hit.constraint["fallback"]:
                    # A window around a valid coarse frame can cross the boundary.
                    anchor = hit.constraint["chosen_anchor"]["time_s"]
                    margin = hit.constraint["margin_s"]
                    after = hit.constraint["kind"] == "after"
                    keep = [(p, t) for p, t in zip(paths, times)
                            if _in_order(t, anchor, after, margin)]
                    paths = [p for p, _ in keep]
                    times = [t for _, t in keep]
                if paths:
                    vectors = embedder.embed_image_paths(paths)
                    local = vectors @ qvec
                    if hit.mode == "scene":
                        crops = []
                        for path in paths:
                            with Image.open(path) as img:
                                crops.extend(detail_views(img.convert("RGB")))
                        tiles = (embedder.embed_crops(crops) @ qvec).reshape(len(paths), 3)
                        local = scene_score(local, tiles)
                    j = int(np.argmax(local))
                    if float(local[j]) > best_score:
                        best_score = float(local[j])
                        best_time = float(times[j])
                        refined = True
            refine_times.append(time.perf_counter() - t1)
        elif local_search:
            print(f"[warn] {q['id']}: source video for {best_video} not found, skipping refinement", file=sys.stderr)
        if not local_search or not video_path:
            refine_times.append(0.)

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
                relation = "unordered fallback for" if hit.constraint["fallback"] else hit.constraint["kind"]
                extra = f"  [{relation} {hit.constraint['chosen_anchor']['anchor']} @ {hit.constraint['chosen_anchor']['time_s']}s]"
            print(f"{q['id']}: {best_video} @ {hit.time_s:6.2f}s  score {hit.score:.4f}"
                  f"{' (refined)' if refined else ''}{extra}", flush=True)
            if hit.moved_by_diversity:
                print(f"      diversity: {hit.diversity_note}", flush=True)

    warm_total_s = time.perf_counter() - warm_start
    with open(out_path, "w") as fh:
        json.dump(answers, fh, indent=2)

    stats = {
        "model_load_s": round(model_load_s, 2),
        "queries": len(queries),
        "decisions": decisions,
        "modes": [h.mode for h in hits],
        "coarse_query_ms": [round(t * 1000, 1) for t in coarse_times],
        "refine_query_ms": [round(t * 1000, 1) for t in refine_times],
        "warm_total_s": round(warm_total_s, 4),
        "mean_query_ms": round(warm_total_s * 1000 / len(queries), 1) if queries else None,
        "frames_indexed": len(index),
        "ordering_fallbacks": [h.query_id for h in hits if h.constraint and h.constraint["fallback"]],
        "diversity_moves": [
            {"id": h.query_id, "note": h.diversity_note} for h in hits if h.moved_by_diversity
        ],
    }
    return {"answers": answers, "hits": hits, "stats": stats}
