"""Benchmark repeated queries in one process using the ordinary search path."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from videoseek.query import load_queries, search


def summary(samples):
    return {key: round(float(value), 2) for key, value in (
        ("mean", np.mean(samples)), ("median", np.median(samples)),
        ("p95", np.percentile(samples, 95, method="linear")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--videos")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    queries = load_queries(args.queries)
    n = len(queries)
    if not n or args.repeats < 1:
        parser.error("need queries and at least one timed repeat")
    # Processing is batched by phase. Drop the first pass of each phase.
    batch = [dict(q, id=f"{rep}/{q['id']}") for rep in range(args.repeats + 1) for q in queries]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "batch.json"
        src.write_text(json.dumps(batch))
        result = search(args.index, src, Path(tmp) / "answers.json",
                        videos_dir=args.videos, verbose=False)
    stats = result["stats"]
    if any(t == 0 and m in ("scene", "global") and a["status"] == "FOUND"
           for t, m, a in zip(stats["refine_query_ms"], stats["modes"], result["answers"])):
        raise ValueError("refinement unavailable for some queries, check --videos")
    coarse = np.array(stats["coarse_query_ms"][n:])
    refine = np.array(stats["refine_query_ms"][n:])
    predictions = [{k: v for k, v in a.items() if k != "id"} for a in result["answers"]]
    report = {
        "query_order": [q["id"] for q in queries], "warmup_passes": 1,
        "timed_passes": args.repeats, "observations": len(coarse),
        "identical_answers": predictions == predictions[:n] * (args.repeats + 1),
        "summary_ms": {"coarse": summary(coarse), "refine": summary(refine),
                       "combined": summary(coarse + refine)},
        "coarse_ms": coarse.tolist(), "refine_ms": refine.tolist(),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary_ms"], indent=2))


if __name__ == "__main__":
    main()
