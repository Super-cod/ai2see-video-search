"""Cold and warm search latency. Run the same file against each version.

Cold: a new process answers one query, from launch to exit. It includes Python
imports, model and index loading. The OS file cache is not cleared.
Warm: one discarded pass, then at least three timed passes in one process. Each
query is timed on its own, including text encoding, scoring, verification and
refinement. The GPU is synchronized before every clock reading.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from videoseek import query


def synced_clock():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def summary(values):
    return {"mean": round(float(np.mean(values)), 1), "median": round(float(np.median(values)), 1),
            "p95": round(float(np.percentile(values, 95)), 1), "max": round(float(np.max(values)), 1)}


def cold(args, first, tmp):
    src, dst = tmp / "one.json", tmp / "one-out.json"
    src.write_text(json.dumps([first]), encoding="utf-8")
    cmd = [sys.executable, "main.py", "search", "--index", args.index, "--queries", str(src), "--out", str(dst)]
    if args.videos:
        cmd += ["--videos", args.videos]
    times = []
    for _ in range(args.cold_runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, capture_output=True)
        times.append(round(time.perf_counter() - t0, 2))
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", default="queries.json")
    parser.add_argument("--videos")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.passes < 3 or args.cold_runs < 1:
        parser.error("need at least three timed passes and one cold run")
    queries = query.load_queries(args.queries)
    n = len(queries)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cold_s = cold(args, queries[0], tmp)
        batch = [dict(q, id=f"{rep}/{q['id']}") for rep in range(args.passes + 1) for q in queries]
        src = tmp / "batch.json"
        src.write_text(json.dumps(batch), encoding="utf-8")
        query.time = SimpleNamespace(perf_counter=synced_clock)
        result = query.search(args.index, str(src), str(tmp / "out.json"), videos_dir=args.videos, verbose=False)
    stats = result["stats"]
    coarse = np.array(stats["coarse_query_ms"][n:]).reshape(args.passes, n)
    refine = np.array(stats["refine_query_ms"][n:]).reshape(args.passes, n)
    total = coarse + refine
    plain = [{k: v for k, v in a.items() if k != "id"} for a in result["answers"]]
    import torch
    report = {
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "queries": n, "warmup_passes": 1, "timed_passes": args.passes, "observations": int(total.size),
        "result_cache": "none, every pass encodes and scores each query again",
        "identical_answers_across_passes": plain == plain[:n] * (args.passes + 1),
        "cold_start_s": {"runs": cold_s, "median": float(np.median(cold_s))},
        "warm_ms": {"search_and_verify": summary(coarse), "refine": summary(refine), "total": summary(total)},
        "median_ms_by_query": {q["id"]: round(float(v), 1) for q, v in zip(queries, np.median(total, axis=0))},
        "total_ms": total.round(1).tolist(),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("cold_start_s", "warm_ms", "identical_answers_across_passes")}, indent=2))


if __name__ == "__main__":
    main()
