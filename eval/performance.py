"""Combine the alternating latency runs and both index builds into one table."""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.latency import summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("reports/stage4"))
    args = parser.parse_args()
    result = {}
    for name in ("baseline", "stage4"):
        runs = [json.loads(p.read_text()) for p in sorted((args.dir / "latency").glob(f"{name}-*.json"))]
        meta = json.loads((args.dir / f"index_stats_{name}.json").read_text())
        times = np.concatenate([np.ravel(r["total_ms"]) for r in runs])
        cold = [t for r in runs for t in r["cold_start_s"]["runs"]]
        result[name] = {
            "search_frames": meta["counts"]["frames"], "refine_frames": meta["counts"].get("refine_frames", 0),
            "index_build_s": meta["timings"]["total_index_s"], "index_bytes": meta["counts"]["index_bytes"],
            "cold_start_s": {"median": float(np.median(cold)), "min": min(cold), "max": max(cold)},
            "warm_ms": summary(times), "observations": len(times),
            "per_run_median_ms": [r["warm_ms"]["total"]["median"] for r in runs],
            "per_run_p95_ms": [r["warm_ms"]["total"]["p95"] for r in runs],
        }
    (args.dir / "performance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
