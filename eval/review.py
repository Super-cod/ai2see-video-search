"""Recheck the fresh phrases and scene timings from saved results, without inference."""
import json
from pathlib import Path
from statistics import mean

from eval.score import keyed, score


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scene_mean(path, scene_ids):
    data = load(path)
    ids = data["query_order"] * data["timed_passes"]
    samples = [a + b for q, a, b in zip(ids, data["coarse_ms"], data["refine_ms"], strict=True)
               if q in scene_ids]
    if len(samples) != len(scene_ids) * data["timed_passes"]:
        raise ValueError("unexpected number of scene timings")
    return mean(samples)


def main():
    labels = keyed(load("eval/stage2_windows.json"))
    phrases = load("eval/fresh_phrases.json")
    # Each ID carries its parent question for scoring only.
    windows = [dict(labels[p["id"].split("-")[0]], id=p["id"]) for p in phrases]
    result = score(windows, load("reports/stage2/fresh-answers.json"))
    print(json.dumps(result, indent=2))

    # Use the same question IDs for both systems, including the ordered Q05.
    order = load("reports/repeat_stats.json")["query_order"]
    modes = load("reports/run_stats.json")["modes"]
    scene_ids = {q for q, mode in zip(order, modes, strict=True) if mode == "scene"}
    baseline = scene_mean("reports/stage2/baseline/repeat_stats.json", scene_ids)
    current = scene_mean("reports/repeat_stats.json", scene_ids)
    print("Original scene queries", sorted(scene_ids))
    print(f"Warm mean {baseline:.2f} to {current:.2f} ms ({(current / baseline - 1):+.1%})")


if __name__ == "__main__":
    main()
