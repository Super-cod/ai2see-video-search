"""Score a saved submission against local, inclusive development windows."""
import argparse
import json
import math
from pathlib import Path


def keyed(rows):
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError(f"duplicate ID: {row['id']}")
        result[row["id"]] = row
    return result


def in_window(label, video, t):
    return video == label["video_id"] and any(a <= t <= b for a, b in label["ranges_s"])


def score(labels, answers):
    expected, actual = keyed(labels), keyed(answers)
    if not expected or expected.keys() != actual.keys():
        raise ValueError("expected exactly one prediction for each labelled query")
    details = []
    for qid, label in expected.items():
        ans = actual[qid]
        found = ans["status"] == "FOUND"
        correct_clip = found and ans.get("video_id") == label["video_id"]
        if found and (not math.isfinite(ans["time_s"]) or ans["time_s"] < 0):
            raise ValueError(f"invalid timestamp for {qid}")
        hit = correct_clip and in_window(label, ans["video_id"], ans["time_s"])
        details.append({"id": qid, "clip_correct": correct_clip, "in_window": hit})
    return {"queries": len(details), "correct_clip": sum(x["clip_correct"] for x in details),
            "window_hits": sum(x["in_window"] for x in details), "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, default=Path("reports/stage2/answers.json"))
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("stage2_windows.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.labels.read_text()), json.loads(args.answers.read_text()))
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
