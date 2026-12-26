"""Score Stage 3 presence decisions and timestamp accuracy independently."""
import argparse
import json
import math
from pathlib import Path

from eval.score import in_window, keyed


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assess(label, answer):
    if answer["status"] == "NOT_FOUND":
        if set(answer) != {"id", "status"}:
            raise ValueError("a rejection can only contain id and status")
        return "correct_rejection" if label["status"] == "NOT_FOUND" else "false_rejection"
    if answer["status"] != "FOUND" or set(answer) != {"id", "status", "video_id", "time_s", "score"}:
        raise ValueError("invalid FOUND answer")
    if not all(math.isfinite(answer[k]) for k in ("time_s", "score")) or answer["time_s"] < 0:
        raise ValueError("invalid timestamp or score")
    if label["status"] == "NOT_FOUND":
        return "false_match"
    return "hit" if in_window(label, answer["video_id"], answer["time_s"]) else "wrong_moment"


def compare(labels, calibration, before, after):
    old, new = keyed(before), keyed(after)
    if not labels or old.keys() != labels.keys() or new.keys() != labels.keys():
        raise ValueError("expected one prediction per query in both runs")
    if not calibration < set(labels):
        raise ValueError("calibration must be a subset with evaluation cases left over")
    rows = []
    for qid, label in labels.items():
        rows.append({"id": qid, "split": "calibration" if qid in calibration else "evaluation",
                     "expected": label["status"], "baseline": assess(label, old[qid]),
                     "stage3": assess(label, new[qid])})

    def summarize(group):
        report = {"queries": len(group), "genuine": sum(r["expected"] == "FOUND" for r in group)}
        report["absent"] = len(group) - report["genuine"]
        for method in ("baseline", "stage3"):
            report[method] = {k: sum(r[method] == k for r in group)
                              for k in ("hit", "wrong_moment", "false_rejection",
                                        "false_match", "correct_rejection")}
        for name, a, b in (("false_matches_removed", "false_match", "correct_rejection"),
                           ("hits_lost", "hit", "false_rejection")):
            report[name] = [r["id"] for r in group if r["baseline"] == a and r["stage3"] == b]
        return report

    return {"all": summarize(rows),
            "calibration": summarize([r for r in rows if r["split"] == "calibration"]),
            "evaluation": summarize([r for r in rows if r["split"] == "evaluation"]),
            "details": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="reports/stage3/baseline/answers.json")
    parser.add_argument("--answers", default="reports/stage3/answers.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = load("eval/stage3_cases.json")
    labels = [dict(row, status="FOUND") for row in load("eval/stage2_windows.json")]
    result = compare(keyed(labels + config["additional"]), set(config["calibration"]),
                     load(args.baseline), load(args.answers))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
