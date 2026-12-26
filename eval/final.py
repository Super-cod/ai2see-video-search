"""Score all 24 public queries for the frozen Stage 3 system and Stage 4."""
import argparse
import json
from pathlib import Path

from eval.rejection import assess, load
from eval.score import keyed


def labels():
    old = [dict(row, status="FOUND") for row in load("eval/stage2_windows.json")]
    return keyed(old + load("eval/stage3_cases.json")["additional"] + load("eval/stage4_cases.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="reports/stage4/baseline/answers.json")
    parser.add_argument("--answers", default="answers.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    truth, before, after = labels(), keyed(load(args.baseline)), keyed(load(args.answers))
    if not truth.keys() == before.keys() == after.keys():
        raise ValueError("expected one answer per public query in both files")
    rows = [{"id": q, "baseline": assess(t, before[q]), "stage4": assess(t, after[q]),
             "same_answer": before[q] == after[q]} for q, t in truth.items()]
    good = ("hit", "correct_rejection")
    result = {"queries": len(rows),
              "baseline_correct": sum(r["baseline"] in good for r in rows),
              "stage4_correct": sum(r["stage4"] in good for r in rows),
              "gained": [r["id"] for r in rows if r["stage4"] in good and r["baseline"] not in good],
              "lost": [r["id"] for r in rows if r["baseline"] in good and r["stage4"] not in good],
              "details": rows}
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}))
    for r in rows:
        if not r["same_answer"] or r["stage4"] not in good:
            print(r["id"], r["baseline"], "->", r["stage4"], after[r["id"]])


if __name__ == "__main__":
    main()
