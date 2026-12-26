# Find the moment / Stage 4

Search video clips with a natural-language question. The system returns a clip and timestamp, or `{"id":"demo","status":"NOT_FOUND"}` when the evidence is weak. It handles questions that depend on event order.

**22 of 24 public queries are correct, up from 18 with the frozen Stage 3 system. Median warm latency fell from 348 to 38 ms per query.**

| | Frozen Stage 3 | Stage 4 |
|---|---:|---:|
| Correct answers | 18/24 | 22/24 |
| Ten extra order questions | 5/10 | 8/10 |
| Warm median / p95 | 348 / 2,308 ms | 38 / 196 ms |
| Index build / size | 124 s / 3.86 MB | 165 s / 7.51 MB |

A correct answer needs the right clip and a timestamp inside a reviewed interval, or a rejection for an absent request. The intervals are local judgments on familiar footage, with no official answer key. Laptop speed drifted between runs, so read the latency with [the per-run numbers](notes/stage4-report.md#one-bottleneck-timestamp-refinement).

**Known weaknesses.** Q08 is wrongly rejected and Q19 returns the wrong clip. Rejection generalizes poorly: a separate review of Stage 3 reported only 3 correct rejections among 16 additional absent requests, and that rule is almost unchanged.

[Stage 4 report](notes/stage4-report.md) · [Answers](answers.json) · [Contact sheet](reports/stage4/contact_sheet.jpg) · [Results by query](reports/stage4/evaluation.json) · [Measurements](reports/stage4/performance.json) · [Agent log](AGENT_LOG.md)

## How it works

1. **Index.** Decode each clip once at 6 fps. Every third frame forms the 2 fps search grid, with CLIP vectors for the whole frame, three overlapping crops and up to six detected people, plus their pose. The in-between frames store whole-frame and crop vectors for refining a timestamp.
2. **Search.** Rank the grid by scene similarity. Supported actions add pose and clothing evidence. "X passing in front of Y" looks for Y being hidden as X arrives.
3. **Order.** "Y after X", "After X, show Y", "once" and "before" are parsed with rules. The clip is chosen on evidence for both events. The search then keeps only frames after X ends or before X starts.
4. **Reject.** Return NOT_FOUND when visual support is weak, the subject or color fits better elsewhere, or the order is impossible.

Scores in FOUND answers rank frames within one question. They are not probabilities.

## Run

Use Python 3.11 with FFmpeg and ffprobe on PATH. [requirements.txt](requirements.txt) lists the tested versions. Choose PyTorch and torchvision builds that suit the machine. The first run downloads about 842 MB of pretrained weights. Keep the clips outside the repository.

```sh
python -m pip install -r requirements.txt
python main.py index --videos ../videos --out ../video-index
python main.py search --index ../video-index --queries queries.json --out answers.json
```

Build a new index for Stage 4. Older indexes still open, but they need `--videos` and refine more slowly.

Checks, tests and measurements:

```sh
python -m unittest discover -s tests
python -m eval.final
python main.py report --index ../video-index --videos ../videos --queries queries.json --answers answers.json --out reports/stage4/contact_sheet.jpg
python -m eval.latency --index ../video-index --videos ../videos --out latency.json
python -m eval.performance
```

To repeat the baseline, check out `5b76e2923f871311a3d5d8b21b7d1a9e1721c6e1` in a separate worktree, copy in `eval/latency.py` and pass this 24-question file. Earlier work: [Stage 3](notes/stage3-findings.md), [Stage 2](notes/stage2-findings.md), [Stage 1](notes/stage1-findings.md).

## Attribution

AI2SEE provided excerpts from MEVA by Kitware and IARPA, licensed under CC BY 4.0. The evidence panels and contact sheets contain resized, cropped and captioned frames. See [CREDIT.txt](CREDIT.txt). AI assistance covered implementation, literature review, frame inspection, testing and writing. [Stage 2 findings](notes/stage2-findings.md) · [Changelog](CHANGELOG.md)
