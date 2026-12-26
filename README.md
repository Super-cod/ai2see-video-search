# Find the moment / Stage 3

Search four video clips with a natural-language question. The system returns a clip and timestamp when the evidence passes a check. Otherwise it returns `{"id":"demo","status":"NOT_FOUND"}`.

**The frozen baseline produced 15 correct answers out of 20. Stage 3 produced 18.** It removed all four false matches for absent requests and lost one valid result, the gym drink dispensers. Both versions chose the wrong clip for the snack-table exchange.

**Rejection generalizes poorly.** Two of the four absent requests were used for calibration. A separate reviewer reported only 3 correct rejections among 16 additional absent requests. I reproduced false matches for a dog, a motorcycle and a volleyball net using reconstructed prompts. Even the cyclist decision changed when I removed another clip. [Review results and reproduction steps](notes/stage3-findings.md#additional-rejection-checks) · [Six failure frames](reports/stage3/review-frames.jpg)

| Local evaluation | Queries | Baseline correct | Stage 3 correct | False matches removed | Valid hits lost |
|---|---:|---:|---:|---:|---:|
| Calibration | 8 | 6 | 8 | 2 | 0 |
| Separate evaluation | 12 | 9 | 10 | 2 | 1 |
| All | 20 | 15 | 18 | 4 | 1 |

A correct answer requires the right clip **and** a timestamp inside a visually reviewed interval, or a rejection for an absent request. Of 16 genuine requests, 14 landed inside their window, one was rejected and one was mislocalized. The 12 evaluation questions were excluded from rejection tuning. All use familiar footage and eight were used during earlier retrieval development. These are local judgments, with no official answer key.

[20 questions](queries.json) · [Frozen answers](reports/stage3/baseline/answers.json) · [New answers](answers.json) · [All results by query](reports/stage3/evaluation.json) · [Calibration and errors](notes/stage3-findings.md) · [Agent log](AGENT_LOG.md)

## What changed

The [Stage 2 retriever](https://github.com/Super-cod/ai2see-video-search/tree/ec904defddec853f71846b094b57599c91e2e563) ranks frames at 2 fps with CLIP, overlapping crops, and person-level features for supported actions. An ordered query can also restrict the candidate times. I kept the existing index and ranking weights.

The [rejection check](videoseek/rejection.py) tests the proposed moment on the fixed grid before any higher-rate refinement. It measures visual support without pose bonuses, checks whether a foreground phrase matches more strongly elsewhere, and compares explicit object colors against alternatives. It also rejects an impossible ordering. A retained scene candidate can then be refined at 6 fps. Scores in FOUND answers are ranking values, not probabilities.

![Eight visual checks, including the two mistakes](reports/stage3/evidence.jpg)

[Baseline contact sheet](reports/stage3/baseline/contact_sheet.jpg) · [Stage 3 contact sheet](reports/stage3/contact_sheet.jpg) · [Decision diagnostics](reports/stage3/run_stats.json)

## Reproduce locally

Use Python 3.11, FFmpeg and ffprobe on PATH. The tested PyTorch and torchvision versions are in [requirements.txt](requirements.txt). Choose compatible builds for the machine. First use downloads pretrained CLIP and Keypoint R-CNN weights. Supply the four clips as V1.mp4 through V4.mp4 in a separate directory. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python main.py index --videos ../videos --out ../video-index
python main.py search --index ../video-index --videos ../videos --queries queries.json --out answers.json --stats-out reports/stage3/run_stats.json
python main.py report --index ../video-index --videos ../videos --queries queries.json --answers answers.json --out reports/stage3/contact_sheet.jpg
python -m eval.rejection --out reports/stage3/evaluation.json
python -m unittest discover -s tests
```

An existing four-clip Stage 2 index can be reused. The scorer and tests run without model weights or source videos. Use `python -m eval.rejection` to inspect the committed results without rewriting them. The historical `eval.score` command defaults to the archived 13 Stage 2 answers. The Stage 3 reports live under `reports/stage3/`.

To replay the baseline, check out `ec904defddec853f71846b094b57599c91e2e563` in a separate worktree. Run its search command using absolute paths to the same index, videos, current 20-question file and a separate output file. Supply that file to `python -m eval.rejection --baseline PATH` from this checkout.

## Attribution

AI2SEE provided excerpts from MEVA by Kitware and IARPA, licensed under CC BY 4.0. The evidence panels and contact sheets contain resized, cropped and captioned frames. See [CREDIT.txt](CREDIT.txt). AI assistance covered implementation, literature review, frame inspection, testing and writing. [Stage 2 findings](notes/stage2-findings.md) · [Changelog](CHANGELOG.md)
