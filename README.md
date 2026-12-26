# Find the moment / Stage 2

**Stage 2 branch** [`stage2/details`](https://github.com/Super-cod/ai2see-video-search/tree/stage2/details) · **Frozen retrieval code** [`99514e496130cca221e40457572406483b154a71`](https://github.com/Super-cod/ai2see-video-search/commit/99514e496130cca221e40457572406483b154a71)

This report adds an evaluation of that frozen code. For the full snapshot including the report, use `git rev-parse HEAD` on the updated Stage 2 branch.

Search four silent clips with natural-language questions. The command line returns one video ID, timestamp and ranking score per question.

**Result on the supplied development set.** The frozen baseline returned a frame inside the reviewed window for 9 of 13 questions. Stage 2 returned 13 of 13. All four changes from miss to hit were interactions. The four small-object queries already passed on the global baseline. The windows were selected after inspecting the baseline, and I used the same clips to develop the rules. This is a regression check on one packet, not a held-out accuracy estimate.

**Sensitivity to wording.** On 24 variants used during rule development, window hits rose from 11 to 20. On [ten fresh phrases](notes/stage2-findings.md#fresh-phrases-after-freezing-retrieval) run once after freezing retrieval, the right clip won 7/10 times and the right window won **5/10**. All four object descriptions passed, but only one of six interactions did. The same footage and labels were used throughout.

**Latency.** In the original four-clip comparison, Q01–Q09 took **35% longer** on average after warm-up (424.89 to 573.72 ms per query, including refinement). The four interaction queries skipped refinement, lowering the overall mean even as p95 rose from 586.86 to 854.62 ms. A [later run](notes/stage2-findings.md#wording-revision) measured 693.56 ms mean and 1206.64 ms p95 across all 13.

[Questions](queries.json) / [Baseline answers](reports/stage2/baseline/answers.json) / [Stage 2 answers](answers.json) / [Full contact sheet](reports/contact_sheet.jpg) / [Experiment and limitations](notes/stage2-findings.md)

## Run

Use Python 3.11 in a virtual environment with FFmpeg and ffprobe on PATH. Install compatible PyTorch and torchvision builds for your hardware. The tested versions are in [requirements.txt](requirements.txt). CPU runs are supported and may be substantially slower. Put all four MP4s in an untracked folder. First use downloads about 842 MB of pretrained weights.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Use a fresh index directory for Stage 2. Each unique filename stem becomes its clip ID. Input is a JSON array with `id` and `text`. Output preserves order with `id`, `status`, `video_id`, `time_s` from clip start and `score`. This checkpoint always returns a best-effort `FOUND`. Scores are for ranking within a question and are uncalibrated.

The index holds global vectors, timestamps, metadata and `regions.npz` for detail views, boxes, keypoints and torso colors. A second process can answer from these files. If videos are reachable, only scene queries reopen a short window to refine timestamps. Use `--videos NEW_DIRECTORY` after moving the footage or `--no-refine` to use the saved grid alone. The contact sheet requires the original videos. Keep source footage, indexes and caches outside Git.

## Results

| ID | Evidence | Stage 1 on four clips | Stage 2 |
|---|---|---|---|
| Q01 | Waiting room | V1 3.50 s | V1 25.67 s |
| Q02 | White bus | V2 17.00 s | V2 19.50 s |
| Q03 | Cyclist | V2 35.33 s | V2 35.17 s |
| Q04 | Pink bench | V1 53.50 s | V1 32.00 s |
| Q05 | Pedestrian after vehicles | V2 54.17 s | V2 54.17 s |
| Q06 | Backpack | V1 7.00 s | V1 18.50 s |
| Q07 | Hydrant | V2 11.33 s | V2 11.33 s |
| Q08 | Drink dispensers | V3 57.67 s | V3 12.50 s |
| Q09 | Snack packets | V4 1.00 s | V4 51.83 s |
| Q10 | Red top left of chairs | V3 52.83 s | V3 8.00 s |
| Q11 | Bending over a bag | V1 53.50 s | V4 30.00 s |
| Q12 | Reaching for drinks | V3 52.83 s | V3 46.50 s |
| Q13 | Getting up from a chair | V1 57.33 s | V4 9.50 s |

![Eight detail views at the returned timestamps, manually cropped for review](reports/stage2/details.jpg)

These close-ups were selected for inspection after retrieval. The index uses no manual locations, labels, source annotations or query IDs. Compare [the original full frames](reports/stage2/baseline/contact_sheet.jpg) with [the new full frames](reports/contact_sheet.jpg).

## Method and trade-offs

- Sample at 2 fps, scaling to 640 px wide. The 0.5 s grid costs 120 encodings of the whole scene per minute. FFmpeg uses upward rounding to preserve the source picture at or just before a sample. A number-encoded test clip checks the timestamps.
- Encode the whole frame and three overlapping crops with [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). Average three normalized text prompts and renormalize. A scene score is 65% whole-frame cosine plus 35% highest crop cosine. Apply that formula to both the saved grid and the optional 6 fps refinement window within half a second of its winner.
- [Torchvision Keypoint R-CNN COCO_V1](https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth) supplies up to six person detections per sample. For supported actions, add posture and garment evidence to each person's visual match before choosing the maximum. Keep these answers on the indexed grid. See [the scoring rules](notes/stage2-findings.md#scoring).
- For a recognized ordering clause, find the strongest mean anchor evidence within a single video. Restrict the subject search to frames after the latest or before the earliest anchor. A departure phrase adds two seconds. If there are no eligible frames, warn and log the fallback to an unordered result. Q05 used no fallback.

The build grew from **26.98 to 83.42 seconds** and the saved index from **494,318 to 3,862,359 bytes**. Earlier top-one hits stayed at 5/5. For the bus, the number of qualifying frames in the top five dropped from five to four. The cyclist gained one. [Full performance measurements and paired ranks](notes/stage2-findings.md) include the latency regression and the effect of dropping local refinement for actions.

## Verification

Run these commands after indexing. Evaluation reads the windows offline. Retrieval never loads them.

```sh
python -m unittest discover -s tests -v
python main.py search --index index --queries queries.json --out answers.json --stats-out reports/stage2/wording-run.json
python main.py report --index index --queries queries.json --answers answers.json --out reports/contact_sheet.jpg
python -m eval.score --answers answers.json --out reports/evaluation.json
python -m eval.paired --index index --out reports/stage2 --illustrate Q11
python -m eval.benchmark --index index --queries queries.json --repeats 5 --out reports/stage2/wording-repeat.json
python main.py search --index index --queries eval/paraphrases.json --out reports/stage2/paraphrases-after.json
python -m eval.diagnostics --index index
python -m eval.review
```

The first Stage 2 commit, `c3d7eb0`, saved the baseline results and [prediction](notes/stage2-hypothesis.md) before evaluating the new method. To reproduce the baseline independently, check out `a0851d1c2b772ffa639785b4111a40f0717fac34` in a separate worktree. Use that checkout's two CLI commands with all four videos, a separate output index and the **combined** queries file from this snapshot. The previous two-clip results remain available at that commit.

The wording comparison uses a separate reference point. To regenerate `paraphrases-before.json`, run the paraphrase search above from a worktree at `dc5872b` with the current paraphrase file, the same Stage 2 index and the original videos. Pass absolute paths for these inputs and the output. Run the diagnostics from the latest checkout.

## Attribution

The clips are AI2SEE excerpts of MEVA from Kitware and IARPA under CC BY 4.0. The contact sheets and evidence panels use resized and cropped frames with captions. See [CREDIT.txt](CREDIT.txt). CLIP follows [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html). Models use pretrained weights without fine-tuning.

AI assistance covered implementation, visual review, testing and documentation. [Agent log](AGENT_LOG.md) / [Changelog](CHANGELOG.md)
