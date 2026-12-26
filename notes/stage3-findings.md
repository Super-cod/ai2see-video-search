# When to return no match

**Four false matches removed, one genuine hit lost.** The [frozen system](../reports/stage3/baseline/answers.json) returned FOUND 20 times. The [new system](../answers.json) returned FOUND 15 times, with 14 hits in the reviewed windows. It returned NOT_FOUND five times, four correctly. The same localization miss remains in both versions.

## Experimental sequence

1. Run `ec904de` on V1–V4 and all 20 questions. Save answers, timing and a contact sheet in `503ad88`. The earlier 13 answers reproduced exactly. Record the [calibration split](stage3-protocol.md).
2. Review original footage at three-second intervals across the four minutes, then inspect selected frames at higher resolution. Check the sign and handbag at one-second intervals, and the later exchange at half-second intervals. A sampled review can miss short events. Keep the previous [13 windows](../eval/stage2_windows.json) and add [seven local judgments](../eval/stage3_cases.json).
3. Choose the rejection rule using the eight calibration questions. Commit the rule, labels and [calibration measurements](../reports/stage3/calibration.json) in `5a78427` before scoring the remaining questions. The inputs to retrieval are text and indexed evidence. Neither IDs nor evaluation windows affect the decision.
4. Run once over all 20 with the same videos, CLIP weights, Stage 2 index of 480 frames and refinement settings. Compare against the saved baseline using [the scorer](../eval/rejection.py). Leave the rule frozen after seeing the results.

## Why a single cutoff fails

The absent cyclist in the gym scored 0.3234, higher than the genuine seated person at 0.2658. The gym floor can match a long prompt even when the rider is missing. Also, an action rank includes pose and clothing bonuses, and scene refinement takes a maximum over extra samples. These scores have different meanings.

[Hessel et al., CLIPScore](https://aclanthology.org/2021.emnlp-main.595/) study image–caption compatibility with CLIP. [Hsieh et al., SugarCrepe](https://arxiv.org/abs/2306.14610) study compositional distractors and biases in evaluation. I used those ideas to compare a description against simpler and competing descriptions. My rule and thresholds are local heuristics. Neither paper supplies a calibrated probability that a video contains an event.

## Decision and calibration

For the highest-ranked grid time, take the best visual score within one second in the **same clip**. Each visual score uses 65% whole-frame cosine and 35% maximum cosine over the three scene crops. This neighborhood admits small timing differences. It can also combine evidence from different instants. The check precedes 6 fps refinement and excludes person bonuses.

| Check | Reject when | How the limit was chosen |
|---|---|---|
| Visual support | Full description or extracted foreground phrase scores below 0.230 | A conservative floor roughly 0.03 below the weakest positive full score (0.25974). The weakest probed positive subject was 0.25640. This floor alone caught neither calibration negative. |
| Subject agreement | Best archive-wide subject score exceeds local subject score by more than 0.015 | A rounded value between the largest positive gap (0.00841 for the sign) and 0.02069 for the cyclist. |
| Color agreement | Best local alternative beats the requested color by more than 0.012 | Between the 0.00729 gap on the red hydrant and 0.01837 on the yellow school bus. |
| Temporal feasibility | No eligible sample in the strongest anchor clip | Prevents an unordered fallback from satisfying an order requirement. This case has synthetic test coverage. |

The [implementation](../videoseek/rejection.py) splits a simple foreground phrase at a location or action boundary. It can use a worn item for a generic human subject. It skips generic person-only phrases and pose modes because clothing or people elsewhere can dominate these comparisons. Q11 is a concrete example. The waiting room wins the global ranking even though V4 contains the bend. The color check uses ten common colors followed by the same noun phrase. It skips ambiguous alternatives such as “pink or red”. A competing color can describe the background. Q16 favored orange, even though the actual passing bus is white. This is evidence of weak support for yellow, not reliable color identification.

## Results on visible evidence

A hit requires the expected clip and a timestamp in an inclusive window. A correct rejection requires a locally absent target. Times below are seconds from clip start. “Same” means the exact same FOUND answer including score. C denotes calibration and E denotes the separate evaluation split.

| ID | Split | Baseline | Stage 3 | Evidence or outcome |
|---|---|---|---|---|
| Q01 | E | V1 25.67 | Same | Rows of benches |
| Q02 | C | V2 19.50 | Same | White bus in the foreground |
| Q03 | C | V2 35.17 | Same | Rider in the parking lot |
| Q04 | C | V1 32.00 | Same | Seated person on the pink bench |
| Q05 | E | V2 54.17 | Same | Pedestrian after vehicles |
| Q06 | E | V1 18.50 | Same | Camouflage backpack |
| Q07 | C | V2 11.33 | Same | Small red hydrant |
| Q08 | E | V3 12.50 | NOT_FOUND | **Lost hit.** Dispensers visible at the left table |
| Q09 | E | V4 51.83 | Same | Orange snack packets |
| Q10 | E | V3 8.00 | Same | Standing left of chairs |
| Q11 | C | V4 30.00 | Same | Bending over the bag |
| Q12 | E | V3 46.50 | Same | Arm extended toward drinks |
| Q13 | E | V4 9.50 | Same | Rising from the chair |
| Q14 | C | V3 45.50 | NOT_FOUND | Gym matches, rider is outside |
| Q15 | C | V1 8.50 | Same | Sign on the left |
| Q16 | C | V2 57.50 | NOT_FOUND | No yellow school bus |
| Q17 | E | V1 18.50 | Same | Tan handbag beside a seated person |
| Q18 | E | V4 53.33 | NOT_FOUND | Locker hallway present, no yellow helmet |
| Q19 | E | V1 35.00 | Same | **Wrong clip.** Hands meet in V4 near 51.5 s |
| Q20 | E | V1 34.17 | NOT_FOUND | Pink bench present, no red bicycle |

The calibration set went from 6/8 to 8/8. On the separate 12, valid hits went from 9/10 to 8/10 and correct rejections went from 0/2 to 2/2, for a net gain of one. The four newest evaluation items Q17–Q20 went from 1/4 to 3/4. Two unseen negatives are very little evidence for a general rejection rate. [Full counts](../reports/stage3/evaluation.json) · [Visual checks](../reports/stage3/evidence.jpg)

## What still fails

- **Q08.** The full description scored 0.27448 in the gym, but “silver drink dispensers” scored just 0.22337 locally and 0.04844 higher elsewhere. Both subject checks failed. A future test could compare tight object crops against scene-level context on additional small-object questions.
- **Q19.** A reaching pose in V1 scored 0.3973 with bonuses and 0.30249 on the visual check. The correct interaction needs evidence of two people, the table and the exchange together. Rejection alone cannot recover a better-ranked moment from another clip.
- **Sensitivity.** Q20 cleared the color rejection margin by only 0.00086. Raising the limit to 0.015 would leave that false match in place. Dropping the color check entirely would also miss Q16. Q18 has independent subject disagreement. These are retrospective observations. No threshold was changed.
- **Wording.** After the main run I wrote [one variant per new question](../eval/stage3_reworded.json) and used the same labels. [Four of seven passed](../reports/stage3/reworded-answers.json). Q15 and Q17 remained hits, Q16 and Q18 remained rejected, Q14 and Q20 became false matches, and Q19 still missed the exchange. These correlated examples are a stress test excluded from the main counts. Replay with the same search command using the variant file and a separate output.

## Additional rejection checks

**The four supplied negatives overstate how reliably the system detects absence.** Two were used to choose the rule. The other two were from the same familiar recordings. I kept the retrieval code and thresholds from `8a53844` fixed for the following checks.

### External review

A reviewer wrote 32 new queries and judged presence from contact sheets. They reported the following counts. I did not have their full query list or predictions, so I could not rerun the aggregate experiment. Contact sheets can also miss brief events. These figures are excluded from the 20-query evaluation.

| Reviewer measure | Count |
|---|---:|
| Absent requests correctly rejected | 3/16 |
| Absent action requests correctly rejected, a subset of the row above | 1/7 |
| Genuine requests returned in the right clip | 12/16 |
| Genuine requests incorrectly rejected | 3/16 |

The right-clip count does not check the timestamp. The reviewer also tried OWL-ViT and reported misses on the hydrant and drink dispensers. I did not independently evaluate that model or add it to the pipeline.

### Local reproduction

I reconstructed the five examples named in the review and added one standing-person variant. These are selected failure cases, so they cannot estimate a rejection rate. The [probe](../eval/rejection_review.py) runs the same ranking and decision functions on the 2 fps index. Refinement happens only after acceptance and cannot change the decision. [Exact prompts and measurements](../reports/stage3/review-check.json) · [Candidate frames](../reports/stage3/review-frames.jpg)

- **Background agreement.** The system accepted a dog in the waiting room, a motorcycle in the lot and a volleyball net in the gym. The parking-lot frame contains a cyclist. For all three, the isolated subject's strongest score was at most 0.00456 above its local score. Agreement between two weakly grounded interpretations does not establish presence.
- **Actions.** The standing-person variant scored 0.31901 and passed despite the missing dog. In a pose mode the foreground phrase is empty, so neither the subject check nor the color comparison runs. For an unordered action, only the 0.230 visual floor remains.
- **Color.** The blue SUV and red bleachers are visible. The color comparison favored orange and white respectively, with gaps of 0.02558 and 0.02596. Both exceeded 0.012 and caused false rejections. CLIP scores the scene and large crops without binding a color to a specific object.

For Q14, I removed rows from the index without re-encoding the remaining frames. The winner stayed at V3, 45.50 s, and its local cyclist support stayed at 0.24693.

| Clips searched | Best cyclist score minus local support | Decision |
|---|---:|---|
| V1, V2, V3, V4 | 0.02069 | NOT_FOUND |
| V1, V3, V4 | 0.00533 | FOUND |
| V3 alone | 0.00000 | FOUND |

Only the first gap exceeds 0.015. The real cyclist in V2 supplies the comparison that causes the rejection. Removing the parking lot changes the comparison while leaving the gym unchanged. This limits portability across collections.

Reproduce all nine checks with `python -m eval.rejection_review --index ../video-index --out review-check.json` from the repository root with the four-clip Stage 2 index.

### Next experiment

Test a vision-language model on the chosen frame with a yes/no question about the requested object, attribute and location together. Compare its decisions with the current rule on a fresh labeled set, including actions and the same scene with and without distractor clips. Track missed positives, false matches and added latency. This experiment remains untested. A verifier cannot recover the correct time if retrieval only supplies the wrong frame.

## Runtime

On the same index the baseline batch took 12.0955 s after model loading and Stage 3 took 13.9541 s. Both include first inference. The new pass encodes extra phrases and color variants, while rejected scenes skip refinement. One run per version cannot establish a stable latency difference. [Baseline timings](../reports/stage3/baseline/run_stats.json) · [Stage 3 timings and rejection reasons](../reports/stage3/run_stats.json)
