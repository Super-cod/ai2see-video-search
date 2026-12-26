# Stage 2 evidence and costs

## Why the waiting room won

The [frozen baseline](../reports/stage2/baseline/answers.json) chose V1 at 53.50 s for Q11. Dark coats and bags are visible, but the question asks for one person bending over a bag on the floor. In the original hallway sequence the person bends at about 26 s, handles the bag and straightens near 35 s. The selected V4 frame at 30 s shows both hands down at the bag. Neighboring frames help confirm the person's shoes and bun, which are hard to identify during the bend.

The [prediction](stage2-hypothesis.md) was that person crops with posture evidence would place at least one V4 frame from 26 to 35 s in the top five. All five Stage 2 choices fell inside that interval. The best whole-frame match in the interval ranked 163rd. Adding the person and scene crops alone moved that first hit to 121st. Geometry, color and smoothing together moved it to first. The comparison isolates the additional cues as a group. It cannot assign the gain to posture alone.

![The same candidate frames ranked under both methods](../reports/stage2/comparison.jpg)

## Comparing the same evidence

I verified that the two indexes have identical global embedding arrays, video rows and timestamps. The [paired evaluation](../eval/paired.py) replays the baseline cosine and the new ranking on this common grid **before** any higher-rate local search. For Q05 both use the same order mask. The [rank file](../reports/stage2/ranks.json) takes the union of the top five from each scorer, with each exact frame's position and score under both. For action questions an appearance-only control keeps the visual weights and removes color, pose and smoothing.

| Exact Q11 frame | Whole-frame rank | Stage 2 rank |
|---|---:|---:|
| V1, 53.50 s | 1 | 23 |
| V1, 0.50 s | 2 | 101 |
| V1, 47.00 s | 3 | 64 |
| V4, 30.00 s | 269 | 1 |
| V4, 33.00 s | 181 | 2 |
| V4, 28.00 s | 230 | 3 |

| Interaction | First hit, baseline | First hit, appearance only | First hit, Stage 2 | Hits in first five, baseline to Stage 2 |
|---|---:|---:|---:|---:|
| Q10 standing on the left | 2 | 16 | 1 | 2 to 5 |
| Q11 bending | 163 | 121 | 1 | 0 to 5 |
| Q12 reaching | 13 | 2 | 1 | 0 to 4 |
| Q13 rising | 200 | 69 | 1 | 0 to 1 |

The final answer check requires both a matching clip and a timestamp in an inclusive [development window](../eval/stage2_windows.json). [Baseline](../reports/stage2/baseline/evaluation.json) to [Stage 2](../reports/evaluation.json) went from 11 to 13 correct clips and 9 to 13 window hits. The eight new questions went from 4/8 to 8/8. The five earlier windows are unchanged. The previously saved two-clip results also passed those five checks.

**Regression.** The earlier bus answer moved from 17.00 s to 19.50 s, with more overlap from the red SUV. Both pass. The 21.00 s frame rose from 10th to fourth even though the bus is partly out of frame. Top-five hits dropped from five to four. The cyclist gained one top-five hit. The other three earlier questions retained five top-five hits each. For the backpack, the partly obscured 6.50 s frame dropped from fifth to 15th. The hydrant, dispensers and snacks are visible for most or all of their clips, so their broad windows mainly check scene selection. The method does not establish precise localization of those objects.

## Scoring

Global and crop vectors use the same frozen CLIP weights, normalized prompt ensemble and float16 storage. The new scene crops cover 40% of the width and the middle 64% of the height, starting at 0%, 30% and 60% across the frame. They keep edges that a central crop can lose. A maximum over three crops offers extra chances for a high similarity, so compare ranks and hit counts rather than raw score gains.

For a recognized action, the visual score is 0.40 times whole-frame cosine, 0.25 times the best scene-crop cosine and 0.35 times a person-centered crop cosine. Add up to 0.10 for pose and 0.04 for torso color. Compute those terms on the same detection, then select the maximum. Scene context and the best scene crop are shared by all detections. Without detections the frame uses the ordinary scene score.

- Bending favors a lowered head, vertically compressed torso and low hands. Reaching uses shoulder-to-wrist extension relative to detection height. A lateral-only prototype missed downward reaches.
- Standing uses upright posture and limited horizontal movement. A left/right phrase adds a frame-side preference. The system does not explicitly estimate the chair block's boundary.
- Rising requires upward shoulder movement through the candidate instant. It associates nearby detections about one second before and after within the clip. Crowds can cause identity swaps. Q13 has just one qualifying sample in the top five. The clip shows the person seated at 8.5 s, halfway up at 9.5 s and upright by 10 s.
- For sustained poses a 1:2:1 weighted mean smooths adjacent frame scores without crossing clip boundaries. Q12 moved from an ambiguous 47.00 s to a clearer reach at 46.50 s. Rising stays unsmoothed. No action score is compared against a bare cosine in refinement.

The coefficients and vocabulary are hand-designed development choices. They can fail on unfamiliar wording, lighting, small subjects and occlusion. The broad Q12 window also admits ambiguous poses near the table. The labels and follow-up inspections come from the same videos used to develop these rules.

## Cost

Windows, NVIDIA RTX 3050 Laptop GPU, Python 3.11.9, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Transformers 4.57.6 and FFmpeg 9.1. Both builds use 480 samples over four minutes. The extra 1,440 scene crops and 1,763 person crops increase the number of CLIP image inputs from 480 to 3,683. Pose detection also runs on every indexed frame.

| Measurement | Frozen baseline | Stage 2 |
|---|---:|---:|
| Index build including cached model loading | 26.98 s | 83.42 s |
| Total persisted bytes | 494,318 | 3,862,359 |
| One batch of 13, model loaded, first inference included | 6.3326 s | 5.6889 s |
| Warm coarse mean / median / p95 (ms) | 15.90 / 14.20 / 37.48 | 18.72 / 16.30 / 46.06 |
| Warm refinement mean / median / p95 (ms) | 414.78 / 408.50 / 572.66 | 383.67 / 465.20 / 842.12 |
| Warm combined mean / median / p95 (ms) | 430.68 / 421.90 / 586.86 | 402.39 / 476.40 / 854.62 |

The measured build is about 3.1 times as long and storage 7.8 times as large. Index time ends after array serialization, excluding download, interpreter startup and the last metadata write. The byte count includes metadata. Local source paths were removed from published statistics.

The [baseline repeats](../reports/stage2/baseline/repeat_stats.json) replay the version 1 index through the compatible global-only route. [Stage 2 repeats](../reports/repeat_stats.json) use the new index. Each batch discards one warm-up pass and measures five passes through 13 queries. Predictions repeated exactly within each run. Combined values sum the two phases per observation before calculating linear percentiles. This excludes disk load, queueing and answer serialization. Stage 2 records zero refinement time for the four pose questions. Skipping those passes lowers the overall mean, while the median and p95 get worse. Timing is machine-dependent.

[Baseline index](../reports/stage2/baseline/index_stats.json) / [New index](../reports/index_stats.json) / [Baseline search](../reports/stage2/baseline/run_stats.json) / [New search](../reports/run_stats.json)
