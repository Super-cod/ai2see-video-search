# Stage 4: event order and faster repeated search

**22 of 24 public queries are correct, up from 18 with the frozen Stage 3 system. Median warm latency fell from 348 to 38 ms.** No earlier answer was lost. These are local judgments on familiar footage, not a held-out accuracy.

## Event order

The baseline missed all four new queries, for different reasons. Each fix is general and uses no query IDs.

| Query | Why the baseline failed | Change | Result |
|---|---|---|---|
| Q21 pedestrian left of the SUV | Right frame, but rejected because "dark clothes" matched better elsewhere | Generic clothing words no longer count as a checkable object | V2 50.50 s |
| Q22 bus in front of the lift, before the cyclist | The order clause chose the clip using the anchor alone, then the query was rejected | Joint clip choice, plus an occlusion cue | V2 19.50 s |
| Q23 upright again after bending | "After X, show Y" was not parsed, so it returned the bending itself | Leading clauses, and an event has an end | V4 54.00 s |
| Q24 walking after someone arrived | The anchor alone chose the waiting room | Joint clip choice, "there" resolved to the drinks table | V3 52.83 s |

- **Event extent.** Around the anchor's peak, the event covers frames above half its height within that clip. Departures and actions use the end for "after". Arrivals use the start. For Q23 the bend peaks at 28 s but ends at 34.5 s.
- **Clip choice.** Add the anchor's peak, how far that peak rises above the clip's 20th percentile, and the best score for the requested moment. Times from different clips are never compared.
- **Occlusion.** For "X passing in front of Y", look at the crop that normally shows Y. X must rise above its median while Y falls below its own. The bonus is the smaller change. It moved Q22 from 17.0 s, before the bus reached the lift, to 19.5 s.

Before scoring the final rules I wrote [ten order questions](../eval/stage4_order_phrases.json) with fixed windows: **5 of 10 before, 8 of 10 after**. The 41 rewordings from earlier stages kept the same scores (18/24, 5/10 and 4/7). The occlusion cue was designed on Q22 alone. O08 already passed without it and O07 still fails, so there is no independent evidence that it helps.

## One bottleneck: timestamp refinement

Every accepted scene query started FFmpeg, decoded a one-second window and encoded about six frames and 18 crops. In a profile of one window, FFmpeg took 679 ms and the encoding 321 ms. The index now decodes once at 6 fps and stores vectors for the 960 in-between frames. Refinement is a dot product over the same frames, so all 15 earlier FOUND answers kept their clip and time, including the 10 that use refinement. Three scores moved by 0.0001 from float16 storage.

Same laptop, RTX 3050 GPU, 24 queries, four clips, 640 px frames and 2 fps search grid for both:

| Measurement | Frozen baseline | Stage 4 |
|---|---:|---:|
| Frames searched / stored for refinement | 480 / 0 | 480 / 960 |
| Index build | 124.2 s | 165.1 s |
| Index size | 3.86 MB | 7.51 MB |
| Cold start, median (range) | 24.7 s (14.5-27.6) | 21.7 s (12.9-24.6) |
| Warm median | 347.9 ms | **38.0 ms** |
| Warm p95 | 2,308 ms | **196 ms** |
| Warm median in each run | 169, 348, 604 ms | 28, 49, 32 ms |

**How it was timed.** [One script](../eval/latency.py) timed both versions, alternating between them: three runs each, with one warm-up and three timed passes per run (216 observations each). Every query is timed separately with the GPU synchronized. Times include text encoding, scoring, verification and refinement. No results or text vectors are cached. Cold start is a new process answering one query with files possibly in the OS cache.

**Reading the numbers.** The laptop's speed drifted, so the baseline median varied from 169 to 604 ms. The slowest Stage 4 run (49 ms) still beat the fastest baseline run (169 ms). The cold-start difference is within the noise. Each build was timed once in this comparison. Stage 4 also does extra order work, which is included.

**Trade-off.** Building takes about 41 s longer and the index nearly doubles in size. That pays off after roughly 80 queries at the measured means. Search no longer needs the source videos. The next bottleneck is the color check, which encodes 30 prompts one color at a time and sets the current p95.

## Two failures

![Failure frames](../reports/stage4/failures.jpg)

1. **Q19, wrong clip. Returned V1 35.00 s, correct V4 51.5 s.** The best frame in the correct window scores 0.364 against 0.397 and ranks 117th. The reach cue rewards any extended arm, and the waiting room has several. Plain CLIP has the same problem (rank 121). Nothing checks that *two* people meet over a *table*. A pair-of-people feature is the next thing to test.
2. **Q08, wrong rejection at V3 12.50 s.** The search ranks the correct frame first. The rejection check then isolates "silver drink dispensers", which scores 0.223, below the 0.230 limit, because the objects fill a tiny part of the crop. I did not lower the limit: it was set in Stage 3, and moving it for one known query would be tuning to the answer.

The order questions show another gap. O07 (person walking in front of the chairs, V3 48.5-52.5 s) gets no occlusion bonus because the person hides only a few chairs, so the chair score barely drops. Rejection also remains weak for absent actions, as the [Stage 3 notes](stage3-findings.md) report.

## An AI suggestion I changed

The assistant first proposed choosing the clip by adding the anchor and request scores. It fixed Q23 and Q24 but **broke Q05**: V1 won 0.550 to 0.542, though no bus or bicycle ever appears there. The per-clip numbers showed why. The anchors rose 0.048 above their usual level in V2 and only 0.011 in V1. Adding that rise gave V2 0.590 and V1 0.561, and Q05 returned to 54.17 s. A regression test covers it.
