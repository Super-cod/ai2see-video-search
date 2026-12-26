# Stage 4 agent log

| Instruction | Check | Decision |
|---|---|---|
| Freeze the baseline first. | Ran `5b76e29` on all 24 queries. It missed Q21 to Q24. Reviewed V2, V3 and V4 at one-second steps, and the bus at half-second steps. | Recorded windows from the footage before changing the search code. |
| Find why the order queries fail. | Printed scores per clip and per second. The anchor alone chose the wrong clip, and leading "After" was not parsed. | Added event extents, leading clauses and joint clip choice. |
| Accept or reject the first joint score. | It gained three queries but lost Q05 to a room with no bus. The anchor rose 0.011 there and 0.048 in the right clip. | **Changed it.** The anchor must stand out in its clip. Added a regression test. |
| Fix Q22 at 17 s, before the bus reaches the lift. | The lift's crop score fell from about 0.27 to 0.23 while hidden. | Added an occlusion cue. O07 shows it does not work for partly hidden objects. |
| Check for overfitting. | Wrote ten order questions and windows before scoring the final rules: 5 to 8 of 10. The 41 earlier rewordings kept the same scores. | Froze the rules without fixing O06 and O07. |
| Pick one bottleneck. | Profiled refinement: 679 ms in FFmpeg, 321 ms encoding. | Moved refinement to index time. Tests confirm the 2 fps pictures are byte-identical. |
| Trust the timing? | The unchanged baseline ran twice as fast an hour later. | Alternated three runs of each version and published every run. |

AI assistance (Claude) covered design, code, frame review, labels, tests, measurement and writing. The windows are AI-assisted visual judgments.

# Stage 3 agent log

| Task | Verification | Decision |
|---|---|---|
| Preserve the previous system. | Ran ec904de with all four videos and 20 questions. Compared the first 13 predictions with the Stage 2 submission. | Saved the full baseline and split in 503ad88 before editing the retriever. |
| Investigate plausible false matches. | Inspected the gym, waiting room, lot and corridor. The absent cyclist scored higher than a real seated person. Checked foreground and color prompts on eight calibration queries. | Keep ranking weights fixed. Check visual evidence before refinement and emit only ID and status on rejection. |
| Protect the evaluation split. | Reviewed frames at multiple times, including the brief exchange near 51.5 s. Added synthetic tests for conflicting subjects, alternate colors, impossible order, schema and rejected thumbnails. | Committed labels, calibration statistics and rule in 5a78427 before scoring the 12 other questions. |
| Check errors and wording. | Rejected four absent requests, lost Q08, and retained the Q19 localization error. A second run of seven alternative descriptions reproduced the first run of those descriptions. | Report all outcomes and the 4/7 stress test separately. Kept the frozen thresholds. |
| Check the external review. | Reconstructed five examples, added one action variant and repeated Q14 on three clip collections. Checked the candidate frames. All nine probes repeated identically. | Attribute the 32-query totals to the reviewer, report the local probe separately and retain the frozen retrieval rule. |

AI assistance covered implementation, research, visual review, test generation, local evaluation and writing. The judgments are provisional. See [the report](notes/stage3-findings.md) for the split and limitations.

# Stage 2 agent log

| Instruction | Verification | Decision |
|---|---|---|
| Freeze the baseline before editing. | Confirmed clean a0851d1 and ran index, search and report over the combined packet. Inspected V1 at 53.50 s and the original V4 hallway sequence. | Saved the results, local windows and Q11 prediction in c3d7eb0 before evaluating the proposed change. |
| Test the Q11 miss. | Matched all 480 clip IDs, timestamps and global vectors. The first in-window frame ranked 163rd globally and 121st with crops alone. | Combine posture, garment color and person-centered visual evidence on the same detection. Added a synthetic case where an upright distractor wins on global cosine. |
| Inspect the winning action frames. | A lateral wrist cue selected V3 at 48 s. Using both axes selected 47 s, where the hand was hard to see. Reviewed neighboring frames. | Smooth sustained poses inside each clip. At 46.50 s the arm is visibly extended. Keep short rising transitions unsmoothed. This is development-set iteration. |
| Check for regressions and cost. | Compared earlier answers and top-five evidence on both indexes. The bus lost one top-five hit, while the cyclist gained one. | Report the regression, additional disk and build costs, and the difference in local refinement policy. |
| Check the reviewer's wording concern. | Wrote 24 variants and ran them on dc5872b before editing. Tested noun uses of stands, alternative actions and ambiguous object handling. All 13 original outputs remained byte-identical. | Expanded the action rules. Logged all four remaining paraphrase misses and avoided treating these as held-out measurements. |
| Verify the contribution of each cue. | Replayed each original action query while removing pose, color or smoothing separately. Only removing pose reduced the hit count. | Recorded the exact winning frames for every condition and retained the original scoring weights. |
| Check fresh wording after the code freeze. | Fixed ten phrases and their targets, ran 99514e4 once and scored against existing windows. Seven clips and five timestamps passed. Checked the 35% scene slowdown on 45 observations per method. | Report the interaction misses separately, leave retrieval unchanged and distinguish the tested code SHA from the report snapshot. |

AI assistance covered implementation, inspection of sampled frames, scoring, tests and writing. Evaluation windows are retrospective visual judgments. No official answer key was available.

# Stage 1 agent log

| Instruction | Verification | Decision |
|---|---|---|
| Review the CLIP baseline for errors. | The original eight tests passed. New tests exposed repeat text encoding, a time window that could cross a constraint, and place names read as events. | Reuse the text vector, filter refinement candidates and tighten event parsing. |
| Search the whole collection and give each question its strongest match. | Synthetic examples place two anchor peaks in different clips and give two queries the same best frame. | Compare anchors within a clip. Allow shared frames by default. |
| Check whether timestamps match pictures. | Run FFmpeg on clips with pixel-encoded frame numbers at 30, 25 and 30000/1001 fps. Check the refinement window too. | Keep upward rounding in the sampling filter and fail on a count mismatch. |
| Verify the index independently. | Run search in another process. Copy the three index files and point the copy at missing source files. All five questions still return the same video IDs. | Keep a portable coarse pass with optional local refinement. |
| Check the surprising bicycle ranking. | Inspect 14 sampled frames and compare whole frames and overlapping tiles. Both methods found a valid first frame. | Retain the baseline and document the limited evidence for tiling. |
| Verify the timing claims and answers before publishing. | Count all three files, time the query batch after model load, visually inspect the contact sheet and check neighboring frames for direction. | Publish regenerated answers, timings and the contact sheet. Keep weights, index, scratch images and videos local. |
| Reproduce the reviewer's wrong-clip case. | The previous ranking picked weak anchor evidence when a stronger peak landed at the end of another clip. The regression failed before the fix and passed afterwards. | Prioritize visual evidence and log any fallback to an unordered Stage 1 match. |
| Verify the baseline independently of raw cosine magnitude. | Reviewed the two clips at 0.5 s intervals for moving events and bench occupancy. Defined inclusive development windows, reran search and scored the output. | Keep labels outside the runtime code and describe retrospective checks separately from unseen performance. |
| Check the latency labels. | One batch repeated twice provided only one warmed observation per query. Ran a warm-up plus five measured passes, confirming identical answers. | Report summary statistics for 25 observations and keep the individual stage timings. |
| Check the effect of crops fairly. | Matched the 240 index timestamps and compared rankings for four non-temporal queries with whole-frame, maximum and mean crop scores. | Keep this experiment separate from the baseline. |
