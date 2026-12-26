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
