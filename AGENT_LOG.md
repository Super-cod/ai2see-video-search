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
