# Stage 1 agent log

| Instruction | Verification | Decision |
|---|---|---|
| Review the CLIP baseline for errors. | The original eight tests passed. New tests exposed repeat text encoding, a time window that could cross a constraint, and place names read as events. | Reuse the text vector, filter refinement candidates and tighten event parsing. |
| Search the whole collection and give each question its strongest match. | Synthetic examples place two anchor peaks in different clips and give two queries the same best frame. | Compare anchors within a clip. Allow shared frames by default. |
| Check whether timestamps match pictures. | Run FFmpeg on clips with pixel-encoded frame numbers at 30, 25 and 30000/1001 fps. Check the refinement window too. | Keep upward rounding in the sampling filter and fail on a count mismatch. |
| Verify the index independently. | Run search in another process. Copy the three index files and point the copy at missing source files. All five questions still return the same video IDs. | Keep a portable coarse pass with optional local refinement. |
| Check the surprising bicycle ranking. | Inspect 14 sampled frames and compare whole frames and overlapping tiles. Both methods found a valid first frame. | Retain the baseline and document the limited evidence for tiling. |
| Verify the timing claims and answers before publishing. | Count all three files, time the query batch after model load, visually inspect the contact sheet and check neighboring frames for direction. | Publish regenerated answers, timings and the contact sheet. Keep weights, index, scratch images and videos local. |
