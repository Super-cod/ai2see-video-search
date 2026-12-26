# Changelog

## 2026-12-26 - Stage 4

- Saved the frozen Stage 3 answers for all 24 queries before changing the search code.
- Parse leading order clauses. Measure where an event starts and ends, and choose the clip on evidence for both events.
- Added an occlusion cue for "passing in front of". Generic clothing words no longer trigger the subject check.
- Index version 3 stores vectors for in-between frames in dense.npz, so refinement no longer decodes video. Older indexes still work.
- Added a synchronized latency script, a 24-query scorer, ten order questions and 13 tests.

## 2026-12-26 - Stage 3

- Saved the frozen 20-query baseline and defined a separate evaluation split.
- Added visual support, foreground agreement, color checks and rejection of impossible temporal constraints. Rejections skip refinement and have no video, timestamp or score.
- Added mixed-result contact sheets, schema tests, visual error analysis and a scorer that separates classification from localization. Archived the original Stage 2 queries and answers for its evaluation tools.

## 2026-12-26 - Stage 2 wording and cue review

- Expanded action matching and filtered common noun uses of stand. Kept the index format and original CLIP query text unchanged.
- Added 24 development paraphrases with predictions from both versions, controlled cue removal, regression tests and a new timing run.

## 2026-12-26 - Stage 2

- Ran the untouched Stage 1 CLI against four clips and 13 questions before editing code. Saved answers, measurements, contact sheet and a prediction for the bending query in c3d7eb0.
- Added three overlapping views per frame, person-centered crops, COCO keypoints and torso colors. Version 2 stores them in regions.npz. The reader still opens version 1 indexes.
- Rank scene and person evidence together for four interaction types. Score scene refinement with the same scene formula. Keep interaction answers on the sampled grid.
- Added matched rankings, a paired evidence sheet, local evaluation windows and six interaction tests. The historical Stage 1 probe and notes still refer to two clips.


## 2026-12-26 - Stage 1 evaluation and baseline review

- Added offline, visually reviewed time windows and a script to check the five
  answers. The windows never enter retrieval.
- Replaced the short bicycle probe with a matched comparison across both clips.
  The Stage 1 index still uses one embedding per whole frame.
- Benchmarked five timed passes after warm-up. Separate search and refinement
  statistics include the median and 95th percentile.
- Rank anchor evidence before time availability. Apply the two-second delay
  only to departure phrases and distinguish simple pursuits and place names.
- Added regression tests for these cases, scoring and timing. Tests no longer
  need PyTorch imports. All five submitted predictions are unchanged.

## 2026-12-26 - Stage 1 verification

- Rebuilt the frame index with the corrected sampler and pinned CLIP revision.
  Regenerated answers, contact sheet, timing reports and the tile experiment.
- Reuse each query vector and report the complete batch time after model load.
  Count all three index files and discard temporary JPEGs.
- Rank questions independently by default. Select all anchors within one clip
  and preserve ordering constraints during refinement.
- Added tests for query independence, temporal boundaries, spatial phrases,
  index persistence and the actual serialized index size.

## 2026-12-26 - initial sampling and parser fixes

- Frame timestamps: sampling uses `fps=<rate>:round=up`. With ffmpeg's default
  rounding each sampled picture was up to 0.233 s later than its label (2 fps,
  30 fps source); now the label is right to within one source frame. Applies to
  the index pass and the refinement window. The index must be rebuilt.
- Query clean-up: the leading article is removed only as a whole word.
  "Find an orange car" used to reach CLIP as "n orange car".
- Order parsing: "following" is no longer an ordering word, and "once" /
  "before" count as order only when the anchor is an event. "A dog following a
  man" used to become "dog, after a man".
- Added `tests/` (stdlib `unittest`): each fix has a regression test that fails
  on the checkpoint 1 code.
- The five example queries parse as before. Changing the sampled pixels can
  change which moment ranks first. Rebuild the index before comparing results.

## 2026-12-26 - first baseline

- Uniform 2 fps sampling with ffmpeg `showinfo` timestamps; frames squashed to the
  model's square input so wide shots keep their edges.
- CLIP ViT-B/32 frame index on disk (float16, 243 KB for 240 frames), loaded by a
  separate process without re-indexing.
- Query path: wording normalisation, prompt ensembling (3 templates), coarse
  cosine search, +/-0.5 s refinement at 6 fps.
- Temporal layer for "after X" / "before X" with anchor retrieval and a 2 s
  margin for "gone" phrasing.
- Diversity pass so two queries do not return the same frame.
- Contact sheet renderer, run statistics, small-object tiles probe.
