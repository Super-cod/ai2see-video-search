# Changelog

Newest first. Later checkpoints record their changes here rather than rewriting
the checkpoint 1 code in place.

## 2026-12-26 - stage 1 fixes before checkpoint 2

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
- The five checkpoint 1 queries parse exactly as before; only the timestamp fix
  can move an answer, by at most a fraction of a second, once the index is rebuilt.

## 2026-12-26 - checkpoint 1 submitted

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
