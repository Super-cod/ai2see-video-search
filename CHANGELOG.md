# Changelog

Newest first. Later checkpoints record their changes here rather than rewriting
the checkpoint 1 code in place.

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
