# Search a video archive using natural language

AI2See computer-vision internship, checkpoint 1 ("Find the moment").

Given a folder of silent clips and a JSON list of natural-language queries, the
system indexes each clip once and returns, for every query, the single frame that
best shows what was asked: video ID plus timestamp in seconds from the start of
that clip.

Built and run on 26 December 2026. Author: Swayam Kapoor.

## Results on the supplied checkpoint 1 packet

`queries.json` (5 queries) against `videos/V1.mp4` and `videos/V2.mp4`
(2 x 60 s, 1920x1080, 30 fps):

| id  | query (short)                                   | answer      | score  |
|-----|-------------------------------------------------|-------------|--------|
| Q01 | indoor waiting area with several rows of benches | V1 @ 2.67 s | 0.3251 |
| Q02 | large white bus in the foreground of a parking lot | V2 @ 17.00 s | 0.3502 |
| Q03 | someone riding a bicycle between parked cars    | V2 @ 35.17 s | 0.2865 |
| Q04 | person seated on a pink or red bench near a window | V1 @ 41.50 s | 0.2536 |
| Q05 | pedestrian walking left after the bus and bicycle are gone | V2 @ 54.50 s | 0.2452 |

`answers.json` is the machine-readable output; `reports/contact_sheet.jpg` is the
same five frames with their query id, timestamp and score.

## How it works

```
index:   videos/*.mp4 --ffmpeg--> JPEG frames --CLIP image tower--> float16 matrix + timestamps
search:  query text --normalise + temporal parse--> CLIP text tower
         --> cosine over the saved matrix --> (ordering mask) --> refine +-0.5 s --> answer
```

**Sampling.** Uniform 2 frames per second, one ffmpeg pass per clip, frames scaled
to 640 px wide. Timestamps come from ffmpeg's `showinfo` filter on the
MP4's own timeline. After the `fps` filter, showinfo reports the output slot
time (0, 0.5, 1.0 s ...), so which source frame fills each slot matters: the
default `round=near` keeps the last frame before the next slot, which put the
picture up to 0.233 s after its label on 30 fps footage. Sampling now uses
`fps=2:round=up`, which keeps the frame at or just before each slot, so a label is
right to within one source frame (0-33 ms at 30 fps). `tests/test_frames.py`
checks this on clips whose frame numbers are written into the pixels. 2 fps gives a
worst-case 0.25 s quantisation error before refinement, which is finer than the
evidence a reviewer needs, and costs 120 frames per minute of video. 1 fps halves
that cost but can straddle a short action; 5 fps was not worth 2.5x the indexing
time for a moment that lasts a second or more.

**Frame preprocessing.** The frame is squashed to the model's square 224x224
input rather than resized-and-centre-cropped the way the CLIP processor does by
default. On 16:9 footage the default crop discards the left and right thirds,
which is exactly where a bus crosses the foreground in a wide parking-lot shot.
Squashing distorts the aspect ratio slightly and keeps the whole scene.

**Model.** `openai/clip-vit-base-patch32` (ViT-B/32, 512-d joint embedding),
weights from Hugging Face, run on CPU. It is the smallest standard CLIP and the
only one that indexes this packet in well under a minute on one CPU core. The
trade-off is spatial precision: 224x224 over a wide shot makes a bicycle a few
dozen pixels wide. See "Weak result" below, which measures that cost.

**Index on disk.** `<index>/embeddings.npy` (float16, N x 512),
`<index>/frames.npz` (timestamp and video row per frame), `<index>/meta.json`
(model, weights source, sampling parameters, per-video stats, timings). Plain
arrays, no database and no pickle: 240 frames take 243 KB, and a second process
loads it and answers queries without touching the videos again. Source paths are
recorded at index time but only the optional refinement pass reads them, and
`--videos` overrides them, so the index stays usable after the footage moves.

**Query path.**

1. *Normalise*: drop the instruction verb ("find the ...", "show a ...") so the
   text reads like a description of a frame. CLIP was trained on captions.
2. *Temporal parse* (`videoseek/temporal.py`): "after X" / "before X" ordering is
   extracted with a small rule set. "after" always counts as order; "once" and
   "before" count only when the anchor is an event ("once the bus leaves",
   "before the cyclist arrives"), and "following" never does, because "a dog
   following a man" describes an interaction, not an order. Each anchor ("the bus", "a bicycle") is
   retrieved first; the subject is then searched only in frames on the correct
   side of the latest anchor, plus a 2 s margin when the anchor phrase says the
   object is gone. Without this step, Q05 is answered by a waiting-room frame in
   the wrong clip, because a single-frame scorer has no notion of order.
3. *Coarse search*: one matrix product of the text vector against the index.
   42-108 ms per query for 240 frames.
4. *Refine*: re-score a +/-0.5 s window around the winner at 6 fps and keep the
   best frame there, so the reported timestamp is not stuck to the 2 fps grid.
   0.6-1.3 s per query, the dominant cost of a warm query.
5. *Diversity pass*: two different questions should not return the same frame.
   When two queries collide within 2 s, the query that can move most cheaply
   (smallest relative score loss, capped at 5%) moves to its best free
   candidate. On this packet Q01 and Q04 both scored the wide waiting-room shot
   highest; Q01 moves to 2.50 s for a 0.6% loss, while moving Q04 instead would
   have cost 2.4% and landed on a frame where the pink bench is empty.

**What `score` means.** Frame and query vectors are L2-normalised, so the score
is their cosine similarity, in [-1, 1], and higher is better. It is a ranking
score, not a probability or a confidence: the absolute value depends on how the
query is worded (Q02 tops out at 0.35, Q05 at 0.25) and only comparisons between
frames of the same query are meaningful. Checkpoint 3 builds a calibrated
rejection threshold on top of it.

## Running it

```bash
python -m pip install -r requirements.txt      # torch, transformers, pillow, numpy
ffmpeg must be on PATH                          # frame extraction

# index every clip in a directory (clip id = filename without extension)
python main.py index  --videos videos --out index

# answer a queries file against that index
python main.py search --index index --queries queries.json --out answers.json --videos videos

# regression tests (no model download needed; the timestamp test needs ffmpeg)
python -m unittest discover -s tests

# optional: render the contact sheet
python main.py report --index index --answers answers.json --out reports/contact_sheet.jpg \
                      --videos videos --queries queries.json
```

`--videos` on `search` is only needed for the sub-frame refinement pass; without
it the coarse answer is still returned (with a warning on stderr). Other flags:
`--fps`, `--width`, `--model`, `--device`, `--no-refine`, `--refine-fps`,
`--window`, `--no-diversify`, `--stats-out`. Model weights are cached by
Hugging Face; set `HF_HOME` to keep them somewhere specific.

Output format is exactly one object per input query:

```json
[{"id": "Q01", "status": "FOUND", "video_id": "V1", "time_s": 2.67, "score": 0.3251}]
```

`status` is always `FOUND` in this checkpoint; checkpoint 3 adds `NOT_FOUND` with
a calibrated rejection rule.

## Measured on this machine

One CPU core, 2 GB RAM, no GPU (`torch 2.14.1+cpu`, `transformers 5.20.2`,
`python 3.10`).

| quantity                     | value |
|------------------------------|-------|
| videos / frames indexed      | 2 clips / 240 frames (2 fps, 640 px) |
| frame extraction             | 7.8 s + 5.6 s |
| embedding                    | 8.5 s + 8.0 s (120 frames each) |
| total index time (one pass)  | 32.5 s |
| index size on disk           | 243 KB (float16, 512-d) |
| model load (warm start)      | 2.4-2.6 s |
| warm coarse query            | 42-108 ms |
| warm query incl. refinement  | 0.6-1.3 s |
| all 5 queries, model loaded  | 4.8 s |

Full numbers: `reports/run_stats.json` and `index/meta.json`.

## Weak result, and what it tells us

Q03 ("someone riding a bicycle between parked cars") is the weakest answer: the
returned frame does contain the cyclist, but the bicycle is a small object and
the confidence is the second-lowest of the five.

Hypothesis: the bicycle occupies a few dozen pixels in a 1920x1080 frame, and the
image tower sees the whole frame squashed to 224x224, so the cyclist's signal is
averaged away by the parking lot around it. Testable prediction: if that is the
cause, scoring 2x2 crops of the same frames (each crop covering a quarter of the
scene at full 224x224 resolution) should rank the frames that actually contain
the cyclist above the ones that do not, with no change to the model.

`experiments/tiles_probe.py` runs exactly that test on V2 between 26 s and 40 s
(output in `reports/tiles_probe.json`):

| time | full frame | 2x2 tiles (max) |
|------|-----------|-----------------|
| 29 s | 0.236 | 0.297 |
| 31 s | 0.262 | **0.357** |
| 32 s | 0.264 | 0.356 |
| 33 s | 0.260 | 0.357 |
| 35 s | **0.283** | 0.343 |
| 37 s | 0.245 | 0.317 |
| 39 s | 0.229 | 0.297 |

The prediction holds. Tiled scoring peaks at 31-33 s, where the cyclist is
actually among the parked cars; the full-frame score peaks at 35 s, when the
cyclist is already leaving the scene. So the failure is spatial resolution, not
the query wording or the sampling rate.

Decision for this checkpoint: keep the full-frame baseline here (this is the
baseline checkpoint, and the answer it gives is still a frame where the cyclist is
visible) and carry tiled scoring into checkpoint 2, where the task is exactly
small objects and interactions. The probe already produces the numbers that
change needs.

## Limitations

- Single global embedding per frame: no object detection, no region-level
  matching, no tracking. Stage 2 addresses this.
- The temporal parser handles one ordering clause with simple anchors. It does
  not handle "while", nested clauses, counts, or negation; queries it cannot
  parse fall back to plain semantic search. Stage 3 and 4 extend it.
- Scores are uncalibrated across queries, so a fixed threshold would not work
  yet.
- The diversity pass is a heuristic: it trades a little ranking accuracy for the
  assumption that two questions about different evidence should not return the
  same frame. `--no-diversify` turns it off.
- Frame-level answers are quantised by the sampling grid before refinement and by
  the refinement grid (+/-0.5 s at 6 fps) after it.

## Data and credits

The two clips are excerpts from the MEVA dataset (Kitware / IARPA), CC BY 4.0,
trimmed and transcoded by AI2See for this exercise. Attribution and source
timestamps are in `CREDIT.txt`. The footage itself is not in this repository.

Model: Radford et al., *Learning Transferable Visual Models From Natural Language
Supervision* (2021), weights via Hugging Face `openai/clip-vit-base-patch32`.
Frame extraction uses ffmpeg. No other third-party code is vendored.

## Repository layout

```
main.py                    CLI: index / search / report
videoseek/frames.py        ffmpeg frame sampling with measured timestamps
videoseek/embed.py         CLIP image and text encoders, prompt ensembling
videoseek/index.py         index build, persistence, read-only loader
videoseek/query.py         normalise -> temporal parse -> coarse -> refine -> diversity
videoseek/temporal.py      "after X" / "before X" constraint extraction
videoseek/report.py        contact sheet renderer
experiments/tiles_probe.py the small-object experiment above
notes/                     research notes (checkpoint 0) and per-checkpoint findings
reports/                   contact sheet, run statistics, experiment output
answers.json               checkpoint 1 answers
AGENT_LOG.md               instruction -> check -> decision log
CHANGELOG.md               what changed after the first submission
```
