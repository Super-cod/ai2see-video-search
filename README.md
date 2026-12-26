# Find the moment

AI2SEE Stage 1 semantic video retrieval. A natural-language question returns one video ID and a timestamp in seconds from the start of that clip. The frame index persists across processes.

## Results

| ID | Requested evidence | Video | Seconds | Cosine |
|---|---|---|---:|---:|
| Q01 | Waiting area with rows of benches | V1 | 3.50 | 0.3290 |
| Q02 | Large white bus in the foreground | V2 | 17.00 | 0.3487 |
| Q03 | Cyclist between parked cars | V2 | 35.33 | 0.2873 |
| Q04 | Person seated on the pink bench near windows | V1 | 53.50 | 0.2509 |
| Q05 | Pedestrian walking left after the bus and bicycle leave | V2 | 54.17 | 0.2460 |

[Input questions](queries.json) / [Machine-readable answers](answers.json) / [Visual checks and weak result](notes/stage1-findings.md)

![Five retrieved frames with query IDs, clip IDs, timestamps and cosine scores](reports/contact_sheet.jpg)

## Run

Use Python 3.11 in a clean virtual environment with FFmpeg and ffprobe on PATH. Install the PyTorch build for your hardware and the remaining dependencies with the command below. The default device is CUDA if available, otherwise CPU. The first run needs network access to cache the public model weights (about 605 MB). The supplied MP4s are local only. Use the directory containing them as the videos argument.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Filenames without the final extension become clip IDs. Use unique stems. Input is an array of objects with `id` and `text`. Output preserves input order, with one object containing `id`, `status`, `video_id`, `time_s` and `score`. All Stage 1 questions receive a best-effort `FOUND`. The system does not yet reject absent events.

```sh
python main.py report --index index --answers answers.json --queries queries.json --out reports/contact_sheet.jpg
```

The saved index records local source paths. If footage moves, add `--videos NEW_DIRECTORY` to search or report. Without accessible clips, search warns and uses the saved coarse results. Use `--no-refine` to request this explicitly. Rendering the contact sheet requires the clips. Keep index files, original videos and model caches out of Git.

## Design

1. **Sample once.** FFmpeg emits two frames per second at 640 px wide. The 0.5 s spacing costs 120 encodings per minute and gives several chances to catch actions lasting a few seconds. Very short events can fall between samples. The filter uses `fps=2:round=up` with `showinfo` so that the picture at a grid point is the source frame at or just before it on the supplied 30 fps footage. Pixel-encoded test clips check the timestamp behavior.
2. **Store the scene.** Resize the entire frame to 224 by 224. This distorts shapes but retains the edges where vehicles enter. Center cropping a 16:9 image loses about 22% from each side. Save normalized CLIP vectors in float16 in `embeddings.npy`, times and video rows in `frames.npz`, and model, sampling and clip information in `meta.json`. Temporary JPEGs are discarded.
3. **Rank independently.** Remove leading request words and encode the description alone, as a photo caption and as a surveillance caption. Normalize each text vector, average and normalize again. On reload the image vectors are renormalized in float32. Their dot products with the query give cosine similarity in [-1, 1]. Larger values indicate a stronger relative match for this query. Scores are uncalibrated and cannot be read as probabilities. Two questions can share a frame. The optional `--diversify` heuristic changes this behavior and was off for the reported results.
4. **Handle simple order.** For a recognized before/after clause, find each anchor's peak in each clip. Choose the feasible clip with the highest mean anchor peak. Restrict the subject search to at least two seconds after the latest peak or before the earliest. If no clip has a feasible frame, warn and search the best anchor clip without the time constraint. The returned score measures the subject. A peak is only a proxy for an event boundary. The rules do not track objects, infer direction or reliably handle nested events.
5. **Refine locally.** Reuse the text vector to score a one-second window around the winner at 6 fps. Keep an improvement only within the active time constraint. Only this small window needs the source video during search. Report seconds rounded to two decimals.

## Measured performance

Tested on Windows with an NVIDIA GeForce RTX 3050 Laptop GPU, Python 3.11.9, PyTorch 2.11.0+cu128, Transformers 4.57.6 and FFmpeg 9.1. The default model and processor use [openai/clip-vit-base-patch32 at revision 3d74acf](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). The full revision is recorded in [index statistics](reports/index_stats.json).

| Measurement | Result |
|---|---:|
| Inputs | 2 clips, each 60 s at 1920 x 1080, 30 fps |
| Frames indexed | 240 total, 120 per clip |
| Saved index size, all three files | 247,946 bytes |
| Index build including cached model load | 19.63 s |
| Model load within index build | 13.38 s |
| Fresh search process model load | 20.82 s |
| Five questions after loading, including first inference | 4.8118 s |
| Warm scoring and refinement, mean of five repeats | 897.9 ms/query |

Index timing runs from model initialization through writing both arrays. It excludes downloading weights, interpreter startup and the final metadata write. The shared [index report](reports/index_stats.json) omits local file paths. Actual index size varies with path lengths. The [search timer](reports/run_stats.json) starts after loading the index, queries and model and ends before writing the output JSON.

For the warm measurement, the same questions appear twice in one batch with distinct IDs. Average the sum of coarse and refinement time for each of the last five entries in [repeat statistics](reports/repeat_stats.json). This excludes first-use GPU initialization and small bookkeeping costs. The repeated answers matched the original run. These measurements describe this machine and packet.

## Verification

```sh
python -m unittest discover -s tests -v
python main.py search --index index --queries queries.json --out answers.json --stats-out reports/run_stats.json
python experiments/tiles_probe.py --video videos/V2.mp4 --start 26 --end 40 --query "someone riding a bicycle between parked cars" --out reports/tiles_probe.json
```

The tests use controlled vectors and synthetic clips. An additional search against a relocated copy of the real index with missing sources returned the same five clip IDs, without rebuilding the index. Run the following to reproduce the warm measurement with temporary input and output files.

```sh
python -c "import json; q=json.load(open('queries.json')); json.dump([dict(x,id='warmup-'+str(x['id'])) for x in q]+q,open('repeat-input.json','w'))"
python main.py search --index index --queries repeat-input.json --out repeat-answers.json --stats-out reports/repeat_stats.json
```

**Weak case.** The bicycle occupies little of a wide frame. In a 14-frame check of V2, a full-frame ranking placed a near-edge view at 38 s second. Four overlapping tiles moved a clearer view at 34 s to first place. Both methods found a valid first frame. The [inspection notes](notes/stage1-findings.md) explain the test, the manual criterion and why this small experiment does not establish a general improvement.

## Credits

The clips are AI2SEE excerpts from MEVA, Kitware and IARPA, CC BY 4.0. See [source and attribution details](CREDIT.txt). The contact sheet shows resized frames with captions. CLIP is described by Radford et al. in [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). The implementation uses Hugging Face Transformers, PyTorch, NumPy, Pillow and FFmpeg.

[Agent verification log](AGENT_LOG.md) / [Changelog](CHANGELOG.md)
