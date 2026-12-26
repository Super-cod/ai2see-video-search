# Stage 1 checks

## What the frames show

I checked the rendered contact sheet against the questions. The wide shot at V1 3.50 s includes multiple bench rows. At V1 53.50 s the person sits on the right end of the pink bench near the windows. V2 17.00 s shows the white bus crossing the foreground. At V2 35.33 s the rider is just left of the red SUV.

One image cannot establish walking direction. I compared V2 at 53.67, 54.17, 54.67 and 55.17 s. The pedestrian moves left relative to the pole and parked vehicles. The bus and cyclist have both left the scene. The temporal rule uses the peak bicycle match at 35.00 s plus a two-second margin. The rider is still partly visible at 37 s, so the margin alone does not guarantee departure.

## Weak case and experiment

For Q03 the global image vector has to encode a small rider along with the parking lot. The second-highest whole-frame score in a one-second sweep occurs at 38 s, when the cyclist is near the right edge. My hypothesis was that greater local detail would put more clearly visible side views near the top.

I sampled 14 frames from 26 through 39 seconds at 1 fps and 960 px wide. For each I compared its full-frame score with the maximum over four overlapping crops, using the same checkpoint, query and prompt ensemble. The main index uses 640 px width at 2 fps, so only compare the two columns within this probe.

| Ranking | Top five seconds in order | Clear side views in top five |
|---|---|---|
| Whole frame | 35, 38, 31, 34, 32 | 4/5 |
| Best of four tiles | 34, 31, 32, 33, 35 | 5/5 |

For this visual check I counted a clear side view when the rider and both wheels were visible in profile in the open lane between the parked cars. I marked 31 through 35 seconds after inspecting the sequence. This is a retrospective check of one event. Both methods already return a useful first frame. Taking a maximum over four regions can raise scores even when the object is absent, and a crop can hide spatial context. I kept whole frames for Stage 1. A stronger test would label additional interactions and negatives before comparing rankings.

See [the raw scores](../reports/tiles_probe.json) and [the reproduction command](../README.md#verification).
