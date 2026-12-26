# Stage 1 checks

## What the frames show

The contact sheet was checked against the questions. The wide shot at V1 3.50 s includes multiple bench rows. At V1 53.50 s the person sits on the right end of the pink bench near the windows. V2 17.00 s shows the white bus crossing the foreground. At V2 35.33 s the rider is just left of the red SUV.

One image cannot establish walking direction. The comparison used V2 at 53.67, 54.17, 54.67 and 55.17 s. The pedestrian moves left relative to the pole and parked vehicles. The bus and cyclist have both left the scene. The temporal rule uses the peak bicycle match at 35.00 s plus a two-second margin. The rider is still partly visible at 37 s, so the margin alone does not guarantee departure.

## Offline evaluation

[Development windows](../eval/windows.json) were defined by visual inspection with AI assistance after the baseline answers were known, before running the expanded crop comparison. They are local criteria for clear examples, not official annotations. The search and indexing code never read them. The scorer checks the clip and timestamp together using inclusive boundaries. The results are sensitive to the window definition, especially at entry and exit.

- V1 has a fixed wide view. Overview frames at five-second intervals show bench rows. Half-second views of the window area show the occupied pink bench. Both criteria span V1, so timing within that minute contributes little to these two checks.
- V2 was inspected every half second. The bus window (15.0 to 20.5 s) favors views showing most of the vehicle. The rider window (31.0 to 35.5 s) covers clear side views in the lane before the red SUV obscures the bicycle. A rider near the edge can still be visible outside this conservative range.
- The pedestrian window (46.5 to 59.5 s) starts after the person clears the SUV and ends at the last reviewed sample. The bus and cyclist have exited. Direction was checked across neighboring frames.

## Weak result and controlled comparison

The third-ranked full frame for Q03 places the cyclist near the edge at 38 s. If limited spatial detail is responsible, zooming via crops should move clear side views higher in the ranking. This test evaluates the ranking prediction. Cropping also changes context, so it cannot isolate resolution as the sole cause.

The [probe](../experiments/tiles_probe.py) uses the same two clips, decoder, 640 px width, 2 fps, 240 timestamps, CLIP revision, text prompts and float16 storage precision as the index. It checks the grid and crops decoded RGB images in memory. Four quadrants each extend by 10% of their own dimensions where the image allows. For each query it ranks frames by the full-frame cosine, the maximum crop cosine and the mean crop cosine. It tests the four non-temporal queries without refinement. Q05 is excluded because this comparison tests spatial evidence alone.

| Query | Labelled samples | AP whole / max / mean | Precision at 5 whole / max / mean |
|---|---:|---|---|
| Q01 waiting area | 120 | 1.0000 / 1.0000 / 1.0000 | 1.0 / 1.0 / 1.0 |
| Q02 white bus | 12 | 0.9736 / 0.6750 / 0.8758 | 1.0 / 0.6 / 0.8 |
| Q03 cyclist | 10 | 0.7544 / 0.8480 / 0.8238 | 0.8 / 0.8 / 0.8 |
| Q04 seated person | 120 | 1.0000 / 1.0000 / 1.0000 | 1.0 / 1.0 / 1.0 |

For Q03 the full-frame winner is 35.0 s and both crop winners are 34.0 s. All three methods have four clear examples in their first five. The AP change reflects the ordering of the full set of relevant frames. For Q02 the best-crop method also ranks partly visible bus frames highly at 21.5 and 14.5 s. The maximum can reward one convincing region even if the rest of the bus is outside the frame.

This test uses 960 crop encodings versus 240 whole-frame encodings. Nearby frames are correlated and the windows cover one example of each moving event. These results support keeping whole frames as a baseline. They do not establish a general gain on unseen clips.

See the [per-query rankings](../reports/tiles_probe.json) and [reproduction commands](../README.md#verification).
