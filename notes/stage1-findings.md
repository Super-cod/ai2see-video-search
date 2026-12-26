# Checkpoint 1 findings

Run: 2 clips x 60 s, 1920x1080, 30 fps. Index 240 frames at 2 fps. CPU only.

## What worked

- One frame per query, all five answers are frames where the requested evidence is
  visible: the wide waiting area with rows of benches (V1 2.67 s), the white bus
  crossing the parking lot in the foreground (V2 17.00 s), the cyclist among the
  parked cars (V2 35.17 s), a person seated on the pink bench by the window
  (V1 41.50 s), the pedestrian walking left across the lot after the bicycle
  (V2 54.50 s).
- Squashing the frame instead of centre-cropping matters on this footage: the bus
  enters from the right edge of a wide shot, exactly the region a centre crop
  removes.
- Sub-frame refinement moves answers off the 2 fps grid (Q01 2.50 -> 2.67 s,
  Q03 35.00 -> 35.17 s) at 0.6-1.3 s per query, which is an acceptable warm
  latency for five queries.

## What did not work on the first attempt

- Q05 without a temporal layer: V1 @ 2.50 s (waiting room). A per-frame cosine
  cannot represent "after", so the words "pedestrian walking left" matched an
  indoor frame. Fixed with the anchor-based constraint in `videoseek/temporal.py`.
- Q01 and Q04 both returned V1 @ 41.50 s. The scores were within 0.6% of each
  other, so the ranking genuinely could not separate them; the fix is the
  diversity pass, not a better prompt.
- The bicycle query is the weakest. The tiles probe shows the cause is spatial
  resolution, not wording: 2x2 crops move the peak from 35 s (cyclist leaving) to
  31-33 s (cyclist among the cars).

## Next (checkpoint 2)

- Score frames by 2x2 tiles as well as the whole frame, and measure the change on
  the same queries instead of assuming it helps.
- Look at what the failure mode is for small objects that overlap each other
  (people on benches, pedestrians behind cars), which tiling alone may not fix.
