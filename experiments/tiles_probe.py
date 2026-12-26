#!/usr/bin/env python3
"""Does tiling the frame fix the weak small-object result?

Claim under test: the bicycle in Q03 is only a few dozen pixels wide, and the
CLIP image tower sees the whole frame squashed to 224x224, so the bicycle's
signal is averaged away by the parking lot around it.  Testable prediction: if
that is the cause, scoring 2x2 crops of the same frames (each crop covering a
quarter of the scene at 224x224) should push the frames that actually contain
the cyclist above the ones that do not, without any change to the model.

Run:  python experiments/tiles_probe.py --video videos/V2.mp4 --start 26 --end 40 --query "..."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from videoseek.embed import ClipEmbedder
from videoseek.frames import frames_in_window


def tiles(img: Image.Image, grid: int = 2, overlap: float = 0.1):
    w, h = img.size
    tw, th = w / grid, h / grid
    out = []
    for gy in range(grid):
        for gx in range(grid):
            x0 = max(int(gx * tw - overlap * tw), 0)
            y0 = max(int(gy * th - overlap * th), 0)
            x1 = min(int((gx + 1) * tw + overlap * tw), w)
            y1 = min(int((gy + 1) * th + overlap * th), h)
            out.append(img.crop((x0, y0, x1, y1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--query", required=True)
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    emb = ClipEmbedder(cache_dir=os.environ.get("HF_CACHE"))
    qvec = emb.embed_text(args.query)

    with tempfile.TemporaryDirectory() as tmp:
        paths, times = frames_in_window(args.video, args.start, args.end, args.fps, tmp, 960)
        full = emb.embed_image_paths(paths)

        tiled = []
        for path in paths:
            img = Image.open(path).convert("RGB")
            tile_paths = []
            for k, crop in enumerate(tiles(img, args.grid)):
                tp = os.path.join(tmp, f"tile_{len(tiled)}_{k}.jpg")
                crop.save(tp, quality=92)
                tile_paths.append(tp)
            vecs = emb.embed_image_paths(tile_paths)
            tiled.append((vecs @ qvec).max())
        tiled = np.array(tiled)

    rows = [
        {"time_s": round(t, 2), "full_frame": round(float((full[i] @ qvec)), 4), "tiled_max": round(float(tiled[i]), 4)}
        for i, t in enumerate(times)
    ]
    result = {"query": args.query, "video": os.path.basename(args.video), "grid": args.grid, "rows": rows}
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
