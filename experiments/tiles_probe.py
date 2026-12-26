"""Compare whole-frame and crop rankings at the exact index resolution and times."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from eval.score import in_window, keyed
from videoseek.embed import ClipEmbedder
from videoseek.frames import Sampling, extract_frames
from videoseek.index import IndexReader
from videoseek.query import load_queries
from videoseek.temporal import normalise_query, parse_temporal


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


def crop_vectors(index, encoder, videos):
    sampling = index.meta["sampling"]
    config = Sampling(sampling["fps"], sampling["frame_width_px"])
    output = np.empty((len(index), 4, encoder.dim), dtype=np.float32)
    for vi, video in enumerate(index.video_ids):
        path = index.video_path(video, videos)
        if not path:
            raise FileNotFoundError(video)
        rows = np.flatnonzero(index.video_idx == vi)
        with tempfile.TemporaryDirectory() as scratch:
            paths, times = extract_frames(path, scratch, config)
            if len(paths) != len(rows) or not np.allclose(times, index.times[rows], atol=1e-5, rtol=0):
                raise ValueError(f"frame grid changed for {video}")
            for start in range(0, len(paths), 8):
                batch = []
                for path in paths[start:start+8]:
                    with Image.open(path) as img:
                        batch.extend(tiles(img.convert("RGB")))
                vectors = encoder.embed_crops(batch).reshape(-1, 4, encoder.dim)
                output[rows[start:start+8]] = vectors.astype(np.float16)
    # Match float16 storage and normalize on reload, as in IndexReader.
    return output / np.maximum(np.linalg.norm(output, axis=-1, keepdims=True), 1e-12)


def metrics(scores, relevant, videos, times):
    order = np.argsort(-scores, kind="stable")
    hits = relevant[order]
    precision = hits.cumsum() / np.arange(1, len(order)+1)
    return {
        "hit_at_1": bool(hits[0]),
        "precision_at_5": float(hits[:5].mean()),
        "average_precision": round(float(precision[hits].mean()), 4),
        "top_5": [{"video_id": videos[i], "time_s": float(times[i]),
                   "in_window": bool(relevant[i])} for i in order[:5]],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--videos")
    ap.add_argument("--labels", type=Path, default=Path("eval/windows.json"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    index = IndexReader(args.index)
    encoder = ClipEmbedder(index.meta["model"]["image_text_model"])
    if encoder.revision != index.meta["model"].get("revision"):
        raise ValueError("use the same model revision as the index")
    crops = crop_vectors(index, encoder, args.videos)
    videos = [index.video_ids[i] for i in index.video_idx]
    labels = keyed(json.loads(args.labels.read_text()))
    report = {"frames": len(index), "sampling": index.meta["sampling"], "grid": [2, 2],
              "tile_extension_fraction": .1, "queries": {}, "excluded_temporal": []}
    for q in load_queries(args.queries):
        if parse_temporal(q["text"]):
            report["excluded_temporal"].append(q["id"])
            continue
        label = labels[q["id"]]
        relevant = np.array([in_window(label, v, t) for v, t in zip(videos, index.times)])
        if not relevant.any():
            raise ValueError(f"no labelled positive samples for {q['id']}")
        vec = encoder.embed_text(normalise_query(q["text"]))
        local = crops @ vec
        methods = {"whole": index.embeddings @ vec,
                   "crop_max": local.max(axis=1), "crop_mean": local.mean(axis=1)}
        result = {"positive_frames": int(relevant.sum())}
        for method, scores in methods.items():
            result[method] = metrics(scores, relevant, videos, index.times)
        report["queries"][q["id"]] = result
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
