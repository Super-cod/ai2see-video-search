"""Build and persist the frame index.

On-disk layout (all plain files, no database, no pickle):

    <index>/
      embeddings.npy   float16 [N, 512]  L2-normalised CLIP image vectors
      regions.npz      tile and person vectors, boxes, joints and torso colors
      dense.npz        full-frame and tile vectors for the in-between frames that
                       refine a timestamp, with their times and video rows
      frames.npz       times float32 [N] (seconds from clip start),
                       video_idx int16 [N] (row into meta["videos"])
      meta.json        model ids, sampling parameters, per-video stats, timings

A second process opens the directory and answers queries without touching the
videos again. Indexes from earlier versions have no dense.npz. For those,
query.py decodes a short window from the source video instead.
"""

from __future__ import annotations

import json
import os
import time
import tempfile
from typing import Dict, List

import numpy as np

from .embed import ClipEmbedder, DEFAULT_MODEL
from .frames import Sampling, extract_frames, probe_duration

from .regions import POSE_ID, detail_views, encode_regions, load_pose
from PIL import Image

INDEX_VERSION = 3
DENSE_FACTOR = 3    # in-between frames bring the 2 fps grid to 6 fps


def encode_dense(paths, encoder):
    """Whole-frame and tile vectors, matching what query-time refinement computed."""
    full = encoder.embed_image_paths(paths)
    tiles = []
    for start in range(0, len(paths), 32):
        views = []
        for path in paths[start:start + 32]:
            with Image.open(path) as img:
                views.extend(detail_views(img.convert("RGB")))
        tiles.append(encoder.embed_crops(views))
    tiles = np.concatenate(tiles) if tiles else np.zeros((0, encoder.dim), np.float32)
    return full.astype(np.float16), tiles.reshape(len(paths), 3, -1).astype(np.float16)


def build_index(videos_dir: str, out_dir: str, fps: float = 2.0, width: int = 640,
                model_id: str | None = None, device: str | None = None,
                cache_dir: str | None = None, batch_size: int = 8,
                verbose: bool = True) -> Dict:
    model_id = model_id or DEFAULT_MODEL
    video_files = sorted(
        f for f in os.listdir(videos_dir) if f.lower().endswith((".mp4", ".mov", ".mkv", ".avi", ".webm"))
    )
    if not video_files:
        raise SystemExit(f"no video files found in {videos_dir}")

    os.makedirs(out_dir, exist_ok=True)
    if len({os.path.splitext(f)[0] for f in video_files}) != len(video_files):
        raise ValueError("each video needs a unique filename stem")

    started = time.perf_counter()
    embedder = ClipEmbedder(model_id=model_id, device=device, cache_dir=cache_dir, batch_size=batch_size)
    pose = load_pose(embedder.device)
    region_chunks = []
    dense_chunks = {"full": [], "tiles": [], "times": [], "video_idx": []}
    load_s = time.perf_counter() - started

    all_vectors: List[np.ndarray] = []
    times: List[float] = []
    video_idx: List[int] = []
    videos_meta = []

    for vi, name in enumerate(video_files):
        path = os.path.abspath(os.path.join(videos_dir, name))
        video_id = os.path.splitext(name)[0]
        with tempfile.TemporaryDirectory() as scratch:
            t0 = time.perf_counter()
            # One decode serves both grids. Every third frame is the search grid.
            all_paths, all_times = extract_frames(path, scratch, Sampling(fps=fps*DENSE_FACTOR, width=width))
            t_extract = time.perf_counter() - t0
            if not all_paths:
                raise ValueError(f"no frames sampled from {name}")
            frame_paths, frame_times = all_paths[::DENSE_FACTOR], all_times[::DENSE_FACTOR]
            between = [i for i in range(len(all_paths)) if i % DENSE_FACTOR]

            t0 = time.perf_counter()
            vectors = embedder.embed_image_paths(
                frame_paths,
                progress=(lambda done, total: print(f"  {video_id}: {done}/{total} frames", flush=True)) if verbose else None,
            )
            t_embed = time.perf_counter() - t0
            t0 = time.perf_counter()
            region_chunks.append(encode_regions(frame_paths, embedder, pose))
            t_regions = time.perf_counter() - t0
            t0 = time.perf_counter()
            if between:
                full, tiles = encode_dense([all_paths[i] for i in between], embedder)
                dense_chunks["full"].append(full)
                dense_chunks["tiles"].append(tiles)
                dense_chunks["times"].append(np.array([all_times[i] for i in between], np.float32))
                dense_chunks["video_idx"].append(np.full(len(between), vi, np.int16))
            t_dense = time.perf_counter() - t0

        all_vectors.append(vectors)
        times.extend(frame_times)
        video_idx.extend([vi] * len(frame_times))
        videos_meta.append({
            "video_id": video_id,
            "filename": name,
            "path_at_index_time": path,
            "duration_s": round(probe_duration(path), 3),
            "frames": len(frame_paths),
            "sampling_fps": fps,
            "frame_width_px": width,
            "extract_s": round(t_extract, 2),
            "embed_s": round(t_embed, 2),
            "regions_s": round(t_regions, 2),
            "dense_s": round(t_dense, 2),
        })
        if verbose:
            print(f"{video_id}: {len(frame_paths)} frames, extract {t_extract:.1f}s, embed {t_embed:.1f}s, regions {t_regions:.1f}s, dense {t_dense:.1f}s", flush=True)

    matrix = np.concatenate(all_vectors, axis=0)
    np.save(os.path.join(out_dir, "embeddings.npy"), matrix.astype(np.float16))
    np.savez_compressed(
        os.path.join(out_dir, "frames.npz"),
        times=np.asarray(times, dtype=np.float32),
        video_idx=np.asarray(video_idx, dtype=np.int16),
    )

    regions = {key: np.concatenate([chunk[key] for chunk in region_chunks])
               for key in region_chunks[0]}
    np.savez_compressed(os.path.join(out_dir, "regions.npz"), **regions)
    dense_file = os.path.join(out_dir, "dense.npz")
    dense = {key: np.concatenate(chunk) for key, chunk in dense_chunks.items() if chunk}
    if dense:
        np.savez_compressed(dense_file, **dense)
    elif os.path.exists(dense_file):
        os.remove(dense_file)
    total_s = time.perf_counter() - started
    meta = {
        "index_version": INDEX_VERSION,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "image_text_model": model_id,
            "revision": embedder.revision,
            "pose": POSE_ID,
            "embedding_dim": int(matrix.shape[1]),
            "weights_source": f"huggingface:{model_id}",
            "device": embedder.device,
            "input_size_px": embedder.image_size,
            "frame_preprocessing": "full frame squashed to square (no centre crop)",
        },
        "sampling": {
            "strategy": "uniform, one ffmpeg pass, timestamps from showinfo pts_time",
            "fps": fps,
            "refine_fps": fps * DENSE_FACTOR,
            "frame_width_px": width,
        },
        "counts": {
            "videos": len(video_files),
            "frames": int(matrix.shape[0]),
            "refine_frames": len(dense["times"]) if dense else 0,
            "index_bytes": 0,
            "person_views": int((regions["boxes"][:, :, 2] > 0).sum()),
            "tile_views": len(times)*3,
        },
        "timings": {
            "model_load_s": round(load_s, 2),
            "total_index_s": round(total_s, 2),
        },
        "videos": videos_meta,
    }
    # Count every file, including the digits of the size field itself.
    names = ["embeddings.npy", "frames.npz", "regions.npz"] + (["dense.npz"] if dense else [])
    array_bytes = sum(os.path.getsize(os.path.join(out_dir, f)) for f in names)
    while True:
        data = json.dumps(meta, indent=2).encode("utf-8")
        size = array_bytes + len(data)
        if size == meta["counts"]["index_bytes"]:
            break
        meta["counts"]["index_bytes"] = size
    with open(os.path.join(out_dir, "meta.json"), "wb") as fh:
        fh.write(data)
    return meta


class IndexReader:
    """Read-only view of a saved index."""

    def __init__(self, index_dir: str):
        self.dir = index_dir
        with open(os.path.join(index_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        self.embeddings = np.load(os.path.join(index_dir, "embeddings.npy")).astype(np.float32)
        # Restore unit length after float16 storage.
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings /= np.maximum(norms, 1e-12)
        with np.load(os.path.join(index_dir, "frames.npz")) as frames:
            self.times = frames["times"]
            self.video_idx = frames["video_idx"]
        self.regions = None
        if self.meta["index_version"] >= 2:
            with np.load(os.path.join(index_dir, "regions.npz")) as bundle:
                self.regions = {k: bundle[k].astype(np.float32) for k in bundle.files}
            for name in ("tiles", "people"):
                arr = self.regions[name]
                arr /= np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
            if any(len(v) != len(self.times) for v in self.regions.values()):
                raise RuntimeError("region count differs from timestamp count")
        self.dense = None
        dense_file = os.path.join(index_dir, "dense.npz")
        if self.meta["index_version"] >= 3 and os.path.exists(dense_file):
            with np.load(dense_file) as bundle:
                self.dense = {k: bundle[k] for k in bundle.files}
            for name in ("full", "tiles"):
                arr = self.dense[name].astype(np.float32)
                self.dense[name] = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
        self.video_ids = [v["video_id"] for v in self.meta["videos"]]
        if self.embeddings.shape[0] != self.times.shape[0]:
            raise RuntimeError("index is inconsistent: embeddings and timestamps differ in length")

    def video_path(self, video_id: str, videos_dir: str | None = None) -> str | None:
        for v in self.meta["videos"]:
            if v["video_id"] == video_id:
                if videos_dir:
                    candidate = os.path.join(videos_dir, v["filename"])
                    if os.path.exists(candidate):
                        return os.path.abspath(candidate)
                if os.path.exists(v["path_at_index_time"]):
                    return v["path_at_index_time"]
        return None

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])
