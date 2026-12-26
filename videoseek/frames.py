"""Frame sampling.

We sample uniformly at a fixed frame rate with a single ffmpeg pass and read the
timestamp of every written frame from ffmpeg's `showinfo` filter.

Timestamp note.  After the `fps` filter, showinfo prints the output slot time
(0, 0.5, 1.0 ... at 2 fps), not the source frame's own time.  With the filter's
default rounding (`round=near`) each slot keeps the *last* source frame that
rounds into it, so the picture shown is up to half a sampling interval later
than its label (0.233 s at 2 fps on 30 fps footage).  We therefore use
`round=up`, which keeps the source frame at or just before the slot time: the
label is then correct to within one source frame (0-33 ms on 30 fps footage).
`tests/test_frames.py` checks this on a clip whose frame numbers are written
into the pixels. Between consecutive samples the closest grid point is at
most half an interval away. This is not a bound on retrieval error.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
from dataclasses import dataclass
from typing import List, Tuple

_PTS_RE = re.compile(r"pts_time:([0-9]+\.?[0-9]*)")


def _fps_filter(fps: float) -> str:
    """Uniform sampling whose output label matches the frame it shows.

    `round=up` keeps the source frame at or just before each output slot; the
    default `round=near` keeps the last frame before the next slot instead, which
    shifts the content up to half a sampling interval past its label.
    """
    return f"fps={fps}:round=up"


@dataclass
class Sampling:
    fps: float
    width: int
    jpeg_quality: int = 3


def probe_duration(path: str) -> float:
    """Duration in seconds, from the container."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def extract_frames(video_path: str, out_dir: str, sampling: Sampling) -> Tuple[List[str], List[float]]:
    """Write JPEG frames for `video_path` into `out_dir`.

    Returns (frame paths in order, timestamps in seconds from the start of the
    clip).  Frames are scaled to `sampling.width` with the aspect ratio kept; the
    embedder squashes them to the model's square input later.
    """
    os.makedirs(out_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(out_dir, "*.jpg")):
        os.remove(stale)

    pattern = os.path.join(out_dir, "%06d.jpg")
    vf = f"{_fps_filter(sampling.fps)},scale={sampling.width}:-2,showinfo"
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-v", "info", "-i", video_path,
        "-vf", vf, "-q:v", str(sampling.jpeg_quality),
        "-start_number", "0", pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {video_path}:\n{proc.stderr[-2000:]}")

    times = [float(m) for m in _PTS_RE.findall(proc.stderr)]
    paths = sorted(glob.glob(os.path.join(out_dir, "*.jpg")))
    if len(paths) != len(times):
        raise RuntimeError(
            f"frame/timestamp mismatch for {video_path}: {len(paths)} frames, {len(times)} timestamps"
        )
    return paths, times


def frame_at(video_path: str, time_s: float, out_path: str, width: int = 960) -> str:
    """Grab a single frame at `time_s` (used for contact sheets and refinement)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-v", "error",
        "-ss", f"{max(time_s, 0.0):.3f}", "-i", video_path,
        "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "2", out_path, "-y",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_path


def frames_in_window(video_path: str, start_s: float, end_s: float, fps: float,
                     out_dir: str, width: int) -> Tuple[List[str], List[float]]:
    """Frames between start_s and end_s at `fps`, timestamps absolute."""
    os.makedirs(out_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(out_dir, "*.jpg")):
        os.remove(stale)
    pattern = os.path.join(out_dir, "%06d.jpg")
    vf = f"{_fps_filter(fps)},scale={width}:-2,showinfo"
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-v", "info",
        "-ss", f"{max(start_s, 0.0):.3f}", "-t", f"{max(end_s - start_s, 0.05):.3f}",
        "-i", video_path, "-vf", vf, "-q:v", str(3), "-start_number", "0", pattern, "-y",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg window extraction failed: {proc.stderr[-1000:]}")
    rel = [float(m) for m in _PTS_RE.findall(proc.stderr)]
    paths = sorted(glob.glob(os.path.join(out_dir, "*.jpg")))
    if len(paths) != len(rel):
        raise RuntimeError(f"window has {len(paths)} frames but {len(rel)} timestamps")
    return paths, [max(start_s, 0.0) + t for t in rel]
