"""Regression test: a sampled frame's timestamp must match the picture it shows.

The test clip writes each frame's number into its pixels (grey level =
(frame mod 32) * 8), so after sampling we can read back which source frame was
kept and compare its true time with the timestamp the index records.

Before the fix (`fps=2` with ffmpeg's default rounding) the kept frame was up to
0.233 s *later* than its label on 30 fps footage.  With `round=up` the label is
correct to within one source frame.

Run with:  python -m unittest discover -s tests
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction

from PIL import Image

from videoseek.frames import Sampling, extract_frames, frames_in_window

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


def make_numbered_clip(path: str, rate: str, seconds: float) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"color=black:s=64x64:r={rate},format=gray,geq=lum='mod(N,32)*8'",
         "-t", str(seconds), "-c:v", "ffv1", path],
        check=True,
    )


def source_time(jpeg_path: str, label_s: float, src_fps: float) -> float:
    """True time of the source frame shown in `jpeg_path` (nearest to the label)."""
    with Image.open(jpeg_path) as img:
        value = img.convert("L").getpixel((img.width // 2, img.height // 2))
    residue = round(value / 8) % 32
    guess = round(label_s * src_fps)
    candidates = [f for f in range(max(guess - 40, 0), guess + 40) if f % 32 == residue]
    frame = min(candidates, key=lambda f: abs(f / src_fps - label_s))
    return frame / src_fps


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not on PATH")
class FrameTimestampTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def check_errors(self, paths, times, src_fps):
        self.assertGreater(len(paths), 0)
        tolerance = 1.0 / src_fps + 1e-6
        for path, label in zip(paths, times):
            err = source_time(path, label, src_fps) - label
            self.assertLessEqual(abs(err), tolerance,
                                 f"label {label:.3f}s shows a frame {err:+.3f}s away")

    def test_index_sampling_labels_match_content(self):
        for rate in ("30", "25", "30000/1001"):
            with self.subTest(source_fps=rate):
                clip = os.path.join(self.tmp, "clip.mkv")
                make_numbered_clip(clip, rate, 6)
                paths, times = extract_frames(clip, os.path.join(self.tmp, "frames"),
                                              Sampling(fps=2.0, width=64))
                self.check_errors(paths, times, float(Fraction(rate)))
                self.assertAlmostEqual(times[1] - times[0], 0.5, places=3)

    def test_search_grid_is_every_third_frame_of_the_fine_grid(self):
        # The index decodes once at 6 fps. The 2 fps pictures must not change.
        for rate in ("30", "25", "30000/1001"):
            with self.subTest(source_fps=rate):
                clip = os.path.join(self.tmp, "clip.mkv")
                make_numbered_clip(clip, rate, 6)
                a, ta = extract_frames(clip, os.path.join(self.tmp, "a"), Sampling(fps=2.0, width=64))
                b, tb = extract_frames(clip, os.path.join(self.tmp, "b"), Sampling(fps=6.0, width=64))
                self.assertEqual(len(a), len(b[::3]))
                for x, y, t, u in zip(a, b[::3], ta, tb[::3]):
                    self.assertAlmostEqual(t, u, places=2)
                    with open(x, "rb") as f, open(y, "rb") as g:
                        self.assertEqual(f.read(), g.read())

    def test_refinement_window_labels_match_content(self):
        clip = os.path.join(self.tmp, "clip.mkv")
        make_numbered_clip(clip, "30", 6)
        paths, times = frames_in_window(clip, 2.17, 3.17, fps=6.0,
                                        out_dir=os.path.join(self.tmp, "win"), width=64)
        self.check_errors(paths, times, 30.0)
        self.assertGreaterEqual(times[0], 2.17 - 1e-6)


if __name__ == "__main__":
    unittest.main()
