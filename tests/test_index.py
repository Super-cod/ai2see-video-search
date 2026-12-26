"""Persist and reload an index with fake embeddings, without a download."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoseek.index import IndexReader, build_index


class IndexTests(unittest.TestCase):
    def test_disk_size_stems_and_reloading_without_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "different path"
            source.mkdir()
            clip = source / "camera.left.mp4"
            clip.touch()
            out = root / "db"
            with patch("videoseek.index.ClipEmbedder") as model, \
                    patch("videoseek.index.extract_frames", return_value=(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], [0., .17, .33, .5])) as extract, \
                    patch("videoseek.index.probe_duration", return_value=1.), \
                    patch("videoseek.index.load_pose"), \
                    patch("videoseek.index.encode_dense", return_value=(
                        np.array([[3., 4.], [0., 2.]]), np.ones((2, 3, 2)))) as dense, \
                    patch("videoseek.index.encode_regions") as regions:
                regions.return_value = {"boxes": np.zeros((2, 1, 4)), "tiles": np.zeros((2, 3, 2)),
                                        "people": np.ones((2, 1, 2))}
                encoder = model.return_value
                encoder.device, encoder.image_size, encoder.revision = "cpu", 224, "test"
                encoder.embed_image_paths.return_value = np.array([[.6, .8], [0., 1.]])
                meta = build_index(source, out, verbose=False)
            self.assertEqual({f.name for f in out.iterdir()},
                             {"embeddings.npy", "frames.npz", "meta.json", "regions.npz", "dense.npz"})
            self.assertEqual(extract.call_args.args[2].fps, 6.)
            self.assertEqual(encoder.embed_image_paths.call_args.args[0], ["a.jpg", "d.jpg"])
            self.assertEqual(dense.call_args.args[0], ["b.jpg", "c.jpg"])
            self.assertEqual(meta["counts"]["index_bytes"], sum(f.stat().st_size for f in out.iterdir()))
            clip.unlink()
            database = IndexReader(out)
            self.assertEqual(database.regions["tiles"].shape, (2, 3, 2))
            np.testing.assert_allclose(np.linalg.norm(database.regions["people"], axis=-1), 1., atol=1e-6)
            self.assertEqual(database.video_ids, ["camera.left"])
            self.assertIsNone(database.video_path("camera.left"))
            np.testing.assert_allclose(np.linalg.norm(database.embeddings, axis=1), 1., atol=1e-6)
            np.testing.assert_array_equal(database.times, [0., .5])
            np.testing.assert_allclose(database.dense["times"], [.17, .33], atol=1e-6)
            np.testing.assert_allclose(database.dense["full"], [[.6, .8], [0., 1.]], atol=1e-6)
