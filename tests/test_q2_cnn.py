"""Check the Q2 network on small made-up laps - run: python -m unittest tests.test_q2_cnn"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src import q2_cnn

NAMES = np.array(["alonso", "hamilton", "ocon"])


def made_up_laps(n=90):
    rng = np.random.default_rng(0)
    labels = np.arange(n) % len(NAMES)
    laps = rng.normal(size=(n, len(q2_cnn.CHANNELS), q2_cnn.SAMPLES)).astype(np.float32)
    laps += labels[:, None, None].astype(np.float32)
    return laps, labels


class SavedNetwork(unittest.TestCase):
    def setUp(self):
        self.laps, _ = made_up_laps()
        self.test = np.arange(60, 90)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.file = self.folder / "observed.npz"

        torch.manual_seed(42)
        self.model = q2_cnn.build_model(len(NAMES)).eval()
        self.mean = self.laps.mean(axis=(0, 2), keepdims=True)
        self.scale = self.laps.std(axis=(0, 2), keepdims=True)
        weights = {f"model.{name}": value.numpy() for name, value in self.model.state_dict().items()}
        np.savez(self.file, mean=self.mean, scale=self.scale, drivers=NAMES, **weights)
        digest = hashlib.sha256(self.file.read_bytes()).hexdigest()
        (self.folder / "expected.json").write_text(json.dumps({"file_sha256": {"observed.npz": digest}}),
                                                   encoding="utf-8")

    def test_saved_network_gives_the_same_scores(self):
        with torch.inference_mode():
            wanted = self.model(torch.from_numpy((self.laps[self.test] - self.mean) / self.scale)).numpy()
        scores, names = q2_cnn.predict_with_weights(self.laps, self.test, self.file, threads=1)
        np.testing.assert_allclose(scores, wanted, atol=1e-5)
        self.assertEqual(names.tolist(), NAMES.tolist())

    def test_changed_weights_stop(self):
        q2_cnn.check_weights(self.folder)
        self.file.write_bytes(self.file.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "does not match"):
            q2_cnn.check_weights(self.folder)

    def test_scoring_leaves_the_laps_unchanged(self):
        before = self.laps.copy()
        q2_cnn.predict_with_weights(self.laps, self.test, self.file, threads=1)
        np.testing.assert_array_equal(self.laps, before)


class Training(unittest.TestCase):
    def test_same_seed_gives_the_same_scores(self):
        laps, labels = made_up_laps()
        runs = [q2_cnn.fit_and_predict(laps.copy(), np.arange(60), np.arange(60, 90), labels[:60],
                                       epochs=2, seed=42, threads=1)[0] for _ in range(2)]
        np.testing.assert_array_equal(*runs)


if __name__ == "__main__":
    unittest.main()
