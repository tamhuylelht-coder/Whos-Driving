"""Check the saved Q2 network on small made-up laps - run: python -m unittest tests.test_q2_cnn"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import q2_cnn

NAMES = np.array(["alonso", "hamilton", "ocon"])


def made_up_laps(n=90):
    rng = np.random.default_rng(0)
    labels = np.arange(n) % len(NAMES)
    laps = rng.normal(size=(n, len(q2_cnn.CHANNELS), q2_cnn.SAMPLES)).astype(np.float32)
    laps += labels[:, None, None].astype(np.float32)
    return laps, labels


def train(laps, labels):
    return q2_cnn.fit_model(laps, np.arange(60), labels[:60], epochs=2, seed=42, threads=1)


class SavedNetwork(unittest.TestCase):
    def setUp(self):
        self.laps, self.labels = made_up_laps()
        self.model, self.mean, self.scale, _ = train(self.laps, self.labels)
        self.scores = q2_cnn.predict(self.model, self.mean, self.scale, self.laps[60:], threads=1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "observed.npz"
        q2_cnn.save_model(self.file, self.model, self.mean, self.scale, NAMES)

    def test_loaded_network_gives_the_same_scores(self):
        loaded = q2_cnn.load_model(self.file, NAMES)
        scores = q2_cnn.predict(*loaded, self.laps[60:], threads=1)
        np.testing.assert_array_equal(scores, self.scores)

    def test_saving_twice_gives_the_same_file(self):
        again = self.file.with_name("again.npz")
        q2_cnn.save_model(again, self.model, self.mean, self.scale, NAMES)
        self.assertEqual(again.read_bytes(), self.file.read_bytes())

    def test_wrong_driver_list_stops(self):
        for wrong in (NAMES[::-1], NAMES[:2], np.array(["alonso", "hamilton", "sainz"])):
            with self.assertRaisesRegex(ValueError, "drivers"):
                q2_cnn.load_model(self.file, wrong)

    def test_same_seed_trains_the_same_network(self):
        scores = q2_cnn.predict(*train(self.laps, self.labels)[:3], self.laps[60:], threads=1)
        np.testing.assert_array_equal(scores, self.scores)

    def test_predicting_leaves_the_laps_unchanged(self):
        before = self.laps[60:].copy()
        q2_cnn.predict(self.model, self.mean, self.scale, self.laps[60:], threads=1)
        np.testing.assert_array_equal(self.laps[60:], before)


if __name__ == "__main__":
    unittest.main()
