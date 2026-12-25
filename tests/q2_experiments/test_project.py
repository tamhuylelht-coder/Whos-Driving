"""Tests for src/q2_experiments. Run from the repo root: python -m unittest tests.q2_experiments.test_project"""
import unittest

import numpy as np
import pandas as pd

from src.q2_experiments.common import OUT
from src.q2_experiments.features import summarize, SAMPLES, FEATURES
from src.q2_experiments.identify import predict


class Mechanics(unittest.TestCase):
    def test_lap_channels_and_gaps(self):
        t = np.arange(0, 90, 0.25)
        brake = (t % 10 < 2).astype(float)
        raw = np.array(
            [
                t,
                t * 50,
                180 - 50 * brake,
                100 - 100 * brake,
                brake,
                6 - brake,
                10000 + brake,
            ]
        ).T
        corners = np.arange(600, 4400, 500)
        row, x = summarize(raw, 90, corners)
        self.assertEqual(x.shape, (5, SAMPLES))
        self.assertAlmostEqual(row["brake_lead_m"], 100)
        self.assertTrue(set(np.unique(x[2])) <= {0.0, 1.0})
        self.assertIsNone(summarize(raw[:-40], 90, corners))
        self.assertTrue(
            set(FEATURES).isdisjoint(
                [
                    "driver_number",
                    "driver_id",
                    "position",
                    "grid",
                    "team_name",
                    "constructor_id",
                ]
            )
        )

    def test_pair_credit_and_unknown_driver(self):
        laps = pd.DataFrame(
            dict(
                driver_id=["a", "b", "c"],
                mate=["b", "a", "a"],
                session_id=["S"] * 3,
                lap_number=[2] * 3,
            )
        )
        result = predict(
            np.array([[0.5, 0.5], [0.4, 0.6], [1.0, 0.0]]),
            np.array(["a", "b"]),
            laps,
            "test",
        )
        self.assertEqual(result.team_credit.tolist()[:2], [0.5, 1.0])
        self.assertTrue(pd.isna(result.team_credit.iloc[2]))
        self.assertFalse(result.known.iloc[2])


class SavedResults(unittest.TestCase):
    @unittest.skipUnless(
        (OUT / "identification_by_race.csv").exists(), "Run the Q2 benchmark first"
    )
    def test_holdouts(self):
        frames = [pd.read_csv(OUT / f"split_{y}.csv") for y in (2023, 2024, 2025)]
        for f in frames:
            self.assertLess(f.session_id[f.train].max(), f.session_id[~f.train].min())
        results = pd.read_csv(OUT / "identification_by_race.csv")
        self.assertTrue(results.groupby("session_id").n.nunique().eq(1).all())
        self.assertEqual(results.model.nunique(), 4)
        self.assertEqual(
            results.session_id.nunique(), sum((~f.train).sum() for f in frames)
        )


if __name__ == "__main__":
    unittest.main()
