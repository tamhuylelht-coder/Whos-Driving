import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import OUT, KEY
from features import summarize, SAMPLES, FEATURES
from identify import predict
from forecast import past, simulate, predict_event
from radio import label
from pilot import app
from fastapi.testclient import TestClient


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

    def test_future_results_do_not_affect_history(self):
        events = ["2023_01_R", "2023_02_R", "2023_03_R"]
        df = pd.DataFrame(
            dict(session_id=events, driver_id=["a"] * 3, x=[10.0, 20.0, 400.0])
        )
        prior = past(df, "driver_id", "x", 5)
        self.assertTrue(np.isnan(prior.iloc[0]))
        self.assertEqual(prior.iloc[2], 15.0)
        with self.assertRaises(ValueError):
            past(pd.concat([df, df]), "driver_id", "x", 5)
        with self.assertRaises(ValueError):
            predict_event(df, df.iloc[-1:])

    def test_simulated_field(self):
        rng = np.random.default_rng(8)
        sim = simulate(
            np.arange(20), rng.normal(size=50), rng.integers(0, 50, size=(1000, 20))
        )
        self.assertAlmostEqual(sim.win.sum(), 1)
        self.assertAlmostEqual(sim.podium.sum(), 3)
        self.assertAlmostEqual(sim.expected_finish.sum(), 210)
        self.assertTrue(sim.podium.ge(sim.win).all())

    def test_instructions(self):
        self.assertEqual(label("Keep pushing now"), "push")
        self.assertEqual(label("Don't push now"), "other")
        self.assertEqual(label("protect the rears"), "save")
        self.assertEqual(label("Let's attack Oscar"), "attack")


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


@unittest.skipUnless((OUT / "forecasts.csv").exists(), "Run the full pilot first")
class PilotResults(unittest.TestCase):
    def test_replay(self):
        d = pd.read_csv(OUT / "forecasts.csv")
        self.assertFalse(d.duplicated(KEY + ["model"]).any())
        self.assertEqual(d.session_id.nunique(), 48)
        g = d.groupby(["session_id", "model"])
        self.assertEqual(len(g), 144)
        np.testing.assert_allclose(g.win.sum(), 1)
        np.testing.assert_allclose(g.podium.sum(), 3)
        np.testing.assert_allclose(
            g.expected_finish.sum(), g.size() * (g.size() + 1) / 2
        )
        self.assertTrue(d.podium.ge(d.win).all())
        self.assertTrue(d.groupby(KEY).size().eq(3).all())

    def test_custom_grid(self):
        with TestClient(app) as client:
            route = "/races/2025_24_R"
            rows = client.get(route).json()["drivers"]
            ids = [d["driver_id"] for d in sorted(rows, key=lambda r: r["grid"])]
            self.assertEqual(
                client.post(route + "/simulate", json=ids[:-1]).status_code, 422
            )
            replay = client.post(route + "/simulate", json=ids).json()["drivers"]
            self.assertEqual(replay, rows)
            swapped = client.post(route + "/simulate", json=ids[::-1]).json()["drivers"]
            self.assertNotEqual(swapped[0]["driver_id"], rows[0]["driver_id"])
            self.assertAlmostEqual(sum(d["win"] for d in swapped), 1)

    def test_api(self):
        with TestClient(app) as client:
            self.assertEqual(len(client.get("/races").json()), 48)
            self.assertEqual(client.get("/races/future").status_code, 404)
            self.assertEqual(client.get("/races/2025_24_R?model=bad").status_code, 400)
            rows = client.get("/races/2025_24_R?model=radio").json()["drivers"]
            self.assertEqual(len(rows), 20)
            self.assertNotIn("position", rows[0])
            self.assertIsInstance(client.get("/races/2024_03_R/radio").json(), list)


if __name__ == "__main__":
    unittest.main()
