import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import OUT, KEY
from forecast import past, simulate, predict_event
from radio import label
from pilot import app
from fastapi.testclient import TestClient


class Mechanics(unittest.TestCase):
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
