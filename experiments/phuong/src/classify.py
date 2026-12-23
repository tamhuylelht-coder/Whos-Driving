"""Score a single anonymous lap, using the season's frozen holdout models."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch
import subprocess
import sys
from common import CACHE, YEARS, table
from features import CHANNELS, FEATURES, summarize
from cnn import network


def classify(path, year, round_number, duration):
    lap = pd.read_parquet(path).sort_values("lap_time_s")
    for key in ["driver_number", "lap_number", "session_id"]:
        if key in lap and lap[key].nunique() != 1:
            raise ValueError("Supply exactly one lap")
    c = table("track/corners")
    corners = c[(c.season == year) & (c["round"] == round_number)].distance_m.to_numpy()
    if not len(corners):
        raise ValueError("No corner map for this round")
    raw = lap[["lap_time_s", "distance_m"] + CHANNELS].to_numpy(
        dtype=float, na_value=np.nan
    )
    result = summarize(raw, duration, corners)
    if result is None:
        raise ValueError("Lap failed coverage or telemetry checks")
    row, trace = result
    names = json.loads((CACHE / f"classes_{year}.json").read_text())
    x = [row[key] for key in FEATURES]
    worker = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("boost.py")), str(year)],
        input=json.dumps(x),
        text=True,
        capture_output=True,
        check=True,
    )
    boosted = np.array(json.loads(worker.stdout))
    checkpoint = torch.load(
        CACHE / f"cnn_{year}.pt", map_location="cpu", weights_only=True
    )
    net = network(len(names))
    net.load_state_dict(checkpoint["weights"])
    net.eval()
    with torch.no_grad():
        z = (torch.from_numpy(trace)[None] - checkpoint["mean"]) / checkpoint[
            "sd"
        ].clamp_min(1e-6)
        cnn = net(z).softmax(dim=1)[0].numpy()
    params = json.loads((CACHE / f"logistic_{year}.json").read_text())
    assert params["columns"] == FEATURES and params["names"] == names
    logits = (
        np.array(params["coef"]) @ ((np.array(x) - params["mean"]) / params["scale"])
        + params["intercept"]
    )
    linear = np.exp(logits - logits.max())
    guesses = {}
    for name, scores in [
        ("Logistic", linear / linear.sum()),
        ("XGBoost", boosted),
        ("1D CNN", cnn),
    ]:
        guesses[name] = {names[i]: float(scores[i]) for i in np.argsort(-scores)[:3]}
    return guesses


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("year", type=int, choices=YEARS)
    p.add_argument("round", type=int)
    p.add_argument("seconds", type=float)
    a = p.parse_args()
    print(json.dumps(classify(a.path, a.year, a.round, a.seconds), indent=2))
