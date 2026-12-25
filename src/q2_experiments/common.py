"""Shared paths and the fixed, pre-regulation-change OpenF1 cohort.

Moved from experiments/phuong/src (Do Viet Phuong). Only paths changed: ROOT is the repo root,
outputs go to data/processed/q2_experiments and caches to data/cache/q2_experiments.
"""

from pathlib import Path
import os
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("F1_CLEAN", ROOT / "data" / "clean"))
OUT = ROOT / "data" / "processed" / "q2_experiments"
CACHE = ROOT / "data" / "cache" / "q2_experiments"
for directory in (OUT, CACHE):
    directory.mkdir(parents=True, exist_ok=True)

YEARS = (2023, 2024, 2025)
KEY = ["session_id", "driver_id"]
LAP = KEY + ["lap_number"]
SEED = 2010


def table(name):
    return pd.read_parquet(DATA / (name + ".parquet"))


def races(name):
    frame = table(name)
    return frame[frame.season.isin(YEARS) & frame.session_code.eq("R")].copy()


def dry_laps():
    laps = races("timing/laps")
    weather = table("timing/weather")
    # Exclude rain near lap midpoint in addition to the team's tyre/flag filters.
    laps = laps[laps.is_clean & laps.lap_start_utc.notna()].copy()
    laps["mid"] = laps.lap_start_utc + pd.to_timedelta(laps.lap_time_s / 2, unit="s")
    laps = pd.merge_asof(
        laps.sort_values("mid"),
        weather[["session_id", "date_utc", "rainfall"]].sort_values("date_utc"),
        left_on="mid",
        right_on="date_utc",
        by="session_id",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=90),
    )
    return laps[laps.rainfall.eq(False)].copy()


def mates():
    line = races("results/race_results")[KEY + ["constructor_id"]]
    pair = line.merge(
        line.rename(columns={"driver_id": "mate"}), on=["session_id", "constructor_id"]
    )
    return pair[pair.driver_id != pair.mate][KEY + ["mate"]]
