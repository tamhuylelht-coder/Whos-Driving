"""Download the community datasets that were evaluated against the API data
(compare.py does the comparison; the decision on each is in notebook 01, section 3.3.7).

Usage:  python -m src.data.external

Output (data/raw/external/):
  hf_3amthoughts_results.parquet    race results 1999-2026 (HF 3amthoughts/formula-1-detailed-1999-2026, MIT)
  hf_vadera_<file>.parquet          per-driver race summaries 2023-25 (HF Vadera007/Formula_1_Dataset, MIT)
  hf_team_radio.parquet             team radio transcriptions 2018-2025, audio not downloaded
                                    (HF MikCil/f1-team-radio, CC-BY-4.0)
  kaggle_race_events/<table>.parquet  red flags, safety cars, VSC laps, fatal accidents
                                    (Kaggle jtrotman/formula-1-race-events, CC0, from Wikipedia)
"""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd

from .common import RAW, setup_logging, write_parquet
from .http import RateLimitedClient

OUT = RAW / "external"
log = setup_logging("external")
hf = RateLimitedClient("https://huggingface.co", min_interval=0.5)
hf_rows = RateLimitedClient("https://datasets-server.huggingface.co", min_interval=1.0)


def get_bytes(url: str) -> bytes:
    r = hf.session.get(url, timeout=300)
    r.raise_for_status()
    return r.content


def three_am() -> None:
    raw = get_bytes("https://huggingface.co/datasets/3amthoughts/formula-1-detailed-1999-2026/resolve/main/"
                    "f1_full_dataset_1999_2026.jsonl")
    df = pd.read_json(io.BytesIO(raw), lines=True)
    write_parquet(df, OUT / "hf_3amthoughts_results.parquet")
    log.info("3amthoughts: %d rows x %d cols", *df.shape)


def vadera() -> None:
    for f in ("f1_data_2023_Bahrain.csv", "f1_historical_data.csv", "f1_historical_data_with_features.csv"):
        df = pd.read_csv(io.BytesIO(get_bytes(f"https://huggingface.co/datasets/Vadera007/Formula_1_Dataset/resolve/main/{f}")))
        write_parquet(df, OUT / f"hf_vadera_{f.removesuffix('.csv')}.parquet")
        log.info("vadera %s: %d rows x %d cols", f, *df.shape)


def team_radio() -> None:
    """All columns except the audio bytes, via the HF dataset viewer API (100 rows per call)."""
    rows, offset = [], 0
    while True:
        page = hf_rows.get_json("rows", params={"dataset": "MikCil/f1-team-radio", "config": "default",
                                                "split": "train", "offset": offset, "length": 100})
        rows += [{k: v for k, v in r["row"].items() if k != "audio"} for r in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            break
    df = pd.DataFrame(rows)
    df["message_timestamp"] = pd.to_datetime(df["message_timestamp"], utc=True, format="ISO8601")
    write_parquet(df, OUT / "hf_team_radio.parquet")
    log.info("team radio: %d rows x %d cols", *df.shape)


def race_events() -> None:
    raw = get_bytes("https://www.kaggle.com/api/v1/datasets/download/jtrotman/formula-1-race-events")
    z = zipfile.ZipFile(io.BytesIO(raw))
    for name in z.namelist():
        if name.endswith(".csv"):
            df = pd.read_csv(z.open(name))
        else:  # virtual_safety_car_estimates.json: {"<year> <race>": [laps under VSC]}
            df = pd.DataFrame([{"race": k, "lap": lap} for k, laps in json.load(z.open(name)).items() for lap in laps])
        write_parquet(df, OUT / "kaggle_race_events" / f"{name.rsplit('.', 1)[0]}.parquet")
        log.info("race events %s: %d rows x %d cols", name, *df.shape)


if __name__ == "__main__":
    three_am()
    vadera()
    race_events()
    team_radio()
