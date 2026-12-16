"""Paths, the freeze date and small helpers shared by the fetchers."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
# The team works from one frozen dataset: complete up to the 2026 United States GP, Practice 2.
# The downloaders ignore this date; progress.py and health.py use it to know what should be on disk.
# Move it forward when the dataset is refreshed.
FREEZE = pd.Timestamp("2026-10-24 16:00", tz="UTC")


def setup_logging(name: str) -> logging.Logger:
    log_dir = ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")],
    )
    return logging.getLogger(name)


def parse_years(spec: str) -> list[int]:
    """'2020-2026' or '2023,2025' -> list of years."""
    years: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            years.extend(range(int(a), int(b) + 1))
        else:
            years.append(int(part))
    return years


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write atomically so an interrupted run never leaves a half-written file that looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
