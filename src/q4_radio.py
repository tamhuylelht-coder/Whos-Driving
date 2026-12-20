"""Q4: find the radio clips recorded during a race and the lap of each recording.

Used by src/q4_voice.py and by notebooks/05_Q4_radio.ipynb, where the Q4 analysis itself lives.

Input:  data/clean/radio/radio_clips.parquet, data/clean/timing/laps.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.common import ROOT

CLEAN = ROOT / "data" / "clean"
PROCESSED = ROOT / "data" / "processed"


# --- step 1: usable clips --------------------------------------------------------------------------
def recorded_time(clips: pd.DataFrame) -> pd.Series:
    """When the message was recorded. date_utc is when F1 published the clip, up to minutes later;
    the file name ('..._20240302_181502.mp3') holds the recording time in some local clock. The clock's
    offset is the multiple of 30 minutes that puts the recording 0-100 s before publication."""
    local = pd.to_datetime(clips.audio_file.str.extract(r"_(\d{8}_\d{6})\.")[0],
                           format="%Y%m%d_%H%M%S", errors="coerce").dt.tz_localize("UTC")
    delay = (clips.date_utc - local).dt.total_seconds()
    k = np.floor((delay + 5) / 1800)
    ok = (delay - k * 1800).between(-5, 100)
    # an offset counts only if several clips of the race share it (clips republished in a batch do not fit)
    n = clips[ok].assign(k=k[ok]).groupby(["session_id", "k"]).size().rename("n").reset_index()
    n["share"] = n.n / n.groupby("session_id").n.transform("sum")
    n = n[(n.n >= 3) & (n.share >= 0.05)]
    known = set(zip(n.session_id, n.k))
    ok &= pd.Series([pair in known for pair in zip(clips.session_id, k)], index=clips.index)
    single = n[n.share >= 0.9].set_index("session_id").k  # races with one clear clock: use it for the rest
    k = k.where(ok).fillna(clips.session_id.map(single))
    return local + pd.to_timedelta(k * 1800, unit="s")


def race_clips() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clips recorded while the driver was racing, with the lap of the recording, and the count table."""
    r = pd.read_parquet(CLEAN / "radio" / "radio_clips.parquet")
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet",
                           columns=["session_id", "session_code", "driver_number", "lap_number", "lap_start_utc", "lap_end_utc"])
    laps = laps[laps.session_code.eq("R") & laps.lap_start_utc.notna()].drop(columns="session_code")
    steps = {}
    c = r[r.session_code.eq("R")]
    steps["race clips"] = c
    c = c[c.season.ne(2022)]
    steps["without 2022 (audio deleted)"] = c
    c = c[c.audio_ok.fillna(False).astype(bool) & c.transcription.notna()]
    steps["with audio and text"] = c
    c = c.assign(recorded_utc=recorded_time(c)).dropna(subset=["recorded_utc"])
    steps["with a recording time"] = c
    c = pd.merge_asof(c.drop(columns="lap_number").sort_values("recorded_utc"), laps.sort_values("lap_start_utc"),
                      left_on="recorded_utc", right_on="lap_start_utc", by=["session_id", "driver_number"])
    last = laps.groupby(["session_id", "driver_number"]).lap_number.max().rename("last_lap")
    c = c.join(last, on=["session_id", "driver_number"])
    into_lap = (c.recorded_utc - c.lap_start_utc).dt.total_seconds()
    after_race = c.lap_number.eq(c.last_lap) & ((c.recorded_utc > c.lap_end_utc) | (into_lap > 150))
    c = c[c.lap_number.notna() & ~after_race].reset_index(drop=True)
    steps["during the race"] = c
    counts = pd.DataFrame({k: v.groupby("season").size() for k, v in steps.items()}).T.fillna(0).astype(int)
    counts["total"] = counts.sum(axis=1)
    return c, counts
