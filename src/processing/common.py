"""Shared helpers for turning data/raw (one folder per source) into data/clean (one table per entity).

Keys used everywhere in data/clean:
  session_id  '<season>_<round:02d>_<code>'  e.g. 2023_05_R, 2021_10_S; testing '<season>_T<n>_D<day>'
              codes: FP1 FP2 FP3 Q SQ S R (race weekend), D1 D2 D3 (pre-season testing days)
  driver_id   Jolpica/Ergast driver id, e.g. 'max_verstappen' ; FP1 and test drivers that Jolpica
              never lists get a 'first_last' id (driver_id_in_jolpica = False in session_drivers)
  All timestamps are UTC (tz-aware); all durations are float seconds (suffix _s).
"""
from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.common import RAW, ROOT, setup_logging

CLEAN = ROOT / "data" / "clean"
log = setup_logging("processing")
warnings.filterwarnings("ignore", message=".*concatenation with empty or all-NA.*")

SESSION_CODES = {"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3", "Qualifying": "Q",
                 "Sprint Qualifying": "SQ", "Sprint Shootout": "SQ", "Sprint": "S", "Race": "R",
                 "Day 1": "D1", "Day 2": "D2", "Day 3": "D3"}
CODE_ORDER = ["D1", "D2", "D3", "FP1", "FP2", "FP3", "SQ", "Q", "S", "R"]


def read_dir(path: Path, pattern: str = "*.parquet", columns: list[str] | None = None) -> pd.DataFrame:
    """Concatenate the per-session files of one raw folder. Files are read one by one because an
    all-empty column is stored with a 'null' type in some files, which pyarrow cannot merge."""
    path = Path(path)
    if path.is_file():
        return pd.read_parquet(path, columns=columns)
    frames = [pd.read_parquet(f) for f in sorted(path.rglob(pattern))]
    frames = [f.dropna(axis=1, how="all") for f in frames if len(f)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    return out.reindex(columns=columns) if columns else out


def write(df: pd.DataFrame, rel: str) -> None:
    """Atomic zstd Parquet write under data/clean."""
    path = CLEAN / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for c in df.columns[df.dtypes.eq(object)]:  # mixed int/str columns (e.g. position_text) -> string
        if df[c].dropna().map(type).nunique() > 1:
            df[c] = df[c].map(lambda v: v if pd.isna(v) else str(v)).astype("string")
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd", compression_level=9)
    os.replace(tmp, path)
    log.info("wrote %-45s %9d rows, %6.1f MB", rel, len(df), path.stat().st_size / 1e6)


def session_id(season, rnd, code) -> str:
    return f"{int(season)}_{rnd if isinstance(rnd, str) else f'{int(rnd):02d}'}_{code}"


def to_utc(s: pd.Series) -> pd.Series:
    """Naive timestamps in the raw files are UTC (FastF1, TracingInsights); make them tz-aware."""
    s = pd.to_datetime(s, errors="coerce", format="mixed") if not pd.api.types.is_datetime64_any_dtype(s) else s
    return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")


def seconds(s: pd.Series) -> pd.Series:
    """Durations (timedelta or numeric strings) -> float seconds."""
    if pd.api.types.is_timedelta64_dtype(s):
        return s.dt.total_seconds()
    return pd.to_numeric(s, errors="coerce")


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({"None": None, "": None}), errors="coerce")


# --- neutralised periods (SC / VSC / red flag) from race-control messages ------------------
_SC_START = re.compile(r"^(VIRTUAL SAFETY CAR|VSC|SAFETY CAR) DEPLOYED")
_RESUME = re.compile(r"TRACK CLEAR|GREEN LIGHT|PIT EXIT OPEN")


_SC_IN = re.compile(r"^SAFETY CAR (IN THIS LAP|WILL ENTER (THE )?PITS)")
_VSC_END = re.compile(r"^(VIRTUAL SAFETY CAR|VSC) ENDING")
_RESUME_AT = re.compile(r"WILL RESUME AT (\d{1,2}):(\d{2})")


def _local_to_utc(t: pd.Timestamp, hh: int, mm: int) -> pd.Timestamp:
    """Local clock time hh:mm announced at UTC time t -> UTC. The time zone is unknown, so take the
    nearest whole-hour offset that puts it after the announcement (restarts are announced ~10-30 min ahead)."""
    cands = [t.normalize() + pd.Timedelta(days=day, hours=hh - off, minutes=mm)
             for off in range(-12, 15) for day in (-1, 0, 1)]
    after = [c for c in cands if c >= t]
    return min(after) if after else t


def neutralised_intervals(rc: pd.DataFrame, session_end: pd.Timestamp | None = None,
                          is_race: bool = False) -> list[tuple]:
    """rc: one session's race control (date_utc, message, flag). Returns [(start, end, kinds)].
    One neutral period runs from the first SC / VSC / red flag until the track is green again:
      * Safety Car (and a red flag in a race, which restarts behind the Safety Car): until the first
        TRACK CLEAR / GREEN LIGHT after 'SAFETY CAR IN THIS LAP' (or +120 s if none follows);
      * VSC only: 15 s after 'VSC ENDING';
      * red flag outside a race: until the pit exit opens again (or 'WILL NOT BE RESUMED')."""
    rc = rc.sort_values("date_utc")
    msgs = list(zip(rc.date_utc, rc.message.fillna("").str.upper(), rc.flag.fillna("")))
    end_default = session_end if pd.notna(session_end) else (rc.date_utc.max() if len(rc) else None)
    out, start, kinds, sc_like, sc_in, announced = [], None, set(), False, None, False
    lag = pd.Timedelta(seconds=120)

    def close(t, by_announcement=False):
        nonlocal start, kinds, sc_like, sc_in, announced
        out.append((start, t, "+".join(sorted(kinds)), by_announcement))
        start, kinds, sc_like, sc_in, announced = None, set(), False, None, False

    for t, m, f in msgs:
        # after a red flag the restart time is announced in local time ('RACE WILL RESUME AT 15:33'),
        # sometimes more than once if it is postponed; from 2026 the restart is often not followed by
        # 'SAFETY CAR IN THIS LAP'
        hm = _RESUME_AT.search(m)
        if hm and start is None and out and out[-1][3]:  # restart postponed: reopen that red flag
            start, kinds, sc_like = out[-1][0], set(out[-1][2].split("+")), True
            out.pop()
        if hm and start is not None and sc_like and (sc_in is None or announced):
            sc_in, announced = _local_to_utc(t, int(hm[1]), int(hm[2])) + pd.Timedelta(seconds=60), True
        if sc_in is not None and t > sc_in + 2 * lag and not _SC_IN.search(m):  # no green after the SC came in
            close(sc_in + lag, by_announcement=announced)
        kind = ("VSC" if m.startswith(("VIRTUAL", "VSC")) else "SC") if _SC_START.search(m) else \
               ("RED" if f == "RED" or m.startswith("RED FLAG") else None)
        if kind:
            start = t if start is None else start
            kinds.add(kind)
            if kind == "SC" or (kind == "RED" and is_race):
                sc_like, sc_in = True, None
            continue
        if start is None:
            continue
        if sc_like:
            if _SC_IN.search(m):
                sc_in, announced = t, False
            elif sc_in is not None and t >= sc_in and _RESUME.search(m):
                close(t)
        elif kinds == {"VSC"} and (_VSC_END.search(m) or _RESUME.search(m)):
            close(t + pd.Timedelta(seconds=15) if _VSC_END.search(m) else t)
        elif "RED" in kinds and ("PIT EXIT OPEN" in m or "WILL NOT BE RESUMED" in m):
            close(t)
    if start is not None:
        close(sc_in + lag if sc_in is not None else end_default)
    return [iv[:3] for iv in out if pd.notna(iv[1])]


def overlaps(starts: pd.Series, ends: pd.Series, intervals: list[tuple]) -> np.ndarray:
    """True where [start, end) overlaps any interval (NaT never overlaps)."""
    hit = np.zeros(len(starts), dtype=bool)
    s = starts.dt.tz_convert(None).to_numpy("datetime64[ns]")
    e = ends.dt.tz_convert(None).to_numpy("datetime64[ns]")
    for a, b, _ in intervals:
        hit |= (s < np.datetime64(b.tz_convert(None), "ns")) & (e > np.datetime64(a.tz_convert(None), "ns"))
    return hit
