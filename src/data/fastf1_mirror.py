"""Download 2021-2022 timing and telemetry with FastF1 through its public mirror
(livetiming-mirror.fastf1.dev). F1's own archive now needs F1 TV auth, but the mirror still
serves 2021 and 2022, the two seasons before OpenF1 starts (2020 comes from tracinginsights.py).

Usage:  python -m src.data.fastf1_mirror --years 2021-2022

Output (data/raw/fastf1/<table>/<year>_<round>_<session>.parquet):
  laps            FastF1 lap table (31 FastF1 + 3 key columns: sector times, speed traps, tyre, stint, track status, ...)
  results         session classification incl. Q1-Q3, grid, status, team colour, headshots
  weather         air/track temp, humidity, pressure, rainfall, wind (1/min)
  race_control    race control messages
  track_status    green / yellow / SC / VSC / red periods
  session_status  started / finished / aborted timestamps
  car_data        all drivers: Date, RPM, Speed, nGear, Throttle, Brake, DRS (~3.7 Hz)
  pos_data        all drivers: Date, Status, X, Y, Z (~3.7 Hz)
FastF1's raw HTTP cache is kept in data/cache/fastf1 (can be deleted after the run).
"""
from __future__ import annotations

import argparse
import logging
import time

import fastf1
import pandas as pd
import requests

from .common import RAW, ROOT, parse_years, setup_logging, write_parquet

OUT = RAW / "fastf1"
MIRROR = "https://livetiming-mirror.fastf1.dev"
log = setup_logging("fastf1_mirror")
SESSION_CODES = {"Race": "R", "Qualifying": "Q", "Sprint": "S", "Sprint Qualifying": "SQ",
                 "Sprint Shootout": "SQ", "Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3"}
PRIORITY = list(SESSION_CODES)


class NoTimingData(Exception):
    pass


def rate_limited() -> bool:
    """True if one of FastF1's calls-per-hour limiters is currently full."""
    from fastf1.req import _SessionWithRateLimiting

    for limiters in _SessionWithRateLimiting._RATE_LIMITS.values():
        for lim in limiters:
            ts = getattr(lim, "_timestamps", None)
            if ts is not None and len(ts) == ts.maxlen and ts[0] > time.time() - lim._interval:
                return True
    return False


def on_mirror(api_path: str) -> bool:
    url = f"{MIRROR}{api_path}TimingData.jsonStream"
    for _ in range(3):
        try:
            return requests.get(url, headers={"Range": "bytes=0-50"}, timeout=60).status_code in (200, 206)
        except requests.RequestException:
            time.sleep(30)
    return True  # network trouble: let load() and the retry logic decide


def per_driver(data: dict) -> pd.DataFrame:
    frames = [df.assign(DriverNumber=num) for num, df in data.items()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def with_keys(df: pd.DataFrame, year: int, rnd: int, name: str) -> pd.DataFrame:
    df = pd.DataFrame(df).reset_index(drop=True)
    df.insert(0, "Year", year)
    df.insert(1, "RoundNumber", rnd)
    df.insert(2, "SessionName", name)
    return df


def fetch_session(year: int, rnd: int, name: str) -> None:
    stem = f"{year}_{rnd:02d}_{SESSION_CODES[name]}"
    if (OUT / "laps" / f"{stem}.parquet").exists():
        return
    s = fastf1.get_session(year, rnd, name)
    if not on_mirror(s.api_path):
        # 2021 sprints are archived as '..._Sprint_Qualifying/' but FastF1 asks for '..._Sprint/'.
        alt = s.api_path.replace("_Sprint/", "_Sprint_Qualifying/")
        if alt != s.api_path and on_mirror(alt):
            s.api_path = alt
        else:
            log.warning("%s: not on the mirror (not in F1's archive), skipping", stem)
            return
    s.load(laps=True, telemetry=True, weather=True, messages=True)
    try:
        laps = s.laps
    except Exception as e:
        # Either the session is missing on the mirror, or FastF1 hit its hourly call limit inside
        # load() (it swallows that error). Let the caller wait and retry before giving up.
        raise NoTimingData(stem) from e
    tables = {
        "results": s.results,
        "weather": getattr(s, "_weather_data", None),
        "race_control": getattr(s, "_race_control_messages", None),
        "track_status": getattr(s, "_track_status", None),
        "session_status": getattr(s, "_session_status", None),
        "car_data": per_driver(getattr(s, "_car_data", {}) or {}),
        "pos_data": per_driver(getattr(s, "_pos_data", {}) or {}),
    }
    for table, df in tables.items():
        write_parquet(with_keys(df if df is not None else pd.DataFrame(), year, rnd, name), OUT / table / f"{stem}.parquet")
    # laps last: its presence marks the session as complete for resuming.
    write_parquet(with_keys(laps, year, rnd, name), OUT / "laps" / f"{stem}.parquet")
    log.info("%s: %d laps, %d car_data rows, %d pos rows", stem, len(laps), len(tables["car_data"]), len(tables["pos_data"]))


def run(years: list[int]) -> None:
    cache = ROOT / "data" / "cache" / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    fastf1.set_log_level(logging.WARNING)
    jobs = []
    for year in years:
        sched = fastf1.get_event_schedule(year, include_testing=False)
        for ev in sched.itertuples():
            for i in range(1, 6):
                name = getattr(ev, f"Session{i}")
                if name in SESSION_CODES:
                    jobs.append((PRIORITY.index(name), year, int(ev.RoundNumber), name))
    log.info("%d sessions to fetch", len(jobs))
    # Two passes: the second retries sessions the first had to skip (fetch_session skips done ones).
    for _, year, rnd, name in sorted(jobs) + sorted(jobs):
        no_data_retries = 0
        while True:
            try:
                fetch_session(year, rnd, name)
            except fastf1.exceptions.RateLimitExceededError:
                # FastF1 caps itself at 500 calls/h (~20 sessions); wait and retry the same session.
                log.info("FastF1 hourly call limit reached, waiting 10 min")
                time.sleep(600)
                continue
            except NoTimingData:
                if not rate_limited():
                    # Not throttled, so the session really has no laps (e.g. 2021 Russia FP3, rained off).
                    log.warning("%s R%02d %s: on the mirror but no lap data (session not run?), skipping",
                                year, rnd, name)
                    break
                # FastF1's hourly limit hit inside load(); its window is 60 min, so wait up to that long.
                if no_data_retries < 6:
                    no_data_retries += 1
                    log.info("%s R%02d %s: no timing data, assuming rate limit; retry %d/6 in 10 min",
                             year, rnd, name, no_data_retries)
                    time.sleep(600)
                    continue
                log.warning("%s R%02d %s: no timing data after 6 retries, skipping", year, rnd, name)
            except Exception:
                log.exception("%s R%02d %s failed", year, rnd, name)
            break
    log.info("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2021-2022")
    run(parse_years(ap.parse_args().years))
