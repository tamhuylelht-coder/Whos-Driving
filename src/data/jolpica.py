"""Download calendar, results, grids, qualifying, sprints, standings, pit stops and lap timings
from the Jolpica-F1 API. Every field the API returns is kept (nested objects are flattened into
snake_case columns, e.g. Driver.dateOfBirth -> driver_date_of_birth); time strings also get a
numeric seconds column (*_s).

Usage:  python -m src.data.jolpica --years 2020-2026

Output (data/raw/jolpica/):
  races/<season>.parquet                       calendar, circuit, all session dates
  results/<season>.parquet                     race classification (grid, finish, points, status, fastest lap)
  qualifying/<season>.parquet                  Q1/Q2/Q3
  sprint/<season>.parquet                      sprint classification (2021+)
  drivers/, constructors/, circuits/, status/<season>.parquet   reference tables
  driver_standings/<season>_<round>.parquet    championship table after each round
  constructor_standings/<season>_<round>.parquet
  pitstops/<season>_<round>.parquet
  laps/<season>_<round>.parquet                per driver per lap: position + lap time

Files that already exist are skipped, except season-level files of the current
season, which are re-downloaded each run so new rounds appear. Rate limit: 500 req/h.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from .common import RAW, parse_years, setup_logging, write_parquet
from .http import RateLimitedClient

OUT = RAW / "jolpica"
PAGE = 100
log = setup_logging("jolpica")
# 500 requests/hour sustained -> one every 7.2 s; keep a margin.
client = RateLimitedClient("https://api.jolpi.ca/ergast/f1", min_interval=7.5)

# Columns holding lap/sector-style time strings ('1:27.123'); each gets a numeric *_s twin.
TIME_COLS = ("q1", "q2", "q3", "fastest_lap_time_time", "time", "duration")


LAP_TIME = re.compile(r"^(\d+:)?\d+\.\d+$")


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()


def collapse(col: str) -> str:
    """'driver_driver_id' -> 'driver_id', 'constructors_constructor_id' -> 'constructor_id'."""
    return re.sub(r"^([a-z]+?)s?_\1_", r"\1_", col).replace("constructors_", "constructor_", 1)


def flatten(obj: dict, prefix: str = "") -> dict:
    """Nested dict -> flat dict. A list of dicts keeps its first item (e.g. a driver's
    constructor) plus a '|'-joined id list when there are several."""
    out = {}
    for k, v in obj.items():
        key = f"{prefix}_{snake(k)}" if prefix else snake(k)
        if isinstance(v, dict):
            out |= flatten(v, key)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            out |= flatten(v[0], key)
            if len(v) > 1:
                out[f"{key}_all"] = "|".join(str(x.get(next(iter(x)))) for x in v)
        else:
            out[key] = v
    return out


def to_seconds(t) -> float | None:
    """'1:27.123' / '27.123' -> seconds; anything else (e.g. a time of day '14:03:12') -> None."""
    if not isinstance(t, str) or not LAP_TIME.match(t):
        return None
    return sum(float(p) * 60 ** i for i, p in enumerate(reversed(t.split(":"))))


def race_header(race: dict, inner_key: str) -> dict:
    """Race-level fields; date/time/url renamed so they can't clash with the records' own fields."""
    h = flatten({k: v for k, v in race.items() if k != inner_key})
    return {({"date": "race_date", "time": "race_time", "url": "race_url"}).get(k, k): v for k, v in h.items()}


def tidy(rows: list[dict]) -> pd.DataFrame:
    """Add *_s seconds columns for lap-style time strings, then numeric strings -> numbers."""
    df = pd.DataFrame(rows).rename(columns=collapse)
    for c in TIME_COLS:
        if c in df.columns:
            secs = df[c].map(to_seconds)
            if secs.notna().any():
                df[f"{c}_s"] = secs
    for c in df.columns:
        if df[c].dtype == object:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() == df[c].notna().sum() and df[c].notna().any():
                df[c] = num
    return df


def fetch_paged(path: str, table: str, list_key: str, inner_key: str) -> list[dict]:
    """Fetch every page of an endpoint; merge items split across pages (same season+round)."""
    items: dict[tuple, dict] = {}
    offset = 0
    while True:
        data = client.get_json(f"{path}/", params={"limit": PAGE, "offset": offset})["MRData"]
        for item in data[table][list_key]:
            key = (item.get("season"), item.get("round"), item.get("raceName")) if inner_key else len(items)
            if key in items and inner_key:
                items[key].setdefault(inner_key, []).extend(item.get(inner_key, []))
            else:
                items[key] = item
        offset += PAGE
        if offset >= int(data["total"]):
            return list(items.values())


def race_rows(path: str, inner_key: str) -> pd.DataFrame:
    """One row per record of `inner_key`, prefixed with every race-level field."""
    rows = []
    for race in fetch_paged(path, "RaceTable", "Races", inner_key):
        header = race_header(race, inner_key)
        for rec in race.get(inner_key, []):
            rows.append(header | flatten(rec))
    return tidy(rows)


def calendar(season: int) -> pd.DataFrame:
    df = tidy([race_header(r, "") for r in fetch_paged(f"{season}/races", "RaceTable", "Races", "")])
    # Combine every '<session>_date' + '<session>_time' pair into a UTC timestamp '<session>_start'.
    for dcol in [c for c in df.columns if c.endswith("_date")]:
        prefix = dcol[: -len("date")]
        tcol = f"{prefix}time"
        times = df[tcol].fillna("12:00:00Z") if tcol in df.columns else "12:00:00Z"
        df[f"{prefix}start"] = pd.to_datetime(df[dcol] + "T" + times, utc=True)
    return df


def reference(season: int, endpoint: str, table: str, list_key: str) -> pd.DataFrame:
    """Season-level reference tables: drivers, constructors, circuits, finishing statuses."""
    df = tidy([flatten(x) for x in fetch_paged(f"{season}/{endpoint}", table, list_key, "")])
    df.insert(0, "season", season)
    return df


def standings(season: int, rnd: int, kind: str) -> pd.DataFrame:
    key = "DriverStandings" if kind == "driver" else "ConstructorStandings"
    rows = []
    for lst in fetch_paged(f"{season}/{rnd}/{kind}standings", "StandingsTable", "StandingsLists", key):
        header = flatten({k: v for k, v in lst.items() if k != key})
        rows.extend(header | flatten(rec) for rec in lst.get(key, []))
    return tidy(rows)


def laps(season: int, rnd: int) -> pd.DataFrame:
    rows = []
    for race in fetch_paged(f"{season}/{rnd}/laps", "RaceTable", "Races", "Laps"):
        header = race_header(race, "Laps")
        for lap in race.get("Laps", []):
            rows.extend(header | {"lap": lap["number"]} | flatten(t) for t in lap["Timings"])
    return tidy(rows)


def run(years: list[int], skip_laps: bool) -> None:
    now = datetime.now(timezone.utc)
    for season in years:
        current = season >= now.year
        season_jobs = {
            "races": lambda: calendar(season),
            "results": lambda: race_rows(f"{season}/results", "Results"),
            "qualifying": lambda: race_rows(f"{season}/qualifying", "QualifyingResults"),
            "sprint": lambda: race_rows(f"{season}/sprint", "SprintResults"),
            "drivers": lambda: reference(season, "drivers", "DriverTable", "Drivers"),
            "constructors": lambda: reference(season, "constructors", "ConstructorTable", "Constructors"),
            "circuits": lambda: reference(season, "circuits", "CircuitTable", "Circuits"),
            "status": lambda: reference(season, "status", "StatusTable", "Status"),
        }
        for name, job in season_jobs.items():
            path = OUT / name / f"{season}.parquet"
            if path.exists() and not current:
                continue
            df = job()
            write_parquet(df, path)
            log.info("%s %s: %d rows x %d cols", name, season, *df.shape)

        cal = pd.read_parquet(OUT / "races" / f"{season}.parquet")
        # Only races that finished; Jolpica usually has data a few hours after the flag.
        done = cal[cal["race_start"] < now - timedelta(hours=6)]
        per_race = {
            "driver_standings": lambda s, r: standings(s, r, "driver"),
            "constructor_standings": lambda s, r: standings(s, r, "constructor"),
            "pitstops": lambda s, r: race_rows(f"{s}/{r}/pitstops", "PitStops"),
        }
        if not skip_laps:
            per_race["laps"] = laps
        for rnd in done["round"]:
            for name, job in per_race.items():
                path = OUT / name / f"{season}_{rnd:02d}.parquet"
                if path.exists():
                    continue
                df = job(season, int(rnd))
                write_parquet(df, path)
                log.info("%s %s R%02d: %d rows x %d cols (requests so far: %d)",
                         name, season, rnd, *df.shape, client.n_requests)
    log.info("done, %d requests", client.n_requests)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2020-2026")
    ap.add_argument("--skip-laps", action="store_true", help="skip per-lap timings (the slowest part)")
    args = ap.parse_args()
    run(parse_years(args.years), args.skip_laps)
