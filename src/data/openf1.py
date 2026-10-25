"""Download everything the OpenF1 API offers (2023 onward): every endpoint, every session type
(practice, sprint qualifying, sprint, qualifying, race, pre-season testing).

Usage:  python -m src.data.openf1 --years 2023-2026 [--sessions "Race,Qualifying"] [--no-telemetry]

Phase 1 (session data, 14 requests per session):
  data/raw/openf1/sessions.parquet, meetings.parquet
  data/raw/openf1/<endpoint>/<session_key>.parquet  for drivers, laps, stints, pit, weather,
      race_control, session_result, starting_grid, position, intervals, overtakes, team_radio,
      championship_drivers, championship_teams
Phase 2 (telemetry, 1 request per driver per stream):
  data/raw/openf1/car_data/<session_key>/<driver_number>.parquet   speed, rpm, n_gear, throttle, brake, drs (~3.7 Hz)
  data/raw/openf1/location/<session_key>/<driver_number>.parquet   x, y, z car position (~3.7 Hz)

Sessions are processed race and qualifying first, then sprints, then practice and testing,
so the data the project needs most lands first. Only finished, non-cancelled sessions are
fetched. Existing files are skipped, so the script can be stopped and restarted at any
time. Rate limit: 30 req/min.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

from .common import RAW, parse_years, setup_logging, write_parquet
from .http import NotFound, RateLimitedClient, TooLarge

OUT = RAW / "openf1"
SESSION_ENDPOINTS = ["drivers", "laps", "stints", "pit", "weather", "race_control", "session_result",
                     "starting_grid", "position", "intervals", "overtakes", "team_radio",
                     "championship_drivers", "championship_teams"]
TELEMETRY_STREAMS = ["car_data", "location"]
# Download order; session names not listed here (e.g. testing 'Day 1') come last.
PRIORITY = ["Race", "Qualifying", "Sprint", "Sprint Qualifying", "Sprint Shootout",
            "Practice 3", "Practice 2", "Practice 1"]
log = setup_logging("openf1")
# Free tier: 3 req/s and 30 req/min.
client = RateLimitedClient("https://api.openf1.org/v1", min_interval=2.1)
WORKERS = 3


def get_df(endpoint: str, **params) -> pd.DataFrame:
    try:
        df = pd.DataFrame(client.get_json(endpoint, params=params))
    except NotFound:  # OpenF1 answers 404 when a query has no rows
        return pd.DataFrame()
    for col in ("date", "date_start", "date_end"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
    return fix_mixed(df)


def fix_mixed(df: pd.DataFrame) -> pd.DataFrame:
    """Make mixed-type columns storable in parquet without losing information:
    number + text (gap_to_leader = 12.3 | '+1 LAP') -> numeric column + '<col>_text' with the raw value;
    scalar + list (qualifying duration = [q1, q2, q3]) -> every value wrapped as a list."""
    for c in df.columns[df.dtypes == object]:
        types = {type(v) for v in df[c].dropna()}
        if len(types) <= 1 or types <= {int, float}:
            continue
        if list in types:
            df[c] = df[c].map(lambda v: v if isinstance(v, list) else None if v is None or v != v else [v])
        elif types & {int, float}:
            df[f"{c}_text"] = df[c].map(lambda v: None if v is None or v != v else str(v))
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = df[c].map(lambda v: None if v is None or v != v else str(v))
    return df


def refresh_index(years: list[int]) -> pd.DataFrame:
    sessions = pd.concat([get_df("sessions", year=y) for y in years], ignore_index=True)
    meetings = pd.concat([get_df("meetings", year=y) for y in years], ignore_index=True)
    # Merge with years fetched in earlier runs so the index always covers everything on disk.
    for name, df, key in (("sessions", sessions, "session_key"), ("meetings", meetings, "meeting_key")):
        path = OUT / f"{name}.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            df = pd.concat([old[~old[key].isin(df[key])], df], ignore_index=True)
        write_parquet(df.sort_values(key), path)
    log.info("index: %d sessions, %d meetings for %s", len(sessions), len(meetings), years)
    return sessions


def select(sessions: pd.DataFrame, names: list[str] | None) -> pd.DataFrame:
    now = datetime.now(timezone.utc)
    keep = sessions["date_end"] < now - timedelta(hours=3)
    if names:
        keep &= sessions["session_name"].isin(names)
    if "is_cancelled" in sessions.columns:
        keep &= ~sessions["is_cancelled"].fillna(False).astype(bool)
    sel = sessions[keep].copy()
    sel["_prio"] = sel["session_name"].map({n: i for i, n in enumerate(PRIORITY)}).fillna(len(PRIORITY))
    return sel.sort_values(["_prio", "date_start"])


def label(s) -> str:
    return f"{s.year} {s.location} {s.session_name} ({s.session_key})"


def get_df_chunked(endpoint: str, session_key: int, **params) -> pd.DataFrame:
    """Fetch a stream in 15-minute windows (OpenF1 refuses oversized responses with 422,
    e.g. a 9.5-hour testing day)."""
    s = pd.read_parquet(OUT / "sessions.parquet")
    s = s[s.session_key == session_key].iloc[0]
    t, end = s.date_start - pd.Timedelta(hours=1), s.date_end + pd.Timedelta(hours=1)
    parts = []
    while t < end:
        t2 = t + pd.Timedelta(minutes=15)
        q = {"session_key": session_key, **params, "date>": t.isoformat(), "date<": t2.isoformat()}
        parts.append(get_df(endpoint, **q))
        t = t2
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True).drop_duplicates() if parts else pd.DataFrame()


def download(path, endpoint: str, **params) -> int:
    try:
        df = get_df(endpoint, **params)
    except TooLarge:
        log.info("%s %s too large for one request, fetching in 15-min windows", endpoint, params)
        df = get_df_chunked(endpoint, **params)
    write_parquet(df, path)
    return len(df)


def run_jobs(jobs: list[tuple]) -> None:
    """Run (path, endpoint, params) downloads on WORKERS threads; the shared client keeps the
    request rate under the limit while slow responses (telemetry takes ~5 s) overlap.
    A failed file is logged and left missing (retried on the next run), never fatal."""
    jobs = [j for j in jobs if not j[0].exists()]
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(download, path, ep, **params): (ep, params) for path, ep, params in jobs}
        for fut, (ep, params) in futures.items():
            try:
                fut.result()
            except Exception as e:
                log.error("%s %s failed: %s (will retry on the next run)", ep, params, e)


def fetch_session_data(sel: pd.DataFrame) -> None:
    for i, s in enumerate(sel.itertuples(), 1):
        run_jobs([(OUT / ep / f"{s.session_key}.parquet", ep, {"session_key": s.session_key})
                  for ep in SESSION_ENDPOINTS])
        log.info("[%d/%d] %s session data done (requests so far: %d)", i, len(sel), label(s), client.n_requests)


def fetch_telemetry(sel: pd.DataFrame, streams: list[str]) -> None:
    for i, s in enumerate(sel.itertuples(), 1):
        drivers = pd.read_parquet(OUT / "drivers" / f"{s.session_key}.parquet")
        if drivers.empty:
            log.warning("%s: no driver list, skipping telemetry", label(s))
            continue
        run_jobs([(OUT / stream / str(s.session_key) / f"{int(num)}.parquet", stream,
                   {"session_key": s.session_key, "driver_number": int(num)})
                  for num in sorted(drivers["driver_number"].unique()) for stream in streams])
        log.info("[%d/%d] %s telemetry done (requests so far: %d)", i, len(sel), label(s), client.n_requests)


def run(years: list[int], names: list[str] | None, telemetry: bool) -> None:
    sessions = refresh_index(years)
    sel = select(sessions, names)
    log.info("%d finished sessions selected: %s", len(sel), sel["session_name"].value_counts().to_dict())
    fetch_session_data(sel)
    if telemetry:
        fetch_telemetry(sel, TELEMETRY_STREAMS)
    log.info("done, %d requests", client.n_requests)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2023-2026")
    ap.add_argument("--sessions", help="comma-separated session names to restrict to (default: all)")
    ap.add_argument("--no-telemetry", action="store_true", help="skip car_data/location (phase 2)")
    args = ap.parse_args()
    run(parse_years(args.years), args.sessions.split(",") if args.sessions else None, not args.no_telemetry)
