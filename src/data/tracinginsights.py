"""Import TracingInsights' public telemetry repos (github.com/TracingInsights/<year>, MIT/Apache-2.0).

Their files are FastF1 output exported while F1's archive was still open. Checked against our
FastF1-mirror 2021 data: same laps, identical top speed, mean speed within 0.3 km/h. So:
  - 2020: the only free source of 2020 telemetry -> import everything (laps, per-lap telemetry,
    weather, race control, drivers, corners, team radio index + MP3s)
  - 2021-2026: same data we already have, except corners.json (corner positions per circuit),
    which nothing else provides -> import only corners + drivers

Usage:  python -m src.data.tracinginsights --full 2020 --corners 2021-2026 \
            --extra "2021:Emilia Romagna Grand Prix/Practice 1"

Raw clone (sparse, git-ignored): data/cache/tracinginsights/<year>/
Output (data/raw/tracinginsights/<table>/<year>__<event>__<session>.parquet):
  tel           one row per telemetry sample: Driver, Lap + time, rpm, speed, gear, throttle, brake,
                drs, distance, rel_distance, DriverAhead, DistanceToDriverAhead, acc_x/y/z, x, y, z
  laptimes      per driver per lap (42 cols: sectors, speed traps, tyre, stint, position, weather...)
  weather, rcm, drivers, corners, team_radio   session-level tables
  data/raw/radio_audio/tracinginsights/<year>/... MP3 clips (2020) for transcription
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess

import pandas as pd

from .common import RAW, ROOT, parse_years, setup_logging, write_parquet

CLONES = ROOT / "data" / "cache" / "tracinginsights"
OUT = RAW / "tracinginsights"
log = setup_logging("tracinginsights")
SESSION_FILES = ("weather", "rcm", "drivers", "corners", "team_radio")


def git(*args, cwd=None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def sparse_checkout(year: int, patterns: list[str]) -> None:
    """Blobless clone + sparse checkout: only the files matching `patterns` are downloaded."""
    repo = CLONES / str(year)
    if not (repo / ".git").exists():
        CLONES.mkdir(parents=True, exist_ok=True)
        git("clone", "--filter=blob:none", "--no-checkout", "--depth", "1",
            f"https://github.com/TracingInsights/{year}.git", str(repo))
    git("sparse-checkout", "set", "--no-cone", *patterns, cwd=repo)
    git("checkout", "HEAD", cwd=repo)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_frame(obj) -> pd.DataFrame:
    """Their JSON is either a list of records or a dict of equal-length columns."""
    if isinstance(obj, dict) and obj and all(isinstance(v, list) for v in obj.values()):
        lengths = {len(v) for v in obj.values()}
        if len(lengths) == 1:
            return pd.DataFrame(obj)
    if isinstance(obj, list):
        return pd.json_normalize(obj)
    return pd.json_normalize(obj if isinstance(obj, dict) else {"value": obj})


def keyed(df: pd.DataFrame, year: int, event: str, session: str) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "Year", year)
    df.insert(1, "Event", event)
    df.insert(2, "Session", session)
    # Mixed-type object columns break parquet; keep them as text.
    for c in df.columns[df.dtypes == object]:
        if df[c].map(type).nunique() > 1:
            df[c] = df[c].map(lambda v: None if v is None else json.dumps(v) if isinstance(v, (list, dict)) else str(v))
    return df


def sessions(year: int):
    repo = CLONES / str(year)
    for event_dir in sorted(p for p in repo.iterdir() if p.is_dir() and not p.name.startswith((".", "images", "cache"))):
        for sess_dir in sorted(p for p in event_dir.iterdir() if p.is_dir()):
            yield event_dir.name, sess_dir.name, sess_dir


def import_session(year: int, event: str, session: str, d, full: bool) -> None:
    stem = f"{year}__{event}__{session}".replace(" ", "_")
    names = SESSION_FILES if full else ("drivers", "corners")
    for name in names:
        f = d / f"{name}.json"
        if f.exists():
            write_parquet(keyed(to_frame(load_json(f)), year, event, session), OUT / name / f"{stem}.parquet")
    if not full:
        return
    tel, laps = [], []
    for drv_dir in sorted(p for p in d.iterdir() if p.is_dir()):
        if (drv_dir / "laptimes.json").exists():
            laps.append(to_frame(load_json(drv_dir / "laptimes.json")).assign(Driver=drv_dir.name))
        for f in drv_dir.glob("*_tel.json"):
            t = load_json(f).get("tel", {})
            t.pop("dataKey", None)
            tel.append(pd.DataFrame(t).assign(Driver=drv_dir.name, Lap=int(f.name.split("_")[0])))
        radio = drv_dir / "radio"
        if radio.exists():
            dest = RAW / "radio_audio" / "tracinginsights" / str(year) / event / session / drv_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for mp3 in radio.glob("*.mp3"):
                if not (dest / mp3.name).exists():
                    shutil.copy2(mp3, dest / mp3.name)
    if laps:
        write_parquet(keyed(pd.concat(laps, ignore_index=True), year, event, session), OUT / "laptimes" / f"{stem}.parquet")
    if tel:
        write_parquet(keyed(pd.concat(tel, ignore_index=True), year, event, session), OUT / "tel" / f"{stem}.parquet")
    log.info("%s: %d drivers, %d laps, %d telemetry rows", stem, len(laps),
             sum(len(x) for x in laps), sum(len(x) for x in tel))


def run(full_years: list[int], corner_years: list[int], extra: list[str]) -> None:
    """extra: '<year>:<Event>/<Session>' sessions to import fully from a corners-only year,
    e.g. sessions missing from the FastF1 mirror ('2021:Emilia Romagna Grand Prix/Practice 1')."""
    extra_by_year: dict[int, set[str]] = {}
    for item in extra:
        y, path = item.split(":", 1)
        extra_by_year.setdefault(int(y), set()).add(path.strip("/"))
    for year in full_years:
        # Everything inside the race-weekend folders; skip images/, cache/ and scripts.
        sparse_checkout(year, ["/*Grand Prix/**", "/*Test*/**"])
        for event, session, d in sessions(year):
            import_session(year, event, session, d, full=True)
    for year in sorted(set(corner_years) | set(extra_by_year)):
        full = extra_by_year.get(year, set())
        sparse_checkout(year, ["/*/*/corners.json", "/*/*/drivers.json"] + [f"/{p}/**" for p in full])
        for event, session, d in sessions(year):
            import_session(year, event, session, d, full=f"{event}/{session}" in full)
        log.info("%s done (corners%s)", year, f" + {len(full)} full sessions" if full else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", default="2020", help="years to import completely")
    ap.add_argument("--corners", default="2021-2026", help="years to import corners/drivers only")
    ap.add_argument("--extra", nargs="*", default=["2021:Emilia Romagna Grand Prix/Practice 1"],
                    help="'<year>:<Event>/<Session>' to import fully (gaps in the FastF1 mirror)")
    args = ap.parse_args()
    run(parse_years(args.full) if args.full else [], parse_years(args.corners) if args.corners else [], args.extra)
