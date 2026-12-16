"""Progress bars for every download / transcription job.

Usage:  python -m src.data.progress            one snapshot
        python -m src.data.progress --watch 30 refresh every 30 s (Ctrl+C to stop)

Progress is counted from the files on disk, so it is exact for finished work. The ETA uses the
rate of the last 30 minutes. 'alive' checks that the job's python process is running. Totals count
the sessions finished before the dataset's freeze date (FREEZE in common.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

from .common import FREEZE, RAW, ROOT

J, O, F = RAW / "jolpica", RAW / "openf1", RAW / "fastf1"
OPENF1_ENDPOINTS = 14
CACHE = ROOT / "data" / "logs" / "progress_cache.json"
WINDOW = timedelta(minutes=30)
_size, _size_at = 0.0, 0.0


def files(folder: Path, pattern: str = "*.parquet") -> list[Path]:
    return list(folder.glob(pattern)) if folder.exists() else []


def recent(paths: list[Path]) -> int:
    cutoff = time.time() - WINDOW.total_seconds()
    return sum(1 for p in paths if p.stat().st_mtime > cutoff)


def running_jobs() -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                              "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""
    return out


def mirror_session_count() -> int:
    """Number of 2021-2022 sessions in the FastF1 mirror index (fetched once, then cached)."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if "mirror_sessions" not in cache:
        n = 0
        for year in (2021, 2022):
            idx = json.loads(requests.get(f"https://livetiming-mirror.fastf1.dev/static/{year}/Index.json",
                                          timeout=60).content.decode("utf-8-sig"))
            n += sum(1 for m in idx["Meetings"] for s in m["Sessions"] if s.get("Path"))
        cache["mirror_sessions"] = n
        CACHE.write_text(json.dumps(cache))
    return cache["mirror_sessions"]


def finished_openf1_sessions() -> pd.DataFrame:
    s = pd.read_parquet(O / "sessions.parquet")
    keep = s["date_end"] < min(FREEZE, datetime.now(timezone.utc) - timedelta(hours=3))
    if "is_cancelled" in s.columns:
        keep &= ~s["is_cancelled"].fillna(False).astype(bool)
    return s[keep]


def jobs() -> list[dict]:
    out = []

    # Jolpica: 4 per-race tables for every finished round 2020-2026 (+ season tables, small).
    rounds = sum(pd.read_parquet(p)["round"].nunique() for p in files(J / "results"))
    per_race = [p for t in ("driver_standings", "constructor_standings", "pitstops", "laps") for p in files(J / t)]
    out.append({"name": "Jolpica 2020-26 (results, laps, standings)", "key": "src.data.jolpica",
                "done": len(per_race), "total": rounds * 4, "recent": recent(per_race)})

    # OpenF1 phase 1: 14 endpoint files per finished session.
    sessions = finished_openf1_sessions()
    p1 = [p for ep in ("drivers", "laps", "stints", "pit", "weather", "race_control", "session_result",
                       "starting_grid", "position", "intervals", "overtakes", "team_radio",
                       "championship_drivers", "championship_teams") for p in files(O / ep)]
    out.append({"name": "OpenF1 2023-26 session data (phase 1)", "key": "src.data.openf1",
                "done": len(p1), "total": len(sessions) * OPENF1_ENDPOINTS, "recent": recent(p1)})

    # OpenF1 phase 2: car_data + location per driver per session (20 drivers assumed until known).
    n_drivers = 0
    for k in sessions["session_key"]:
        d = O / "drivers" / f"{k}.parquet"
        n_drivers += len(pd.read_parquet(d, columns=["driver_number"])) if d.exists() and d.stat().st_size > 600 else 20
    p2 = files(O / "car_data", "*/*.parquet") + files(O / "location", "*/*.parquet")
    out.append({"name": "OpenF1 2023-26 telemetry (phase 2)", "key": "src.data.openf1",
                "done": len(p2), "total": n_drivers * 2, "recent": recent(p2)})

    # FastF1 mirror: one laps file per finished session.
    log = (ROOT / "data" / "logs" / "fastf1_mirror.log").read_text(encoding="utf-8", errors="ignore")
    total = int(log.rsplit(" sessions to fetch", 1)[0].rsplit(" ", 1)[-1]) if "sessions to fetch" in log else 220
    ff = files(F / "laps")
    out.append({"name": "FastF1 2021-22 laps + telemetry", "key": "src.data.fastf1_mirror",
                "done": len(ff), "total": total, "recent": recent(ff)})

    # TracingInsights 2020: one telemetry file per session that has a lap table.
    ti = files(RAW / "tracinginsights" / "tel", "2020__*.parquet")
    out.append({"name": "TracingInsights 2020 laps + telemetry", "key": "src.data.tracinginsights",
                "done": len(ti), "total": len(files(RAW / "tracinginsights" / "laptimes", "2020__*.parquet")),
                "recent": recent(ti)})

    # Radio: one transcript file per session (OpenF1 2023+, mirror 2021-22, TracingInsights 2020).
    r1 = files(RAW / "radio_transcripts")
    out.append({"name": "Radio transcripts 2023-26", "key": "src.data.radio_fill",
                "done": len(r1), "total": len(sessions), "recent": recent(r1)})
    # FIA documents: target PDFs downloaded vs listed in the index (index is built first).
    idx = RAW / "fia" / "documents_index.parquet"
    if idx.exists():
        d = pd.read_parquet(idx, columns=["category"])
        pdfs = files(RAW / "fia" / "pdf", "*/*/*.pdf")
        out.append({"name": "FIA documents 2020-26 (upgrades, PU, stewards)", "key": "src.data.fia_docs",
                    "done": len(pdfs), "total": int(d.category.isin(["car_presentation", "power_unit", "grid",
                                                                    "tyres", "stewards", "scrutineering"]).sum()),
                    "recent": recent(pdfs)})
    # Practice radio backfill: practice sessions (same rule as radio_fill.is_practice, not imported
    # because importing radio_fill sets up its log file) with at least one transcribed clip.
    is_practice = re.compile(r"Practice|Day \d|Test")
    names = sessions.set_index("session_key").session_name
    pf = [f for f in files(RAW / "radio_transcripts") if is_practice.search(str(names.get(int(f.stem), "")))]
    # 2022 audio was deleted by F1 (only Bahrain testing week practice survives): those sessions can
    # never be transcribed, so they are not counted.
    pf += [f for f in files(RAW / "radio_transcripts_2021_2022") if is_practice.search(f.stem)
           and (not f.stem.startswith("2022__") or "Bahrain" in f.stem)]
    done_p = sum(1 for f in pf if "transcription" in pq.ParquetFile(f).schema_arrow.names
                 and pd.read_parquet(f, columns=["transcription"]).transcription.notna().any())
    out.append({"name": "Radio transcripts, practice (backfill)", "key": "practice-backfill transcribe",
                "done": done_p, "total": len(pf), "recent": recent(pf)})
    r2 = files(RAW / "radio_transcripts_2021_2022")
    out.append({"name": "Radio transcripts 2021-22", "key": "src.data.radio_fill",
                "done": len(r2), "total": mirror_session_count(), "recent": recent(r2)})
    r0 = files(RAW / "radio_transcripts_2020")
    out.append({"name": "Radio transcripts 2020", "key": "radio_fill --year-2020", "done": len(r0),
                "total": len(files(RAW / "tracinginsights" / "team_radio", "2020__*.parquet")), "recent": recent(r0)})
    return out


LOG_OF = {"src.data.jolpica": "jolpica", "src.data.openf1": "openf1", "src.data.fia_docs": "fia_docs",
          "practice-backfill transcribe": "radio_fill", "radio_fill --year-2020": "radio_fill",
          "src.data.tracinginsights": "tracinginsights",
          "src.data.fastf1_mirror": "fastf1_mirror", "src.data.radio_fill": "radio_fill"}


def finished_by_log(key: str) -> bool:
    """A job that ran to the end logs '<name>: done' (it may still be short of 'total' when some
    sessions do not exist, e.g. rained-off practice). radio_fill has several modes that share one
    log, each with its own closing line; the last mode to run counts for all of them."""
    log = ROOT / "data" / "logs" / f"{LOG_OF.get(key, '')}.log"
    if not log.exists():
        return False
    with open(log, "rb") as f:
        f.seek(max(0, log.stat().st_size - 4000))
        tail = f.read().decode("utf-8", errors="ignore").strip().splitlines()
    end = rf"{LOG_OF[key]}: (practice backfill |missing audio |2020 radio )?done"
    return bool(tail) and bool(re.search(end, tail[-1]))  # e.g. 'fia_docs: done: 2 PDFs unavailable ...'


def bar(frac: float, width: int = 28) -> str:
    full = int(frac * width)
    return "█" * full + ("▌" if frac * width - full >= 0.5 else "") + "░" * (width - full - (1 if frac * width - full >= 0.5 else 0))


def eta(job: dict) -> str:
    left = job["total"] - job["done"]
    if left <= 0:
        return "done"
    if not job["recent"]:
        return "estimating" if job["alive"] else "-"
    hours = left / (job["recent"] / WINDOW.total_seconds() * 3600)
    return f"~{hours:.1f} h" if hours >= 1 else f"~{hours * 60:.0f} min"


def render() -> str:
    procs = running_jobs()
    lines = [f"F1 data jobs  -  {datetime.now():%Y-%m-%d %H:%M:%S}", ""]
    total_done = total_all = 0
    for j in jobs():
        j["alive"] = j["key"] in procs
        frac = min(1.0, j["done"] / j["total"]) if j["total"] else 0
        status = "running" if j["alive"] else ("FINISHED" if frac >= 1 or finished_by_log(j["key"]) else "STOPPED")
        lines.append(f"{j['name']:<44} {bar(frac)} {frac * 100:5.1f}%  {j['done']:>6,}/{j['total']:<6,}  "
                     f"ETA {eta(j):<9} [{status}]")
        total_done += frac
        total_all += 1
    lines += ["", f"{'Overall (average of jobs)':<44} {bar(total_done / total_all)} {100 * total_done / total_all:5.1f}%"]
    global _size, _size_at
    if time.time() - _size_at > 600:  # walking ~65k files is the costly part; refresh every 10 min
        _size, _size_at = sum(f.stat().st_size for f in RAW.rglob("*") if f.is_file()) / 1e9, time.time()
    size = _size
    lines += [f"Data on disk: {size:.2f} GB in data/raw.  STOPPED = process not running (commands: notebook 01, section 3.5)."]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the bars need UTF-8 when piped on Windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=0, help="refresh every N seconds (60+ keeps CPU use low)")
    args = ap.parse_args()
    while True:
        text = render()
        if args.watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(text, flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)
