"""Build data/clean from data/raw.

Usage:  python -m src.processing.build                 all tables, then telemetry
        python -m src.processing.build --tables-only   tables + radio audio, no telemetry (minutes instead of ~1 h)
        python -m src.processing.build --telemetry-only [--workers 6]
        python -m src.processing.build --audio-only    radio MP3s into radio_audio/ (after tables)

data/clean/
  reference/  events, sessions, session_drivers, drivers, constructors, circuits, telemetry_files
  results/    race_results (R + sprint), qualifying, session_classification, driver_standings,
              constructor_standings, pit_stops
  timing/     laps (with flags), stints, weather, race_control, track_status (2021-22),
              positions / intervals / overtakes (OpenF1, 2023+)
  telemetry/  <season>/<session_id>.parquet  car data + x/y/z, one row per sample on a lap
  radio/      radio_clips (2020-26, transcripts, lap, audio_path, audio_ok)
  radio_audio/ <season>/<session_id>/<file>.mp3  team-radio audio (hard links to data/raw)
  fia/        documents_index, upgrades, upgrade_events
  track/      corners, layouts (pit loss), outlines
  external/   safety_cars, red_flags, virtual_safety_cars (Kaggle, 2020+)
  manifest.json   row counts, sizes and data-quality figures of this build
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import tables as T
from .common import CLEAN, log, write


def build_tables() -> dict:
    stats = {}
    t = time.time()
    events = T.build_events()
    sessions = T.build_sessions(events)
    dmap = T.DriverMap()
    sdrivers = T.build_session_drivers(sessions, dmap)
    write(events, "reference/events.parquet")
    write(sdrivers, "reference/session_drivers.parquet")
    drivers, cons, circ = T.build_drivers_constructors()
    write(drivers, "reference/drivers.parquet")
    write(cons, "reference/constructors.parquet")
    write(circ, "reference/circuits.parquet")

    rc = T.build_race_control(sessions)
    write(rc, "timing/race_control.parquet")
    laps, lap_stats = T.build_laps(sessions, sdrivers, rc)
    stats["laps"] = lap_stats
    write(laps, "timing/laps.parquet")
    write(T.build_stints(laps), "timing/stints.parquet")
    t0_ff, t0_ti = T._t0_fastf1(), T._t0_ti(sessions)
    write(T.build_weather(sessions, t0_ff, t0_ti), "timing/weather.parquet")
    write(T.build_track_status(t0_ff), "timing/track_status.parquet")
    for name, d in T.build_openf1_extra(sessions, sdrivers).items():
        write(d, f"timing/{'positions' if name == 'position' else name}.parquet")

    results, quali, ds, cs, pits = T.build_results(sessions)
    write(results, "results/race_results.parquet")
    write(quali, "results/qualifying.parquet")
    write(ds, "results/driver_standings.parquet")
    write(cs, "results/constructor_standings.parquet")
    write(pits, "results/pit_stops.parquet")
    write(T.build_classification(sessions), "results/session_classification.parquet")

    radio = T.build_radio(sessions, events, sdrivers, laps)
    write(radio, "radio/radio_clips.parquet")
    idx, upg, upg_ev = T.build_fia(events)
    write(idx, "fia/documents_index.parquet")
    write(upg, "fia/upgrades.parquet")
    write(upg_ev, "fia/upgrade_events.parquet")
    for name, d in T.build_external(events).items():
        write(d, f"external/{name.replace('_estimates', 's')}.parquet")
    corners, layouts, outlines = T.build_track(events)
    write(corners, "track/corners.parquet")
    write(layouts, "track/layouts.parquet")
    write(outlines, "track/outlines.parquet")

    # session summary columns
    n = laps.groupby("session_id").agg(n_drivers=("driver_number", "nunique"), n_laps=("lap_number", "size"),
                                       n_clean_laps=("is_clean", "sum"))
    sessions = sessions.join(n, on="session_id")
    sessions[n.columns] = sessions[n.columns].fillna(0).astype(int)
    sessions["n_radio_clips"] = sessions.session_id.map(radio.session_id.value_counts()).fillna(0).astype(int)
    write(sessions, "reference/sessions.parquet")
    stats["radio_unmatched_clips"] = int(radio.session_id.isna().sum())
    stats["drivers_without_id"] = int(sdrivers.driver_id.isna().sum())
    log.info("tables done in %.1f min", (time.time() - t) / 60)
    return stats


def manifest(stats: dict) -> None:
    files = {}
    for p in sorted(CLEAN.rglob("*.parquet")):
        rel = p.relative_to(CLEAN).as_posix()
        if rel.startswith("telemetry/"):
            continue
        import pyarrow.parquet as pq
        files[rel] = {"rows": pq.read_metadata(p).num_rows, "mb": round(p.stat().st_size / 1e6, 2)}
    tel = list((CLEAN / "telemetry").rglob("*.parquet"))
    files["telemetry/*"] = {"files": len(tel), "mb": round(sum(p.stat().st_size for p in tel) / 1e6, 1)}
    path = CLEAN / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({"built_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "files": files})
    old.setdefault("quality", {}).update(stats)
    path.write_text(json.dumps(old, indent=2, default=str))
    log.info("manifest: %d tables, telemetry %s", len(files) - 1, files["telemetry/*"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--telemetry-only", action="store_true")
    ap.add_argument("--audio-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    stats = {}
    if not (args.telemetry_only or args.audio_only):
        stats.update(build_tables())
    if not args.telemetry_only:
        from .radio_audio import build_audio
        stats.update(build_audio())
    if not (args.tables_only or args.audio_only):
        from .telemetry import build_all
        stats.update(build_all(args.workers))
    manifest(stats)
