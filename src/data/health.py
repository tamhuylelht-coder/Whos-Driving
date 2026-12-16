"""Health check for the background data jobs: dead processes, new errors, stalls, disk space.

Usage:  python -m src.data.health [--minutes 15]

Prints OK or a list of problems. 'Errors' are new WARNING/ERROR/Traceback lines in data/logs
from the last N minutes, minus known-harmless FastF1 noise. A job is 'stalled' when it is
running and unfinished but its log has not changed for 45 minutes. If the file data/logs/PAUSED
exists (jobs paused on purpose), nothing is checked.
"""
from __future__ import annotations

import argparse
import re
import shutil
import time
from datetime import datetime, timedelta

from . import progress
from .common import ROOT

LOGS = ROOT / "data" / "logs"
# FastF1 logs these for every session that lacks a stream; they are not failures of our jobs.
HARMLESS = re.compile(r"Failed to load|Failed to add first lap|unavailable|t0_date|Ignoring late data|"
                      r"might be a bug|Traceback for failure|DeprecationWarning|FutureWarning|HF_TOKEN|"
                      r"no speech|audio no longer on the server|not on the mirror|no lap data \(session not run|retry \d/\d|hourly call limit|"
                      r"RateLimitExceededError|using cached response|"
                      r"HTTP 403 for https://livetiming\.formula1\.com/\S+\.mp3|"  # single deleted radio clip -> NULL
                      r"fia_docs: HTTP 404 for|"  # listed on fia.com but file removed; kept in the index by title
                      r"fia\.com rate limit \(429\)|"  # handled: all workers pause and retry
                      r"OpenF1 locked during a live F1 session")  # handled: waits for the session to end
STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


OURS = re.compile(r" WARNING (jolpica|openf1|fastf1_mirror|radio_fill|tracinginsights|external|fia_docs|src\.data\.\w+): ")
RETRY = re.compile(r"network error|HTTP (429|5\d\d) on|retry in")


def recent_problems(minutes: int) -> tuple[list[str], int]:
    """(problems, auto-recovered network retries). FastF1's own warnings ('tyre stint fixed',
    'car data incomplete') describe the source data, not our jobs, so they are ignored."""
    since = datetime.now() - timedelta(minutes=minutes)
    out, retries = [], 0
    for log in sorted(LOGS.glob("*.log")):
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines()[-20000:]:
            m = STAMP.match(line)
            if not m or datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") < since:
                continue
            if RETRY.search(line) and "giving up" not in line:
                retries += 1
            elif (re.search(r" (ERROR|CRITICAL) ", line) or OURS.search(line)) and not HARMLESS.search(line):
                out.append(f"{log.stem}: {line[24:240]}")
    # stderr is not scanned: FastF1 prints debug tracebacks there during normal work. A real crash
    # shows up as a STOPPED job, and caught exceptions are logged as ERROR lines above.
    return out, retries


def main(minutes: int) -> None:
    paused = LOGS / "PAUSED"
    if paused.exists():
        print(f"STATUS: PAUSED by the user since {paused.read_text().strip()} "
              "(marker file data/logs/PAUSED). Delete it to resume, then restart the jobs.")
        return
    problems = []
    procs = progress.running_jobs()
    jobs = progress.jobs()
    for j in jobs:
        j["alive"] = j["key"] in procs
        finished = (j["total"] and j["done"] >= j["total"]) or progress.finished_by_log(j["key"])
        if not j["alive"] and not finished:
            problems.append(f"STOPPED: {j['name']} ({j['done']}/{j['total']}) - its process is not running")
    # Stalled: a running, unfinished job whose log has not changed for 45 min.
    log_of = {"src.data.openf1": "openf1", "src.data.fastf1_mirror": "fastf1_mirror", "src.data.radio_fill": "radio_fill"}
    for key, name in log_of.items():
        unfinished = any(j["key"] == key and j["done"] < j["total"] for j in jobs)
        log = LOGS / f"{name}.log"
        if unfinished and key in procs and log.exists() and time.time() - log.stat().st_mtime > 45 * 60:
            problems.append(f"STALLED: {name} has logged nothing for {(time.time() - log.stat().st_mtime) / 60:.0f} min")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if free_gb < 20:
        problems.append(f"LOW DISK: {free_gb:.0f} GB free")
    errors, retries = recent_problems(minutes)
    problems += [f"ERROR: {p}" for p in errors]
    print(f"Health check {datetime.now():%Y-%m-%d %H:%M}  |  free disk {free_gb:.0f} GB  |  "
          f"{retries} network retries in last {minutes} min (auto-recovered)")
    for j in jobs:
        frac = j["done"] / j["total"] if j["total"] else 0
        state = "running" if j["alive"] else "finished" if (frac >= 1 or progress.finished_by_log(j["key"])) else "not running"
        print(f"  {j['name']:<44} {frac * 100:5.1f}%  {j['done']:>6,}/{j['total']:<6,}  "
              f"{state}  (+{j['recent']} files / 30 min)")
    print("STATUS: OK" if not problems else "STATUS: PROBLEMS\n  " + "\n  ".join(dict.fromkeys(problems)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=15)
    main(ap.parse_args().minutes)
