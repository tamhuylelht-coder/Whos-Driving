"""Cut every clean race and qualifying lap into corners.

MAINTENANCE ONLY. The analysis notebooks read the corner files of the pinned release (restored by
notebooks/00a_data_release.ipynb) and never run this module. data/processed/corner_telemetry/ and
data/processed/corner_sessions.csv are read-only inputs checked by SHA-256. When data/processed/input_inventory.csv
exists this module refuses to write there. To rebuild, use a maintenance checkout or pass --out-dir.

Usage:  python -m src.corners --out-dir <folder>                    all sessions, skips files that exist
        python -m src.corners --out-dir <folder> --force            build everything again
        python -m src.corners --out-dir <folder> --sessions 2024_01_R   only these sessions (race and qualifying ids)
        python -m src.corners --seasons 2024 2025                   only these seasons (default 2021 to 2026, never 2020)
        python -m src.corners --workers 4                           parallel sessions (default 6)
        python -m src.corners --plot 2024_01_R                      draw one lap per session with the pieces marked

Input:  data/clean/ (track/corners, reference/events, reference/sessions, timing/laps, telemetry)
Output: <out-dir>/corner_telemetry/<session_id>.parquet   one row per telemetry sample in a corner:
            session_id, driver_id, driver_number, lap_number, corner, from_corner_m, lap_time_s,
            speed_kph, throttle_pct, brake, gear, by_distance, gap_s, is_good
        <out-dir>/corner_sessions.csv                     one row per session: built, skipped or failed, and why
        report/figures/corners_check.png                  with --plot
        Without --out-dir the folder is data/processed/ (refused when input_inventory.csv exists)
Why and how well each step works: notebooks/check/corner_telemetry.ipynb

How a lap is cut:
  1. A corner is where the car passes closest to the corner's x/y position on the map. Distance alone is not
     good enough: it is computed from speed, so it drifts by about 1%, and some maps are shifted by 100 m or more.
  2. A piece runs from 250 m before to 150 m after the corner. Where two corners are closer than that, the cut is
     halfway between them, so no sample belongs to two corners.
  3. from_corner_m is negative before the corner and positive after it.

Maps, in the order they are tried:
  own       the map of this race
  <race>    the map of the same circuit in another season, if the race has none or a broken one
  fitted    a map drawn in a moved or turned coordinate system, laid over the track first
  made      no map exists (2026 rounds 14 and 16): corners are the turns of the driven line. They are named M1, M2, ...
            because they are not the official numbers

Quality flags (rows are flagged, not deleted):
  by_distance  no position near this corner, so it was placed from the corners around it (or from the usual
               distance of the race). Less exact
  gap_s        longest time without a new reading in this piece. Normal is about 0.3 s
  is_good      not by_distance and gap_s at most 1 s. Use these for braking points
Laps where the feed was frozen for more than 30% of the time are dropped (almost all are 2026 round 11, race).
Other laps are left out too and are not counted in the log: a lap with 100 samples or fewer, and a lap that does not
pass every corner of the map in order. In a built session, clean_laps - laps_frozen - laps_kept counts all of them.
Each lap starts at distance 0 on the line, so a corner within 250 m of the start/finish line has a shorter piece.

Status in corner_sessions.csv:
  built    the file was written
  skipped  nothing to build, with the reason (no clean dry lap, no laps in the timing table, no matching map, ...)
  failed   an error stopped this session only. The reason holds the error. The next run tries it again
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from src.data.common import ROOT, setup_logging, write_parquet

CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "processed" / "corner_telemetry"         # pinned release files: read-only
REPORT = ROOT / "data" / "processed" / "corner_sessions.csv"   # pinned release file: read-only
INVENTORY = ROOT / "data" / "processed" / "input_inventory.csv"  # written by notebook 00 once the release is verified
SESSION_ID = re.compile(r"^\d{4}_\d{2}_[RQ]$")                  # race and qualifying only, e.g. 2024_01_R
BEFORE_M, AFTER_M = 250, 150
STEP_M = 2                      # the lap is searched every 2 m
WIDE_M, NARROW_M = 400, 80      # how far from the expected place a corner is searched, first and second pass
MAX_MISS_M = 15                 # a car passing further than this from the corner did not match it
FIT_MISS_M = 5                  # a fitted map must match better, because the fit itself makes it look good
MAX_GAP_S, MAX_FROZEN = 1.0, 0.3  # a reading older than this is stale; share of a lap that may be stale
TURN_RADIUS_M, TURN_ANGLE = 250, 12  # made maps: a corner is tighter than this and turns at least this much
COLUMNS = ["session_id", "driver_id", "driver_number", "lap_number", "corner", "from_corner_m", "lap_time_s",
           "speed_kph", "throttle_pct", "brake", "gear", "by_distance", "gap_s", "is_good"]


def corner_map(season: int, rnd: int) -> pd.DataFrame | None:
    """Corners of one race in driving order, with a unique text name (Hungary has 1 and 1A)."""
    c = pd.read_parquet(CLEAN / "track" / "corners.parquet")
    c = c[c.season.eq(season) & c["round"].eq(rnd)].reset_index(drop=True)
    if c.empty or (c.distance_m.diff().dropna() <= 0).any():
        return None
    letter = c.corner_letter.fillna("").astype(str)
    repeat = c.groupby("corner_number").cumcount()  # 0 for the first 1, 1 for the second 1
    lost = letter.eq("") & repeat.gt(0)
    c["corner"] = c.corner_number.astype(str) + letter.mask(lost, repeat.map(lambda n: " ABCDE"[n]))
    assert c.corner.is_unique
    return c[["corner", "x", "y", "distance_m"]]


def candidate_maps(season: int, rnd: int) -> list[tuple[str, pd.DataFrame]]:
    """The race's own map, otherwise maps of the same circuit, nearest season first."""
    own = corner_map(season, rnd)
    ev = pd.read_parquet(CLEAN / "reference" / "events.parquet")
    circuit = ev.loc[ev.season.eq(season) & ev["round"].eq(rnd), "circuit_id"].iloc[0]
    same = ev[ev.circuit_id.eq(circuit) & ~(ev.season.eq(season) & ev["round"].eq(rnd))]
    same = same.assign(gap=(same.season - season).abs()).sort_values(["gap", "season"])
    maps = [(f"{e.season}_{e.round:02d}", corner_map(e.season, e.round)) for e in same.itertuples()]
    return [(name, m) for name, m in [("own", own), *maps] if m is not None]


def fit_map(c: pd.DataFrame, lap: pd.DataFrame) -> pd.DataFrame:
    """Turn and move a map (keeping its size) until its corners lie on the driven line."""
    lap = lap[lap.x.notna()]
    d = np.arange(0, lap.distance_m.iloc[-1], STEP_M)
    line = np.c_[np.interp(d, lap.distance_m, lap.x), np.interp(d, lap.distance_m, lap.y)]
    p = c[["x", "y"]].to_numpy(float)
    target = line[np.clip(np.searchsorted(d, c.distance_m), 0, len(d) - 1)]  # first guess: same distance
    for _ in range(100):
        a, b = p - p.mean(0), target - target.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        turn = u @ np.diag([1, np.sign(np.linalg.det(u @ vt))]) @ vt
        p = a @ turn + target.mean(0)
        near = np.hypot(*(p[:, None] - line[None]).transpose(2, 0, 1))
        near[np.abs(d[None] - c.distance_m.to_numpy()[:, None]) > WIDE_M] = np.inf
        target = line[near.argmin(1)]
    return c.assign(x=p[:, 0], y=p[:, 1])


def race_parts(sid: str) -> tuple[list[pd.DataFrame], dict]:
    """Telemetry of every clean lap with gap_s added, without frozen laps. Also the counts for the report."""
    info = {"clean_laps": 0, "laps_frozen": 0}
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet", filters=[("session_id", "==", sid)])
    laps = laps.loc[laps.is_clean, ["driver_id", "driver_number", "lap_number"]].astype({"driver_number": int, "lap_number": int})
    info["clean_laps"] = len(laps)
    path = CLEAN / "telemetry" / sid[:4] / f"{sid}.parquet"
    if laps.empty or not path.exists():
        return [], info
    tel = pd.read_parquet(path, columns=["driver_number", "lap_number", "lap_time_s", "distance_m", "speed_kph", "rpm",
                                         "throttle_pct", "brake", "gear", "x", "y"])
    tel = tel.astype({"driver_number": int, "lap_number": int}).merge(laps, on=["driver_number", "lap_number"])
    tel = tel[tel.distance_m.notna()].sort_values(["driver_number", "lap_number", "lap_time_s"], kind="stable")
    parts = []
    for _, g in tel.groupby(["driver_number", "lap_number"]):
        if len(g) <= 100:
            continue
        gap = np.maximum(wait(g, ["speed_kph", "rpm", "throttle_pct", "brake"]), wait(g, ["x", "y"]))
        if (gap > MAX_GAP_S).mean() > MAX_FROZEN:
            info["laps_frozen"] += 1
        else:
            parts.append(g.assign(gap_s=gap.astype("float32")))
    return parts, info


def wait(g: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """For each sample, the time between the last new reading and the next one. 0 if there are no readings at all."""
    v = g[cols].astype(float).to_numpy()
    if np.isnan(v).all():
        return np.zeros(len(g))
    v = np.nan_to_num(v, nan=-1)
    new = np.r_[True, (np.diff(v, axis=0) != 0).any(axis=1)]
    time = g.lap_time_s.to_numpy(float)
    change = np.r_[time[new], time[-1]]
    return np.diff(change)[np.cumsum(new) - 1]


def make_map(laps: list[pd.DataFrame]) -> pd.DataFrame:
    """Corners from the driven line: every stretch that keeps turning one way is one corner, at its centre."""
    step = 4
    length = np.median([g.distance_m.iloc[-1] for g in laps])
    ref = min(laps, key=lambda g: abs(g.distance_m.iloc[-1] - length))
    d = np.arange(0, ref.distance_m.iloc[-1], step)
    base = np.c_[np.interp(d, ref.distance_m, ref.x), np.interp(d, ref.distance_m, ref.y)] / 10
    points = np.vstack([g[["x", "y"]].dropna().to_numpy() for g in laps]) / 10
    away, i = cKDTree(base).query(points)
    line = pd.DataFrame(points[away < 25]).groupby(i[away < 25]).median().reindex(range(len(base)))
    line = gaussian_filter1d(line.interpolate(limit_direction="both").to_numpy(), 3, axis=0, mode="wrap")
    dx, dy = np.gradient(line, axis=0).T
    turn = np.gradient(np.unwrap(np.arctan2(dy, dx))) / np.hypot(dx, dy)  # 1 / radius
    found = []
    for side in (1, -1):
        on = np.r_[0, (side * turn > 1 / TURN_RADIUS_M).astype(int), 0]
        runs: list[list[int]] = []
        for a, b in zip(np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)):
            if runs and (a - runs[-1][1]) * step < 20:
                runs[-1][1] = b
            else:
                runs.append([a, b])
        for a, b in runs:
            w = np.clip(side * turn[a:b], 0, None)
            if np.degrees(w.sum() * step) >= TURN_ANGLE:
                found.append(int(round((w * np.arange(a, b)).sum() / w.sum())))
    found = np.array(sorted(found))
    return pd.DataFrame({"corner": [f"M{n + 1}" for n in range(len(found))], "x": line[found, 0] * 10,
                         "y": line[found, 1] * 10, "distance_m": d[found].astype(float)})


def locate(laps: list[pd.DataFrame], c: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance at which each lap passes each corner, how far from the corner it passed (m), and whether it was
    placed without a position."""
    length = np.median([g.distance_m.iloc[-1] for g in laps])
    grid = []
    for g in laps:
        d = np.arange(0, g.distance_m.iloc[-1], STEP_M)
        p = g[g.x.notna()]
        grid.append((d, np.interp(d, p.distance_m, p.x), np.interp(d, p.distance_m, p.y)) if len(p) > 50 else None)

    def search(expected: np.ndarray, window: float):
        at, miss = np.full((len(laps), len(c)), np.nan), np.full((len(laps), len(c)), np.nan)
        for i, g in enumerate(grid):
            if g is None:
                continue
            d, x, y = g
            for j, (cx, cy) in enumerate(zip(c.x, c.y)):
                near = np.flatnonzero(np.abs(d * length / d[-1] - expected[j]) <= window)
                if len(near) == 0:
                    continue
                away = np.hypot(x[near] - cx, y[near] - cy) / 10  # map units are 1/10 m
                k = away.argmin()
                at[i, j], miss[i, j] = d[near[k]], away[k]
        return at, miss

    at, miss = search(c.distance_m.to_numpy(), WIDE_M)
    scale = np.array([length / g.distance_m.iloc[-1] for g in laps])[:, None]
    # second pass: every lap passes a corner at almost the same place, so search close to the typical place
    usual = np.nanmedian(np.where(miss <= MAX_MISS_M, at * scale, np.nan), axis=0)
    at, miss = search(np.where(np.isnan(usual), c.distance_m, usual), NARROW_M)
    at = np.where(miss <= MAX_MISS_M, at, np.nan)
    blind = np.isnan(at)
    if (~blind).sum(axis=0).min() >= 5:
        # a corner without a match sits at the usual distance, moved as much as the matched corners around it
        usual = np.nanmedian(at * scale, axis=0)
        for i in np.flatnonzero(blind.any(axis=1)):
            known = ~blind[i]
            moved = at[i, known] * scale[i] - usual[known]
            shift = np.interp(usual, usual[known], moved) if known.any() else 0
            at[i, ~known] = ((usual + shift) / scale[i])[~known]
    return at, miss, blind


def cut(g: pd.DataFrame, at: np.ndarray, names: np.ndarray) -> pd.DataFrame:
    """Label the samples of one lap with their corner. Samples on straights are dropped."""
    half = (at[1:] + at[:-1]) / 2
    lo = np.maximum(at - BEFORE_M, np.r_[-np.inf, half])
    hi = np.minimum(at + AFTER_M, np.r_[half, np.inf])
    d = g.distance_m.to_numpy(float)
    k = np.searchsorted(np.r_[half], d, side="right")  # the corner whose half of the road this is
    keep = (d >= lo[k]) & (d < hi[k])
    g = g[keep]
    return g.assign(corner=names[k[keep]], from_corner_m=(d[keep] - at[k[keep]]).astype("float32"))


def blank(sid: str) -> dict:
    """One row of corner_sessions.csv with nothing built yet."""
    return {"session_id": sid, "status": "skipped", "reason": "", "map": "", "corners": 0, "clean_laps": 0,
            "laps_frozen": 0, "laps_kept": 0, "pieces": 0, "pieces_good": 0, "median_miss_m": np.nan, "rows": 0}


def build(sid: str, out: Path = OUT) -> dict:
    """Build one session. An error is reported as status 'failed', so one bad session does not stop the others."""
    if not SESSION_ID.match(sid):
        return blank(sid) | {"reason": "not a race or qualifying session"}
    try:
        return build_session(sid, out)
    except Exception as e:  # noqa: BLE001 - the run continues and the reason goes into the log
        return blank(sid) | {"status": "failed", "reason": f"{type(e).__name__}: {e}"[:200]}


def build_session(sid: str, out_dir: Path) -> dict:
    season, rnd = int(sid[:4]), int(sid[5:7])
    info = blank(sid)
    parts, counts = race_parts(sid)
    info |= counts
    if not parts:
        return info | {"reason": "no clean dry lap" if not counts["clean_laps"] else "no usable telemetry for the clean laps"}
    maps = candidate_maps(season, rnd)
    if maps:
        with_xy = max(parts, key=lambda g: g.x.notna().sum())
        tries = maps + [(f"{n} fitted", fit_map(m, with_xy)) for n, m in maps]
    else:
        race, _ = race_parts(f"{sid[:8]}R")  # race and qualifying share one made map
        race = [g for g in race if g.x.notna().mean() > 0.9]
        tries = [("made", make_map(race))] if race else []
    for name, c in tries:
        at, miss, blind = locate(parts, c)
        if np.nanmax(np.nanmedian(miss, axis=0)) <= (FIT_MISS_M if "fitted" in name else MAX_MISS_M):
            break
    else:
        return info | {"reason": "cars do not drive through the corners of any map"}
    ok = ~np.isnan(at).any(axis=1) & (np.diff(at, axis=1) > 0).all(axis=1)
    if not ok.any():
        return info | {"reason": "no lap matches all corners", "map": name}
    names = c.corner.to_numpy()
    out = []
    for g, a, b, k in zip(parts, at, blind, ok):
        if k:
            p = cut(g, a, names)
            out.append(p.assign(by_distance=p.corner.map(dict(zip(names, b))).astype(bool),
                                gap_s=p.groupby("corner").gap_s.transform("max")))
    out = pd.concat(out, ignore_index=True)
    out["is_good"] = ~out.by_distance & (out.gap_s <= MAX_GAP_S)
    out["session_id"] = sid
    assert not out.duplicated(["driver_number", "lap_number", "lap_time_s"]).any(), "a sample is in two corners"
    write_parquet(out[COLUMNS], out_dir / f"{sid}.parquet")
    piece = out.groupby(["driver_number", "lap_number", "corner"]).is_good.first()
    return info | {"status": "built", "map": name, "corners": len(c), "laps_kept": int(ok.sum()), "pieces": len(piece),
                   "pieces_good": int(piece.sum()), "median_miss_m": round(float(np.nanmedian(miss)), 1), "rows": len(out)}


def plot(sessions: list[str], out: Path = OUT) -> None:
    """Fastest clean lap of each session: speed, with each piece shaded and the corner marked."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(len(sessions), 1, figsize=(15, 3.1 * len(sessions)), squeeze=False)
    for ax, sid in zip(axs[:, 0], sessions):
        p = pd.read_parquet(out / f"{sid}.parquet")
        n, lap = p.groupby(["driver_number", "lap_number"]).lap_time_s.max().idxmin()
        p = p[p.driver_number.eq(n) & p.lap_number.eq(lap)]
        t = pd.read_parquet(CLEAN / "telemetry" / sid[:4] / f"{sid}.parquet")
        t = t[t.driver_number.eq(n) & t.lap_number.eq(lap)]
        ax.plot(t.distance_m, t.speed_kph, color="black", lw=1)
        p = p.merge(t[["lap_time_s", "distance_m"]], on="lap_time_s")
        for i, (name, g) in enumerate(p.groupby("corner", sort=False)):
            ax.axvspan(g.distance_m.min(), g.distance_m.max(), color=("#9bbbd9", "#f0c9a0")[i % 2], alpha=0.5, lw=0)
            at = (g.distance_m - g.from_corner_m).iloc[0]
            ax.axvline(at, color="#c0392b", lw=0.8, ls="--")
            ax.text(at, ax.get_ylim()[1], name, ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{sid}, {p.driver_id.iloc[0]}, lap {lap}", loc="left", fontsize=9, pad=14)
        ax.set_ylabel("speed (km/h)")
        ax.margins(x=0)
    axs[-1, 0].set_xlabel("distance (m). Shaded: corner pieces, red line: the corner")
    fig.tight_layout()
    path = ROOT / "report" / "figures" / "corners_check.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--seasons", nargs="+", type=int, default=list(range(2021, 2027)))
    ap.add_argument("--plot", nargs="+", metavar="SESSION")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", type=Path, help="write corner_telemetry/ and corner_sessions.csv here instead of data/processed/")
    a = ap.parse_args()
    out, report = (a.out_dir / "corner_telemetry", a.out_dir / "corner_sessions.csv") if a.out_dir else (OUT, REPORT)
    if a.plot:
        return plot(a.plot, out)
    if not a.out_dir and INVENTORY.exists():
        sys.exit("Refusing to write into data/processed/: those files are the pinned release (input_inventory.csv exists). "
                 "Pass --out-dir <folder> to build somewhere else.")
    log = setup_logging("corners")
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet", columns=["session_id", "season", "session_code"]).drop_duplicates()
    sessions = pd.read_parquet(CLEAN / "reference" / "sessions.parquet", columns=["session_id", "season", "session_code"])
    seasons = laps.season.isin(a.seasons) & laps.session_code.isin(["R", "Q"])
    listed = sessions.season.isin(a.seasons) & sessions.session_code.isin(["R", "Q"])
    todo = a.sessions or sorted(set(laps[seasons].session_id) | set(sessions[listed].session_id))  # also sessions without laps
    wrong = [s for s in todo if not SESSION_ID.match(s)]
    if wrong:
        log.warning("not race or qualifying sessions, left out: %s", wrong)
        todo = [s for s in todo if SESSION_ID.match(s)]
    old = pd.read_csv(report) if report.exists() else pd.DataFrame(columns=["session_id", "status"])
    if not a.force:
        done = {s for s in old.loc[old.status.eq("built"), "session_id"] if (out / f"{s}.parquet").exists()}
        todo = [s for s in todo if s not in done]
    no_laps = [s for s in todo if s not in set(laps.session_id)]  # e.g. 2025_17_Q: listed, but the timing table has no lap
    rows = [blank(s) | {"reason": "no laps in the timing table"} for s in no_laps]
    todo = [s for s in todo if s not in no_laps]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(build, s, out) for s in todo]):
            rows.append(f.result())
            log.info("%d/%d %s", len(rows) - len(no_laps), len(todo), {k: v for k, v in rows[-1].items() if v != ""})
    if rows:
        new = pd.DataFrame(rows)
        new = pd.concat([old[~old.session_id.isin(new.session_id)].reindex(columns=new.columns), new] if len(old) else [new]).sort_values("session_id")
        report.parent.mkdir(parents=True, exist_ok=True)
        tmp = report.with_name(report.name + ".tmp")  # write beside the target, then rename, so a crash cannot leave half a log
        new.to_csv(tmp, index=False)
        os.replace(tmp, report)
        log.info("built %d, skipped %d, failed %d", new.status.eq("built").sum(), new.status.eq("skipped").sum(), new.status.eq("failed").sum())


if __name__ == "__main__":
    main()
