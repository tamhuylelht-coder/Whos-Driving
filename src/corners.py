"""Cut every clean race and qualifying lap into corners.

Usage:  python -m src.corners                        all sessions, skips files that exist
        python -m src.corners --force                build everything again
        python -m src.corners --sessions 2024_01_R   only these sessions
        python -m src.corners --plot 2024_01_R       draw one lap per session with the pieces marked

Input:  data/clean/ (track/corners, reference/events, timing/laps, telemetry)
Output: data/processed/corner_telemetry/<session_id>.parquet   one row per telemetry sample in a corner:
            session_id, driver_id, driver_number, lap_number, corner, from_corner_m, lap_time_s,
            speed_kph, throttle_pct, brake, gear, by_distance
        data/processed/corner_sessions.csv                     one row per session: built or skipped, and why
        report/figures/corners_check.png                       with --plot

How a lap is cut:
  1. A corner is where the car passes closest to the corner's x/y position on the map. Distance alone is not
     good enough: it is computed from speed, so it drifts by about 1%, and some maps are shifted by 100 m or more.
  2. A piece runs from 250 m before to 150 m after the corner. Where two corners are closer than that, the cut is
     halfway between them, so no sample belongs to two corners.
     A lap without any x/y is cut at the usual distance of the race and marked by_distance = True. Its corners are
     less exact, so leave it out when a few metres matter.
  3. from_corner_m is negative before the corner and positive after it.

If a race has no map, or a broken one, the map of the same circuit from the nearest season is tried. If a map is drawn
in a moved or turned coordinate system, it is first laid over the track ("fitted"). A map is used only if the cars
really drive through its corners.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.data.common import ROOT, setup_logging, write_parquet

CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "processed" / "corner_telemetry"
REPORT = ROOT / "data" / "processed" / "corner_sessions.csv"
BEFORE_M, AFTER_M = 250, 150
STEP_M = 2                      # the lap is searched every 2 m
WIDE_M, NARROW_M = 400, 80      # how far from the expected place a corner is searched, first and second pass
MAX_MISS_M = 15                 # a car passing further than this from the corner did not match it
FIT_MISS_M = 5                  # a fitted map must match better, because the fit itself makes it look good
COLUMNS = ["session_id", "driver_id", "driver_number", "lap_number", "corner", "from_corner_m", "lap_time_s",
           "speed_kph", "throttle_pct", "brake", "gear", "by_distance"]
# races whose telemetry is broken at the source
BROKEN = {"2026_11_R": "recorded telemetry is broken (speed freezes, position jumps)"}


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


def locate(laps: list[pd.DataFrame], c: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distance at which each lap passes each corner, and how far from the corner it passed (m). NaN if no match."""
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
    if sum(g is not None for g in grid) >= 5:
        blind = np.array([g is None for g in grid])
        at[blind] = (np.nanmedian(at * scale, axis=0) / scale)[blind]
    return at, miss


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


def build(sid: str) -> dict:
    season, rnd = int(sid[:4]), int(sid[5:7])
    info = {"session_id": sid, "status": "skipped", "reason": "", "map": "", "corners": 0, "clean_laps": 0,
            "laps_kept": 0, "laps_by_distance": 0, "median_miss_m": np.nan, "rows": 0}
    if sid in BROKEN:
        return info | {"reason": BROKEN[sid]}
    path = CLEAN / "telemetry" / str(season) / f"{sid}.parquet"
    if not path.exists():
        return info | {"reason": "no telemetry"}
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet", filters=[("session_id", "==", sid)])
    laps = laps.loc[laps.is_clean, ["driver_id", "driver_number", "lap_number"]].astype({"driver_number": int, "lap_number": int})
    tel = pd.read_parquet(path, columns=["driver_number", "lap_number", "lap_time_s", "distance_m", "speed_kph",
                                         "throttle_pct", "brake", "gear", "x", "y"])
    tel = tel.astype({"driver_number": int, "lap_number": int}).merge(laps, on=["driver_number", "lap_number"])
    tel = tel[tel.distance_m.notna()].sort_values(["driver_number", "lap_number", "lap_time_s"], kind="stable")
    parts = [g for _, g in tel.groupby(["driver_number", "lap_number"]) if len(g) > 100]
    info["clean_laps"] = len(laps)
    if not parts:
        return info | {"reason": "no clean lap with telemetry (wet session)" if laps.empty else "no telemetry for the clean laps"}
    maps = candidate_maps(season, rnd)
    if not maps:
        return info | {"reason": "no usable corner map for this circuit"}
    longest = max(parts, key=lambda g: g.x.notna().sum())
    tries = maps + [(f"{n} fitted", fit_map(m, longest)) for n, m in maps]
    for name, c in tries:
        at, miss = locate(parts, c)
        if np.nanmax(np.nanmedian(miss, axis=0)) <= (FIT_MISS_M if "fitted" in name else MAX_MISS_M):
            break
    else:
        return info | {"reason": "cars do not drive through the corners of the map", "map": name}
    ok = ~np.isnan(at).any(axis=1) & (np.diff(at, axis=1) > 0).all(axis=1)
    if not ok.any():
        return info | {"reason": "no lap matches all corners", "map": name}
    names = c.corner.to_numpy()
    out = pd.concat([cut(g, a, names).assign(by_distance=bool(np.isnan(m).all())) for g, a, m, k in zip(parts, at, miss, ok) if k], ignore_index=True)
    out["session_id"] = sid
    assert not out.duplicated(["driver_number", "lap_number", "lap_time_s"]).any(), "a sample is in two corners"
    write_parquet(out[COLUMNS], OUT / f"{sid}.parquet")
    return info | {"status": "built", "map": name, "corners": len(c), "laps_kept": int(ok.sum()), "laps_by_distance": int((ok & np.isnan(miss).all(axis=1)).sum()),
                   "median_miss_m": round(float(np.nanmedian(miss)), 1), "rows": len(out)}


def plot(sessions: list[str]) -> None:
    """Fastest clean lap of each session: speed, with each piece shaded and the corner marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(len(sessions), 1, figsize=(15, 3.1 * len(sessions)), squeeze=False)
    for ax, sid in zip(axs[:, 0], sessions):
        p = pd.read_parquet(OUT / f"{sid}.parquet")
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--seasons", nargs="+", type=int, default=list(range(2021, 2027)))
    ap.add_argument("--plot", nargs="+", metavar="SESSION")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.plot:
        return plot(a.plot)
    log = setup_logging("corners")
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet", columns=["session_id", "season", "session_code"]).drop_duplicates()
    todo = a.sessions or sorted(laps[laps.season.isin(a.seasons) & laps.session_code.isin(["R", "Q"])].session_id)
    old = pd.read_csv(REPORT) if REPORT.exists() else pd.DataFrame(columns=["session_id", "status"])
    if not a.force:
        done = {s for s in old.loc[old.status.eq("built"), "session_id"] if (OUT / f"{s}.parquet").exists()}
        todo = [s for s in todo if s not in done]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(build, s) for s in todo]):
            rows.append(f.result())
            log.info("%d/%d %s", len(rows), len(todo), {k: v for k, v in rows[-1].items() if v != ""})
    if rows:
        new = pd.DataFrame(rows)
        new = pd.concat([old[~old.session_id.isin(new.session_id)], new] if len(old) else [new]).sort_values("session_id")
        new.to_csv(REPORT, index=False)
        log.info("built %d, skipped %d", new.status.eq("built").sum(), new.status.eq("skipped").sum())


if __name__ == "__main__":
    main()
