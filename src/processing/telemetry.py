"""Compact car telemetry: data/clean/telemetry/<season>/<session_id>.parquet (one file per session).

One row per car-data sample that falls on a timed lap (samples in the garage, between runs, are
dropped: they are ~40-60% of a practice session and carry no driving):
  driver_number, lap_number, date_utc, lap_time_s (time into the lap), distance_m (into the lap),
  speed_kph, rpm, gear, throttle_pct, brake (0/1), drs (raw code), drs_open, x, y, z
x / y / z are in 1/10 m (F1 live-timing units), interpolated onto the car-data timestamps
(position is sampled separately, ~4 Hz) and left empty where the nearest position sample is > 1 s away.
Sentinels are removed: throttle 104 and brake 104 (no signal while stationary) become NA.
2020 comes from TracingInsights, which is already interpolated onto distance (see the sessions table).
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .common import CLEAN, RAW, log, read_dir, to_utc

OUT_COLS = ["driver_number", "lap_number", "date_utc", "lap_time_s", "distance_m", "speed_kph", "rpm", "gear",
            "throttle_pct", "brake", "drs", "drs_open", "x", "y", "z"]
DRS_OPEN = {10, 12, 14}


def _interp_xyz(tc: np.ndarray, loc: pd.DataFrame) -> dict:
    tl = loc.date.astype("int64").to_numpy()
    out = {}
    if len(tl) < 2:
        return {k: np.full(len(tc), np.nan) for k in "xyz"}
    near = np.abs(tl[np.clip(np.searchsorted(tl, tc), 0, len(tl) - 1)] - tc)
    near = np.minimum(near, np.abs(tl[np.clip(np.searchsorted(tl, tc) - 1, 0, len(tl) - 1)] - tc))
    for k in "xyz":
        v = np.interp(tc, tl, loc[k].to_numpy(dtype=float))
        v[near > 1e9] = np.nan
        out[k] = v
    return out


def _assemble(car: pd.DataFrame, loc: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """car: driver_number, date (UTC), speed, rpm, gear, throttle, brake, drs; loc: driver_number, date, x, y, z."""
    parts = []
    for d, c in car.groupby("driver_number"):
        lp = laps[laps.driver_number.eq(d)].dropna(subset=["lap_start_utc"]).sort_values("lap_start_utc")
        if lp.empty:
            continue
        c = c.sort_values("date").drop_duplicates("date")
        tc = c.date.astype("int64").to_numpy()
        starts = lp.lap_start_utc.astype("int64").to_numpy()
        ends = lp.lap_end_utc.astype("int64").to_numpy()
        i = np.searchsorted(starts, tc, side="right") - 1
        ok = (i >= 0) & (tc < ends[np.clip(i, 0, None)])
        c, tc, i = c[ok], tc[ok], i[ok]
        if not len(c):
            continue
        xyz = _interp_xyz(tc, loc[loc.driver_number.eq(d)].sort_values("date"))
        lap = lp.lap_number.to_numpy()[i]
        dt = np.diff(tc, prepend=tc[0]) / 1e9
        dt[np.r_[True, lap[1:] != lap[:-1]]] = 0
        spd = c.speed.to_numpy(dtype=float)
        dist = pd.Series(np.nan_to_num(spd) / 3.6 * dt).groupby(lap).cumsum().to_numpy()
        parts.append(pd.DataFrame({
            "driver_number": d, "lap_number": lap, "date_utc": c.date.to_numpy(),
            "lap_time_s": (tc - starts[i]) / 1e9, "distance_m": dist, "speed_kph": spd, "rpm": c.rpm.to_numpy(),
            "gear": c.gear.to_numpy(), "throttle_pct": c.throttle.to_numpy(), "brake": c.brake.to_numpy(),
            "drs": c.drs.to_numpy(), **xyz}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OUT_COLS)


def _trim_stationary(df: pd.DataFrame, min_s: float = 10.0) -> pd.DataFrame:
    """Drop standstills longer than min_s at the start or end of a lap (car still in the garage on an
    out-lap, already parked on an in-lap). Short ones (the grid before the start) and stops in the
    middle of a lap are kept."""
    df = df.sort_values(["driver_number", "date_utc"]).reset_index(drop=True)
    moving = pd.to_numeric(df.speed_kph, errors="coerce").fillna(0) >= 1
    g = moving.groupby([df.driver_number, df.lap_number])
    lead = ~g.cummax()
    trail = ~moving[::-1].groupby([df.driver_number[::-1], df.lap_number[::-1]]).cummax()[::-1]
    t = pd.to_numeric(df.lap_time_s, errors="coerce")
    drop = pd.Series(False, index=df.index)
    for mask in (lead, trail):
        span = t[mask].groupby([df.driver_number[mask], df.lap_number[mask]]).agg(lambda s: s.max() - s.min())
        long = span[span > min_s].index
        key = pd.MultiIndex.from_arrays([df.driver_number, df.lap_number])
        drop |= mask & key.isin(long)
    return df[~drop]


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df["date_utc"] = pd.to_datetime(df.date_utc, utc=True).astype("datetime64[ms, UTC]")
    df["throttle_pct"] = pd.to_numeric(df.throttle_pct, errors="coerce").where(lambda s: s <= 100)
    df["gear"] = pd.to_numeric(df.gear, errors="coerce").where(lambda s: s <= 8)
    df["drs"] = pd.to_numeric(df.drs, errors="coerce")
    df["drs_open"] = df.drs.isin(DRS_OPEN)
    types = {"driver_number": "int16", "lap_number": "int16", "lap_time_s": "float32", "distance_m": "float32",
             "speed_kph": "float32", "rpm": "Int16", "gear": "Int8", "throttle_pct": "Int8", "brake": "Int8",
             "drs": "Int8", "x": "float32", "y": "float32", "z": "float32"}
    for c, t in types.items():
        v = pd.to_numeric(df[c], errors="coerce")
        df[c] = (v.round() if t.startswith(("Int", "int")) else v).astype(t)
    return df[OUT_COLS].sort_values(["driver_number", "date_utc"]).reset_index(drop=True)


def _openf1(key: int):
    car = read_dir(RAW / "openf1" / "car_data" / str(key))
    loc = read_dir(RAW / "openf1" / "location" / str(key))
    if car.empty:
        return car, loc
    car["date"], loc["date"] = to_utc(car.date), to_utc(loc.date) if len(loc) else loc.get("date")
    # all-empty columns are dropped when reading (2026 cars have no DRS): put them back as NA
    car = car.reindex(columns=["driver_number", "date", "speed", "rpm", "n_gear", "throttle", "brake", "drs"])
    car["brake"] = car.brake.map({0: 0, 100: 1})  # 104 = no signal -> NA
    car = car.rename(columns={"n_gear": "gear"})
    return car, loc if len(loc) else pd.DataFrame(columns=["driver_number", "date", "x", "y", "z"])


def _fastf1(sid: str):
    y, r, c = sid.split("_")
    stem = f"{y}_{r}_{c}"
    car = pd.read_parquet(RAW / "fastf1" / "car_data" / f"{stem}.parquet")
    loc = pd.read_parquet(RAW / "fastf1" / "pos_data" / f"{stem}.parquet")
    car = pd.DataFrame({"driver_number": pd.to_numeric(car.DriverNumber), "date": to_utc(car.Date), "speed": car.Speed,
                        "rpm": car.RPM, "gear": car.nGear, "throttle": car.Throttle, "brake": car.Brake.astype(int),
                        "drs": car.DRS})
    loc = pd.DataFrame({"driver_number": pd.to_numeric(loc.DriverNumber), "date": to_utc(loc.Date),
                        "x": loc.X, "y": loc.Y, "z": loc.Z})
    return car, loc


def _tracinginsights(sess: pd.Series, laps: pd.DataFrame, codes: dict) -> pd.DataFrame:
    stem = f"{sess.season}__{sess.event_name.replace(' ', '_')}__{sess.session_name.replace(' ', '_')}"
    t = pd.read_parquet(RAW / "tracinginsights" / "tel" / f"{stem}.parquet")
    t["driver_number"] = t.Driver.map(codes)
    t = t.dropna(subset=["driver_number"]).astype({"driver_number": int})
    lp = laps[["driver_number", "lap_number", "lap_start_utc", "lap_end_utc"]].dropna()
    t = t.merge(lp, left_on=["driver_number", "Lap"], right_on=["driver_number", "lap_number"])
    t = t[t.lap_start_utc + pd.to_timedelta(t.time, unit="s") < t.lap_end_utc]  # drop garage time after the in-lap
    return pd.DataFrame({"driver_number": t.driver_number, "lap_number": t.lap_number,
                         "date_utc": t.lap_start_utc + pd.to_timedelta(t.time, unit="s"), "lap_time_s": t.time,
                         "distance_m": t.distance, "speed_kph": t.speed, "rpm": t.rpm, "gear": t.gear,
                         "throttle_pct": t.throttle, "brake": t.brake.astype(float), "drs": t.drs,
                         "x": t.x, "y": t.y, "z": t.z})


def build_session(sess: pd.Series, laps: pd.DataFrame, codes: dict) -> dict:
    out = CLEAN / "telemetry" / str(sess.season) / f"{sess.session_id}.parquet"
    if out.exists():
        return {"session_id": sess.session_id, "skipped": True}
    t = time.time()
    laps = laps.copy()
    med = laps.lap_time_s[laps.lap_time_s.between(20, 600)].median()
    # a lap window never exceeds 2x the median lap: some in-laps are timed including the wait in the garage
    cap = laps.lap_start_utc + pd.Timedelta(seconds=2 * (med if med == med else 120))
    laps["lap_end_utc"] = laps.lap_end_utc.where(laps.lap_end_utc < cap, cap)
    n_raw = 0
    if sess.timing_source == "tracinginsights":
        df = _tracinginsights(sess, laps, codes)
        n_raw = len(df)
    else:
        car, loc = _openf1(int(sess.openf1_session_key)) if sess.timing_source == "openf1" else _fastf1(sess.session_id)
        n_raw = len(car)
        if car.empty:
            return {"session_id": sess.session_id, "rows": 0, "raw_rows": 0}
        df = _assemble(car, loc, laps)
    df = _trim_stationary(df)
    if df.empty:
        return {"session_id": sess.session_id, "rows": 0, "raw_rows": n_raw}
    df = _finish(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd", compression_level=9)
    tmp.replace(out)
    return {"session_id": sess.session_id, "rows": len(df), "raw_rows": n_raw, "mb": out.stat().st_size / 1e6,
            "xyz_missing": float(df.x.isna().mean()), "sec": round(time.time() - t, 1)}


def build_all(workers: int = 6) -> dict:
    sessions = pd.read_parquet(CLEAN / "reference" / "sessions.parquet")
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet",
                           columns=["session_id", "driver_number", "driver_code", "lap_number", "lap_start_utc",
                                    "lap_end_utc", "lap_time_s"])
    laps["driver_number"] = laps.driver_number.astype(int)
    by_sid = dict(tuple(laps.groupby("session_id")))
    sd = pd.read_parquet(CLEAN / "reference" / "session_drivers.parquet")
    codes_by = {sid: dict(zip(g.driver_code, g.driver_number.astype(int))) for sid, g in sd.groupby("session_id")}
    todo = [s for _, s in sessions.iterrows() if s.session_id in by_sid]
    log.info("telemetry: %d sessions with laps, %d workers", len(todo), workers)
    res, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(build_session, s, by_sid[s.session_id], codes_by.get(s.session_id, {})): s.session_id for s in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # keep going; the failure is listed in the manifest
                r = {"session_id": futs[f], "error": repr(e)[:300]}
                log.warning("telemetry %s failed: %s", futs[f], r["error"])
            res.append(r)
            if k % 25 == 0 or k == len(todo):
                log.info("telemetry %d/%d sessions, %.1f min", k, len(todo), (time.time() - t0) / 60)
    # per-session index, kept across runs so the figures cover every file, not just this run
    r = pd.DataFrame(res)
    new = r[r.get("skipped", pd.Series(False, index=r.index)).ne(True)].drop(columns=["skipped", "sec"], errors="ignore")
    path = CLEAN / "reference" / "telemetry_files.parquet"
    idx = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=new.columns)
    idx = pd.concat([idx[~idx.session_id.isin(new.session_id)], new], ignore_index=True).sort_values("session_id")
    idx.to_parquet(path, index=False)
    done = idx[idx.rows.fillna(0) > 0]
    stats = {"telemetry": {
        "sessions_with_telemetry": int(len(done)),
        "sessions_failed": idx[idx["error"].notna()].session_id.tolist() if "error" in idx else [],
        "sessions_without_samples": idx[idx.rows.eq(0)].session_id.tolist(),
        "rows": int(done.rows.sum()),
        "share_of_raw_samples_kept": round(float(done.rows.sum() / done.raw_rows.sum()), 3),
        "xyz_missing_share": round(float((done.xyz_missing * done.rows).sum() / done.rows.sum()), 4)}}
    log.info("telemetry done: %s", stats["telemetry"])
    return stats
