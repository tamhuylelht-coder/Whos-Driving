"""Build every data/clean table except car telemetry (see telemetry.py).

Order matters: sessions -> session_drivers -> race_control -> laps; the rest only need sessions and drivers.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .common import (CLEAN, CODE_ORDER, RAW, SESSION_CODES, log, neutralised_intervals, num, overlaps,
                     read_dir, seconds, session_id, to_utc, write)

NEUTRAL_CODES = re.compile("[4567]")  # F1 track status: 4 SC, 5 red flag, 6 VSC, 7 VSC ending


# --- reference ---------------------------------------------------------------------------
def build_events() -> pd.DataFrame:
    r = read_dir(RAW / "jolpica" / "races")
    first = lambda *cols: next((r[c] for c in cols if c in r), pd.Series(pd.NaT, index=r.index))
    ev = pd.DataFrame({
        "season": r.season, "round": r["round"], "event_name": r.race_name, "circuit_id": r.circuit_id,
        "circuit_name": r.circuit_name, "locality": r.circuit_location_locality,
        "country": r.circuit_location_country, "lat": r.circuit_location_lat, "lon": r.circuit_location_long,
        "fp1_start_utc": r.first_practice_start, "fp2_start_utc": first("second_practice_start"),
        "fp3_start_utc": first("third_practice_start"),
        "sprint_quali_start_utc": first("sprint_qualifying_start").fillna(first("sprint_shootout_start")),
        "quali_start_utc": r.qualifying_start, "sprint_start_utc": first("sprint_start"),
        "race_start_utc": r.race_start,
    })
    ev["is_sprint_weekend"] = ev.sprint_start_utc.notna()
    return ev.sort_values(["season", "round"]).reset_index(drop=True)


_ALIASES = {"brazilian grand prix": "são paulo grand prix", "mexican grand prix": "mexico city grand prix",
            "saudi arabia grand prix": "saudi arabian grand prix",
            "barcelona-catalunya grand prix": "barcelona grand prix"}


class _RoundByName(dict):
    """(season, event name) -> round, tolerant of the naming differences between sources
    ('Brazilian' vs 'São Paulo', 'Formula 1 ...' prefixes, '- Right of Review' suffixes)."""

    def get(self, key, default=None):
        season, name = key
        name = re.sub(r"^formula 1 |\s+-\s+.*$", "", str(name).lower().strip())
        for cand in (name, _ALIASES.get(name)):
            if (season, cand) in self:
                return self[(season, cand)]
        # 'Bahrain Grand Prix' -> 'Bahrain Grand Prix in Malaysia' (no fuzzy matching: it confused
        # 'Australian' with 'Austrian')
        hits = [r for (s, n), r in self.items() if s == season and (n.startswith(name) or name.startswith(n))]
        return hits[0] if len(hits) == 1 else default


def _round_by_name(events: pd.DataFrame) -> dict:
    return _RoundByName({(s, n.lower()): r for s, n, r in zip(events.season, events.event_name, events["round"])})


def build_sessions(events: pd.DataFrame) -> pd.DataFrame:
    """One row per session that has timing data in any source. timing_source = the source used for
    laps and telemetry: TracingInsights (2020), FastF1 mirror (2021-22), OpenF1 (2023+)."""
    by_name = _round_by_name(events)
    rows = []
    # OpenF1 2023+
    s = pd.read_parquet(RAW / "openf1" / "sessions.parquet")
    m = pd.read_parquet(RAW / "openf1" / "meetings.parquet")[["meeting_key", "meeting_name", "date_start", "date_end"]]
    s = s[~s.is_cancelled.fillna(False).astype(bool)].merge(m, on="meeting_key", suffixes=("", "_meeting"))
    have = {int(f.stem) for f in (RAW / "openf1" / "laps").glob("*.parquet")}
    s = s[s.session_key.isin(have)]
    tests = (s[s.meeting_name.str.contains("Testing", case=False)].drop_duplicates("meeting_key")
             .sort_values("date_start_meeting"))
    test_no = {k: f"T{i + 1}" for _, g in tests.groupby("year") for i, k in enumerate(g.meeting_key)}
    for x in s.itertuples():
        if x.meeting_key in test_no:
            rnd, name = test_no[x.meeting_key], x.meeting_name
        else:
            e = events[(events.season == x.year)
                       & (events.race_start_utc.between(x.date_start_meeting - pd.Timedelta(days=2), x.date_end_meeting + pd.Timedelta(days=1)))]
            if e.empty:
                log.warning("OpenF1 meeting %s %s has no Jolpica round", x.year, x.meeting_name)
                continue
            rnd, name = int(e["round"].iloc[0]), e.event_name.iloc[0]
        code = SESSION_CODES[x.session_name]
        rows.append(dict(session_id=session_id(x.year, rnd, code), season=x.year, round=rnd, event_name=name,
                         session_code=code, session_name=x.session_name, start_utc=x.date_start, end_utc=x.date_end,
                         timing_source="openf1", openf1_session_key=x.session_key, openf1_meeting_key=x.meeting_key))
    # FastF1 mirror 2021-22 (file names: <year>_<round>_<code>)
    for f in sorted((RAW / "fastf1" / "laps").glob("*.parquet")):
        y, r, code = f.stem.split("_")
        name = events.loc[(events.season == int(y)) & (events["round"] == int(r)), "event_name"]
        rows.append(dict(session_id=session_id(y, int(r), code), season=int(y), round=int(r),
                         event_name=name.iloc[0] if len(name) else None, session_code=code,
                         session_name={v: k for k, v in SESSION_CODES.items()}.get(code, code), timing_source="fastf1"))
    # TracingInsights (2020, plus any session the mirror lacks)
    done = {r["session_id"] for r in rows}
    for f in sorted((RAW / "tracinginsights" / "laptimes").glob("*.parquet")):
        y, ev_name, sess = f.stem.split("__")
        ev_name, sess = ev_name.replace("_", " "), sess.replace("_", " ")
        rnd = by_name.get((int(y), ev_name.lower()))
        if rnd is None:
            log.warning("TracingInsights event %s %s has no Jolpica round", y, ev_name)
            continue
        sid = session_id(y, rnd, SESSION_CODES[sess])
        if sid not in done:
            rows.append(dict(session_id=sid, season=int(y), round=rnd, event_name=ev_name,
                             session_code=SESSION_CODES[sess], session_name=sess, timing_source="tracinginsights"))
    out = pd.DataFrame(rows)
    # start times from the Jolpica schedule where the source has none
    col = {"FP1": "fp1_start_utc", "FP2": "fp2_start_utc", "FP3": "fp3_start_utc", "Q": "quali_start_utc",
           "SQ": "sprint_quali_start_utc", "S": "sprint_start_utc", "R": "race_start_utc"}
    ev = events.set_index(["season", "round"])
    sched = [ev[col[c]].get((s_, r_), pd.NaT) if c in col and not isinstance(r_, str) else pd.NaT
             for s_, r_, c in zip(out.season, out["round"], out.session_code)]
    out["start_utc"] = pd.to_datetime(out.start_utc, utc=True).fillna(pd.Series(pd.to_datetime(sched, utc=True), index=out.index))
    out["end_utc"] = pd.to_datetime(out.end_utc, utc=True)
    out["openf1_session_key"] = out.openf1_session_key.astype("Int64")
    out["openf1_meeting_key"] = out.openf1_meeting_key.astype("Int64")
    # testing: round 0, test number (T1, T2) kept separately
    out["test_event"] = out["round"].where(out["round"].map(lambda v: isinstance(v, str)))
    out["round"] = out["round"].where(out.test_event.isna(), 0).astype(int)
    out["_o"] = out.session_code.map(CODE_ORDER.index)
    return out.sort_values(["season", "start_utc", "_o"]).drop(columns="_o").reset_index(drop=True)


class DriverMap:
    """Resolve (season, round, number, code) -> Jolpica driver_id: race entry number first, then the
    driver's three-letter code in that season, then permanent number, then the code in any season."""

    def __init__(self):
        res = pd.concat([read_dir(RAW / "jolpica" / k, columns=["season", "round", "number", "driver_id"])
                         for k in ("results", "sprint", "qualifying")])
        self.by_race = {(s, r, n): d for s, r, n, d in res.dropna().itertuples(index=False)}
        drv = read_dir(RAW / "jolpica" / "drivers")
        self.by_code = {(s, c): d for s, c, d in zip(drv.season, drv.code, drv.driver_id) if isinstance(c, str)}
        self.by_num = {(s, n): d for s, n, d in zip(drv.season, drv.permanent_number, drv.driver_id) if pd.notna(n)}
        self.code_any = {c: d for c, d in zip(drv.sort_values("season").code, drv.sort_values("season").driver_id) if isinstance(c, str)}

    def __call__(self, season, rnd, number, code):
        rnd = int(rnd) if str(rnd).isdigit() else None
        number = int(number) if pd.notna(number) else None
        return (self.by_race.get((season, rnd, number)) or self.by_code.get((season, code))
                or self.by_num.get((season, number)) or self.code_any.get(code))


def build_session_drivers(sessions: pd.DataFrame, dmap: DriverMap) -> pd.DataFrame:
    parts = []
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    o = read_dir(RAW / "openf1" / "drivers")
    o = o[o.session_key.isin(key.index)]
    parts.append(pd.DataFrame({"session_id": o.session_key.map(key), "driver_number": o.driver_number,
                               "driver_code": o.name_acronym, "full_name": o.full_name, "team_name": o.team_name,
                               "team_colour": o.team_colour, "driver_id": None}))
    for f in sorted((RAW / "fastf1" / "results").glob("*.parquet")):
        y, r, c = f.stem.split("_")
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": session_id(y, int(r), c), "driver_number": num(d.DriverNumber),
                                   "driver_code": d.Abbreviation, "full_name": d.FullName, "team_name": d.TeamName,
                                   "team_colour": d.TeamColor, "driver_id": d.DriverId.replace("", None)}))
    ti_ids = sessions[sessions.timing_source.eq("tracinginsights")]
    by_ti = {(s, e.lower(), n): i for s, e, n, i in zip(ti_ids.season, ti_ids.event_name, ti_ids.session_name, ti_ids.session_id)}
    for f in sorted((RAW / "tracinginsights" / "drivers").glob("*.parquet")):
        y, e, s = f.stem.split("__")
        sid = by_ti.get((int(y), e.replace("_", " ").lower(), s.replace("_", " ")))
        if sid is None:
            continue
        d = pd.json_normalize(pd.read_parquet(f).drivers.tolist())
        parts.append(pd.DataFrame({"session_id": sid, "driver_number": num(d.dn), "driver_code": d.driver,
                                   "full_name": d.fn + " " + d.ln, "team_name": d.team, "team_colour": d.tc,
                                   "driver_id": None}))
    sd = pd.concat(parts, ignore_index=True).drop_duplicates(["session_id", "driver_number"])
    sd = sd.merge(sessions[["session_id", "season", "round"]], on="session_id")
    miss = sd.driver_id.isna()
    sd.loc[miss, "driver_id"] = [dmap(s, r, n, c) for s, r, n, c in
                                 sd.loc[miss, ["season", "round", "driver_number", "driver_code"]].itertuples(index=False)]
    sd["driver_number"] = sd.driver_number.astype("Int16")
    # FP1 / test-only drivers are not in Jolpica: give them a stable 'first_last' id (never clashes with
    # Jolpica's ids, which are a surname or 'first_last' for the same person)
    sd["driver_id_in_jolpica"] = sd.driver_id.notna()
    miss = sd.driver_id.isna() & sd.full_name.notna()
    sd.loc[miss, "driver_id"] = (sd.loc[miss, "full_name"].str.normalize("NFKD").str.encode("ascii", "ignore")
                                 .str.decode("ascii").str.lower().str.replace(r"[^a-z]+", "_", regex=True).str.strip("_"))
    log.info("session drivers: %d rows, %d without driver_id (%s)", len(sd), sd.driver_id.isna().sum(),
             sorted(sd[sd.driver_id.isna()].driver_code.dropna().unique())[:15])
    return sd.drop(columns=["season", "round"])


def build_drivers_constructors():
    drv = read_dir(RAW / "jolpica" / "drivers")
    drivers = (drv.sort_values("season").groupby("driver_id")
               .agg(code=("code", "last"), permanent_number=("permanent_number", "last"),
                    given_name=("given_name", "last"), family_name=("family_name", "last"),
                    date_of_birth=("date_of_birth", "last"), nationality=("nationality", "last"),
                    first_season=("season", "min"), last_season=("season", "max"), n_seasons=("season", "nunique"))
               .reset_index())
    drivers["date_of_birth"] = pd.to_datetime(drivers.date_of_birth)
    drivers["permanent_number"] = drivers.permanent_number.astype("Int16")
    cons = read_dir(RAW / "jolpica" / "constructors")[["season", "constructor_id", "name", "nationality"]]
    circ = (read_dir(RAW / "jolpica" / "circuits").sort_values("season").drop_duplicates("circuit_id", keep="last")
            .drop(columns=["season", "url"]).rename(columns=lambda c: c.replace("location_", "")))
    return drivers, cons, circ


# --- timing ------------------------------------------------------------------------------
def _t0_fastf1() -> dict:
    """FastF1 stores many times relative to the session start (t0); t0 = LapStartDate - LapStartTime."""
    out = {}
    for f in (RAW / "fastf1" / "laps").glob("*.parquet"):
        d = pd.read_parquet(f, columns=["LapStartDate", "LapStartTime"])
        y, r, c = f.stem.split("_")
        out[session_id(y, int(r), c)] = to_utc(d.LapStartDate - d.LapStartTime).median()
    return out


def _ti_files(sessions, folder):
    ti = sessions[sessions.timing_source.eq("tracinginsights")]
    by_ti = {(s, e.lower(), n): i for s, e, n, i in zip(ti.season, ti.event_name, ti.session_name, ti.session_id)}
    for f in sorted((RAW / "tracinginsights" / folder).glob("*.parquet")):
        y, e, s = f.stem.split("__")
        sid = by_ti.get((int(y), e.replace("_", " ").lower(), s.replace("_", " ")))
        if sid:
            yield sid, f


def _t0_ti(sessions) -> dict:
    out = {}
    for sid, f in _ti_files(sessions, "laptimes"):
        d = pd.read_parquet(f, columns=["lSD", "lST"])
        out[sid] = (to_utc(d.lSD) - pd.to_timedelta(num(d.lST), unit="s")).median()
    return out


def build_race_control(sessions) -> pd.DataFrame:
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    o = read_dir(RAW / "openf1" / "race_control")
    o = o[o.session_key.isin(key.index)]
    parts = [pd.DataFrame({"session_id": o.session_key.map(key), "date_utc": to_utc(o.date), "category": o.category,
                           "flag": o.flag, "scope": o.get("scope"), "sector": num(o.get("sector")),
                           "driver_number": num(o.get("driver_number")), "lap_number": num(o.get("lap_number")),
                           "message": o.message, "source": "openf1"})]
    for f in sorted((RAW / "fastf1" / "race_control").glob("*.parquet")):
        y, r, c = f.stem.split("_")
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": session_id(y, int(r), c), "date_utc": to_utc(d.Time),
                                   "category": d.Category, "flag": d.Flag, "scope": d.Scope, "sector": num(d.Sector),
                                   "driver_number": num(d.RacingNumber), "lap_number": num(d.Lap),
                                   "message": d.Message, "source": "fastf1"}))
    for sid, f in _ti_files(sessions, "rcm"):
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": sid, "date_utc": to_utc(d.time), "category": d.cat,
                                   "flag": d.flag.replace("None", None), "scope": d.scope.replace("None", None),
                                   "sector": num(d.sector), "driver_number": num(d.dNum), "lap_number": num(d.lap),
                                   "message": d.msg, "source": "tracinginsights"}))
    rc = pd.concat(parts, ignore_index=True)
    for c in ("driver_number", "lap_number", "sector"):
        rc[c] = rc[c].astype("Int16")
    return rc.sort_values(["session_id", "date_utc"]).reset_index(drop=True)


LAP_COLS = ["session_id", "driver_number", "driver_code", "team_name", "lap_number", "lap_start_utc", "lap_time_s",
            "s1_s", "s2_s", "s3_s", "speed_i1_kph", "speed_i2_kph", "speed_fl_kph", "speed_st_kph", "stint",
            "compound", "tyre_life", "fresh_tyre", "is_pit_out_lap", "is_pit_in_lap", "track_status", "is_deleted",
            "deleted_reason", "is_personal_best", "position", "source"]


def _laps_openf1(sessions, rc) -> pd.DataFrame:
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    L = read_dir(RAW / "openf1" / "laps")
    L = L[L.session_key.isin(key.index)].copy()
    st = read_dir(RAW / "openf1" / "stints")
    x = L[["session_key", "driver_number", "lap_number"]].reset_index().merge(st, on=["session_key", "driver_number"])
    x = x[(x.lap_number >= x.lap_start) & (x.lap_number <= x.lap_end)].drop_duplicates("index").set_index("index")
    pit = read_dir(RAW / "openf1" / "pit")
    pit_in = set(zip(pit.session_key, pit.driver_number, pit.lap_number - 1))
    L = L.sort_values(["session_key", "driver_number", "lap_number"])
    next_out = L.groupby(["session_key", "driver_number"]).is_pit_out_lap.shift(-1).fillna(False).astype(bool)
    in_lap = next_out | pd.Series([k in pit_in for k in zip(L.session_key, L.driver_number, L.lap_number)], index=L.index)
    # deleted laps are only announced in race control: "CAR 44 (HAM) TIME 1:30.1 DELETED - ... LAP 7 14:05:22"
    msg = rc[rc.source.eq("openf1")]
    dele = msg.message.str.extract(r"CAR (\d+) .*?(DELETED|REINSTATED).*?LAP (\d+)")
    dele = pd.concat([msg.session_id, dele], axis=1).dropna()
    state = {}
    for sid, car, what, lap in dele.itertuples(index=False):
        state[(sid, int(car), int(lap))] = what == "DELETED"
    sid = L.session_key.map(key)
    out = pd.DataFrame({
        "session_id": sid, "driver_number": L.driver_number, "lap_number": L.lap_number,
        "lap_start_utc": to_utc(L.date_start), "lap_time_s": L.lap_duration, "s1_s": L.duration_sector_1,
        "s2_s": L.duration_sector_2, "s3_s": L.duration_sector_3, "speed_i1_kph": L.i1_speed,
        "speed_i2_kph": L.i2_speed, "speed_fl_kph": np.nan, "speed_st_kph": L.st_speed,
        "stint": x.stint_number.reindex(L.index), "compound": x.compound.reindex(L.index),
        "tyre_life": (x.tyre_age_at_start + x.lap_number - x.lap_start).reindex(L.index),
        "is_pit_out_lap": L.is_pit_out_lap.astype(bool), "is_pit_in_lap": in_lap,
        "is_deleted": [state.get(k, False) for k in zip(sid, L.driver_number, L.lap_number)], "source": "openf1"})
    # lap 1 often has no start time: start = lap 2 start - lap 1 duration
    nxt = out.groupby(["session_id", "driver_number"]).lap_start_utc.shift(-1)
    fill = out.lap_start_utc.isna() & out.lap_time_s.notna()
    out.loc[fill, "lap_start_utc"] = nxt[fill] - pd.to_timedelta(out.lap_time_s[fill], unit="s")
    return out


def _laps_fastf1() -> pd.DataFrame:
    parts = []
    for f in sorted((RAW / "fastf1" / "laps").glob("*.parquet")):
        y, r, c = f.stem.split("_")
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({
            "session_id": session_id(y, int(r), c), "driver_number": num(d.DriverNumber), "driver_code": d.Driver,
            "team_name": d.Team, "lap_number": d.LapNumber, "lap_start_utc": to_utc(d.LapStartDate),
            "lap_time_s": seconds(d.LapTime), "s1_s": seconds(d.Sector1Time), "s2_s": seconds(d.Sector2Time),
            "s3_s": seconds(d.Sector3Time), "speed_i1_kph": d.SpeedI1, "speed_i2_kph": d.SpeedI2,
            "speed_fl_kph": d.SpeedFL, "speed_st_kph": d.SpeedST, "stint": d.Stint, "compound": d.Compound,
            "tyre_life": d.TyreLife, "fresh_tyre": d.FreshTyre, "is_pit_out_lap": d.PitOutTime.notna(),
            "is_pit_in_lap": d.PitInTime.notna(), "track_status": d.TrackStatus, "is_deleted": d.Deleted,
            "deleted_reason": d.DeletedReason.replace("", None), "is_personal_best": d.IsPersonalBest,
            "position": d.Position, "source": "fastf1"}))
    return pd.concat(parts, ignore_index=True)


def _laps_ti(sessions) -> pd.DataFrame:
    parts = []
    for sid, f in _ti_files(sessions, "laptimes"):
        d = pd.read_parquet(f).replace({"None": None})
        if d.empty:
            continue
        parts.append(pd.DataFrame({
            "session_id": sid, "driver_number": num(d.dNum), "driver_code": d.drv, "team_name": d.team,
            "lap_number": d.lap, "lap_start_utc": to_utc(d.lSD), "lap_time_s": num(d.time), "s1_s": num(d.s1),
            "s2_s": num(d.s2), "s3_s": num(d.s3), "speed_i1_kph": num(d.vi1), "speed_i2_kph": num(d.vi2),
            "speed_fl_kph": num(d.vfl), "speed_st_kph": num(d.vst), "stint": d.stint, "compound": d.compound,
            "tyre_life": d.life, "fresh_tyre": d.fresh, "is_pit_out_lap": d.pout.notna(),
            "is_pit_in_lap": d.pin.notna(), "track_status": d.status, "is_deleted": d["del"],
            "deleted_reason": d.delR, "is_personal_best": d.pb, "position": num(d.pos), "source": "tracinginsights"}))
    return pd.concat(parts, ignore_index=True)


def build_laps(sessions, sdrivers, rc) -> tuple[pd.DataFrame, dict]:
    laps = pd.concat([_laps_openf1(sessions, rc), _laps_fastf1(), _laps_ti(sessions)], ignore_index=True)
    laps = laps[laps.session_id.isin(sessions.session_id)]
    laps = laps.dropna(subset=["driver_number", "lap_number"]).drop_duplicates(["session_id", "driver_number", "lap_number"])
    laps = laps.merge(sessions[["session_id", "season", "round", "session_code"]], on="session_id")
    sd = sdrivers[["session_id", "driver_number", "driver_id", "driver_code", "team_name"]].copy()
    sd["driver_number"] = sd.driver_number.astype(float)
    laps["driver_number"] = laps.driver_number.astype(float)
    laps = laps.merge(sd, on=["session_id", "driver_number"], how="left", suffixes=("", "_sd"))
    for c in ("driver_code", "team_name"):
        laps[c] = laps[c].fillna(laps.pop(f"{c}_sd")) if f"{c}_sd" in laps else laps[c]
    laps = laps.sort_values(["session_id", "driver_number", "lap_number"]).reset_index(drop=True)
    # lap end = start + lap time; untimed laps (mostly in-laps) end at the next lap's start, capped at
    # 1.5x the session's median lap so the time spent in the garage between runs is not part of a lap
    nxt = laps.groupby(["session_id", "driver_number"]).lap_start_utc.shift(-1)
    med = laps[laps.lap_time_s.between(20, 600)].groupby("session_id").lap_time_s.median()
    cap = laps.lap_start_utc + pd.to_timedelta(1.5 * laps.session_id.map(med).fillna(120), unit="s")
    laps["lap_end_utc"] = (laps.lap_start_utc + pd.to_timedelta(laps.lap_time_s, unit="s")).fillna(nxt.where(nxt < cap, cap))
    # race positions per lap from Jolpica (all seasons) where the timing source has none
    jl = read_dir(RAW / "jolpica" / "laps", columns=["season", "round", "driver_id", "lap", "position"])
    jl = jl.assign(session_code="R").rename(columns={"lap": "lap_number", "position": "_jpos"})
    laps = laps.merge(jl, on=["season", "round", "session_code", "driver_id", "lap_number"], how="left")
    laps["position"] = laps._jpos.fillna(laps.position)
    laps = laps.drop(columns="_jpos")

    # --- flags (nothing is removed; filter on these) ---
    ends = sessions.set_index("session_id").end_utc
    neut_rc = np.zeros(len(laps), dtype=bool)
    for sid, idx in laps.groupby("session_id").groups.items():
        iv = neutralised_intervals(rc[rc.session_id.eq(sid)], ends.get(sid), is_race=sid.endswith(("_R", "_S")))
        if iv:
            g = laps.loc[idx]
            neut_rc[laps.index.get_indexer(idx)] = overlaps(g.lap_start_utc, g.lap_end_utc, iv)
    ts = laps.track_status.astype("string")
    neut_ts = ts.str.contains(NEUTRAL_CODES).fillna(False).astype(bool)
    has_ts = ts.notna() & laps.source.ne("openf1")
    laps["is_neutralised"] = np.where(has_ts, neut_ts, neut_rc)
    laps["is_yellow"] = ts.str.contains("2").astype("boolean")  # 2020-22 only (track status needed)
    both = has_ts & laps.lap_end_utc.notna()
    stats = {"neutralised_rc_vs_trackstatus_agreement_2020_22": round(float((neut_ts[both] == neut_rc[both]).mean()), 4),
             "neutralised_share_by_source": laps.groupby("source").is_neutralised.mean().round(4).to_dict()}
    laps["is_first_lap"] = laps.lap_number.eq(1) & laps.session_code.isin(["R", "S"])
    laps["is_wet_tyre"] = laps.compound.isin(["INTERMEDIATE", "WET"])
    # a lap more than 5% faster than the median of the 5 fastest is a timing error (2022 Jeddah qualifying: 73.7 s,
    # real best 88.2 s). It must not be the reference for "slow", or every real lap of the session looks slow
    timed = laps[laps.lap_time_s > 0].sort_values("lap_time_s")
    floor = laps.session_id.map(timed.groupby("session_id").lap_time_s.apply(lambda s: 0.95 * s.head(5).median()))
    best = laps[laps.lap_time_s >= floor].groupby("session_id").lap_time_s.min()
    laps["is_slow"] = laps.lap_time_s > 1.07 * laps.session_id.map(best)
    laps["is_valid_time"] = laps.lap_time_s.between(20, 600) & (laps.lap_time_s >= floor)
    tf = {True: True, False: False, "True": True, "False": False, "true": True, "false": False}
    for c in ("is_pit_out_lap", "is_pit_in_lap", "is_neutralised", "is_first_lap", "is_wet_tyre", "is_slow", "is_deleted"):
        laps[c] = laps[c].map(tf).fillna(False).astype(bool)
    laps["is_clean"] = (laps.is_valid_time & ~laps.is_pit_out_lap & ~laps.is_pit_in_lap & ~laps.is_neutralised
                        & ~laps.is_deleted & ~laps.is_first_lap & ~laps.is_slow & ~laps.is_wet_tyre)
    for c, t in {"driver_number": "Int16", "lap_number": "Int16", "stint": "Int8", "tyre_life": "Int16",
                 "position": "Int8"}.items():
        laps[c] = pd.to_numeric(laps[c], errors="coerce").round().astype(t)
    for c in ("fresh_tyre", "is_personal_best"):
        laps[c] = laps[c].map(tf).astype("boolean")
    laps["compound"] = laps.compound.replace({"None": None, "nan": None, "": None, "UNKNOWN": None, "TEST_UNKNOWN": None})
    stats["clean_share_by_session_code"] = laps.groupby("session_code").is_clean.mean().round(3).to_dict()
    front = ["session_id", "season", "round", "session_code", "driver_id", "driver_number", "driver_code", "team_name"]
    laps = laps[front + [c for c in LAP_COLS + ["lap_end_utc"] if c not in front]
                + ["is_valid_time", "is_first_lap", "is_neutralised", "is_yellow", "is_wet_tyre", "is_slow", "is_clean"]]
    return laps, stats


def build_stints(laps) -> pd.DataFrame:
    g = laps.dropna(subset=["stint"]).groupby(["session_id", "driver_id", "driver_number", "stint"], dropna=False)
    st = g.agg(compound=("compound", "first"), lap_start=("lap_number", "min"), lap_end=("lap_number", "max"),
               tyre_life_start=("tyre_life", "min"), n_laps=("lap_number", "size"), n_clean_laps=("is_clean", "sum"),
               median_clean_lap_s=("lap_time_s", lambda s: s[laps.loc[s.index, "is_clean"]].median())).reset_index()
    return st


def build_weather(sessions, t0_ff, t0_ti) -> pd.DataFrame:
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    o = read_dir(RAW / "openf1" / "weather")
    o = o[o.session_key.isin(key.index)]
    parts = [pd.DataFrame({"session_id": o.session_key.map(key), "date_utc": to_utc(o.date),
                           "air_temp_c": o.air_temperature, "track_temp_c": o.track_temperature,
                           "humidity_pct": o.humidity, "pressure_mbar": o.pressure, "rainfall": o.rainfall.astype(bool),
                           "wind_speed_ms": o.wind_speed, "wind_direction_deg": o.wind_direction, "source": "openf1"})]
    for f in sorted((RAW / "fastf1" / "weather").glob("*.parquet")):
        y, r, c = f.stem.split("_")
        sid = session_id(y, int(r), c)
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": sid, "date_utc": t0_ff.get(sid) + d.Time, "air_temp_c": d.AirTemp,
                                   "track_temp_c": d.TrackTemp, "humidity_pct": d.Humidity, "pressure_mbar": d.Pressure,
                                   "rainfall": d.Rainfall.astype(bool), "wind_speed_ms": d.WindSpeed,
                                   "wind_direction_deg": d.WindDirection, "source": "fastf1"}))
    for sid, f in _ti_files(sessions, "weather"):
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": sid, "date_utc": t0_ti.get(sid) + pd.to_timedelta(d.wT, unit="s"),
                                   "air_temp_c": d.wAT, "track_temp_c": d.wTT, "humidity_pct": d.wH, "pressure_mbar": d.wP,
                                   "rainfall": d.wR.astype(bool), "wind_speed_ms": d.wWS, "wind_direction_deg": d.wWD,
                                   "source": "tracinginsights"}))
    return pd.concat(parts, ignore_index=True).sort_values(["session_id", "date_utc"]).reset_index(drop=True)


def build_track_status(t0_ff) -> pd.DataFrame:
    parts = []
    for f in sorted((RAW / "fastf1" / "track_status").glob("*.parquet")):
        y, r, c = f.stem.split("_")
        sid = session_id(y, int(r), c)
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": sid, "date_utc": t0_ff.get(sid) + d.Time, "status": d.Status,
                                   "message": d.Message}))
    return pd.concat(parts, ignore_index=True)


def build_openf1_extra(sessions, sdrivers) -> dict[str, pd.DataFrame]:
    """OpenF1-only (2023+) live-timing feeds: position changes, gaps, overtakes."""
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    out = {}
    for name in ("position", "intervals", "overtakes"):
        d = read_dir(RAW / "openf1" / name)
        d = d[d.session_key.isin(key.index)].copy()
        d.insert(0, "session_id", d.session_key.map(key))
        d = d.rename(columns={"date": "date_utc"}).drop(columns=["session_key", "meeting_key"], errors="ignore")
        d["date_utc"] = to_utc(d.date_utc)
        out[name] = d.sort_values(["session_id", "date_utc"]).reset_index(drop=True)
    return out


# --- results -----------------------------------------------------------------------------
def build_results(sessions):
    res = []
    for kind, code in (("results", "R"), ("sprint", "S")):
        r = read_dir(RAW / "jolpica" / kind)
        g = lambda c: r[c] if c in r else np.nan
        res.append(pd.DataFrame({
            "session_id": [session_id(s, x, code) for s, x in zip(r.season, r["round"])], "season": r.season,
            "round": r["round"], "session_code": code, "driver_id": r.driver_id, "driver_number": r.number,
            "constructor_id": r.constructor_id, "grid": r.grid, "position": r.position, "position_text": r.position_text,
            "is_classified": r.position_text.astype(str).str.isdigit(), "points": r.points, "laps": r.laps,
            "status": r.status, "time_s": g("time_millis") / 1000, "fastest_lap_rank": g("fastest_lap_rank"),
            "fastest_lap_number": g("fastest_lap_lap"), "fastest_lap_time_s": g("fastest_lap_time_time_s"),
            "fastest_lap_avg_speed_kph": g("fastest_lap_average_speed_speed")}))
    results = pd.concat(res, ignore_index=True)
    q = read_dir(RAW / "jolpica" / "qualifying")
    quali = pd.DataFrame({"session_id": [session_id(s, x, "Q") for s, x in zip(q.season, q["round"])],
                          "season": q.season, "round": q["round"], "driver_id": q.driver_id, "driver_number": q.number,
                          "constructor_id": q.constructor_id, "position": q.position,
                          "q1_s": q.get("q1_s"), "q2_s": q.get("q2_s"), "q3_s": q.get("q3_s")})
    ds = read_dir(RAW / "jolpica" / "driver_standings")[["season", "round", "position", "position_text", "points", "wins",
                                                           "driver_id", "constructor_id"]]
    cs = read_dir(RAW / "jolpica" / "constructor_standings")[["season", "round", "position", "position_text", "points",
                                                                "wins", "constructor_id"]]
    pit = read_dir(RAW / "jolpica" / "pitstops")
    pits = pd.DataFrame({"session_id": [session_id(s, x, "R") for s, x in zip(pit.season, pit["round"])],
                         "season": pit.season, "round": pit["round"], "driver_id": pit.driver_id, "stop": pit.stop,
                         "lap_number": pit.lap, "local_time": pit.time, "stop_duration_s": pit.duration_s})
    # OpenF1 (2023+) adds pit-lane time; both sources number the stop by the same lap (93% match)
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    o = read_dir(RAW / "openf1" / "pit")
    o = o[o.session_key.isin(key.index)]
    o = pd.DataFrame({"session_id": o.session_key.map(key), "driver_number": o.driver_number,
                      "lap_number": o.lap_number, "pit_lane_s": o.get("lane_duration", o.get("pit_duration")),
                      "stationary_s": o.get("stop_duration")})
    sd = pd.read_parquet(CLEAN / "reference" / "session_drivers.parquet")[["session_id", "driver_number", "driver_id"]]
    o = o.merge(sd.astype({"driver_number": "int64"}), on=["session_id", "driver_number"], how="left")
    pits = pits.merge(o.drop(columns="driver_number"), on=["session_id", "driver_id", "lap_number"], how="left")
    return results, quali, ds, cs, pits


def build_classification(sessions) -> pd.DataFrame:
    """Final classification of every session (incl. practice and sprint qualifying)."""
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    o = read_dir(RAW / "openf1" / "session_result")
    o = o[o.session_key.isin(key.index)]
    first = lambda s: pd.to_numeric(s.map(lambda v: v[-1] if isinstance(v, (list, np.ndarray)) and len(v) else v), errors="coerce")
    parts = [pd.DataFrame({"session_id": o.session_key.map(key), "driver_number": o.driver_number,
                           "position": num(o.position), "n_laps": o.number_of_laps,
                           "result_time_s": first(o.duration), "gap_to_leader_s": first(o.gap_to_leader),
                           "dnf": o.get("dnf"), "dns": o.get("dns"), "dsq": o.get("dsq"), "source": "openf1"})]
    for f in sorted((RAW / "fastf1" / "results").glob("*.parquet")):
        y, r, c = f.stem.split("_")
        d = pd.read_parquet(f)
        if d.empty:
            continue
        parts.append(pd.DataFrame({"session_id": session_id(y, int(r), c), "driver_number": num(d.DriverNumber),
                                   "position": d.Position, "n_laps": d.Laps,
                                   "result_time_s": seconds(d.Time), "gap_to_leader_s": np.nan,
                                   "dnf": None, "dns": None, "dsq": None, "status": d.Status.replace("", None),
                                   "source": "fastf1"}))
    out = pd.concat(parts, ignore_index=True)
    out["driver_number"] = out.driver_number.astype("Int16")
    out["position"] = out.position.astype("Int8")
    return out


# --- radio, FIA, external, track ---------------------------------------------------------
def build_radio(sessions, events, sdrivers, laps) -> pd.DataFrame:
    on_disk = {p.name for p in RAW.rglob("*.mp3")}
    key = sessions.dropna(subset=["openf1_session_key"]).set_index("openf1_session_key").session_id
    a = read_dir(RAW / "radio_transcripts")
    a = a[a.session_key.isin(key.index)].assign(session_id=lambda d: d.session_key.map(key))
    b = read_dir(RAW / "radio_transcripts_2021_2022")
    # session_path '2021/2021-03-28_Bahrain_Grand_Prix/2021-03-26_Practice_1/'
    p = b.session_path.str.extract(r"^(\d{4})/(\d{4}-\d\d-\d\d)_[^/]+/\d{4}-\d\d-\d\d_([^/]+)/")
    race_day = {(s, d.strftime("%Y-%m-%d")): r for s, d, r in zip(events.season, events.race_start_utc, events["round"])}
    # 2021 called the sprint race itself "Sprint Qualifying" (no separate shootout until 2023)
    code = lambda s, n: "S" if int(s) == 2021 and n == "Sprint_Qualifying" else SESSION_CODES[n.replace("_", " ")]
    b["session_id"] = [session_id(s, race_day[(int(s), d)], code(s, n))
                       if pd.notna(s) and (int(s), d) in race_day and n.replace("_", " ") in SESSION_CODES else None
                       for s, d, n in zip(p[0], p[1], p[2])]
    c = read_dir(RAW / "tracinginsights" / "team_radio")
    ti = sessions[sessions.season.eq(2020)]
    by_ti = {(e.lower(), n): i for e, n, i in zip(ti.event_name, ti.session_name, ti.session_id)}
    c = pd.DataFrame({"session_id": [by_ti.get((e.replace("_", " ").lower(), s.replace("_", " "))) for e, s in zip(c.Event, c.Session)],
                      "driver_number": num(c.dNum), "date": c.date, "recording_url": c.url})
    t20 = RAW / "radio_transcripts_2020"  # HF + Whisper transcripts of the 2020 clips (radio_fill --year-2020)
    if t20.exists() and any(t20.glob("*.parquet")):
        tr = read_dir(t20).drop_duplicates("recording_url")
        cols = ["transcription", "transcription_source", "audio_duration_s", "avg_logprob", "no_speech_prob"]
        c = c.merge(tr[["recording_url"] + [k for k in cols if k in tr]], on="recording_url", how="left")
    radio = pd.concat([a, b, c], ignore_index=True)
    log.info("radio: %d clips, %d not matched to a session (testing / unknown paths)", len(radio), radio.session_id.isna().sum())
    radio = pd.DataFrame({"session_id": radio.session_id, "driver_number": num(radio.driver_number).astype("Int16"),
                          "date_utc": to_utc(radio.date), "recording_url": radio.recording_url,
                          "transcription": radio.get("transcription"), "transcription_source": radio.get("transcription_source"),
                          "audio_duration_s": radio.get("audio_duration_s"), "avg_logprob": radio.get("avg_logprob"),
                          "no_speech_prob": radio.get("no_speech_prob")})
    radio["audio_file"] = radio.recording_url.str.rsplit("/", n=1).str[-1]
    radio["has_local_audio"] = radio.audio_file.isin(on_disk)
    radio = radio.merge(sessions[["session_id", "season", "round", "session_code"]], on="session_id", how="left")
    sd = sdrivers[["session_id", "driver_number", "driver_id", "driver_code"]]
    radio = radio.merge(sd, on=["session_id", "driver_number"], how="left")
    # lap during which the clip was published
    lp = laps.dropna(subset=["lap_start_utc"])[["session_id", "driver_number", "lap_number", "lap_start_utc"]]
    radio = radio.sort_values("date_utc")
    m = pd.merge_asof(radio.dropna(subset=["date_utc", "session_id"]), lp.sort_values("lap_start_utc"),
                      left_on="date_utc", right_on="lap_start_utc", by=["session_id", "driver_number"], direction="backward")
    radio = radio.merge(m[["recording_url", "lap_number"]].drop_duplicates("recording_url"), on="recording_url", how="left")
    for c in ("season", "round"):
        radio[c] = radio[c].astype("Int16")
    # where radio_audio.build_audio puts the MP3, relative to data/clean
    radio["audio_path"] = ("radio_audio/" + radio.season.astype(str) + "/" + radio.session_id + "/"
                           + radio.audio_file).where(radio.has_local_audio & radio.session_id.notna())
    front =["session_id", "season", "round", "session_code", "driver_id", "driver_number", "driver_code", "date_utc", "lap_number"]
    return radio[front + [c for c in radio.columns if c not in front]].reset_index(drop=True)


def build_fia(events):
    by_name = _round_by_name(events)
    idx = pd.read_parquet(RAW / "fia" / "documents_index.parquet")
    idx.insert(2, "round", [by_name.get((s, e.lower())) for s, e in zip(idx.season, idx.event)])
    idx["round"] = idx["round"].astype("Int16")
    from src.data.fia_docs import pdf_paths
    idx["pdf_downloaded"] = pdf_paths(idx).map(lambda p: p.exists())
    proc = CLEAN.parent / "processed"
    extra = {}
    for name in ("fia_upgrades", "fia_upgrade_events"):
        d = pd.read_parquet(proc / f"{name}.parquet")
        if {"season", "event"} <= set(d.columns) and "round" not in d:
            d.insert(2, "round", [by_name.get((s, str(e).lower())) for s, e in zip(d.season, d.event)])
            d["round"] = d["round"].astype("Int16")
        extra[name] = d
    return idx, extra["fia_upgrades"], extra["fia_upgrade_events"]


def build_external(events):
    by_name = _round_by_name(events)
    k = RAW / "external" / "kaggle_race_events"

    def season_round(race: pd.Series) -> pd.DataFrame:
        m = race.astype(str).str.extract(r"^(\d{4})\s+(.+)$")
        s = pd.to_numeric(m[0])
        return pd.DataFrame({"season": s, "round": [by_name.get((y, str(n).lower())) if pd.notna(y) else None
                                                    for y, n in zip(s, m[1])]}, index=race.index)

    out = {}
    for name, col in (("safety_cars", "Race"), ("red_flags", "Race"), ("virtual_safety_car_estimates", "race")):
        d = pd.read_parquet(k / f"{name}.parquet")
        d = pd.concat([season_round(d[col]), d], axis=1)
        d = d[d.season >= 2020].copy()
        d["round"] = d["round"].astype("Int16")
        out[name] = d.rename(columns=lambda c: c.lower().replace(" ", "_"))
    return out


def build_track(events):
    by_name = _round_by_name(events)
    rows, layouts, outlines = [], [], []
    files = sorted((RAW / "tracinginsights" / "corners").glob("*.parquet"),
                   key=lambda f: (f.stem.split("__")[2] != "Race", f.stem))
    seen = set()
    for f in files:
        y, e, _ = f.stem.split("__")
        rnd = by_name.get((int(y), e.replace("_", " ").lower()))
        if rnd is None or (int(y), rnd) in seen:
            continue
        seen.add((int(y), rnd))
        d = pd.read_parquet(f).iloc[0]
        n = len(d.CornerNumber)
        col = lambda c: d.get(c) if d.get(c) is not None and len(np.atleast_1d(d.get(c))) == n else [None] * n
        rows.append(pd.DataFrame({"season": int(y), "round": rnd, "corner_number": d.CornerNumber,
                                  "corner_letter": col("CornerLetter"), "x": d.X, "y": d.Y, "angle_deg": d.Angle,
                                  "distance_m": d.Distance}))
        layouts.append({"season": int(y), "round": rnd, "circuit_key": d.get("CircuitKey"),
                        "circuit_name": d.get("CircuitName"), "rotation_deg": d.get("Rotation"),
                        "pit_loss_s": d.get("PitLossNormal"), "pit_loss_sc_s": d.get("PitLossSC"),
                        "pit_loss_vsc_s": d.get("PitLossVSC"), "n_corners": n})
        if d.get("TrackX") is not None and len(d.TrackX):
            outlines.append(pd.DataFrame({"season": int(y), "round": rnd, "point": np.arange(len(d.TrackX)),
                                          "x": d.TrackX, "y": d.TrackY}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(layouts), pd.concat(outlines, ignore_index=True)
