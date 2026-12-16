"""Check the community datasets in data/raw/external against the API data: do they match,
do they add anything, and what would be NULL after joining.

Usage:  python -m src.data.compare      -> prints the numbers (summary: notebook 01, sections 3.3.7 and 8.5)
"""
from __future__ import annotations

import pandas as pd

from .common import RAW, write_parquet

EXT = RAW / "external"
J = RAW / "jolpica"
O = RAW / "openf1"


def jolpica_table(name: str, seasons: range) -> pd.DataFrame:
    from . import jolpica  # imported lazily: it opens its own log file

    endpoint = {"results": "Results", "qualifying": "QualifyingResults"}[name]
    frames = []
    for s in seasons:
        path = J / name / f"{s}.parquet"
        if not path.exists():  # never re-download: the dataset is frozen (see FREEZE in common.py)
            write_parquet(jolpica.race_rows(f"{s}/{name}", endpoint), path)
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def openf1_concat(endpoint: str, session_keys) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for k in session_keys if (p := O / endpoint / f"{k}.parquet").exists()]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def compare_3am(res: pd.DataFrame) -> None:
    print("\n## 1. 3amthoughts results vs Jolpica results")
    t = pd.read_parquet(EXT / "hf_3amthoughts_results.parquet")
    print("seasons", t.season.min(), "-", t.season.max(), "rows", len(t), "cols", list(t.columns))
    t = t[t.season >= 2020].copy()
    t["fastest_lap"] = pd.to_numeric(t["fastest_lap"], errors="coerce")
    m = t.merge(res, on=["season", "round", "driver_id"], how="outer", suffixes=("_ext", "_api"), indicator=True)
    print(m.groupby("season")["_merge"].value_counts().unstack(fill_value=0).to_string())
    both = m[m["_merge"] == "both"]
    for a, b in [("constructor_id_ext", "constructor_id_api"), ("grid_ext", "grid_api"),
                 ("position_ext", "position_api"), ("points_ext", "points_api"),
                 ("status_ext", "status_api"), ("fastest_lap", "fastest_lap_rank")]:
        eq = (both[a] == both[b]) | (both[a].isna() & both[b].isna())
        print(f"  {a.removesuffix('_ext'):15s} agree {pct(eq.mean())}  "
              f"(by season: {eq.groupby(both.season).mean().round(3).to_dict()})")
    # prev_position = the driver's finishing position in the previous round?
    r = res.sort_values(["driver_id", "season", "round"]).copy()
    r["prev_pos_calc"] = r.groupby(["driver_id", "season"])["position"].shift()
    chk = t.merge(r[["season", "round", "driver_id", "prev_pos_calc"]], on=["season", "round", "driver_id"])
    eq = (chk.prev_position == chk.prev_pos_calc) | (chk.prev_position.isna() & chk.prev_pos_calc.isna())
    print(f"  prev_position == previous round's finish (same season): {pct(eq.mean())}")


def compare_vadera(res: pd.DataFrame, quali: pd.DataFrame) -> None:
    print("\n## 2. Vadera007 per-driver race summaries vs Jolpica / OpenF1")
    v = pd.read_parquet(EXT / "hf_vadera_f1_historical_data_with_features.parquet")
    print("rows", len(v), "years", sorted(v.Year.unique()), "races", v.groupby("Year").GrandPrix.nunique().to_dict())
    keys = res[["season", "round", "race_name", "driver_code", "position"]].rename(columns={"position": "finish_api"})
    m = v.merge(keys, left_on=["Year", "GrandPrix", "Driver"], right_on=["season", "race_name", "driver_code"], how="left")
    print(f"  matched to a Jolpica result: {pct(m.finish_api.notna().mean())}")
    q = quali[["season", "round", "driver_code", "position"]].rename(columns={"position": "quali_api"})
    m = m.merge(q, on=["season", "round", "driver_code"], how="left")
    print(f"  RaceFinishPosition == Jolpica finish: {pct((m.RaceFinishPosition == m.finish_api)[m.finish_api.notna()].mean())}")
    print(f"  QualiPosition == Jolpica quali pos:   {pct((m.QualiPosition == m.quali_api)[m.quali_api.notna()].mean())}")
    print("  LapsCompleted distribution:", v.LapsCompleted.describe()[["min", "50%", "max"]].to_dict())

    sessions = pd.read_parquet(O / "sessions.parquet")
    races = sessions[sessions.session_name == "Race"][["session_key", "year", "date_start"]]
    races = races.assign(race_date=races.date_start.dt.date)
    res_dates = pd.read_parquet(J / "races" / "2020.parquet").columns  # noqa: F841 (schema check only)
    laps = openf1_concat("laps", races.session_key)
    weather = openf1_concat("weather", races.session_key)
    drivers = openf1_concat("drivers", races.session_key)
    if laps.empty:
        print("  (no OpenF1 race laps on disk yet)")
        return
    agg = laps.groupby(["session_key", "driver_number"]).agg(avg_lap=("lap_duration", "mean"), n_laps=("lap_number", "max")).reset_index()
    agg = agg.merge(drivers[["session_key", "driver_number", "name_acronym"]].drop_duplicates(), on=["session_key", "driver_number"])
    wx = weather.groupby("session_key")[["air_temperature", "track_temperature"]].mean().reset_index()
    agg = agg.merge(wx, on="session_key").merge(races, on="session_key")
    v["race_date"] = pd.to_datetime(v.EventDate).dt.date
    mm = v.merge(agg, left_on=["race_date", "Driver"], right_on=["race_date", "name_acronym"])
    print(f"  rows matched to OpenF1 race sessions on disk: {len(mm)} / {len(v)}")
    if len(mm):
        print(f"  AvgLapTime vs OpenF1 mean lap: median |diff| {(mm.AvgLapTime - mm.avg_lap).abs().median():.2f} s, "
              f"corr {mm.AvgLapTime.corr(mm.avg_lap):.3f}")
        print(f"  LapsCompleted vs OpenF1 laps: equal {pct((mm.LapsCompleted == mm.n_laps).mean())}")
        print(f"  AirTemp vs OpenF1 mean air temp: median |diff| {(mm.AirTemp - mm.air_temperature).abs().median():.2f} C; "
              f"TrackTemp median |diff| {(mm.TrackTemp - mm.track_temperature).abs().median():.2f} C")


def compare_radio() -> None:
    print("\n## 3. MikCil team radio vs OpenF1 team_radio")
    h = pd.read_parquet(EXT / "hf_team_radio.parquet")
    h["racing_number"] = pd.to_numeric(h.racing_number, errors="coerce")
    print("rows", len(h), "years", h.message_timestamp.dt.year.value_counts().sort_index().to_dict(),
          "transcription empty", pct(h.transcription.fillna("").str.strip().eq("").mean()))
    sessions = pd.read_parquet(O / "sessions.parquet")
    races = sessions[sessions.session_name == "Race"]
    o = openf1_concat("team_radio", races.session_key)
    if o.empty:
        print("  (no OpenF1 team_radio on disk yet)")
        return
    done = races[races.session_key.isin(o.session_key.unique())]
    # HF messages that fall inside a downloaded OpenF1 race window
    win = pd.concat([h[(h.message_timestamp >= r.date_start - pd.Timedelta("1h")) & (h.message_timestamp <= r.date_end + pd.Timedelta("1h"))]
                     .assign(session_key=r.session_key) for r in done.itertuples()])
    a = o.sort_values("date")[["date", "driver_number", "recording_url"]]
    b = win.sort_values("message_timestamp")
    m = pd.merge_asof(b, a, left_on="message_timestamp", right_on="date", left_by="racing_number",
                      right_by="driver_number", tolerance=pd.Timedelta("10s"), direction="nearest")
    print(f"  OpenF1 race sessions with radio on disk: {len(done)}; OpenF1 clips {len(o)}, HF clips in same windows {len(win)}")
    print(f"  HF clips matched to an OpenF1 clip (same car, +-10 s): {pct(m.recording_url.notna().mean())}")
    print(f"  OpenF1 clips that get a transcription: {pct(o.recording_url.isin(m.recording_url).mean())}")
    yrs = sorted(sessions.year.unique())
    print(f"  HF covers race radio {h.message_timestamp.min().date()} .. {h.message_timestamp.max().date()}; "
          f"OpenF1 sessions on disk span {yrs}")


def compare_events() -> None:
    print("\n## 4. jtrotman race events vs OpenF1 race_control")
    sc = pd.read_parquet(EXT / "kaggle_race_events" / "safety_cars.parquet")
    rf = pd.read_parquet(EXT / "kaggle_race_events" / "red_flags.parquet")
    vsc = pd.read_parquet(EXT / "kaggle_race_events" / "virtual_safety_car_estimates.parquet")
    for name, d, col in (("safety_cars", sc, "Race"), ("red_flags", rf, "Race"), ("vsc", vsc, "race")):
        yr = d[col].str[:4].astype(int)
        print(f"  {name}: {len(d)} rows, {yr.min()}-{yr.max()}, 2020+: {(yr >= 2020).sum()} rows")
    sessions = pd.read_parquet(O / "sessions.parquet")
    meetings = pd.read_parquet(O / "meetings.parquet")[["meeting_key", "meeting_name"]]
    races = sessions[sessions.session_name == "Race"].merge(meetings, on="meeting_key")
    races["race"] = races.year.astype(str) + " " + races.meeting_name
    rc = openf1_concat("race_control", races.session_key)
    if rc.empty:
        print("  (no OpenF1 race_control on disk yet)")
        return
    rc = rc.merge(races[["session_key", "race"]], on="session_key")
    done = set(rc.race)
    api_sc = rc[rc.message.str.upper().str.startswith("SAFETY CAR DEPLOYED")].groupby("race").lap_number.apply(set)
    api_red = rc[rc.flag.eq("RED")].groupby("race").lap_number.apply(set)
    ext_sc = sc[sc.Race.isin(done)].groupby("Race").Deployed.apply(set)
    ext_red = rf[rf.Race.isin(done)].groupby("Race").Lap.apply(set)
    unmatched = sorted(set(sc.Race[sc.Race.str[:4].astype(int) >= 2023]) - set(races.race))
    print(f"  races compared (OpenF1 race_control on disk): {len(done)}; Kaggle race names not in OpenF1 meetings: {unmatched[:8]}")
    for label, e, a in (("SC deployments", ext_sc, api_sc), ("red flags", ext_red, api_red)):
        races_any = sorted(set(e.index) | set(a.index))
        same = sum(1 for r in races_any if {int(x) for x in e.get(r, set())} == {int(x) for x in a.get(r, set()) if x == x})
        near = sum(1 for r in races_any if len(e.get(r, set())) == len(a.get(r, set())))
        print(f"  {label}: races with any event {len(races_any)}; identical lap sets {same}; same count {near}")


def main() -> None:
    res = jolpica_table("results", range(2020, 2027))
    quali = jolpica_table("qualifying", range(2020, 2027))
    compare_3am(res)
    compare_vadera(res, quali)
    compare_radio()
    compare_events()


if __name__ == "__main__":
    main()
