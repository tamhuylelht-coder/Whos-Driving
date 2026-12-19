"""Q4: do pit-wall orders change driving, and does a stressed voice come before mistakes?

Usage:  python -m src.q4_voice      first (measures the voices, about 10 minutes)
        python -m src.q4_radio      then this (under a minute; the first run also summarises the telemetry)

Input:  data/clean/ (radio, laps, telemetry, results), labels/radio_labels.csv (orders, see labels/RULES.txt)
Output (data/processed/, not in git):
  radio_orders.parquet       one row per order: type, lap, and the change it was followed by
  radio_order_laps.parquet   laps under an order (for Q1 to remove): session_id, driver_id, lap_number, label
  radio_traits.parquet       one row per race and driver: compliance, composure, n_clips, n_orders, n_voice_clips
  q4_results.json            every number used in the report
  report/figures/q4_*.png    figures (in git)

Definitions, fixed before looking at any result:
  before / after   3 laps before and 3 laps after the lap of the order; clean laps only, same stint,
                   no safety car in between, at least 2 laps on each side, for driver AND teammate
  effect           (driver after - before) - (teammate after - before), on the same laps
  battle           on that lap, less than 1.0 s behind or ahead of a car on the same lap at the line
  mistake          a lap at least 1.5 s slower than the median of the driver's last 5 normal laps of the
                   stint, after removing what the rest of the field lost on that lap; no pit stop,
                   safety car, yellow flag, rain tyre or first lap
  stress           how far pitch, loudness and speaking rate are above the driver's own normal of that
                   season (z-scores). Only measures that rise in battles are used

Added after the first results (so read them as checks, not as planned tests):
  repeat           the same order to the same driver within 3 laps of one already counted: counted once
  recovery check   a call often comes after a slow spell that would end anyway, so each order is also compared
                   with laps without an order, allowing for the change over the 3+3 laps just before.
                   This adjusted value is the headline for push. It removes only part of such a recovery
  traffic          a car less than 1.5 s ahead at the line
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

from src.data.common import ROOT, setup_logging, write_parquet

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLEAN = ROOT / "data" / "clean"
PROCESSED = ROOT / "data" / "processed"
LABELS = ROOT / "labels" / "radio_labels.csv"
FIGURES = ROOT / "report" / "figures"
SEED = 42
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
WINDOW, MIN_LAPS = 3, 2
BATTLE_S, MISTAKE_S, TRAFFIC_S = 1.0, 1.5, 1.5
MIN_RECOVERY_ORDERS = 10  # orders needed before the recovery check reports a type
MIN_VOICE_CLIPS = 10    # clips a driver needs in a season before "normal" means anything
MIN_RACE_CLIPS = 3      # voice clips in one race needed for composure
# label -> does following it make the lap slower (+1) or faster (-1)?
ORDERS = {"push": -1, "attack": -1, "save_tyres": +1, "save_car": +1}
NAMES = {"push": "Push", "attack": "Catch / attack", "save_tyres": "Save tyres", "save_car": "Lift for fuel, brakes, engine",
         "keep_pushing": "\"Keep pushing\" (no change asked)"}
OUTCOMES = {"lap_time_s": "lap time (s)", "full_throttle_pct": "full throttle (% of lap time)",
            "coast_pct": "coasting (% of lap time)", "top_speed_kph": "top speed (km/h)"}


# --- step 1: usable clips --------------------------------------------------------------------------
def recorded_time(clips: pd.DataFrame) -> pd.Series:
    """When the message was recorded. date_utc is when F1 published the clip, up to minutes later;
    the file name ('..._20240302_181502.mp3') holds the recording time in some local clock. The clock's
    offset is the multiple of 30 minutes that puts the recording 0-100 s before publication."""
    local = pd.to_datetime(clips.audio_file.str.extract(r"_(\d{8}_\d{6})\.")[0],
                           format="%Y%m%d_%H%M%S", errors="coerce").dt.tz_localize("UTC")
    delay = (clips.date_utc - local).dt.total_seconds()
    k = np.floor((delay + 5) / 1800)
    ok = (delay - k * 1800).between(-5, 100)
    # an offset counts only if several clips of the race share it (clips republished in a batch do not fit)
    n = clips[ok].assign(k=k[ok]).groupby(["session_id", "k"]).size().rename("n").reset_index()
    n["share"] = n.n / n.groupby("session_id").n.transform("sum")
    n = n[(n.n >= 3) & (n.share >= 0.05)]
    known = set(zip(n.session_id, n.k))
    ok &= pd.Series([pair in known for pair in zip(clips.session_id, k)], index=clips.index)
    single = n[n.share >= 0.9].set_index("session_id").k  # races with one clear clock: use it for the rest
    k = k.where(ok).fillna(clips.session_id.map(single))
    return local + pd.to_timedelta(k * 1800, unit="s")


def race_clips() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clips recorded while the driver was racing, with the lap of the recording, and the count table."""
    r = pd.read_parquet(CLEAN / "radio" / "radio_clips.parquet")
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet",
                           columns=["session_id", "session_code", "driver_number", "lap_number", "lap_start_utc", "lap_end_utc"])
    laps = laps[laps.session_code.eq("R") & laps.lap_start_utc.notna()].drop(columns="session_code")
    steps = {}
    c = r[r.session_code.eq("R")]
    steps["race clips"] = c
    c = c[c.season.ne(2022)]
    steps["without 2022 (audio deleted)"] = c
    c = c[c.audio_ok.fillna(False).astype(bool) & c.transcription.notna()]
    steps["with audio and text"] = c
    c = c.assign(recorded_utc=recorded_time(c)).dropna(subset=["recorded_utc"])
    steps["with a recording time"] = c
    c = pd.merge_asof(c.drop(columns="lap_number").sort_values("recorded_utc"), laps.sort_values("lap_start_utc"),
                      left_on="recorded_utc", right_on="lap_start_utc", by=["session_id", "driver_number"])
    last = laps.groupby(["session_id", "driver_number"]).lap_number.max().rename("last_lap")
    c = c.join(last, on=["session_id", "driver_number"])
    into_lap = (c.recorded_utc - c.lap_start_utc).dt.total_seconds()
    after_race = c.lap_number.eq(c.last_lap) & ((c.recorded_utc > c.lap_end_utc) | (into_lap > 150))
    c = c[c.lap_number.notna() & ~after_race].reset_index(drop=True)
    steps["during the race"] = c
    counts = pd.DataFrame({k: v.groupby("season").size() for k, v in steps.items()}).T.fillna(0).astype(int)
    counts["total"] = counts.sum(axis=1)
    return c, counts


# --- laps: driving summary, battles, mistakes ------------------------------------------------------
def lap_driving(sessions: list[str]) -> pd.DataFrame:
    """Per race lap, from telemetry: share of the lap at full throttle, coasting and braking, top speed."""
    path = PROCESSED / "q4_lap_driving.parquet"
    if path.exists():
        done = pd.read_parquet(path)
        if set(sessions) <= set(done.session_id):
            return done
    out = []
    for sid in sessions:
        f = CLEAN / "telemetry" / sid[:4] / f"{sid}.parquet"
        if not f.exists():
            continue
        t = pd.read_parquet(f, columns=["driver_number", "lap_number", "lap_time_s", "speed_kph", "throttle_pct", "brake"])
        key = ["driver_number", "lap_number"]
        dt = t.groupby(key).lap_time_s.diff().shift(-1).clip(0, 2).fillna(0)  # time until the next sample
        known = t.throttle_pct.notna() & t.brake.notna()
        d = pd.DataFrame({"driver_number": t.driver_number, "lap_number": t.lap_number, "known": dt * known,
                          "full": dt * (t.throttle_pct.ge(95) & known).astype(float),
                          "coast": dt * (t.throttle_pct.lt(5) & t.brake.eq(0)).fillna(False).astype(float),
                          "top_speed_kph": t.speed_kph})
        g = d.groupby(key).agg(known=("known", "sum"), full=("full", "sum"), coast=("coast", "sum"),
                               top_speed_kph=("top_speed_kph", "max")).reset_index()
        g = g[g.known > 40]
        out.append(pd.DataFrame({"session_id": sid, "driver_number": g.driver_number, "lap_number": g.lap_number,
                                 "full_throttle_pct": 100 * g.full / g.known, "coast_pct": 100 * g.coast / g.known,
                                 "top_speed_kph": g.top_speed_kph.astype(float)}))
    done = pd.concat(out, ignore_index=True)
    write_parquet(done, path)
    return done


def race_laps(sessions: list[str]) -> pd.DataFrame:
    laps = pd.read_parquet(CLEAN / "timing" / "laps.parquet")
    laps = laps[laps.session_id.isin(sessions)].sort_values(["session_id", "driver_number", "lap_number"]).reset_index(drop=True)
    res = pd.read_parquet(CLEAN / "results" / "race_results.parquet")[["session_id", "driver_id", "constructor_id"]]
    laps = laps.merge(res, on=["session_id", "driver_id"], how="left")
    driving = lap_driving(sessions)
    for c in ("driver_number", "lap_number"):
        laps[c], driving[c] = laps[c].astype("int64"), driving[c].astype("int64")
    laps = laps.merge(driving, on=["session_id", "driver_number", "lap_number"], how="left")

    # battle: gap at the line to the car before or after it, both on the same lap
    o = laps.dropna(subset=["lap_end_utc"]).sort_values(["session_id", "lap_number", "lap_end_utc"])
    g = o.groupby(["session_id", "lap_number"]).lap_end_utc
    o["gap_ahead_s"], o["gap_behind_s"] = g.diff().dt.total_seconds(), -g.diff(-1).dt.total_seconds()
    laps = laps.join(o[["gap_ahead_s", "gap_behind_s"]])
    laps["battle"] = (laps[["gap_ahead_s", "gap_behind_s"]].min(axis=1) < BATTLE_S) & ~laps.is_neutralised & ~laps.is_first_lap

    # mistake: much slower than the driver's recent normal laps, more than the field
    normal = (laps.lap_time_s.notna() & ~laps.is_pit_in_lap & ~laps.is_pit_out_lap & ~laps.is_neutralised
              & ~laps.is_first_lap & ~laps.is_wet_tyre & ~laps.is_yellow.fillna(False).astype(bool))
    t = laps.lap_time_s.where(normal)
    ref = t.groupby([laps.session_id, laps.driver_number, laps.stint]).transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).median())
    loss = t - ref
    field = loss.groupby([laps.session_id, laps.lap_number]).transform("median")
    laps["loss_s"] = loss - field
    laps["mistake"] = (laps.loss_s >= MISTAKE_S).where(laps.loss_s.notna())
    return laps


# --- step 3: do orders change driving? ---------------------------------------------------------------
def load_orders(clips: pd.DataFrame) -> pd.DataFrame:
    lab = pd.read_csv(LABELS)[["audio_file", "label", "speaker"]]
    o = lab[lab.label.ne("not_an_order")].merge(
        clips[["audio_file", "session_id", "season", "driver_id", "driver_number", "lap_number", "recorded_utc"]], on="audio_file")
    o["lap_number"] = o.lap_number.astype("int64")
    o = o.sort_values("recorded_utc").reset_index(drop=True)
    return o.assign(repeat=mark_repeats(o))


def mark_repeats(orders: pd.DataFrame) -> pd.Series:
    """True for a call repeating one already counted (same driver, race and type, at most 3 laps later).
    Also catches a clip that F1 published twice."""
    repeat, counted = pd.Series(False, index=orders.index), {}
    for o in orders.sort_values("lap_number", kind="stable").itertuples():
        k = (o.session_id, o.driver_id, o.label)
        if k in counted and o.lap_number - counted[k] <= WINDOW:
            repeat[o.Index] = True
        else:
            counted[k] = o.lap_number
    return repeat


class Laps:
    """Fast look-up of 'change from before to after lap L' for any driver and race."""

    def __init__(self, laps: pd.DataFrame):
        cols = ["lap_number", "is_clean", "is_neutralised", "stint", *OUTCOMES]
        self.by = {k: g[cols].set_index("lap_number") for k, g in laps.groupby(["session_id", "driver_id"])}
        pairs = laps.dropna(subset=["constructor_id"]).groupby(["session_id", "constructor_id"]).driver_id.unique()
        self.mate = {(s, d): m for (s, _), ds in pairs.items() if len(ds) == 2 for d, m in (ds, ds[::-1])}
        # plain arrays: change() is called tens of thousands of times
        self.arrays = {k: (g.index.to_numpy(), g.is_clean.to_numpy(bool), g.is_neutralised.to_numpy(bool),
                           g.stint.to_numpy("float64", na_value=np.nan), g[list(OUTCOMES)].to_numpy("float64", na_value=np.nan))
                       for k, g in self.by.items()}
        self.seen = {}

    def change(self, sid: str, driver: str, lap: int, shift: int = 0) -> pd.Series | None:
        key = (sid, driver, lap + shift)
        if key not in self.seen:
            self.seen[key] = self._change(*key)
        return self.seen[key]

    def _change(self, sid: str, driver: str, lap: int) -> pd.Series | None:
        g = self.arrays.get((sid, driver))
        if g is None:
            return None
        number, clean, neutralised, stint, values = g
        span = (number >= lap - WINDOW) & (number <= lap + WINDOW)
        a, b = span & clean & (number > lap), span & clean & (number < lap)
        if a.sum() < MIN_LAPS or b.sum() < MIN_LAPS or neutralised[span].any() or len(np.unique(stint[span])) != 1:
            return None
        mean = lambda m: np.where(np.isnan(values[m]).all(0), np.nan, np.nansum(values[m], 0) / (~np.isnan(values[m])).sum(0).clip(1))
        return pd.Series(mean(a) - mean(b), index=list(OUTCOMES))

    def effect(self, sid: str, driver: str, lap: int, shift: int = 0) -> pd.Series | None:
        mate = self.mate.get((sid, driver))
        own = self.change(sid, driver, lap, shift)
        other = self.change(sid, mate, lap, shift) if mate and own is not None else None
        return None if other is None else own - other


def cluster_ci(values: np.ndarray, cluster: np.ndarray, rng, n: int = 4000) -> tuple[float, float]:
    """95% interval of the mean; whole races are resampled, because orders in one race are related."""
    s = pd.DataFrame({"v": values, "c": cluster}).groupby("c").v.agg(["sum", "size"]).to_numpy()
    pick = rng.integers(0, len(s), (n, len(s)))
    m = s[pick, 0].sum(1) / s[pick, 1].sum(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def test_orders(orders: pd.DataFrame, laps: pd.DataFrame, rng, log) -> tuple[pd.DataFrame, dict]:
    look = Laps(laps)
    every = orders                      # repeats still keep their laps out of the random laps
    orders = orders[~orders["repeat"]].reset_index(drop=True)
    eff = [look.effect(o.session_id, o.driver_id, o.lap_number) for o in orders.itertuples()]
    e = pd.DataFrame([x if x is not None else pd.Series(np.nan, index=list(OUTCOMES)) for x in eff]).add_prefix("effect_")
    orders = pd.concat([orders, e], axis=1)

    # random laps of the same driver and race, with no labelled order within 3 laps
    near = {(o.session_id, o.driver_id): set() for o in every.itertuples()}
    for o in every.itertuples():
        near[o.session_id, o.driver_id] |= set(range(o.lap_number - WINDOW, o.lap_number + WINDOW + 1))
    pool = {}
    for (sid, d), busy in near.items():
        laps_of = look.by.get((sid, d))
        if laps_of is not None:
            got = [look.effect(sid, d, int(n)) for n in laps_of.index if n not in busy]
            pool[sid, d] = np.array([g.to_numpy(float) for g in got if g is not None])
    orders["usable"] = False          # in the main table: has an effect and enough random laps
    res = {}
    for label in [*ORDERS, "keep_pushing"]:
        u = orders[orders.label.eq(label)]
        enough = np.array([len(pool.get((s, d), [])) >= 3 for s, d in zip(u.session_id, u.driver_id)], dtype=bool)
        ok = u[u.effect_lap_time_s.notna() & enough]
        orders.loc[ok.index, "usable"] = True
        row = {"labelled": len(u), "repeats_dropped": int((every.label.eq(label) & every["repeat"]).sum()), "usable": len(ok), "races": ok.session_id.nunique(), "drivers": ok.driver_id.nunique()}
        pre = [look.effect(o.session_id, o.driver_id, o.lap_number, -WINDOW - 1) for o in ok.itertuples()]
        pre = np.array([x.lap_time_s for x in pre if x is not None])
        row["lap_time_change_before_the_order"] = {"mean": float(pre.mean()), "n": len(pre)} if len(pre) else None
        for j, out in enumerate(OUTCOMES):
            keep = ok[ok[f"effect_{out}"].notna()]
            v = keep[f"effect_{out}"].to_numpy(float)
            if len(v) < 5:
                continue
            draws = np.stack([rng.choice(p[:, j][~np.isnan(p[:, j])], 5000) for p in
                              (pool[s, d] for s, d in zip(keep.session_id, keep.driver_id))]).mean(0)
            lo, hi = cluster_ci(v, keep.session_id.to_numpy(), rng)
            centre = draws.mean()
            row[out] = {"effect": float(v.mean()), "ci": [float(lo), float(hi)], "median": float(np.median(v)), "n": len(v),
                        "random_laps": float(centre), "p": float((1 + (np.abs(draws - centre) >= abs(v.mean() - centre)).sum()) / 5001)}
        res[label] = row
        log.info("%s: %s", label, {k: (round(x["effect"], 3), [round(c, 3) for c in x["ci"]], round(x["p"], 4)) for k, x in row.items() if k in OUTCOMES})
    return orders, res


def recovery_check(orders: pd.DataFrame, look: Laps) -> dict:
    """Effect of each order type against laps without an order, at the same change just before (3+3 laps
    ending where the order window starts). Regression with race-clustered intervals."""
    import statsmodels.formula.api as smf

    near, labelled = {}, {}
    for o in orders.itertuples():
        near.setdefault((o.session_id, o.driver_id), set()).add(o.lap_number)
        if not o.repeat:
            labelled.setdefault((o.session_id, o.driver_id, o.lap_number), o.label)
    outcomes = ["lap_time_s", "full_throttle_pct"]
    rows = []
    for (sid, d), at in near.items():
        laps_of = look.by.get((sid, d))
        if laps_of is None:
            continue
        for n in map(int, laps_of.index):
            label = labelled.get((sid, d, n), "none")
            if label not in (*ORDERS, "keep_pushing", "none") or label == "none" and any(abs(a - n) <= WINDOW for a in at):
                continue
            after, before = look.effect(sid, d, n), look.effect(sid, d, n, -WINDOW - 1)
            if after is None or before is None:
                continue
            rows.append({"race": sid, "label": label, **{k: after[k] for k in outcomes},
                         **{f"before_{k}": before[k] for k in outcomes}})
    x = pd.DataFrame(rows)
    n = x.label.value_counts()
    x = x[x.label.isin(["none", *n[n >= MIN_RECOVERY_ORDERS].index])]
    res = {}
    for out in outcomes:
        z = x.dropna(subset=[out, f"before_{out}"])
        z = z.assign(g=z.race.astype("category").cat.codes)
        m = smf.ols(f"{out} ~ C(label, Treatment('none')) + before_{out}", z).fit(cov_type="cluster", cov_kwds={"groups": z.g})
        ci = m.conf_int()
        res[out] = {"slope_on_before": float(m.params[f"before_{out}"]), "random_laps_n": int(z.label.eq("none").sum())}
        for label in z.label.unique():
            term = f"C(label, Treatment('none'))[T.{label}]"
            if label != "none":
                res[out][label] = {"effect": float(m.params[term]), "ci": [float(ci.loc[term, 0]), float(ci.loc[term, 1])],
                                   "p": float(m.pvalues[term]), "n": int(z.label.eq(label).sum())}
    return res


def traffic_check(orders: pd.DataFrame, laps: pd.DataFrame, look: Laps, rng) -> dict:
    """The lap-time effect again for orders where traffic cannot explain it. 'orders' carries effect_* columns."""
    near = laps.assign(traffic=(laps.gap_ahead_s < TRAFFIC_S).astype(float))
    near = {k: g.set_index("lap_number").traffic for k, g in near.groupby(["session_id", "driver_id"])}
    every = {}
    for o in orders.itertuples():
        every.setdefault((o.session_id, o.driver_id), []).append(o.lap_number)

    def clear(sid, driver, lap):
        t = near.get((sid, driver))
        return t is not None and all(t.reindex(r).mean() == 0 for r in (range(lap - WINDOW, lap), range(lap + 1, lap + WINDOW + 1)))

    o = orders[orders.usable].copy()
    mate = [look.mate.get((r.session_id, r.driver_id)) for r in o.itertuples()]
    o["both_clear"] = [clear(r.session_id, r.driver_id, r.lap_number) and clear(r.session_id, m, r.lap_number)
                       for r, m in zip(o.itertuples(), mate)]
    o["mate_had_no_order"] = [not any(abs(a - r.lap_number) <= WINDOW for a in every.get((r.session_id, m), []))
                              for r, m in zip(o.itertuples(), mate)]
    res = {}
    for label in [*ORDERS, "keep_pushing"]:
        for case in ("both_clear", "mate_had_no_order"):
            v = o[o.label.eq(label) & o[case]]
            if len(v) < 5:
                continue
            lo, hi = cluster_ci(v.effect_lap_time_s.to_numpy(float), v.session_id.to_numpy(), rng)
            res.setdefault(label, {})[case] = {"effect": float(v.effect_lap_time_s.mean()), "ci": [float(lo), float(hi)], "n": len(v)}
    return res


# --- step 4: the voice -----------------------------------------------------------------------------------
MEASURES = {"pitch": "pitch", "loudness": "loudness", "rate": "speaking rate"}


def voice_per_clip(clips: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Driver speech only, one row per clip, next to what happened on that lap and the three after it."""
    v = pd.read_parquet(PROCESSED / "q4_voice.parquet")
    v = v[v.role.eq("driver")].assign(sec=lambda d: d.end_s - d.start_s)
    v["pitch"] = 12 * np.log2(v.pitch_hz / 100)  # semitones: equal steps sound equal for every voice
    v = v.rename(columns={"loudness_db": "loudness", "syll_per_s": "rate"})
    w = lambda c: (v[c] * v.sec).groupby(v.audio_file).sum(min_count=1) / v.sec.where(v[c].notna()).groupby(v.audio_file).sum()
    per = pd.DataFrame({c: w(c) for c in MEASURES}).assign(speech_s=v.groupby("audio_file").sec.sum())
    per = per[per.speech_s >= 1.0]
    c = clips.merge(per, left_on="audio_file", right_index=True)
    c["lap_number"], c["driver_number"] = c.lap_number.astype("int64"), c.driver_number.astype("int64")
    key = ["session_id", "driver_number", "lap_number"]
    c = c.merge(laps[key + ["battle", "is_neutralised", "is_first_lap", "mistake", "is_wet_tyre", "gap_ahead_s"]], on=key, how="left")
    m = laps.set_index(key).mistake.astype(float)
    at = lambda k: m.reindex(pd.MultiIndex.from_arrays([c.session_id, c.driver_number, c.lap_number + k])).to_numpy()
    nxt = np.stack([at(1), at(2), at(3)])
    c["mistake_next3"] = np.where(np.isnan(nxt).all(0), np.nan, np.nanmax(np.where(np.isnan(nxt), -1, nxt), axis=0))
    c["mistake_before"] = np.nanmax(np.stack([at(0), at(-1), np.zeros(len(c))]), axis=0)
    g = c.groupby(["driver_id", "season"])
    c = c[g.audio_file.transform("size") >= MIN_VOICE_CLIPS].copy()
    for k in MEASURES:
        g = c.groupby(["driver_id", "season"])[k]
        c[f"z_{k}"] = ((c[k] - g.transform("mean")) / g.transform("std")).clip(-3, 3)
    return c


def test_voice(v: pd.DataFrame, rng, log) -> tuple[pd.DataFrame, dict]:
    res = {"clips": len(v), "drivers": int(v.driver_id.nunique())}
    # 1. does the measure work? it should rise in battles
    r = v[~v.is_neutralised.fillna(True).astype(bool) & ~v.is_first_lap.fillna(True).astype(bool)].copy()
    r["battle"] = r.battle.fillna(False).astype(bool)
    res["battle_clips"], res["calm_clips"] = int(r.battle.sum()), int((~r.battle).sum())
    res["battle"] = {}
    for k in MEASURES:
        d = r.dropna(subset=[f"z_{k}"])
        s = d.groupby(["session_id", "battle"])[f"z_{k}"].agg(["sum", "size"]).unstack(fill_value=0)
        a = s.to_numpy(float)  # columns: sum calm, sum battle, n calm, n battle
        diff = lambda m: m[..., 1] / m[..., 3] - m[..., 0] / m[..., 2]
        boot = diff(a[rng.integers(0, len(a), (4000, len(a)))].sum(1))
        res["battle"][k] = {"difference_sd": float(diff(a.sum(0))), "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])], "n": len(d)}
    valid = [k for k, x in res["battle"].items() if x["ci"][0] > 0]
    res["valid_measures"] = valid
    use = valid or list(MEASURES)
    v["stress"] = v[[f"z_{k}" for k in use]].mean(axis=1)
    log.info("battle check: %s -> used: %s", res["battle"], use)

    # 2. does stress come before a mistake? (no mistake yet on this lap or the one before)
    import statsmodels.formula.api as smf

    d = v[v.mistake_next3.notna() & v.mistake_before.eq(0) & v.stress.notna() & ~v.is_neutralised.fillna(True).astype(bool)].copy()
    d["battle"] = d.battle.fillna(False).astype(int)
    d["y"] = d.mistake_next3.astype(int)
    d["race_part"] = d.lap_number / d.last_lap
    d["group"] = d.session_id.astype("category").cat.codes
    fit = lambda x, f: smf.logit(f, x).fit(disp=0, cov_type="cluster", cov_kwds={"groups": x["group"]})
    out = {"clips": len(d), "mistakes": int(d.y.sum()), "mistake_rate": float(d.y.mean())}
    for name, f, x in [("stress", "y ~ stress + battle + race_part", d),
                       ("stress_no_traffic", "y ~ stress + race_part", d[d.battle.eq(0)]),
                       *[(f"only_{k}", f"y ~ z_{k} + battle + race_part", d.dropna(subset=[f"z_{k}"])) for k in MEASURES]]:
        m = fit(x, f)
        term = m.params.index[1]
        ci = np.exp(m.conf_int().loc[term])
        out[name] = {"odds_ratio": float(np.exp(m.params[term])), "ci": [float(ci[0]), float(ci[1])], "p": float(m.pvalues[term]), "n": len(x)}
    d["third"] = pd.qcut(d.stress, 3, labels=["calm", "normal", "stressed"])
    out["rate_by_third"] = {str(k): {"rate": float(g.y.mean()), "n": len(g)} for k, g in d.groupby("third", observed=True)}
    # can it warn? share of (mistake, no mistake) pairs where the mistake clip sounds more stressed; 0.5 = coin flip
    from scipy.stats import mannwhitneyu
    a, b = d.stress[d.y.eq(1)], d.stress[d.y.eq(0)]
    out["auc"] = float(mannwhitneyu(a, b).statistic / (len(a) * len(b)))
    # the other direction: is the voice raised right AFTER a mistake?
    q = v[v.stress.notna() & ~v.is_neutralised.fillna(True).astype(bool)]
    a, b = q.stress[q.mistake_before.eq(1)], q.stress[q.mistake_before.eq(0)]
    out["after_mistake"] = {"difference_sd": float(a.mean() - b.mean()), "n": len(a), "p": float(mannwhitneyu(a, b).pvalue)}
    res["mistakes"] = out
    log.info("mistakes: %s", out)
    return v, res


# --- step 5: one row per race and driver --------------------------------------------------------------------
def traits(clips: pd.DataFrame, orders: pd.DataFrame, v: pd.DataFrame, use: list[str]) -> pd.DataFrame:
    key = ["session_id", "driver_id"]
    o = orders[orders.label.isin(ORDERS) & orders.effect_lap_time_s.notna()].copy()
    o["followed_s"] = o.effect_lap_time_s * o.label.map(ORDERS)  # seconds in the direction that was asked
    # composure may only know the past: "normal" is the average of the driver's clips up to and including this race
    v = v.sort_values("recorded_utc")
    z = []
    for k in use:
        hist = v.groupby(key, sort=False)[k].agg(["sum", "count", lambda s: (s ** 2).sum()])
        hist.columns = ["s", "n", "q"]
        hist = hist.reset_index().assign(order=lambda d: d.session_id).sort_values("order")
        c = hist.groupby(["driver_id", hist.session_id.str[:4]])[["s", "n", "q"]].cumsum()
        mean, var = c.s / c.n, c.q / c.n - (c.s / c.n) ** 2
        hist["z"] = np.where(c.n >= MIN_VOICE_CLIPS, (hist.s / hist.n - mean) / np.sqrt(var), np.nan)
        z.append(hist.set_index(key).z)
    nv = v.groupby(key).size()
    out = pd.DataFrame({"n_clips": clips.groupby(key).size()})
    out["n_orders"] = o.groupby(key).size()
    out["n_voice_clips"] = nv
    out["compliance"] = o.groupby(key).followed_s.mean()
    out["composure"] = -pd.concat(z, axis=1).mean(axis=1).where(nv >= MIN_RACE_CLIPS)
    out[["n_orders", "n_voice_clips"]] = out[["n_orders", "n_voice_clips"]].fillna(0).astype(int)
    return out.reset_index()[["session_id", "driver_id", "compliance", "composure", "n_clips", "n_orders", "n_voice_clips"]]


# --- figures ----------------------------------------------------------------------------------------------------
def figures(res: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    labels = [k for k in NAMES if k in res["orders"] and "lap_time_s" in res["orders"][k]]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, out in zip(axs, ["lap_time_s", "full_throttle_pct", "coast_pct"]):
        for i, k in enumerate(labels):
            x = res["orders"][k].get(out)
            if not x:
                continue
            ax.plot(x["ci"], [i - 0.13] * 2, color=BLUE, lw=2)
            ax.plot(x["effect"], i - 0.13, "o", color=BLUE, ms=6, label="compared with the teammate" if i == 0 else None)
            ax.plot(x["random_laps"], i - 0.13, "|", color="black", ms=10, label="random laps without an order" if i == 0 else None)
            y = res["recovery"].get(out, {}).get(k)
            if y:
                ax.plot(y["ci"], [i + 0.13] * 2, color=ORANGE, lw=2, ls="--")
                ax.plot(y["effect"], i + 0.13, "D", color=ORANGE, ms=5, label="allowing for the change before the call" if i == 0 else None)
        ax.axvline(0, color="grey", lw=0.8, ls="--")
        ax.set_xlabel(f"change in {OUTCOMES[out]}")
    axs[0].set_ylim(-0.5, len(labels) - 0.5)
    axs[0].set_yticks(range(len(labels)), [f"{NAMES[k]} (n={res['orders'][k]['usable']})" for k in labels])
    axs[0].invert_yaxis()
    fig.suptitle("What changes in the 3 laps after an order? (points: mean, lines: 95% interval)", fontsize=10)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / "q4_orders.png", dpi=150)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    for i, (k, x) in enumerate(res["voice"]["battle"].items()):
        a.plot(x["ci"], [i, i], color=BLUE, lw=2)
        a.plot(x["difference_sd"], i, "o", color=BLUE, ms=7)
    a.axvline(0, color="grey", lw=0.8, ls="--")
    a.set_yticks(range(len(MEASURES)), list(MEASURES.values()))
    a.invert_yaxis()
    a.set_xlabel("battle minus no battle (standard deviations of the driver)")
    a.set_title("Does the voice rise in a battle?")
    t = res["voice"]["mistakes"]["rate_by_third"]
    rate = np.array([100 * x["rate"] for x in t.values()])
    err = np.array([196 * np.sqrt(x["rate"] * (1 - x["rate"]) / x["n"]) for x in t.values()])
    b.bar([f"{k}\n(n={x['n']})" for k, x in t.items()], rate, yerr=err, color=[BLUE, "#b0b0b0", ORANGE], width=0.6, capsize=4)
    b.set_ylabel("mistake in the next 3 laps (%)")
    b.set_title("Do mistakes follow a stressed voice?")
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_voice.png", dpi=150)
    plt.close(fig)


def analyse(log) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Every number and table of Q4, without writing anything."""
    rng = np.random.default_rng(SEED)
    clips, counts = race_clips()
    log.info("clips left after each filter\n%s", counts.to_string())
    laps = race_laps(sorted(clips.session_id.unique()))
    every = load_orders(clips)
    look = Laps(laps)
    orders, order_res = test_orders(every, laps, rng, log)
    recovery = recovery_check(every, look)
    log.info("recovery check: %s", recovery)
    traffic = traffic_check(orders, laps, look, np.random.default_rng(SEED))
    log.info("traffic check: %s", traffic)
    voice, voice_res = test_voice(voice_per_clip(clips, laps), rng, log)
    labels = pd.read_csv(LABELS)
    res = {"clips": {"steps": counts.reset_index(names="step").to_dict("records"), "used_per_driver": clips.driver_id.value_counts().to_dict()},
           "labels": {"read": len(labels), "counts": labels.label.value_counts().to_dict(),
                      "checked_by_hand": int(labels.checked_by_hand.notna().sum())},
           "mistake_rate_per_lap": float(laps.mistake.astype(float).mean()),
           "orders": order_res, "recovery": recovery, "traffic": traffic, "voice": voice_res}
    # every call counts here, repeats included: these laps were all driven under an order
    under = every[every.label.isin([*ORDERS, "defend"])]
    under = pd.concat([under[["session_id", "driver_id", "label"]].assign(lap_number=under.lap_number + k) for k in range(WINDOW + 1)])
    under = (under.drop_duplicates(["session_id", "driver_id", "lap_number"])[["session_id", "driver_id", "lap_number", "label"]]
             .sort_values(["session_id", "driver_id", "lap_number"]))
    tr = traits(clips, orders, voice, voice_res["valid_measures"] or list(MEASURES))
    assert not tr.duplicated(["session_id", "driver_id"]).any()
    res["traits"] = {"rows": len(tr), "with_compliance": int(tr.compliance.notna().sum()), "with_composure": int(tr.composure.notna().sum())}
    return res, {"radio_orders": orders, "radio_order_laps": under, "radio_traits": tr}


def save(res: dict, tables: dict[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        write_parquet(table, PROCESSED / f"{name}.parquet")
    (PROCESSED / "q4_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    figures(res)


def main() -> None:
    log = setup_logging("q4_radio")
    res, tables = analyse(log)
    save(res, tables)
    log.info("done: %s", res["traits"])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
