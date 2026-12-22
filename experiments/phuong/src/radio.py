"""Q4 support. Broadcast timing and speaker identity limit interpretation."""

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scipy.signal import resample_poly
from scipy.fft import rfft, irfft
import soundfile as sf
from common import ROOT, DATA, CACHE, OUT, KEY, LAP, YEARS, table, races, mates

PATTERNS = {
    "save": r"\b(?:save|manage|protect|look after|nurse) (?:the |your |those )?(?:tyres?|tires?|rears?|fronts?)\b|\blift (?:and |& )?coast\b",
    "defend": r"\b(?:defend (?:now|from|against|position|hard)|protect (?:the |your )?position|keep .{1,20} behind|need to defend)\b",
    "attack": r"\b(?:let.s attack|go for (?:the move|it)|attack now|try (?:and |to )?(?:pass|overtake)|overtake available)\b",
    "push": r"\b(?:(?:keep|start) pushing|(?:please|let.s|can|need to|full|to) push|push (?:now|hard|this lap|all|on|push|to|for)|push$)\b",
}


def label(text):
    s = str(text).lower().strip(" .!")
    if re.search(
        r"\b(?:don.t|do not|no need to|can.t|cannot|if i|should i|i can|i.m) (?:\w+ ){0,2}(?:push|attack|save|defend)",
        s,
    ):
        return "other"
    return next((tag for tag, pat in PATTERNS.items() if re.search(pat, s)), "other")


def align():
    clips = races("radio/radio_clips")
    clips["order"] = clips.transcription.map(label)
    clips["driver_number"] = clips.driver_number.astype("int64")
    gaps = table("timing/intervals")
    gaps = gaps[gaps.session_id.isin(clips.session_id.unique())]
    clips = pd.merge_asof(
        clips.sort_values("date_utc"),
        gaps[["session_id", "date_utc", "driver_number", "interval"]].sort_values(
            "date_utc"
        ),
        by=["session_id", "driver_number"],
        on="date_utc",
        direction="backward",
        tolerance=pd.Timedelta(seconds=10),
    )
    # A battle means following the car in front by at most one second.
    clips["battle"] = clips.interval.le(1).astype("boolean").where(clips.interval.gt(0))
    laps = races("timing/laps")
    clips = clips.merge(
        laps[LAP + ["lap_start_utc", "lap_end_utc"]], on=LAP, how="left", validate="m:1"
    )
    clips["aligned"] = clips.date_utc.ge(clips.lap_start_utc) & clips.date_utc.le(
        clips.lap_end_utc
    )
    path = Path(os.getenv("F1_RADIO_REVIEW", ROOT / "data/radio_review.csv"))
    if not path.is_file():
        raise FileNotFoundError(
            "Set F1_RADIO_REVIEW to the private review CSV for --full"
        )
    review = pd.read_csv(path)
    clips = clips.merge(
        review, on=["session_id", "audio_file", "order"], how="left", validate="m:1"
    )
    clips["order"] = clips.reviewed.fillna(clips.order)
    return clips


def acoustic(path):
    """Median periodic fundamental estimate, relative level and clip duration."""
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    duration = len(x) / fs
    x = resample_poly(x, 8000, fs)
    x -= x.mean()
    level = 10 * np.log10(max(1e-12, float(np.mean(x * x))))
    if len(x) < 320:
        return np.nan, level, duration
    frames = np.lib.stride_tricks.sliding_window_view(x, 320)[::160].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames *= np.hanning(320)
    ac = irfft(np.abs(rfft(frames, n=640)) ** 2, n=640)
    lag = ac[:, 23:107].argmax(axis=1) + 23
    peaks = ac[np.arange(len(lag)), lag]
    voiced = (ac[:, 0] > 0.01 * ac[:, 0].max()) & (peaks > 0.40 * ac[:, 0])
    pitch = np.median(8000 / lag[voiced]) if voiced.sum() >= 8 else np.nan
    return pitch, level, duration


def voice(clips, year):
    subset = clips[clips.season.eq(year) & clips.audio_ok.eq(True)]
    rows = []
    for path in subset.audio_path.dropna().unique():
        pitch, db, seconds = acoustic(DATA / path)
        rows.append((path, pitch, db, seconds))
    pd.DataFrame(
        rows, columns=["audio_path", "pitch_hz", "level_dbfs", "seconds"]
    ).to_parquet(CACHE / f"voice_{year}.parquet", index=False)


def battle_test(clips):
    valid = clips[
        clips.level_dbfs.gt(-60)
        & clips.seconds.ge(1)
        & clips.aligned
        & clips.battle.notna()
        & clips.order.eq("other")
    ].copy()
    rows = []
    for col in ["pitch_hz", "level_dbfs", "words_s"]:
        grouped = valid.groupby(["driver_id", "battle"])[col]
        cells = (
            grouped.mean()
            .where(grouped.count() >= 5)
            .unstack()
            .reindex(columns=[False, True])
            .dropna()
        )
        delta = cells[True] - cells[False]
        p = (
            wilcoxon(delta, alternative="greater").pvalue
            if len(delta) >= 6 and delta.abs().sum() > 0
            else np.nan
        )
        rows.append(
            [col, len(delta), delta.mean(), p, bool(p < 0.05 / 3 and delta.mean() > 0)]
        )
    stats = pd.DataFrame(
        rows,
        columns=[
            "signal",
            "paired_drivers",
            "mean_battle_minus_other",
            "p_one_sided",
            "passes",
        ],
    )
    stats.to_csv(OUT / "battle_check.csv", index=False)
    return stats.passes.all()


def responses(clips, laps):
    # Measure both cars on exactly the same two lap numbers around publication.
    tagged = clips[clips.aligned & clips.order.ne("other")].copy()
    tagged = tagged[~tagged.duplicated(LAP, keep=False)].merge(
        mates(), on=KEY, validate="m:1"
    )
    metrics = ["lap_time_s", "full_throttle", "coast", "brake_share"]
    for driver in ("driver_id", "mate"):
        for suffix, offset in [("before", -1), ("after", 1)]:
            window = laps[LAP + metrics].copy()
            window["lap_number"] -= offset
            cols = {c: f"{driver}_{suffix}_{c}" for c in metrics}
            window = window.rename(columns={**cols, "driver_id": driver})
            tagged = tagged.merge(
                window, on=["session_id", driver, "lap_number"], validate="m:1"
            )
    for metric in metrics:

        def change(who):
            return tagged[f"{who}_after_{metric}"] - tagged[f"{who}_before_{metric}"]

        tagged["net_" + metric] = change("driver_id") - change("mate")
    # Directional proxies. Defending has no unambiguous desired pace change.
    tagged["response"] = np.select(
        [tagged.order.eq("save"), tagged.order.isin(["push", "attack"])],
        [
            tagged.net_coast.gt(0).astype(float),
            tagged.net_lap_time_s.lt(0).astype(float),
        ],
        default=np.nan,
    )
    return tagged


def main():
    clips = align()
    audio = pd.concat([pd.read_parquet(CACHE / f"voice_{y}.parquet") for y in YEARS])
    clips = clips.merge(audio, on="audio_path", how="left", validate="m:1")
    clips["words_s"] = clips.transcription.str.split().str.len() / clips.seconds
    passed = battle_test(clips)
    if passed:
        # Only a clip-level association. Use prior clips for each car's reference.
        cols = ["pitch_hz", "level_dbfs", "words_s"]
        clips = clips.sort_values("date_utc")
        g = clips.groupby("driver_id")[cols]
        z = (
            clips[cols] - g.transform(lambda s: s.shift().expanding(10).mean())
        ) / g.transform(lambda s: s.shift().expanding(10).std()).replace(0, np.nan)
        clips["arousal"] = z.mean(axis=1, skipna=False)
        nxt = races("timing/laps")[LAP + ["is_deleted"]].copy()
        nxt["lap_number"] -= 1
        error = clips[clips.aligned & clips.arousal.notna()].merge(nxt, on=LAP)
        error.groupby(error.arousal.gt(0)).is_deleted.agg(
            ["mean", "size", "sum"]
        ).to_csv(OUT / "next_lap_deletions.csv")
    clips[clips.aligned & clips.order.ne("other")].sort_values("date_utc")[
        LAP + ["date_utc", "order", "battle", "audio_path"]
    ].to_csv(OUT / "radio_timeline.csv", index=False)
    events = responses(clips, pd.read_parquet(CACHE / "features.parquet"))
    events[
        LAP
        + [
            "mate",
            "order",
            "net_lap_time_s",
            "net_full_throttle",
            "net_coast",
            "net_brake_share",
            "response",
        ]
    ].to_csv(OUT / "matched_orders.csv", index=False)
    events.groupby("order").agg(
        n=("order", "size"),
        median_seconds=("net_lap_time_s", "median"),
        median_coast=("net_coast", "median"),
        median_full=("net_full_throttle", "median"),
        response_rate=("response", "mean"),
    ).to_csv(OUT / "orders_summary.csv")
    clips[
        LAP
        + [
            "date_utc",
            "order",
            "aligned",
            "battle",
            "interval",
            "pitch_hz",
            "level_dbfs",
            "words_s",
            "transcription",
            "audio_path",
        ]
    ].to_parquet(CACHE / "timeline.parquet", index=False)
    print(
        "Aligned",
        clips.aligned.sum(),
        "of",
        len(clips),
        "Matched",
        len(events),
        "Gate passed",
        passed,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        voice(align(), int(sys.argv[1]))
    else:
        main()
