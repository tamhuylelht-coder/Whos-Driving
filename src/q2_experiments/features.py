"""Convert a single clean race lap into pedal/corner summaries and a 5×384 trace."""

import sys
import numpy as np
import pandas as pd
from src.q2_experiments.common import CACHE, DATA, OUT, KEY, LAP, YEARS, dry_laps, races, table

CHANNELS = ["speed_kph", "throttle_pct", "brake", "gear", "rpm"]
SAMPLES = 384
STYLE = [
    "brake_share",
    "coast",
    "full_throttle",
    "partial_throttle",
    "pedal_overlap",
    "throttle_variation",
    "brake_starts_min",
    "shift_rate",
    "short_brakes",
    "lift_before_brake",
    "brake_lead_m",
    "corner_min_kph",
    "exit_throttle",
]
FEATURES = STYLE + [
    "speed_sd",
    "mean_speed",
    "rpm_sd",
    "mean_rpm",
    "mean_gear",
    "top_gear_share",
]


def summarize(raw, duration, corners):
    # Arrays are sorted by the driver's own clock. Reject incomplete laps instead of padding.
    raw = raw[np.isfinite(raw).all(axis=1)]
    if len(raw) < 100:
        return None
    t, dist, speed, throttle, brake, gear, rpm = raw.T
    if (
        t[0] > 1.5
        or t[-1] < duration - 1.5
        or np.diff(t).max() > 2
        or (np.diff(t) <= 0).any()
        or dist[-1] <= 0
        or speed.min() < 10
        or throttle.max() > 100
        or throttle.min() < 0
        or brake.max() > 1
    ):
        return None
    u = np.linspace(0, duration, SAMPLES)
    # Nearest sample for discrete controls, linear for continuous channels.
    ix = np.searchsorted((t[1:] + t[:-1]) / 2, u)
    trace = np.stack(
        [
            np.interp(u, t, speed),
            np.interp(u, t, throttle),
            brake[ix],
            gear[ix],
            np.interp(u, t, rpm),
        ]
    ).astype("float32")
    on = brake > 0.5
    gas = throttle > 2
    starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    ends = np.flatnonzero(~on[1:] & on[:-1]) + 1
    if not len(starts) or not len(ends):
        return None
    ends = np.r_[ends, len(on) - 1]
    lengths = t[ends[np.searchsorted(ends, starts)]] - t[starts]
    # Match each brake onset to the next mapped turn within 250 m.
    lead = corners[:, None] - dist[starts][None, :]
    lead = np.where((lead >= 0) & (lead <= 250), lead, np.inf).min(axis=0)
    lead = lead[np.isfinite(lead)]
    around = np.abs(dist[None, :] - corners[:, None]) <= 60
    minima = np.where(around, speed, np.inf).min(axis=1)
    good = np.isfinite(minima) & (corners + 80 <= dist[-1])
    if not len(lead) or good.sum() < len(corners) * 0.7:
        return None
    exit_gas = np.interp(corners[good] + 80, dist, throttle)
    features = [
        on.mean(),
        (~gas & ~on).mean(),
        (throttle >= 98).mean(),
        (gas & (throttle < 98)).mean(),
        (gas & on).mean(),
        np.abs(np.diff(throttle)).sum() / duration,
        len(starts) * 60 / duration,
        np.count_nonzero(np.diff(gear)) * 60 / duration,
        (lengths < 0.6).mean(),
        (~gas[starts - 1]).mean(),
        np.median(lead),
        minima[good].mean(),
        exit_gas.mean(),
        speed.std(),
        speed.mean(),
        rpm.std(),
        rpm.mean(),
        gear.mean(),
        (gear == 8).mean(),
    ]
    return dict(zip(FEATURES, features, strict=True)), trace


def build(year):
    laps = dry_laps()
    laps = laps[laps.season.eq(year)].merge(
        races("results/race_results")[KEY + ["constructor_id"]], on=KEY, validate="m:1"
    )
    corners = table("track/corners")
    cols = ["driver_number", "lap_number", "lap_time_s", "distance_m"] + CHANNELS
    rows, traces, audit = [], [], []
    for sid, group in laps.groupby("session_id"):
        turn = corners[
            (corners.season == year) & (corners["round"] == int(sid[5:7]))
        ].distance_m.to_numpy()
        tel = pd.read_parquet(
            DATA / "telemetry" / str(year) / (sid + ".parquet"), columns=cols
        )
        tel = tel.sort_values(["driver_number", "lap_number", "lap_time_s"])
        values = tel[cols[2:]].to_numpy(dtype=float, na_value=np.nan)
        index = tel.groupby(cols[:2], sort=False).indices
        before = len(rows)
        for lap in group.itertuples():
            ids = index.get((lap.driver_number, lap.lap_number))
            if ids is None:
                continue
            pair = summarize(values[ids], float(lap.lap_time_s), turn)
            if pair is None:
                continue
            features, trace = pair
            rows.append(
                {
                    **{
                        c: getattr(lap, c)
                        for c in LAP
                        + ["season", "round", "constructor_id", "lap_time_s"]
                    },
                    **features,
                }
            )
            traces.append(trace)
        audit.append((sid, len(group), len(rows) - before))
        print(*audit[-1], flush=True)
    df = pd.DataFrame(rows)
    if (
        not rows
        or df.duplicated(LAP).any()
        or not np.isfinite(df[FEATURES]).all().all()
    ):
        raise ValueError("Missing or duplicate lap features")
    df.to_parquet(CACHE / f"laps_{year}.parquet", index=False)
    np.save(CACHE / f"traces_{year}.npy", np.stack(traces))
    pd.DataFrame(audit, columns=["session_id", "eligible", "kept"]).to_csv(
        OUT / f"quality_{year}.csv", index=False
    )


def combine():
    df = pd.concat(
        [pd.read_parquet(CACHE / f"laps_{y}.parquet") for y in YEARS], ignore_index=True
    )
    df.to_parquet(CACHE / "features.parquet", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build(int(sys.argv[1]))
    else:
        for y in YEARS:
            build(y)
        combine()
