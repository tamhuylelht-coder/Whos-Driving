"""Q3. Build strictly historical features and backtest identical fields and draws."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import CACHE, OUT, KEY, SEED, races, table

STYLE = [
    "brake_share",
    "coast",
    "full_throttle",
    "brake_lead_m",
    "corner_min_kph",
    "exit_throttle",
]
BASE = ["grid_slot", "team_pace"]
VARIANTS = {
    "Grid + team": BASE,
    "With style": BASE + STYLE,
    "With style + radio": BASE + STYLE + ["response_prior"],
}
DRAWS = 10000


def past(frame, by, col, window):
    # One row per entity and event is essential here. Shift first, then roll.
    if frame.duplicated([by, "session_id"]).any():
        raise ValueError("Expected one row per group and race")
    return frame.groupby(by, sort=False)[col].transform(
        lambda s: s.shift().rolling(window, min_periods=1).mean()
    )


def design(results, laps, orders):
    base = results[
        KEY + ["season", "round", "constructor_id", "grid", "position"]
    ].copy()
    base = base.sort_values(["session_id", "driver_id"]).reset_index(drop=True)
    base["grid_slot"] = base.grid.astype(float).where(base.grid.gt(0), 21)
    dry = laps.copy()
    # Remove circuit length and broad race pace before aggregating past evidence.
    med = dry.groupby("session_id").lap_time_s.transform("median")
    dry["pace"] = 100 * (dry.lap_time_s / med - 1)
    team_key = ["session_id", "constructor_id"]
    teams = (
        base[team_key]
        .drop_duplicates()
        .merge(
            dry.groupby(team_key).pace.median().reset_index(), on=team_key, how="left"
        )
    )
    teams["team_pace"] = past(teams, "constructor_id", "pace", 5)
    base = base.merge(
        teams[team_key + ["team_pace"]], on=team_key, how="left", validate="m:1"
    )
    profile = dry.groupby(KEY)[STYLE].median().reset_index()
    grouped = profile.groupby("session_id")[STYLE]
    profile[STYLE] = (profile[STYLE] - grouped.transform("mean")) / grouped.transform(
        "std"
    ).replace(0, np.nan)
    base = base.merge(profile, on=KEY, how="left", validate="1:1")
    for col in STYLE:
        base[col] = past(base, "driver_id", col, 5)
    evidence = orders.groupby(KEY).response.agg(["sum", "count"]).reset_index()
    base = base.merge(evidence, on=KEY, how="left", validate="1:1").sort_values(
        ["session_id", "driver_id"]
    )
    for col in ["sum", "count"]:
        base[col] = (
            base[col]
            .fillna(0)
            .groupby(base.driver_id)
            .transform(lambda s: s.cumsum().shift(fill_value=0))
        )
    # Neutral two-observation prior keeps one isolated clip from dominating.
    base["response_prior"] = (base["sum"] + 1) / (base["count"] + 2)
    base["prior_orders"] = base["count"].astype(int)
    base["style_available"] = base[STYLE].notna().all(axis=1)
    base[STYLE + ["team_pace"]] = base[STYLE + ["team_pace"]].fillna(0.0)
    return base.drop(columns=["count", "sum"])


def simulate(mu, residuals, indices):
    draws = np.asarray(mu)[None, :] + residuals[indices]
    order = np.argsort(draws, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1) + 1
    return pd.DataFrame(
        {
            "win": (ranks == 1).mean(axis=0),
            "podium": (ranks <= 3).mean(axis=0),
            "expected_finish": ranks.mean(axis=0),
        }
    )


def predict_event(train, field):
    if train.session_id.max() >= field.session_id.min():
        raise ValueError("Training must end before the prediction event")
    n = len(field)
    rng = np.random.default_rng(
        SEED + int(field.session_id.iloc[0][:4] + field.session_id.iloc[0][5:7])
    )
    indices = rng.integers(0, len(train), size=(DRAWS, n))
    outputs = []
    for variant, cols in VARIANTS.items():
        model = make_pipeline(StandardScaler(), Ridge(alpha=35))
        model.fit(train[cols], train.position.astype(float))
        # Resample signed errors to reflect variation, including retirements.
        errors = train.position.to_numpy(float) - model.predict(train[cols])
        sim = simulate(model.predict(field[cols]), errors, indices)
        sim["model"] = variant
        outputs.append(pd.concat([field.reset_index(drop=True), sim], axis=1))
    return pd.concat(outputs, ignore_index=True)


def backtest(data):
    scores, predictions = [], []
    for sid, field in data[data.season >= 2024].groupby("session_id"):
        pred = predict_event(data[data.session_id < sid], field)
        predictions.append(pred)
        for name, g in pred.groupby("model"):
            brier = ((g.podium - g.position.le(3).astype(float)) ** 2).mean()
            rho = spearmanr(g.position, g.expected_finish).statistic
            scores.append((sid, name, len(g), brier, rho))
    return pd.DataFrame(
        scores, columns=["session_id", "model", "drivers", "brier", "spearman"]
    ), pd.concat(predictions)


def compare(scores):
    out = []
    for metric in ["brier", "spearman"]:
        pivot = scores.pivot(index="session_id", columns="model", values=metric)
        for model in VARIANTS:
            diff = (pivot[model] - pivot["Grid + team"]).to_numpy()
            draws = (
                np.random.default_rng(SEED)
                .choice(diff, (10000, len(diff)))
                .mean(axis=1)
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            out.append(
                (metric, model, len(diff), pivot[model].mean(), diff.mean(), lo, hi)
            )
    return pd.DataFrame(
        out,
        columns=[
            "metric",
            "model",
            "races",
            "mean",
            "delta_vs_base",
            "delta_lo",
            "delta_hi",
        ],
    )


def main():
    results = races("results/race_results")
    laps = pd.read_parquet(CACHE / "features.parquet")
    orders = pd.read_csv(OUT / "matched_orders.csv")
    data = design(results, laps, orders)
    data.to_parquet(CACHE / "history.parquet", index=False)
    scores, predictions = backtest(data)
    events = table("reference/events")[["season", "round", "event_name"]]
    predictions = predictions.merge(events, on=["season", "round"], validate="m:1")
    predictions.to_csv(OUT / "forecasts.csv", index=False)
    scores.to_csv(OUT / "forecast_by_race.csv", index=False)
    summary = compare(scores)
    summary.to_csv(OUT / "forecast_metrics.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
