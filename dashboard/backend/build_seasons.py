"""Build the small tables for the view "Q2b Same season".

Usage, from the project root with the analysis environment, after notebook 03b (Phuong's experiment):
    python -X utf8 dashboard/backend/build_seasons.py [--project another copy of the project]

The experiment trains one model per season (2023, 2024, 2025) on the early races and tests it on the last 8 rounds.
Nothing is trained here. The script counts the laps in the experiment's own predictions, and compares the 2025 model
with the CNN of notebook 03a on the laps that both of them named.

Output, in dashboard/data:
    split_races.csv     which races each model learned from and was tested on
    split_named.csv     laps and right names per model, race and driver
    split_same.csv      the same 2025 laps, named by both CNNs
    split_saved.csv     the scores the notebook reports, to check the page against
    split_features.csv  how much XGBoost loses in each race when one of its 19 numbers is mixed up
    split_pedals.csv    the share of right names from pedals only and from all 19 numbers
"""

import json

import pandas as pd

from project import CACHE, CLEAN, OUT, PROCESSED

EXPERIMENT = PROCESSED / "q2_experiments"
LAP = ["session_id", "driver_id", "lap_number"]
SEASONS = (2023, 2024, 2025)
LAST_ROUNDS = 8
MODELS = {"1D CNN": "cnn", "Logistic": "logistic", "Random forest": "forest", "XGBoost": "xgboost"}


def main():
    events = pd.read_parquet(CLEAN / "reference" / "events.parquet")[["season", "round", "event_name"]]

    # every race with a set: the split of whole seasons in 03a, and the split inside each season in 03b
    notebook = pd.read_csv(PROCESSED / "q2_split.csv")[["session_id", "set"]].assign(model="notebook")
    inside = []
    for season in SEASONS:
        t = pd.read_csv(EXPERIMENT / f"split_{season}.csv")
        inside.append(t.assign(model=str(season), set=t.train.map({True: "train", False: "test"}))[["session_id", "set", "model"]])
        assert t.train.eq(t.session_id.str[5:7].astype(int) <= events[events.season.eq(season)]["round"].max() - LAST_ROUNDS).all()
    races = pd.concat([notebook, *inside], ignore_index=True)
    races = races.assign(season=races.session_id.str[:4].astype(int), round=races.session_id.str[5:7].astype(int)).merge(events, on=["season", "round"], how="left", validate="many_to_one")
    assert races.event_name.notna().all() and not races.duplicated(["model", "session_id"]).any()
    races[["model", "session_id", "set", "event_name"]].sort_values(["model", "session_id"]).to_csv(OUT / "split_races.csv", index=False)

    # known: the driver also drove in the early races. mates: laps where the model could choose between 2 teammates
    laps = pd.concat([pd.read_parquet(CACHE / "q2_experiments" / f"pred_{s}.parquet") for s in SEASONS], ignore_index=True)
    laps["model"] = laps.model.map(MODELS)
    assert laps.model.notna().all() and not laps.duplicated(["model", *LAP]).any()
    shared = json.loads((CACHE / "q2_experiments_weights" / "expected.json").read_text(encoding="utf-8"))["correct"]
    right = laps[laps.model.eq("cnn")].groupby(laps.session_id.str[:4]).correct.sum()
    assert right.to_dict() == shared, "not the shared networks: run notebook 03b again with RETRAIN_CNN = False"
    named = laps.groupby(["model", "session_id", "driver_id", "known"]).agg(
        laps=("correct", "size"), right=("correct", "sum"), mates=("team_credit", "count"), mates_right=("team_credit", "sum"), names=("chance", lambda c: round(1 / c.iloc[0]))).reset_index()
    named.assign(known=named.known.astype(int), right=named.right.astype(int)).to_csv(OUT / "split_named.csv", index=False)

    # the fair comparison: the same laps of 2025 for both CNNs
    old = pd.read_csv(PROCESSED / "q2_cnn" / "predictions.csv")
    new = laps[laps.model.eq("cnn") & laps.known]
    same = old.assign(seasons=old["rank"].eq(1))[[*LAP, "seasons"]].merge(new.assign(season=new.correct)[[*LAP, "season"]], on=LAP, validate="one_to_one")
    same.groupby(["session_id", "driver_id"]).agg(laps=("season", "size"), seasons=("seasons", "sum"), season=("season", "sum")).reset_index().to_csv(OUT / "split_same.csv", index=False)

    saved = pd.read_csv(EXPERIMENT / "identification.csv")
    saved.assign(model=saved.model.map(MODELS))[["model", "accuracy", "team_accuracy"]].to_csv(OUT / "split_saved.csv", index=False)

    # sections 5.1 and 5.2 of the notebook: what the simpler models look at
    mixed = pd.concat([pd.read_csv(EXPERIMENT / f"permutation_{s}.csv") for s in SEASONS]).groupby(["session_id", "feature"])["drop"].mean()
    reported = pd.read_csv(EXPERIMENT / "importance.csv", index_col="feature")["drop"]
    assert (mixed.groupby("feature").mean() - reported).abs().max() < 1e-9
    mixed.round(5).reset_index().to_csv(OUT / "split_features.csv", index=False)
    pedals = pd.read_csv(EXPERIMENT / "pedal_check.csv").groupby("model")[["hit", "team_credit"]].mean()
    pedals.to_csv(OUT / "split_pedals.csv")

    print(saved.round(3).to_string(), pedals.round(3).to_string(), sep="\n")
    print(f"same laps: {len(same):,}, trained on earlier seasons {same.seasons.mean():.3f}, on the same season {same.season.mean():.3f}")


if __name__ == "__main__":
    main()
