"""Q2. Hold out whole future rounds within each season."""

import sys
import json
import numpy as np
import pandas as pd
import subprocess
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from src.q2_experiments.common import ROOT, CACHE, OUT, KEY, LAP, YEARS, SEED, mates, races
from src.q2_experiments.features import FEATURES


def split(laps, last_round):
    train = laps["round"].le(last_round - 8).to_numpy()
    assert not set(laps.session_id[train]) & set(laps.session_id[~train])
    return train


def predict(scores, classes, test, model):
    lookup = {driver: i for i, driver in enumerate(classes)}
    true = test.driver_id.map(lookup).fillna(-1).astype(int).to_numpy()
    other = test.mate.map(lookup).fillna(-1).astype(int).to_numpy()
    ok = (true >= 0) & (other >= 0)
    team = np.full(len(test), np.nan)
    a, b = scores[ok, true[ok]], scores[ok, other[ok]]
    team[ok] = (a > b).astype(float) + 0.5 * (a == b)
    rows = test[LAP + ["mate"]].copy()
    rows["model"] = model
    rows["prediction"] = classes[scores.argmax(axis=1)]
    rows["known"] = true >= 0
    rows["correct"] = rows.driver_id.eq(rows.prediction)
    rows["team_credit"] = team
    rows["chance"] = 1 / len(classes)
    return rows


def run(year, weights=None):
    """weights: folder with the saved networks. None trains the network of this season."""
    laps = pd.read_parquet(CACHE / f"laps_{year}.parquet")
    last = races("results/race_results").groupby("season")["round"].max().loc[year]
    train = split(laps, last)
    test = laps[~train].merge(mates(), on=KEY, how="left", sort=False, validate="m:1")
    classes, y = np.unique(laps.driver_id[train], return_inverse=True)
    (CACHE / f"classes_{year}.json").write_text(json.dumps(classes.tolist()))
    x = laps[FEATURES].to_numpy(float)
    raw = np.load(CACHE / f"traces_{year}.npy")
    assert len(x) == len(raw) and np.isfinite(raw).all()
    models = {
        "Logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=800, class_weight="balanced")
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=180,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=90,
            max_depth=4,
            learning_rate=0.12,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
        ),
    }
    trials, imp = [], []
    for name, model in models.items():
        model.fit(x[train], y)
        scores = model.predict_proba(x[~train])
        trials.append(predict(scores, classes, test, name))
        print(year, name, trials[-1].correct.mean(), flush=True)
        if name == "XGBoost":
            model.save_model(CACHE / f"xgb_{year}.json")
            # Shuffling within each race preserves the circuit distribution.
            rng = np.random.default_rng(SEED)
            base = trials[-1].correct.to_numpy().astype(float)
            for j, col in enumerate(FEATURES):
                for rep in range(5):
                    shuffled = x[~train].copy()
                    for idx in test.groupby("session_id").indices.values():
                        shuffled[idx, j] = rng.permutation(shuffled[idx, j])
                    hit = classes[model.predict(shuffled)] == test.driver_id.to_numpy()
                    for sid, idx in test.groupby("session_id").indices.items():
                        imp.append((sid, col, rep, (base[idx] - hit[idx]).mean()))
    np.savez(CACHE / f"training_{year}.npz", train=train, labels=y)
    command = [sys.executable, "-m", "src.q2_experiments.cnn", str(year)]
    if weights is not None:
        command += ["--weights", str(weights)]
    subprocess.run(command, check=True, cwd=ROOT)
    trials.append(
        predict(np.load(CACHE / f"scores_{year}.npy"), classes, test, "1D CNN")
    )
    pd.concat(trials).to_parquet(CACHE / f"pred_{year}.parquet", index=False)
    pd.DataFrame(imp, columns=["session_id", "feature", "rep", "drop"]).to_csv(
        OUT / f"permutation_{year}.csv", index=False
    )
    pd.DataFrame({"session_id": laps.session_id, "train": train}).groupby(
        ["session_id", "train"]
    ).size().rename("laps").to_csv(OUT / f"split_{year}.csv")


def summarize():
    all_rows = pd.concat([pd.read_parquet(CACHE / f"pred_{y}.parquet") for y in YEARS])
    all_rows["known_hit"] = all_rows.correct.astype(float).where(all_rows.known)
    agg = all_rows.groupby(["model", "session_id"]).agg(
        n=("correct", "size"),
        known=("known", "sum"),
        accuracy=("known_hit", "mean"),
        all_accuracy=("correct", "mean"),
        chance=("chance", "mean"),
        team_n=("team_credit", "count"),
        team_accuracy=("team_credit", "mean"),
    )
    agg.to_csv(OUT / "identification_by_race.csv")
    summary = []
    for model, d in agg.groupby(level=0):
        row = dict(
            model=model,
            races=len(d),
            laps=d.n.sum(),
            known=d.known.sum(),
            team_n=d.team_n.sum(),
        )
        for col in ["accuracy", "chance", "all_accuracy", "team_accuracy"]:
            vals = d[col].dropna().to_numpy()
            draws = (
                np.random.default_rng(SEED)
                .choice(vals, (10000, len(vals)))
                .mean(axis=1)
            )
            row[col] = vals.mean()
            row[col + "_lo"], row[col + "_hi"] = np.quantile(draws, [0.025, 0.975])
        summary.append(row)
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "identification.csv", index=False)
    print(result.to_string(index=False))
    imp = pd.concat([pd.read_csv(OUT / f"permutation_{y}.csv") for y in YEARS])
    imp.groupby("feature")["drop"].mean().sort_values(ascending=False).to_csv(
        OUT / "importance.csv"
    )
    known = all_rows[all_rows.known].reset_index(drop=True)
    pd.crosstab(
        known[known.model == "XGBoost"].driver_id,
        known[known.model == "XGBoost"].prediction,
    ).to_csv(OUT / "confusion_xgb.csv")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]))
    else:
        for y in YEARS:
            run(y)
        summarize()
