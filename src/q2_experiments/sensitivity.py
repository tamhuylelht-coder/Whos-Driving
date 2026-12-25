"""Explore how well the linear model works without speed, revs and gears."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.q2_experiments.common import CACHE, OUT, KEY, YEARS, mates
from src.q2_experiments.features import FEATURES
from src.q2_experiments.identify import predict

PEDALS = [
    "brake_share",
    "coast",
    "full_throttle",
    "partial_throttle",
    "pedal_overlap",
    "throttle_variation",
    "brake_starts_min",
    "short_brakes",
    "lift_before_brake",
]


def main():
    scores = []
    for year in YEARS:
        laps = pd.read_parquet(CACHE / f"laps_{year}.parquet")
        train = np.load(CACHE / f"training_{year}.npz")["train"]
        test = laps[~train].merge(mates(), on=KEY, how="left", validate="m:1")
        for name, cols in [("Pedals only", PEDALS), ("All features", FEATURES)]:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=800, class_weight="balanced"),
            )
            x = laps[cols].to_numpy(float)
            classes, y = np.unique(laps.driver_id[train], return_inverse=True)
            model.fit(x[train], y)
            probs = model.predict_proba(x[~train])
            rows = predict(probs, classes, test, name)
            rows["hit"] = rows.correct.astype(float).where(rows.known)
            scores.append(rows)
            if name == "All features":
                scale, clf = model.steps[0][1], model.steps[1][1]
                params = dict(
                    mean=scale.mean_.tolist(),
                    scale=scale.scale_.tolist(),
                    coef=clf.coef_.tolist(),
                    intercept=clf.intercept_.tolist(),
                    names=classes.tolist(),
                    columns=cols,
                )
                (CACHE / f"logistic_{year}.json").write_text(json.dumps(params))
    agg = (
        pd.concat(scores)
        .groupby(["model", "session_id"])[["hit", "team_credit"]]
        .mean()
    )
    agg.to_csv(OUT / "pedal_check.csv")
    print(agg.groupby(level=0).mean())


if __name__ == "__main__":
    main()
