"""Build the small tables the dashboard reads.

Usage, from the project root with the analysis environment (after the numbered notebooks):
    python -X utf8 dashboard/backend/build_data.py [--project another copy of the project]

The model results come from the team's own notebooks. Each one runs in memory up to the
cell that holds the result, then the result is saved from its variables. The notebooks,
their figures and data/processed are not changed by this script, apart from eda_seasons.csv,
q2_split.csv and q3_features.csv, which the notebooks write themselves with the same content.

Output: dashboard/data (tables) and dashboard/static/traces (corner speeds, 1 file per race)
"""

import json
from concurrent.futures import ProcessPoolExecutor

import nbformat
import numpy as np
import pandas as pd
import torch
from nbclient import NotebookClient

from project import CACHE, CLEAN, OUT, PROCESSED, ROOT, TRACES
from build_maps import track_maps, widest
from src import q2_cnn                                   # the team's CNN script, to look inside the trained network

NETWORK = CACHE / "q2_cnn_weights"                       # the shared network, downloaded by the Q2 notebook

# Notebook paths, in one place because the numbering may change
EDA_NOTEBOOK = next((ROOT / "notebooks").glob("*_eda.ipynb"))
Q1_NOTEBOOK = next((ROOT / "notebooks").glob("*_Q1_teammates.ipynb"))
Q2_NOTEBOOK = next((ROOT / "notebooks").glob("*_Q2_identification.ipynb"))   # the numbers in front have changed before
Q3_NOTEBOOK = next((ROOT / "notebooks").glob("*_Q3_race_winner.ipynb"))
Q4_NOTEBOOK = next((ROOT / "notebooks").glob("*_Q4_radio.ipynb"))

EXAMPLE = ("2024_15_R", "1", ["norris", "piastri"])      # race, corner and teammates of the "4 numbers" picture

SEED = 42
STEP_M = 20            # corner speed traces: one point every 20 m
MIN_SAMPLES = 5        # readings needed for a point

# ---------------------------------------------------------------- code added to the notebooks

SAVE_GRID = """
# section 9: where the cars that finish end up, by the place they started from
finish.rename("finish").to_frame().assign(cars=classified.groupby("grid").size()).to_csv(OUT / "q3_grid.csv")
json.dump({"rho": float(rho), "pole_win": float(pole_win) / 100, "races": len(pole), "first": int(starters.season.min()), "last": int(starters.season.max())}, open(OUT / "q3_grid.json", "w"))
"""

SAVE_MISSING = """
style[HABITS].isna().mean().rename("missing").rename_axis("habit").to_csv(OUT / "q1_missing.csv")      # section 2.4
"""

SAVE_STABLE = """
# sections 7.2 and 7.3: every driver's average over the odd and over the even races, as in stability()
kept = []
for car, t in [("in", race_level), ("out", race_level_no_car)]:
    t = t[t["era"] == "2021-2025"].sort_values(["driver_id", "session_id"]).copy()
    t["half"] = t.groupby("driver_id").cumcount() % 2
    t = t[t.groupby("driver_id")["session_id"].transform("nunique") >= MIN_RACES_PER_DRIVER]
    halves = t.groupby(["driver_id", "half"])[REL].mean().unstack("half")
    for h in REL:
        kept.append(halves[h].dropna().set_axis(["odd", "even"], axis=1).reset_index().assign(car=car, habit=h))
    asked = stability({"in": race_level, "out": race_level_no_car}[car]).set_index("habit").correlation
    assert all(round(k.odd.corr(k.even), 2) == asked[k.habit.iloc[0]] for k in kept[-4:])
pd.concat(kept)[["car", "habit", "driver_id", "odd", "even"]].to_csv(OUT / "q1_stable.csv", index=False)
"""

SAVE_Q2 = f"""
# which name each model gave, per race and driver, on the laps that every method can score (section 8.1)
cnn = pd.read_csv(processed / "q2_cnn" / "predictions.csv")
reported = json.loads((root / "data" / "cache" / "q2_cnn_weights" / "expected.json").read_text(encoding="utf-8"))
assert hashlib.sha256("\\n".join(cnn["pred"]).encode()).hexdigest() == reported["named_drivers_sha256"], "run section 8 of the Q2 notebook again"
same = cnn[LAP_KEY]
models = {{"cnn": cnn, **{{method: result.merge(same, on=LAP_KEY, validate="one_to_one")
                         for method, result in [("logistic", result_logit), ("forest", result_forest), ("xgboost", result_xgb), ("profile", result_closest)]}}}}
assert all(len(laps) == len(same) for laps in models.values())
for method, name in [("cnn", "CNN"), ("profile", "Closest profile")]:
    assert len(same) == reported["laps"][name] and models[method]["rank"].eq(1).sum() == reported["correct"][name], name
pd.concat([laps.assign(method=method) for method, laps in models.items()]).groupby(["method", "session_id", "driver_id", "pred"]).size().rename("laps").reset_index().to_csv(OUT / "q2_named.csv", index=False)
json.dump({{"test_laps": len(cnn), "clean_laps": n_before, "candidates": float(cnn["n_candidates"].mean()),
           "names": cnn.groupby("session_id")["n_candidates"].first().astype(int).to_dict()}}, open(OUT / "q2.json", "w"))
assert cnn.groupby("session_id")["n_candidates"].nunique().eq(1).all()

# every method on the same laps, so that their scores can be compared
scores = pd.read_csv(processed / "q2_cnn_comparison.csv")[["method", "accuracy", "top3", "test_laps"]]
for method, name in [("logistic", "Logistic regression"), ("forest", "Random forest")]:
    scores.loc[len(scores)] = [name, models[method]["rank"].eq(1).mean(), models[method]["rank"].le(3).mean(), len(same)]
assert scores["test_laps"].eq(len(same)).all()
scores.to_csv(OUT / "q2_methods.csv", index=False)

# the lap that explains the models: drawn at random from the laps that all of them name correctly
right = cnn[cnn["rank"].eq(1)]
for laps in models.values():
    right = right.merge(laps.loc[laps["rank"].eq(1), LAP_KEY], on=LAP_KEY)
example = right.sample(1, random_state={SEED}).iloc[0]
layout = example["layout"]
lap = test_corners[(test_corners[LAP_KEY] == example[LAP_KEY]).all(axis=1)].set_index("corner")[REL]
turns = sorted(lap.index, key=lambda c: (int("".join(filter(str.isdigit, str(c)))), str(c)))
here, usual = profiles.xs(layout, level="layout")[REL], spread.xs(layout, level="layout")[REL].reindex(turns)
lap, profile = lap.reindex(turns), {{d: t.droplevel("driver_id").reindex(turns) for d, t in here.groupby(level="driver_id") if d in cand_by_layout[layout]}}
distance = pd.Series({{d: (((lap - t) / usual) ** 2).stack().mean() for d, t in profile.items()}}).dropna().sort_values()    # section 3.2
frame, ranked = closest_ranking(layout, profiles)
assert list(distance.index) == list(ranked[(frame[LAP_KEY] == example[LAP_KEY]).all(axis=1).to_numpy()][0])[:len(distance)]

# the models of this track, trained again as in sections 4.1 and 4.4, to look inside
names, on_lap = np.array(cand_by_layout[layout]), lambda index: (index.to_frame(index=False)[LAP_KEY] == example[LAP_KEY]).all(axis=1).to_numpy()
table = lambda t: t.pivot(index=LAP_KEY, columns="corner", values=REL)
train_x = table(train_corners[train_corners["layout"].eq(layout) & train_corners["driver_id"].isin(names)])
test_x = table(test_corners[test_corners["layout"].eq(layout)]).reindex(columns=train_x.columns)
raw = test_x[on_lap(test_x.index)].to_numpy(dtype=float)
x = np.nan_to_num(raw)
y = train_x.index.get_level_values("driver_id").map({{d: i for i, d in enumerate(names)}}).to_numpy()
logistic, forest = [make().fit(train_x.fillna(0.0).to_numpy(dtype=float), y) for make in (make_logistic, make_forest)]
def shares(model, x=x):
    share = pd.Series(model.predict_proba(x)[0], index=names[model.classes_]).sort_values(ascending=False)
    assert share.index[0] == example["driver_id"]
    return [[d, round(float(v), 4)] for d, v in share.items()]
scaler, weights = logistic[0], logistic[1]
me = list(names[weights.classes_]).index(example["driver_id"])
scaled = pd.Series(scaler.transform(x)[0], index=train_x.columns)
weight = pd.Series(weights.coef_[me], index=train_x.columns)
assert np.isclose((scaled * weight).sum() + weights.intercept_[me], weights.decision_function(scaler.transform(x))[0][me])
grid = lambda v: [[round(float(v[h, c]), 3) if (h, c) in v.index else None for c in turns] for h in REL]
votes = pd.Series([names[int(tree.predict(x)[0])] for tree in forest.estimators_]).value_counts()
boosted = XGBClassifier(**XGB_SETTINGS, random_state=SEED, n_jobs=1).fit(train_x.to_numpy(dtype=float), y)
rounds = list(range(0, XGB_SETTINGS["n_estimators"] + 1, 5))
path = [np.full(len(names), 1 / len(names))] + [boosted.predict_proba(raw, iteration_range=(0, k))[0] for k in rounds[1:]]     # no tree yet: every driver is equally likely
ahead = [d for d, _ in shares(boosted, raw)[:5]]
inside = {{"xgboost": {{"share": shares(boosted, raw), "rounds": rounds, "path": [[d, [round(float(p[list(names).index(d)]), 4) for p in path]] for d in ahead],
                     "uses": [round(float(v), 4) for v in pd.concat(importances, axis=1).mean(axis=1).reindex(REL)]}},
          "logistic": {{"share": shares(logistic), "scaled": grid(scaled), "weight": grid(weight), "start": round(float(weights.intercept_[me]), 3)}},
          "forest": {{"share": shares(forest), "votes": [[d, int(n)] for d, n in votes.items()]}}}}

values = lambda t: [[None if pd.isna(v) else round(float(v), 2) for v in t[h]] for h in REL]
json.dump({{"session_id": example["session_id"], "driver_id": example["driver_id"], "lap_number": int(example["lap_number"]), "layout": layout,
           "right_laps": len(right), "corners": [str(c) for c in turns], "lap": values(lap), "profile": values(profile[distance.index[0]]),
           "spread": values(usual), "distance": [[d, round(float(v), 3)] for d, v in distance.items()], **inside}}, open(OUT / "q2_example.json", "w"))
"""

SAVE_Q3 = """
# The notebook tests 2025. The page also opens 2022 to 2024, with the same model and inputs,
# always trained on the seasons before that year only. 2021 has no earlier season.
notebook_test, by_year, tested = test.copy(), {}, []
for year in range(FIRST_SEASON + 1, LAST_SEASON + 1):
    earlier = features["season"] < year
    mean, std = features.loc[earlier, INPUTS].mean(), features.loc[earlier, INPUTS].std()
    for col in INPUTS:
        features[col + "_z"] = (features[col] - mean[col]) / std[col]
    test = features[features["season"] == year].copy()
    models = {}
    for name, inputs in MODELS.items():
        test["chance_" + name], model = win_chance(inputs, features[earlier])
        models[name] = {"inputs": inputs, "intercept": float(model.intercept_[0]), "coef": model.coef_[0].tolist()}
    by_year[year] = {"mean": mean.to_dict(), "std": std.to_dict(), "models": models}
    tested.append(test)
for name in MODELS:
    assert np.allclose(test["chance_" + name], notebook_test["chance_" + name]), "2025 must equal the notebook"
json.dump(by_year, open(OUT / "q3_model.json", "w"), indent=1)
keep = ["session_id", "season", "round", "driver_id", "team", "grid", "position", "win"] + INPUTS[1:]
pd.concat(tested)[keep + ["chance_" + n for n in MODELS]].to_csv(OUT / "q3_races.csv", index=False)
"""

SAVE_SHUFFLED = """
shuffled.set_axis(["won", "log_loss"], axis=1).to_csv(OUT / "q3_shuffled.csv", index=False)      # section 7.2
"""

SAVE_Q3_TEST = """
low_high = uncertainty["95% range"].str.split(" to ", expand=True).astype(float)
uncertainty.assign(difference=uncertainty["log loss difference"], low=low_high[0], high=low_high[1])[
    ["comparison", "difference", "low", "high"]].to_csv(OUT / "q3_test.csv", index=False)
"""

SAVE_Q3_HABITS = """
pd.DataFrame(rows).rename(columns={"races won": "won", "log loss": "log_loss"}).to_csv(OUT / "q3_habits.csv", index=False)      # section 7.4
"""

SAVE_Q4 = """
main[main["measure"] == "lap_time_s"].drop(columns="measure").to_csv(OUT / "q4_effects.csv", index=False)
orders.loc[orders["usable"], ["session_id", "driver_id", "lap_number", "label", "effect_lap_time_s"]].to_csv(
    OUT / "q4_calls.csv", index=False)
"""

SAVE_TESTS = """
tests[["section", "order", "measure", "p", "p_holm", "p_bh"]].to_csv(OUT / "q4_tests.csv", index=False)      # section 4.6
"""

SAVE_WORDS = """
pd.DataFrame(rows).set_axis(["measure", "difference", "low", "high", "clips"], axis=1).to_csv(OUT / "q4_frustrated.csv", index=False)      # section 5.3.1
"""

SAVE_CHECK = """
recovery[recovery["measure"] == "lap_time_s"].drop(columns="measure").to_csv(OUT / "q4_recovery.csv", index=False)
"""

SAVE_PROFILE = """
around = {}
for label in TESTED:
    calls = orders[orders.usable & orders.label.eq(label)]
    around[label] = pd.DataFrame([gap_by_lap[o.session_id, o.driver_id].reindex([o.lap_number + k for k in steps]).to_numpy()
                                  for o in calls.itertuples()], columns=list(steps)).mean()
assert np.allclose(around["push"], profile.mean())
pd.DataFrame(around).rename_axis("lap").to_csv(OUT / "q4_profiles.csv")
"""

SAVE_BATTLE = """
battle_check.rename(columns={"battle minus calm (sd)": "difference"}).drop(columns="column").to_csv(OUT / "q4_battle.csv", index=False)
"""

SAVE_VOICE = """
# per race and never per driver: the stress score is about a person's voice and may not capture stress well
d.groupby(["session_id", "third"], observed=True).y.agg(clips="size", mistakes="sum").reset_index().to_csv(OUT / "q4_voice_races.csv", index=False)
"""

SETUP = f"""
import hashlib
import json
from pathlib import Path
from matplotlib.figure import Figure
OUT = Path({str(OUT)!r})
Figure.savefig = lambda *args, **kwargs: None            # the figures of the report stay as they are
"""


def run_notebook(path, saves):
    """Run a notebook in memory. `saves` maps a line of the notebook to the code to run after its cell.

    The run stops after the last of these cells.
    """
    notebook = nbformat.read(path, as_version=4)
    waiting = dict(saves)
    cells = [nbformat.v4.new_code_cell(SETUP)]
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cells.append(nbformat.v4.new_code_cell(cell.source))
        for line in [line for line in waiting if line in cell.source]:
            cells.append(nbformat.v4.new_code_cell(waiting.pop(line)))
        if not waiting:
            break
    assert not waiting, f"{path.name} no longer contains: {list(waiting)}"
    notebook.cells = cells
    NotebookClient(notebook, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    return path.name


NOTEBOOKS = [
    (Q2_NOTEBOOK, {"result_forest = run_sklearn(make_forest)": SAVE_Q2}),
    (Q4_NOTEBOOK, {"main = pd.DataFrame(rows)": SAVE_Q4, "recovery = pd.DataFrame(rows)": SAVE_CHECK, 'tests["p_holm"]': SAVE_TESTS,
                   "battle_check = pd.DataFrame(rows)": SAVE_BATTLE, "profile = pd.DataFrame([gap_by_lap": SAVE_PROFILE,
                   "agitated = words.str.contains": SAVE_WORDS, 'd["third"] = pd.qcut': SAVE_VOICE}),
    (Q3_NOTEBOOK, {"fitted[name] = win_chance": SAVE_Q3, "shuffled = pd.DataFrame(shuffled": SAVE_SHUFFLED,
                   "uncertainty = pd.DataFrame(rows)": SAVE_Q3_TEST, '"+ the other three habits": [': SAVE_Q3_HABITS}),
    (Q1_NOTEBOOK, {"style[HABITS].isna().mean()": SAVE_MISSING, "stability(race_level_no_car)": SAVE_STABLE}),
    (EDA_NOTEBOOK, {"rho = classified.grid.corr": SAVE_GRID})]


# ---------------------------------------------------------------- tables built here

def corner_traces(args):
    """Median speed every STEP_M metres around each corner, for the drivers compared in one race."""
    session_id, drivers = args
    d = pd.read_parquet(PROCESSED / "corner_telemetry" / f"{session_id}.parquet",
                        columns=["driver_id", "corner", "from_corner_m", "speed_kph", "is_good"])
    d = d[d.is_good & d.driver_id.isin(drivers)]
    d = d.assign(metres=(d.from_corner_m / STEP_M).round().astype(int) * STEP_M)
    g = d.groupby(["driver_id", "corner", "metres"], observed=True).speed_kph.agg(["median", "size"]).reset_index()
    g = g[g["size"] >= MIN_SAMPLES]
    corners = {}
    for (corner, driver), t in g.groupby(["corner", "driver_id"], observed=True):
        corners.setdefault(str(corner), {})[str(driver)] = [t.metres.tolist(), t["median"].round().astype(int).tolist()]
    (TRACES / f"{session_id}.json").write_text(json.dumps(corners, separators=(",", ":")), encoding="utf-8")
    return len(g)


def example_corner():
    """One real lap of each teammate through one corner, with the 4 numbers Q1 measured on it."""
    session_id, corner, drivers = EXAMPLE
    habits = ["brake_start_m", "min_speed_kph", "throttle_on_m", "apex_gear"]
    style = pd.read_parquet(PROCESSED / "style_laps.parquet", filters=[("session_id", "==", session_id)])
    style = style[style.corner.astype(str).eq(corner) & style.driver_id.isin(drivers)].dropna(subset=habits)
    readings = pd.read_parquet(PROCESSED / "corner_telemetry" / f"{session_id}.parquet")
    readings = readings[readings.corner.astype(str).eq(corner)]
    out = {"session_id": session_id, "corner": corner, "drivers": []}
    for driver in drivers:
        laps = style[style.driver_id.eq(driver)]
        far = ((laps[habits[:3]] - laps[habits[:3]].median()) / laps[habits[:3]].std()).abs().sum(axis=1)
        lap = laps.loc[far.idxmin()]                                  # the driver's most typical lap
        t = readings[readings.driver_id.eq(driver) & readings.lap_number.eq(lap.lap_number)].sort_values("lap_time_s")
        car = pd.read_parquet(CLEAN / "telemetry" / session_id[:4] / f"{session_id}.parquet",
                              columns=["driver_number", "lap_number", "lap_time_s", "x", "y"],
                              filters=[("driver_number", "==", int(lap.driver_number)), ("lap_number", "==", int(lap.lap_number))])
        car = car.dropna().sort_values("lap_time_s")
        out["drivers"].append({
            "id": driver, "lap": int(lap.lap_number), "laps": len(laps), **{h: round(float(lap[h]), 1) for h in habits},
            "t": (t.lap_time_s - t.lap_time_s.iloc[0]).round(2).tolist(), "m": t.from_corner_m.round(1).tolist(),
            "speed": t.speed_kph.tolist(), "throttle": t.throttle_pct.tolist(), "brake": t.brake.astype(int).tolist(),
            "x": np.interp(t.lap_time_s, car.lap_time_s, car.x).round().tolist(),
            "y": np.interp(t.lap_time_s, car.lap_time_s, car.y).round().tolist()})
    (OUT / "example_corner.json").write_text(json.dumps(out), encoding="utf-8")


def reference_tables(gaps, shown):
    events = pd.read_parquet(CLEAN / "reference" / "events.parquet")
    races = gaps[["session_id"]].drop_duplicates()
    q2_races = pd.read_csv(PROCESSED / "q2_split.csv")[["session_id"]]
    grid_races = pd.read_csv(OUT / "q3_races.csv")[["session_id"]].drop_duplicates()
    radio_races = pd.concat([pd.read_csv(OUT / f, usecols=["session_id"]) for f in ("q4_calls.csv", "q4_voice_races.csv")])
    races = pd.concat([races, q2_races, grid_races, radio_races]).drop_duplicates()
    races["season"] = races.session_id.str[:4].astype(int)
    races["round"] = races.session_id.str[5:7].astype(int)
    races = races.merge(events[["season", "round", "event_name", "circuit_id", "locality"]],
                        on=["season", "round"], how="left", validate="many_to_one")

    drivers = pd.read_parquet(CLEAN / "reference" / "drivers.parquet")
    results = pd.read_parquet(CLEAN / "results" / "race_results.parquet").sort_values("session_id")
    drivers = drivers.loc[drivers.driver_id.isin(results.driver_id), ["driver_id", "code", "given_name", "family_name"]]
    drivers.to_csv(OUT / "drivers.csv", index=False)

    # some drivers change number, for example the champion may race with number 1
    results["season"] = results.session_id.str[:4].astype(int)
    numbers = results.groupby(["driver_id", "season"]).driver_number.last().rename("number").astype(int)
    numbers.to_csv(OUT / "numbers.csv")

    # each team's colour in the last season it used that name
    colours = pd.read_parquet(CLEAN / "reference" / "session_drivers.parquet").sort_values("session_id")
    colours = colours.dropna(subset=["team_colour"]).groupby("team_name").team_colour.last()
    colours[colours.index.isin(gaps.team_name)].rename("colour").to_csv(OUT / "teams.csv")

    # a map for every Q1 race, starting from the published outline of each circuit (latest season, first race)
    outline = pd.read_parquet(CLEAN / "track" / "outlines.parquet").merge(
        events[["season", "round", "circuit_id"]], on=["season", "round"])
    outline = outline[outline.season.eq(outline.groupby("circuit_id").season.transform("max"))]
    outline = outline[outline["round"].eq(outline.groupby("circuit_id")["round"].transform("min")) & outline.point.mod(4).eq(0)]
    published = {c: t.sort_values("point")[["x", "y"]].to_numpy(float) for c, t in outline.groupby("circuit_id")}
    outlines, corners, shapes = track_maps(races[races.session_id.isin(shown)], published)
    outlines[["shape", "circuit_id", "x", "y"]].round(1).to_csv(OUT / "outlines.csv", index=False)
    corners[["session_id", "circuit_id", "corner", "x", "y"]].round(1).sort_values("session_id", kind="stable").to_csv(
        OUT / "corners.csv", index=False)
    races.assign(shape=races.session_id.map(shapes)).sort_values("session_id").to_csv(OUT / "races.csv", index=False)

    # how far each track is turned when it is drawn
    layouts = pd.read_parquet(CLEAN / "track" / "layouts.parquet").merge(events[["season", "round", "circuit_id"]], on=["season", "round"])
    angle = layouts.groupby("circuit_id").rotation_deg.median()
    for circuit, line in outlines.groupby("circuit_id"):
        if circuit not in angle.index:
            angle[circuit] = widest(line[["x", "y"]].to_numpy())
    angle.to_csv(OUT / "rotation.csv")


def cnn_example():
    """What the trained CNN reads, finds and answers for the lap in q2_example.json."""
    folder, file = PROCESSED / "q2_cnn", OUT / "q2_example.json"
    lap = json.loads(file.read_text(encoding="utf-8"))
    q2_cnn.check_weights(NETWORK)

    session_id, wanted = lap["session_id"], [("driver_id", "==", lap["driver_id"]), ("lap_number", "==", lap["lap_number"])]
    timed = pd.read_parquet(CLEAN / "timing" / "laps.parquet", columns=["driver_number", "lap_time_s"], filters=[("session_id", "==", session_id), *wanted]).iloc[0]
    readings = pd.read_parquet(CLEAN / "telemetry" / session_id[:4] / f"{session_id}.parquet", columns=["driver_number", "lap_number", "lap_time_s", *q2_cnn.CHANNELS],
                               filters=[("driver_number", "==", int(timed.driver_number)), wanted[1]])
    trace = q2_cnn.resample_lap(readings[["lap_time_s", *q2_cnn.CHANNELS]].to_numpy(dtype=np.float32, na_value=np.nan), float(timed.lap_time_s))[None]

    saved = np.load(NETWORK / "observed.npz", allow_pickle=False)
    names = saved["drivers"].tolist()
    model = q2_cnn.build_model(len(names))
    model.load_state_dict({name.removeprefix("model."): torch.from_numpy(saved[name]) for name in saved.files if name.startswith("model.")})
    model.eval()
    with torch.inference_mode():
        patterns = model[:9](torch.from_numpy((trace - saved["mean"]) / saved["scale"]))[0].numpy()     # after the 3 convolution layers: filters x parts of the lap
    scores, _ = q2_cnn.predict_with_weights(trace, [0], NETWORK / "observed.npz", threads=1)
    drivers = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))[lap["layout"]]
    score = scores[0][[names.index(d) for d in drivers]]
    share = pd.Series(np.exp(score - score.max()), index=drivers)
    share = (share / share.sum()).sort_values(ascending=False)
    assert share.index[0] == lap["driver_id"], "the notebook's CNN names this lap correctly"

    lap["cnn"] = {"seconds": round(float(timed.lap_time_s), 3),
                  "signals": trace[0].round().astype(int).tolist(), "patterns": patterns.round(1).tolist(), "share": [[d, round(float(v), 4)] for d, v in share.items()]}
    file.write_text(json.dumps(lap, separators=(",", ":")), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TRACES.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(PROCESSED / "q1_pair_results.csv")
    gaps = pd.read_csv(PROCESSED / "q1_gap_by_race.csv")
    pairs.to_csv(OUT / "q1_pairs.csv", index=False)
    gaps.to_csv(OUT / "q1_gaps.csv", index=False)

    # only the pairs with a result in Q1 can be opened on the Teammates page
    shown = gaps.merge(pairs[["era", "driver_a", "driver_b"]].drop_duplicates(), on=["era", "driver_a", "driver_b"])
    jobs = [(s, sorted(set(g.driver_a) | set(g.driver_b))) for s, g in shown.groupby("session_id")]

    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = [pool.submit(run_notebook, *notebook) for notebook in NOTEBOOKS]
        points = list(pool.map(corner_traces, jobs))
        print("corner traces:", sum(points), "points,", len(points), "races", flush=True)
        for run in runs:
            print("done:", run.result(), flush=True)

    reference_tables(gaps, sorted(shown.session_id.unique()))
    cnn_example()
    example_corner()
    pd.read_csv(PROCESSED / "q2_cnn_new_team.csv").iloc[:, :3].to_csv(OUT / "q2_teams.csv", index=False)
    roles = pd.read_parquet(PROCESSED / "q4_voice.parquet", columns=["role"]).role.fillna("unclear")
    roles.value_counts().rename("pieces").to_csv(OUT / "q4_voice_roles.csv")
    size = sum(f.stat().st_size for f in OUT.iterdir()) / 1e6
    print(f"dashboard/data: {size:.1f} MB")


if __name__ == "__main__":
    main()
