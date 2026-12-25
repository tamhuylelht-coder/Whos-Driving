"""Everything the dashboard shows, read from dashboard/data. No number is typed by hand here."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DASHBOARD = Path(__file__).resolve().parents[1]
DATA, STATIC = DASHBOARD / "data", DASHBOARD / "static"
BACKGROUND = "#181b20"

HABITS = {      # column -> title, words for a lower and a higher value, sentence, decimals
    "brake_start_m_rel": ("Braking", "earlier", "later", "brakes {} m {} than", 1),
    "min_speed_kph_rel": ("Corner speed", "slower", "faster", "is {} km/h {} in corners than", 1),
    "throttle_on_m_rel": ("Throttle", "earlier", "later", "is back on full throttle {} m {} than", 1),
    "apex_gear_rel": ("Gear", "lower", "higher", "takes corners {} gears {} than", 2)}
CALLS = {"push": "Push", "attack": "Attack", "save_tyres": "Save tyres", "save_car": "Save the car",
         "keep_pushing": "Keep pushing"}
TEAM_OF = {"red_bull": "Red Bull Racing", "mclaren": "McLaren", "ferrari": "Ferrari", "mercedes": "Mercedes",
           "aston_martin": "Aston Martin", "alpine": "Alpine", "haas": "Haas F1 Team", "rb": "Racing Bulls",
           "sauber": "Kick Sauber", "williams": "Williams"}


def table(name):
    return pd.read_csv(DATA / name)


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- colours

def brightness(colour):
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b=BACKGROUND):
    high, low = sorted((brightness(a), brightness(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def readable(colour):
    """The team's colour, lightened until text in it can be read on the dark background."""
    rgb = [int(colour[i:i + 2], 16) for i in (0, 2, 4)]
    while contrast("#" + "".join(f"{round(v):02x}" for v in rgb)) < 5:
        rgb = [v + (255 - v) * 0.08 for v in rgb]
    return "#" + "".join(f"{round(v):02x}" for v in rgb)


# ---------------------------------------------------------------- the parts of the page

def drivers():
    numbers = table("numbers.csv")
    return {d.driver_id: {"name": d.family_name, "full": f"{d.given_name} {d.family_name}", "code": d.code,
                          "photo": (STATIC / "drivers" / f"{d.driver_id}.jpg").exists(),
                          "number": {int(n.season): int(n.number) for n in numbers[numbers.driver_id.eq(d.driver_id)].itertuples()}}
            for d in table("drivers.csv").itertuples()}


def races():
    """A track has the name of its usual race, so a renamed race stays with the others."""
    out, held = {}, table("races.csv")
    usual = held.groupby("circuit_id").event_name.agg(lambda names: names.mode()[0])
    for r in held.itertuples():
        short = usual[r.circuit_id].replace(" Grand Prix", "")
        out[r.session_id] = {"season": r.season, "event": r.event_name, "shape": r.shape if isinstance(r.shape, str) else None,
                             "track": r.locality if short == r.locality else f"{r.locality} ({short})"}
    return out


def maps():
    """Track outlines and corner positions, turned the way each track is usually drawn, with y pointing down."""
    corners, outlines, angle = table("corners.csv"), table("outlines.csv"), np.deg2rad(table("rotation.csv").set_index("circuit_id").rotation_deg)

    def turn(t):
        a = t.circuit_id.map(angle).fillna(0)
        return t.assign(px=(t.x * np.cos(a) - t.y * np.sin(a)).round(), py=(-(t.x * np.sin(a) + t.y * np.cos(a))).round())

    return ({c: [t.px.tolist(), t.py.tolist()] for c, t in turn(outlines).groupby("shape")},
            {s: [[str(r.corner), r.px, r.py] for r in t.itertuples()] for s, t in turn(corners).groupby("session_id")})


def teammates():
    pairs, gaps, out = table("q1_pairs.csv"), table("q1_gaps.csv"), []
    for (era, a, b), rows in pairs.groupby(["era", "driver_a", "driver_b"]):
        rows, mine = rows.set_index("habit"), gaps[gaps.era.eq(era) & gaps.driver_a.eq(a) & gaps.driver_b.eq(b)].sort_values("session_id")
        out.append({"era": era, "a": a, "b": b, "team": mine.team_name.iloc[-1],
                    "habits": [{"mean": r.mean_gap, "low": r.ci_low, "high": r.ci_high, "clear": bool(r.consistent)}
                               for r in (rows.loc[h] for h in HABITS)],
                    "races": [[r.session_id, *(None if pd.isna(getattr(r, h)) else round(getattr(r, h), 3) for h in HABITS)]
                              for r in mine.itertuples()]})
    out.sort(key=lambda p: (-len(p["races"]), p["a"]))
    halves, missing = table("q1_stable.csv"), table("q1_missing.csv").set_index("habit").missing
    agree = {key: float(t.odd.corr(t.even)) for key, t in halves.groupby(["car", "habit"])}
    stable = [{"with_car": agree["in", h], "without_car": agree["out", h],
               "drivers": halves.loc[halves.car.eq("out") & halves.habit.eq(h), ["driver_id", "odd", "even"]].values.tolist()} for h in HABITS]
    return {"habits": [list(h) for h in HABITS.values()], "pairs": out, "stable": stable, "missing": [missing[h.removesuffix("_rel")] for h in HABITS]}


def named_laps():
    """How many laps of each driver got which name, per race and model. The last value says if the driver was new in the team."""
    named, teams = table("q2_named.csv"), table("q2_teams.csv")
    team = table("q3_races.csv")[["session_id", "driver_id", "team"]].merge(teams, left_on=["driver_id", "team"], right_on=["driver", "team_2025"])
    named = named.merge(team[["session_id", "driver_id", "group"]], on=["session_id", "driver_id"], how="left", validate="many_to_one")
    assert named.group.notna().all()
    named["new"] = named.group.eq("new team").astype(int)
    return {method: rows[["session_id", "driver_id", "pred", "laps", "new"]].values.tolist() for method, rows in named.groupby("method")}


def identification():
    """The results of Q2, and one lap that shows how the models work."""
    q2, methods = read_json("q2.json"), table("q2_methods.csv").set_index("method")
    score = lambda label, method, ours=True: [label, methods.accuracy[method], ours, methods.top3[method]]
    return {"chance": methods.accuracy["Random guess"], "candidates": round(q2["candidates"]), "test_laps": q2["test_laps"], "clean_laps": q2["clean_laps"], "names": q2["names"],
            "named": named_laps(), "example": read_json("q2_example.json"),
            "methods": [score("CNN", "1D CNN"), *(score(name, name) for name in ("Logistic regression", "Random forest", "Closest profile", "XGBoost")),
                        score("CNN, mixed names", "1D CNN (shuffled)", False), score("Guessing", "Random guess", False)]}


def one_season():
    """Phuong's experiment: a CNN per season, tested on its last 8 rounds (build_seasons.py). Laps by drivers the model never saw are only counted."""
    races, named, same, saved, features = (table(f"split_{name}.csv") for name in ("races", "named", "same", "saved", "features"))
    new = {(session, driver): fresh for session, driver, _, _, fresh in named_laps()["cnn"]}
    known, unknown = named[named.known.eq(1)], named[named.known.eq(0) & named.model.eq("cnn")]
    return {"races": {k: t[["session_id", "set", "event_name"]].values.tolist() for k, t in races.groupby("model")},
            "named": {k: t[["session_id", "driver_id", "laps", "right", "mates", "mates_right", "names"]].values.tolist() for k, t in known.groupby("model")},
            "same": [[r.session_id, r.driver_id, r.laps, r.seasons, r.season, new[r.session_id, r.driver_id]] for r in same.itertuples()],
            "unknown": {s: int(n) for s, n in unknown.groupby(unknown.session_id.str[:4]).laps.sum().items()},
            "features": features[["session_id", "feature", "drop"]].values.tolist(), "pedals": table("split_pedals.csv").set_index("model").hit.to_dict(),
            "saved": saved.set_index("model").to_dict("index")}


MODELS = ["Grid only", "Grid + team pace", "Grid + team pace + style"]


OLD_NAMES = {(2022, "sauber"): "Alfa Romeo", (2023, "sauber"): "Alfa Romeo", (2022, "rb"): "AlphaTauri", (2023, "rb"): "AlphaTauri", (2024, "rb"): "RB"}


def race_picks():
    """For each method, the place it gave to the winner of each race. 1 means that it named the winner."""
    rows = table("q3_races.csv")
    scores = {"Pole": -rows.grid, "Without style": rows[f"chance_{MODELS[1]}"], "With style": rows[f"chance_{MODELS[2]}"]}
    places = {name: score.groupby(rows.session_id).rank(ascending=False, method="first").astype(int) for name, score in scores.items()}
    return {name: place[rows.win.eq(1)].set_axis(rows.session_id[rows.win.eq(1)]) for name, place in places.items()}


def prediction():
    """The tested result is 2025, as in the notebook. Every other year uses a model trained on the years before it."""
    rows, models, picks = table("q3_races.csv"), read_json("q3_model.json"), race_picks()
    alone = table("q3_habits.csv").set_index("inputs")
    habits = alone.won
    colours, inputs = table("teams.csv").set_index("team_name").colour, models["2025"]["models"][MODELS[2]]["inputs"]
    return {"models": models, "names": MODELS, "inputs": inputs,
            "test": table("q3_test.csv").set_index("comparison").to_dict("index")[f"{MODELS[2]} vs {MODELS[1]}"],
            "alone": {"speed": int(habits["+ minimum speed only"]), "others": int(habits["+ the other three habits"])},
            "picks": {k: v.eq(1).astype(int).to_dict() for k, v in picks.items()}, "top3": {k: v.le(3).astype(int).to_dict() for k, v in picks.items()},
            "error": {"without": alone.log_loss["Grid + team pace"], "real": alone.log_loss["+ all four habits"], "mixed": table("q3_shuffled.csv").log_loss.tolist()},
            "finish": {**read_json("q3_grid.json"), "places": table("q3_grid.csv").values.tolist()},
            "teams": {s: {k: readable(colours[OLD_NAMES.get((s, k), v)]) for k, v in TEAM_OF.items()} for s in sorted(rows.season.unique().tolist())},
            "races": {s: r[["driver_id", "team", "win", *inputs]].to_dict("records") for s, r in rows.groupby("session_id")}}


def radio():
    effects, recovery = table("q4_effects.csv").set_index("order"), table("q4_recovery.csv").set_index("order")
    calls, profiles, tests = table("q4_calls.csv"), table("q4_profiles.csv"), table("q4_tests.csv")
    return {"tests": len(tests), "survive": tests.loc[tests.p_holm.lt(.05), ["order", "measure", "p_holm"]].values.tolist(), "laps": profiles.lap.tolist(),
            "calls": [{"id": k, "name": name, "tested": effects.loc[k, ["effect", "low", "high"]].tolist(),
                       "recovery": recovery.loc[k, ["effect", "low", "high"]].tolist(),
                       "profile": profiles[k].round(3).tolist(),
                       "each": [[r.effect_lap_time_s, r.driver_id, r.session_id, r.lap_number]
                                for r in calls[calls.label.eq(k)].itertuples()]} for k, name in CALLS.items()]}


def voice():
    """Mistakes are counted per race, never per driver: the stress score may not capture stress well."""
    roles, battle = table("q4_voice_roles.csv").set_index("role").pieces, table("q4_battle.csv")
    return {"roles": {k: int(roles[k]) for k in ("engineer", "driver", "unsure")}, "battle": battle.to_dict("records"), "words": table("q4_frustrated.csv").to_dict("records"),
            "each": table("q4_voice_races.csv")[["session_id", "third", "clips", "mistakes"]].values.tolist()}


def credits():
    return table("photo_credits.csv").merge(table("drivers.csv"), on="driver_id").assign(
        name=lambda d: d.given_name + " " + d.family_name)[["name", "photographer", "licence", "licence_url", "source"]].to_dict("records")


def build():
    outlines, corners = maps()
    return {"drivers": drivers(), "races": races(), "outlines": outlines, "corners": corners,
            "teams": {t.team_name: {"colour": readable(t.colour)} for t in table("teams.csv").itertuples()},
            "example": read_json("example_corner.json"), "q1": teammates(), "q2": identification(), "split": one_season(), "q3": prediction(),
            "q4": radio(), "voice": voice(), "credits": credits()}
