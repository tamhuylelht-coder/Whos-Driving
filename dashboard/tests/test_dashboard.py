"""Checks that the dashboard shows the same numbers as the notebooks.

Run from the project root: dashboard/.venv/Scripts/python -m pytest dashboard
The calculations made in the browser are checked with Node. Without Node, those tests are skipped.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1]
PROCESSED = DASHBOARD.parent / "data" / "processed"
sys.path.insert(0, str(DASHBOARD))
from backend import results  # noqa: E402


@pytest.fixture(scope="module")
def page():
    return results.build()


def in_browser_code(expression, value):
    """Runs one expression with the functions of frontend/shared/model.js. `input` is the value given here."""
    node = shutil.which("node") or shutil.which("node", path=r"C:\Program Files\nodejs")
    if not node:
        pytest.skip("Node is not installed")
    code = (DASHBOARD / "frontend" / "shared" / "model.js").read_text(encoding="utf-8")
    code += f"\nconst input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\nconsole.log(JSON.stringify({expression}));"
    done = subprocess.run([node, "-"], input=code.replace("require('fs').readFileSync(0, 'utf8')", json.dumps(json.dumps(value))),
                          capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


# ---------------------------------------------------------------- findings

def test_q1_table_is_the_notebooks(page):
    assert sum(h["clear"] for pair in page["q1"]["pairs"] for h in pair["habits"]) == 75 and 4 * len(page["q1"]["pairs"]) == 168
    source = PROCESSED / "q1_pair_results.csv"
    if source.exists():                              # not there on the server
        pd.testing.assert_frame_equal(results.table("q1_pairs.csv"), pd.read_csv(source))


def test_q3_picks(page):
    picks = page["q3"]["picks"]
    assert {name: sum(hit for race, hit in won.items() if race.startswith("2025")) for name, won in picks.items()} == {
        "Pole": 16, "Without style": 12, "With style": 14}
    assert {race[:4] for race in picks["Pole"]} == set(page["q3"]["models"]) == {"2022", "2023", "2024", "2025"}


def test_q1_style_comes_back(page):
    """Sections 7.2 and 7.3 of the Q1 notebook."""
    stable = page["q1"]["stable"]
    assert [round(s["with_car"], 2) for s in stable] == [.89, .94, .98, .97] and [round(s["without_car"], 2) for s in stable] == [.51, .78, .94, .93]
    assert {len(s["drivers"]) for s in stable} == {33} and {d[0] for s in stable for d in s["drivers"]} <= set(page["drivers"])
    assert [round(v, 3) for v in page["q1"]["missing"][::2]] == [.585, .592]


def test_q2_first_three_names(page):
    """On the 13,755 laps that every method can score. Section 5 of the notebook uses 13,785, so 2 methods differ from it by 0.1."""
    assert {name: round(100 * three, 1) for name, _, _, three in page["q2"]["methods"]} == {
        "CNN": 81.6, "Logistic regression": 57.9, "Random forest": 56.4, "Closest profile": 50.0, "XGBoost": 52.9, "CNN, mixed names": 14.8, "Guessing": 12.6}


def test_q3_checks(page):
    """The winner in the first 3 (section 6.1), the mixed-up styles (7.2) and the grid (notebook 01, section 9)."""
    q3 = page["q3"]
    assert {name: sum(hit for race, hit in won.items() if race.startswith("2025")) for name, won in q3["top3"].items()} == {"Pole": 23, "Without style": 20, "With style": 23}
    assert all(q3["top3"][name][race] >= hit for name, won in q3["picks"].items() for race, hit in won.items())
    mixed = q3["error"]["mixed"]
    assert (len(mixed), round(min(mixed), 3), round(sum(mixed) / 20, 3), q3["error"]["real"], q3["error"]["without"]) == (20, 1.292, 1.351, 1.201, 1.34)
    assert [p[0] for p in q3["finish"]["places"]] == sorted(p[0] for p in q3["finish"]["places"]) and q3["finish"]["places"][0][1] == 1 and .5 < q3["finish"]["pole_win"] < .6


def test_q4_checks(page):
    """Only the lap time after push survives the correction for 30 tests (4.6), and only the pitch rises with frustrated words (5.3.1)."""
    [(call, measure, p)] = page["q4"]["survive"]
    assert (page["q4"]["tests"], call, measure, round(p, 3)) == (30, "push", "lap_time_s", .006)
    assert [m["measure"] for m in page["voice"]["words"] if m["low"] > 0] == ["pitch"] and {m["clips"] for m in page["voice"]["words"]} == {142}


def test_q4_calls(page):
    calls = {c["id"]: c["tested"] for c in page["q4"]["calls"]}
    assert [round(v, 3) for v in calls.pop("push")] == [-.139, -.229, -.055]
    assert all(low < 0 < high for _, low, high in calls.values())
    push = results.table("q4_recovery.csv").set_index("order").loc["push"]
    assert push.low < 0 < push.high                  # the page says: not clear once the slow laps before are allowed for


def test_voice_groups(page):
    """Mistakes are counted for everyone together, never per driver."""
    each = page["voice"]["each"]
    total = {third: [sum(r[k] for r in each if r[1] == third) for k in (2, 3)] for third in ("calm", "normal", "stressed")}
    assert total == {"calm": [850, 37], "normal": [849, 45], "stressed": [850, 45]}
    assert all(len(r) == 4 for r in each)
    assert all(m["low"] < 0 < m["high"] for m in page["voice"]["battle"])


def test_q2_scores(page):
    scores = {name: round(100 * share, 1) for name, share, *_ in page["q2"]["methods"]}
    assert scores == {"CNN": 59.0, "Logistic regression": 33.3, "Random forest": 33.0, "Closest profile": 28.7, "XGBoost": 28.3, "CNN, mixed names": 4.3, "Guessing": 4.2}


# ---------------------------------------------------------------- the same statistics, recalculated for any selection

def test_teammate_gaps_equal_the_notebook(page):
    """All races of a pair, measured in the browser, give the mean, interval and verdict of the Q1 notebook."""
    pairs = page["q1"]["pairs"]
    ours = in_browser_code("input.map(p => p.habits.map((_, h) => gapOver(p.races.map(r => r[h + 1]).filter(v => v != null))))", pairs)
    for pair, gaps in zip(pairs, ours):
        for tested, gap in zip(pair["habits"], gaps):
            assert [gap[k] for k in ("mean", "low", "high")] == pytest.approx([tested[k] for k in ("mean", "low", "high")], abs=2e-3)
            assert gap["clear"] == tested["clear"]
    assert sum(g["clear"] for gaps in ours for g in gaps) == 75


def test_no_interval_below_five_races():
    few = in_browser_code("[gapOver(input), raceInterval(input.map(v => [v, 1]))]", [1, 2, 3, 4])
    assert few == [{"n": 4, "mean": 2.5}, None]


def test_an_interval_over_races_rarely_gives_a_false_alarm():
    """With no real effect about 5% of the intervals may leave out 0, also with few races and unequal numbers of calls."""
    random = np.random.default_rng(42)
    for races in (5, 8, 20):
        trials = [[[float(v.sum()), len(v)] for v in (random.normal(random.normal(0, .2), .6, random.choice([1, 1, 2, 3, 5])) for _ in range(races))] for _ in range(1500)]
        wrong = in_browser_code("input.map(raceInterval).filter(([low, high]) => low > 0 || high < 0).length", trials) / len(trials)
        assert .02 < wrong < .09, races


def test_calm_and_stressed_messages_are_compared_directly(page):
    """Two intervals can overlap although the difference is clear, so the page tests the difference itself."""
    by = {}
    for session, third, clips, mistakes in page["voice"]["each"]:
        if third != "normal":
            by.setdefault(session, [0, 0, 0, 0])[slice(0, 2) if third == "calm" else slice(2, 4)] = [mistakes, clips]
    draws = np.array(list(by.values()))[np.random.default_rng(42).integers(0, len(by), (4000, len(by)))].sum(axis=1)
    drawn = np.quantile(draws[:, 2] / draws[:, 3] - draws[:, 0] / draws[:, 1], [.025, .975])      # another way to the same interval
    gap, *interval = in_browser_code("shareGap(input)", list(by.values()))
    assert gap == pytest.approx(45 / 850 - 37 / 850) and interval == pytest.approx(drawn, abs=.003) and interval[0] < 0 < interval[1]
    assert in_browser_code("shareGap(input)", [[k % 2, 20, 4 + k % 3, 20] for k in range(10)])[1] > 0        # clearly more
    assert in_browser_code("shareGap(input)", [[0, 20, 0, 20]] * 9) is None                                  # no mistakes: nothing to compare


def test_guessing_depends_on_the_track(page):
    names, laps = page["q2"]["names"], page["q2"]["named"]["cnn"]
    assert set(names) == {r[0] for r in laps} and min(names.values()) == 17
    assert sum(r[3] / names[r[0]] for r in laps) / page["q2"]["test_laps"] == pytest.approx(page["q2"]["chance"], abs=1e-6)


def test_the_limits_of_q3_and_q4_are_on_the_page(page):
    """What helps in Q3 looks like corner speed (section 7.4), and the gain after push is not clear once slow laps before it are allowed for."""
    assert page["q3"]["alone"] == {"speed": 14, "others": 9}
    effect, low, high = page["q4"]["calls"][0]["recovery"]
    assert page["q4"]["calls"][0]["id"] == "push" and round(effect, 3) == -.093 and low < 0 < high


def test_named_laps_give_the_scores_of_the_notebook(page):
    share = lambda rows: round(100 * sum(r[3] for r in rows if r[1] == r[2]) / sum(r[3] for r in rows), 1)
    cnn, profile = page["q2"]["named"]["cnn"], page["q2"]["named"]["profile"]
    assert sum(r[3] for r in cnn) == sum(r[3] for r in profile) == page["q2"]["test_laps"] == 13755
    assert (share(cnn), share(profile)) == (59.0, 28.7) and {r[0][:4] for r in cnn + profile} == {"2025"}
    assert [share([r for r in cnn if r[4] == new]) for new in (0, 1)] == [75.9, 27.5]     # knew the team, new in the team


def test_style_and_the_winner(page):
    """The browser's change of the log loss is that of the Q3 notebook. Its t-interval, used for other years, is close to the notebook's and gives the same verdict."""
    ours = in_browser_code("""(() => {
      const gaps = Object.entries(input.races).filter(([s]) => s.startsWith("2025")).map(([s, rows]) => {
        const now = input.models[2025], won = rows.findIndex(r => r.win);
        const [without, style] = input.names.slice(1).map(name => -Math.log(winChances(rows, now.models[name], now)[won]));
        return style - without;
      });
      return [gaps.length, meanOf(gaps), ...raceInterval(gaps.map(g => [g, 1]))];
    })()""", page["q3"])
    assert ours[0] == 24 and ours[1] == pytest.approx(page["q3"]["test"]["difference"], abs=1e-3)
    assert ours[2:] == pytest.approx([page["q3"]["test"]["low"], page["q3"]["test"]["high"]], abs=.03) and ours[2] < 0 < ours[3]


def test_radio_calls(page):
    """The intervals recalculated from single calls are close to the ones the Q4 notebook reports."""
    ours = in_browser_code("input.map(c => [meanOf(c.each.map(e => e[0])), ...raceInterval(perRace(c.each.map(e => [e[2], e[0]])))])", page["q4"]["calls"])
    for call, now in zip(page["q4"]["calls"], ours):
        assert now[0] == pytest.approx(call["tested"][0], abs=1e-3) and now[1:] == pytest.approx(call["tested"][1:], abs=.012)
    assert [len(c["each"]) for c in page["q4"]["calls"]] == [152, 139, 102, 58, 74]


def test_one_season_is_the_saved_experiment(page):
    """Every model has the scores that notebook 03b reports."""
    split = page["split"]
    for model in ("cnn", "logistic", "xgboost", "forest"):
        laps = pd.DataFrame(split["named"][model], columns=["race", "driver", "laps", "right", "mates", "mates_right", "names"])
        by_race = laps.groupby("race")[["laps", "right", "mates", "mates_right"]].sum()
        assert laps.laps.sum() == 19819 and len(by_race) == 23
        assert (by_race.right / by_race.laps).mean() == pytest.approx(split["saved"][model]["accuracy"], abs=1e-6)
        assert (by_race.mates_right / by_race.mates).mean() == pytest.approx(split["saved"][model]["team_accuracy"], abs=1e-6)
        assert laps.right.le(laps.laps).all() and laps.mates_right.le(laps.mates).all()


def test_what_gives_a_driver_away(page):
    """The largest falls that notebook 03b names, a plain name for every number, and the check with the pedals only."""
    split = page["split"]
    drops = pd.DataFrame(split["features"], columns=["race", "feature", "drop"])
    top = drops.groupby("feature")["drop"].mean().sort_values(ascending=False)
    assert drops.race.nunique() == 23 and top.index[:2].tolist() == ["pedal_overlap", "coast"] and [round(100 * v, 1) for v in top[:2]] == [8.1, 6.1]
    view = (DASHBOARD / "frontend" / "views" / "season.js").read_text(encoding="utf-8")
    assert len(top) == 19 and all(f"{name}: [" in view for name in top.index)
    assert split["pedals"]["All features"] == pytest.approx(split["saved"]["logistic"]["accuracy"], abs=1e-6) and split["pedals"]["Pedals only"] < .26


def test_no_model_learns_from_a_race_it_is_tested_on(page):
    for model, races in page["split"]["races"].items():
        learned, tested = [[r[0] for r in races if r[1] == part] for part in ("train", "test")]
        assert max(learned) < min(tested)
        if model != "notebook":
            assert {r[0] for r in page["split"]["named"]["cnn"] if r[0].startswith(model)} == set(tested) <= set(page["races"])


def test_the_same_laps_for_both_models(page):
    """The gain of the drivers in a new team and of the others, with the interval of the browser and a second calculation here."""
    q2 = pd.DataFrame(page["q2"]["named"]["cnn"], columns=["race", "driver", "named", "laps", "new"])
    same = pd.DataFrame(page["split"]["same"], columns=["race", "driver", "laps", "seasons", "season", "new"])
    held = same.merge(q2.assign(right=q2.laps.where(q2.driver.eq(q2.named), 0)).groupby(["race", "driver"])[["laps", "right"]].sum(), on=["race", "driver"], suffixes=("", "_q2"))
    assert len(held) == len(same) and same.laps.sum() == 5753
    assert (held.laps <= held.laps_q2).all() and (held.seasons <= held.right).all()
    for new, wanted in [(1, .529), (0, .088)]:
        races = same[same.new.eq(new)].groupby("race")[["laps", "seasons", "season"]].sum()
        gain, n = races.season - races.seasons, len(races)
        mean = gain.sum() / races.laps.sum()
        half = 2.3646 * np.sqrt(n / (n - 1) * ((gain - mean * races.laps) ** 2).sum()) / races.laps.sum()
        assert mean == pytest.approx(wanted, abs=1e-3)
        assert in_browser_code("raceInterval(input)", list(zip(gain.tolist(), races.laps.tolist()))) == pytest.approx([mean - half, mean + half], abs=1e-3)


def test_every_race_can_be_filtered(page):
    used = {r[0] for p in page["q1"]["pairs"] for r in p["races"]} | {r[0] for r in page["q2"]["named"]["cnn"]} | set(page["q3"]["races"])
    used |= {c[2] for call in page["q4"]["calls"] for c in call["each"]}
    assert not used - set(page["races"])
    assert not {c[1] for call in page["q4"]["calls"] for c in call["each"]} - set(page["drivers"])


def test_a_track_has_one_name(page):
    """A renamed race (Barcelona 2026) or a second race in a year (Spielberg 2021) stays with its track."""
    held = results.table("races.csv")
    names = held.assign(track=held.session_id.map(lambda s: page["races"][s]["track"])).groupby("circuit_id").track
    assert (names.nunique() == 1).all() and names.first().is_unique


# ---------------------------------------------------------------- what the visitor can change

def test_win_chances_match_the_notebook(page):
    q3, saved = page["q3"], results.table("q3_races.csv")
    races = list(q3["races"].values())
    chances = in_browser_code("input.races.map((r, i) => input.names.map(n => { const m = input.models[input.years[i]]; return winChances(r, m.models[n], m); }))",
                              {"races": races, "years": [s[:4] for s in q3["races"]], "names": q3["names"], "models": q3["models"]})
    for session, rows, by_model in zip(q3["races"], races, chances):
        real = saved[saved.session_id == session].set_index("driver_id")
        for name, values in zip(q3["names"], by_model):
            assert values == pytest.approx(real.loc[[r["driver_id"] for r in rows], f"chance_{name}"].tolist(), abs=1e-3)


def test_every_q3_race_has_a_name_and_drivers(page):
    for session, rows in page["q3"]["races"].items():
        assert session in page["races"] and all(r["driver_id"] in page["drivers"] and r["team"] in page["q3"]["teams"][int(session[:4])] for r in rows)


def test_moving_a_car_keeps_a_full_grid(page):
    q3 = page["q3"]
    rows = next(iter(q3["races"].values()))
    result = in_browser_code("""[1, 7, 20].map(place => {
        const grid = moveDriver(input.rows, input.rows[4].driver_id, place);
        return [grid.find(r => r.driver_id === input.rows[4].driver_id).grid, grid.map(r => r.grid).sort((a, b) => a - b), winChances(grid, input.model.models[input.name], input.model).reduce((a, b) => a + b)];
    })""", {"rows": rows, "model": q3["models"]["2022"], "name": q3["names"][-1]})
    for place, (moved, grid, total) in zip((1, 7, 20), result):
        assert moved == place and grid == list(range(1, 21)) and total == pytest.approx(1)


def test_a_grid_with_empty_places_keeps_them(page):
    """In 2 races of 2022 some places are empty or shared. A car that moves away and back must leave every chance as it was."""
    gaps = [rows for rows in page["q3"]["races"].values() if sorted(r["grid"] for r in rows) != list(range(1, len(rows) + 1))]
    assert len(gaps) == 2
    for rows in gaps:
        there, back = in_browser_code("""(() => {
            const id = input.find(r => r.grid === 1).driver_id, at = grid => Object.fromEntries(grid.map(r => [r.driver_id, r.grid])), away = moveDriver(input, id, 5);
            return [away.map(r => r.grid).sort((a, b) => a - b), at(moveDriver(away, id, 1))];
        })()""", rows)
        assert there == sorted(r["grid"] for r in rows) and back == {r["driver_id"]: r["grid"] for r in rows}


def test_the_example_lap_shows_every_method(page):
    """The pictures of the method use one lap that all models name correctly, with the distance of section 3.2 of the Q2 notebook."""
    lap, close = page["q2"]["example"], lambda ranked: [v for _, v in ranked]
    cnn, driver = lap["cnn"], lap["driver_id"]
    assert lap["session_id"] in page["races"] and lap["distance"][0][0] == cnn["share"][0][0] == driver
    assert close(lap["distance"]) == sorted(close(lap["distance"])) and close(cnn["share"]) == sorted(close(cnn["share"]), reverse=True)
    assert sum(close(cnn["share"])) == pytest.approx(1, abs=2e-3) and {d for d, _ in lap["distance"] + cnn["share"]} <= set(page["drivers"])
    assert np.array(cnn["signals"]).shape == (5, 256) and np.array(cnn["patterns"]).shape == (64, 32)
    own, usual, spread = (np.array(lap[k], dtype=float) for k in ("lap", "profile", "spread"))
    with np.errstate(invalid="ignore", divide="ignore"):
        assert np.nanmean(((own - usual) / spread) ** 2) == pytest.approx(lap["distance"][0][1], abs=5e-3)


def test_the_example_lap_inside_the_other_models(page):
    lap = page["q2"]["example"]
    for model in ("logistic", "forest", "xgboost"):
        shares = [v for _, v in lap[model]["share"]]
        assert lap[model]["share"][0][0] == lap["driver_id"] and shares == sorted(shares, reverse=True) and sum(shares) == pytest.approx(1, abs=2e-3)
        assert {d for d, _ in lap[model]["share"]} == {d for d, _ in lap["cnn"]["share"]}
    assert np.array(lap["logistic"]["weight"]).shape == np.array(lap["logistic"]["scaled"]).shape == np.array(lap["lap"]).shape
    assert sum(n for _, n in lap["forest"]["votes"]) == 180 and lap["driver_id"] in dict(lap["forest"]["votes"])


def test_every_model_names_the_same_laps(page):
    """The Model switch and the bars of "Compared with other methods" must give the same scores."""
    scores, named = {name: share for name, share, *_ in page["q2"]["methods"]}, page["q2"]["named"]
    tested = lambda rows: pd.DataFrame(rows).groupby([0, 1])[3].sum().to_dict()
    assert set(named) == {"cnn", "logistic", "forest", "xgboost", "profile"}
    for model, name in [("cnn", "CNN"), ("logistic", "Logistic regression"), ("forest", "Random forest"), ("xgboost", "XGBoost"), ("profile", "Closest profile")]:
        assert tested(named[model]) == tested(named["cnn"])
        assert sum(r[3] for r in named[model] if r[1] == r[2]) / page["q2"]["test_laps"] == pytest.approx(scores[name], abs=1e-9)


def test_every_race_has_corner_speeds(page):
    for pair in page["q1"]["pairs"]:
        for session, *_ in pair["races"]:
            corners = json.loads((DASHBOARD / "static" / "traces" / f"{session}.json").read_text(encoding="utf-8"))
            assert any(pair["a"] in drivers and pair["b"] in drivers for drivers in corners.values()), session


def test_average_of_several_years():
    first, second = [[[0, 20, 40], [100, 110, 120]], [[0, 20, 40], [90, 90, 90]]], [[[20, 40, 60], [130, 140, 1]], [[0, 20, 40], [1, 110, 130]]]
    assert in_browser_code("averageTraces(input)", [first, second]) == [[[20, 40], [120, 130]], [[20, 40], [100, 110]]]


def test_every_race_has_a_map_with_its_turns(page):
    for session in {race[0] for pair in page["q1"]["pairs"] for race in pair["races"]}:
        xs, ys = (np.array(v) for v in page["outlines"][page["races"][session]["shape"]])
        spots = {name: (x, y) for name, x, y in page["corners"][session]}
        assert len(spots) == len(page["corners"][session]), f"{session}: 2 turns have the same name"
        assert set(json.loads((DASHBOARD / "static" / "traces" / f"{session}.json").read_text(encoding="utf-8"))) <= set(spots), session
        ax, ay, bx, by = xs, ys, np.roll(xs, -1), np.roll(ys, -1)
        for name, (x, y) in spots.items():
            along = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / np.maximum((bx - ax) ** 2 + (by - ay) ** 2, 1), 0, 1)
            assert np.hypot(x - ax - along * (bx - ax), y - ay - along * (by - ay)).min() < 160, f"{session} turn {name}"   # 16 m


def test_every_race_has_its_own_name(page):
    """The track filter puts both Spielberg races of 2021 together, so the race names must tell them apart."""
    names = [(r["season"], r["event"]) for r in page["races"].values()]
    assert len(names) == len(set(names))


def test_following_a_driver(page):
    pairs = page["q1"]["pairs"]
    drivers = sorted({d for p in pairs for d in (p["a"], p["b"])})
    followed = in_browser_code("input.drivers.map(d => pairsOf(input.pairs, d))", {"pairs": pairs, "drivers": drivers})
    source, tests = results.table("q1_gaps.csv").set_index("session_id"), results.table("q1_pairs.csv")
    for driver, mine in zip(drivers, followed):
        assert len(mine) == sum(driver in (p["a"], p["b"]) for p in pairs) and all(p["a"] == driver for p in mine)
        sessions = [r[0] for p in mine for r in p["races"]]
        assert len(set(sessions)) == len(sessions), "2 teammates in 1 race"
        for p in mine:
            sign = 1 if ((tests.driver_a == driver) & (tests.driver_b == p["b"]) & (tests.era == p["era"])).any() else -1
            real = tests[(tests.era == p["era"]) & tests.driver_a.isin([driver, p["b"]]) & tests.driver_b.isin([driver, p["b"]])].set_index("habit")
            for habit, shown in zip(results.HABITS, p["habits"]):
                assert shown["mean"] == pytest.approx(sign * real.mean_gap[habit]) and shown["low"] <= shown["mean"] <= shown["high"]
                assert shown["clear"] == real.consistent[habit]
            for session, *gaps in p["races"]:
                row = source.loc[[session]]
                row = row[row.driver_a.isin([driver, p["b"]]) & row.driver_b.isin([driver, p["b"]])].iloc[0]
                for habit, gap in zip(results.HABITS, gaps):
                    assert pd.isna(row[habit]) if gap is None else gap == pytest.approx(sign * row[habit], abs=6e-4)


def test_helmet_number_follows_the_season(page):
    number = lambda driver, season: page["drivers"][driver]["number"][season]
    assert [number("max_verstappen", s) for s in (2021, 2024, 2026)] == [33, 1, 3]
    assert [number("norris", s) for s in (2025, 2026)] == [4, 1]


# ---------------------------------------------------------------- pictures and page

def test_every_photo_has_an_allowed_licence():
    credits = pd.read_csv(DASHBOARD / "data" / "photo_credits.csv").set_index("driver_id")
    assert {p.stem for p in (DASHBOARD / "static" / "drivers").iterdir()} == set(credits.index)
    assert credits.licence.str.match(r"(CC0|CC BY|CC BY-SA|OGL)\b").all() and not credits.licence.str.contains(r"NC|ND").any()
    assert credits.photographer.notna().all() and credits.source.str.startswith("https://commons.wikimedia.org/").all()


def test_the_car_can_take_every_team_colour_and_is_credited(page):
    assert {pair["team"] for pair in page["q1"]["pairs"]} <= set(page["teams"])
    assert "currentColor" in (DASHBOARD / "frontend" / "images" / "car.svg").read_text(encoding="utf-8")
    assert "Carlos.Maciel" in (DASHBOARD / "frontend" / "shared" / "credits.js").read_text(encoding="utf-8")


def test_nothing_comes_from_the_official_site():
    files = [p for folder in ("frontend", "backend", "data") for p in (DASHBOARD / folder).rglob("*.*") if p.suffix != ".pyc"] + [DASHBOARD / "app.py"]
    assert not [p.name for p in files if re.search(r"formula1\.com", p.read_text(encoding="utf-8"))]


def test_the_app_opens():
    app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60).run()
    assert not app.exception
