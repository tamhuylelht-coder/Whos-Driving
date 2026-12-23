"""Offline CLI and FastAPI handoff. Historical replays use cached predictions."""

import argparse
import json
from functools import lru_cache
import pandas as pd
from fastapi import FastAPI, HTTPException
from common import OUT, CACHE
from forecast import predict_event, STYLE, DRAWS

app = FastAPI(title="Who's Driving? · 2024–25 replay", version="1.0")
MODELS = {
    "baseline": "Grid + team",
    "style": "With style",
    "radio": "With style + radio",
}


@lru_cache
def forecasts():
    return pd.read_csv(OUT / "forecasts.csv")


def records(df):
    return json.loads(df.to_json(orient="records", double_precision=6))


@app.get("/races")
def events():
    return records(forecasts()[["session_id", "event_name"]].drop_duplicates())


@app.get("/races/{session_id}")
def race(session_id: str, model: str = "baseline"):
    data = forecasts()
    if model not in MODELS:
        raise HTTPException(400, "Use baseline, style or radio")
    subset = data[data.session_id.eq(session_id) & data.model.eq(MODELS[model])]
    if subset.empty:
        raise HTTPException(404, "Race outside replay window")
    return payload(session_id, model, subset, subset.event_name.iloc[0])


def payload(session_id, model, subset, event_name):
    columns = [
        "driver_id",
        "constructor_id",
        "grid",
        "win",
        "podium",
        "expected_finish",
        "style_available",
        "prior_orders",
        "response_prior",
        *STYLE,
    ]
    return {
        "session_id": session_id,
        "event_name": event_name,
        "model": model,
        "draws": DRAWS,
        "drivers": records(subset.sort_values("expected_finish")[columns]),
    }


@app.post("/races/{session_id}/simulate")
def simulate_grid(session_id: str, grid: list[str], model: str = "baseline"):
    """Accept a full starting order for the selected historical field."""
    event = race(session_id, model)
    history = pd.read_parquet(CACHE / "history.parquet")
    field = history[history.session_id.eq(session_id)].drop(columns="position").copy()
    if len(grid) != len(field) or set(grid) != set(field.driver_id):
        raise HTTPException(422, "Supply every driver from the race exactly once")
    slots = {driver: i + 1 for i, driver in enumerate(grid)}
    field["grid"] = field.driver_id.map(slots)
    field["grid_slot"] = field.grid.astype(float)
    results = predict_event(history[history.session_id < session_id], field)
    return payload(
        session_id, model, results[results.model.eq(MODELS[model])], event["event_name"]
    )


@app.get("/races/{session_id}/radio")
def radio(session_id: str):
    clips = pd.read_csv(OUT / "radio_timeline.csv")
    return records(clips[clips.session_id.eq(session_id)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", nargs="?")
    parser.add_argument("--model", choices=MODELS, default="baseline")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--radio", action="store_true")
    options.add_argument("--grid", nargs="+", help="Full ordered list of driver IDs")
    args = parser.parse_args()
    try:
        if not args.session:
            output = events()
        elif args.radio:
            output = radio(args.session)
        elif args.grid:
            output = simulate_grid(args.session, args.grid, args.model)
        else:
            output = race(args.session, args.model)
    except HTTPException as e:
        parser.error(e.detail)
    print(json.dumps(output, indent=2, ensure_ascii=False))
