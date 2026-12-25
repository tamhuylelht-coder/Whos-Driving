"""Turn positions of every Q1 race, and a track outline that these turns really lie on.

Used by build_data.py. The turns come from the team's own src/corners.py, so they are the same ones Q1 measured.

Why not only the published outlines:
  - Le Castellet, Madrid and Kuala Lumpur have none. Theirs is the middle of all clean laps, from the car positions.
    On 3 tracks with a published outline this line is about 1 m away from it.
  - Madrid and Kuala Lumpur have no published turns. src/corners.py found them and calls them M1, M2, ...
    because they are not the official numbers.
  - Some seasons use a turned or moved coordinate system. Those races are laid over the latest one,
    by the turns that have the same name.
  - Barcelona had another last part until 2022, so these races get their own outline.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from project import CLEAN, PROCESSED
from src.corners import corner_map, make_map, race_parts

ON_TRACK_M = 15        # a turn further than this from an outline does not belong to it, the same limit as in src/corners.py
STEP_M = 4             # points of a driven line
KEEP_EVERY = 5         # one of 5 points is kept, about the detail of the published outlines


def driven_line(session_id):
    """The middle of all clean laps and, for tracks without published turns, the turns found on it."""
    laps = [lap for lap in race_parts(session_id)[0] if lap.x.notna().mean() > 0.9]
    length = np.median([lap.distance_m.iloc[-1] for lap in laps])
    usual = min(laps, key=lambda lap: abs(lap.distance_m.iloc[-1] - length))
    at = np.arange(0, usual.distance_m.iloc[-1], STEP_M)
    base = np.c_[np.interp(at, usual.distance_m, usual.x), np.interp(at, usual.distance_m, usual.y)]
    cars = np.vstack([lap[["x", "y"]].dropna().to_numpy() for lap in laps])
    away, point = cKDTree(base).query(cars)
    near = away < 250                                                        # 25 m, positions are in 1/10 m
    line = pd.DataFrame(cars[near]).groupby(point[near]).median().reindex(range(len(base)))
    line = gaussian_filter1d(line.interpolate(limit_direction="both").to_numpy(), 3, axis=0, mode="wrap")
    return line[::KEEP_EVERY], make_map(laps)


def metres_off(points, outline):
    """Distance from each point to the closed outline, in metres."""
    a, b = outline, np.roll(outline, -1, axis=0)
    along = np.clip(((points[:, None] - a) * (b - a)).sum(2) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(points[:, None] - (a + along[..., None] * (b - a)), axis=2).min(1) / 10


def lay_over(turns, latest):
    """Turn and move (never stretch) so that turns with the same name meet. Returns a function for any points."""
    both = turns.merge(latest, on="corner", suffixes=("", "_latest"))
    here, there = both[["x", "y"]].to_numpy(float), both[["x_latest", "y_latest"]].to_numpy(float)
    keep = np.ones(len(both), bool)
    for _ in range(10):                                                      # turns that were rebuilt are left out
        middle, goal = here[keep].mean(0), there[keep].mean(0)
        u, _, vt = np.linalg.svd((here[keep] - middle).T @ (there[keep] - goal))
        rotation = u @ np.diag([1, np.sign(np.linalg.det(u @ vt))]) @ vt
        off = np.linalg.norm((here - middle) @ rotation + goal - there, axis=1) / 10
        keep = off <= max(ON_TRACK_M, np.median(off))
    return lambda points: (points - middle) @ rotation + goal


def widest(outline):
    """The angle that draws a track largest in a box that is wider than high, for tracks without a published angle."""
    def size(degrees):
        a = np.deg2rad(degrees)
        across, up = np.ptp(outline @ [np.cos(a), -np.sin(a)]), np.ptp(outline @ [np.sin(a), np.cos(a)])
        return min(1.6 / across, 1 / up)
    return max(range(0, 180, 5), key=size)


def track_maps(races, published):
    """Outlines (shape, circuit_id, x, y), turns (session_id, circuit_id, corner, x, y) and the shape of each race."""
    log = pd.read_csv(PROCESSED / "corner_sessions.csv").set_index("session_id")["map"]
    races = races.sort_values("session_id", ascending=False)                 # the latest race of a circuit comes first
    turns = {}
    for race in races.itertuples():
        used = log[race.session_id]                                          # the map the team cut this race with
        season, number = (race.season, race.round) if used.startswith(("own", "made")) else map(int, used.split("_"))
        turns[race.session_id] = corner_map(season, number)

    shapes, latest, shape_of, out = {}, {}, {}, []
    for race in races.itertuples():
        here, circuit = turns[race.session_id], race.circuit_id
        if circuit not in shapes:
            shapes[circuit] = {circuit: published[circuit]} if circuit in published else {}
        move = lay_over(here, latest[circuit]) if circuit in latest else (lambda points: points)
        fits = None
        if here is not None:
            here = here.assign(**dict(zip("xy", move(here[["x", "y"]].to_numpy(float)).T)))
            fits = next((name for name, line in shapes[circuit].items()
                         if metres_off(here[["x", "y"]].to_numpy(), line).max() <= ON_TRACK_M), None)
        if fits is None:
            line, found = driven_line(race.session_id)
            here = found if here is None else here
            fits = f"{circuit}_{race.season}" if shapes[circuit] else circuit
            shapes[circuit][fits] = move(line)
            print(f"  {race.session_id}: outline {fits} from the car positions", flush=True)
        off = metres_off(here[["x", "y"]].to_numpy(), shapes[circuit][fits]).max()
        assert off <= ON_TRACK_M, f"{race.session_id}: a turn is {off:.0f} m off the track"
        latest.setdefault(circuit, here)
        shape_of[race.session_id] = fits
        out.append(here[["corner", "x", "y"]].assign(session_id=race.session_id, circuit_id=circuit))
    outlines = pd.concat([pd.DataFrame(line, columns=["x", "y"]).assign(shape=name, circuit_id=circuit)
                          for circuit, lines in shapes.items() for name, line in lines.items()])
    return outlines, pd.concat(out), pd.Series(shape_of)
