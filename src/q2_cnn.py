"""Train a 1D-CNN on raw telemetry for the Q2 notebook's held-out lap cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["session_id", "driver_id", "lap_number"]
CHANNELS = ["speed_kph", "throttle_pct", "brake", "gear", "rpm"]
SAMPLES = 256


def resample_lap(values: np.ndarray, duration: float) -> np.ndarray | None:
    """Return five channels over elapsed lap fraction, rejecting incomplete laps."""
    if not np.isfinite(duration) or duration <= 0:
        return None
    values = values[np.isfinite(values).all(axis=1)]
    time = values[:, 0]
    # A boundary sample may be slightly outside the recorded timed interval.
    valid = (time >= -0.25) & (time <= duration + 0.25)
    values = values[valid]
    if len(values) < 100:
        return None
    values = values[np.argsort(values[:, 0], kind="stable")]
    time, indices = np.unique(values[:, 0], return_index=True)
    if len(time) < 100 or time[0] > 1.5 or time[-1] < duration - 1.5:
        return None
    if np.diff(time).max() > 2.0:
        return None
    speed, throttle, brake, gear, rpm = values[indices, 1:].T
    if (speed.min() < 10 or throttle.min() < 0 or throttle.max() > 100
            or not np.isin(brake, [0, 1]).all() or not np.isin(gear, np.arange(9)).all()
            or rpm.min() <= 0):
        return None
    target = np.linspace(0, duration, SAMPLES)
    nearest = np.searchsorted((time[:-1] + time[1:]) / 2, target)
    return np.stack([
        np.interp(target, time, speed), np.interp(target, time, throttle),
        brake[nearest], gear[nearest], np.interp(target, time, rpm),
    ]).astype(np.float32)


def load_traces(clean: Path, cohort: pd.DataFrame, need_train: bool = True):
    if cohort.duplicated(KEY).any() or cohort[KEY + ["layout", "set"]].isna().any().any():
        raise ValueError("Q2 lap keys must be unique and layouts and split labels must be present.")
    by_race = cohort.groupby("session_id")["set"].nunique()
    if by_race.gt(1).any() or not set(cohort["set"]).issubset({"train", "test"}):
        raise ValueError("Each race must be entirely in the train or test split.")
    laps = pd.read_parquet(clean / "timing" / "laps.parquet",
                           columns=KEY + ["driver_number", "lap_time_s"]).drop_duplicates(KEY)
    cohort = cohort.merge(laps, on=KEY, how="left", validate="one_to_one")
    rows, traces, coverage = [], [], []
    group_columns = ["driver_number", "lap_number"]
    value_columns = ["lap_time_s", *CHANNELS]
    for session_id, requested in cohort.groupby("session_id", sort=True):
        path = clean / "telemetry" / session_id[:4] / f"{session_id}.parquet"
        before = len(rows)
        if path.is_file():
            telemetry = pd.read_parquet(path, columns=group_columns + value_columns)
            groups = telemetry.groupby(group_columns, sort=False, observed=True).indices
            values = telemetry[value_columns].to_numpy(dtype=np.float32, na_value=np.nan)
            for lap in requested.itertuples(index=False):
                indices = groups.get((lap.driver_number, lap.lap_number))
                if indices is None or pd.isna(lap.lap_time_s):
                    continue
                trace = resample_lap(values[indices], float(lap.lap_time_s))
                if trace is not None:
                    traces.append(trace)
                    rows.append((session_id, lap.driver_id, lap.lap_number, lap.layout, lap.set))
        coverage.append({
            "session_id": session_id, "set": requested["set"].iloc[0],
            "telemetry_file": path.is_file(), "eligible_laps": len(requested),
            "usable_traces": len(rows) - before,
        })
    frame = pd.DataFrame(rows, columns=KEY + ["layout", "set"])
    if not traces or (need_train and set(frame["set"]) != {"train", "test"}) or "test" not in set(frame["set"]):
        raise ValueError("Usable raw telemetry is required for both the train and test splits.")
    return frame, np.stack(traces), pd.DataFrame(coverage)


def build_model(n_classes):
    from torch import nn

    return nn.Sequential(
        nn.Conv1d(len(CHANNELS), 24, 9, stride=2, padding=4, bias=False),
        nn.BatchNorm1d(24), nn.ReLU(),
        nn.Conv1d(24, 40, 7, stride=2, padding=3, bias=False),
        nn.BatchNorm1d(40), nn.ReLU(),
        nn.Conv1d(40, 64, 5, stride=2, padding=2, bias=False),
        nn.BatchNorm1d(64), nn.ReLU(),
        nn.AdaptiveAvgPool1d(8), nn.Flatten(),
        nn.Dropout(0.2), nn.Linear(64 * 8, n_classes),
    )


def check_weights(folder):
    """Stop unless the saved weights are the files named in expected.json."""
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    for name, digest in expected["file_sha256"].items():
        found = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if found != digest:
            raise ValueError(f"{name} does not match expected.json (SHA-256 differs). Download it again.")
    return expected


def predict_with_weights(values, test_indices, path, threads):
    """Score the test laps with a saved network, without training."""
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    saved = np.load(path, allow_pickle=False)
    model = build_model(len(saved["drivers"]))
    model.load_state_dict({name.removeprefix("model."): torch.from_numpy(saved[name])
                           for name in saved.files if name.startswith("model.")})
    model.eval()
    test_values = torch.from_numpy((values[test_indices] - saved["mean"]) / saved["scale"])
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in test_values.split(256)]).numpy()
    return logits, saved["drivers"]


def fit_and_predict(values, train_indices, test_indices, labels, epochs, seed, threads):
    # This module runs in a separate process from notebook XGBoost.
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    train_values = torch.from_numpy(values[train_indices])
    test_values = torch.from_numpy(values[test_indices])
    mean = train_values.mean(dim=(0, 2), keepdim=True)
    scale = train_values.std(dim=(0, 2), keepdim=True, unbiased=False).clamp_min(1e-6)
    train_values.sub_(mean).div_(scale)
    test_values.sub_(mean).div_(scale)
    targets = torch.from_numpy(labels)
    counts = torch.bincount(targets)
    if (counts == 0).any() or len(counts) < 2:
        raise ValueError("CNN training requires at least two represented driver classes.")
    model = build_model(len(counts))
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_function = nn.CrossEntropyLoss(weight=counts.float().rsqrt())
    losses = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in torch.randperm(len(targets)).split(256):
            optimiser.zero_grad(set_to_none=True)
            loss = loss_function(model(train_values[batch]), targets[batch])
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(batch)
        losses.append(epoch_loss / len(targets))
        print(f"Epoch {epoch + 1:02}/{epochs}: training loss {losses[-1]:.4f}", flush=True)
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in test_values.split(256)]).numpy()
    return logits, losses


def rank_drivers(test, logits, class_names, candidates):
    class_indices = {name: index for index, name in enumerate(class_names)}
    parts = []
    for layout, laps in test.groupby("layout", sort=True):
        drivers = np.asarray(candidates[layout])
        indices = [class_indices[driver] for driver in drivers]
        scores = logits[np.ix_(laps.index.to_numpy(), indices)]
        order = np.argsort(-scores, axis=1, kind="stable")
        ranked = drivers[order]
        hits = ranked == laps["driver_id"].to_numpy()[:, None]
        if not hits.any(axis=1).all():
            raise ValueError(f"Test cohort includes drivers who are not candidates at {layout}.")
        parts.append(laps[KEY + ["layout"]].assign(
            pred=ranked[:, 0], rank=hits.argmax(axis=1) + 1, n_candidates=len(drivers),
        ))
    return pd.concat(parts, ignore_index=True)


def experiment(clean, cohort, candidates, output, epochs, seed, threads, shuffled, weights=None):
    if not all(len(v) > 1 and len(set(v)) == len(v) for v in candidates.values()):
        raise ValueError("Every candidate list must contain at least two distinct drivers.")
    if weights is not None:
        # Saved networks: only the test laps are needed, nothing is trained.
        check_weights(weights)
        cohort = cohort[cohort["set"].eq("test")]
    frames, traces, coverage = load_traces(clean, cohort, need_train=weights is None)
    train = frames[frames["set"].eq("train")]
    test = frames[frames["set"].eq("test")]
    names = (np.load(weights / "observed.npz", allow_pickle=False)["drivers"] if weights is not None
             else np.sort(train["driver_id"].unique()))
    supported_layouts = {layout for layout, names_here in candidates.items()
                         if set(names_here).issubset(names)}
    before = len(test)
    test = test[test["layout"].isin(supported_layouts)]
    if test.empty:
        raise ValueError("No test layout has all of its candidate classes represented in CNN training.")
    test_indices = test.index.to_numpy()
    test = test.reset_index(drop=True)
    print(f"{len(train):,} training traces; {len(test):,} test traces "
          f"({before - len(test):,} dropped for unsupported candidate sets).", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output / "coverage.csv", index=False)
    for name in ("predictions.csv", "predictions_shuffled.csv", "training_loss.csv"):
        (output / name).unlink(missing_ok=True)
    if weights is not None:
        for mode, filename in (("observed", "predictions.csv"), ("shuffled", "predictions_shuffled.csv")):
            if mode == "shuffled" and not shuffled:
                continue
            print(f"Scoring with the saved {mode} network", flush=True)
            logits, saved_names = predict_with_weights(traces, test_indices, weights / f"{mode}.npz", threads)
            rank_drivers(test, logits, saved_names, candidates).to_csv(output / filename, index=False)
        return
    labels = np.searchsorted(names, train["driver_id"].to_numpy())
    train_indices = train.index.to_numpy()
    rng = np.random.default_rng(seed)
    modes = [("observed", labels, "predictions.csv")]
    if shuffled:
        shuffled_labels = labels.copy()
        # Preserve each layout's class frequencies in the negative control.
        for indices in train.groupby("layout").indices.values():
            shuffled_labels[indices] = rng.permutation(labels[indices])
        modes.append(("shuffled", shuffled_labels, "predictions_shuffled.csv"))
    losses = []
    for mode, targets, filename in modes:
        print(f"Training with {mode} labels", flush=True)
        logits, curve = fit_and_predict(traces, train_indices, test_indices, targets,
                                        epochs, seed, threads)
        scores = rank_drivers(test, logits, names, candidates)
        scores.to_csv(output / filename, index=False)
        losses.extend({"run": mode, "epoch": i, "train_loss": value}
                      for i, value in enumerate(curve, start=1))
    pd.DataFrame(losses).to_csv(output / "training_loss.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=Path("data/clean"))
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shuffled", action="store_true")
    parser.add_argument("--weights", type=Path, default=None,
                        help="folder with observed.npz, shuffled.npz and expected.json; score with them instead of training")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    experiment(args.clean, pd.read_parquet(args.cohort),
               json.loads(args.candidates.read_text(encoding="utf-8")),
               args.output, args.epochs, args.seed, args.threads, args.shuffled, args.weights)


if __name__ == "__main__":
    main()
