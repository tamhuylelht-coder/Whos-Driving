"""Name the driver of each held-out Q2 lap with a 1D-CNN on raw telemetry.

- Default: train a new network, then predict - add --save-weights DIR to keep the trained network
- With --weights DIR: load the trained network from DIR and only predict
- Predicting gave the same drivers with 1, 4 and 16 threads and an older CPU mode - training did not
"""

from __future__ import annotations

import argparse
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


def load_traces(clean: Path, cohort: pd.DataFrame):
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
    if not traces or set(frame["set"]) != {"train", "test"}:
        raise ValueError("Usable raw telemetry is required for both the train and test splits.")
    return frame, np.stack(traces), pd.DataFrame(coverage)


def build_model(n_drivers):
    from torch import nn

    return nn.Sequential(
        nn.Conv1d(len(CHANNELS), 24, 9, stride=2, padding=4, bias=False),
        nn.BatchNorm1d(24), nn.ReLU(),
        nn.Conv1d(24, 40, 7, stride=2, padding=3, bias=False),
        nn.BatchNorm1d(40), nn.ReLU(),
        nn.Conv1d(40, 64, 5, stride=2, padding=2, bias=False),
        nn.BatchNorm1d(64), nn.ReLU(),
        nn.AdaptiveAvgPool1d(8), nn.Flatten(),
        nn.Dropout(0.2), nn.Linear(64 * 8, n_drivers),
    )


def fit_model(values, train_indices, labels, epochs, seed, threads):
    """Train one network. Return it with the channel mean and scale and the loss per epoch."""
    # This module runs in a separate process from notebook XGBoost.
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(threads)      # another number of threads trains a different network
    torch.use_deterministic_algorithms(True)
    train_values = torch.from_numpy(values[train_indices])
    mean = train_values.mean(dim=(0, 2), keepdim=True)
    scale = train_values.std(dim=(0, 2), keepdim=True, unbiased=False).clamp_min(1e-6)
    train_values.sub_(mean).div_(scale)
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
    return model, mean, scale, losses


def predict(model, mean, scale, values, threads):
    """Return one score per lap and driver."""
    import torch

    torch.set_num_threads(threads)
    model.eval()
    with torch.inference_mode():
        return torch.cat([model((batch - mean) / scale)
                          for batch in torch.from_numpy(values).split(256)]).numpy()


def save_model(path, model, mean, scale, names):
    """Write the network as plain arrays, with its scaling and its driver order."""
    weights = {f"model.{name}": value.numpy() for name, value in model.state_dict().items()}
    np.savez(path, mean=mean.numpy(), scale=scale.numpy(), drivers=np.asarray(names, dtype=str),
             **weights)


def load_model(path, names):
    """Read a network from save_model. Stop if it was trained on other drivers."""
    import torch

    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    if arrays.pop("drivers").tolist() != [str(name) for name in names]:
        raise ValueError(f"{path} was trained on other drivers than this training data has.")
    mean, scale = torch.from_numpy(arrays.pop("mean")), torch.from_numpy(arrays.pop("scale"))
    model = build_model(len(names))
    model.load_state_dict({name.removeprefix("model."): torch.from_numpy(value)
                           for name, value in arrays.items()})
    return model, mean, scale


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


def experiment(clean, cohort, candidates, output, epochs, seed, threads, shuffled,
               weights=None, save_weights=None):
    if not all(len(v) > 1 and len(set(v)) == len(v) for v in candidates.values()):
        raise ValueError("Every candidate list must contain at least two distinct drivers.")
    frames, traces, coverage = load_traces(clean, cohort)
    train = frames[frames["set"].eq("train")]
    test = frames[frames["set"].eq("test")]
    names = np.sort(train["driver_id"].unique())
    supported_layouts = {layout for layout, names_here in candidates.items()
                         if set(names_here).issubset(names)}
    before = len(test)
    test = test[test["layout"].isin(supported_layouts)]
    if test.empty:
        raise ValueError("No test layout has all of its candidate classes represented in CNN training.")
    test_indices = test.index.to_numpy()
    test = test.reset_index(drop=True)
    labels = np.searchsorted(names, train["driver_id"].to_numpy())
    print(f"{len(train):,} training traces; {len(test):,} test traces "
          f"({before - len(test):,} dropped for unsupported candidate sets).", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output / "coverage.csv", index=False)
    for name in ("predictions.csv", "predictions_shuffled.csv", "training_loss.csv"):
        (output / name).unlink(missing_ok=True)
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
        if weights:
            print(f"Predicting with the saved network: {mode} labels", flush=True)
            model, mean, scale = load_model(weights / f"{mode}.npz", names)
        else:
            print(f"Training with {mode} labels", flush=True)
            model, mean, scale, curve = fit_model(traces, train_indices, targets,
                                                  epochs, seed, threads)
            losses.extend({"run": mode, "epoch": i, "train_loss": value}
                          for i, value in enumerate(curve, start=1))
            if save_weights:
                save_weights.mkdir(parents=True, exist_ok=True)
                save_model(save_weights / f"{mode}.npz", model, mean, scale, names)
        logits = predict(model, mean, scale, traces[test_indices], threads)
        scores = rank_drivers(test, logits, names, candidates)
        scores.to_csv(output / filename, index=False)
    if losses:
        pd.DataFrame(losses).to_csv(output / "training_loss.csv", index=False)


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=Path("data/clean"))
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4,
                        help="the reported network was trained with 4 - another number trains a different one")
    parser.add_argument("--shuffled", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", type=Path, help="predict with the network saved here, no training")
    group.add_argument("--save-weights", type=Path, help="save the trained network here")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    experiment(args.clean, pd.read_parquet(args.cohort),
               json.loads(args.candidates.read_text(encoding="utf-8")),
               args.output, args.epochs, args.seed, args.threads, args.shuffled,
               args.weights, args.save_weights)


if __name__ == "__main__":
    main()
