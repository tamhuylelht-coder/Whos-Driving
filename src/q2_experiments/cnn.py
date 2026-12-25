"""Run as: python -m src.q2_experiments.cnn YEAR [--weights FOLDER]

Separate worker to keep the Torch and XGBoost OpenMP runtimes apart.
Without --weights it trains the network of that season and saves it as cnn_YEAR.npz.
With --weights it scores the test laps with the saved network and trains nothing.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from src.q2_experiments.common import CACHE, SEED
from src.q2_experiments.features import CHANNELS


def network(n_classes):
    blocks = []
    width = len(CHANNELS)
    for channels in (24, 48, 64):
        blocks += [
            nn.Conv1d(width, channels, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        ]
        width = channels
    return nn.Sequential(
        *blocks,
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.15),
        nn.Linear(width, n_classes),
    )


def check_weights(folder):
    """Stop unless the saved weights are the files named in expected.json."""
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    for name, digest in expected["file_sha256"].items():
        found = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if found != digest:
            raise ValueError(f"{name} does not match expected.json (SHA-256 differs). Download it again.")
    return expected


def score(net, x):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(batch).softmax(1) for batch in x.split(256)]).numpy()


def predict_with_weights(raw, train, drivers, path):
    """Score the test laps with a saved network, without training."""
    torch.set_num_threads(1)
    saved = np.load(path, allow_pickle=False)
    if saved["drivers"].tolist() != list(drivers):
        raise ValueError(f"{path.name} was trained on other drivers than this split.")
    net = network(len(drivers))
    net.load_state_dict({name.removeprefix("model."): torch.from_numpy(saved[name])
                         for name in saved.files if name.startswith("model.")})
    x = (torch.from_numpy(raw[~train]) - torch.from_numpy(saved["mean"])) / torch.from_numpy(saved["scale"])
    return score(net, x)


def fit_cnn(raw, train, labels, drivers, year):
    torch.set_num_threads(1)  # fixed thread count for reproducibility (slower than 3)
    torch.manual_seed(SEED)
    x = torch.from_numpy(raw)
    ref = x[train]
    sd, mean = torch.std_mean(ref, dim=(0, 2), keepdim=True)
    scale = sd.clamp_min(1e-6)
    x = (x - mean) / scale
    xt, yt = x[train], torch.tensor(labels, dtype=torch.long)
    net = network(len(np.unique(labels)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    loss = nn.CrossEntropyLoss(weight=torch.bincount(yt).float().rsqrt())
    for _ in range(12):
        net.train()
        for idx in torch.randperm(len(yt)).split(192):
            optimizer.zero_grad()
            value = loss(net(xt[idx]), yt[idx])
            value.backward()
            optimizer.step()
    np.savez(
        CACHE / f"cnn_{year}.npz", drivers=np.array(drivers), mean=mean.numpy(), scale=scale.numpy(),
        **{f"model.{name}": value.numpy() for name, value in net.state_dict().items()},
    )
    return score(net, x[~train])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    parser.add_argument("--weights", type=Path, default=None,
                        help="folder with cnn_YEAR.npz and expected.json; score with it instead of training")
    args = parser.parse_args()
    year = args.year
    drivers = json.loads((CACHE / f"classes_{year}.json").read_text())
    split = np.load(CACHE / f"training_{year}.npz")
    raw = np.load(CACHE / f"traces_{year}.npy")
    if args.weights is None:
        probs = fit_cnn(raw, split["train"], split["labels"], drivers, year)
    else:
        check_weights(args.weights)
        probs = predict_with_weights(raw, split["train"], drivers, args.weights / f"cnn_{year}.npz")
    np.save(CACHE / f"scores_{year}.npy", probs)
