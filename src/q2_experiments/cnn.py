"""Run as: python -m src.q2_experiments.cnn YEAR

Separate worker to keep the Torch and XGBoost OpenMP runtimes apart."""

import sys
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


def fit_cnn(raw, train, labels, year):
    torch.set_num_threads(1)  # fixed thread count for reproducibility (slower than 3)
    torch.manual_seed(SEED)
    x = torch.from_numpy(raw)
    ref = x[train]
    sd, mean = torch.std_mean(ref, dim=(0, 2), keepdim=True)
    x = (x - mean) / sd.clamp_min(1e-6)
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
    net.eval()
    torch.save(
        dict(weights=net.state_dict(), mean=mean, sd=sd), CACHE / f"cnn_{year}.pt"
    )
    with torch.no_grad():
        return torch.cat(
            [net(batch).softmax(1) for batch in x[~train].split(256)]
        ).numpy()


if __name__ == "__main__":
    year = int(sys.argv[1])
    split = np.load(CACHE / f"training_{year}.npz")
    raw = np.load(CACHE / f"traces_{year}.npy")
    probs = fit_cnn(raw, split["train"], split["labels"], year)
    np.save(CACHE / f"scores_{year}.npy", probs)
