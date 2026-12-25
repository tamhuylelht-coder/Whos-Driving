"""Run the chronological Q2 benchmark: python -m src.q2_experiments.run [--weights FOLDER]

With --weights the three CNNs are not trained: the saved networks in FOLDER score the test laps.

Moved from experiments/phuong/src/run.py. The --full option (radio, forecast, report; needs private
team inputs) was left out: those analyses are not part of Q2 and stay in experiments/phuong.
"""

import argparse
from pathlib import Path

from src.q2_experiments import features, identify, sensitivity
from src.q2_experiments.common import YEARS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None,
                        help="folder with cnn_YEAR.npz and expected.json; score with them instead of training")
    weights = parser.parse_args().weights
    if weights is not None:
        weights = weights.resolve()
    for year in YEARS:
        features.build(year)
        identify.run(year, weights)
    features.combine()
    identify.summarize()
    sensitivity.main()


if __name__ == "__main__":
    main()
