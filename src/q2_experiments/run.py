"""Run the chronological Q2 benchmark: python -m src.q2_experiments.run

Moved from experiments/phuong/src/run.py. The --full option (radio, forecast, report; needs private
team inputs) was left out: those analyses are not part of Q2 and stay in experiments/phuong.
"""

from src.q2_experiments import features, identify, sensitivity
from src.q2_experiments.common import YEARS


def main():
    for year in YEARS:
        features.build(year)
        identify.run(year)
    features.combine()
    identify.summarize()
    sensitivity.main()


if __name__ == "__main__":
    main()
