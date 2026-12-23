"""Run the independent chronological Q2 benchmark, optionally with the pilot."""

import argparse

from common import YEARS
import features
import identify
import sensitivity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also run radio and forecast analyses with the private team inputs.",
    )
    args = parser.parse_args()
    if args.full:
        import radio
        import forecast
        import report

        clips = radio.align()

    for year in YEARS:
        features.build(year)
        identify.run(year)
        if args.full:
            radio.voice(clips, year)
    features.combine()
    identify.summarize()
    sensitivity.main()
    if args.full:
        radio.main()
        forecast.main()
        report.main()


if __name__ == "__main__":
    main()
