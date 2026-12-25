"""The folders used by the build scripts.

The scripts read the project this dashboard is in. To read another copy, such as a clean run of all notebooks, name it:
    python -X utf8 dashboard/backend/build_data.py --project ../another_copy
They write to this dashboard only.
"""

import argparse
import sys
from pathlib import Path

DASHBOARD = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--project", type=Path, default=DASHBOARD.parent, help="folder with notebooks/, src/ and data/")
ROOT = parser.parse_args().project.resolve()
sys.path.insert(0, str(ROOT))                            # the build scripts import the team's code in src/

CLEAN, PROCESSED, CACHE = ROOT / "data" / "clean", ROOT / "data" / "processed", ROOT / "data" / "cache"
OUT = DASHBOARD / "data"
TRACES = DASHBOARD / "static" / "traces"               # one small file per race, loaded when that race is opened
