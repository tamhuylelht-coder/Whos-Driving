"""Extract only the race sessions needed from the team's annual ZIPs."""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile
from common import DATA, YEARS


def extract_zip(path, kind, year):
    count = 0
    with ZipFile(path) as z:
        for member in z.infolist():
            p = Path(member.filename.replace("\\", "/"))
            session = p.stem if kind == "telemetry" else p.parent.name
            if not re.fullmatch(rf"{year}_\d\d_R", session):
                continue
            if p.suffix.lower() != (".parquet" if kind == "telemetry" else ".mp3"):
                continue
            folder = DATA / kind / str(year)
            if kind == "radio_audio":
                folder /= session
            folder.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, (folder / p.name).open("wb") as dest:
                shutil.copyfileobj(src, dest)
            count += 1
        if not count:
            raise ValueError(
                f"No {kind} race files found in {path}: {z.namelist()[:3]}"
            )
    print(year, kind, count, flush=True)


def unpack(folder, kind, year):
    base = f"whos_driving_{kind}"
    name = f"{base}_{year}.zip"
    nested = next(folder.rglob(name), None)
    if nested:
        return extract_zip(nested, kind, year)
    with tempfile.TemporaryDirectory() as temp:
        with (Path(temp) / name).open("wb") as stream:
            subprocess.run(
                ["bsdtar", "-xqOf", str(folder / (base + ".rar")), f"{base}/{name}"],
                stdout=stream,
                check=True,
            )
        extract_zip(Path(temp) / name, kind, year)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=["telemetry", "radio_audio"])
    parser.add_argument("years", type=int, nargs="*")
    args = parser.parse_args()
    for year in args.years or YEARS:
        unpack(args.folder, args.kind, year)
