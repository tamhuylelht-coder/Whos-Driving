"""Summarise what has been downloaded: files, rows and columns per table, sessions per year.

Usage:  python -m src.data.coverage      -> writes data/COVERAGE.md (local, not in git)
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from .common import RAW, ROOT


def table_stats(folder) -> dict:
    files = sorted(folder.rglob("*.parquet"))
    rows, cols = 0, {}
    for f in files:
        meta = pq.ParquetFile(f)
        rows += meta.metadata.num_rows
        for name in meta.schema_arrow.names:
            cols.setdefault(name, None)
    return {"files": len(files), "rows": rows, "columns": list(cols)}


def main() -> None:
    lines = [f"# Data coverage\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} by `python -m src.data.coverage`.\n"]
    total_cols = 0
    for source in ("jolpica", "openf1", "fastf1", "tracinginsights", "fia", "radio_transcripts*", "external"):
        base = RAW / source
        radio = sorted(RAW.glob(source)) if source.endswith("*") else []  # one folder per period, no subfolders
        if not radio and not base.exists():
            continue
        source = source.rstrip("*")
        lines.append(f"## {source}\n\n| table | files | rows | columns |\n|---|---:|---:|---:|")
        details = []
        tables = radio or [p for p in sorted(base.iterdir()) if p.is_dir() and p.name != "pdf"] + sorted(base.glob("*.parquet"))
        for t in tables:
            s = table_stats(t) if t.is_dir() else {"files": 1, "rows": pq.ParquetFile(t).metadata.num_rows,
                                                    "columns": pq.ParquetFile(t).schema_arrow.names}
            name = t.stem
            total_cols += len(s["columns"])
            lines.append(f"| {name} | {s['files']:,} | {s['rows']:,} | {len(s['columns'])} |")
            details.append(f"- **{name}**: {', '.join(f'`{c}`' for c in s['columns'])}")
        lines += ["", "<details><summary>Columns</summary>", "", *details, "", "</details>", ""]

    sessions_path = RAW / "openf1" / "sessions.parquet"
    if sessions_path.exists():
        sessions = pd.read_parquet(sessions_path)
        done = {int(p.stem) for p in (RAW / "openf1" / "laps").glob("*.parquet")}
        tel = {int(p.name) for p in (RAW / "openf1" / "car_data").glob("*") if p.is_dir()}
        sessions["session_data"] = sessions["session_key"].isin(done)
        sessions["telemetry"] = sessions["session_key"].isin(tel)
        cov = sessions.groupby(["year", "session_name"]).agg(
            sessions=("session_key", "size"), with_session_data=("session_data", "sum"),
            with_telemetry=("telemetry", "sum"))
        lines += ["## OpenF1 sessions downloaded", "", cov.to_markdown(), ""]

    lines.insert(1, f"Total column count across all tables: **{total_cols}** "
                    "(join keys such as `session_key` are counted once per table).\n")
    out = ROOT / "data" / "COVERAGE.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
