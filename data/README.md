# Data access and provenance

- The [cleaned release](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned/tree/18b9f566daff499adf7b0a60e1296fafbdae26f5) covers 2020-2026 - see its dataset card and dictionary for attribution and field definitions
- Sources include Jolpica, TracingInsights, FastF1, OpenF1 and FIA documents - see notebook 00 for changes by year
- Follow the dataset access terms and source licences - the release card identifies CC BY-NC-SA 4.0
- Use the environment and login described in [the project README](../README.md)
- Notebook 00 checks [the inventory](../notebooks/snapshot_files.csv) and restores 1,031 Parquet inputs and 1 CSV as needed - the [raw files](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw) and [MP3s](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio) are in private team datasets, outside this download
- Treat `clean/`, `processed/corner_telemetry/` and `processed/corner_sessions.csv` as read-only inputs after 00
- The session register identifies 2026_04_FP1 as Miami - compare 2022_02_Q, 2024_T1_D3 and 2026_04_FP1 across laps, sessions and stints
- Expect 423,923 lap rows, 251 corner files and 10 skipped sessions - check explanations in 01 before comparing coverage
- One more race or qualifying session, 2025_17_Q (Azerbaijan qualifying), has no lap in the timing table, so it has no corner file and is not in `corner_sessions.csv` - 00 and 01 list it as a documented exclusion
- `src/corners.py` refuses to write into `processed/` once `input_inventory.csv` exists - rebuild corner files in a maintenance checkout or with `--out-dir`
- A checksum mismatch triggers a staged replacement - if it fails, check access and disk space and rerun 00 before continuing
- Set HF_HUB_OFFLINE=1 to repeat a complete run without downloading - compare the 5 generated tables and inspect the figures
- To change releases, review differences, regenerate the inventory and update its digest and revision in 00 together - retest all dependent analyses
