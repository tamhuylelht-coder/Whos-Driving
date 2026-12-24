# Who's Driving?

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 | **Team:** maxVINstappen | **Repository:** https://github.com/tamhuylelht-coder/Whos-Driving

## 1 - Research questions

Comparing teammates reduces differences between cars. Setup, traffic and strategy can still influence the result.

- **Q1. Style.** Do drivers show a measurable, consistent style (braking point, minimum corner speed, throttle return, gear) when they share a car?
- **Q2. Identification.** Can a model name the driver from one anonymous lap? We compare two corner-feature methods with a 1D CNN on raw traces. The honest reading is that the CNN recognises a **driver in a car**, because part of what it learns is the car (section 8.3 of the notebook tests this).
- **Q3. Prediction.** Does driving style, added to grid position and team pace, predict the race winner better than grid and team alone?
- **Q4. Team radio.** Do pit-wall orders change driving, and does stress in the voice predict errors?

## 2 - Install

- Use Python 3.13, with about 5.13 GB (decimal, 4.78 GiB as Windows shows it) of free space for the data release, plus space for the environment and outputs
- Request access to the [cleaned dataset](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) and sign in once before the first download
- The data is in 3 Hugging Face datasets - the notebooks download only the first one

| Dataset | What it holds | Access |
|---|---|---|
| [Cleaned](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) | Tables, telemetry and corner files that the notebooks read | Public page, access on request |
| [Raw](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw) | Files as collected, before cleaning, without audio | Private, team only |
| [Raw-Audio](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio) | Team radio MP3 files and order labels, for Q4 | Private, team only |

- Use a private read token in the login prompt only - skip login if every input already matches the inventory

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
hf auth login
```

- On macOS or Linux, activate with `source .venv/bin/activate`
- `requirements.txt` is the only requirements file for the notebooks, the report build and the raw-data rebuild. Phuong's experiment keeps its own file (section 6)

### Dependencies

All versions are pinned with `==` in `requirements.txt`, for Python 3.13.

**Core**
- **Data handling:** `numpy==2.5.5`, `pandas==2.3.3`, `pyarrow==26.0.1`, `scipy==1.18.1`, `tabulate==0.10.0`
- **Modelling:** `scikit-learn==1.10.0`, `xgboost==3.4.1`, `statsmodels==0.15.0`
- **Neural network (Q2 CNN):** `torch==2.15.0`
- **Visualisation:** `matplotlib==3.11.2`
- **Notebooks:** `ipykernel==7.4.0`, `ipython==9.19.1`, `nbclient==0.11.0`, `nbformat==5.11.1`, `jupyter-core==5.9.1`
- **Data access:** `huggingface_hub==2.7.0`, `requests==2.34.2`

**Q4 voice measurements (only needed with the private audio)**
- `praat-parselmouth==0.4.7`, `sherpa-onnx==2.0.4`, `faster-whisper==1.2.1`, `av==15.1.0`

**Optional**
- **Raw data rebuild** (maintenance only): `fastf1==3.8.3`, `pdfplumber==0.11.10`
- **Report PDF:** `Markdown==3.11`, `xhtml2pdf==0.2.29`
- **Phuong's experiment** (separate environment, `experiments/phuong/requirements.txt`): `numpy==2.3.5`, `scipy==1.16.3`, `scikit-learn==1.7.2`, `torch==2.15.0`, `xgboost==3.4.1`, plus `fastapi`, `uvicorn`, `httpx` and `soundfile` for the replay pilot

## 3 - Run

Run the notebooks in order, each one in a fresh kernel. In a notebook editor, select the environment above and use restart and run all. Or run this command in the active environment:

```text
python -X utf8 -m jupyter execute --timeout=3600 notebooks/00a_data_release.ipynb notebooks/00b_corner_checks.ipynb notebooks/01_eda.ipynb notebooks/02_Q1_teammates.ipynb notebooks/03a_Q2_identification.ipynb notebooks/04_Q3_race_winner.ipynb
```

- Keep this order - Q2 and Q3 read `style_laps.parquet` from Q1
- The command recreates the output files listed in section 4. Add `--inplace` to save the cell outputs
- The timeout is per cell in seconds - increase it for slow first downloads
- Notebook 03a downloads the trained Q2 network, so it needs access to it (see Q2 below). Training it again is optional
- In a restricted Windows profile, set `JUPYTER_CONFIG_DIR` and `JUPYTER_DATA_DIR` to writable folders under `.venv` before running
- See [data access and verification](data/README.md) for the input revision and recovery steps

### Q4: team radio (needs the private audio)

Q4 uses the order labels in `labels/radio_labels.csv`. It also needs the race audio, which is not in the pinned release. The audio is in a private team repository on Hugging Face, so ask the team for access. With access, run these from the repository root after notebook 00a. The voice step takes about 10 minutes and downloads its speaker model on first use.

```text
hf download maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio --repo-type dataset --include "radio_audio/*" --local-dir data/clean
python -X utf8 -m jupyter execute --timeout=900 notebooks/00c_radio_checks.ipynb
python -m src.q4_voice
python -X utf8 -m jupyter execute --timeout=900 notebooks/05_Q4_radio.ipynb
```

- `00c_radio_checks` lists the radio clips Q4 must drop (copied audio and impossible speech speed) in `radio_exclusions.csv`
- Without access to the audio, run 00a to 04 only

### Q2 raw telemetry comparison

- Notebook 03a passes its training and test lap IDs and candidate drivers to `src.q2_cnn`
- A separate PyTorch process reads the telemetry for each race, scores the 2025 laps with a 1D CNN and ranks the drivers
- The CNN comparison uses the test laps available to all three methods. The corner-feature tables keep their full sample
- **Default run:** downloads the network we trained once on the eligible 2021–2024 laps from [Hugging Face](https://huggingface.co/maxVinstappen/q2-cnn-weights). Ask the team for access and use the same `hf auth login` as for the dataset. Your computer still reads the raw telemetry and predicts every lap itself. The notebook checks the file hashes against `models/q2_cnn/expected.json` and stops if a reported percentage changes at 1 decimal
- **Train it again:** set `RETRAIN_CNN = True` in the settings cell. This trains 5 networks with seeds 42 to 46 and writes them to `data/processed/q2_cnn/retrained`. This needs no access to the shared network and does not overwrite it
- **Why we share the network:** training again on another computer can end slightly differently, even with the same seed. `models/q2_cnn/seed_runs.csv` shows how much the 5 networks differ
- **Test the script:** `python -m unittest tests.test_q2_cnn`
- **Check the run:** `data/processed/q2_cnn/coverage.csv` shows trace availability and `data/processed/q2_cnn_by_track.csv` has the breakdown by circuit. After retraining, each seed folder has its own `training_loss.csv`

## 4 - Follow the evidence

| Notebook | Question | Output under data/processed |
|---|---|---|
| [00a](notebooks/00a_data_release.ipynb) | Are the local files complete and unchanged? | input_inventory.csv |
| [00b](notebooks/00b_corner_checks.ipynb) | Which corner sessions can we use? | corner_audit.csv |
| [00c](notebooks/00c_radio_checks.ipynb) | Which radio clips can Q4 trust? | radio_exclusions.csv |
| [01](notebooks/01_eda.ipynb) | What changes across seasons and sources? | eda_seasons.csv |
| [02](notebooks/02_Q1_teammates.ipynb) | Q1: can we measure consistent teammate differences? | style_laps.parquet, q1_averaged_style.parquet and q1_*.csv |
| [03a](notebooks/03a_Q2_identification.ipynb) | Q2: can we name the driver from one lap? | q2_split.csv, q2_results*.csv and q2_cnn_*.csv |
| [04](notebooks/04_Q3_race_winner.ipynb) | Q3: can we predict the race winner, and does driver style help? | q3_features.csv, q3_results.csv and q3_predictions.csv |
| [05](notebooks/05_Q4_radio.ipynb) | Q4: do orders change driving, and does voice stress predict errors? | radio_orders, radio_order_laps and radio_traits (parquet) |

- Figures go to `report/figures/`. The notebooks contain the interpretation and limitations
- 00c and 05 need the private race audio (see section 3)
- The forecast pilot and the final report build are separate team deliverables

### Evidence notebooks (outside the numbered run)

These two keep the evidence behind numbers we quote in the report. They are not part of the run order.

- [`notebooks/check/corner_telemetry.ipynb`](notebooks/check/corner_telemetry.ipynb) - the tests of `src/corners.py` (are the cuts right, what is missing, what was repaired). It reads the pinned corner files
- [`notebooks/check/raw_data_collection.ipynb`](notebooks/check/raw_data_collection.ipynb) - the original collection report. It needs the raw downloads, so it is a record and cannot be re-run without them
- Rebuilding the clean tables from the original sources uses `src/`, `requirements.txt`, external services and raw inputs in a separate workspace. It can change the clean tables, so do not run it on the pinned release

## 5 - Repository map

```text
Whos-Driving/
├── notebooks/                    # Numbered analysis notebooks (run in order, section 4)
│   ├── 00a_data_release.ipynb      # Verify or restore the pinned data release
│   ├── 00b_corner_checks.ipynb     # Check the 251 corner sessions
│   ├── 00c_radio_checks.ipynb      # Radio clips Q4 must drop (needs the private audio)
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_Q1_teammates.ipynb       # Q1: driving style between teammates
│   ├── 03a_Q2_identification.ipynb # Q2: name the driver from one lap
│   ├── 04_Q3_race_winner.ipynb     # Q3: predict the race winner
│   ├── 05_Q4_radio.ipynb           # Q4: team radio orders and voice stress
│   ├── snapshot_revision.txt       # The one place the data revision is written
│   ├── check/                      # Evidence notebooks, outside the run order
│   │   ├── corner_telemetry.ipynb    # Tests of src/corners.py
│   │   └── raw_data_collection.ipynb # Original collection report (needs raw data)
│   └── figures/sources/            # Source screenshots used by the collection report
├── src/                          # Code the notebooks call
│   ├── corners.py                  # Cut each lap into corners
│   ├── q2_cnn.py                   # Q2 1D CNN, run in its own process
│   ├── q4_radio.py                 # Q4: match radio clips to race laps
│   ├── q4_voice.py                 # Q4: voice measurements (needs the private audio)
│   ├── data/                       # Downloaders for the raw sources (maintenance only)
│   │   ├── jolpica.py                # Calendar, results, grids, standings
│   │   ├── openf1.py                 # OpenF1 laps, stints, weather, telemetry (2023+)
│   │   ├── fastf1_mirror.py          # 2021-2022 timing and telemetry
│   │   ├── tracinginsights.py        # 2020 telemetry
│   │   ├── fia_docs.py               # FIA event documents
│   │   ├── fia_upgrades.py           # Declared car upgrades from FIA PDFs
│   │   ├── radio_fill.py             # Team radio transcripts
│   │   ├── external.py, compare.py   # Community datasets and agreement checks
│   │   └── common.py, http.py, progress.py, coverage.py, health.py  # Shared helpers
│   └── processing/                 # Raw to clean tables (maintenance only)
│       ├── build.py                  # Build data/clean from data/raw
│       ├── tables.py                 # Clean tables except telemetry
│       ├── telemetry.py              # Compact car telemetry, one file per session
│       ├── radio_audio.py            # Radio audio folders, checked
│       └── common.py                 # Shared helpers
├── models/q2_cnn/                # Reported Q2 scores and hashes of the trained network
├── tests/                        # test_q2_cnn.py
├── labels/
│   └── radio_labels.csv            # Radio order labels for Q4
├── data/                         # README.md and processed/q2_split.csv are tracked
│   ├── README.md                   # Data access, verification and recovery
│   ├── processed/                  # Notebook outputs (not in Git, except q2_split.csv)
│   └── clean/                      # The restored release (not in Git)
├── experiments/
│   └── phuong/                   # Chronological benchmark and replay pilot (section 6)
│       ├── src/                    # Benchmark, forecast, pilot and report code
│       ├── tests/                  # test_project.py
│       ├── results/                # Saved scores and charts
│       └── requirements.txt        # Its own pins (older numpy and scipy)
├── report/
│   └── figures/                  # Figures written by the notebooks
├── requirements.txt              # The one requirements file
├── LICENSE                       # MIT (code)
└── README.md                     # This file
```

## 6 - Optional chronological benchmark and replay pilot

[Phuong's experiment](experiments/phuong) tests driver identification on later races in the same season. It uses a different split, model settings and feature set from notebook 03a. It leaves the numbered notebooks and their outputs unchanged.

From the repository root, use a separate Python 3.13 environment with the cleaned data from notebook 00a. Set `F1_CLEAN` to use another local clean directory. The benchmark reads race telemetry and tables for 2023-2025.

```bash
python -m pip install -r experiments/phuong/requirements.txt
python experiments/phuong/src/run.py
python experiments/phuong/tests/test_project.py
```

The final eight rounds of each season are held out. Each of the 23 races with usable laps has equal weight. The [1D CNN](experiments/phuong/results/identification.png) averaged 76.7% accuracy among known drivers and 87.0% between known teammates on the original team snapshot. The [score table](experiments/phuong/results/identification.csv) includes the all-driver result and race bootstrap intervals. Car and sensor differences may contribute to recognition. [Feature importance](experiments/phuong/results/importance.png) measures the effect of shuffling one input at a time for XGBoost.

For the optional historical forecast and radio pilot, supply the private race MP3s under the clean directory and set `F1_RADIO_REVIEW` to the experiment's private transcript review CSV with columns `session_id,audio_file,order,reviewed`. This separate review is specific to the pilot. The [48-race comparison](experiments/phuong/results/forecast_metrics.csv) found no clear forecast improvement from adding driving style. The [per-race chart](experiments/phuong/results/podium_change.png) shows changes in podium Brier score. Negative values favor adding style.

```bash
python experiments/phuong/src/run.py --full
python experiments/phuong/tests/test_project.py
python experiments/phuong/src/pilot.py 2025_24_R --model style
python -m uvicorn pilot:app --app-dir experiments/phuong/src
```

The full run builds `experiments/phuong/outputs/report.html` for local use. Training caches, model weights, individual records and the interactive report stay outside Git.

## 7 - Data sources, licences and privacy

### Data sources

No single source covers every season, so the release combines several public ones and keeps a source label on every lap.

| Source | Seasons | What it gives us |
|---|---|---|
| [Jolpica-F1 API](https://api.jolpi.ca/ergast/f1) | 2020 to 2026 | Calendar, starting grid and results |
| [TracingInsights](https://github.com/TracingInsights/) | 2020 | Lap times and car telemetry |
| [FastF1 live-timing mirror](https://livetiming-mirror.fastf1.dev/static/) | 2021 to 2022 | Lap times, car telemetry and position |
| [OpenF1 API](https://api.openf1.org/v1) | 2023 to 2026 | Laps, tyre stints, weather and car telemetry |
| Published team radio (OpenF1 and Hugging Face) | 2020 to 2026 | Audio clips and transcripts |
| [FIA documents](https://www.fia.com) | 2024 to 2026 | Declared car upgrades |

- **Team release:** [Who's Driving F1 Dataset, Cleaned](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned), pinned to revision `18b9f566daff499adf7b0a60e1296fafbdae26f5` (gated, so request access). It holds 423,923 laps, and notebook 00a checks all 1,032 input files against a stored SHA-256 fingerprint
- **Radio audio:** kept in a separate private repository (`maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio`) and not part of the release
- **Labels:** `labels/radio_labels.csv` is in this repository
- See [data access and verification](data/README.md) for recovery steps and known exclusions

### Licences and privacy

- **Code:** MIT licence (see [LICENSE](LICENSE))
- **Data:** the cleaned release is under CC BY-NC-SA 4.0, as its release card states. Follow the source licences listed in [data/README.md](data/README.md)
- **Pinned revision:** the data revision is written once, in `notebooks/snapshot_revision.txt`. Notebook 00a checks every file against a stored SHA-256 fingerprint, so everyone works from the same data
- **Private material:** the radio audio, access tokens and credentials stay private. Do not publish private data, audio, credentials or team notes

## 8 - Contributors

| Name | Main task | Reviews |
|---|---|---|
| Le Huy Tam (leader) | Project setup; Q2: closest-profile and XGBoost model; finalize repository structure and merges | Q1: simplify, create vector style feature; Q3: checks for leakage; Report: rewrite motivation and problem definition; EDA: thorough read through code and output figures |
| Nguyen Hong Khanh | Finalize pipeline; data collection and cleaning; split laps to corners; EDA; Q4 radio; dashboard | Q1 and Q2: charts, relative paths, conclusions; Q4: label checks, multiple-test correction, survival table, earlier-race traits, wording |
| Nguyen The Minh Duc | Q1: teammate analysis; design presentation slides | EDA: input checks, Q1 funnel, stricter teammate check, numbered tables |
| Do Viet Phuong | Q2: 1D CNN on raw traces; bonus experiment with chronological benchmark, podium simulation and replay tool | Slide: recheck numbers from outputs, proof-read slides |
| Nguyen Trong Nhan | Q3: develop race-winner model (pole sitter, grid, team pace and style); 1st draft report | Q2: CNN run, new-team check, conclusion |
