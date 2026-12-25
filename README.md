# Who's Driving?

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 | **Team:** maxVINstappen | **Repository:** https://github.com/tamhuylelht-coder/Whos-Driving

## 1 - Research questions

Comparing teammates reduces differences between cars. Setup, traffic and strategy can still influence the result.

- **Q1. Style.** Do drivers show a measurable, consistent style (braking point, minimum corner speed, throttle return, gear) when they share a car?
- **Q2. Identification.** Can a model name the driver from one anonymous lap? We compare four corner-feature methods (closest profile, XGBoost, logistic regression, random forest) with a 1D CNN on raw traces. The honest reading is that the CNN recognises a **driver in a car**, because part of what it learns is the car (section 8.3 of the notebook tests this).
- **Q3. Prediction.** Does driving style, added to grid position and team pace, predict the race winner better than grid and team alone?
- **Q4. Team radio.** Do pit-wall orders change driving, and does stress in the voice predict errors?

## 2 - Install

- Use Python 3.13, with about 5.13 GB (decimal, 4.78 GiB as Windows shows it) of free space for the data release, plus space for the environment and outputs
- Request access to the [cleaned dataset](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) and sign in once before the first download
- The project uses these Hugging Face repositories. The main run downloads only the first one and the shared CNN weights; notebook 06 downloads the reference outputs

| Dataset | What it holds | Access |
|---|---|---|
| [Cleaned](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) | Tables, telemetry and corner files that the notebooks read | Public page, access on request |
| [Raw](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw) | Files as collected, before cleaning, without audio | Private, team only |
| [Raw-Audio](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio) | Team radio MP3 files and order labels, for Q4 | Private, team only |
| [Processed](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Processed) | Our reference output tables, for notebook 06 | Private, team only |
| [q2-cnn-weights](https://huggingface.co/maxVinstappen/q2-cnn-weights) and [q2-experiments-weights](https://huggingface.co/maxVinstappen/q2-experiments-weights) | The trained Q2 CNNs for notebooks 03a and 03b | Private, team only |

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
- **Data handling:** `numpy==2.5.5`, `pandas==2.3.3`, `pyarrow==26.0.0` (the version that wrote the release, so rebuilt files get the same SHA-256), `scipy==1.18.1`, `tabulate==0.10.0`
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

## 3 - Reproduce our results

This is the complete run, from the raw files to the check against our results. It rebuilds the clean data, so it tests the cleaning too. It needs about 100 GB of free disk and several hours, most of it the 12 GB download and the 1-hour build.

### Before you start

- Use Python 3.13 and a fresh clone. `data/clean`, `data/processed` and `data/cache` must not exist yet
- Ask for access to the Hugging Face repositories in section 2: Raw, Raw-Audio, Processed and the two weights repositories
- Set `PYTHONUTF8=1` in the terminal first (PowerShell: `$env:PYTHONUTF8 = "1"`). Without it, Windows saves apostrophes as garbled text

### Steps

**Step 1 - Create the environment.** Gives the pinned packages (pyarrow 26.0.0, torch 2.15.0):

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
```

**Step 2 - Sign in to Hugging Face.** Gives access to the private repositories:

```text
hf auth login
```

**Step 3 - Download the raw files** (12 GB) into `data/raw/`:

```text
hf download maxVinstappen/Whos-Driving-F1-Dataset-Raw --repo-type dataset --local-dir data/raw
```

**Step 4 - Download the radio audio** (4.9 GB, needed for Q4) into `data/raw/radio_audio/`:

```text
hf download maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio --repo-type dataset --include "radio_audio/*" --local-dir data/raw
```

**Step 5 - Read the FIA upgrade documents.** The build stops without this. Gives `data/processed/fia_upgrades.parquet`:

```text
python -m src.data.fia_upgrades
```

**Step 6 - Build the clean data** (about 1 hour). Gives `data/clean/`, with the radio audio linked in:

```text
python -m src.processing.build
```

**Step 7 - Cut the laps into corners.** Gives `data/processed/corner_telemetry/` and `corner_sessions.csv`:

```text
python -m src.corners --out-dir data/processed
```

**Step 8 - Check the clean data against the release.** Notebook 00a compares all 1,032 input files by SHA-256 and writes `data/processed/input_inventory.csv`:

```text
python -X utf8 -m jupyter execute --timeout=3600 notebooks/00a_data_release.ipynb
```

- It should report all 1,032 files verified. Our rebuild matched 1,031 of them byte for byte. The one that differs is `corner_sessions.csv`, which lists one more skipped session (2025_17_Q, which has no laps). 00a replaces it with the release copy
- If 00a downloads many files, the rebuild differs from the release. Check that `pyarrow` is 26.0.0

**Step 9 - Run the analysis notebooks** (Q1 to Q3). Run each notebook in a fresh kernel, in this order, because Q2 and Q3 read `style_laps.parquet` from Q1. Gives the Q1 to Q3 tables in `data/processed/` and the figures in `report/figures/`:

```text
python -X utf8 -m jupyter execute --timeout=3600 notebooks/00b_corner_checks.ipynb notebooks/01_eda.ipynb notebooks/02_Q1_teammates.ipynb notebooks/03a_Q2_identification.ipynb notebooks/03b_Q2_split_experiments.ipynb notebooks/04_Q3_race_winner.ipynb
```

**Step 10 - Run the Q4 team radio analysis.** Gives `radio_exclusions.csv`, the Q4 tables and the private voice files. The voice step takes about 10 minutes, prints nothing until the end and downloads a 28 MB speaker model on first use:

```text
python -X utf8 -m jupyter execute --timeout=900 notebooks/00c_radio_checks.ipynb
python -m src.q4_voice
python -X utf8 -m jupyter execute --timeout=900 notebooks/05_Q4_radio.ipynb
```

**Step 11 - Compare with our results.** Notebook 06 downloads our reference outputs into `data/reference/` and passes or fails every table:

```text
python -X utf8 -m jupyter execute --timeout=900 notebooks/06_check_reproduction.ipynb
```

### Check the result

Notebook 06 downloads our reference outputs into `data/reference/` and compares them with your `data/processed/`.

- Tables that do not depend on the computer must match exactly. XGBoost and CNN accuracies may differ by at most 2 points
- Notebooks 03a and 03b score our shared CNN weights, after checking their SHA-256, so the CNN numbers should not differ at all. Set `RETRAIN_CNN = True` in a notebook to train the CNN again (about 10 to 15 minutes, and the result changes slightly with the machine)
- Without `--inplace`, a notebook runs but is not saved, so a run that ends without an error has passed. 06 stops with an error that names the table if a result differs. To see its summary, run it in a notebook editor and do not save it
- Figures and numbers that a notebook only prints are not compared. The figures in `report/figures/` are tracked in Git, so `git status report/figures` shows which ones changed
- The same values can be stored with a different pyarrow version in the file footer. We compare values, so that does not count as a difference

### What to expect

- 03a names the driver in 8,113 of 13,755 test laps (59.0%)
- 03b gives 74.4% for the 1D CNN
- Q4 finds `"push"` calls 0.139 s faster than the teammate (152 calls, Holm p = 0.006)
- 06 ends with "All 26 tables agree with the reference"

### Troubleshooting

- A slow first download: raise `--timeout` (seconds per cell)
- In a restricted Windows profile, set `JUPYTER_CONFIG_DIR` and `JUPYTER_DATA_DIR` to writable folders under `.venv`
- On macOS or Linux, activate with `source .venv/bin/activate`
- See [data access and verification](data/README.md) for the input revision and recovery steps

## 4 - Follow the evidence

| Notebook | Question | Output under data/processed |
|---|---|---|
| [00a](notebooks/00a_data_release.ipynb) | Are the local files complete and unchanged? | input_inventory.csv |
| [00b](notebooks/00b_corner_checks.ipynb) | Which corner sessions can we use? | corner_audit.csv |
| [00c](notebooks/00c_radio_checks.ipynb) | Which radio clips can Q4 trust? | radio_exclusions.csv |
| [01](notebooks/01_eda.ipynb) | What changes across seasons and sources? | eda_seasons.csv |
| [02](notebooks/02_Q1_teammates.ipynb) | Q1: can we measure consistent teammate differences? | style_laps.parquet, q1_averaged_style.parquet and q1_*.csv |
| [03a](notebooks/03a_Q2_identification.ipynb) | Q2: can we name the driver from one lap? | q2_split.csv, q2_results*.csv and q2_cnn_*.csv |
| [03b](notebooks/03b_Q2_split_experiments.ipynb) | Q2: can we name the driver in later races of the same season? | q2_experiments/ |
| [04](notebooks/04_Q3_race_winner.ipynb) | Q3: can we predict the race winner, and does driver style help? | q3_features.csv, q3_results.csv and q3_predictions.csv |
| [05](notebooks/05_Q4_radio.ipynb) | Q4: do orders change driving, and does voice stress predict errors? | radio_orders, radio_order_laps and radio_traits (parquet) |
| [06](notebooks/06_check_reproduction.ipynb) | Does this computer reproduce our results? | nothing (writes `data/reference/`) |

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
│   ├── 03b_Q2_split_experiments.ipynb # Q2: later races of the same season
│   ├── 04_Q3_race_winner.ipynb     # Q3: predict the race winner
│   ├── 05_Q4_radio.ipynb           # Q4: team radio orders and voice stress
│   ├── 06_check_reproduction.ipynb # Compare data/processed with our reference outputs
│   ├── snapshot_revision.txt       # The one place the data revision is written
│   ├── check/                      # Evidence notebooks, outside the run order
│   │   ├── corner_telemetry.ipynb    # Tests of src/corners.py
│   │   └── raw_data_collection.ipynb # Original collection report (needs raw data)
│   └── figures/sources/            # Source screenshots used by the collection report
├── tests/q2_experiments/         # Unit tests for src/q2_experiments
├── src/                          # Code the notebooks call
│   ├── corners.py                  # Cut each lap into corners
│   ├── q2_cnn.py                   # Q2 1D CNN, run in its own process
│   ├── q2_experiments/             # Q2 within-season split (notebook 03b): features, identify, cnn, sensitivity, common, run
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
├── labels/
│   └── radio_labels.csv            # Radio order labels for Q4
├── data/                         # Only README.md is tracked
│   ├── README.md                   # Data access, verification and recovery
│   ├── processed/                  # Notebook outputs (not in Git)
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

## 6 - Within-season identification and optional replay pilot

Notebook [03b](notebooks/03b_Q2_split_experiments.ipynb) tests driver identification on later races in the same season (Phuong's experiment). It uses a different split, model settings and feature set from notebook 03a. Its code is in `src/q2_experiments/` and its outputs go to `data/processed/q2_experiments/`. To run its tests: `python -m unittest tests.q2_experiments.test_project`.

The forecast, radio and replay pilot below stay in [experiments/phuong](experiments/phuong).

The pilot uses a separate Python 3.13 environment and the cleaned data from notebook 00a. Set `F1_CLEAN` to use another local clean directory.

```bash
python -m pip install -r experiments/phuong/requirements.txt
```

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