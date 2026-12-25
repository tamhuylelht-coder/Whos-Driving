# Who's Driving?

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 | **Team:** maxVINstappen | **Repository:** https://github.com/tamhuylelht-coder/Whos-Driving

## 1 - Research questions

Comparing teammates reduces differences between cars. Setup, traffic and strategy can still influence the result.

- **Q1. Style.** Do drivers show a measurable, consistent style (braking point, minimum corner speed, throttle return, gear) when they share a car?
- **Q2. Identification.** Can a model name the driver from one anonymous lap? We compare four corner-feature methods (closest profile, XGBoost, logistic regression, random forest) with a 1D CNN on raw traces. The honest reading is that the CNN recognises a **driver in a car**, because part of what it learns is the car (section 8.3 of the notebook tests this).
- **Q3. Prediction.** Does driving style, added to grid position and team pace, predict the race winner better than grid and team alone?
- **Q4. Team radio.** Do pit-wall orders change driving, and does stress in the voice predict errors?

## 2 - Set up

**Python 3.13** is needed. From the root of the repository:

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
hf auth login
```

- On macOS or Linux, activate with `source .venv/bin/activate` and skip the `PYTHONUTF8` line
- Set `PYTHONUTF8` again in every new Windows terminal. Without it, some characters are read wrongly
- `hf auth login` asks for a Hugging Face read token. Use an account that has access to the repositories below

| Hugging Face repository | What it holds | Size | Needed for | Access |
|---|---|---|---|---|
| [Cleaned](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) | Tables, telemetry and corner files that the notebooks read | 5.1 GB | Every run | On request |
| [q2-cnn-weights](https://huggingface.co/maxVinstappen/q2-cnn-weights), [q2-experiments-weights](https://huggingface.co/maxVinstappen/q2-experiments-weights) | The trained CNNs of Q2 | under 1 MB | 03a and 03b | Private, ask the team |
| [Processed](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Processed) | Our own output tables, as the reference | 20 MB | 06 | Private, ask the team |
| [Raw-Audio](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio) | 29,826 team radio clips (MP3) | 4.9 GB | Q4, and the rebuild from raw data | Private, ask the team |
| [Raw](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Raw) | Files as collected, before cleaning | 12 GB | The rebuild from raw data | Private, ask the team |

### Dependencies

All versions are pinned with `==` in `requirements.txt`, for Python 3.13.

**Core**
- **Data handling:** `numpy==2.5.5`, `pandas==2.3.3`, `pyarrow==26.0.0`, `scipy==1.18.1`, `tabulate==0.10.0`
- **Modelling:** `scikit-learn==1.10.0`, `xgboost==3.4.1`, `statsmodels==0.15.0`
- **Neural network (Q2 CNN):** `torch==2.15.0`
- **Visualisation:** `matplotlib==3.11.2`
- **Notebooks:** `ipykernel==7.4.0`, `ipython==9.19.1`, `nbclient==0.11.0`, `nbformat==5.11.1`, `jupyter-core==5.9.1`
- **Data access:** `huggingface_hub==2.7.0`, `requests==2.34.2`

**Q4 voice measurements (only needed with the private audio)**
- `praat-parselmouth==0.4.7`, `sherpa-onnx==2.0.4`, `faster-whisper==1.2.1`, `av==15.1.0`

**Optional**
- **Raw data rebuild:** `fastf1==3.8.3`, `pdfplumber==0.11.10`
- **Report PDF:** `Markdown==3.11`, `xhtml2pdf==0.2.29`
- **Phuong's experiment** (separate environment, `experiments/phuong/requirements.txt`): `numpy==2.3.5`, `scipy==1.16.3`, `scikit-learn==1.7.2`, `torch==2.15.0`, `xgboost==3.4.1`, plus `fastapi`, `uvicorn`, `httpx` and `soundfile` for the replay pilot

## 3 - Reproduce our results

This is the complete run, from our saved raw files to the check against our results. It also repeats the cleaning. Run every command from the root of the repository, in the environment of section 2.

| Download | Free space | Time |
|---|---|---|
| 17 GB (12 GB raw files, 4.9 GB radio clips) | about 25 GB, plus a few GB for the environment | steps 1 to 4 took about 25 minutes on our laptop, without the downloads |

**Start clean.** Some steps reuse files that already exist: `src.corners`, `src.q4_voice`, the telemetry build and notebooks 02, 03b and 05. For a full rerun, `data/clean`, `data/processed` and `data/cache` must not exist yet.

### Step 1 - Download the raw files

The raw files (12 GB) go to `data/raw/`, and the radio clips (4.9 GB, needed for Q4) to `data/raw/radio_audio/`:

```text
hf download maxVinstappen/Whos-Driving-F1-Dataset-Raw --repo-type dataset --local-dir data/raw
hf download maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio --repo-type dataset --include "radio_audio/*" --local-dir data/raw
```

### Step 2 - Rebuild the cleaned data

```text
python -m src.data.fia_upgrades
python -m src.processing.build
python -m src.corners
```

| Command | Writes | Time |
|---|---|---|
| `src.data.fia_upgrades` | The car upgrade tables that the build reads (the build stops without them) | 1 min |
| `src.processing.build` | `data/clean/`, with the radio clips linked into `data/clean/radio_audio/` | 7 min, but one of our runs took almost 1 hour |
| `src.corners` | `data/processed/corner_telemetry/` and `corner_sessions.csv` | 2 min |

- Keep this order, and run it before notebook 00a. After 00a, `src.corners` refuses to overwrite the checked files
- Keep `pyarrow` at 26.0.0. Another version writes the same values but different bytes, so the check in step 3 would replace every rebuilt file

### Step 3 - Check the data

```text
python -m jupyter execute --timeout=3600 notebooks/00a_data_release.ipynb --inplace
```

Notebook 00a compares all 1,032 input files with the release by SHA-256 and downloads each one that is missing or different. Section 2.2 of the notebook ends with the count, which should be:

```text
1,032 verified inputs, 1 downloaded this run
```

- The 1 file is `corner_sessions.csv`: the current code also lists 2025_17_Q, a session without laps, and the release does not. The other 1,031 files are identical to the release. A larger number means that the rebuild differs

### Step 4 - Run the analysis (Q1 to Q3)

Run each notebook in a fresh kernel, in this order, because Q2 and Q3 read `style_laps.parquet` from Q1. The results go to `data/processed/` and the figures to `report/figures/`:

```text
python -m jupyter execute --timeout=3600 notebooks/00b_corner_checks.ipynb notebooks/01_eda.ipynb notebooks/02_Q1_teammates.ipynb notebooks/03a_Q2_identification.ipynb notebooks/03b_Q2_split_experiments.ipynb notebooks/04_Q3_race_winner.ipynb
```

- 03a and 03b score the test laps with our trained CNNs, after checking their SHA-256. Without access to the weights, set `RETRAIN_CNN = True` in both notebooks. Training 03a takes 10 to 15 minutes, and the CNN scores then change by a few points

### Step 5 - Run the Q4 team radio analysis

The radio clips are already in place after step 1:

```text
python -m jupyter execute --timeout=900 notebooks/00c_radio_checks.ipynb
python -m src.q4_voice
python -m jupyter execute --timeout=900 notebooks/05_Q4_radio.ipynb
```

- `src.q4_voice` takes 5 to 10 minutes and shows no progress. It downloads a 28 MB speaker model on its first run
- `q4_speech.parquet` and `q4_voice.parquet` hold voice measurements of real people. Keep them private

### Step 6 - Compare with our results

```text
python -m jupyter execute --timeout=900 notebooks/06_check_reproduction.ipynb --inplace
```

Notebook 06 downloads our output tables to `data/reference/` and compares them with yours. It ends with `All 26 tables agree with the reference`, or stops and names the tables that differ. Without Q4 it checks 21 tables.

- Tables that do not depend on the computer must match exactly. XGBoost and CNN accuracies may differ by at most 2 points. If you trained the CNNs again, their tables can fail
- Figures and numbers that a notebook only prints are not compared. Use `git status report/figures` to see which figures changed
- The same values can be stored with another pyarrow version in the file footer. We compare values, so that is not a difference

The main numbers to expect:

| Notebook | Result |
|---|---|
| 02 | 75 of 168 teammate comparisons show a consistent gap |
| 03a | The CNN names 8,113 of 13,755 laps (59.0%), and 81.6% are in its top 3 |
| 03b | The CNN names 74.4% within a season, and the right one of two teammates 87.3% |
| 04 | With style the model names 14 of 24 winners, without it 12, and the pole sitter wins 16 |
| 05 | After "push", drivers gain 0.139 s a lap on their teammate (152 calls, Holm p = 0.006) |

### If something goes wrong

- **`Missing or changed input`** in 00a: get access to the cleaned dataset, run `hf auth login` and run 00a again
- **`Refusing to write into data/processed/`** from `src.corners`: 00a has already run. Rebuild in a fresh copy of the repository
- **A cell runs out of time** on a slow connection: raise `--timeout`, in seconds per cell
- **Git shows changed files** after a run: the notebooks redraw the charts in `report/figures/`, and `--inplace` saves the outputs of 00a and 06. `git restore report/figures notebooks` brings back the saved versions, and also undoes your own changes there
- **Jupyter cannot write its settings** in a restricted Windows profile: set `JUPYTER_CONFIG_DIR` and `JUPYTER_DATA_DIR` to folders under `.venv`

To open a notebook in an editor instead, choose the same environment and use restart and run all. See [data access and verification](data/README.md) for the input revision and known exclusions.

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
| [05](notebooks/05_Q4_radio.ipynb) | Q4: do orders change driving, and does voice stress predict errors? | radio_orders, radio_order_laps, radio_traits and q4_lap_driving (parquet) |
| [06](notebooks/06_check_reproduction.ipynb) | Do these outputs agree with our reference? | none, it reads data/reference/ |

- Figures go to `report/figures/`. The notebooks contain the interpretation and limitations
- 00c and 05 need the private race audio (see section 3, step 5)
- The forecast pilot and the final report build are separate team deliverables

### Q2 raw telemetry comparison

- Notebook 03a passes its training and test lap IDs and candidate drivers to `src.q2_cnn`
- By default the module checks the shared weights and scores the 2025 laps. With `RETRAIN_CNN = True`, a separate PyTorch process first fits the 1D CNN on the eligible 2021-2024 laps
- The CNN comparison uses the test laps available to all three methods. The corner-feature tables keep their full sample
- Check `data/processed/q2_cnn/coverage.csv` for trace availability. `data/processed/q2_cnn_by_track.csv` has the breakdown by circuit

### Dashboard

The [dashboard](dashboard/README.md) shows the results of Q1 to Q4 on one interactive web page. It reads small prepared tables in `dashboard/data/`, so it needs neither the dataset nor a Hugging Face login. It has its own environment:

```text
python -m venv dashboard/.venv
dashboard/.venv/Scripts/python -m pip install -r dashboard/requirements.txt
dashboard/.venv/Scripts/python -m streamlit run dashboard/app.py
```

On macOS or Linux, use `dashboard/.venv/bin/python`. The page opens at http://localhost:8501. The [dashboard README](dashboard/README.md) explains the views, the tests and how to rebuild its tables after a rerun.

### Evidence notebooks (outside the numbered run)

These two keep the evidence behind numbers we quote in the report. They are not part of the run order.

- [`notebooks/check/corner_telemetry.ipynb`](notebooks/check/corner_telemetry.ipynb) - the tests of `src/corners.py` (are the cuts right, what is missing, what was repaired). It reads the pinned corner files
- [`notebooks/check/raw_data_collection.ipynb`](notebooks/check/raw_data_collection.ipynb) - the original collection report. It needs the raw downloads, so it is a record and cannot be re-run without them
- Collecting the raw files again from the original websites is not part of a rerun: the sources change, so the result would differ. Step 1 of section 3 starts from our saved raw files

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
│   ├── 06_check_reproduction.ipynb # Compare the outputs with our reference
│   ├── snapshot_files.csv          # The 1,032 input files with their SHA-256
│   ├── snapshot_revision.txt       # The one place the data revision is written
│   ├── check/                      # Evidence notebooks, outside the run order
│   │   ├── corner_telemetry.ipynb    # Tests of src/corners.py
│   │   └── raw_data_collection.ipynb # Original collection report (needs raw data)
│   └── figures/sources/            # Source screenshots used by the collection report
├── tests/                        # Unit tests
│   ├── test_q2_cnn.py              # Tests of src/q2_cnn.py
│   └── q2_experiments/             # Tests of src/q2_experiments
├── models/q2_cnn/                # Hashes and scores of the shared Q2 CNN (weights are on Hugging Face)
├── src/                          # Code the notebooks call
│   ├── corners.py                  # Cut each lap into corners
│   ├── q2_cnn.py                   # Q2 1D CNN, run in its own process
│   ├── q2_experiments/             # Q2 within-season split (notebook 03b): features, identify, cnn, sensitivity, common, run
│   ├── q4_radio.py                 # Q4: match radio clips to race laps
│   ├── q4_voice.py                 # Q4: voice measurements (needs the private audio)
│   ├── data/                       # Downloaders for the raw sources (not part of a rerun)
│   │   ├── jolpica.py                # Calendar, results, grids, standings
│   │   ├── openf1.py                 # OpenF1 laps, stints, weather, telemetry (2023+)
│   │   ├── fastf1_mirror.py          # 2021-2022 timing and telemetry
│   │   ├── tracinginsights.py        # 2020 telemetry
│   │   ├── fia_docs.py               # FIA event documents
│   │   ├── fia_upgrades.py           # Declared car upgrades from FIA PDFs (used in step 1)
│   │   ├── radio_fill.py             # Team radio transcripts
│   │   ├── external.py, compare.py   # Community datasets and agreement checks
│   │   └── common.py, http.py, progress.py, coverage.py, health.py  # Shared helpers
│   └── processing/                 # Raw to clean tables (section 3, step 1)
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
├── dashboard/                    # Interactive web page with the results (its own README has the full map)
│   ├── app.py                      # Starts the app
│   ├── frontend/                   # The page: HTML, CSS and JavaScript
│   ├── backend/                    # Reads the tables, and the scripts that build them
│   ├── data/                       # Small prepared tables
│   ├── static/                     # Driver photos and corner speeds
│   ├── tests/                      # test_dashboard.py
│   ├── requirements.txt            # Its own pins
│   └── README.md                   # Views, file map, tests and credits
├── experiments/
│   └── phuong/                   # Chronological benchmark and replay pilot (section 6)
│       ├── src/                    # Benchmark, forecast, pilot and report code
│       ├── tests/                  # test_project.py
│       ├── results/                # Saved scores and charts
│       └── requirements.txt        # Its own pins (older numpy and scipy)
├── report/
│   └── figures/                  # Figures written by the notebooks
├── requirements.txt              # The one requirements file
├── LICENSE                       # MIT for the code, and the licences of data, photos and car drawing
└── README.md                     # This file
```

## 6 - Within-season identification and optional replay pilot

Notebook [03b](notebooks/03b_Q2_split_experiments.ipynb) tests driver identification on later races in the same season (Phuong's experiment). It uses a different split, model settings and feature set from notebook 03a. Its code is in `src/q2_experiments/` and its outputs go to `data/processed/q2_experiments/`. To run its tests: `python -m unittest tests.q2_experiments.test_project`. The tests of the CNN in notebook 03a: `python -m unittest tests.test_q2_cnn`.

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

- **Code:** MIT licence, including the dashboard code (see [LICENSE](LICENSE))
- **Dashboard files:** the prepared tables and corner speeds are under CC BY-NC-SA 4.0, the car drawing under CC BY 4.0, and each driver photo under its own free licence (see [photo credits](dashboard/data/photo_credits.csv))
- **Data:** the cleaned release is under CC BY-NC-SA 4.0, as its release card states. Follow the source licences listed in [data/README.md](data/README.md)
- **Pinned revision:** the data revision is written once, in `notebooks/snapshot_revision.txt`. Notebook 00a checks every file against a stored SHA-256 fingerprint, so everyone works from the same data
- **Private material:** the radio audio, access tokens and credentials stay private. Do not publish private data, audio, credentials or team notes

## 8 - Contributors

| Name | Main task | Reviews |
|---|---|---|
| Le Huy Tam (leader) | Project setup; Q2: closest-profile and XGBoost model; finalize repository structure and merges; helped build the core component of the dashboard | Q1: simplify, create vector style feature; Q3: checks for leakage; Report: rewrite motivation and problem definition; EDA: thorough read through code and output figures |
| Nguyen Hong Khanh | Finalize pipeline; data collection and cleaning; split laps to corners; EDA; Q4 radio; dashboard | Q1 and Q2: charts, relative paths, conclusions; Q4: label checks, multiple-test correction, survival table, earlier-race traits, wording |
| Nguyen The Minh Duc | Q1: teammate analysis; design presentation slides | EDA: input checks, Q1 funnel, stricter teammate check, numbered tables |
| Do Viet Phuong | Q2: 1D CNN on raw traces; bonus experiment with chronological benchmark, podium simulation and replay tool | Slide: recheck numbers from outputs, proof-read slides |
| Nguyen Trong Nhan | Q3: develop race-winner model (pole sitter, grid, team pace and style); 1st draft report | Q2: CNN run, new-team check, conclusion |