# Who's Driving?

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 | **Team:** maxVINstappen | **Repository:** https://github.com/tamhuylelht-coder/Whos-Driving

## 1. RESEARCH QUESTIONS

Comparing teammates reduces differences between cars. Setup, traffic and strategy can still influence the result.

- **Q1. Style.** Do drivers show a measurable, consistent style (braking point, minimum corner speed, throttle application) in identical cars?
- **Q2. Identification.** Can a model name the driver from one anonymous lap? Engineered features (logistic regression, random forest, XGBoost) vs a 1D-CNN on raw traces.
- **Q3. Prediction.** Does driving style, added to grid position and team pace, predict race outcomes better than grid and team alone?
- **Q4. Team radio.** Do pit-wall orders change driving, and does stress in the voice predict errors?

## 2 - Run the analysis

- Use Python 3.13 from the project folder with about 5.13 GB for the release plus space for the environment, staging and outputs
- Request access to the [cleaned dataset](https://huggingface.co/datasets/khnhnghyn/Whos-Driving-F1-Dataset-Cleaned) and sign in once before the first download
- Use a private read token in the login prompt only - skip login if every input already matches the inventory

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
hf auth login
```

- On macOS or Linux activate with `source .venv/bin/activate`
- Select this environment in a notebook editor and restart and run all cells in each notebook in order, or run this command in the active environment

```text
python -X utf8 -m jupyter execute --timeout=900 notebooks/00_data_collection.ipynb notebooks/01_corner_checks.ipynb notebooks/02_eda.ipynb notebooks/03_Q1_teammates.ipynb
```

- The command runs separate kernels and recreates the files below - add `--inplace` to save cell outputs
- In a restricted Windows profile, set JUPYTER_CONFIG_DIR and JUPYTER_DATA_DIR to writable folders under .venv before running
- The timeout is per cell in seconds - increase it for slow initial downloads
- See [data access and verification](data/README.md) for the input revision and recovery steps

## 3 - Follow the evidence

| Notebook | Question | Output under data/processed |
|---|---|---|
| [00](notebooks/00_data_collection.ipynb) | Are the local files complete and unchanged? | input_inventory.csv |
| [01](notebooks/01_corner_checks.ipynb) | Which corner sessions can we use? | corner_audit.csv |
| [02](notebooks/02_eda.ipynb) | What changes across seasons and sources? | eda_seasons.csv |
| [03](notebooks/03_Q1_teammates.ipynb) | Can we measure consistent teammate differences? | style_laps.parquet, style_features.parquet and q1_results.csv |
| [04](notebooks/04_Q2_identification.ipynb) | Can an anonymous lap identify its driver at a known layout? | q2_results.csv, q2_cnn_comparison.csv, q2_cnn_by_track.csv and q2_cnn/coverage.csv |

- Figures go to `report/figures/` - the notebooks contain the interpretation and limitations
- Q3, Q4, the forecast pilot and the final report build are separate team deliverables
- The original collector notebook is now `notebooks/reference_raw_collection.ipynb` - keep it and `notebooks/corner_telemetry.ipynb` outside the numbered run
- Original source reconstruction uses `src/`, requirements-maintenance.txt, external services and raw inputs in a separate workspace - it can change the clean tables
- Do not publish private data, audio, credentials or team notes

### Run Q2 and the 1D CNN

After restoring the [pinned Hugging Face snapshot](data/README.md) and running
notebook 03, install the Q2 dependencies and run notebook 04:

```bash
python -m pip install -r requirements-q2.txt
python -m jupyter execute --timeout=3600 notebooks/04_Q2_identification.ipynb
```

Notebook 04 sends its train/test lap keys and per-layout candidate lists to
`src.q2_cnn`, which reads `data/clean/telemetry/<season>/<session_id>.parquet`.
The Torch worker runs in a separate process from XGBoost. It learns from
eligible 2021–2024 races and scores held-out 2025 races. The comparison table
uses only test laps scored by all three models, while the original baseline
tables retain their full sample. See `data/processed/q2_cnn/coverage.csv` for
per-race trace availability and `data/processed/q2_cnn/training_loss.csv`
for the training and shuffled-label loss curves. Generated data and predictions
belong in the local ignored data directories.
