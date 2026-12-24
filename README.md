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

- Use Python 3.13 from the project folder with about 5.13 GB (decimal, 4.78 GiB as Windows shows it) for the release plus space for the environment, staging and outputs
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
python -m pip install -r requirements-q2.txt
hf auth login
```

- On macOS or Linux activate with `source .venv/bin/activate`
- Select this environment in a notebook editor and restart and run all cells in each notebook in order, or run this command in the active environment

```text
python -X utf8 -m jupyter execute --timeout=3600 notebooks/00a_data_release.ipynb notebooks/00b_corner_checks.ipynb notebooks/01_eda.ipynb notebooks/02_Q1_teammates.ipynb notebooks/03a_Q2_identification.ipynb notebooks/04_Q3_race_winner.ipynb
```

- Keep this order - Q2 and Q3 read `style_laps.parquet` from Q1
- Q4 uses the order labels in `labels/radio_labels.csv` and needs the race audio, which is not in the pinned release. The audio is in a private team repository on Hugging Face, so ask the team for access
- With access, run these from the root after notebook 00a - the voice step takes about 10 minutes and downloads its speaker model on first use

```text
hf download maxVinstappen/Whos-Driving-F1-Dataset-Raw-Audio --repo-type dataset --include "radio_audio/*" --local-dir data/clean
python -m src.q4_voice
python -X utf8 -m jupyter execute --timeout=900 notebooks/05_Q4_radio.ipynb
```

- The command runs separate kernels and recreates the files below - add `--inplace` to save cell outputs
- In a restricted Windows profile, set JUPYTER_CONFIG_DIR and JUPYTER_DATA_DIR to writable folders under .venv before running
- The timeout is per cell in seconds - increase it for slow initial downloads
- See [data access and verification](data/README.md) for the input revision and recovery steps

### Q2 raw telemetry comparison

Notebook 03a passes its training and test lap IDs and candidate drivers to
`src.q2_cnn`. A separate PyTorch process reads the telemetry for each race,
scores the 2025 laps with a 1D CNN and ranks the drivers.
The CNN comparison uses the test laps available to all three methods.
The original corner-feature tables retain their full sample.

- **Default run:** downloads the network we trained once on the eligible 2021–2024 laps from [Hugging Face](https://huggingface.co/maxVinstappen/q2-cnn-weights). Ask the team for access and use the same `hf auth login` as for the dataset. Your computer still reads the raw telemetry and predicts every lap itself. The notebook checks the file hashes against `models/q2_cnn/expected.json` and stops if a reported percentage changes at 1 decimal
- **Train it again:** set `RETRAIN_CNN = True` in the settings cell. This trains 5 networks with seeds 42 to 46 and writes them to `data/processed/q2_cnn/retrained`. This needs no access to the shared network and does not overwrite it
- **Why we share the network:** training again on another computer can end slightly differently, even with the same seed. `models/q2_cnn/seed_runs.csv` shows how much the 5 networks differ
- **Test the script:** `python -m unittest tests.test_q2_cnn`

Check `data/processed/q2_cnn/coverage.csv` for trace availability,
`training_loss.csv` in each retrained seed folder for the training runs, and
`data/processed/q2_cnn_by_track.csv` for the breakdown by circuit.

## 3 - Follow the evidence

| Notebook | Question | Output under data/processed |
|---|---|---|
| [00a](notebooks/00a_data_release.ipynb) | Are the local files complete and unchanged? | input_inventory.csv |
| [00b](notebooks/00b_corner_checks.ipynb) | Which corner sessions can we use? | corner_audit.csv |
| [01](notebooks/01_eda.ipynb) | What changes across seasons and sources? | eda_seasons.csv |
| [02](notebooks/02_Q1_teammates.ipynb) | Can we measure consistent teammate differences? | style_laps.parquet, q1_averaged_style.parquet and q1_*.csv |
| [03a](notebooks/03a_Q2_identification.ipynb) | Can we name the driver from one lap? | q2_split.csv, q2_results*.csv and q2_cnn_comparison.csv |
| [04](notebooks/04_Q3_race_winner.ipynb) | Can we predict the race winner, and does driver style help? | q3_features.csv, q3_results.csv and q3_predictions.csv |
| [05](notebooks/05_Q4_radio.ipynb) | Do orders change driving, and does voice stress predict errors? | radio_orders, radio_order_laps and radio_traits (parquet) |

- Figures go to `report/figures/` - the notebooks contain the interpretation and limitations
- Notebook 05 needs the private race audio or the Q4 outputs built from it - without access, run 00a to 04
- The forecast pilot and the final report build are separate team deliverables
- The evidence notebooks in `notebooks/check/` stay outside the numbered run - `raw_data_collection.ipynb` (the original collector report, which needs the raw downloads) and `corner_telemetry.ipynb` (the tests of `src/corners.py`, which reads the pinned corner files)
- Original source reconstruction uses `src/`, requirements-maintenance.txt, external services and raw inputs in a separate workspace - it can change the clean tables
- Do not publish private data, audio, credentials or team notes

## Optional chronological benchmark and replay pilot

[Phuong’s experiment](experiments/phuong) tests driver identification on later races in the same season. It uses a different split and feature set from notebook 03a. It leaves the numbered notebooks and their outputs unchanged.

From the repository root, use a separate Python 3.13 environment with the cleaned data from notebook 00a. Set `F1_CLEAN` to use another local clean directory. The benchmark reads race telemetry and tables for 2023–2025.

```bash
python -m pip install -r experiments/phuong/requirements.txt
python experiments/phuong/src/run.py
python experiments/phuong/tests/test_project.py
```

The final eight rounds of each season are held out. Each of the 23 races with usable laps has equal weight. The [1D CNN](experiments/phuong/results/identification.png) averaged 76.7% accuracy among known drivers and 87.0% between known teammates on the original team snapshot. The [score table](experiments/phuong/results/identification.csv) includes the all-driver result and race bootstrap intervals. Car and sensor differences may contribute to recognition. [Feature importance](experiments/phuong/results/importance.png) measures the effect of shuffling one input at a time for XGBoost.

For the optional historical forecast and radio pilot, supply the private race MP3s under the clean directory and set `F1_RADIO_REVIEW` to the experiment’s private transcript review CSV with columns `session_id,audio_file,order,reviewed`. This separate review is specific to the pilot. The [48-race comparison](experiments/phuong/results/forecast_metrics.csv) found no clear forecast improvement from adding driving style. The [per-race chart](experiments/phuong/results/podium_change.png) shows changes in podium Brier score. Negative values favor adding style.

```bash
python experiments/phuong/src/run.py --full
python experiments/phuong/tests/test_project.py
python experiments/phuong/src/pilot.py 2025_24_R --model style
python -m uvicorn pilot:app --app-dir experiments/phuong/src
```

The full run builds `experiments/phuong/outputs/report.html` for local use. Training caches, model weights, individual records and the interactive report stay outside Git.
