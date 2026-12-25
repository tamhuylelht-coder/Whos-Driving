# Who's Driving? dashboard

An interactive web page for our 4 research questions on Formula 1 data from 2020 to 2026. Choose a driver, a teammate, a track or seasons once, and every chart and every answer follows.

## The challenge

Our results are spread over 4 notebooks and need the private dataset to run. We wanted one public page where anyone can:

- see the answer to each question, and how sure we are of it
- check that answer for a favourite driver, track or season, without installing anything
- never mistake a filtered result for the one we tested

## What it shows

| View | Question | Main charts |
|---|---|---|
| Overview | All 4 | One number and one small chart per question |
| Q1 Teammates | Do teammates drive differently in the same car? | All 42 pairs, whether a driver keeps the same style in other races, one table of a driver against each teammate, every race of a driver, the speed of both drivers through any turn of the track map |
| Q2 Identify | Can a model name the driver from one lap? | How often each driver is recognised, how each of 5 models gets from a lap to a name, the most common mix-ups, right names and first 3 names per model |
| Q2b Same season | Is the driver easier to name within one season? | One picture of the experiment and its result, who is easier to name now, the same test in 3 seasons, other methods, which numbers give a driver away |
| Q3 Predict | Does driving style help predict the winner? | Every race for 3 methods, a starting grid where cars can be moved, the same model with styles mixed up between drivers, where cars finish by starting place |
| Q4 Radio | Do radio calls change how they drive? Does a stressed voice come before mistakes? | Every call with its lap time change, mistakes after calm and stressed messages, how the voice reacts to frustrated words |

- **Method** opens under a chart, so the chart stays in view. It has the idea, the calculation with the real numbers of the current selection, and the limits. **Data** shows the numbers as a table with a CSV download
- **New to F1?** explains the 15 racing words the page uses. A word with dots under it shows its meaning in place
- Without a season or track filter, the page shows the results of our notebooks. With one, it calculates them again from the single races and says that this is not a new test
- An interval needs at least 5 races. 2026 has new cars, so Q1 never averages it with earlier years

## How it is built

- **Streamlit** serves the page. The page is a Streamlit component in plain HTML, CSS and JavaScript, with charts drawn as SVG and no chart library
- The statistics run in the browser, so a filter answers at once: t-intervals over races, and the logistic regression behind the starting grid
- `backend/build_data.py` runs our notebooks in memory and saves their results. The app itself needs no private data, database or model training

```text
dashboard/
├── app.py                        # Starts the app: gives the numbers of backend/ to the page in frontend/
├── frontend/                     # The page, runs in the browser
│   ├── page.html                   # Structure of the page
│   ├── style.css                   # Colours, type and layout
│   ├── main.js                     # The current selection, and which view is open
│   ├── shared/                     # Used by every view
│   │   ├── model.js                  # Statistics
│   │   ├── tools.js                  # Drawing helpers
│   │   ├── panel.js                  # A chart with its Method and Data buttons
│   │   ├── words.js                  # The 15 F1 words, and texts with explained words
│   │   ├── filters.js                # The side panel with every filter
│   │   └── credits.js                # Sources and licences
│   ├── views/                      # One file per view
│   │   ├── overview.js               # The 4 questions with their answers
│   │   ├── teammates.js              # Q1: driving style between teammates
│   │   ├── measure.js                # Q1: the window "How is this measured?"
│   │   ├── identify.js               # Q2: name the driver from one lap
│   │   ├── season.js                 # Q2b: one model per season
│   │   ├── predict.js                # Q3: predict the race winner
│   │   └── radio.js                  # Q4: radio calls and voice stress
│   └── images/                     # The car and the helmet
├── backend/                      # Python
│   ├── results.py                  # Reads data/ and gives the page every number, used by the app
│   ├── project.py                  # The folder with the analysis results, used by the build scripts
│   ├── build_data.py               # Creates data/ and static/traces/ from the notebooks
│   ├── build_maps.py               # Track maps and turns, used by build_data.py
│   └── build_seasons.py            # Creates the tables of Q2b from notebook 03b
├── data/                         # Small prepared tables, and the photo credits
├── static/                       # Files the browser loads when it needs them
│   ├── drivers/                    # Driver photos
│   └── traces/                     # Corner speeds, one file per race
├── tests/
│   └── test_dashboard.py           # Compares the page with the notebook results
├── .streamlit/
│   └── config.toml                 # Streamlit settings
├── requirements.txt              # Packages of the app
└── README.md                     # This file
```

- `app.py`, `static/`, `.streamlit/` and `requirements.txt` stay together at the top, because Streamlit looks for them there
- The app joins the scripts of `shared/`, then `views/`, then `main.js`. A new file in these folders needs no other change to be loaded
- The build scripts need the analysis environment and the private data. The app needs neither

## Run it

From the root of the repository, with Python 3.13:

```text
python -m venv dashboard/.venv
dashboard/.venv/Scripts/python -m pip install -r dashboard/requirements.txt
dashboard/.venv/Scripts/python -m streamlit run dashboard/app.py
```

`python --version` must say 3.13. On a Mac or Linux, use `python3.13` and `dashboard/.venv/bin/python`.

**Tests:** install `pytest` in the same environment, then run `dashboard/.venv/Scripts/python -m pytest dashboard`. They compare the page with the notebook results and also run the browser's calculations with Node.js. Without Node.js those tests are skipped.

**New data:** run `python -X utf8 dashboard/backend/build_data.py` in the analysis environment, after the numbered notebooks. For Q2b, run `python -X utf8 dashboard/backend/build_seasons.py` after notebook `03b_Q2_split_experiments.ipynb`. Add `--project FOLDER` to either one if the results are in another copy of the repository.

## Contributions

| Part | Who |
|---|---|
| Dashboard: idea, design, data preparation, code and tests | Nguyen Hong Khanh |
| Help with building the core component of the dashboard | Le Huy Tam |
| Results of Q1 to Q4 | The authors named in each notebook |
| Experiment with one model per season (Q2b) | Do Viet Phuong, in notebook `03b_Q2_split_experiments.ipynb` |

## Sources and licences

- Code: MIT. The [LICENSE](../LICENSE) of the repository lists what falls under other licences
- Race data: OpenF1, Jolpica, FastF1 and TracingInsights. OpenF1 and Jolpica data is under CC BY-NC-SA 4.0, so the prepared data in `data/` and `static/traces/` is too
- Driver photos: Wikimedia Commons, only under free licences. Photographer, licence and link are in `data/photo_credits.csv` and on the page under Credits and sources
- The car is our own flat side view, drawn from the 3D model “F1 Car” by Carlos.Maciel (CC BY 4.0) without logos, and coloured for each team

This is an unofficial student project. It is not connected to Formula 1, the FIA or any team.
