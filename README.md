# Who's Driving?

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 | **Team:** maxVINstappen | **Repository:** https://github.com/tamhuylelht-coder/Whos-Driving

## 1. RESEARCH QUESTIONS

Teammates drive identical cars, so any difference between them belongs to the driver, not the machine.

- **Q1. Style.** Do drivers show a measurable, consistent style (braking point, minimum corner speed, throttle application) in identical cars?
- **Q2. Identification.** Can a model name the driver from one anonymous lap? Engineered features (logistic regression, random forest, XGBoost) vs a 1D-CNN on raw traces.
- **Q3. Prediction.** Does driving style, added to grid position and team pace, predict race outcomes better than grid and team alone?
- **Q4. Team radio.** Do pit-wall orders change driving, and does stress in the voice predict errors?

## 2. DATA AVAILABILITY

| Source | Seasons | What it gives us | Access |
|---|---|---|---|
| Jolpica-F1 API | 2020 → today | calendar, grid, results, qualifying, standings, pit stops, lap times | free, no key |
| TracingInsights | 2020 | car telemetry, lap times, weather, radio audio, corner maps | free, MIT |
| FastF1 mirror | 2021–2022 | lap table, car telemetry (speed, RPM, gear, throttle, brake, DRS), x/y position, weather | free, MIT licence |
| OpenF1 API | 2023 → today | laps, sectors, tyre stints, pits, weather, race control, same telemetry channels | free, no key |
| Team radio (OpenF1, HF) | 2018 → today | clip audio (none for 2022), car number, timestamp; transcripts (HF, gaps filled with Whisper) | free, CC-BY-4.0 |

Limitations: the brake signal is binary, sampling is about 3.7 Hz, and safety-car and wet laps are removed; aired radio favours drama.

## 3. PLAN

| Week | Dates | Core work | Owner | Radio: Khanh, Phuong |
|---|---|---|---|---|
| 1 | 26 Oct–1 Nov | download data; join sources; keep green-flag laps; split into corners | Tam, Khanh | align clips to laps |
| 2 | 2–8 Nov | per-corner style features; Q1 teammate comparisons | Tam, Duc | label clips, voice features |
| 3 | 9–15 Nov | Q2 classifiers and 1D-CNN, tested on unseen races | Phuong | orders and stress analyses |
| 4 | 16–22 Nov | Q3 pace model, Monte Carlo (10,000 races), backtest; FastAPI + CLI pilot | Duc, Phuong, Nhan | radio traits in Q3 |
| 5 | 23–29 Nov | Next.js frontend with race radio timeline, deployment, final report | Nhan, all | radio data for app |

**Final product: Race Week Predictor.** A web app that loads the next Grand Prix and its grid and shows, for every driver, a style profile, radio traits (compliance, composure) and simulated **win %**, **podium %** and expected finish. It replaces gut-feeling fan predictions with a transparent forecast.

**Roles:** Le Huy Tam (leader): data acquisition, cleaning, visualisation · Nguyen Hong Khanh: data cleaning, team radio (Q4), EDA · Nguyen The Minh Duc: EDA, features, analysis, simulation · Do Viet Phuong: modelling, visualisation, radio support · Nguyen Trong Nhan: full-stack, deployment, reporting.

## 4. HOW THE PLAN ANSWERS THE QUESTIONS

- **Q1:** comparing teammates at the same corner in the same session cancels out the car. If laps from one driver vary less than laps from different drivers (mixed-effects model, significance tests), style is real and measurable.
- **Q2:** accuracy on unseen races is compared with chance (1 in 20 overall, 1 in 2 within a team). Feature importance shows which habits give a driver away; the CNN shows whether raw traces hold more than our features.
- **Q3:** the same backtest is run with and without style features (Brier score for podiums, rank correlation for finishing order). If style lowers the error, it adds information that grid and team pace miss; the simulation turns this into the probabilities shown in the app.
- **Q4:** telemetry before and after each instruction (push, save tyres, attack/defend) is compared with the teammate's over the same laps, giving its effect and a per-driver compliance score. Voice pitch, loudness and speech rate must first rise in battles before we test whether they predict mistakes. Laps under instruction are dropped from Q1, and compliance and composure from earlier races join the Q3 backtest.
