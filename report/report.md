# Final Report

**Project title:** Telemetry Fingerprints and Race Outcome Prediction in Formula 1<br />
**Course:** DATA2010 Data Science Programming<br />
**Team name:** maxVINstappen<br />
**GitHub link:** [github.com/tamhuylelht-coder/Whos-Driving](https://github.com/tamhuylelht-coder/Whos-Driving)

---

**Team members**

| Full name | Student ID |
| --- | --- |
| Le Huy Tam (leader) | V202502500 |
| Nguyen Hong Khanh | V202502310 |
| Nguyen The Minh Duc | V202502045 |
| Do Viet Phuong | V202502638 |
| Nguyen Trong Nhan | V202502098 |

## 1. Introduction: understanding the problem

### 1.1 Motivation and problem definition

In many sports, athletes have a recognisable style. A footballer has their own way of dribbling, and a tennis player may hit the ball in a distinctive way. Does the same hold for Formula 1 drivers? High speed and lap-to-lap consistency make style hard to see. Fans say that one driver brakes later than others, or carries more speed through corners. We use race telemetry to test whether drivers have a recognisable style, as fans claim.

This is hard to test, because telemetry mixes two things: the car and the driver. A change between years can come from either. We therefore compare teammates, who drive nearly the same car \[[1](#ref-banerjee2025)\]. Their cars still differ in setup, so this does not remove the car completely.

### 1.2 Research questions and scope

- **Q1, style.** Do drivers show a measurable, consistent style when they share a car?
- **Q2, identification.** Can a model name the driver from one anonymous lap?
- **Q3, prediction.** Does driving style, added to grid position and team pace, predict the race winner better than grid and team pace alone?
- **Q4a, team orders.** Do pit-wall orders change driving?
- **Q4b, driver voice.** Does stress in the driver’s voice come before mistakes?

Outside the proposal, we also tried a fifth question, Q5: do the team radio results add anything to Q1, Q2 and Q3? Our method at the time was too complex and hard to reproduce and validate, so we dropped it, but it is a promising direction for future work.

The main analysis covers dry race laps from 2021 to 2025. The models in Q2 and Q3 learn from 2021 to 2024 and are tested on 2025, a season they never saw. 2020 has different telemetry and 2026 has new car rules \[[2](#ref-f1-guide)\], so we use them only where stated.

### 1.3 What changed from the proposal

| Proposed | Delivered | Why |
| --- | --- | --- |
| Q3: finishing order with 10,000 simulated races | A race-winner model. The simulation is in a separate experiment | Easier to explain and check with 24 test races |
| Q1: mixed-effects model for style | Teammate gaps per race with 95% intervals | The same comparison in a form that is easier to read |
| Web app | Notebooks that run end to end, plus an interactive dashboard (Bonus stage) | Correct, reproducible results came first |

## 2. Data collection

### 2.1 Sources

No single source covers every season, so we combined several public ones and kept a source label on every lap. The table below lists them.

| Source | Seasons | What it gives us |
| --- | --- | --- |
| Jolpica-F1 \[[3](#ref-jolpica)\] | 2020 to 2026 | Calendar, starting grid, results and driver identifiers |
| TracingInsights \[[4](#ref-tracing)\] | 2020, and corner positions to 2026 | Lap times, car telemetry and corner positions |
| FastF1 mirror \[[5](#ref-fastf1)\] | 2021 to 2022 | Lap times, car telemetry and position |
| OpenF1 \[[6](#ref-openf1)\] | 2023 to 2026 | Laps, tyres, weather, race control and car telemetry |
| FIA documents \[[7](#ref-fia)\] | 2024 to 2026 | Declared car upgrades |
| F1 Team Radio Dataset \[[8](#ref-ciletti2025)\] | 2018 to 2025 | Transcripts of radio clips |

### 2.2 Collection method

We wrote one downloader for each source. It saves what the source returns without filtering it, stays within the request limit of the service (for example 500 requests an hour for Jolpica and 30 a minute for OpenF1) and skips files that already exist, so a stopped download continues where it left off. A second step then builds the clean tables:

- **one identifier per driver**: each driver is matched to a Jolpica identifier by car number or three-letter code;
- **one lap table**: the laps of the three timing sources are combined, each with its source label;
- **car readings on laps**: each reading is assigned to a lap. Position is sampled separately, so it is interpolated to the time of the reading, and left empty when the nearest sample is more than 1 s away.

Team radio audio comes from OpenF1, the FastF1 mirror and TracingInsights. Where a clip matches the F1 Team Radio Dataset \[[8](#ref-ciletti2025)\] (CC BY 4.0), we use its transcript (10,870 clips). We transcribed other clips ourselves with Whisper \[[9](#ref-radford2022)\], 18,192 clips. The remaining 8,667 clips have no text.

### 2.3 The released dataset

The cleaned release covers 751 sessions from 2020 to 2026. The table below describes its three largest kinds of data.

| Table | Rows | Columns | Main variables |
| --- | --- | --- | --- |
| Laps | 423,923 | 38 | lap and sector times, speed traps, tyre, stint, position, track status, clean-lap flag |
| Telemetry | 176,942,320 | 15 | time and distance in the lap, speed, engine speed, gear, throttle, brake, DRS, x, y, z |
| Radio clips | 37,729 | 19 | driver, time, lap, transcript and its source, audio file |

Telemetry has about four readings a second. The notebooks use 1,032 files (5.13 GB), each checked against a stored SHA-256 fingerprint, so everyone works from the same data. The release is a [gated dataset on Hugging Face](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) \[[10](#ref-release)\] under CC BY-NC-SA 4.0, with access given on request. The radio audio files are not part of it and stay in a private repository.

## 3. Data processing

### 3.1 Cleaning and preparation

We keep only laps where the driver was free to drive at normal speed. A clean lap has a valid time and is not a pit-in or pit-out lap, a first lap, a lap under a safety car, virtual safety car or red flag, a deleted lap, a wet-tyre lap or a lap more than 7% slower than the fastest lap of the session. Other laps are flagged, not deleted. Of 144,351 race laps from 2021 to 2026, 103,017 are clean and 102,697 of those are on dry tyres. We also:

- **checked lap times**: a lap equals the sum of its three sectors within 0.05 s for 99.96% of 372,037 laps;
- **removed frozen data**: laps where the feed was frozen for more than 30% of the time are dropped when the corners are cut, and Q1 also leaves out the six races with any such lap;
- **left gaps empty**: a missing braking or throttle point is never guessed.

### 3.2 Cutting laps into corners

A lap time hides style: one driver can brake late and another can carry more speed, for the same time. On straights the car decides the speed, so drivers differ mostly in corners. Every Q1 habit, and the style features in Q2 and Q3, is measured on corner pieces.

1. **Load** the telemetry of the clean laps of one session. Laps with a frozen feed are dropped.
2. **Choose a corner map.** This is the race’s own map, or a repaired one where the official map is missing, shifted or broken.
3. **Find each corner on each lap.** It is the point where the car passes closest to the corner’s position. The search stays near the expected place, so a lap cannot match a nearby part of the track, and a pass further than 15 m from the corner does not count.
4. **Cut.** A piece starts 250 m before and ends 150 m after the corner. Where two corners are closer than that, the cut is halfway between them, so no reading is counted twice.
5. **Flag** pieces where the feed went too long without a new reading.

We cut 251 race and qualifying sessions from 2021 to 2026. Ten more were wet and had no clean dry lap, so Q1 says nothing about wet driving.

**Checks.** No reading appears in two pieces. Of 1,866,199 pieces, 96.3% pass the position and time-gap check, from 99.6% in 2021 to 88.8% in 2026. We also plotted ten corners in each of three races. Where a corner has one clear braking zone, the slowest point falls close to the corner mark. In many other pieces the speed is still rising or falling at the edge: 46% of all pieces, and 33% of those where the speed drops by more than 60 km/h, have their slowest reading at the first or last point. There the slowest speed and gear describe the edge of the piece rather than the inside of the corner. This is expected where two corners share one braking zone, so that braking starts in one piece and the slowest point falls in the next, and where a corner is taken flat out.

### 3.3 Radio checks

Each radio clip has an audio file and a transcript, joined by file name, so a mix-up is possible. We apply two rules before using them:

- **too much text**: more than 6 words per second of audio cannot belong to the clip (54 of 29,062 transcripts);
- **copied audio**: the same audio file under different drivers or sessions is a placeholder, not a message (579 clips).

In total 606 clips are on an exclusion list. Copied audio is never used for voice. Text is dropped when it is too long, or when a copy holds only “Thank you.”, “you” or no text. Among race clips, this removes 119 from Q4: 101 with copied audio, 14 with copied audio and an impossible transcript, and 4 with only an impossible transcript. These rules cannot catch a wrong transcript of believable length.

### 3.4 Limitations of the data

- **Readings are far apart.** At 250 km/h, two readings are about 17 m apart, so a single braking point is approximate.
- **Some corners have no pedal point.** Brake start and throttle return are missing in about 6 of 10 corner rows. For braking, this is mostly because the driver did not brake in that corner. For the throttle, it includes corners where the driver never lifted. Speed and gear are missing in about 3%.
- **Radio is selected.** Broadcasters choose which clips to publish, and the 2022 race audio was deleted at the source.
- **Transcripts contain errors**, because speech models made them.

## 4. Data analysis

**Teammates are close on lap time.** The median gap is **0.37%**, about 0.33 s on a 90 s lap (Figure 1). Lap time alone says little about style, so Q1 looks inside the corners.

![Histogram of teammate lap time gaps, most below 0.5 percent](figures/02_teammates.png "9.5cm")

*Figure 1. Lap time gap between teammates, 2021 to 2025. The dashed line is the median, 0.37%.*

**Cars get faster during a race.** Clean laps are 2.97% slower than a driver’s best in the first tenth of a race, and 0.79% slower in the last tenth. We therefore compare teammates in the same race and on the same tyre type.

**The grid is hard to beat.** Starting and finishing positions are strongly related (rank correlation 0.74), and the pole sitter won 57% of the 148 races from 2020 to 2026. Any winner model in Q3 has to beat that simple rule (Figure 2).

![Median finish against grid position, and share of drivers without a classified finish by season](figures/02_grid.png "13cm")

*Figure 2. Left: median finish for each starting position. The dashed line means finishing where you started. Right: share of drivers without a classified finish.*

## 5. Data modelling: research questions and findings

### 5.1 Q1: Do drivers show a consistent style?

#### a. Introduction

**Yes.** Many teammate pairs differ in the same direction race after race, most clearly in how they return to the throttle.

**Why it matters.** Teammates are the closest the sport offers to a controlled comparison. **Data:** speed, brake, throttle and gear telemetry of clean dry race laps.

**Code:** `notebooks/02_Q1_teammates.ipynb`.

#### b. Approach and methodology

- **Four habits per lap and corner:** where braking starts, the slowest speed, where full throttle returns, and the gear at the slowest point.
- **Common scale:** we subtract the field average at that corner, so corners can be compared.
- **Teammate gap:** the difference between two teammates in the same race, on the same tyre type. This is our best control for the car.
- **Consistent pair:** the 95% interval of the gap excludes zero, and the same driver is ahead in more than half of the races.

#### c. Analysis and results

We used 121 races, 36 drivers and about 1.6 million corner rows. Of 168 tests (pair × habit), 75 were consistent. About 8 would be by chance. Stability compares a driver’s odd and even races after removing the team average, and 1 means that both halves rank drivers the same way.

| Habit | Consistent pairs, 2021 to 2025 | Consistent pairs, 2026 | Stability, 2021 to 2025 |
| --- | --- | --- | --- |
| Throttle return | 21 of 31 | 6 of 11 | 0.94 |
| Gear at slowest point | 18 of 31 | 1 of 11 | 0.93 |
| Minimum corner speed | 14 of 31 | 4 of 11 | 0.78 |
| Brake start | 9 of 31 | 2 of 11 | 0.51 |

- **Verstappen and Perez:** over 75 races, Verstappen braked 3.6 m later (Figure 3) and was 1.9 km/h faster through the corner.
- **Leclerc and Sainz:** Leclerc returned to full throttle 5.5 m later, in 93% of 75 races, with no consistent braking difference.
- **Albon** returned to the throttle 9 to 14 m later than three different teammates, which suggests that the habit is his own.

Figure 3 plots one gap race by race, to show whether it repeats or comes from a few races. Figure 8 in the appendix shows every pair.

![Braking gap between Verstappen and Perez for each race](figures/q1_braking_by_race.png "12.5cm")

*Figure 3. Braking gap between Verstappen and Perez. Each dot is one race. Above zero, Verstappen braked later.*

#### d. Discussion and conclusion

Style is real and measurable, but it is a set of tendencies, not a signature. Some pairs overlap on every habit. Braking is the weakest measure, partly because readings are 17 m apart. We did not correct for the number of tests, so a few of the 75 are probably chance.

### 5.2 Q2: Can we name the driver from one lap?

#### a. Introduction

**Yes, far better than chance, but much of what the best model recognises is the car.**

**Why it matters.** If style is a fingerprint, one lap should point to its driver. **Data:** the four corner habits and five telemetry signals of clean dry laps.

**Code:** `notebooks/03a_Q2_identification.ipynb` and `03b_Q2_split_experiments.ipynb`.

#### b. Approach and methodology

We hide the driver’s name and ask five methods to pick from the drivers with enough earlier laps at that track, about 24 on average. All learn from 2021 to 2024 and are scored on 2025 laps. Together they show whether four numbers per corner are enough, or whether the whole lap is needed.

- **Closest profile** compares the lap’s corner habits with each driver’s average and picks the nearest.
- **Logistic regression, random forest and XGBoost** learn from the same four habits, with one model per track. The first draws straight boundaries between drivers, and the other two combine many decision trees.
- **1D CNN** is a neural network that reads the whole lap as five signals: speed, throttle, brake, gear and engine speed.

#### c. Analysis and results

The CNN was the best method at all 23 test tracks. Among the methods that use the four habits, the simplest model, logistic regression, did as well as random forest. When we shuffled the drivers’ names in training, the CNN fell to chance, so it learned from real labels.

| Method | Correct driver | Correct driver in top 3 |
| --- | --- | --- |
| 1D CNN | 59.0% | 81.6% |
| Logistic regression* | 33.2% | 57.8% |
| Random forest* | 33.0% | 56.4% |
| Closest profile | 28.7% | 50.0% |
| XGBoost | 28.3% | 52.9% |
| 1D CNN trained on shuffled names | 4.3% | 14.8% |
| Random guess | 4.2% | 12.6% |

\* Scored on 13,785 laps. The other rows use the 13,755 of these laps that the CNN could also read.

![Bar chart of driver identification accuracy by method](figures/q2_cnn_comparison.png "9.5cm")

*Figure 4. Share of 2025 laps where the correct driver was the first choice (dark) or in the top three (light). Methods marked \* (logistic regression and random forest) are scored on 13,785 laps, the others on 13,755.*

**Driver or car?** We split the 2025 laps by whether the driver had raced for that team before. The CNN named 75.9% of laps for the 11 drivers in a known team, but only 27.5% for the 6 in a new team. Hamilton is the clearest case: in his first Ferrari season, 75% of his laps were named as Sainz, who drove that Ferrari before him. Hülkenberg is the exception, at 90% after moving to Sauber.

**Within one season.** We also trained a similar network on the early races of 2023, 2024 and 2025 and tested it on the last eight rounds of each. It named the driver on 74.4% of laps and chose correctly between two teammates 87.3% of the time (chance is 50%). Cars barely change within a season, so 74.4% should not be compared directly with 59.0%. The teammate result is the stronger sign of real driving differences.

#### d. Discussion and conclusion

The full lap holds far more information than four numbers per corner, but it also describes the car. The honest reading is that our model recognises **a driver in a car**. A network trained again gives 57.3% to 62.1% over five random seeds, so differences of a few points mean nothing.

### 5.3 Q3: Does style help predict the winner?

#### a. Introduction

**Not by an amount we can confirm.** Starting position is the best simple predictor we found.

**Why it matters.** A useful style measure should help to forecast something. **Data:** starting grid, earlier results and earlier Q1 habits.

**Code:** `notebooks/04_Q3_race_winner.ipynb`.

#### b. Approach and methodology

Every input is known before the race starts: **grid position**, **team pace** (the team’s average finish over its previous five races) and **driver style** (the four Q1 habits, averaged over earlier races only). We use logistic regression because it is easy to explain and there are only 87 training winners. It gives each driver a chance of winning, and we pick the highest. We train on 87 races from 2021 to 2024 and test on all 24 races of 2025. Rebuilding every input by hand from earlier races confirmed that nothing leaks.

#### c. Analysis and results

Log loss scores the chance each model gave to the real winner, so it uses more information than right or wrong (Figure 5).

| Method | Winners picked | Winner in top 3 | Log loss (lower is better) |
| --- | --- | --- | --- |
| Pole sitter | 16 of 24 | 23 of 24 | not applicable |
| Grid only | 16 of 24 | 23 of 24 | 1.277 |
| Grid + team pace | 12 of 24 | 20 of 24 | 1.340 |
| Grid + team pace + style | 14 of 24 | 23 of 24 | 1.201 |

![Bar chart of 2025 race winners picked by each method](figures/q3_races_won.png "9cm")

*Figure 5. Winners picked in the 24 races of 2025, and races where the winner was in the method’s top three.*

Style gives the best log loss, but the evidence is weak:

- **The test is small.** We resampled the 24 races 10,000 times. The difference between the style model and grid only ranged from -0.267 to +0.150, which includes zero.
- **The gain looks like speed.** Minimum corner speed alone gives 14 winners, and the other three habits give 9. Minimum speed is closely tied to team pace (correlation -0.76).
- **Training did use style.** With style swapped between drivers in 20 training runs, log loss was 1.292 to 1.421, worse than 1.201 with the real style in every run.

#### d. Discussion and conclusion

Style adds little once the grid is known. This makes sense, because qualifying already reflects both car and driver. A separate experiment on podiums in the 48 races of 2024 and 2025 also found no clear gain: the 95% range of the change in error includes zero. Our team-pace input was weak, since crashes and strategy affect finishing positions.

### 5.4 Q4a: Do team orders change driving?

#### a. Introduction

**“Push” calls come with a small gain in lap time, and part of it may be a slow spell ending by itself.**

**Why it matters.** Radio is our only record of what the pit wall asked the driver to do. **Data:** radio transcripts, lap times and telemetry of races from 2020 to 2026, except 2022.

**Code:** `notebooks/05_Q4_radio.ipynb`.

#### b. Approach and methodology

F1 publishes a clip some time after it was said, and for 34% of clips the published lap is wrong. We therefore take the recording time from the file name and find the lap that was running then. We labelled all 8,307 race clips by what the pit wall asked for, and 1,636 are orders. A repeat of the same order within three laps counts once. We test “push”, “attack”, “save tyres” and “save car”, plus “keep pushing”, which asks for no change and so acts as a control.

For each order we take the clean laps among the three before and the three after the call. There must be at least two on each side, with no pit stop or safety car between them. Three laps smooth out one odd lap and stay close to the call.

A change from before to after cannot be read on its own. Over those laps the car gets lighter as fuel burns, the tyres wear and the track changes, with or without a call. The teammate drives the same model of car on the same laps and meets most of the same changes. We therefore subtract the teammate’s change from the driver’s change:

effect = (driver after − before) − (teammate after − before)

If the driver gets 0.3 s faster and the teammate 0.1 s faster, the effect is −0.2 s. This is known as a difference in differences. It does not remove what differs between the two cars, such as tyre age or traffic.

We then ask whether an effect could appear without a call. The 95% interval resamples whole races, because calls in one race are related. Each result is also compared with random laps of the same driver and race that had no call nearby.

#### c. Analysis and results

Of 364 “push” calls, 152 could be used. Most of the rest had a pit stop or safety car close by, so the results describe calls made in the middle of a green flag stint.

| Order | Calls used | Lap time change against teammate | 95% interval |
| --- | --- | --- | --- |
| Push | 152 | -0.139 s | -0.229 to -0.055 |
| Attack | 139 | +0.059 s | -0.038 to +0.166 |
| Save tyres | 102 | -0.019 s | -0.127 to +0.085 |
| Keep pushing | 74 | +0.074 s | -0.040 to +0.188 |
| Save car | 58 | 0.000 s | -0.123 to +0.140 |

“Push” is the only lap time result that survives a strict correction for the 30 tests we ran (Holm p = 0.006). The driver’s top speed was 1.5 km/h lower, so the gain did not come from top speed. The gain stays when the teammate had no call (-0.13 s) and when both cars had a clear road (-0.16 s).

A push call often follows a slow spell: just before it, the driver had lost 0.14 s to the teammate. We compared each call with laps that had the same change just before but no call. The gain then shrinks to 0.09 s and its interval reaches zero (orange in Figure 6).

![Change in lap time, full throttle and coasting after each type of radio order](figures/q4_orders.png "16cm")

*Figure 6. Change in the three laps after a call, with 95% intervals. Blue compares with the teammate. Orange also allows for the change just before the call. Black ticks show random laps.*

#### d. Discussion and conclusion

A push call comes with a small gain, but we cannot say that the call caused it. Engineers ask for pace when they see a reason to, and calls were not made at random. More than half of the calls in the test (55%) were labelled from the transcript alone and by one person, so a second labeller is the most useful next step.

### 5.5 Q4b: Does a stressed voice come before mistakes?

#### a. Introduction

**We found no link between a stressed voice and mistakes.**

**Why it matters.** A warning in the driver’s voice could come before a lap is lost. **Data:** race radio audio and lap times. **Code:** `notebooks/05_Q4_radio.ipynb` and `src/q4_voice.py`.

#### b. Approach and methodology

A clip often holds the engineer and the driver, so we find the speech with Silero VAD \[[11](#ref-silero)\], cut it into pieces of about two seconds and assign each piece by the sound of the voice, using a WeSpeaker model \[[12](#ref-wespeaker)\]. For the driver we measure pitch, loudness and speaking rate with Parselmouth \[[13](#ref-jadoul2018)\]. Voices differ between people, so each clip is compared with the same driver’s normal for that season, not with the teammate.

A stress measure should rise when another car is within one second, so we check this first. A “mistake” is a lap at least 1.5 s slower than the driver’s recent pace, after removing what the whole field lost on that lap. Logistic regression then tests whether a more stressed voice makes a mistake in the next three laps more likely, because the outcome is yes or no.

#### c. Analysis and results

The stress measure failed its own check: no voice measure rose in battles. Pitch did rise in clips with frustrated words (by 0.49 standard deviations), a check added after the first results. Mistakes followed 127 of 2,549 clips (5.0%). The odds ratio for a more stressed voice was 1.03 (0.73 to 1.46), where 1 means no link. Calm, normal and stressed thirds of clips had similar mistake rates (Figure 7).

![Voice measures in battles, and mistake rate by voice stress level](figures/q4_voice.png "14cm")

*Figure 7. Left: voice measures barely change when another car is within one second. Right: the mistake rate is similar for calm, normal and stressed voices.*

#### d. Discussion and conclusion

Broadcast audio is a poor stress meter, so this result says more about our measure than about drivers. With 127 mistakes, the test would usually find an odds ratio of 1.65, and a smaller link could be missed.

## 6. Model deployment: pilot and reproducibility

Our pilot is a chain of Jupyter notebooks that runs from data to predictions. It verifies the data, checks the corner files, explores the data, compares teammates (Q1), names the driver of each 2025 lap (Q2), gives every driver a win chance for each 2025 race (Q3) and analyses the radio (Q4, which needs the race audio from the gated Hugging Face repository). To reproduce it, use Python 3.13 and follow the README:

1. Run `python -m pip install -r requirements.txt`, then `hf auth login` with approved access to the data.
2. Run the numbered notebooks with the one command in the README.
3. Run `python -m pip install -r report/requirements-report.txt`, then `python report/build_report.py`, which rebuilds this PDF from `report.md` and the new figures.

The code is written in Python \[[14](#ref-python)\] with pandas \[[15](#ref-pandas)\], NumPy \[[16](#ref-numpy)\], Matplotlib \[[17](#ref-matplotlib)\], statsmodels \[[18](#ref-statsmodels)\], scikit-learn \[[19](#ref-sklearn)\], XGBoost \[[20](#ref-xgboost)\] and PyTorch \[[21](#ref-pytorch)\]. Package versions, the data version and random seeds are fixed. Training the neural network again on another computer can still change its accuracy by a few points, so we also keep the trained network in a private Hugging Face repository, with access on request.

We also built a dashboard, one interactive web page with the results of all four questions. A reader chooses a driver, teammate, track or season once, and every chart and answer follows. It reads small prepared tables, so it needs no private data (section 14).

## 7. Limitations and ethics

- **Car and driver are not fully separated.** This affects Q1, Q2 and Q3.
- **One main test season.** Q2 and Q3 are tested on 2025 only. In Q3 one race is worth about 4 percentage points.
- **New drivers are hard to judge.** Q2 leaves out 26% of 2025 laps, because the driver had too few earlier laps at that track.
- **Results show links, not causes,** and some checks in Q3 and Q4 were added after the first results. The notebooks mark them.
- **The drivers are real people.** Our voice measures describe sound, not anyone’s state of mind. The audio stays private.

## 8. Conclusion

### 8.1 Main insights

1. **Style exists and can be measured.** Throttle return separates teammates most reliably, and braking point least.
2. **A lap carries a fingerprint, but it belongs to a driver in a car.** Accuracy falls from 75.9% to 27.5% when a driver is in a new team.
3. **Starting position is the best simple predictor of the winner.** Style did not improve on it by an amount we could confirm.
4. **A push call comes with a small gain in pace,** part of which may be recovery. A stressed voice gave no warning of mistakes.

### 8.2 Recommendations and future work

**Recommendations.** Fans and commentators should start with the grid, and back claims about style with a teammate comparison. Anyone building a driver-recognition model should test it on drivers who changed team, because overall accuracy hides how much it relies on the car.

**Future work.** Separate car and driver by testing between teammates on a new season, replace team pace with the gap to the fastest qualifying lap, and have a second person label the radio clips.

## 9. Data science life cycle

| Stage | What we did | Main lesson |
| --- | --- | --- |
| Problem understanding | Four questions built on comparing teammates | A narrow question is easier to test |
| Data collection | Combined public sources, 2020 to 2026 | Sources change, so record the source |
| Data processing | Kept clean dry laps, cut them into corners and checked the radio clips | An empty value is safer than a guess |
| Data analysis | Studied pace, grid, tyres and radio | The grid gave us the baseline to beat |
| Data modelling | Teammate tests, five identification models, winner models, radio tests | Check what a good model has learned |
| Model deployment | Notebook pilot with fixed data and versions, a dashboard, and charts with intervals in plain language | Private inputs limit who can run it, and uncertainty changed our conclusions |

We did not pass through these stages only once. A later stage often sent us back:

- **From data analysis to processing:** impossible transcripts and copied audio led to the checks in section 3.3.
- **From review to modelling:** a teammate’s review of Q2 added the new-team test, which showed how much of the score is the car.
- **From reproducibility to modelling:** training the neural network again gave other numbers, so the notebook now loads the trained network.

## 10. Team contribution statement

**Team leader:** Le Huy Tam. This table follows the notebook credits, the README and the commit history.

| Member | Main work | Reviews |
| --- | --- | --- |
| Le Huy Tam (leader) | Project setup and proposal. Q2 with the four corner-habit methods. Repository structure and merges. Help with the dashboard | Exploration, Q1, Q3 and the report |
| Nguyen Hong Khanh | Data collection and cleaning pipeline. Corner files. Exploratory analysis. Q4 radio. Dashboard | Q1, Q2 and Q4 labels |
| Nguyen The Minh Duc | Q1 teammate analysis. Presentation slides | Exploratory analysis |
| Do Viet Phuong | Q2 neural network. Within-season experiment, podium simulation and replay tool | Q4 and slides |
| Nguyen Trong Nhan | Q3 race-winner analysis. First draft of the report | Q2, with the new-team check |

**Contribution issues.** None, all members participated fully.

## 11. Individual reflections

### Le Huy Tam

As team leader, my main role was to review the team's work for consistency, clear approaches and reproducibility. Our results came from notebooks written by different members, which was messy at first because we never discussed the structure together. This was my most important lesson: I later spent hours restructuring the repository into a clear numbered order. I also wrote reproduction instructions in the README, from installing dependencies and pulling data to the order of scripts and notebooks, so anyone can reproduce our results.

My technical work was mostly in Q2. I designed the pipeline: the split (train on 2021-2024, test on 2025, leaving out 2026 because the car regulations changed a lot) and the per-corner features, then the models: a closest-profile baseline, a per-track XGBoost, a logistic regression and a random forest. Phuong's CNN on raw traces was built later for comparison. The four corner-feature methods scored 28% to 33% against 59% for the CNN, so the four habits per corner seem to be the limit.

Reproducibility was the most challenging part of Q2. Retraining the CNN can give different numbers on different machines, even with a fixed random seed, because the result depends on the machine and software setup. Khanh and I considered several options: Kaggle GPUs, accepting the limitation, and fixing the software environment in Docker. We finally decided to ship our trained weights on Hugging Face, so that anyone running the notebook uses them instead of retraining and gets exactly the same numbers.

### Nguyen Hong Khanh

My contribution to the "Who's Driving?" project centered on building and evaluating the data that every research question depends on, and on leading Q4 about team radio.

With Tam, I gathered and cleaned the Formula 1 data, cut the laps into corners, and built the EDA notebook, along with reviewing Q1 and Q2. From here, I developed the Q4 notebook, which compares each driver with their teammate before and after a radio call, and tests whether a stressed voice comes before mistakes. To check the labels, I listened to some of the clips myself. "Push" calls showed a small gain, while voice stress showed no link to mistakes.

I am also responsible for the bonus deployment. Telemetry and data scraping were both new to me, so I learned the terms first, brainstormed with an AI assistant to find resources and work out how to execute the collection, then studied the code and edited the outputs using my own F1 knowledge. Apart from that, Q5 taught me to ask whether a result is real or just luck, as radio added no clear gain to our other answers and we agreed to drop it. I also saw how the data science life cycle loops from exploration back to cleaning, and from a teammate's review back to the hypothesis.

My teammates were supportive, but clearer planning would have saved us many version control problems, so next time I would agree on the plan first and start with a simple question before going big.

### Nguyen The Minh Duc

In this project, I was mainly responsible for Q1, where I looked at how Formula 1 drivers differ in their driving styles compared to their teammates. I also reviewed the EDA notebook and worked on the presentation slides.

The most difficult part of Q1 for me was figuring out whether the differences I found actually came from the drivers themselves. For example, if a driver brakes earlier than his teammate, it could be his driving style or simply a difference in car setup. I tried to address this by comparing teammates at the same corners across different races. This made me realize how difficult it is to draw a clear conclusion from real-world data.

Apart from improving my Python and statistical skills, I also learned quite a lot from reviewing each other's work. When Tam reviewed my Q1 notebook, I noticed that some parts of my code could have been much simpler. I then used what I learned from his feedback when reviewing Khanh's EDA notebook.

Looking back, I think we could have saved a lot of time if we had agreed on how to organize our notebooks from the beginning. We spent quite some time making changes to keep everything consistent, which is something I would pay more attention to in future group projects.

### Do Viet Phuong

My main contribution to the "Who's Driving?" project was Q2, where I developed a 1D Convolutional Neural Network (CNN) to identify Formula 1 drivers directly from raw telemetry data. I also compared its performance with traditional machine learning models, contributed to race outcome prediction experiments, and reviewed Khanh’s Q4 and Q5 notebooks.

The most challenging part was designing a model that could learn driving patterns rather than simply recognize differences between cars. Unlike traditional models that rely on manually extracted features, the CNN learns from sequences of braking, throttle, speed and gear changes. Our final comparison showed that the CNN achieved 59% accuracy, outperforming the corner-feature models. However, I learned that higher accuracy alone does not necessarily mean the model has successfully isolated individual driving styles.

Reviewing Q4 and Q5 also improved my understanding of experimental design. I identified potential data leakage in speaker identification, a double shift in the historical composure feature, and inconsistencies in the random lap removal experiment. This taught me to pay closer attention to how data is processed and how statistical comparisons are constructed, rather than simply trusting the reported results.

Beyond developing my technical skills in PyTorch, machine learning and Git, I learned the importance of reproducibility and communication within a team. Looking back, I would establish a consistent evaluation framework earlier, document my experiments more systematically, and communicate more frequently with my teammates to make model integration and code review more efficient.

### Nguyen Trong Nhan

My main role was Question 3: does driving style help predict the race winner? I built the Q3 notebook, which compares a simple rule, picking the driver on pole, with models that use team pace and driving style. I also reviewed the Q2 neural network, added a check on drivers who changed teams, and put together the final report.

The main thing I learned was to compare every model with a simple baseline. Our model with style picked 14 of 24 winners and the pole rule picked 16, so we reported that we had not shown a benefit from style.

Having my work reviewed taught me that code running without errors does not mean it is correct. I now know to test simple facts in the data, even ones that look obvious, before I trust a result. I also learned to write for the reader: say why the question matters first, keep conclusions short, and give the most important step its own section.

Reviewing Q2 taught me not to trust one good score. The network was right on 76% of laps for drivers who stayed in their team, but only 28% for drivers in a new team.

Looking at the whole project, our biggest weakness is that we could not fully separate the driver from the car. We could do better with more detailed telemetry, more seasons to test on, and earlier reviews of each other's work.

## 12. References

<a id="ref-banerjee2025"></a>\[1\]&nbsp; S. Banerjee, W. S. Kang, N. Krishnan, and V. Seifi, “Outdrive to survive: Extracting driver skill from constructor advantage,” Statistics capstone report, Carnegie Mellon Univ., Pittsburgh, PA, USA, 2025. [Online]. Available: <https://www.stat.cmu.edu/capstoneresearch/460files_s25/team9.pdf>

<a id="ref-f1-guide"></a>\[2\]&nbsp; Formula 1, “Everything you need to know about F1: Drivers, teams, cars, circuits and more,” Formula1.com. Accessed: Dec. 24, 2026. [Online]. Available: [https://www.formula1.com/en/latest/article/drivers-teams-cars-circuits-and-more-<br />everything-you-need-to-know-about.7iQfL3Rivf1comzdqV5jwc](https://www.formula1.com/en/latest/article/drivers-teams-cars-circuits-and-more-everything-you-need-to-know-about.7iQfL3Rivf1comzdqV5jwc)

<a id="ref-jolpica"></a>\[3\]&nbsp; Jolpica-F1, “Jolpica-F1 API,” Accessed: Dec. 25, 2026. [Online]. Available: <https://api.jolpi.ca/ergast/f1/>

<a id="ref-tracing"></a>\[4\]&nbsp; TracingInsights, “TracingInsights data repositories,” GitHub. Accessed: Dec. 25, 2026. [Online]. Available: <https://github.com/TracingInsights/>

<a id="ref-fastf1"></a>\[5\]&nbsp; FastF1, “Live timing mirror,” Accessed: Dec. 25, 2026. [Online]. Available: <https://livetiming-mirror.fastf1.dev/static/>

<a id="ref-openf1"></a>\[6\]&nbsp; OpenF1, “OpenF1 API,” Accessed: Dec. 25, 2026. [Online]. Available: <https://openf1.org>

<a id="ref-fia"></a>\[7\]&nbsp; Fédération Internationale de l’Automobile, “FIA event documents,” Accessed: Dec. 25, 2026. [Online]. Available: <https://www.fia.com>

<a id="ref-ciletti2025"></a>\[8\]&nbsp; M. Ciletti, “F1 team radio dataset,” Hugging Face, 2025. Accessed: Dec. 25, 2026. [Online]. Available: <https://huggingface.co/datasets/MikCil/f1-team-radio>

<a id="ref-radford2022"></a>\[9\]&nbsp; A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, “Robust speech recognition via large-scale weak supervision,” 2022, *arXiv:2212.04356*. [Online]. Available: <https://arxiv.org/abs/2212.04356>

<a id="ref-release"></a>\[10\]&nbsp; maxVINstappen, “Who’s Driving F1 dataset, cleaned,” revision 18b9f566, Hugging Face, 2026. Accessed: Dec. 25, 2026. [Online]. Available: <https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned>

<a id="ref-silero"></a>\[11\]&nbsp; Silero Team, *Silero VAD*. Accessed: Dec. 25, 2026. [Online]. Available: <https://github.com/snakers4/silero-vad>

<a id="ref-wespeaker"></a>\[12\]&nbsp; WeSpeaker developers, *WeSpeaker*. Accessed: Dec. 25, 2026. [Online]. Available: <https://github.com/wenet-e2e/wespeaker>

<a id="ref-jadoul2018"></a>\[13\]&nbsp; Y. Jadoul, B. Thompson, and B. de Boer, “Introducing Parselmouth: A Python interface to Praat,” *J. Phonetics*, vol. 71, pp. 1–15, 2018, doi: [10.1016/j.wocn.2018.07.001](https://doi.org/10.1016/j.wocn.2018.07.001).

<a id="ref-python"></a>\[14\]&nbsp; Python Software Foundation, *Python* (Version 3.13). Accessed: Dec. 25, 2026. [Online]. Available: <https://www.python.org>

<a id="ref-pandas"></a>\[15\]&nbsp; pandas development team, *pandas* (Version 2.3.3). Accessed: Dec. 25, 2026. [Online]. Available: <https://pandas.pydata.org>

<a id="ref-numpy"></a>\[16\]&nbsp; NumPy Developers, *NumPy* (Version 2.5.5). Accessed: Dec. 25, 2026. [Online]. Available: <https://numpy.org>

<a id="ref-matplotlib"></a>\[17\]&nbsp; Matplotlib Development Team, *Matplotlib* (Version 3.11.2). Accessed: Dec. 25, 2026. [Online]. Available: <https://matplotlib.org>

<a id="ref-statsmodels"></a>\[18\]&nbsp; statsmodels developers, *statsmodels* (Version 0.15.0). Accessed: Dec. 25, 2026. [Online]. Available: <https://www.statsmodels.org>

<a id="ref-sklearn"></a>\[19\]&nbsp; scikit-learn developers, *scikit-learn* (Version 1.10.0). Accessed: Dec. 25, 2026. [Online]. Available: <https://scikit-learn.org>

<a id="ref-xgboost"></a>\[20\]&nbsp; XGBoost Contributors, *XGBoost* (Version 3.4.1). Accessed: Dec. 25, 2026. [Online]. Available: <https://xgboost.ai>

<a id="ref-pytorch"></a>\[21\]&nbsp; PyTorch Contributors, *PyTorch* (Version 2.15.0). Accessed: Dec. 25, 2026. [Online]. Available: <https://pytorch.org>

<a id="ref-streamlit"></a>\[22\]&nbsp; Snowflake Inc., *Streamlit* (Version 1.69.0). Accessed: Dec. 25, 2026. [Online]. Available: <https://streamlit.io>

<a id="ref-car"></a>\[23\]&nbsp; Carlos.Maciel, “F1 car,” 3D model, Sketchfab. Accessed: Dec. 25, 2026. [Online]. Available: <https://sketchfab.com/3d-models/f1-car-6497a2d5db654120b94a6dfaeddf3b2b>

<a id="ref-commons"></a>\[24\]&nbsp; Wikimedia Commons, “Formula 1 driver photographs,” Accessed: Dec. 25, 2026. [Online]. Available: <https://commons.wikimedia.org>

<!-- new page -->

## 13. Appendix

### 13.1 Every teammate pair in Q1

Figure 8 shows every teammate pair behind the Q1 counts for 2021 to 2025. A pair counts as consistent when its interval excludes zero and the same driver is ahead in more than half of the races.

![Teammate gaps and 95 percent intervals for all pairs and four habits](figures/q1_effects_2021.png "13.5cm")

*Figure 8. Teammate gaps for all 31 pairs, 2021 to 2025, with 95% intervals. Each gap is the first driver minus the second.*

### 13.2 Reproducing from the raw files

Section 6 runs from the cleaned release. A longer run starts from our saved raw files and repeats the cleaning.

1. Download the raw files (12 GB) and the radio clips (4.9 GB), with about 25 GB free.
2. Rebuild the cleaned data with three scripts in `src/`.
3. Run notebook 00a: 1,031 of 1,032 files match the release exactly, and the other is a session log.
4. Run notebooks 00b to 04 for the data checks and Q1 to Q3.
5. Run notebook 00c, the voice step and notebook 05 for Q4.
6. Run notebook 06, which compares 26 result tables with ours (21 without Q4).

Steps 1 to 4 took about 25 minutes on our laptop, without the downloads. Tables that do not depend on the computer must match exactly, while XGBoost and CNN accuracies may differ by 2 points.

The raw files, radio audio, trained networks and reference tables are in private repositories, so a reader needs access from the team. We share the trained network because training is sensitive to the computer: with one processor thread instead of four, a new network named a different driver on 24% of laps. The saved network named the same driver on every lap with 1, 4 and 16 threads.

## 14. Bonus stage

**The challenge.** Our results are spread over several notebooks that need a private 5 GB dataset. We built one interactive page where a reader can see the answer to each question and check it for a driver, teammate, track or season, without the private data or the analysis environment. A filtered view must never look like a tested result.

![The dashboard overview with one answer and chart for each question](figures/bonus_dashboard.png "9cm")

*Figure 9. The dashboard’s overview: one answer and chart per question.*

**What it shows.** The page has six views.

| View | Question | Main charts |
| --- | --- | --- |
| Overview | All four | One number and one small chart for each question |
| Q1 Teammates | Do teammates drive differently? | All 42 pairs, one driver against each teammate, and the speed of both through any turn of the track map |
| Q2 Identify | Can a model name the driver? | How often each driver is recognised, how five models get from a lap to a name, and the most common mix-ups |
| Q2b Same season | Is it easier within one season? | The experiment, its result and the same test in three seasons |
| Q3 Predict | Does style help? | Every race for three methods, and a starting grid where cars can be moved |
| Q4 Radio | Do calls and voice matter? | Every call with its lap time change, and mistakes after calm and stressed messages |

- Each chart can show its method and its data, with a CSV download. “New to F1?” explains 15 racing words.
- An interval needs at least five races, and Q1 never averages 2026 with earlier years, because the cars are new.

**Technical work**

- Streamlit \[[22](#ref-streamlit)\] serves our own component, written in HTML, CSS and JavaScript. The charts are drawn as SVG without a chart library. The car comes from a 3D model \[[23](#ref-car)\] and the driver photos from Wikimedia Commons \[[24](#ref-commons)\], credited in `dashboard/data/photo_credits.csv`.
- The statistics (t-intervals over races and the grid’s logistic regression) run in the browser, so a filter answers at once.
- A build script runs the notebooks and saves small prepared tables. The app needs no database or model training.
- With no season or track filter the page shows the notebook results. With one, it recalculates and says that this is not a new test.

**Working demo.** From the repository root, with Python 3.13 (Windows paths):

1. `python -m venv dashboard/.venv`
2. `dashboard/.venv/Scripts/python -m pip install -r dashboard/requirements.txt`
3. `dashboard/.venv/Scripts/python -m streamlit run dashboard/app.py`

Its 41 automated tests compare the page with the notebook results, and all passed on 25 December 2026.

**Contributions.** Nguyen Hong Khanh: idea, design, data preparation, code and tests. Le Huy Tam: help with building the core component. Do Viet Phuong: the season experiment that one view shows. The results of Q1 to Q4 belong to the authors of each notebook.
