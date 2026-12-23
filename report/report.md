# Who’s Driving? Final report

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 Data Science Programming · **Team:** maxVINstappen · **Code:** [github.com/tamhuylelht-coder/Whos-Driving](https://github.com/tamhuylelht-coder/Whos-Driving)

| Team member | Student ID |
| --- | --- |
| Le Huy Tam (leader) | V202502500 |
| Nguyen Hong Khanh | to add |
| Nguyen The Minh Duc | to add |
| Do Viet Phuong | to add |
| Nguyen Trong Nhan | to add |

## Summary

Formula 1 drivers do have a measurable driving style, but in our data the car is hard to separate from the driver. We used timing, car telemetry and team radio from 2020 to 2026 to answer four questions.

| Question | Answer | Main evidence |
| --- | --- | --- |
| Q1. Do teammates drive differently? | Yes, for many pairs | 75 of 168 teammate comparisons are consistent across races; about 8 would be expected by chance |
| Q2. Can a model name the driver from one lap? | Yes, but partly by the car | A neural network names 59.0% of 2025 laps correctly (random guess 4.2%), but only 27.5% when the driver is in a new team |
| Q3. Does style help predict the race winner? | Not measurably | Backing the pole sitter picks 16 of 24 winners; our model with style picks 14 |
| Q4. Do radio orders and a stressed voice matter? | Orders: a little. Voice: no link found | After a “push” call the driver gains 0.165 s a lap on his teammate; voice stress does not predict time losses |

The working pilot is the set of notebooks in our repository. They run from the verified data to a win chance for every driver in each 2025 race.

## 1. Introduction

### 1.1 Motivation and problem definition

In many sports, athletes have a recognisable style. A footballer has their own way of dribbling, a tennis player may hits the ball in distinctive ways. Does the same holds for Formula 1 drivers? Fast speed and lap-to-lap consistency of drivers make it harder for fan to spot the drivers' style. Fans can say some driver brakes later than others, or a driver carries speed through corners or is more gentle on the tyres. We aim to use race telemetry data to identify whether or not F1 drivers have a recognisable style as fans claim.

This is hard to test, because the race result and raw telemetry traces mixes two things: the quality of the car and the actual skill or style of the driver. So change in a driver telemetry traces between years can be attributed to the car also. If we just analyze raw telemetry traces, we might be picking up features of the car and not the drivers. Our approach is to compare the telemetry traces between teammates, as they have nearly the same car so this is the closest comparison we can get that is car-independent ([Banerjee et al., 2025](#ref-banerjee2025)). However, it is important to note that their cars still have minor difference in setups, therefore, comparing teammates does not remove 100% dependency on the car.

We use that idea to measure driving style, test whether it identifies a driver, and check whether it helps predict who wins.

### 1.2 Research questions

1. **Style.** Do drivers show a measurable, consistent style (braking point, minimum corner speed, throttle use) when they share a car?
2. **Identification.** Can a model name the driver from one anonymous lap?
3. **Prediction.** Does driving style, added to grid position and team pace, predict the race winner better than grid and team pace alone?
4. **Team radio.** Do pit-wall orders change driving, and does stress in the voice come before mistakes?

### 1.3 Scope

- **Races:** the main analysis covers dry race laps from 2021 to 2025. 2020 has different telemetry, and 2026 has new rules and regulations for car design ([Formula 1, n.d.](#ref-f1-guide)), so we use them only where stated.
- **Testing:** the models in Q2 and Q3 learn from 2021 to 2024 and are tested on 2025, a season they never saw.
- **Out of scope:** live predictions, wet races and championship forecasts.

### 1.4 What changed from the proposal

| Proposed | Delivered | Why |
| --- | --- | --- |
| (Q3) Finishing-order model with a simulation of 10,000 races | A race-winner model in the main study. The simulation is in a separate experiment, note the main notebook | A winner model is easier to explain and check with 24 test races |
| (Q1) Mixed-effects model for style | Teammate gaps per race with 95% intervals | Gives the same comparison in a form that is easier to read |
| Web app with a Next.js frontend | Notebooks that run end to end, plus an optional command-line and FastAPI replay | We put correct, reproducible results first |

## 2. Data

### 2.1 Where the data comes from

No single source covers every season, so we combined several public ones and kept a source label on every lap.

| Source | Seasons used | What it gives us |
| --- | --- | --- |
| [Jolpica-F1 API](https://api.jolpi.ca/ergast/f1) | 2020 to 2026 | Calendar, starting grid and results |
| [TracingInsights](https://github.com/TracingInsights/) | 2020 | Lap times and car telemetry |
| [FastF1 mirror](https://livetiming-mirror.fastf1.dev/static/) | 2021 to 2022 | Lap times, car telemetry and position |
| [OpenF1 API](https://api.openf1.org/v1) | 2023 to 2026 | Laps, tyre stints, weather and car telemetry |
| Published team radio (OpenF1 and Hugging Face) | 2020 to 2026 | Audio clips and transcripts |
| [FIA](https://www.fia.com) documents | 2024 to 2026 | Declared car upgrades |

### 2.2 What we have

The cleaned release holds **423,923 laps**, 751 sessions and 37,729 radio clips. Notebooks use 1,032 files (5.13 GB), and each file is checked against a stored SHA-256 fingerprint. Everyone on the team therefore works from exactly the same data.

The telemetry records speed, throttle, brake, gear and engine speed about four times a second.

### 2.3 Access and licence

The cleaned release is a [gated dataset on Hugging Face](https://huggingface.co/datasets/khnhnghyn/Whos-Driving-F1-Dataset-Cleaned) under CC BY-NC-SA 4.0, for non-commercial use with credit. Readers request access once and the first notebook then downloads the files. The race audio sits in a separate private team repository. Our code is under the MIT licence.

### 2.4 Cleaning and preparation

We keep only laps where the driver was free to drive at normal speed. That leaves about 7 in 10 race laps from 2021 to 2026.

| Step | Laps left |
| --- | --- |
| Race laps, 2021 to 2026 | 144,351 |
| Clean laps (for example, no safety car) | 103,017 |
| Dry tyres only | 102,697 |

The other main steps were:

- **Joining sources.** Sessions, driver numbers and clocks were matched across sources, and every timestamp was converted to UTC.
- **Checking lap times.** A lap should equal the sum of its three sectors. This holds within 0.05 s for 99.96% of the 372,037 laps with full timing.
- **Cutting laps into corners.** Each clean lap is split into one piece per corner (section 2.5).
- **Removing frozen data.** Six races had laps where the position feed repeated itself, so we left those races out of Q1.
- **Missing values.** We leave a missing braking or throttle point empty instead of guessing it.
- **Radio.** Clips are matched to the lap when they were recorded, not when they were published. The two differ for 33% of clips.

### 2.5 Cutting laps into corners

**Why we need it.** A lap time hides style: two drivers can set the same time, one by braking late and the other by carrying more speed. On straights the car decides the speed, so drivers differ mostly when they brake, turn and accelerate. A corner is also a fair place to compare teammates, because both drive the same car through the same corner in the same session. Every Q1 habit, and the style features in Q2 and Q3, is measured on these corner pieces.

**How a lap is cut.**

1. **Load** the telemetry of the clean laps of one session. Laps with a frozen feed are dropped.
2. **Choose a corner map.** This is the race’s own map, or a repaired one where the official map is missing, shifted or broken.
3. **Find each corner on each lap.** It is the point where the car passes closest to the corner’s x/y position. The search first looks within 400 m of the expected place, then within 80 m of where the other laps pass, so a lap cannot match a nearby part of the track. A pass further than 15 m from the corner does not count.
4. **Cut.** A piece starts 250 m before and ends 150 m after the corner. Where two corners are closer than that, the cut is halfway between them, so no reading is counted twice.
5. **Flag.** Each piece records how long the feed went without a new reading and whether the piece is good enough to use.

Distance is measured from the car’s speed, not read directly, so we locate corners by position instead of by distance from the line.

**Result.** We cut 251 race and qualifying sessions from 2021 to 2026. Ten more had no clean dry lap, because they were wet, so nothing could be cut. Q1 therefore says nothing about wet driving. We checked the cuts on every session. Readings are never counted in two corners, and we plotted ten corners in each of three races to confirm that the slowest point falls beside the corner mark.

**Known weak spots.**

- **Frozen feed.** In some races the feed keeps repeating its last reading. A check for empty cells misses this, so we measure the longest time without a new reading in each piece. Both public copies of the data fail at the same point, so the fault is most likely at the source.
- **Repaired maps.** We moved or replaced broken maps for some circuits. For two 2026 circuits with no published map, we found corners from the driven line.
- **Shared braking zones.** Where two corners share one braking zone (for example Imola 14 and 15), braking starts in the first piece and the slowest point falls in the second. This is the price of cutting halfway.
- **Flat-out corners.** Some official corners have no dip in speed. They stay in the data but have no braking point.

### 2.6 Limitations of the data

- **Readings are far apart.** At 250 km/h, two readings are about 17 m apart, so a single braking point is approximate.
- **Pedal points are often missing.** Brake start and throttle return are missing in about 6 of 10 corner rows. Speed and gear are missing in about 3%.
- **Sources change over time.** 2020 telemetry was interpolated, so it is not used to train any model.
- **Radio is selected.** Broadcasters choose which clips to publish. Top-three finishers have 2.3 times as many clips per lap as drivers outside the top ten.
- **2022 has no race radio**, because its audio was deleted at the source.

## 3. Exploratory data analysis

The exploration showed that teammates are very close on lap time and that the starting grid is a strong baseline. Both findings shaped our methods.

### 3.1 Teammates are close on lap time

The median gap between teammates is **0.37%**, about 0.33 s on a 90 s lap, across 1,008 team-races. Lap time alone says little about style, so Q1 looks inside the corners instead.

![Histogram of teammate lap time gaps, most below 0.5 percent](figures/02_teammates.png)

*Figure 1. Lap time gap between teammates, 2021 to 2025. The dashed line is the median, 0.37%.*

### 3.2 Cars get faster during a race

Clean laps are 2.97% slower than a driver’s best in the first tenth of a race, and 0.79% slower in the last tenth. Fuel burn, traffic and tyre changes all play a part. We therefore compare teammates within the same race and on the same tyre type.

### 3.3 The grid is hard to beat

Grid and finishing position are strongly related (rank correlation 0.74 for classified finishers). The pole sitter won 57% of the 148 races from 2020 to 2026. Any winner model in Q3 has to beat that simple rule.

![Median finish against grid position, and share of drivers without a classified finish by season](figures/02_grid.png)

*Figure 2. Left: median finish for each starting position. The dashed line means finishing where you started. Right: share of drivers without a classified finish.*

### 3.4 Radio needs checking before use

We found 606 clips with a problem: text too long for its audio, or the same short sound file attached to several drivers. The Q4 results leave out the 18 race clips with impossible transcripts. The full exclusion list came later, so Q4 should be rerun with it.

## 4. Research questions and findings

### 4.1 Q1: Do drivers show a consistent style?

**Yes.** Many teammate pairs differ in the same direction race after race. The difference is clearest in how they return to the throttle.

#### Approach

- **Four habits per clean lap and corner:** where the driver starts braking, the slowest speed, where full throttle returns, and the gear at the slowest point.
- **Common scale:** we subtract the field average at that corner, so different corners can be compared.
- **Teammate gap:** for each pair we take the difference between the two drivers in the same race, on the same tyre type.
- **Consistent pair:** a pair counts as consistent on a habit when both conditions hold:
  - the 95% interval of the gap excludes zero;
  - the same driver is ahead in more than half of the races.
- **Data:** 121 races, 36 drivers and about 1.6 million corner rows.

#### Results

We ran 168 tests (teammate pair × habit) and 75 were consistent. About 8 would look consistent by chance.

| Habit | Consistent pairs, 2021 to 2025 | Stability of the driver’s own number |
| --- | --- | --- |
| Throttle return | 21 of 31 | 0.94 |
| Gear at slowest point | 18 of 31 | 0.93 |
| Minimum corner speed | 14 of 31 | 0.78 |
| Brake start | 9 of 31 | 0.51 |

Stability compares a driver’s odd-numbered and even-numbered races after removing the team average. A value of 1 means the two halves rank drivers the same way.

Three examples show the size of the gaps:

- **Verstappen and Perez:** over 75 races, Verstappen braked 3.6 m later and was 1.9 km/h faster through the corner.
- **Leclerc and Sainz:** Leclerc returned to full throttle 5.5 m later, in 93% of 75 races, with no consistent braking difference.
- **Albon:** he returned to the throttle 9 to 14 m later than three different teammates, which suggests the habit is his own.

![Braking gap between Verstappen and Perez for each race](figures/q1_braking_by_race.png)

*Figure 3. Braking gap between Verstappen and Perez. Each dot is one race, and above zero means Verstappen braked later. The average is 3.6 m.*

#### Discussion

Style is real and measurable, but it is a set of tendencies, not a signature. Some pairs overlap on every habit. Braking is the weakest measure, partly because our readings are about 17 m apart. We ran many tests without a correction, so a few of the 75 are probably chance.

### 4.2 Q2: Can we name the driver from one lap?

**Yes, far better than chance, but much of what the best model recognises is the car.**

#### Approach

We hide the driver’s name and ask three methods to pick from the drivers who have enough earlier laps at that track, about 24 on average. All three learn from 2021 to 2024 and are scored on the same 13,755 laps from 2025.

- **Closest profile:** compares the lap’s four corner habits with each driver’s average and picks the nearest.
- **XGBoost:** learns many small decision trees from the same corner habits, with one model per track.
- **1D CNN:** a neural network that reads the whole lap as five signals: speed, throttle, brake, gear and engine speed.

#### Results

| Method | Correct driver | Correct driver in top 3 |
| --- | --- | --- |
| 1D CNN | 59.0% | 81.6% |
| Closest profile | 28.7% | 50.0% |
| XGBoost | 28.3% | 52.8% |
| 1D CNN trained on shuffled names | 4.3% | 14.8% |
| Random guess | 4.2% | 12.6% |

The CNN was the best method at all 23 test tracks. When we shuffled the drivers’ names in training, it fell to chance, so it learned from real labels.

![Bar chart of driver identification accuracy by method](figures/q2_cnn_comparison.png)

*Figure 4. Share of 2025 laps where the correct driver was the first choice (dark) or in the top three (light).*

#### Driver or car?

To test this, we split the 2025 laps by whether the driver had raced for that team before.

| 2025 laps | Drivers | CNN correct |
| --- | --- | --- |
| Driver in a team he raced for in 2021 to 2024 | 11 | 75.9% |
| Driver in a new team | 6 | 27.5% |

Hamilton is the clearest case. In his first Ferrari season only 2% of his laps were named correctly, and 75% were named as Sainz, who drove that Ferrari before him. Hülkenberg is the exception, at 90% after moving to Sauber. Without him, new-team accuracy is 14.5%.

#### A second experiment, within one season

We also trained a similar network on the early races of each season and tested it on the last eight rounds, for 2023 to 2025. It named the driver on 76.7% of laps, and chose correctly between two teammates 87.0% of the time (chance is 50%). This score is higher because the cars barely change within a season, so it should not be compared directly with 59.0%. The teammate result is the stronger sign of real driving differences, although small sensor differences between two cars could also help.

#### Discussion

The full lap holds far more information than four numbers per corner. The price is that it also describes the car. The honest reading is that our model recognises **a driver in a car**.

### 4.3 Q3: Does style help predict the winner?

**Not by an amount we can confirm.** Starting position is the best simple predictor we found.

#### Approach

Every input is known before the race starts:

- **Grid position.** A pit-lane start counts as last.
- **Team pace.** The team’s average finishing position over its previous five races.
- **Driver style.** The four Q1 habits, averaged over the driver’s earlier races only. A driver with fewer than five such races is treated as average.

We use logistic regression because it is easy to explain and there are only 87 training winners. The model gives each driver a chance of winning, and we pick the highest. We train on 87 races from 2021 to 2024 and test on all 24 races of 2025.

#### Results

| Method | Winners picked | Winner in top 3 | Log loss (lower is better) |
| --- | --- | --- | --- |
| Pole sitter | 16 of 24 | 23 of 24 | not applicable |
| Grid only | 16 of 24 | 23 of 24 | 1.277 |
| Grid + team pace | 12 of 24 | 20 of 24 | 1.340 |
| Grid + team pace + style | 14 of 24 | 23 of 24 | 1.201 |

![Bar chart of 2025 race winners picked by each method](figures/q3_races_won.png)

*Figure 5. Winners picked in the 24 races of 2025, and races where the winner was in the method’s top three.*

Log loss scores the chance each model gave to the real winner, so it uses more information than right or wrong. Style gives the best log loss, but the evidence is weak:

- **The test is small.** We resampled the 24 races 10,000 times. The difference between the style model and grid only ranged from -0.267 to +0.150, which includes zero.
- **The gain looks like speed.** Minimum corner speed alone gives 14 winners. The other three habits without it give 9. Minimum speed is also closely tied to team pace (correlation -0.76).

We checked for leakage by rebuilding every input by hand from earlier races only. All rows matched.

#### A second test on podiums

A separate experiment predicted podiums for the 48 races of 2024 and 2025, using 10,000 simulated races each time. Adding style changed the podium error (Brier score) from 0.0686 to 0.0676. The 95% range of that change, -0.0024 to +0.0003, again includes zero.

#### Discussion

Two different tests agree: style adds little once the grid is known. This makes sense, because qualifying already reflects both the car and the driver. Our team-pace input was also weak, since crashes and strategy affect finishing positions.

### 4.4 Q4: Does team radio change driving or warn of mistakes?

**Push calls come with a small gain in lap time. We found no link between a stressed voice and mistakes.**

#### Approach

We found 8,307 clips recorded during races and labelled 1,171 of them by what the pit wall asked for, such as push, attack or save tyres.

For each order we compare the three laps after the call with the three laps before. We subtract the same change for the teammate, which removes effects that both cars share. Calls near a pit stop or safety car are left out.

For voice, we measure pitch, loudness and speaking rate against the driver’s own normal. A “mistake” is a lap at least 1.5 s slower than the driver’s recent pace.

#### Results: orders

| Order | Calls used | Lap time change against teammate | 95% interval |
| --- | --- | --- | --- |
| Push | 86 | -0.165 s | -0.256 to -0.066 |
| Save tyres | 61 | -0.053 s | -0.201 to +0.080 |
| Attack | 39 | +0.160 s | -0.034 to +0.365 |
| Save car | 30 | +0.028 s | -0.140 to +0.170 |
| Keep pushing | 29 | +0.162 s | -0.049 to +0.363 |

Push is the only lap-time result that survives a strict correction for the 30 tests we ran (Holm p = 0.012). The gain already appears on the lap of the call. The driver may have been speeding up before the engineer spoke, so we cannot say the call caused it.

![Change in lap time, full throttle and coasting after each type of radio order](figures/q4_orders.png)

*Figure 6. Change in the three laps after a call, with 95% intervals. Blue compares with the teammate. Orange also allows for the change just before the call. Black ticks show random laps.*

#### Results: voice

- **The stress measure failed its own check.** Neither pitch, loudness nor speaking rate rose when another car was within one second.
- **Pitch does react to frustration.** It rose by 0.49 standard deviations in clips with frustrated words.
- **No warning of mistakes.** Mistakes followed 5.0% of clips, with an odds ratio of 1.03 (0.73 to 1.46) for a more stressed voice. A value of 1 means no link, and a small link could have been missed.

![Voice measures in battles, and mistake rate by voice stress level](figures/q4_voice.png)

*Figure 7. Left: voice measures barely change in a battle. Right: the mistake rate is similar for calm, normal and stressed voices.*

#### Does radio change our other answers?

We reran the earlier questions with the radio results included.

| Check | Without radio | With radio |
| --- | --- | --- |
| Q1: consistent teammate results, order laps removed | 75 | 76 |
| Q2: closest-profile accuracy, order laps removed | 28.69% | 28.72% |
| Q3: log loss on 2025, radio traits added | 1.201 | 1.202 |

Nothing changed noticeably, so radio is not an input to Q1, Q2 or Q3. This does not prove that orders leave style untouched. Only 1.3% of laps are marked as under an order, and none in 2022, so this check could miss a real effect.

#### Discussion

We can measure what happens after a clear instruction, but broadcast audio is a poor stress meter. One person labelled all the clips, so a second labeller is the most useful next step.

## 5. Limitations and ethics

### 5.1 Limitations across the project

- **Car and driver are not fully separated.** Comparing teammates helps, but setup, strategy and small car differences remain. This affects Q1, Q2 and Q3.
- **One main test season.** Q2 and the main Q3 model are tested on 2025 only. In Q3 one race is worth about 4 percentage points.
- **New drivers are hard to judge.** Q2 leaves out 26% of 2025 laps because the driver had too few earlier laps at that track.
- **Results show links, not causes.** Engineers call “push” when they already see a reason to.
- **Some checks were added after the first results**, mainly in Q3 and Q4. The notebooks mark these.

### 5.2 Ethics

The drivers are real people. Our voice measures describe sound, not anyone’s state of mind, and we make no claim about a driver’s emotions or health. All radio in the study had already been published. The audio and the full transcripts stay out of the public repository, apart from a few short examples in the notebooks, and the data keeps its non-commercial licence.

## 6. Pilot and reproducibility

### 6.1 The pilot

Our pilot is a chain of Jupyter notebooks that runs from data to predictions. For each 2025 race it gives every driver a win chance and saves each method’s pick next to the real winner.

1. **Download and verify** the data against stored fingerprints.
2. **Check the corner files** and explore the data.
3. **Measure style** and compare teammates (Q1).
4. **Name the driver** of each 2025 lap (Q2).
5. **Predict the winner** of each 2025 race (Q3). This writes `q3_predictions.csv`.
6. **Radio analysis** (Q4 and its links to Q1 to Q3). This step needs the private race audio.

The repository also holds an optional replay tool with a command line and a FastAPI service. It shows win and podium chances for past races and accepts a changed starting grid. It needs private radio inputs to build, so it is not part of the core pilot.

### 6.2 How to reproduce our results

You need Python 3.13, about 6 GB of free space, and approved access to the dataset.

1. Clone the repository and create a virtual environment.
2. Run `python -m pip install -r requirements-q2.txt`.
3. Run `hf auth login` with a read-only token.
4. Run the notebooks in the order given in the README.

Package versions and the data version are fixed, random seeds are set, and no file paths need editing. The neural network can differ by about one point between computers. The data is described in `data/README.md`.

### 6.3 Recommendations

- **For fans and commentators:** start with the grid. It picked two in three winners in 2025, and claims about a driver’s style should be backed by a teammate comparison.
- **For anyone building a driver-recognition model:** test it on drivers who changed team. Overall accuracy hides how much the model relies on the car.
- **For anyone using team radio:** treat the voice as weak evidence, and check transcripts against the audio first.

## 7. Conclusion

### 7.1 Main insights

1. **Style exists and can be measured.** Throttle return separates teammates most reliably, and braking point least.
2. **A lap carries a fingerprint, but it belongs to a driver in a car.** Accuracy falls from 75.9% to 27.5% when a driver is in a new team.
3. **Starting position is the best simple predictor of the winner.** Style did not improve on it by an amount we could confirm.
4. **A clear radio call comes with a small change in pace.** We found no sign that a stressed voice warns of a mistake.

### 7.2 Future work

- Separate the car from the driver directly, for example by testing between teammates on a new season.
- Predict podiums or points in the main model, and test on each season in turn, always training on earlier ones.
- Replace team pace with the gap to the fastest qualifying lap.
- Have a second person label a sample of the radio clips, then rerun Q4 with the full exclusion list.
- Turn the replay tool into a public web app that does not need private data.

## 8. Data science life cycle

| Stage | What we did | Main lesson |
| --- | --- | --- |
| Problem definition | Four questions built on comparing teammates | A narrow question is easier to test than “who is the best driver?” |
| Data collection | Combined six types of public source, 2020 to 2026 | Sources change between seasons, so the source must be recorded |
| Cleaning and preparation | Kept clean dry laps, cut them into corners, verified every file | Leaving a value empty is safer than guessing it |
| Exploratory analysis | Studied pace, grid, tyres, telemetry and radio coverage | The grid result gave us the baseline to beat |
| Modelling and analysis | Teammate tests, three identification models, winner models, radio tests | A strong score needs a check on what the model has learned |
| Visualisation and communication | Charts with intervals, results tables and plain-language takeaways | Showing uncertainty changed several of our conclusions |
| Deployment and recommendations | Notebook pilot, fixed data and package versions, optional replay tool | Private inputs limit who can run the work |

## 9. Team contributions

This table follows the notebook credits and commit history in the repository.

| Member | Main work | Reviews |
| --- | --- | --- |
| Le Huy Tam (leader) | Project setup and proposal; Q2 notebook with the closest-profile and XGBoost methods; repository structure and merges | Corner checks, exploration, Q1 and Q3 |
| Nguyen Hong Khanh | Data collection and cleaning pipeline; corner files; exploratory analysis; Q4 radio labels and analysis; links between radio and Q1 to Q3 | Q1 and Q2 |
| Nguyen The Minh Duc | Q1 teammate analysis | Exploratory analysis |
| Do Viet Phuong | Q2 neural network; within-season identification experiment; podium simulation and replay tool |  |
| Nguyen Trong Nhan | Q3 race-winner analysis; new-team check in Q2; final report | Q2 |

## 10. Individual reflections

Each member writes their own: about 150 words on your role, what you built (link your commits or notebook) and what you learned.

### Le Huy Tam

To be written by Tam.

### Nguyen Hong Khanh

To be written by Khanh.

### Nguyen The Minh Duc

To be written by Duc.

### Do Viet Phuong

To be written by Phuong.

### Nguyen Trong Nhan

To be written by Nhan.

## 11. References

**Literature**

- <a id="ref-banerjee2025"></a>Banerjee, S., Kang, W. S., Krishnan, N., & Seifi, V. (2025). *Outdrive to Survive: Extracting driver skill from constructor advantage*. Carnegie Mellon University, Statistics capstone, Spring 2025. [stat.cmu.edu](https://www.stat.cmu.edu/capstoneresearch/460files_s25/team9.pdf)

- <a id="ref-f1-guide"></a>Formula 1. (n.d.). *Everything you need to know about F1 – Drivers, teams, cars, circuits and more*. Formula1.com. Retrieved 24 December 2026, from [formula1.com](https://www.formula1.com/en/latest/article/drivers-teams-cars-circuits-and-more-everything-you-need-to-know-about.7iQfL3Rivf1comzdqV5jwc)

**Data**

- Jolpica-F1 API: [api.jolpi.ca/ergast/f1](https://api.jolpi.ca/ergast/f1)
- OpenF1 API: [api.openf1.org/v1](https://api.openf1.org/v1)
- FastF1 live-timing mirror: [livetiming-mirror.fastf1.dev](https://livetiming-mirror.fastf1.dev/static/)
- TracingInsights: [github.com/TracingInsights](https://github.com/TracingInsights/)
- FIA event documents: [fia.com](https://www.fia.com)
- Team release, revision 18b9f566: [Who’s Driving F1 Dataset, Cleaned](https://huggingface.co/datasets/khnhnghyn/Whos-Driving-F1-Dataset-Cleaned)

**Software**

- Python 3.13, pandas, NumPy, Matplotlib, scikit-learn, statsmodels, XGBoost and PyTorch. Exact versions are in `requirements.txt` and `requirements-q2.txt`.
- Voice tools: Silero VAD, WeSpeaker CAM++, and Praat through Parselmouth.
