# Who’s Driving? Final report

*Telemetry Fingerprints and Race Outcome Prediction in Formula 1*

**Course:** DATA2010 Data Science Programming · **Team:** maxVINstappen · **Code:** [github.com/tamhuylelht-coder/Whos-Driving](https://github.com/tamhuylelht-coder/Whos-Driving)

**Members:** Le Huy Tam (leader), Nguyen Hong Khanh, Nguyen The Minh Duc, Do Viet Phuong, Nguyen Trong Nhan

## Summary

Formula 1 drivers do have a measurable driving style, but in our data the car is hard to separate from the driver.

| Question | Answer | Main evidence |
| --- | --- | --- |
| Q1. Do teammates drive differently? | Yes, for many pairs | 75 of 168 teammate comparisons are consistent across races. About 8 would be expected by chance |
| Q2. Can a model name the driver from one lap? | Yes, but partly by the car | A neural network names 59.0% of 2025 laps correctly (random guess 4.2%), but only 27.5% when the driver is in a new team |
| Q3. Does style help predict the race winner? | Not measurably | Backing the pole sitter picks 16 of 24 winners. Our model with style picks 14 |
| Q4. Do radio orders and a stressed voice matter? | Orders: a little. Voice: no link found | After a “push” call the driver gains 0.14 s a lap on the teammate, and part of it may be recovery from a slow spell |

## 1. Introduction

### 1.1 Motivation and problem definition

In many sports, athletes have a recognisable style. A footballer has their own way of dribbling, and a tennis player may hit the ball in a distinctive way. Does the same hold for Formula 1 drivers? High speed and lap-to-lap consistency make style hard to see. Fans say that one driver brakes later than others, or carries more speed through corners. We use race telemetry to test whether drivers have a recognisable style, as fans claim.

This is hard to test, because telemetry mixes two things: the car and the driver. A change between years can come from either. We therefore compare teammates, who drive nearly the same car ([Banerjee et al., 2025](#ref-banerjee2025)). Their cars still differ in setup, so this does not remove the car completely.

### 1.2 Research questions and scope

1. **Style.** Do drivers show a measurable, consistent style when they share a car?
2. **Identification.** Can a model name the driver from one anonymous lap?
3. **Prediction.** Does driving style, added to grid position and team pace, predict the race winner better than grid and team pace alone?
4. **Team radio.** Do pit-wall orders change driving, and does stress in the voice come before mistakes?

The main analysis covers dry race laps from 2021 to 2025. The models in Q2 and Q3 learn from 2021 to 2024 and are tested on 2025, a season they never saw. 2020 has different telemetry and 2026 has new car rules ([Formula 1, n.d.](#ref-f1-guide)), so we use them only where stated.

### 1.3 What changed from the proposal

| Proposed | Delivered | Why |
| --- | --- | --- |
| Q3: finishing order with 10,000 simulated races | A race-winner model. The simulation is in a separate experiment | Easier to explain and check with 24 test races |
| Q1: mixed-effects model for style | Teammate gaps per race with 95% intervals | The same comparison in a form that is easier to read |
| Web app | Notebooks that run end to end, plus an optional dashboard | Correct, reproducible results came first |

## 2. Data

### 2.1 Sources and size

No single source covers every season, so we combined several public ones and kept a source label on every lap.

| Source | Seasons | What it gives us |
| --- | --- | --- |
| [Jolpica-F1](https://api.jolpi.ca/ergast/f1) | 2020 to 2026 | Calendar, starting grid and results |
| [TracingInsights](https://github.com/TracingInsights/) | 2020 | Lap times and car telemetry |
| [FastF1 mirror](https://livetiming-mirror.fastf1.dev/static/) | 2021 to 2022 | Lap times, car telemetry and position |
| [OpenF1](https://api.openf1.org/v1) | 2023 to 2026 | Laps, tyres, weather and car telemetry |
| Published team radio | 2020 to 2026 | Audio clips and transcripts |

The cleaned release holds **423,923 laps**, 751 sessions and 37,729 radio clips. Telemetry records speed, throttle, brake, gear and engine speed about four times a second. The notebooks use 1,032 files (5.13 GB), each checked against a stored SHA-256 fingerprint, so everyone works from the same data. The release is a [gated dataset on Hugging Face](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned) under CC BY-NC-SA 4.0.

### 2.2 Cleaning and preparation

We keep only laps where the driver was free to drive at normal speed. Of 144,351 race laps from 2021 to 2026, 103,017 are clean (for example, no safety car) and 102,697 of those are on dry tyres. We also:

- **joined the sources** by session, driver number and UTC time;
- **checked lap times**: a lap equals the sum of its three sectors within 0.05 s for 99.96% of 372,037 laps;
- **removed frozen data**: six races where the position feed repeated itself are left out of Q1;
- **left gaps empty**: a missing braking or throttle point is never guessed.

### 2.3 Cutting laps into corners

A lap time hides style: one driver can brake late and another can carry more speed, for the same time. On straights the car decides the speed, so drivers differ mostly in corners. Every Q1 habit, and the style features in Q2 and Q3, is measured on corner pieces.

1. **Load** the telemetry of the clean laps of one session. Laps with a frozen feed are dropped.
2. **Choose a corner map.** This is the race’s own map, or a repaired one where the official map is missing, shifted or broken.
3. **Find each corner on each lap.** It is the point where the car passes closest to the corner’s position. The search stays near the expected place, so a lap cannot match a nearby part of the track, and a pass further than 15 m from the corner does not count.
4. **Cut.** A piece starts 250 m before and ends 150 m after the corner. Where two corners are closer than that, the cut is halfway between them, so no reading is counted twice.
5. **Flag** pieces where the feed went too long without a new reading.

We cut 251 race and qualifying sessions from 2021 to 2026. Ten more were wet and had no clean dry lap, so Q1 says nothing about wet driving. As a check, we plotted ten corners in each of three races and confirmed that the slowest point falls beside the corner mark. Two weak spots remain. Where two corners share one braking zone, braking starts in the first piece and the slowest point falls in the second. Some official corners are taken flat out, so they have no braking point.

### 2.4 Limitations of the data

- **Readings are far apart.** At 250 km/h, two readings are about 17 m apart, so a single braking point is approximate.
- **Pedal points are often missing.** Brake start and throttle return are missing in about 6 of 10 corner rows. Speed and gear are missing in about 3%.
- **Radio is selected.** Broadcasters choose which clips to publish, and the 2022 race audio was deleted at the source.

## 3. Exploratory data analysis

**Teammates are close on lap time.** The median gap is **0.37%**, about 0.33 s on a 90 s lap (Figure 1). Lap time alone says little about style, so Q1 looks inside the corners.

![Histogram of teammate lap time gaps, most below 0.5 percent](figures/02_teammates.png "10.5cm")

*Figure 1. Lap time gap between teammates, 2021 to 2025. The dashed line is the median, 0.37%.*

**Cars get faster during a race.** Clean laps are 2.97% slower than a driver’s best in the first tenth of a race, and 0.79% slower in the last tenth. We therefore compare teammates in the same race and on the same tyre type.

**The grid is hard to beat.** Starting and finishing positions are strongly related (rank correlation 0.74), and the pole sitter won 57% of the 148 races from 2020 to 2026. Any winner model in Q3 has to beat that simple rule (Figure 2).

![Median finish against grid position, and share of drivers without a classified finish by season](figures/02_grid.png "14cm")

*Figure 2. Left: median finish for each starting position. The dashed line means finishing where you started. Right: share of drivers without a classified finish.*

**Radio needs checking before use.** Some transcripts are too long for their audio, and some audio files are copies of the same short sound attached to several drivers. Q4 leaves out 119 race clips: 101 with copied audio, 14 with copied audio and an impossible transcript, and 4 with only an impossible transcript.

## 4. Research questions and findings

### 4.1 Q1: Do drivers show a consistent style?

**Yes.** Many teammate pairs differ in the same direction race after race, most clearly in how they return to the throttle.

**Approach**

- **Four habits per lap and corner:** where braking starts, the slowest speed, where full throttle returns, and the gear at the slowest point.
- **Common scale:** we subtract the field average at that corner, so corners can be compared.
- **Teammate gap:** the difference between two teammates in the same race, on the same tyre type. This is our best control for the car.
- **Consistent pair:** the 95% interval of the gap excludes zero, and the same driver is ahead in more than half of the races.

**Results.** We used 121 races, 36 drivers and about 1.6 million corner rows. Of 168 tests (pair × habit), 75 were consistent. About 8 would be by chance. Stability compares a driver’s odd and even races after removing the team average, and 1 means that both halves rank drivers the same way.

| Habit | Consistent pairs, 2021 to 2025 | Stability |
| --- | --- | --- |
| Throttle return | 21 of 31 | 0.94 |
| Gear at slowest point | 18 of 31 | 0.93 |
| Minimum corner speed | 14 of 31 | 0.78 |
| Brake start | 9 of 31 | 0.51 |

- **Verstappen and Perez:** over 75 races, Verstappen braked 3.6 m later (Figure 3) and was 1.9 km/h faster through the corner.
- **Leclerc and Sainz:** Leclerc returned to full throttle 5.5 m later, in 93% of 75 races, with no consistent braking difference.
- **Albon** returned to the throttle 9 to 14 m later than three different teammates, which suggests that the habit is his own.

![Braking gap between Verstappen and Perez for each race](figures/q1_braking_by_race.png "13.5cm")

*Figure 3. Braking gap between Verstappen and Perez. Each dot is one race. Above zero, Verstappen braked later.*

**Discussion.** Style is real and measurable, but it is a set of tendencies, not a signature. Some pairs overlap on every habit. Braking is the weakest measure, partly because readings are 17 m apart. We did not correct for the number of tests, so a few of the 75 are probably chance.

### 4.2 Q2: Can we name the driver from one lap?

**Yes, far better than chance, but much of what the best model recognises is the car.**

**Approach.** We hide the driver’s name and ask five methods to pick from the drivers with enough earlier laps at that track, about 24 on average. All learn from 2021 to 2024 and are scored on 2025 laps. Together they show whether four numbers per corner are enough, or whether the whole lap is needed.

- **Closest profile** compares the lap’s corner habits with each driver’s average and picks the nearest.
- **Logistic regression, random forest and XGBoost** learn from the same four habits, with one model per track. The first draws straight boundaries between drivers, and the other two combine many decision trees.
- **1D CNN** is a neural network that reads the whole lap as five signals: speed, throttle, brake, gear and engine speed.

**Results.** The CNN was the best method at all 23 test tracks. Among the methods that use the four habits, the simplest model, logistic regression, did as well as random forest. When we shuffled the drivers’ names in training, the CNN fell to chance, so it learned from real labels.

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

![Bar chart of driver identification accuracy by method](figures/q2_cnn_comparison.png "10.5cm")

*Figure 4. Share of 2025 laps where the correct driver was the first choice (dark) or in the top three (light). Methods marked \* (logistic regression and random forest) are scored on 13,785 laps, the others on 13,755.*

**Driver or car?** We split the 2025 laps by whether the driver had raced for that team before. The CNN named 75.9% of laps for the 11 drivers in a known team, but only 27.5% for the 6 in a new team. Hamilton is the clearest case: in his first Ferrari season, 75% of his laps were named as Sainz, who drove that Ferrari before him. Hülkenberg is the exception, at 90% after moving to Sauber.

**Within one season.** We also trained a similar network on the early races of 2023, 2024 and 2025 and tested it on the last eight rounds of each. It named the driver on 74.4% of laps and chose correctly between two teammates 87.3% of the time (chance is 50%). Cars barely change within a season, so 74.4% should not be compared directly with 59.0%. The teammate result is the stronger sign of real driving differences.

**Discussion.** The full lap holds far more information than four numbers per corner, but it also describes the car. The honest reading is that our model recognises **a driver in a car**. A network trained again gives 57.3% to 62.1% over five random seeds, so differences of a few points mean nothing.

### 4.3 Q3: Does style help predict the winner?

**Not by an amount we can confirm.** Starting position is the best simple predictor we found.

**Approach.** Every input is known before the race starts: **grid position**, **team pace** (the team’s average finish over its previous five races) and **driver style** (the four Q1 habits, averaged over earlier races only). We use logistic regression because it is easy to explain and there are only 87 training winners. It gives each driver a chance of winning, and we pick the highest. We train on 87 races from 2021 to 2024 and test on all 24 races of 2025. Rebuilding every input by hand from earlier races confirmed that nothing leaks.

**Results.** Log loss scores the chance each model gave to the real winner, so it uses more information than right or wrong (Figure 5).

| Method | Winners picked | Winner in top 3 | Log loss (lower is better) |
| --- | --- | --- | --- |
| Pole sitter | 16 of 24 | 23 of 24 | not applicable |
| Grid only | 16 of 24 | 23 of 24 | 1.277 |
| Grid + team pace | 12 of 24 | 20 of 24 | 1.340 |
| Grid + team pace + style | 14 of 24 | 23 of 24 | 1.201 |

![Bar chart of 2025 race winners picked by each method](figures/q3_races_won.png "10cm")

*Figure 5. Winners picked in the 24 races of 2025, and races where the winner was in the method’s top three.*

Style gives the best log loss, but the evidence is weak:

- **The test is small.** We resampled the 24 races 10,000 times. The difference between the style model and grid only ranged from -0.267 to +0.150, which includes zero.
- **The gain looks like speed.** Minimum corner speed alone gives 14 winners, and the other three habits give 9. Minimum speed is closely tied to team pace (correlation -0.76).

**Discussion.** Style adds little once the grid is known. This makes sense, because qualifying already reflects both car and driver. A separate experiment on podiums in the 48 races of 2024 and 2025 also found no clear gain: the 95% range of the change in error includes zero. Our team-pace input was weak, since crashes and strategy affect finishing positions.

### 4.4 Q4: Does team radio change driving or warn of mistakes?

**“Push” calls come with a small gain in lap time. We found no link between a stressed voice and mistakes.**

**Approach.** We labelled all 8,307 clips recorded during races by what the pit wall asked for, and 1,636 of them are orders. For each order we compare the three laps after the call with the three laps before, and subtract the same change for the teammate. This removes effects that both cars share. Calls near a pit stop or safety car are left out. For voice, we measure pitch, loudness and speaking rate against the driver’s own normal. A “mistake” is a lap at least 1.5 s slower than the driver’s recent pace.

**Results: orders**

| Order | Calls used | Lap time change against teammate | 95% interval |
| --- | --- | --- | --- |
| Push | 152 | -0.139 s | -0.229 to -0.055 |
| Attack | 139 | +0.059 s | -0.038 to +0.166 |
| Save tyres | 102 | -0.019 s | -0.127 to +0.085 |
| Keep pushing | 74 | +0.074 s | -0.040 to +0.188 |
| Save car | 58 | 0.000 s | -0.123 to +0.140 |

Push is the only result that survives a strict correction for the 30 tests we ran (Holm p = 0.006). However, a push call often follows a slow spell that might end by itself. When we allow for that, the gain shrinks to 0.09 s and its interval reaches zero (orange in Figure 6). We cannot say that the call caused the gain.

![Change in lap time, full throttle and coasting after each type of radio order](figures/q4_orders.png "16cm")

*Figure 6. Change in the three laps after a call, with 95% intervals. Blue compares with the teammate. Orange also allows for the change just before the call. Black ticks show random laps.*

**Results: voice.** The stress measure failed its own check: no voice measure rose when another car was within one second. Pitch did rise in clips with frustrated words (by 0.49 standard deviations). Mistakes followed 5.0% of clips, with an odds ratio of 1.03 (0.73 to 1.46) for a more stressed voice, where 1 means no link. A small link could have been missed.

![Voice measures in battles, and mistake rate by voice stress level](figures/q4_voice.png "14cm")

*Figure 7. Left: voice measures barely change when another car is within one second. Right: the mistake rate is similar for calm, normal and stressed voices.*

**Discussion.** We can measure what happens after a clear instruction, but broadcast audio is a poor stress meter. More than half of the calls in the main test were labelled from the transcript alone and by one person, so a second labeller is the most useful next step.

## 5. Limitations and ethics

- **Car and driver are not fully separated.** This affects Q1, Q2 and Q3.
- **One main test season.** Q2 and Q3 are tested on 2025 only. In Q3 one race is worth about 4 percentage points.
- **New drivers are hard to judge.** Q2 leaves out 26% of 2025 laps, because the driver had too few earlier laps at that track.
- **Results show links, not causes,** and some checks in Q3 and Q4 were added after the first results. The notebooks mark them.
- **The drivers are real people.** Our voice measures describe sound, not anyone’s state of mind. The audio stays private.

## 6. Pilot and reproducibility

Our pilot is a chain of Jupyter notebooks that runs from data to predictions. It verifies the data, checks the corner files, explores the data, compares teammates (Q1), names the driver of each 2025 lap (Q2), gives every driver a win chance for each 2025 race (Q3) and analyses the radio (Q4, which needs the race audio from the gated Hugging Face repository). To reproduce it, use Python 3.13 and follow the README:

1. Run `python -m pip install -r requirements.txt`, then `hf auth login` with approved access to the data.
2. Run the numbered notebooks with the one command in the README.
3. Run `python -m pip install -r report/requirements-report.txt`, then `python report/build_report.py`, which rebuilds this PDF from `report.md` and the new figures.

Package versions, the data version and random seeds are fixed. Training the neural network again on another computer can still change its accuracy by a few points, so we also share the trained network.

## 7. Conclusion

1. **Style exists and can be measured.** Throttle return separates teammates most reliably, and braking point least.
2. **A lap carries a fingerprint, but it belongs to a driver in a car.** Accuracy falls from 75.9% to 27.5% when a driver is in a new team.
3. **Starting position is the best simple predictor of the winner.** Style did not improve on it by an amount we could confirm.
4. **A push call comes with a small gain in pace,** part of which may be recovery. A stressed voice gave no warning of mistakes.

**Recommendations.** Fans and commentators should start with the grid, and back claims about style with a teammate comparison. Anyone building a driver-recognition model should test it on drivers who changed team, because overall accuracy hides how much it relies on the car.

**Future work.** Separate car and driver by testing between teammates on a new season, replace team pace with the gap to the fastest qualifying lap, and have a second person label the radio clips.

## 8. Data science life cycle

| Stage | What we did | Main lesson |
| --- | --- | --- |
| Problem definition | Four questions built on comparing teammates | A narrow question is easier to test |
| Data collection | Combined public sources, 2020 to 2026 | Sources change, so record the source |
| Cleaning | Kept clean dry laps, cut them into corners | An empty value is safer than a guess |
| Exploration | Studied pace, grid, tyres and radio | The grid gave us the baseline to beat |
| Modelling | Teammate tests, five identification models, winner models, radio tests | Check what a good model has learned |
| Communication | Charts with intervals, plain-language takeaways | Uncertainty changed our conclusions |
| Deployment | Notebook pilot with fixed data and versions | Private inputs limit who can run it |

<!-- new page -->

## Team information

**Team leader:** Le Huy Tam. This table follows the notebook credits, the README and the commit history.

| Member | Student ID | Main work | Reviews |
| --- | --- | --- | --- |
| Le Huy Tam (leader) | V202502500 | Project setup and proposal. Q2 with the four corner-habit methods. Repository structure and merges | Exploration, Q1, Q3 and the report |
| Nguyen Hong Khanh | V202502310 | Data collection and cleaning pipeline. Corner files. Exploratory analysis. Q4 radio. Dashboard | Q1, Q2 and Q4 labels |
| Nguyen The Minh Duc | V202502045 | Q1 teammate analysis. Presentation slides | Exploratory analysis |
| Do Viet Phuong | V202502638 | Q2 neural network. Within-season experiment, podium simulation and replay tool | Slides |
| Nguyen Trong Nhan | V202502098 | Q3 race-winner analysis. First draft of the report | Q2, with the new-team check |

<!-- new page -->

## Individual reflections

### Le Huy Tam

To be written by Tam (at most 250 words).

### Nguyen Hong Khanh

My contribution to the "Who's Driving?" project centered on building and evaluating the data that every research question depends on, and on leading Q4 about team radio. With Tam, I gathered and cleaned the Formula 1 data, cut the laps into corners, and built the EDA notebook, along with reviewing Q1 and Q2. From here, I developed the Q4 notebook, which compares each driver with their teammate before and after a radio call, and tests whether a stressed voice comes before mistakes. To check the labels, I listened to some of the clips myself. "Push" calls showed a small gain, while voice stress showed no link to mistakes. I am also partly responsible for the bonus deployment. Telemetry and data scraping were both new to me, so I learned the terms first, brainstormed with Claude to find resources and work out how to execute the collection, then studied the code and edited the outputs using my own F1 knowledge. Apart from that, Q5 taught me to ask whether a result is real or just luck, as radio added no clear gain to our other answers and we agreed to drop it. I also saw how the data science life cycle loops from exploration back to cleaning, and from a teammate's review back to the hypothesis. Duc and Tam were supportive, but clearer planning would have saved us many version control problems, so next time I would agree on the plan first and start with a simple question before going big.

### Nguyen The Minh Duc

To be written by Duc (at most 250 words).

### Do Viet Phuong

To be written by Phuong (at most 250 words).

### Nguyen Trong Nhan

To be written by Nhan (at most 250 words).

<!-- new page -->

## References

**Literature**

- <a id="ref-banerjee2025"></a>Banerjee, S., Kang, W. S., Krishnan, N., & Seifi, V. (2025). *Outdrive to Survive: Extracting driver skill from constructor advantage*. Carnegie Mellon University, Statistics capstone, Spring 2025. [stat.cmu.edu](https://www.stat.cmu.edu/capstoneresearch/460files_s25/team9.pdf)
- <a id="ref-f1-guide"></a>Formula 1. (n.d.). *Everything you need to know about F1 – Drivers, teams, cars, circuits and more*. Formula1.com. Retrieved 24 December 2026, from [formula1.com](https://www.formula1.com/en/latest/article/drivers-teams-cars-circuits-and-more-everything-you-need-to-know-about.7iQfL3Rivf1comzdqV5jwc)

**Data**

- Jolpica-F1 API: [api.jolpi.ca/ergast/f1](https://api.jolpi.ca/ergast/f1)
- OpenF1 API: [api.openf1.org/v1](https://api.openf1.org/v1)
- FastF1 live-timing mirror: [livetiming-mirror.fastf1.dev](https://livetiming-mirror.fastf1.dev/static/)
- TracingInsights: [github.com/TracingInsights](https://github.com/TracingInsights/)
- FIA event documents: [fia.com](https://www.fia.com)
- Team release, revision 18b9f566: [Who’s Driving F1 Dataset, Cleaned](https://huggingface.co/datasets/maxVinstappen/Whos-Driving-F1-Dataset-Cleaned)

**Software**

- Python 3.13, pandas, NumPy, Matplotlib, scikit-learn, statsmodels, XGBoost and PyTorch. Exact versions are in `requirements.txt`.
- Voice tools: Silero VAD, WeSpeaker CAM++, and Praat through Parselmouth.
