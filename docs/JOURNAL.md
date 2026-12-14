# ATOM Project Journal

A recap of each phase, written when the phase is finished: what we did, what we saw, what we learned and what we decided.
Each decision's reason lives in the [Decision Log](DECISIONS.md).

---

## Phase 1 · Choosing the dataset (Issue #1) · 25–26 Nov 2026

### Goal
Find a public, well-documented flight-price dataset that fits ATOM: predict ticket prices (regression), and possibly a "buy now or wait" extension.

### What we did
1. **Read the course materials** to stay in scope. Key requirements: the dataset must be public and well documented; cross-validation is expected; the defense focuses most on the data (why this dataset, how it was cleaned, why each algorithm).
2. **Compared three candidate datasets** and checked each license at the source:

   | Option | Dataset | Size | License | Outcome |
   |---|---|---|---|---|
   | A | EaseMyTrip flights (India, Feb–Mar 2022) | 55 MB, ~300k rows | CC0 | Rejected: we preferred US data with repeated price checks per flight |
   | B | [Expedia flights (USA, Apr–Oct 2022)](https://www.kaggle.com/datasets/dilwong/flightprices) by Dillon Wong | 31 GB, 82M rows | CC BY 4.0 | **Chosen** |
   | C | US DOT Consumer Airfare Report, Table 1a (1993–2026) | ~10 MB, ~262k rows | Public domain | Rejected: each row is a route's quarterly *average* fare, not a ticket, so buy-or-wait is impossible |

3. **Downloaded option B** from Kaggle (5.9 GB zipped, one file: `itineraries.csv`, 31 GB unzipped). We read it straight from the zip, so it never needed unzipping.
4. **Cut it down to 3% of flights** with [scripts/make_sample.py](../scripts/make_sample.py).
5. **Set up the project**: Python with `uv`, plus pandas, scikit-learn, matplotlib and Jupyter. Data files and Kaggle keys are excluded from git.
6. **First look at the data** in [notebooks/01_explore.ipynb](../notebooks/01_explore.ipynb): size, first rows, missing values, price summary, one flight's price over time.

### What we learned
- **How the data was collected:** a program checked Expedia every day and recorded ticket prices, not real people's searches. So **the same flight appears many times**, once per day it was checked. That's what makes buy-or-wait possible.
- **The data is too big for memory:** 31 GB against 16 GB of RAM. Reading it piece by piece works, but training a model needs all rows in memory at once, so we had to cut it.
- **Sampling random rows would break each flight's price history.** So we sampled whole flights: we turned each flight's ID (`legId`) into a fixed number from 0 to 99 and kept flights below 3. That's reproducible: the same flights are chosen every time.
- **Leakage traps we spotted early:**
  - `baseFare` is almost the same as the target `totalFare`, so it must be removed.
  - `legId` is an ID, not a feature (the model would memorize it), but we keep it to split by flight.
  - The same flight on nearby days in both training and test would let the model peek, so the split must be **by flight, not by row**.

### Result
| | Full dataset | Our sample |
|---|---|---|
| Rows | 82,138,753 | **2,461,647** (3.00%) |
| Unique flights | — | **179,952** |
| Size | 31 GB | **214 MB** (`data/processed/flights_sample_3pct.parquet`) |

### Decisions made
[#1 Regression first](DECISIONS.md) · [#2 Expedia dataset](DECISIONS.md) · [#3 Sample whole flights](DECISIONS.md)

### Challenges
- Dataset size was larger than the computer's memory, which we solved by sampling whole flights.
- Licenses weren't visible in web searches, so we confirmed them through Kaggle's own dataset information.

---

## Phase 2 · Exploring the data (EDA) · 26 Nov–5 Dec 2026 · completed

### Goal
Understand the sample before cleaning it: what drives price, which columns are useful, and where the leakage risks are.

### What we did
Eight charts plus follow-up tables in [notebooks/01_explore.ipynb](../notebooks/01_explore.ipynb). No rows were removed and no values filled: analysis only.

### Key findings
| Topic | Finding | Lesson / implication |
|---|---|---|
| Price shape (chart 1) | Right-skewed: most fares $200–500, tail to $4,762; mean $340, median $304 | Biggest errors will come from rare expensive tickets |
| Cabin | Share over $1,500: economy 0.09%, premium economy 1.3%, first 48%, business 67% | **Anas's catch:** compare shares, not raw counts (economy is 99.7% of rows, so it dominates every range). Cabin drives expensive prices |
| Days before departure (chart 2) | Cheapest ~45 days out (~$318), dearest on the last day (~$388); jumps at 14 and 7 days | Key feature; must be created (`flightDate − searchDate`) |
| Bump 50–60 days out | A mix effect: early searches were for pricey June flights. Same month at 31–45 vs 46–60 days: almost no difference | **Flight month** is a key feature; averages mislead when the mix changes |
| Non-stop vs connecting (chart 3) | $251 vs $373, but connecting trips are longer; at equal distance the gap is small | Distance is a key feature; non-stop still adds a little |
| Correlations (chart 4) | baseFare 0.997, distance 0.49, duration 0.43, basic economy −0.34, days_left only −0.06 | baseFare is **leakage**. Basic economy is a feature we had missed. Low correlation ≠ useless (it misses curves) |
| Missing values | Distance 7.5% missing, 84% of it Spirit; hidden `None` text in segment distances | Fill distance from the **same route**, not the overall average |
| Flight IDs | One `legId` covered two different Spirit flights | Don't trust an ID blindly (fuller audit in Phase 3) |
| Airlines (charts 5–6) | Overall means range from Spirit $197 to multi-airline $572. Matched LGA→ORD comparison (57 date pairs): American cheapest | **Anas's catch:** compare the same routes and dates, not overall averages |
| Routes (chart 7) | Matched DFW routes at similar distance: LGA $199 vs PHL $377 | Airports add information beyond distance |
| Seats (chart 8) | Zero seats is 96% Spirit, with a low mean fare; the meaning of zero is unverified | Keep as a candidate; don't assume "sold out" |
| Fare basis code | 12,365 codes; one code spans $217–$3,162 | Too many categories, and availability at prediction time is unverified |

### Decisions made
#4 matched comparisons · #5 keep airports · #6 keep seats (candidate) · #7 derive days-left and month · #8 omit fare basis code. Reasons are in the [Decision Log](DECISIONS.md).

### Challenges
Misleading averages (base rates, seasonal mix, distance) needed follow-up checks. Exact matching left only 3 departure dates per comparison. A sandbox blocked Jupyter's kernel ports; enabling them fixed it.

---

## Phase 3 · Preprocessing · 5–6 Dec 2026 · completed

### Goal
Turn the sample into clean model inputs with a flight-level split and training-only preprocessing.

### What we did (in order)
1. **Economy scope (#9):** kept tickets with `coach` on every leg. 2,455,411 rows kept, 6,236 excluded (premium or mixed cabin).
2. **Flight-ID audit (#10):** checking route *and* date found **17 conflicting IDs (642 rows)**, not 2. This corrected the Phase 2 count. Kept the original IDs as split groups, so conflicting rows stay together.
3. **Split:** `GroupShuffleSplit` 80/20 by `legId`, seed 42. Training 1,967,694 rows / 141,928 IDs; test 487,717 / 35,483. **0 shared IDs.**
4. **Inputs:** 12 raw columns: origin, destination, distance, non-stop, basic economy, seats, days left, flight month, airline sequence, duration (min), elapsed days, refundable. Target `totalFare` stays in USD. `baseFare`, fare code and ID are excluded.
5. **Airline order (#11, #12):** **Anas's catch:** sorting the airline names erased which airline flew which leg. Now we keep the exact order (111 sequences).
6. **Distance filling:** `RouteDistanceImputer` learns route medians (235 routes) from training only. All 147,405 training and 37,843 test gaps filled; the fallback median of 1,467 mi was never needed.
7. **Encoding (#13):** one-hot for airports, airline and month (151 columns); numbers kept numeric. **12 inputs → 159 columns.**
8. **Scaling:** optional `StandardScaler` on the 5 numeric inputs, for linear regression and MLP; trees use the unscaled version.
9. **Elapsed days and refundable (#14):** elapsed days verified on all training rows (calendar days between departure and arrival). Refundable is very rare: 17 rows across 6 flights.

Reusable code: [scripts/preprocessing.py](../scripts/preprocessing.py) (`make_preprocessor(scale_numeric=...)`); 7 unit tests pass.

### Checks and open questions
- Data quality: 0 exact duplicate rows, 0 bad prices, 0 missing non-distance inputs, 0 forbidden columns in X.
- Box plot: 25,872 training prices (1.31%) are above the upper fence. They are mostly long, connecting trips, so they were **kept**: unusual is not an error.
- Zero seats: Spirit is 100% zero and Sun Country 94%. Every zero was recorded 1–60 days before the flight. Meaning unknown, so it stays as recorded; compare with and without it in CV.
- Problem hit: a notebook kernel kept an old module version (ImportError); fixed with `importlib.reload`.
- Mistake caught: Phase 3 was declared closed too early and reopened for final review. It was closed properly after Anas's Run All on 6 Dec.

### Decisions made
#9–#14. Reasons are in the [Decision Log](DECISIONS.md).

### Source-column inventory (defense reference)
| Column(s) | Role |
|---|---|
| `totalFare` | Target (USD, untransformed) |
| `legId` | Split/CV group only, never an input |
| `startingAirport`, `destinationAirport` | One-hot inputs |
| `totalTravelDistance` | Numeric; gaps filled from training route medians |
| `isNonStop`, `isBasicEconomy`, `isRefundable` | 0/1 inputs |
| `seatsRemaining` | Numeric candidate; meaning of zero unverified |
| `flightDate`, `searchDate` | → `days_left` (numeric), `flight_month` (one-hot) |
| `travelDuration` | → `duration_min` |
| `elapsedDays` | Numeric candidate |
| `segmentsAirlineName` | → ordered `airline` sequence (one-hot) |
| `segmentsCabinCode` | Scope filter only |
| `baseFare` | Excluded: leakage |
| `fareBasisCode` | Excluded: decision #8 |
| Segment times, segment airports, airline codes, equipment, per-leg duration/distance | Not used in v1; untested, not proven useless |

### Oral-defense summary
1. Economy only (99.75% of the sample); expensive tickets kept unless proven wrong.
2. Split by flight ID **before** learning anything, so one flight's repeated checks can't appear on both sides.
3. Price is the label; leakage removed; days left, month and duration derived; airline order preserved.
4. Missing distance filled from training-route medians; categories one-hot encoded; optional scaling uses training statistics only.
5. Every CV fold refits the whole pipeline on its own training rows. Test is used once, at the end.

---

## Phase 4 · Modeling · 6–12 Dec 2026 · completed

### Goal
Find the most accurate way to predict economy `totalFare`, choosing it fairly using training data only.

### What we did
1. **Fair scoring method.** Grouped 5-fold cross-validation (`GroupKFold`) on the training set: split training flights into 5 groups, learn from 4, score on the 5th, repeat so every group is scored once. All checks of one flight stay in one group (0 shared IDs per fold), like the train/test split. The test set stays hidden: choosing a model by test score would tune to the exam.
2. **Metric: MAE**, the average number of dollars a prediction is off. Lower is better.
3. **Pipelines.** Every model is `Phase 3 preprocessing + algorithm` in one pipeline, so route medians, category lists and scaling are re-learned from the 4 study groups in each round and the scored group never leaks in. `scripts/data.py` rebuilds the exact Phase 3 split; `make_preprocessor` gained `dense=True` (trees) and `exclude=` (feature tests).
4. **Models, simplest first**, each tuned on one key setting (hyperparameter) with the same CV:
   - **Baseline:** always predict the training average (the bar to beat).
   - **Linear regression:** price = starting amount + Σ(weight × input); weights found by least squares.
   - **Decision tree:** yes/no questions ending in a leaf price; tuned `max_depth`.
   - **MLP (neural network):** layers of neurons trained by backpropagation over epochs; tuned layer sizes.
   - **Random forest** (decision #15): many trees averaged; tuned `max_depth`.
5. **Seats check** (decision #6 follow-up): best model with vs without `seatsRemaining`.

### Results (grouped 5-fold CV on training data)
| Model | Best setting | Training MAE | **Validation MAE** | Std |
|---|---|---:|---:|---:|
| Baseline (average) | – | – | $147.02 | $0.27 |
| Linear regression | scaled inputs | – | $86.19 | $0.23 |
| Decision tree | depth 20 | $51.09 | $72.93 | $0.48 |
| MLP | layers (128, 64), 30 epochs | $59.35 | $66.95 | $0.84 |
| **Random forest** | **50 trees, depth 30, 30% columns** | $26.17 | **$63.64** | $0.38 |

Tuning detail: tree depth 5/10/15/20/25/none → $97.45/$82.53/$74.67/**$72.93**/$74.71/$82.14. MLP (64,) $70.34. Forest depth 20/**30**/40 → $66.56/**$63.64**/$64.46.
Seats: forest without seats $64.85, worse in all 5 folds by $1.05–$1.32 → kept (decision #16).

### How random forest works (our chosen algorithm)
1. **Many trees.** Build 50 decision trees instead of one.
2. **Each tree sees a different random sample of training rows** (drawn with replacement, called *bootstrap*), so each tree learns slightly different patterns.
3. **Each question considers a random 30% of the columns** (`max_features=0.3`). One tree might split on distance where another must use month or airline instead, so the trees don't all copy each other.
4. **Each tree grows up to depth 30** and gives a price for a ticket. **The forest's prediction is the average of the 50 prices.**
5. **Why it beats one tree:** a single deep tree memorizes quirks of its rows (overfitting). Different trees make *different* mistakes, so averaging cancels many of them. That's why the forest can grow deeper (30 vs 20) yet still score better on unseen flights ($63.64 vs $72.93).

Example (made-up numbers): three trees price a ticket at $310, $290 and $330 → forest says $310. If one tree had a quirky $450, the others pull the average back toward the typical price.

### What we learned
- **Overfitting vs underfitting:** an unlimited tree was $3 off on its study rows but $82 on new flights (memorizing); a depth-5 tree was $97 on both (too simple). The best setting sits in between and is found by CV, not by training error.
- **Using features matters:** even linear regression cut the baseline's error by 41%; flexible models (tree, MLP, forest) capture curves and combinations (e.g. month × route) that a straight-line formula can't.
- **Algorithm vs model** (Anas's catch): random forest is the algorithm; the *model* is that algorithm with our exact settings and inputs, trained on data. CV's 5 forests were throwaway copies used only to score the settings.
- **A small gain can still be real** if it is consistent across all folds (seats: ~$1.21 in every fold, fold spread ~$0.35).

### Decisions made
#15 model shortlist (course models + random forest) · #16 keep seats as recorded · #17 final model: random forest (50 trees, depth 30, `max_features=0.3`). Reasons are in the [Decision Log](DECISIONS.md).

### Challenges
- **Speed:** a tree on the sparse matrix took >10 minutes per fit; a dense float32 matrix took ~10 seconds.
- **Memory/heat:** a large (256, 128) MLP ran >45 min with ~9 GB of swap and was dropped; unlimited-depth forests were skipped for memory; forests used all 10 cores (the Mac ran hot).
- **Process:** Anas switched to build-first, explain-as-we-go because of the deadline, and asked for the journal to hold milestones only.

### Limits
- CV scores are estimates from training data; the honest final number comes from the one-time test evaluation (Phase 5).
- Tuning was light: one setting per model, a few values each, fixed seeds. Other settings (more trees, learning rates) were not explored.
- `seatsRemaining` helps slightly, but its zero meaning (Spirit/Sun Country) is still unverified.

### Handoff to Phase 5 · Evaluation
- Refit the final pipeline (decision #17) once on all 1,967,694 training rows; predict the 487,717 test rows **once**; report test MAE (plus RMSE/R² if useful) next to the CV estimate.
- Charts: predicted vs real price, errors by price range/airline/route, so a good average can't hide weak groups.
- Final full-notebook run (12 Dec) reproduced every number above with no errors; its outputs are saved in `notebooks/03_modeling.ipynb`.

---

## Phase 5 · Evaluation · 12 Dec 2026 · completed

### Goal
Measure the final model honestly on flights it has never seen, and find where it works well or struggles.

### What we did
- `notebooks/04_evaluate.ipynb`: refit the decision #17 pipeline (random forest, 50 trees, depth 30, `max_features=0.3`, full preprocessing) on all 1,967,694 training rows (59 s), then predicted the 487,717 test rows (35,483 unseen flights) **once**. No setting was changed after seeing test results.
- Saved the fitted model to `data/models/atom_random_forest.joblib` (git-ignored, **645 MB** compressed) for the demo.
- Added percentage-error metrics and three error charts.

### Results (test set)
| | MAE | RMSE | R² |
|---|---:|---:|---:|
| **Random forest (final)** | **$63.61** | $98.33 | 0.731 |
| Baseline (training average) | $147.54 | $189.51 | 0.000 |

- **Test MAE $63.61 vs CV estimate $63.64:** grouped CV predicted real performance almost exactly, which supports the method.
- Metrics are regression metrics (the course's examples, such as accuracy, precision, recall, F1 and ROC-AUC, are for classification): MAE, RMSE, R² above, plus percentage errors: **MAPE 22.1%** (Mean Absolute Percentage Error; median 14.7%), **61.0% of tickets within ±20%** of the real price, 37.9% within ±10%, 55.4% within ±$50. R² 0.73 = explains ~73% of price variation.
- Error by real price: < $150 $45 · $150–300 $51 · $300–500 $63 · $500–800 $86 · **$800+ $267** (8,640 tickets). Predictions track the diagonal up to ~$800, then spread out and tend to come in too low.
- Error by airline group: Spirit $56, Multiple airlines $58, American $58, United $66, Delta $67, Frontier $71, JetBlue $73, Alaska $80, Sun Country $100 (1,619 tickets).

### What we learned
- An honest validation method pays off: the CV estimate matched the final exam score.
- The model is strongest on common, cheaper fares and weakest on rare expensive ones, matching the EDA finding of right-skewed prices (fewer examples to learn from).

### Limits
- Test = held-out flights from the same 2022 period, not future dates; performance on later years is unknown.
- Economy only; premium cabins are out of scope.
- RMSE well above MAE: a minority of large misses, mostly $800+ fares.

### Handoff to Phase 6 · Report, demo and defense
- Defense prep is #1: three privately sent, same-looking cheat sheets (deep / medium / simple) covering the whole project.
- Demo: a notebook prediction cell + a minimal, clean Streamlit page. Handle the 645 MB model (load time; can't go on GitHub).
- Report from the journal; slides just in case.

---

## Phase 6 · Report, demo and defense · 13 Dec 2026 · in progress

### Running notes

**Defense cheat sheets** · 13 Dec 2026
- Wrote three private defense cheat sheets **outside the repo** (`~/Projects/ATOM-docs/`), each sent privately by Anas: same title, sections and numbers, different depth. The two shared versions explain every term in plain words with an everyday example, a contrast (e.g. supervised vs unsupervised, regression vs classification) and its ATOM mapping, in a catchy short-video style, per Anas's feedback.

**Demo A · Notebook prediction** · 13 Dec 2026
- `demo/predict.py` + `demo/demo.ipynb`: load the saved model (~5 s), enter route, airline, non-stop, basic economy, flight date and booking date, and get a price. Distance is left missing for the model's route-median step; duration/seats/elapsed days come from typical **training** itineraries (`data/models/demo_lookup.csv`, 3,544 combinations, git-ignored). Choices are limited to combinations seen in training.
- Example: JFK→LAX, Delta non-stop, 15 Jul 2022, booked 44 days ahead → **$505**.
- Notebook style (Anas): each notebook is now a title plus one line, with a one-line label above every code cell; long explanations live in the journal and cheat sheets. Applied to notebooks 01–05 (markdown only; code and outputs unchanged).

**14-day price view → future work** · 13 Dec 2026
- Anas asked whether the demo could show a 14-day price outlook by re-running the model with different booking dates. Technically possible, but tested curves (JFK→LAX, ATL→BOS, ORD→DEN for 20 Jul) zigzag by $20–60 day to day with no clear trend, smaller than the model's $64 average error, so they mostly show noise.
- Anas's point, accepted: "buy now or wait" itself is software logic on top of a forecast (wait if any future predicted price is below today's). The real future work is a **forecasting model accurate at day-to-day changes for the same flight**, trained on earlier dates and tested on later ones. Likely to stay undone because of the deadline. The demo shows one price.

**Demo B · Web page design** · 13 Dec 2026
- Mocked options on a design canvas, in IFBA's look (navy/teal/coral, Arial, the IFBA mark beside "ATOM"). After Anas asked for a result that feels "intelligent", every option uses real model facts only: the 50 trees' actual votes for the example flight ($454–$564, average $505), the real pipeline steps (distance filled 2,458 mi → 159 features → 50 trees → averaged in 0.04 s) and the route's usual training fares ($359–$489).
- Anas chose **D · Forest run**: an animated run where the steps tick, 50 trees light up and drop their votes, a running-average needle settles, then the final price appears with its likely range (±$64) and route context. Tagline pending.

**Demo B · Web page built** · 13 Dec 2026
- `demo/app.py` (Streamlit, run with `uv run streamlit run demo/app.py`) + `demo/forest_run.html` (the animated panel) + `demo/logo.svg` (IFBA mark) + `.streamlit/config.toml` (IFBA colours, usage stats off). Streamlit added to the project.
- `demo/predict.py` gained `explain()`: every tree's real vote, the filled distance, feature count, timing, ±$63.61 test error and the route's usual training fares (middle half, 25th–75th percentile); plus `nonstop_options()`. Booking must be 1–60 days before the flight, the range in our data; flight dates are limited to 17 Apr–19 Nov 2022.
- Checked: headless Streamlit app test (first load, predict JFK→LAX $504.61 "Above usual", ATL→BOS $434.78, an October flight $274.26, with no errors), panel JS syntax and a full render of the animation with real data (50 dots, final price, axis), and the server starts and answers its health check. Not yet checked: Anas viewing it in a real browser and on phone width.

**Discussion format news → code cleanup** · 13 Dec 2026
- News from other classes: the lecturer's discussion focuses on the code ("show me the function that handled missing values / did the preprocessing"), and asks about missing values and duplicates. Anas decided: no slides; prepare with the code, the model and the docs (decision #18). Demo moved to `demo/` (decision #19).
- Reorganized the code into one script per pipeline phase, without changing the model: `data.py` (`load_sample`, `keep_economy`, `split_by_flight`, `make_inputs`), `preprocessing.py` (`RouteDistanceImputer`, `make_preprocessor`), new `models.py` (`make_*` per model, `cross_validate_mae`, `make_final_model`) and new `evaluate.py` (`regression_scores`, `percentage_scores`). Notebooks 01–04 call these instead of repeating code.
- Checked, not assumed: the new split is identical to the old one; notebooks 01–02 re-run with the same numbers; notebook 03's old and new code gave identical outputs side by side on 1,500 flights (full-data results kept, no retraining); notebook 04's scores and charts match using the saved model (test MAE $63.612, RMSE $98.331, R² 0.731); `make_final_model()` has the same 47 settings as the saved model; 9 unit tests pass.
- Duplicates: 0 exact duplicate rows in the whole sample. 2.35% of training rows match on the 12 inputs + price but differ in columns we don't feed the model (flight ID, search date, fare code), so they're real tickets. The real repeat, the same flight on many search days (~14 rows per flight), is handled by the split by flight.
- `docs/CODE_MAP.md`: which file and function does each step, and how the code flows. The cheat sheets stay as sent; code prep gets its own document.


**Code Guide PDFs** · 13 Dec 2026
- Three private Code Guide PDFs outside the repo (deep / medium / simple; same title, 10 sections and numbers): where each phase lives, every key function with its real code (highlighted, pulled straight from `scripts/`), a "show me the function that…" table incl. duplicates, code words, the end-to-end flow and VS Code shortcuts. The cheat sheets stay as sent.

**Report and README** · 13 Dec 2026
- Project report PDF (kept outside the repo, with the team's student IDs on the cover) with 7 figures taken from the notebooks' saved outputs. Sections follow the course guideline: problem, data, EDA, preprocessing, model selection, implementation (code listings pulled from `scripts/`), results, limitations, conclusions/future work, references.
- README: summary, results, project structure and a "how to run" (install, data, notebooks in order with run times, tests, demo).
