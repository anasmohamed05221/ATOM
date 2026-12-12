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

## Phase 4 · Modeling · 6 Dec 2026 · in progress

### Running notes

**Setup and evaluation method** · 11 Dec 2026
- Added `scripts/data.py` (`load_split`) so modeling notebooks rebuild the exact Phase 3 split (asserted: 1,967,694 training rows / 141,928 IDs; test 487,717 / 35,483, kept unused).
- Model comparison uses **grouped 5-fold cross-validation** (`GroupKFold`) on training only: learn from 4 groups of flights, score on the 5th, repeat 5 times. Each fold: ~1.57M fitting rows, ~394k validation rows, **0 shared flight IDs**. The test set is used once, at the end, so choosing a model never tunes to the exam.
- Metric: **MAE**, the average number of dollars a prediction is off.

**Baseline: always predict the average** · 11 Dec 2026
- `DummyRegressor(strategy='mean')` learns each fold's average price (~$338) and predicts it for every ticket, ignoring all inputs.
- **CV MAE $147.02** (folds $146.74–$147.31, std $0.27). This is the bar every real model must beat; the tight fold range shows the score is stable.

**Model shortlist · Decision #15** · 11 Dec 2026
- Compare linear regression, decision tree and MLP (taught in the course) plus **random forest**, which Anas added because it is usually a strong contender for table data. Its benefit is unmeasured until CV runs.

**Working-style changes** · 11 Dec 2026
- Anas switched to build-first, explain-as-we-go (deadline near), one short part per message, and a commit message after each step.
- The journal records milestones only (results, decisions, catches, problems), not every question and answer. Earlier Phase 4 Q&A entries were condensed into the notes above.

**Linear regression** · 11 Dec 2026
- Pipeline = `make_preprocessor(scale_numeric=True)` + `LinearRegression`, refitted inside every fold (route medians, categories and scaling learn from fitting rows only).
- **CV MAE $86.19** (folds $85.80–$86.38, std $0.23) vs baseline $147.02: about **41% fewer dollars off**. The features clearly carry price information.
- Added a "look inside" cell: fitted once on all training rows (unscaled) to show one ticket's prediction as a receipt of weights. ATL→BOS, 947 mi, non-stop, April, 1 day out: predicted $290.77 vs real $300.10. Weights are shared among related inputs, so single weights aren't causes.

**Decision tree** · 11 Dec 2026
- Problem hit: a tree on the sparse encoded matrix ran >10 minutes for one fit without finishing. Added `make_preprocessor(dense=True)` (float32 array, same values; new 8th unit test passes): ~10 seconds per fit.
- Tuned `max_depth` with the same grouped CV (unscaled pipeline):

  | max_depth | Training MAE | Validation MAE |
  |---|---:|---:|
  | 5 | $97.33 | $97.45 |
  | 10 | $81.19 | $82.53 |
  | 15 | $67.38 | $74.67 |
  | **20** | $51.09 | **$72.93** |
  | 25 | $33.51 | $74.71 |
  | no limit | $3.35 | $82.14 |

- **Best: depth 20, CV MAE $72.93** (std $0.48), beating linear regression ($86.19). Unlimited depth shows **overfitting**: $3 off on its study rows but $82 on unseen flights (it memorizes). Too shallow underfits (depth 5: $97 on both).

**MLP (neural network)** · 11–12 Dec 2026
- Pipeline = scaled preprocessing + `MLPRegressor` (ReLU, Adam, 30 epochs fixed, seed 42), same grouped CV. Anas related it to the course's backpropagation lecture (forward pass → error → backpropagate → update weights, per epoch).
- Problem hit: a 3-size run including a (256, 128) network ran >45 min with ~9 GB of swap and was stopped. Dropped that size; reran the two smaller ones with per-fold progress (~45 s and ~100 s per fold). Full notebook rerun confirmed the same numbers, no errors.

  | Hidden layers | Training MAE | Validation MAE | Std |
  |---|---:|---:|---:|
  | (64,) | $68.47 | $70.34 | $0.66 |
  | **(128, 64)** | $59.35 | **$66.95** | $0.84 |

- **Best so far: MLP (128, 64), CV MAE $66.95**, ahead of the tree ($72.93). Training/validation gap ~$8: mild overfitting, much smaller than the unlimited tree's.

**Random forest (decision #15)** · 12 Dec 2026
- Pipeline = dense unscaled preprocessing + `RandomForestRegressor(n_estimators=50, max_features=0.3, n_jobs=-1, random_state=42)`, same grouped CV. Unlimited depth skipped (several GB of memory for 50 full trees). ~45–65 s per fold on all 10 cores (the Mac ran hot but finished).

  | max_depth | Training MAE | Validation MAE | Std |
  |---|---:|---:|---:|
  | 20 | $53.31 | $66.56 | $0.35 |
  | **30** | $26.17 | **$63.64** | $0.38 |
  | 40 | $14.14 | $64.46 | $0.34 |

- **Best overall: random forest (depth 30), CV MAE $63.64**, ahead of MLP (128, 64) $66.95, tree $72.93, linear $86.19, baseline $147.02. Its training error is much lower than validation (memorizes more), yet it still generalizes best: averaging many varied trees cancels out single-tree mistakes. Numbers come from a standalone script running the identical pipeline; full-notebook rerun pending.

**Seats check: does `seatsRemaining` help?** · 12 Dec 2026
- Added `make_preprocessor(exclude=...)` (9th unit test passes). Random forest depth 30 without seats, same folds and seed.
- Anas's prior rule: drop seats if the error is about the same (simpler model, unclear meaning). His hypothesis: Spirit's 0 may be a placeholder for "not recorded" (plausible, unverified).
- Result: **with seats $63.64, without $64.85**. Dropping seats is worse by **$1.05–$1.32 in every one of the 5 folds** (fold spread only ~$0.35), so the small gain is consistent, not noise.
- Anas asked whether to keep seats but drop Spirit's zeros. Dropping Spirit rows would leave Spirit tickets unpredictable; treating their 0 as "unknown" likely changes nothing, because only Spirit/Sun Country have 0 in training and the airline input already identifies them. **Decision #16:** keep seats as recorded (reason is the explanation Anas approved).

### Next
- Pick the final model; full-notebook verification run at the end of Phase 4.
