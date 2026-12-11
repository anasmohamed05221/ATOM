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
Understand the sample before cleaning it, identify useful candidate features and leakage risks, and gather evidence for preprocessing decisions.

### What we did
- Explored prices, booking lead time, stops, correlations, cabin mix and missing values with eight charts and follow-up tables in `notebooks/01_explore.ipynb`.
- Checked flight identity, matched airline/route comparisons and the last three candidate columns: seat count, flight date and fare basis code.
- Kept analysis separate from preprocessing: no source rows were removed, missing values filled, or model pipeline fitted.
- Executed the full notebook successfully with `uv run jupyter nbconvert --execute`; the executed copy is in the temporary scratchpad. Anas still needs to Run All in his notebook and review the outputs himself.

### What we learned
Prices vary with route, distance, cabin, fare type, season and booking lead time. Overall averages and straight-line correlations can hide or distort these relationships. Anas caught the cabin base-rate mistake and insisted that airline prices be compared on the same routes. Flight-ID collisions and airline-specific missing/zero values showed why identifiers and field meanings need checking.

### Results and supporting evidence

**Chart 1 · Price histogram** ([notebook](../notebooks/01_explore.ipynb))
- Prices are **right-skewed**: most tickets cost about $200–500, with a long thin tail up to $4,762 (average $340, median $304).
- Meaning: the model will learn typical prices well but make its biggest errors on rare expensive tickets. Some models (e.g. linear regression) can be pulled by extreme values.

**Who buys the expensive tickets? (cabin class check)**
- First guess: first and business class passengers.
- A raw count showed most tickets over $1,500 were economy. We first called that "surprising", but **Anas caught the mistake**: economy is about 99.7% of all tickets, so it dominates every price range. That's the **base-rate problem**: compare shares, not raw counts.
- Comparing shares within each cabin:

  | Cabin | Tickets | Over $1,500 | Share |
  |---|---|---|---|
  | Economy only | 2,455,411 | 2,189 | 0.09% |
  | Has premium economy | 2,698 | 35 | 1.3% |
  | Has first | 2,871 | 1,387 | 48% |
  | Has business | 667 | 445 | 67% |

- Conclusion: **cabin class strongly drives expensive prices.** The expensive tickets look real, not errors.

**Chart 2 · Average price vs days before departure**
- Anas's reading: prices are relatively cheap a month or more before the flight, then rise faster and faster as the flight gets closer; the last week is the most expensive.
- Numbers: cheapest around 45 days before (~$318), most expensive on the last day (~$388), about 20% more.
- Sudden jumps around **14 days** and **7 days** before the flight, likely airline advance-purchase fares (cheaper fares only sold 7/14/21 days ahead).
- Caution: each point averages *different* flights, so the chart doesn't prove that one specific flight gets more expensive. Buy-or-wait must compare the *same* flight over time.
- Conclusion: **days before departure is a key feature** for both price prediction and buy-or-wait. It isn't a column in the data, so we must create it (feature engineering: flight date minus search date).

**Why do prices rise again 50–60 days before the flight?**
- Anas noticed the bump and didn't know the cause, so we checked the data instead of guessing.
- Prices depend strongly on the **flight month**: June $402, July $384, August $330, September $298, October $305 (summer is expensive).
- Data collection started mid-April, so the earliest 50–60-day checks were for expensive June flights, while cheap October flights are rare at that range. The mix of flights differs along the chart.
- Fair test, same flight month at 31–45 vs 46–60 days: July $396 vs $402, September $280 vs $281, almost no difference. **The bump is a mix effect, not a real "booking too early" penalty.**
- There are also fewer rows far ahead (~19,000 at 60 days vs ~52,000 at 1 day), so that end of the chart is noisier.
- Lessons: **flight month (season) is another key feature**, and averages can mislead when the mix of data changes (same idea as the base-rate catch).

**Chart 3 · Non-stop vs connecting**
- Chart: connecting flights average $373 vs $251 for non-stop.
- Anas's explanation: connecting is more expensive for airlines (multiple planes, multiple services). Plausible, but our data can't prove the airline's reasons.
- Applying the mix lesson: connecting trips are much longer (1,811 miles on average vs 1,087).
- Fair test at similar distances: the gap shrinks a lot, e.g. 1,500–2,000 miles: $358 vs $342; 2,000–3,000 miles: $456 vs $425.
- Conclusion: **most of the gap comes from distance**. Connecting still costs a bit more at the same distance, so `isNonStop` still carries some information. **Distance is another key feature.**

**Chart 4 · Correlation heatmap**
- Anas asked for a chart showing each column's link to the price, to make sure we weren't missing other key columns. Correlation runs from −1 to +1. Limits: numbers only, and it only catches straight-line relationships.
- Created columns first: `days_left`, `flight_month`, `flight_weekday`, `duration_min` (from text like `PT2H29M`), `has_premium_cabin`.
- Correlation with `totalFare`, strongest first: baseFare 0.997 · distance 0.49 · duration_min 0.43 · isBasicEconomy −0.34 · isNonStop −0.27 · has_premium_cabin 0.22 · flight_month −0.18 · elapsedDays 0.15 · flight_weekday 0.10 · days_left −0.06 · isRefundable 0.03 · seatsRemaining 0.02.
- Anas's reading and what we concluded:
  - **baseFare ≈ 1.00 confirms the leakage**: it's nearly the same number as the price.
  - **Distance and duration** are both strong, and linked to each other (0.71), so they carry similar information.
  - **isBasicEconomy (−0.34) is a new key feature we had missed**: basic economy is the cheapest fare type.
  - Non-stop is negative, but chart 3 showed that's mostly because non-stop trips are shorter.
  - has_premium_cabin is only 0.22 because premium is rare (0.25%), even though it matters a lot for those tickets.
  - flight_month is negative because later months (Sep–Nov) are cheaper than summer, but the real pattern is a curve (June peak), so month should be treated as a category, not a number.
  - **Puzzle: days_left is only −0.06 though chart 2 shows a clear effect.** Correlation misses curves, and the ~$70 effect is small next to route and cabin differences.
- **Lesson: a low correlation doesn't mean a column is useless; always check with a chart too.**

**Missing values**
- Only three columns have gaps: `totalTravelDistance` 7.5%, `segmentsEquipmentDescription` (plane model) 1.9%, `segmentsDistance` 1.1%. Every other column is complete.
- Hidden gaps: `segmentsDistance` also contains the text `None` (e.g. `None||None`) in ~159k rows. `isna()` doesn't count these, so we must check text columns for fake values too.
- **The gaps aren't random:** Spirit Airlines is 6% of all flights but 84% of the flights with missing distance.
- Question: what goes wrong if we fill missing distances with the average (1,611 mi)? Anas: Spirit flights would get a wrong, too-long distance. Checked: on average, their real routes are 1,513 mi, so that's right on average. The bigger problem is that every missing row gets the *same* number, whether the trip is 300 or 2,500 miles.
- Better idea: **fill the distance from the same route** (same start and destination airports, taken from other flights). Tested: every missing row can be filled this way, with 0 left over.

**Duplicate flight IDs (`legId` collisions)** · spotted 29 Nov 2026 during the new teammate's onboarding
- The notebook's "one flight's price over time" cell picks the `legId` with the most checks, but that ID shows **two different flights**: DTW→DFW on 16 Jul and DFW→ATL on 18 Jul (both Spirit).
- The initial audit reported **2 of 179,952** IDs as collisions. **Correction during Phase 3:** only 2 span departure dates, but 17 span different route/date combinations; the initial claim that every other ID is one flight was too broad. See the Phase 3 audit below.
- Meaning: `legId` is not a fully reliable one-trip identifier. Grouping by the original ID keeps all its rows together for splitting, but a price-history analysis must not treat a colliding ID as one trip.
- Lesson: don't trust an ID column blindly; check that one ID really means one thing.

**Chart 5 · Airline prices: mean and median** · 5 Dec 2026
- Anas asked to move faster while keeping key decisions interactive, and agreed to view mean and median together.
- Grouped tickets with the same airline on every leg under that airline; tickets using different airlines are a separate "Multiple airlines" group. Each recorded price check contributes once, even for connecting trips. Counts are observations, not unique flights or purchases.
- Verified on the full sample:

  | Airline group | Observations | Mean fare | Median fare |
  |---|---:|---:|---:|
  | Frontier Airlines | 34,094 | $201.43 | $163.98 |
  | Spirit Airlines | 155,644 | $197.18 | $180.58 |
  | JetBlue Airways | 202,710 | $271.50 | $228.60 |
  | Key Lime Air | 123 | $280.58 | $272.39 |
  | American Airlines | 747,144 | $307.41 | $272.60 |
  | United | 457,251 | $313.77 | $295.20 |
  | Delta | 514,435 | $355.14 | $321.60 |
  | Cape Air | 379 | $353.10 | $343.89 |
  | Alaska Airlines | 70,340 | $427.04 | $400.60 |
  | Sun Country Airlines | 7,299 | $419.28 | $405.60 |
  | Hawaiian Airlines | 12 | $560.63 | $490.50 |
  | Multiple airlines | 272,216 | $571.68 | $552.70 |

- Mean exceeds median in every group. Frontier and Spirit switch order depending on which measure is used: "cheapest airline" needs a stated measure.
- Cautions: Hawaiian has only 12 observations; repeated observations of a flight are not independent flights. Overall airline differences mix route, cabin, dates and booking lead time; they do not prove an airline causes higher prices.
- **Anas's reading:** "if you want to compare their prices, actually we need to compare the same flights or the same routes." Correct: the overall chart mixes different trips, so we need a matched comparison. No feature decision yet.

**Chart 6 · Matched airline comparison** · 5 Dec 2026
- Following Anas's request for a fairer chart, matched route, departure date and search date (therefore booking lead time), with non-stop coach, non-basic economy and non-refundable fares. Airlines operate different flights; departure times and other service details remain unmatched.
- Coverage rule, chosen without looking at fares: use the four airlines with the most eligible observations (American, JetBlue, Delta, United), then the route with the most exact date pairs shared by all four: **LGA → ORD**.
- **57 shared date pairs across only 3 departure dates**: 20 May, 8 July and 20 September 2022. This is a narrow example, not a representative ranking across the network or year. Repeated checks are not independent flights.
- First averaged fares within each airline/date pair, then averaged the same 57 pairs with equal weight for every airline. This prevents different observation counts per date from changing date weights.

  | Airline | Matched mean fare | Observations |
  |---|---:|---:|
  | American Airlines | $188.13 | 57 |
  | JetBlue Airways | $202.64 | 57 |
  | Delta | $211.32 | 57 |
  | United | $215.79 | 107 |

- American has the lowest matched mean in this subset. The chart supports a price difference among these matched groups, but cannot establish a causal airline effect or say which airline is cheapest generally.
- Chart 5 remains a valid description of the overall sample; Chart 6 answers the narrower question about comparable trips. Route exploration followed in Chart 7; Anas subsequently approved retaining airport features as candidates (decision #5).

**Chart 7 · Matched route comparison** · 5 Dec 2026
- Compared destinations while holding airline, origin, departure/search date pairs, non-stop coach, non-basic and non-refundable fare categories fixed. This explores route differences; it does not isolate an airport's causal effect.
- Coverage rule: choose the airline/origin with the most eligible observations (**American Airlines, DFW**), then its four most-observed destinations. Selection uses counts, not fares.
- Kept **68 shared date pairs across 3 departure dates**: 17 May, 16 September and 17 September 2022. Average within route/date pairs first, then weight the same pairs equally across routes. Counts are repeated price observations, not independent flights.

  | Route | Matched mean fare | Median distance (eligible route rows) | Matched observations |
  |---|---:|---:|---:|
  | DFW → LGA | $198.87 | 1,380 mi | 87 |
  | DFW → LAX | $266.17 | 1,238 mi | 68 |
  | DFW → SFO | $338.88 | 1,468 mi | 68 |
  | DFW → PHL | $376.56 | 1,298 mi | 68 |

- Fares differ substantially even within this fairly similar distance range. PHL is shorter than LGA but has a higher matched mean fare: distance alone does not explain this subset's price ordering.
- Limits: only three departure dates, different departure times and other service details, and route distances not held equal. No general airport ranking or causal explanation is established.
- Implication to discuss: starting/destination airport (route) may add information beyond distance. **Decision #5:** Anas approved keeping starting and destination airports as candidate features, with their usefulness to be checked during modeling. His approved reason: "Routes can have different prices even at similar distances, so distance alone may miss useful information."

**Chart 8 · Seats remaining** · 5 Dec 2026
- Checked the full sample by recorded `seatsRemaining` (values 0–10), showing mean/median fares and observation counts. Previous straight-line correlation was only 0.02, but group fares differ and do not form a simple steady trend.

  | Recorded seats | Observations | Mean fare | Median fare |
  |---|---:|---:|---:|
  | 0 | 162,494 | $206.55 | $187.08 |
  | 1 | 146,670 | $398.35 | $368.60 |
  | 2 | 137,099 | $392.32 | $367.10 |
  | 3 | 124,687 | $392.87 | $367.60 |
  | 4 | 143,902 | $344.29 | $317.60 |
  | 5 | 99,052 | $387.48 | $359.60 |
  | 6 | 89,340 | $388.04 | $360.60 |
  | 7 | 858,839 | $322.13 | $278.60 |
  | 8 | 40,050 | $409.34 | $388.60 |
  | 9 | 652,054 | $344.28 | $307.60 |
  | 10 | 7,460 | $326.58 | $294.60 |

- **Zero group catch:** 95.78% of the 162,494 zero-seat observations are Spirit Airlines; 4.22% Sun Country. The low zero-group fare therefore mixes in airline differences. These groups cannot establish a causal scarcity effect.
- Zero's collection meaning has not been verified. Do not assume it means sold out, delete it, or replace it based on this chart. No preprocessing performed.
- **Decision #6:** Anas approved retaining `seatsRemaining` as a candidate feature, subject to availability when predicting, and checking its value during modeling. His approved reason: "Seat count may contain useful price information even though its straight-line correlation is weak." Its value beyond airline/route is not established by this overall chart. Zero-value meaning still needs verification.

**Flight date feature check** · 5 Dec 2026
- Anas approved using `flightDate` to derive days before departure (with `searchDate`) and flight month, based on Charts 2 and 4 and the flight-month follow-up (decision #7).
- Approved reason: "Our charts showed that prices differ by booking lead time and flight month."
- These dates are known for a price request, so using them does not require the target price. Feature implementation remains for Phase 3; the notebook's temporary EDA columns are not a fitted preprocessing pipeline.

**Fare basis code check** · 5 Dec 2026
- Full sample contains **12,365 unique `fareBasisCode` values**; 1,694 codes appear in only one row. **9,182 codes have multiple distinct prices**.
- Most frequent code `QAA0OKEN`: 40,277 observations, 2,145 distinct prices, $217.10–$3,161.70. It is not a direct one-code/one-price lookup in this sample.
- This test neither proves leakage nor rules it out. Whether the code is available for our intended prediction request remains unverified.
- **Decision #8:** Anas approved leaving `fareBasisCode` out of the first model version. His approved reason: "It adds thousands of categories, and we have not confirmed it would be available when requesting a prediction." This is a scope choice, not a claim that the column is useless or proven leakage. No column removed in EDA.

### Decisions made
- #4: compare airlines on matched routes, dates and observed fare/service categories.
- #5: retain origin/destination airports as candidate features and test their value during modeling.
- #6: retain seat count as a candidate, subject to availability when predicting, and test its value during modeling.
- #7: derive days before departure and flight month from the dates.
- #8: omit fare basis code from the first model version for simplicity and because prediction-time availability is unverified.
- Approved reasons are preserved in the [Decision Log](DECISIONS.md). Other preprocessing options below remain for Phase 3.

### Challenges and limits
- Misleading averages: cabin base rates, seasonal mix and route distances required follow-up checks rather than causal explanations.
- Exact matching greatly reduced coverage: airline and route examples each cover only three departure dates; repeated price checks are not independent flights.
- Missing distances are concentrated by airline; 17 IDs span route/date combinations (2 span departure dates), and zero seats has an unverified meaning. These require explicit handling or verification later.
- A sandbox restriction blocked Jupyter's local kernel ports; execution succeeded with those ports enabled. No notebook execution errors remain.

### Handoff to Phase 3 · Preprocessing
- **Handle `legId` collisions:** corrected Phase 3 audit finds 17 IDs spanning route/date combinations, not just the 2 spanning departure dates. Keeping original IDs as conservative split groups is proposed; price-history analysis must distinguish the route/date combinations. Anas approved this conservative grouping in decision #10; no price-history repair is implied.
- Verify the meaning of zero in `seatsRemaining` before choosing any special handling; it is concentrated in two airlines. Anas approved retaining it as a candidate feature (decision #6); check availability when predicting and value during modeling.
- Keep starting/destination airports as candidate features (decision #5, approved by Anas); check during modeling whether they improve predictions.
- Omit `fareBasisCode` from the first model version (decision #8).
- Remove `baseFare` (leakage confirmed: correlation 0.997 with the target).
- Keep `isBasicEconomy` as a feature.
- Treat flight month as a category, not a number.
- Keep `isNonStop` and distance as features. Fill missing `totalTravelDistance` (7.5%, mostly Spirit) from the same route, not the overall average. Fit this on training data only.
- Create `days_left` = `flightDate` − `searchDate` (decision #7).
- Create flight month from `flightDate` (decision #7).
- Turn `segmentsCabinCode` (e.g. `coach||first`, one value per flight leg) into a usable feature such as "highest cabin on the ticket".
- Premium cabins are rare (~0.25% of tickets). **Resolved in Phase 3, decision #9:** Anas approved economy-only for the first model; preserve the full sample for possible future work.
- Don't delete expensive tickets just for being expensive; they look real.
- Possibly transform the price to reduce the skew.
- When evaluating, report errors per cabin, so a good average can't hide bad first-class predictions.


---

## Phase 3 · Preprocessing · 5–6 Dec 2026 · completed after final review

### Goal
Prepare an economy-fare dataset with a flight-level split and training-only fitted preprocessing, based on the EDA evidence.

### What we did
- Defined the economy-only scope and verified cabin labels; retained 2,455,411 observations.
- Audited route/date consistency within flight IDs, correcting the EDA undercount, and made an 80/20 grouped train/test split with no shared IDs.
- Built twelve current candidate inputs (initially ten, extended in decision #14) with separate target/group series, preserving airline leg order after Anas caught information loss in the first representation.
- Implemented reusable route-median filling, one-hot encoding and optional numeric scaling in `scripts/preprocessing.py`. Verified each fitting step uses training data only and is cloneable for fold-by-fold refitting.
- Executed `notebooks/02_preprocess.ipynb` successfully and passed seven focused tests. After the additional feature, outlier, zero-seat and data-quality reviews, Anas confirmed the final Run All/review was done and explicitly requested phase closure on 6 Dec 2026.

### What we learned
Flight identity must be checked using routes as well as dates. Airline order is meaningful information that sorting loses. Categories can become numeric without imposing an artificial price order; numeric scaling changes representation, not the target price. Keeping preprocessing inside the model pipeline is necessary for honest grouped cross-validation.

### Results
| Item | Result |
|---|---|
| Scope | Economy on every leg; 2,455,411 rows retained, 6,236 excluded |
| Training | 1,967,694 rows, 141,928 flight-ID groups |
| Test | 487,717 rows, 35,483 flight-ID groups |
| Overlap | Zero shared IDs/source rows |
| Raw inputs | 12 after decision #14; target and excluded fare/ID columns absent |
| Distance gaps | All 147,405 training + 37,843 test gaps filled from training routes |
| Encoded output | 159 columns after decision #14, sparse; scaled and unscaled variants |
| Verification | Full notebook and seven focused tests pass |

### Decisions made
- #9: economy-only first model.
- #10: keep original flight IDs as conservative split groups, retaining conflicting rows.
- #11: add airline and duration as candidate inputs.
- #12: preserve airline leg order and repetitions.
- #13: one-hot encode categories/month, numeric days left, no day-of-month input for now.
- #14: add elapsed calendar days and refundability after training-data review; assess usefulness during modeling.
- Reasons are in the [Decision Log](DECISIONS.md). Routine defaults (80/20, seed, median/fallback and standard scaling) are recorded in the implementation record without separate approval requests.

### Challenges and limitations
- Initial collision audit missed same-day route conflicts: 17 affected IDs, not just the two with different dates. Grouping them together protects this split but does not repair flight histories.
- Route medians estimate itinerary distances; they cannot reconstruct exact connecting paths. Unknown routes fall back to fitting-set median.
- Unknown categories map to zeros in their block; this avoids an error but does not guarantee good unseen-category predictions.
- Zero-seat meaning remains unverified, so values are retained as recorded without special sold-out assumptions. Candidate usefulness still needs validation.
- Notebook kernels can retain old module definitions; reload imports were added after Anas's reported ImportError.
- Evaluation scope is held-out flight IDs within the sampled period, not future-period forecasting. Premium fares are excluded. No model has been trained yet.

### Handoff to Phase 4 · Modeling
- Final review is now confirmed by Anas. Current first-version scope is 12 inputs and 159 encoded columns; source data is unchanged. Remaining semantic/predictive uncertainties below are documented limitations and modeling follow-ups, not claims of solved data collection semantics.
- Start with the course's predict-the-training-average baseline, measured with MAE, then compare linear regression, decision tree and MLP.
- Model selection must use training data only, with grouped cross-validation and the full pipeline refitted inside each fold. Do not cross-validate already-filled/encoded/scaled previews.
- Keep the test set untouched for final evaluation. Use the unscaled pipeline for trees; optional scaled pipeline for linear/MLP. Do not claim candidate improvements before checking validation results.
- Compare with/without recorded seats using training-only grouped validation. Refundability is a candidate with only 17 training observations / 6 IDs; report that limitation instead of promising a general premium.
- Current omitted detailed features are listed in the source-column inventory, with untested omissions labeled. Any later feature or preprocessing change must be documented and evaluated on training validation, without choosing it from test results.
- No baseline or predictive model has been fitted. No cleaned data file or fitted pipeline has been exported; the notebook rebuilds the split and preview matrices from the unchanged parquet with seed 42. Fresh model pipelines must refit preprocessing from raw X within each fold.

### Defense reference · Final source-column inventory
This inventory describes the current code, not a separate new approval or evidence that unused inputs are worthless. Earlier eight/ten-column inputs and sorted airline categories are intermediate versions; the current raw input set has twelve columns, with ordered airline sequences and decision #14 additions.

| Source column(s) | Current role and explanation |
|---|---|
| `totalFare` | Target y, original USD; excluded from X. No log transform, clipping or target scaling implemented. |
| `legId` | Split/CV group only; never a model input. Preserve original values, including conflicting IDs. |
| `startingAirport`, `destinationAirport` | Separate categorical inputs; preserve route direction and fill distance by directional route. |
| `totalTravelDistance` | Numeric input; only missing entries filled from fitting-route medians, then optionally scaled. |
| `isNonStop`, `isBasicEconomy` | Inputs, represented as 0/1; EDA found price associations. |
| `seatsRemaining` | Numeric candidate retained as recorded, optionally scaled. Zero is not assumed sold out or replaced; meaning remains unverified. |
| `flightDate`, `searchDate` | Derive numeric `days_left` and categorical `flight_month`; raw dates not model inputs. No day-of-month/weekday input in this version. |
| `travelDuration` | Parse to numeric `duration_min`, optionally scaled; raw duration string excluded. |
| `segmentsAirlineName` | Copy exact ordered sequence into categorical `airline`; preserve repetitions and leg order. |
| `segmentsCabinCode` | Scope filter only: every leg exactly coach. Constant economy scope makes a cabin input unnecessary for this model. |
| `baseFare` | Excluded from X under the existing leakage rule: nearly reveals `totalFare`. |
| `fareBasisCode` | Excluded under decision #8; many categories and prediction-time availability unverified. |
| `elapsedDays` | Added in decision #14 after verifying arrival/departure local date offsets. Numeric input, optionally standardized; usefulness beyond duration remains to be tested. |
| `isRefundable` | Added in decision #14 as 0/1. Refundable training fares are high but only 17 observations / 6 IDs; no general premium or strong predictive effect established. |
| `segmentsDepartureTimeEpochSeconds`, `segmentsDepartureTimeRaw`, `segmentsArrivalTimeEpochSeconds`, `segmentsArrivalTimeRaw` | Not in the first input allowlist. Detailed time features were not evaluated; dates and itinerary duration are the current time inputs. No claim of uselessness. |
| `segmentsArrivalAirportCode`, `segmentsDepartureAirportCode` | Segment/connection airport paths not included. Current route representation uses origin/destination; connecting-airport information remains untested. |
| `segmentsAirlineCode` | Not separately included alongside the airline-name sequence; adding parallel airline identifiers was not tested. |
| `segmentsEquipmentDescription` | Plane model not included; missing values were observed in EDA. We did not impute this unused column or establish that it cannot help. |
| `segmentsDurationInSeconds`, `segmentsDistance` | Detailed per-leg values not included; current numeric inputs are total duration/distance. No attempt to parse/impute their hidden `None` tokens because these columns are outside X. |

### Defense reference · Action coverage
| Action | Implementation/evidence already recorded |
|---|---|
| Scope and ID audit | Notebook Steps 1–2; exact all-coach filter, 6,236 excluded rows, correction from 2 date-conflicting IDs to 17 route/date-conflicting IDs. |
| Reproducible split | Step 3; GroupShuffleSplit 80/20, seed 42; flight groups kept together; zero shared groups/rows and no row loss. |
| Input/target separation and feature formulas | Steps 4–5; explicit allowlist, matching indices, excluded price/ID fields, date parsing and duration validity checks. |
| Missing-distance treatment | Step 6 and reusable transformer; fitting-only directional route medians, median fallback 1,467 mi unused on this split; all gaps filled and observed values unchanged. |
| Encoding and unknown categories | Step 7; fitting-only vocabulary, separate airport roles, ordered airlines, categorical month, unknown-block zeros; sparse float64 output, 157 columns. |
| Scaling | Step 8; StandardScaler on four numeric inputs only, after filling; same fitting statistics applied to test, indicators/target unchanged, unscaled tree variant retained. |
| CV leakage prevention | Original X preserved; full pipeline must be refitted per grouped fold. Notebook previews are not CV inputs. Grouped model CV has not yet been run. |
| Verification and execution fix | Seven focused tests plus full nbconvert execution; cached-module ImportError, reload fix and its verification recorded below. Scratch outputs are temporary; source parquet unchanged, no model/data export or commit performed. |

### Detailed implementation record
Entries below preserve the state at each step, including earlier pending reviews and the premature completion claim. The closure confirmation at the end supersedes those historical pending states; earlier 8/10-input and 157-column outputs are intermediate versions.

**Step 1 · Cabin scope**
- Anas approved the economy-only recommendation after asking why cabin selection was necessary. We clarified that keeping all cabins was valid, but focusing on economy narrows the task and avoids relying on rare premium examples. This is a scope choice, not evidence that a premium model cannot work.
- **Decision #9, approved reason:** "We focus on economy because it dominates our data, while premium cabins have too few examples for reliable training."
- Added `notebooks/02_preprocess.ipynb`. Include only exact `coach` on every leg (`coach`, `coach||coach`, etc.); exclude `premium coach`, first/business and mixed cabins. The filter is based on cabin labels, not target prices; no learned preprocessing occurs before splitting.
- Verified against all 2,461,647 source observations: **2,455,411 retained (99.7467%); 6,236 excluded (0.2533%)**. Source parquet unchanged; filtered rows are held in notebook memory, with no new dataset file written.
- Limits: this first model predicts economy tickets only; no claim of reliable premium predictions. Previous EDA summaries used all cabins and remain labeled as such.
- Full preprocessing notebook executed successfully with `uv run jupyter nbconvert --execute`; executed output is in the temporary scratchpad. Anas should Run All and review the scope counts himself.
- Next: choose how to handle the `legId` collisions, then split by flight. No train/test split, imputation, encoding or scaling has been performed yet.

**Step 2 · Broader flight-ID audit and correction**
- Checked distinct (`flightDate`, `startingAirport`, `destinationAirport`) combinations within each `legId`, rather than only distinct departure dates.
- **17 IDs span multiple route/date combinations, affecting 642 observations** in both the full sample and economy subset (0.0261% of economy observations). Only **2** of these IDs span multiple departure dates; the other 15 show different routes on the same date.
- Correction: the earlier EDA statement that only 2 IDs were shared by different trips missed same-day route conflicts. The earlier broad assurance that every other ID represented one flight was unsupported. Updated the EDA recap, onboarding and handoff to preserve this correction.
- These inconsistencies do not establish which fields are erroneous. We have not invented replacement flight identities or removed observations.
- **Decision #10, approved 6 Dec 2026:** preserve original `legId` as the split group, keeping all rows of each ID on one side. Anas approved the recommendation to prevent overlap without dropping data. This conservatively groups the conflicting trips together; it does not repair price histories. No ID changes or split performed yet.
- Expanded audit notebook executed successfully with `uv run jupyter nbconvert --execute`; Anas should Run All and read the audit output. Next: choose the held-out test proportion, then implement and verify a flight-level split. Training-only preprocessing remains unfitted.

**Step 3 · Flight-level train/test split** · 6 Dec 2026
- Anas clarified that standard defaults such as an 80/20 proportion do not need a separate decision-log entry or a requested justification. Keep the decision log for meaningful project choices; record routine implementation details and verification here.
- Implemented `GroupShuffleSplit(test_size=0.20, random_state=42)` in `notebooks/02_preprocess.ipynb`, grouping by the original `legId` as approved. The seed makes the split reproducible.
- **Training:** 1,967,694 observations, 141,928 flight-ID groups (80.14% of rows; 80% of groups).
- **Test:** 487,717 observations, 35,483 flight-ID groups (19.86% of rows; 20% of groups).
- Verified **zero shared flight IDs**, zero overlapping source rows, and that row counts sum to all 2,455,411 economy observations. Row proportions differ slightly because groups contain different numbers of price observations.
- Full preprocessing notebook executed successfully with `uv run jupyter nbconvert --execute`; executed output is in the temporary scratchpad. Anas should Run All and inspect the split summary.
- Interpretation: held-out flight IDs within the sampled period, not a future-period forecasting test. Test rows stay untouched during model selection; later cross-validation must also group by flight and use training data only.
- No learned preprocessing fitted yet. `train`/`test` currently contain raw columns, including the target and columns already excluded from model inputs. Next: build inputs/target using approved features, remove leakage/excluded inputs, and derive date features before fitting any train-only transformations.

**Step 4 · Starting model inputs, target and groups** · 6 Dec 2026
- Added `make_inputs` in the preprocessing notebook, applied independently to the already split training/test rows. It uses explicit columns and fixed date formulas; no learned statistics, imputation, encoding or scaling is fitted.
- Starting inputs (8): `startingAirport`, `destinationAirport`, `totalTravelDistance`, `isNonStop`, `isBasicEconomy`, `seatsRemaining`, `days_left`, `flight_month`. These follow approved decisions and the EDA handoff. This is not yet a finalized exhaustive feature set; airline, duration and other candidates still need review before pipeline finalization.
- `days_left` = departure date minus search date; month is stored as a categorical text value so its numeric order is not accidentally treated as a linear scale. Raw date strings are not fed to the model.
- `y_train`/`y_test` hold `totalFare` (USD). `groups_train`/`groups_test` hold the original `legId` separately for later grouped cross-validation.
- Input dimensions: **1,967,694 × 8** training, **487,717 × 8** test. Verified matching schemas and index alignment between inputs, target and groups; valid nonnegative, nonmissing days-before-departure values in both splits. Confirmed target, `baseFare`, `fareBasisCode` and `legId` are excluded from input columns. Raw source/split frames retain their columns; only model inputs are restricted.
- Training inputs contain **147,405 missing distances** and no missing values in the other seven starting inputs. No distances filled yet, and no test fare summaries used to choose features or transformations.
- Full notebook executed successfully with `uv run jupyter nbconvert --execute`; Anas should Run All and review the input summary. No new decision-log row: this implements existing choices.
- Next: review remaining candidate inputs (especially airline and duration), then implement training-only route-based distance filling and categorical encoding in a pipeline that can refit within grouped cross-validation. Verify zero-seat semantics before any special handling.

**Step 5 · Airline and duration candidate audit (training only)** · 6 Dec 2026
- Reviewed the two candidates in the notebook without using test fares or changing X. Airline representation uses a sorted set of participating airline names: repeated same-airline legs collapse to one name, mixed-airline identities are preserved. This deterministic rule does not learn a vocabulary. It loses airline order and leg counts; stops remain a separate feature.
- Training contains **31 distinct airline combinations**, no blank/missing airline values. Most frequent: American 596,733; Delta 412,436; United 364,334; JetBlue 162,055; Delta + United 128,852; Spirit 123,906 observations.
- Every training `travelDuration` parses to positive minutes: **0 missing/unparsed, 0 nonpositive**, range **46–2,576 minutes**. No trimming or exclusions made. The maximum exceeds a day and is not declared erroneous by this audit.
- Duration/distance correlation on training observations with distance present: **0.706**. They overlap, but are not interchangeable. EDA also found duration related to price; matched airline differences provide a reason to consider airline identity, without claiming causality or guaranteed validation improvement.
- **Decision #11, approved 6 Dec 2026:** Anas approved adding airline combination and duration in minutes as candidates, with their value to be checked during modeling. Approved reason: "Airlines and travel duration may add price information beyond route and distance."

**Step 5 implementation · Airline and duration inputs** · 6 Dec 2026
- Updated `make_inputs` so both training and test inputs now have **10 columns**, adding `airline` and `duration_min`. Airline combinations use the deterministic sorted-set rule described above; duration parsing uses `errors='raise'` so invalid formats fail visibly.
- These transformations use only each row's available itinerary information; no category vocabulary, statistics, encoding or scaling is fitted. Schema and input/target/group alignment checks remain in place, with new checks for nonmissing/nonblank airlines and positive parsed durations in both splits.
- Earlier Step 4 counts of eight inputs describe the intermediate state; the current notebook creates ten directly. Target, ID and excluded fare columns remain outside X. Distance gaps are unchanged pending the route-based imputer.
- Full updated notebook executed successfully with `uv run jupyter nbconvert --execute`; all schema/alignment and airline/duration checks passed. Anas should Run All and inspect the ten-column input summary. Next: route-based distance filling fitted on training only and refitted within each grouped CV fold.

**Step 6 · Training-only route distance filling** · 6 Dec 2026
- Implemented the EDA handoff's route-based filling in reusable `RouteDistanceImputer` (`scripts/preprocessing.py`), an sklearn-compatible transformer placed in a pipeline. No model fitted and no fares used to learn filling values.
- `fit` learns the median observed distance for each directional (origin, destination) route, plus the overall training median for previously unseen/all-missing routes. Median is a routine implementation choice for a typical distance less affected by long itineraries; fitting uses price-observation rows, not unique-flight weighting. These estimates do not reconstruct exact paths: total travel distance may differ by connections within a route.
- Fit only on raw `X_train`; transformed training and test separately. Learned observed-distance medians for **235 routes**. The training-only fallback is **1,467 miles**, used **0 times** on this split; it exists for unseen routes in later prediction or CV folds.

  | Set | Missing before | Filled from training route | Fallback used | Missing after |
  |---|---:|---:|---:|---:|
  | Training | 147,405 | 147,405 | 0 | 0 |
  | Test | 37,843 | 37,843 | 0 | 0 |

- Verified indices preserved, all originally observed distances unchanged, all other feature values unchanged, and zero remaining distance gaps. Original X frames and source parquet remain unchanged; filled preview frames are separate. No output dataset written.
- **CV guard:** preview frames are not CV inputs. Later model selection must use raw `X_train` plus a full pipeline containing this transformer, so each fold refits route statistics on its own training rows. A pipeline fitted to all training rows before CV would leak fold-validation information.
- Added four focused unittest checks: validation observations cannot affect route estimates; input rows are not mutated and known distances stay unchanged; unseen/all-missing routes use fitting-only fallback; cloned pipelines learn separate fold medians; entirely missing fitting distances raise an error. All four tests pass (`uv run python -m unittest scripts.test_preprocessing`).
- Full notebook passes `uv run jupyter nbconvert --execute`; executed copy remains in the temporary scratchpad. Anas should Run All and inspect the fill report.
- No new decision-log row for median/fallback defaults: this implements the existing route-filling plan and the user's request to proceed. Next: encode categorical inputs (airports, month, airline) and plan scaling for the chosen models, inside the same fold-safe pipeline. Phase 3 remains in progress.

**Step 7 · Preserve airline order and one-hot encode categories** · 6 Dec 2026
- **Anas's catch:** asked how `Delta||American` differs from `American||Delta`, initially thinking of outbound/return flights. Explained that these entries are successive legs of one itinerary. The earlier sorted-set representation erased which airline operated each leg. Anas approved preserving order after the explanation (decision #12), and the input builder now copies the exact ordered sequence, including repeated airlines.
- Earlier count of 31 airline combinations refers to the old sorted/deduplicated representation. With exact leg sequences, **training has 111 categories**. Missing/blank airline values remain zero. This representation preserves order/leg repetition but does not encode connecting-airport identities.
- Anas asked whether month 1–12 and day of month 1–31 would be better. Explained that integer month imposes a linear price trend in linear regression, although trees can split numeric months flexibly; our summer peak motivates categorical month. Days before departure has meaningful numeric differences. No evidence for day of month was established. Anas approved applying **one-hot month + numeric days left**, without adding day of month (decision #13).
- Implemented `make_preprocessor()` in `scripts/preprocessing.py`: fresh pipeline of route-distance imputation then `ColumnTransformer`. One-hot encode origin airport, destination airport, ordered airline sequence and month as separate blocks. Preserve four numeric inputs (distance, seats, days left, duration) in original units; two booleans become 0/1 values in the final numeric matrix. No scaling yet.
- Encoder fitted on raw training inputs only; test transformed with the same fitted pipeline. Category counts learned from training: **16 origins + 16 destinations + 111 airline sequences + 8 months = 151 indicators**; plus 4 numeric and 2 boolean inputs gives **157 columns**. Shapes: **1,967,694 × 157 training**, **487,717 × 157 test**; sparse float64 matrices with finite values and aligned dimensions.
- `handle_unknown='ignore'` maps an unseen category to zeros in that input's block without altering the learned vocabulary or other features. This permits prediction but does not establish reliable behavior for unseen categories. Sparse output stores zeros efficiently; the notebook only densifies a five-row month example.
- Six focused tests now pass, including distinct indicators for reversed airline sequences, separate airport roles, correct boolean values, unseen-category behavior and unchanged training vocabulary, in addition to the four distance tests. Full notebook execution passes; no model trained.
- Fitted encoded matrices are preprocessing previews. Later grouped CV must receive raw X and the full model pipeline so distance estimates and category vocabularies refit per fold. Original data and target are unchanged.
- Next: model-appropriate numeric scaling, then complete the Phase 3 recap and handoff before modeling. Anas should Run All and inspect the category counts and month-indicator example.

**Notebook import fix · Active kernel retained an older module** · 6 Dec 2026
- Anas reported `ImportError: cannot import name 'make_preprocessor'` from `scripts.preprocessing` while running the encoding cell. The function exists in the on-disk file and imports successfully in a fresh Python process; the reported behavior is consistent with the active Jupyter kernel retaining the older module imported before the function was added.
- Earlier fresh-kernel notebook execution did not exercise that live-kernel state. Added explicit `importlib.reload` before both local preprocessing imports, so rerunning the relevant cells refreshes their definitions after file edits. Preserved Anas's other notebook outputs and cleared only the modified encoding cell's failed output.
- Verified recovery in an already-loaded module by removing its factory from memory and reloading it from disk. No data, split, feature or preprocessing method changed; this is an execution fix. Anas should Restart Kernel and Run All for a consistent notebook state.
- Full updated notebook executed successfully with `uv run jupyter nbconvert --execute` after the reload fix; scratchpad output contains no execution errors.

**Step 8 · Optional numeric standardization** · 6 Dec 2026
- Anas paused the implementation to understand scaling. Used a simple example dividing inputs by training averages to illustrate changing representation; clarified that this was not the actual StandardScaler formula. Anas said he understood and authorized proceeding.
- Added `make_preprocessor(scale_numeric=True)` and notebook Step 8. Actual formula: `(value − fitting mean) / fitting standard deviation`, using `StandardScaler`. Distance is filled first; distance, seats, days left and duration are then standardized. Scaler statistics learn only from fitting rows. Category indicators/booleans remain 0/1; `totalFare` remains unchanged in USD.

  | Numeric input | Training mean before scaling | Training standard deviation |
  |---|---:|---:|
  | Distance (miles, after filling) | 1,602.6470 | 844.8343 |
  | Recorded seats | 5.9706 | 2.8838 |
  | Days left | 26.9507 | 16.3319 |
  | Duration (minutes) | 427.9680 | 224.5273 |

- Verified training scaled means approximately 0 and second moments approximately 1 (tolerance 1e-8), all output entries finite, indicators still 0/1, and unchanged target values. Shapes remain **1,967,694 × 157** training and **487,717 × 157** test; output stays sparse.
- Tree preprocessing defaults to unscaled numeric inputs (`scale_numeric=False`). Linear regression can use the scaled version but does not generally require scaling; MLP benefits from appropriate input scales for optimization. No model performance claims made.
- Seven focused tests pass, including validation values not changing fitted scaler statistics and indicator blocks staying identical between scaled/unscaled pipelines. Full notebook execution passes; Anas should Run All and read the scaling summary.
- Scaling is a routine implementation detail authorized after explanation, recorded here without another decision-log row. No data files overwritten or model fitted. Raw X remains the input for later full-pipeline grouped CV.

**Defense documentation audit and scaling clarification** · 6 Dec 2026
- Anas explicitly requested that every decision and action, especially preprocessing, be recorded for the oral discussion. Reviewed the implemented notebook steps, reusable transformer/factory, seven focused checks and existing decision/journal entries. Added the inventory and action coverage above, and strengthened AGENTS.md so future work includes documentation before a step is considered done.
- Preserve the earlier preference: routine defaults do not require repeated approval or a separate decision row, but their values, reasons and checks still belong in this journal. Existing meaningful approvals remain in the decision log; no new modeling/preprocessing choice was made in this audit.
- **Anas's scaling question:** asked whether an average becoming zero is correct, and whether `0.0` versus `-0.0` is okay. Explanation: centering makes the training-feature average approximately zero, not all individual values. Zero means at the fitting average; positive/negative means above/below it. Tiny floating-point residuals can round to signed zero. This is expected numerical behavior, not lost flight information; no values were rounded, clipped or replaced to hide it.
- Clarified evidence boundaries: test inputs were transformed and checked for schema/finiteness, but no test fares used to select transformations or report model performance. Candidate retention is not proof of predictive benefit. Run All/review remains Anas's task; no completion of that manual review is assumed.
- Audit identified that unused raw columns had not all been individually justified in one place. The final inventory now states what is excluded by the current allowlist, which choices have explicit approval, and which possible additions remain untested. No retrospective approval or empirical result invented.
- This update changes documentation only; no data/code/model behavior changed. Checked Markdown diff formatting; existing seven-test/full-notebook verification results remain the latest code evidence.

**Phase-closure correction · Final review is still open** · 6 Dec 2026
- Anas asked whether preprocessing was really finished. Rechecked the implementation, approved decisions and open items rather than assuming passing execution settled every methodological choice.
- Scope filtering, group split, input/target separation, route filling, one-hot encoding and optional scaling are implemented and verified. The existing seven-test and full-notebook results remain valid; no additional preprocessing method or model was introduced.
- Calling the entire phase completed was premature: the final source-column inventory explicitly includes omissions not individually reviewed (for example `elapsedDays` and `isRefundable`), zero-seat semantics remain unverified, and Anas's full final Run All/review is not confirmed. These require review or an explicit accepted limitation, not invented evidence or automatic extra transformations.
- Reopened Phase 3 for final review and corrected AGENTS.md/onboarding status. The implementation recap and detailed evidence remain intact. Phase 4 has not started; no baseline or other model has been fitted.
- Next: review the final input/exclusion list in small groups, then resolve/document zero-seat handling and confirm the final notebook review before closing preprocessing.

**Final review · Learning and inspecting a training-price box plot** · 6 Dec 2026
- Anas remembered the TA using charts and possibly "plot box"/preprocessing algorithms, then said he felt lost. Distinguished known implemented steps from optional methods: box plot is a diagnostic; IQR/z-score are possible flagging methods, not mandatory cleaning. Returned to one small teaching step instead of adding unapproved transformations.
- Explained a box plot before coding: box = middle 50% (Q1–Q3), inside line = median, whiskers extend to observed values inside IQR fences, outside dots = potential outliers, not confirmed errors. Anas agreed to view one on actual training prices.
- Added the final-review box plot to `notebooks/02_preprocess.ipynb`, using **y_train only**. One full-range panel and one zoom show the same distribution; no test fares inspected and no rows/prices changed.
- Training economy prices: **Q1 $196.60, median $302.60, Q3 $451.10; IQR $254.50**. The 1.5×IQR fences are **−$185.15 and $832.85**. Fences are calculated boundaries, not observed minimum/maximum prices; a negative lower fence does not mean negative fares exist.
- **25,872 training price observations (1.31%)** lie outside the fences. These are repeated price observations, not a count of independent flights. This flags unusual values; it does not demonstrate source errors or justify deleting expensive economy tickets.
- Full notebook executed successfully with `uv run jupyter nbconvert --execute`; inspected the rendered figure. No new cleaning decision, model fit, or change to the existing preprocessing pipeline. Anas's reading of the chart is pending. He should Run All to view the added chart himself.
- Next: interpret this chart together; keep final preprocessing review open and distinguish potential outliers from evidence for removal.

**Final review · Anas interprets the box plot** · 6 Dec 2026
- Anas correctly said a flagged price can be genuine: an unusually expensive trip, perhaps due to longer distance, more stops, or a time when prices rose for external reasons. The key conclusion is correct: a box-plot flag does not establish an error. These explanations are hypotheses, not confirmed causes for individual rows.
- Verified on training data and added the comparison to the notebook. The 25,872 flagged observations have **median observed distance 2,743 miles**, versus **1,435 miles** for the 1,941,822 within-fence observations. Missing source distances are omitted from these medians; no new imputation fitted.
- **86.6%** of flagged observations are connecting, versus **73.2%** within fences. `isNonStop` verifies connection status, not the number of stops. Median days before departure: **23** flagged versus **26** within fences.
- Flagged share differs by departure month, e.g. **June 2.19% vs September 0.72%**. The notebook includes counts by month so differing coverage is visible. This is an unadjusted mix comparison, not proof of seasonality causing a particular high fare.
- External reasons are plausible but cannot be verified here without event/context data. No claim that the dataset proves external shocks or an airline's pricing motives.
- No price observations removed and no new cleaning decision inferred from Anas's explanation. The existing position remains: investigate possible errors rather than automatically delete IQR flags. Phase 3 final review remains open.

**Final feature review · Elapsed days and refundability** · 6 Dec 2026
- Anas asked what `elapsedDays` represents and suggested refundable tickets might be more expensive. Treated the proposed premium as a hypothesis and checked training rows rather than assuming the earlier low global correlation made these columns useless.
- Consulted the dataset author's [column definitions](https://github.com/dilwong/FlightPrices/blob/master/README.md): elapsed days (usually zero) and a refundable-ticket boolean. The elapsed-day definition is brief, so verified its precise behavior against the source timestamps.
- Compared local date of first segment departure with local date of final segment arrival. **All 1,967,694 training observations match `elapsedDays`; zero mismatches.** Thus 0 = same local calendar date, 1 = arrival next calendar date, 2 = arrival two dates later. This is not days before departure and not the number of complete 24-hour periods. Example observed: `PT21H55M` itinerary departs 5 June 23:35 and arrives 7 June 00:30 in different time zones, with elapsedDays 2.

  | elapsedDays | Training observations | Mean fare | Median fare |
  |---|---:|---:|---:|
  | 0 | 1,673,826 | $325.69 | $288.60 |
  | 1 | 293,842 | $406.34 | $381.61 |
  | 2 | 26 | $573.17 | $567.20 |

  | Refundable | Training observations | Mean fare | Median fare |
  |---|---:|---:|---:|
  | No | 1,967,677 | $337.72 | $302.60 |
  | Yes | 17 | $2,689.77 | $3,406.43 |

- Refundable observations cover only **6 flight-ID groups**, concentrated on four routes (MIA→EWR 12 rows; DFW→DEN 3; MIA→JFK 1; ORD→DEN 1). These are not 17 independent flights. They are more expensive in this training subset, consistent with Anas's idea, but too rare and confounded to establish a general premium or a strong predictor.
- Added source link, calendar checks, group counts/price summaries and concrete timestamp examples to the notebook. No test fares examined, no input/pipeline changes and no rows removed.
- **Decision #14:** Anas approved retaining both as candidates after this review, with usefulness to be assessed during modeling and refundability's rarity documented. Numeric elapsed days and 0/1 refundability are now included; neither is declared a validated strong predictor.
- Full notebook executed successfully for the review. Anas should Run All to inspect the section; inclusion was subsequently approved in decision #14 and implemented below.

**Decision #14 implementation · Add elapsed days and refundability** · 6 Dec 2026
- Added `elapsedDays` and `isRefundable` to the explicit input builder. The prior omission was corrected through review and Anas's approval, not based solely on their small global correlations. Decision-log reason summarizes the explanation Anas approved; it is not a verbatim quote from him.
- `elapsedDays` is the fifth numeric input in `scripts/preprocessing.py` and joins distance, seats, days left and duration in optional training-only StandardScaler. `isRefundable` is the third boolean input and remains 0/1, without scaling.
- Current X has **12 raw input columns**; categorical vocabulary is unchanged (151 indicators), giving **159 encoded columns** = 151 categories + 5 numeric + 3 booleans. Historical 10-input/157-column results above describe the prior version.
- Updated test fixtures to cover both new fields, including explicit refund-flag output and unchanged indicator blocks under scaling. All seven focused tests pass. No additional model or test-fare analysis performed and no source rows changed.
- Phase 3 remains open for remaining final review, including zero-seat interpretation and final notebook review. No broad change in scope and no performance benefit claimed before validation.
- Full updated notebook passes `uv run jupyter nbconvert --execute`, confirming 12 raw inputs and matching sparse 159-column training/test outputs. Scaling checks include elapsed days; target prices remain USD. Anas should Run All and read the refreshed input/scaling summaries.

**Final review · Source check for zero recorded seats** · 6 Dec 2026
- Anas asked for a quick check. Consulted the dataset author's [README](https://github.com/dilwong/FlightPrices/blob/master/README.md) and searched for zero-seat explanations in dataset/author references. The primary README defines `seatsRemaining` as the number of seats remaining but gives no special interpretation of zero. No verified zero-specific explanation was established by this check.
- Existing EDA evidence remains: zero-seat observations concentrate in Spirit/Sun Country; this supports caution, not an assertion that zero means missing, sold out, or unlimited. We have not verified the collection mechanism for zeros.
- Recommended continuation: retain recorded values under the existing candidate-feature decision #6, document the ambiguity, and evaluate feature usefulness during modeling. Do not invent replacement values, remove rows, or interpret the feature as exact aircraft capacity. No new preprocessing behavior or accepted limitation falsely attributed to Anas.
- This was a documentation/source review only; no notebook/data/code changes or new test-fare analysis. Semantic uncertainty remains explicit; final preprocessing sign-off is still open.

**Final review · Anas's zero-seat timing hypothesis** · 6 Dec 2026
- Anas proposed that zeros might represent seats left after booking ended or the flight took place, explicitly acknowledging this was unconfirmed. Also raised a valid concern that airline-specific values may make the column misleading.
- Tested timing on training rows only: **129,258 zero-seat observations**, all recorded **1–60 days before departure**, median **27 days**. **Zero** were recorded on/after the flight date. This does not fit the literal interpretation that these are snapshots taken after the flight. It does not by itself reveal the original reporting convention or guarantee the field's accuracy.
- Checked the correct within-airline denominator: **Spirit 123,906/123,906 = 100% zero**; **Sun Country 5,352/5,680 = 94.23% zero**. Other reporting groups have no zero values in training. These reinforce Anas's carrier-specific reporting concern, but do not prove a missing-value code or a final sold-out state.
- Added timing and within-airline checks to the notebook. The temporary airline reporting groups do not alter the ordered airline input or any seat values. No test fares used, no rows dropped and no replacement values invented.
- Existing candidate decision #6 is unchanged. Recommended modeling follow-up: compare models with/without this feature using training-only grouped CV to see whether it adds predictive information beyond airline and other inputs. No result or new exclusion approval is assumed; do not describe recorded seat values as verified aircraft capacity.
- Full updated notebook executed successfully with `uv run jupyter nbconvert --execute`; timing/group outputs verified. Anas should Run All to inspect the new zero-seat review section.

**Final review · Constant within an airline versus useless overall** · 6 Dec 2026
- Anas reasoned that the 100%/94% zero concentrations might mean `seatsRemaining` makes no difference. Correct within Spirit: a constant input cannot distinguish Spirit tickets; Sun Country is nearly constant. Zero may also act as an airline proxy when airline is already an input.
- Checked recorded-value variation on the same training split: Spirit **1 distinct value (0)** across 123,906 rows; Sun Country **2 (0 and 9)** across 5,680; Delta **10** values in 1–10 across 412,436; American **8** values in 1–10 across 596,733; United **10** values in 1–10 across 364,334; JetBlue **8** values in 1–10 across 162,055.
- Added the within-airline variation table to the existing notebook audit. This distinguishes the airline-specific constancy finding from a claim about the entire dataset. Variation does not establish predictive value or accurate seat semantics.
- No feature removal inferred from Anas's observation. Existing candidate inclusion remains; recommended validation comparison with/without seats remains unrun. No test fares inspected or model fitted.
- Full updated notebook executed successfully with `uv run jupyter nbconvert --execute`; within-airline variation audit is available for Anas to inspect with Run All.

**Final review · Data-quality checklist for the current version** · 6 Dec 2026
- Added one final notebook checklist before modeling. Checked exact duplicate **training source rows across all original columns**, not duplicated feature vectors or expected repeated observations on different search dates. Found **0 exact duplicates**, so no deduplication action was necessary.
- Found **0 missing**, **0 nonfinite**, and **0 nonpositive training prices**. Found **0 missing non-distance training inputs**; raw missing distances remain explicitly handled by the fitting-only imputer, whose filled previews have zero gaps.
- Confirmed **0 shared train/test flight IDs** and **0 target/leakage/ID columns** in the input allowlist. Verified boolean input values belong to the accepted binary set. Existing pipeline checks for finite encoded/scaled matrices ran successfully during the same full execution.
- Retained **1,967,694 training / 487,717 test rows**. No duplicate/outlier removals, additional imputations or feature changes. Seat values remain as recorded under the existing candidate decision; semantics stay uncertain, with a with/without comparison proposed for training-only validation.
- Full notebook passed `uv run jupyter nbconvert --execute`; seven checklist counts are all zero. Existing seven focused preprocessing tests remain the latest unit-check evidence; no additional model fitted or test-fare analysis performed.
- Current implementation is verified for the 12-input first version (159 encoded columns), with limitations documented. Anas should Run All and read the final checklist. Phase 3 remains at final user review; do not claim Anas has completed that manual review or begin Phase 4 silently.

### Closure confirmation · 6 Dec 2026
- Anas replied **"done. let's do a good closure. make sure all recorded"** after being asked to Run All/read the final checklist. Recorded his final review as complete and closed Phase 3 at his explicit request. The earlier premature completion and reopening remain in the implementation record so the correction is not lost.
- Audited the notebook against the latest successful scratchpad execution: **all 14 code cells match exactly**, all executed, zero error outputs. Verified unique notebook cell IDs. No code changed during closure, so no unnecessary repeat of the full execution or seven already passing unit tests.
- Audited the defense inventory against the parquet schema: **all 27 original source columns have a documented role or explicitly labeled omission**. Approved choices #5–14, routine defaults, formulas, fitting boundaries, failed import/fix, before/after counts, checks, hypotheses, corrections and open limitations are recorded in the decision log and this recap/implementation record.
- Final state: **2,455,411 economy observations**, split into **1,967,694 training / 487,717 test rows**, with **zero shared IDs**. **12 raw inputs → 159 sparse encoded columns**. Route-based filling resolves all 147,405 training and 37,843 test distance gaps; source values/observed distances preserved. Five numeric features can be standardized; three flags and 151 one-hot indicators remain 0/1; target remains USD.
- No exact duplicate training rows or invalid training prices found. Box-plot flags were investigated, **not deleted**: 25,872 observations (1.31%) above the training upper fence are not proven errors. Only the approved cabin-scope filter excludes rows (6,236 premium/mixed-cabin observations), not an outlier/duplicate rule.
- Carry forward honestly: zero-seat semantics remain unknown, flight-ID conflicts are grouped rather than repaired, refundability is extremely rare, and omitted extra features have not been proven useless. Candidate value, seat-feature comparisons and model performance are **unmeasured until modeling**. Closing the implementation does not convert these uncertainties into facts.
- Updated onboarding and project stopping-point instructions; Phase 4 is the next phase, not started in this closure. No source data changes, model fit, Git staging or commit performed.

### Oral-defense summary
1. We focused the first version on economy tickets, which cover 99.75% of the sample, and kept expensive tickets unless there was evidence of an error.
2. We split by flight ID before learning preprocessing values so repeated observations of a flight cannot cross training/test. We conservatively kept conflicting IDs together.
3. We kept price as the label, removed leakage from model inputs, and derived days before departure, month and duration while preserving airline leg order.
4. We filled missing distance from training-route medians, encoded categories without inventing an order, and optionally standardized numeric inputs using training statistics only. Prices were never scaled.
5. We checked counts, missingness, duplicates, invalid values, split overlap and matrix outputs. Passing these checks makes the implementation consistent; it does not establish model accuracy.
6. During modeling, every CV fold must refit the complete preprocessing pipeline on its own training rows. The reserved test set is for final evaluation, and uncertain features such as seats must earn their place through training-only validation.

---

## Phase 4 · Modeling · 6 Dec 2026 · in progress

### Running notes

**Introduction · What training means** · 6 Dec 2026
- Anas supplied the previous-session handoff and said he knows nothing about learning/training, except that it involves choosing an algorithm (examples he mentioned: random forest and k-means). Start with a short conceptual lesson and a reasoning question before implementing the baseline.
- Read AGENTS.md, the private context, the decision log, the complete journal and all preprocessing notebook cell sources. Phase 3 remains closed; its existing checks are historical verification, not newly rerun results.
- Teaching: a training algorithm uses flight inputs and known prices to produce a fitted model; prediction applies that fitted model to inputs whose price is unknown. Random forest has a regression version; k-means groups similar inputs and does not directly learn known ticket prices. No model choice inferred from Anas naming examples.
- Use explicitly hypothetical training prices ($100, $200, $300) to illustrate the planned mean baseline: fitting stores $200 and prediction returns $200 for any ticket. These are teaching values, not ATOM measurements. Next question: what is the limitation of giving every flight the same predicted price? Anas's answer is pending.
- No code/notebook/data changes, model fit, CV scores, new project decisions or test-data inspection. Existing plan remains training-average baseline and MAE using training-only grouped CV, followed by course models with preprocessing refitted inside each fold. No performance claim or approved reason invented.
- Read-command recovery: plain `python` was unavailable; `uv run python` initially could not access its default cache under the sandbox. Setting `UV_CACHE_DIR=/tmp/atom-uv-cache` allowed the notebook-source read to succeed. No dependency or permission changes were needed.

**Session resumed · Baseline question re-asked** · 11 Dec 2026
- Anas supplied a handoff and asked to resume from the pending baseline question, check his understanding before coding, then teach MAE and grouped cross-validation gradually.
- Read AGENTS.md, the private context, the decision log, the complete journal and the preprocessing notebook's cell sources. Phase 3 results remain historical verification; nothing was rerun.
- Re-asked the pending question with one concrete flight contrast (a short off-season trip vs a long summer trip, hypothetical teaching prices). Anas's answer is pending.
- No code/notebook/data changes, model fit, CV scores, new decisions or test-data inspection.

**Restart from scratch · Lesson 1: what training means** · 11 Dec 2026
- Anas said he felt lost after a long break and asked to recap the training phase from scratch, sharing the previous Codex exchange. Paused the baseline question; restarting Phase 4 teaching from the beginning.
- Lesson 1: a quick "where we are" (phases 1–3 done, data ready, no model yet), then inputs X vs known answer y, training (learn a pattern from examples with known prices) vs prediction (apply it to a ticket whose price is unknown), and algorithm (the method) vs model (the result). Teaching analogy: a new travel-agency employee learning prices from past tickets.
- Check question: which column is y, and name two X columns. Answer pending. No code, data or decision changes.
- Anas answered: y is `totalFare`; X includes distance and `days_left`. Correct (both are among the 12 inputs).

**Lesson 2 · The hidden exam (test set)** · 11 Dec 2026
- Linked Phase 3's split to modeling: training rows (1,967,694) are the study material; test rows (487,717) are a final exam kept hidden until the end. Agent analogy: grading on tickets they already studied rewards memorizing, not learning.
- Check question: why must exam tickets be ones the agent never studied, and why did we split by whole flight rather than by row? Answer pending. No code, data or decision changes.
- Anas answered: (1) otherwise it would just memorize/cheat prices; (2) test leaks into training. Both correct. Sharpened (2): the model would see near-identical checks of the same flight (e.g. $315 on one search day, asked about the next day), so the exam score would look better than its real skill on new flights.

**Lesson 3 · The baseline (predict the average)** · 11 Dec 2026
- Baseline = the simplest possible "model": learn one number (the training average price) and predict it for every ticket, ignoring all inputs. Purpose: a floor that any real model must beat; if a model can't, it learned nothing useful. Course plan requires comparing against this baseline.
- Hypothetical teaching numbers only: average $200; tickets A (short October non-stop, real $120) and B (long June connecting, booked 1 day ahead, real $600) both get $200.
- Check question (the originally pending one): what flight information does the baseline ignore, and why does that hurt its predictions? Answer pending. No code, data or decision changes.
- Anas answered: the baseline ignores all features and just guesses the average. Correct; for the hypothetical A/B tickets that means $80 and $400 errors.

**Strategy change · Build first, teach each part as we reach it** · 11 Dec 2026
- Anas asked to change approach because of the near deadline: implement directly and explain each part as it comes up, instead of finishing lessons before coding. He also asked for a commit message after each step, after finding the uncommitted diff annoying.
- Diff review: the notebook 01/02 changes were Jupyter metadata only (kernel version, key order); Anas discarded them with `git restore`. He committed the journal as `8072da8` ("Start Phase 4 notes: training, test set and baseline lessons").

**Step 1 · Modeling notebook, split loader and grouped CV folds** · 11 Dec 2026
- Added `scripts/data.py` (`make_inputs`, `load_split`), copying notebook 02's all-coach filter, `GroupShuffleSplit(test_size=0.20, random_state=42)` by `legId` and 12-input builder, so modeling notebooks reuse one definition. Notebook 02 was left unchanged. No learned preprocessing in this file.
- Added `notebooks/03_modeling.ipynb`. It asserts the reloaded split matches Phase 3 exactly: **1,967,694 training rows / 141,928 IDs; 487,717 test rows / 35,483 IDs**. The test set is loaded but unused.
- Grouped CV: `GroupKFold(n_splits=5)` on training only (routine default; deterministic, balances fold sizes). Each fold has **1,574,155–1,574,156 fitting rows and 393,538–393,539 validation rows (28,385–28,386 flight IDs)**; **0 shared IDs** between fitting and validation in every fold.

**Step 2 · Baseline: predict the fitting-rows average, scored by MAE** · 11 Dec 2026
- `DummyRegressor(strategy='mean')` with `cross_validate(..., groups=groups_train, scoring='neg_mean_absolute_error')`. Each fold learns its own average from its 4 fitting folds only; sklearn reports negative MAE (higher is better), flipped back to dollars.

  | Fold | Learned average | Validation MAE |
  |---:|---:|---:|
  | 1 | $337.58 | $147.00 |
  | 2 | $338.31 | $147.29 |
  | 3 | $337.77 | $146.74 |
  | 4 | $337.72 | $146.76 |
  | 5 | $337.31 | $147.31 |

- **Baseline CV MAE: $147.02 (std $0.27 across folds).** Interpretation: always guessing ~$338 misses a ticket's real price by about $147 on average. This is the bar every feature-using model must beat. Folds agree closely, so the estimate is stable.
- Executed with `uv run jupyter nbconvert --execute` (output in the scratchpad): no errors. Anas should Run All and read the fold table. No test prices used; no feature-using model fitted yet.
- Anas said the step-2 explanation (split + CV + baseline/MAE in one message) was too long. Going forward: one part per message, a few lines each, even when building first.
- Anas asked what notebook 03 is and what its Step 1 is. Explained briefly: 03 is where models are trained and compared on training data; Step 1 cuts training flights into 5 groups for practice quizzes (grouped 5-fold CV).
- Anas said CV was "kinda clear". Added a tiny 5-flight picture (one flight per group, hypothetical) and asked how many quizzes each flight gets. Answer pending.
- Anas: flight C is quizzed once (correct). Asked (1) why we quiz during training when testing is for evaluation, and (2) whether 5-fold CV is the ML algorithm we chose.
  - (1) We will compare several models/options (e.g. with/without seats). Choosing the winner by test score would tune to the exam, so its final score would no longer be honest. CV quizzes on training data pick the winner; the test set is used once at the end to report the final score.
  - (2) No. CV is a scoring method that wraps around any algorithm. The algorithms are the baseline (average), then linear regression, decision tree and MLP. No algorithm choice made yet.
- Anas asked whether those four are the algorithms we will use. Explained: that is the existing plan (prefer course-taught models: linear regression, decision tree, MLP; the average baseline is only a reference bar). It is not yet a recorded decision, so asked Anas to confirm it with his own one-sentence reason for the decision log. Answer pending.
- Anas asked "no random forest?". Explained: random forest = many decision trees, each trained on a random slice of rows/features, with their prices averaged; often more accurate than one tree, but not among the course-taught models (per recorded course materials: regression, decision trees, MLP) and slower on ~1.6M fitting rows per fold. Offered two options: 3 course models only, or add random forest as a 4th (an extension of the tree). Anas's choice pending.
- Anas asked not to get explanations of the models yet, just a direct answer. Answered: random forest isn't in the plan only because the course didn't teach it; it can be added later if he wants. Choice still open.
- Anas asked whether random forest is a good contender apart from the course. Answered: yes, it is usually one of the strongest choices for table data like ours and would likely beat a single tree and linear regression, but that is unproven until CV measures it; the cost is slower training on our size. Choice still open.
- **Decision #15 (11 Dec 2026):** Anas: "ok add random forest as a 4th model". Models to compare in grouped CV against the average baseline: linear regression, decision tree, MLP (course-taught) and random forest. The decision-log reason is a polished draft of his reasoning (that random forest is a good contender apart from the course); asked him to confirm or reword it. Random forest's benefit is unmeasured until CV runs.
- Where we are: baseline done (CV MAE $147.02); the baseline step's files are not committed yet. Next: linear regression in a full preprocessing + model pipeline.
