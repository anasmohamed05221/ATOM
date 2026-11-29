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

## Phase 2 · Exploring the data (EDA) · started 26 Nov 2026 · *in progress*

*Running notes. The full recap gets written when this phase ends.*

### Why this phase exists
Before cleaning or changing anything, we explore the data to understand it. Every preprocessing decision should be based on something we discovered here.

### Findings so far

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
- Checked the whole sample: only **2 of 179,952** `legId`s are shared by two flights, both Spirit and both on these same two routes. Every other ID is one flight.
- Meaning: `legId` is *almost* a perfect flight ID, but not quite. It's a rare error in the source data. Splitting by `legId` would keep both flights together, which is harmless, but "price over time" for these IDs mixes two flights.
- Lesson: don't trust an ID column blindly; check that one ID really means one thing.

### Implications for preprocessing (to decide in Phase 3)
- **Fix the `legId` collisions** (2 IDs in the sample). Options: give one of the two flights a new ID (e.g. `legId` + `flightDate`), or drop the 2 IDs. Decide in Phase 3.
- Remove `baseFare` (leakage confirmed: correlation 0.997 with the target).
- Keep `isBasicEconomy` as a feature.
- Treat flight month as a category, not a number.
- Keep `isNonStop` and distance as features. Fill missing `totalTravelDistance` (7.5%, mostly Spirit) from the same route, not the overall average. Fit this on training data only.
- Create `days_left` = `flightDate` − `searchDate`.
- Create a season feature from `flightDate`, e.g. flight month.
- Turn `segmentsCabinCode` (e.g. `coach||first`, one value per flight leg) into a usable feature such as "highest cabin on the ticket".
- Premium cabins are rare (~0.25% of tickets), so the model has few examples. **Decision needed:** keep all cabins, or focus on economy only.
- Don't delete expensive tickets just for being expensive; they look real.
- Possibly transform the price to reduce the skew.
- When evaluating, report errors per cabin, so a good average can't hide bad first-class predictions.
