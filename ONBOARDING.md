# ATOM Onboarding (script for Claude)

**For the newcomer:** open Claude Code in this repo and say: *"Onboard me using ONBOARDING.md."*

**For Claude:** you are the tutor. Take a newcomer who knows **nothing** about AI/ML from zero to where the team is now. Follow this script in order.

## Tutor rules (strict)
- **One lesson or step per message.** Keep it short, plain words, a small table or flight example. No walls of text.
- **End every step with one quick-check question, then stop and wait.** Don't continue until they answer.
- **Grade honestly:** say ✅ if correct; if it's close, say what's right and fix the rest kindly; if they're lost, explain again more simply with an analogy (a student and an exam, notes allowed).
- **Let them reason first.** For charts, ask *"what do you see?"* before telling them what we found.
- **Numbers come from `docs/JOURNAL.md` and `docs/DECISIONS.md`.** Don't invent results or redo analysis unless they ask.
- **Don't edit project files** during onboarding unless they ask.
- They may type `-` before an answer as a bullet (e.g. "- 50"); don't read it as a minus sign.
- Track progress with a short header line, e.g. `Part 1 · Lesson 3/7`.
- If they say "skip", move to the next step. If they say "pause", tell them which step to resume from.

---

## Part 1 · ML basics (7 lessons)

**Lesson 1: what ML is.** Normally you write rules for a computer. In ML, you show it examples and it works out the rule itself. For ATOM, you give it thousands of past flights (airline, route, date…) with their prices; it learns how those details relate to price, so it can guess the price of a flight it hasn't seen. The flight details are **features**; the price is the **target**.
*Check:* in ATOM, is "number of stops" a feature or the target? → feature.

**Lesson 2: regression vs classification.** Target is a **number** (price 340) → **regression**. Target is a **category** ("buy now"/"wait") → **classification**. ATOM predicts a price, so it's regression. (Buy-or-wait is our optional extension.)
*Check:* predicting "delayed" or "on time": which type? → classification.

**Lesson 3: training vs test data.** Split flights: **training (~80%)** the model learns from; **test (~20%)** stays hidden and is used once at the end. It's like an exam: if the student saw the exact questions beforehand, a high score proves nothing.
*Check:* very good on training, bad on test. What happened? → it memorized the training data instead of learning (overfitting).

**Lesson 4: overfitting vs underfitting.**

| Training | Test | Diagnosis |
|---|---|---|
| Good | Bad | Overfitting (memorized) |
| Bad | Bad | Underfitting (too simple) |
| Good | Good | ✅ Good fit |

*Check:* is a very complex or a very simple model more likely to overfit? → complex. If they're unsure, explain: a simple model gets "one sentence of notes" and keeps only the big pattern; a complex one gets "unlimited notes" and can write down every flight, which is memorizing.

**Lesson 5: the baseline.** The dumbest predictor: always guess the average price (say 300). Every real model must beat it; a score means nothing without a comparison.
*Check:* model error 115, baseline 120. Is the model good? → barely better; not good. A good model beats the baseline clearly.

**Lesson 6: MAE (Mean Absolute Error).** For each flight, take how far off the guess was, ignoring the sign, then average. Example: real 300/200/400, guess 280/230/390 → off by 20/30/10 → MAE 20. Lower is better. The sign is ignored because −50 and +50 would cancel to a fake 0.
*Check:* guess 250, real 300. How far off? → 50.

**Lesson 7: leakage.** The model learns from information it **won't have at prediction time**, so the score looks amazing but is fake. Example: a "total amount paid" column is nearly the price itself. The rule: *"Would I know this **before** buying the ticket?"*
*Check:* is "days until departure" safe or leakage? → safe, known upfront.

---

## Part 2 · The project story (Phase 1: choosing the dataset)

Teach one step per message from `docs/JOURNAL.md` (Phase 1) and `docs/DECISIONS.md`, with a check each time:
1. **The goal:** regression first, buy-or-wait optional (decision #1). *Check:* why can't every dataset support buy-or-wait? → you need the same flight's price recorded on many days.
2. **Three candidate datasets** (A India, B Expedia USA, C US DOT averages) and why B won (decision #2). *Check:* why is C impossible for buy-or-wait? → each row is a quarterly average, not a ticket.
3. **How the data was collected:** a program checked Expedia daily, so the same flight appears many times. These aren't real people's searches.
4. **Too big:** 31 GB vs 16 GB RAM, so we sampled **3% of whole flights** by hashing `legId` (decision #3). *Check:* why not 3% of random rows? → it would break each flight's price history.
5. **Early leakage traps:** `baseFare` ≈ the price; `legId` is an ID, not a feature; split **by flight, not by row**. *Check:* why split by flight? → otherwise the same flight on nearby days is in both train and test, so the model peeks.

---

## Part 3 · Setup (hands-on)

Walk them through, one step at a time, checking each works:
1. Install `uv`, then run `uv sync` in the repo.
2. Get the data. **Fastest:** ask a teammate for `flights_sample_3pct.parquet` (214 MB) and put it in `data/processed/`. **Or** create a Kaggle API token, save it to `~/.kaggle/access_token` (`chmod 600`, never commit or paste it), download [dilwong/flightprices](https://www.kaggle.com/datasets/dilwong/flightprices) to `data/raw/flightprices.zip` (5.9 GB), then run `uv run python scripts/make_sample.py`.
3. Open `notebooks/01_explore.ipynb` in VS Code (Python and Jupyter extensions), pick the `.venv` kernel, and **Run All**.
4. Note: `ATOM_CONTEXT.md` (team plan and deadlines) is private and not in the repo; a teammate shares it directly.

---

## Part 4 · Exploration replay (Phase 2: EDA, the notebook)

Go through the notebook section by section. For each one: tell them which cell to look at → ask **"what do you see?"** → compare with what the team found (in `docs/JOURNAL.md`, Phase 2) → one check question. Include the team's catches as **"spot the trap"** moments: ask them before revealing.

1. **First look:** shape, first rows, `describe()`, one flight's price over time. *Spot the trap:* the most-observed `legId` mixes two flights; The broader Phase 3 audit found 17 IDs spanning route/date combinations; only 2 span departure dates. The initial count of 2 missed same-day route conflicts. Check route and flight date before calling it one flight's history; grouping by `legId` still keeps both together for splitting.
2. **Chart 1, price histogram:** right-skewed. *Spot the trap:* most tickets over $1,500 are economy. Does that mean economy is often expensive? → no: economy is 99.7% of tickets (the **base-rate problem**); compare shares per cabin.
3. **Chart 2, price vs days left:** cheapest ~45 days out, jumps at 14 and 7 days. *Spot the trap:* why the bump at 50–60 days? → **mix effect**: early checks were mostly expensive June flights; the same month shows no bump.
4. **Chart 3, non-stop vs connecting:** *Spot the trap:* is connecting really that much pricier? → connecting trips are longer; at similar distance the gap mostly disappears.
5. **Chart 4, correlation heatmap:** go through the ranked list. Key lessons: `baseFare` 0.997 confirms leakage; `isBasicEconomy` was a missed key feature; *puzzle:* why is `days_left` only −0.06 when chart 2 shows a clear effect? → correlation only catches straight lines.
6. **Missing values:** only 3 columns; mostly Spirit Airlines. *Check:* why not fill missing distance with the average? → every row would get the same distance; fill from the same route instead.

7. **Chart 5, airline prices:** compare mean, median and observation counts. Frontier has the lowest median; Spirit the lowest mean. Mixed-airline trips have their own group. *Spot the trap:* does a higher overall Delta fare prove an airline pricing effect? → routes, cabins and dates may differ; Chart 6 matches route, departure/search dates and fare/service categories: LGA → ORD, 57 shared date pairs across only 3 departure dates. American has the lowest matched mean ($188.13); this narrow example is not an overall airline ranking. Departure times still differ. Counts are price checks, not unique flights.

8. **Chart 7, route fares:** American Airlines from DFW, matching dates and fare/service categories. LGA averages $198.87 at 1,380 miles; PHL $376.56 at 1,298 miles. *Check:* can distance alone explain that ordering? → no. This covers only three departure dates; it does not isolate airport effects. Anas approved keeping origin/destination airports as candidate features because similar-distance routes can have different prices; check their value during modeling (decision #5).

9. **Chart 8, seats remaining:** fares do not form a steady trend; zero averages $206.55 versus $398.35 for one seat. *Spot the trap:* is zero cheap because it means sold out? → its meaning is unverified, and 95.78% of zero rows are Spirit, the rest Sun Country. Airline mix may explain the pattern; no scarcity effect is established. Anas approved retaining it as a candidate feature because weak straight-line correlation does not rule out useful information (decision #6). Check availability when predicting and value during modeling.

10. **Flight date:** Anas approved deriving days before departure and flight month because the charts show booking lead time and seasonal differences (decision #7). These dates are known when requesting a prediction.

11. **Fare basis code:** 12,365 categories; 9,182 have multiple prices. The most frequent code spans $217.10–$3,161.70. This is not a direct price lookup, but prediction-time availability is unverified. Anas approved omitting it from the first model version because it adds thousands of categories and its prediction-time availability is unverified (decision #8).

Phase 2 finished on 5 Dec 2026. Show the **"Handoff to Phase 3 · Preprocessing"** list as the historical starting point; then replay the Phase 3 decisions below. Phase 3 was subsequently closed after final review on 6 Dec 2026.

---

## Part 4b · Preprocessing replay (Phase 3, completed after final review on 6 Dec 2026)

This replay preserves the order of learning and corrections. Current final state: **12 raw inputs, 159 encoded columns**; earlier 8/10-input and 157-column figures refer to intermediate versions. Anas confirmed the final Run All/review and requested closure.

1. Open `notebooks/02_preprocess.ipynb`. Anas chose economy-only for the first model (decision #9): 2,455,411 retained observations and 6,236 excluded. *Check:* should `coach||first` or `premium coach` be kept? → no; every leg must be exactly `coach`. Keeping all cabins was also valid, but the approved scope simplifies this first version. No source data is overwritten.
2. **Flight-ID audit:** 17 IDs span different route/date combinations, affecting 642 rows. Only 2 span departure dates: the initial EDA audit missed the other 15 same-day route conflicts. *Check:* is checking dates alone enough? → no, also check routes. Anas approved keeping original IDs as conservative split groups (decision #10): prevent overlap without dropping data. This does not repair flight histories. The flight-level split is implemented in the next step; no learned preprocessing is fitted yet.

---

3. **Flight-level split:** standard 80/20 with `GroupShuffleSplit`, seed 42. Training: 1,967,694 rows / 141,928 IDs; test: 487,717 rows / 35,483 IDs. Zero shared IDs or source rows. *Check:* why are row percentages 80.14/19.86 instead of exactly 80/20? → IDs contain different numbers of observations. This is a held-out-flight test, not a future-period test. Cross-validation stays inside training and groups by flight. No learned preprocessing is fitted yet.

4. **Inputs and labels:** `X_train`/`X_test` hold eight starting features; `y_train`/`y_test` hold the `totalFare` label. Flight IDs stay separately in `groups_train`/`groups_test` for validation. *Check:* why must `totalFare` and `baseFare` be absent from X? → the first is the answer, and the second nearly reveals it. Dates become days left and categorical month. Training has 147,405 missing distances; no filling or encoding is fitted yet. Airline/duration candidates still need review before finalizing inputs.

5. **Airline/duration audit:** training has 31 distinct airline combinations, no missing airline and no unparsed/nonpositive duration values. Duration spans 46–2,576 minutes; distance/duration correlation is 0.706. *Check:* does correlation mean these two features are identical? → no. Anas approved adding both (decision #11): airlines and travel duration may add information beyond route/distance. At this intermediate step the input builder had ten columns; the final version has twelve after step 11.

6. **Route distance filling:** fit route medians on training inputs only; fill 147,405 training and 37,843 test gaps, leaving zero gaps and changing no observed distances. 235 training routes have usable medians. An unseen route falls back to the training median (1,467 miles); fallback unused on this split. *Check:* can we cross-validate the already filled training frame? → no; use raw X plus the full pipeline so filling refits within each fold. The separate filled frames are a preview. Next: categorical encoding and scaling; no model trained yet.

7. **Airline order and encoding:** Anas noticed the old sorting merged `Delta||American` with `American||Delta`. These are successive legs, not outbound/return tickets. Decision #12 preserves the exact order and repeated names, giving 111 training airline sequences (the old set representation had 31). Decision #13 one-hot encodes origin, destination, airline and month separately; days left stays numeric and day of month is not added. Training learns 151 indicator columns plus six numeric/boolean columns = 157. *Check:* why not force month to a straight numeric price trend? → EDA shows a seasonal peak. Unseen categories get zeros in their own block; vocabularies learn only from fitting data. Both filled/encoded matrices are previews; grouped CV uses raw X + the full pipeline. Numeric scaling is implemented in Step 8; no model trained.

8. **Scaling:** StandardScaler uses `(value − training mean) / training standard deviation` for distance, seats, days left and duration after distance filling. Anas asked for a simpler example before approving implementation; the earlier divide-by-average teaching example illustrates scaling but is not StandardScaler's formula. *Check:* did prices change? → no, y stays in dollars. Indicators stay 0/1. Scaled/unscaled variants keep the same 157 columns. Trees use unscaled inputs; MLP can benefit from scaling, ordinary linear regression does not generally require it. Every statistic refits inside each CV training fold. Seven tests and full notebook pass. Final review was subsequently completed after the additional checks below.

9. **Defense documentation:** use the Phase 3 journal's source-column inventory to trace every current input/exclusion. Untested omissions are labeled, not presented as proven useless features. *Check:* does mean approximately zero mean every observation is zero? → no: individual values remain below/at/above the training average; `-0.0` can be a tiny rounded negative residual. No target prices were rescaled.

10. **Final-review box plot:** after Anas asked about the TA's methods and said he felt lost, explained the plot and added a training-only price diagnostic. Q1 $196.60, median $302.60, Q3 $451.10; upper IQR fence $832.85. It flags 25,872 observations (1.31%), with no removals. *Check:* does a dot prove a bad record? → no. The negative lower fence is a calculated boundary, not an observed negative fare. Full-range and zoom panels show the same data. Anas correctly said a flagged fare may be genuine because of distance, connections or timing. Training follow-up: flagged median distance 2,743 vs 1,435 miles, connecting shares 86.6% vs 73.2%; external causes remain unverified. These are associations, not proof of cause. No rows removed.

11. **Elapsed/refundable review:** Anas asked what elapsed days means and hypothesized a refundable premium. All training rows match local final-arrival date minus first-departure date: 0 same date, 1 next date, 2 two dates later, not whole 24-hour periods. Refundable training fares average $2,689.77 versus $337.72 otherwise, but only 17 observations / 6 IDs exist. *Check:* can a rare group's high mean establish a general causal premium? → no; this is an unadjusted association. Anas approved adding both in decision #14: numeric elapsed days (optionally scaled) and 0/1 refundability. Current X has twelve inputs and the encoded output has 159 columns; earlier ten-input/157-column values are historical. Sources and results are in the journal/notebook.

12. **Zero seats source check:** the author README defines a remaining-seat count but does not explain zero specially. No verified reason for the airline-specific zeros was found. Keep interpretation uncertain; retaining recorded values under decision #6 is recommended, without calling zero sold out or imputing it. No code changes made.

13. **Zero-seat hypothesis check:** Anas suggested post-flight counts but called it unconfirmed. All 129,258 training zero rows were recorded 1–60 days ahead (median 27), so they are not literal post-flight snapshots. Within airline: Spirit 100% zero, Sun Country 94.23% zero. Carrier-specific reporting remains a concern; its cause is unverified. Model-validation follow-up should compare with/without the feature using grouped CV, not the test set. No values changed.

14. **Within-airline constancy:** Anas noted the zero-heavy feature may make no difference. Correct for distinguishing Spirit tickets (all zero); other airlines still vary (Delta/United: 10 recorded values each). *Check:* does variation itself prove usefulness? → no, grouped validation must compare with/without the feature. No exclusion approved.

15. **Final data-quality checklist:** zero exact full training-row duplicates, missing/nonfinite/nonpositive training prices, missing non-distance inputs, shared split IDs or forbidden model inputs. Seven checklist counts are zero; rows unchanged. Repeated searches on different dates are expected, not duplicates to delete. The full 12-input/159-column notebook passes; Anas has now confirmed his final Run All/review.

**Closure:** Anas confirmed the final review on 6 Dec 2026 and requested closure. All 27 source columns have documented roles; all 14 notebook code cells match the latest successful execution. Keep zero-seat semantics as an explicit limitation, the 17 refundable observations as a rarity warning, and the with/without-seat validation comparison as a modeling follow-up. The earlier premature completion claim and corrections remain recorded. See the journal's oral-defense summary for the short explanation of the whole phase.

---

## Part 4c · Modeling replay (Phase 4, completed 12 Dec 2026)

Open `notebooks/03_modeling.ipynb`. Teach one step at a time with the check question.

1. **Fair scoring:** grouped 5-fold CV on training only; learn from 4 groups of flights, score on the 5th, repeat. MAE = average dollars off. *Check:* why not pick the winner by test score? → that tunes to the exam; the test is used once, at the end.
2. **Baseline:** always guess the average (~$338) → **$147.02** off. *Check:* what does it ignore? → every feature.
3. **Linear regression:** starting amount + Σ(weight × input) → **$86.19**. The notebook shows one ticket's price as a receipt of weights.
4. **Decision tree:** yes/no questions ending in a leaf average; depth 20 best → **$72.93**. *Check:* unlimited depth is $3 off on study rows but $82 on new flights; why? → overfitting (memorizing).
5. **MLP:** neural network trained by backpropagation (the course lecture); (128, 64) → **$66.95**; training loss falls every epoch.
6. **Random forest** (decision #15): 50 trees on random row samples and random 30% of columns, prices averaged; depth 30 → **$63.64**, the best. *Check:* why does averaging help? → different trees make different mistakes, which cancel out.
7. **Seats check:** without seats $64.85, worse in all 5 folds → keep (decision #16).
8. **Final model** (decision #17): random forest, 50 trees, depth 30. *Check:* algorithm or model? → random forest is the algorithm; the model is it with our settings, trained on data.

## Part 4d · Evaluation replay (Phase 5, completed 12 Dec 2026)

Open `notebooks/04_evaluate.ipynb`.
1. **One-time test:** final forest trained on all training rows, tested once → **$63.61** off (CV estimated $63.64). *Check:* why does that match matter? → it shows our practice scoring was honest.
2. **Metrics:** regression metrics (MAE, RMSE, R², MAPE) fit a price model; accuracy, precision, recall, F1 and ROC-AUC are for classification. MAPE 22% (average % off), 61% of tickets within ±20%, R² 0.73.
3. **Where it struggles:** $800+ tickets ($267 off) because they're rare; best on cheap, common fares.

**Next is Phase 6:** cheat sheets, demo, report.

## Part 4e · Code walkthrough

Open `docs/CODE_MAP.md`. The lecturer asks "show me the function that…", so walk the code once: for each row, open the file, find the function and say in one sentence what it does. *Check:* where are missing values handled? → `RouteDistanceImputer` in `scripts/preprocessing.py`. Where is the train/test split? → `split_by_flight` in `scripts/data.py`.

## Part 5 · Mini defense check

Ask these one at a time, then give a short score and point out which parts to review:
1. Why this dataset?
2. Why sample whole flights, not random rows?
3. Why is `baseFare` leakage?
4. Why split by flight?
5. What's the base-rate problem? Give our example.
6. Why can a low correlation be misleading?
7. Why grouped cross-validation instead of the test set to choose a model?
8. How does a random forest make a prediction, and why does it beat one tree?

---

## Part 6 · Catch up to now

Read `docs/JOURNAL.md`: any phase marked *in progress* (or newer than this script) is where the team is now. Summarize what's been done there since this script was written, then tell them the next open step. They're now caught up.
