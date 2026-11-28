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

1. **First look:** shape, first rows, `describe()`, one flight's price over time.
2. **Chart 1, price histogram:** right-skewed. *Spot the trap:* most tickets over $1,500 are economy. Does that mean economy is often expensive? → no: economy is 99.7% of tickets (the **base-rate problem**); compare shares per cabin.
3. **Chart 2, price vs days left:** cheapest ~45 days out, jumps at 14 and 7 days. *Spot the trap:* why the bump at 50–60 days? → **mix effect**: early checks were mostly expensive June flights; the same month shows no bump.
4. **Chart 3, non-stop vs connecting:** *Spot the trap:* is connecting really that much pricier? → connecting trips are longer; at similar distance the gap mostly disappears.
5. **Chart 4, correlation heatmap:** go through the ranked list. Key lessons: `baseFare` 0.997 confirms leakage; `isBasicEconomy` was a missed key feature; *puzzle:* why is `days_left` only −0.06 when chart 2 shows a clear effect? → correlation only catches straight lines.
6. **Missing values:** only 3 columns; mostly Spirit Airlines. *Check:* why not fill missing distance with the average? → every row would get the same distance; fill from the same route instead.

Then show the **"Implications for preprocessing"** list in the journal: this is where exploration turns into decisions.

---

## Part 5 · Mini defense check

Ask these one at a time, then give a short score and point out which parts to review:
1. Why this dataset?
2. Why sample whole flights, not random rows?
3. Why is `baseFare` leakage?
4. Why split by flight?
5. What's the base-rate problem? Give our example.
6. Why can a low correlation be misleading?

---

## Part 6 · Catch up to now

Read `docs/JOURNAL.md`: any phase marked *in progress* (or newer than this script) is where the team is now. Summarize what's been done there since this script was written, then tell them the next open step. They're now caught up.
