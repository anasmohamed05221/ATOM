# ATOM Decision Log

Every key decision, with the reason in one sentence. Use this to prepare for the defense.

Every implementation action, including routine defaults, is recorded in the [journal](JOURNAL.md). The Phase 3 recap includes the final source-column inventory, step-by-step evidence, corrections and verification. Routine settings do not need repeated approval or separate decision rows, but must not be left undocumented. Reasons quoted as Anas's words must be his actual words or wording he explicitly approved.

| # | Decision | Why |
|---|---|---|
| 1 | Regression first (predict the price); buy-or-wait classification only as an optional extension | Regression is the core goal; buy-or-wait needs each flight's price recorded on many days, so we add it only if time and data allow. |
| 2 | Dataset: [Flight Prices (Expedia, USA, 2022)](https://www.kaggle.com/datasets/dilwong/flightprices) by Dillon Wong, CC BY 4.0 | It records the same flight's price on different search dates, which supports our optional buy-or-wait extension and shows how a single flight's price changes; it is publicly available (CC BY 4.0) with every column documented. |
| 3 | Cut the 31 GB dataset by sampling about 3% of whole flights (all rows of each chosen flight) | To make sure we don't lose the price history of our chosen flights, because the buy-or-wait extension needs each flight's full history. |
| 4 | Compare airline prices on the same route, matching dates and observed fare/service categories for the comparison | "If you want to compare their prices, actually we need to compare the same flights or the same routes." — Anas |
| 5 | Keep starting and destination airports as candidate features; check during modeling whether they improve predictions | Routes can have different prices even at similar distances, so distance alone may miss useful information. |
| 6 | Keep `seatsRemaining` as a candidate feature, subject to availability when predicting; test its value during modeling | Seat count may contain useful price information even though its straight-line correlation is weak. |
| 7 | Use `flightDate` to create days before departure (`flightDate − searchDate`) and flight month | Our charts showed that prices differ by booking lead time and flight month. |
| 8 | Leave `fareBasisCode` out of the first model version | It adds thousands of categories, and we have not confirmed it would be available when requesting a prediction. |
| 9 | Focus the first model on tickets with economy (`coach`) on every leg; exclude premium and mixed-cabin tickets | We focus on economy because it dominates our data, while premium cabins have too few examples for reliable training. |
| 10 | Keep all economy rows and use the original `legId` as the split group, including the 17 IDs with route/date conflicts | Keeping every row of an ID on the same side prevents overlap without dropping data; this conservatively groups the conflicting trips together. |
| 11 | Add participating-airline combination and travel duration in minutes as candidate inputs; check their value during modeling | Airlines and travel duration may add price information beyond route and distance. |
| 12 | Preserve the ordered airline sequence, including repeated names, instead of sorting/deduplicating leg airlines | Different airline assignments on successive legs should remain distinguishable; sorting merged them. |
| 13 | One-hot encode origin, destination, ordered airline sequence and flight month; keep days left numeric and do not add day of month for now | Categories have no useful numerical price order; our seasonal pattern is not a straight monthly trend, while days before departure has a meaningful numeric scale. |
| 14 | Retain `elapsedDays` as a numeric candidate and `isRefundable` as a 0/1 candidate; check their value during modeling | Calendar-day crossing may add information beyond duration, and refundable fares may differ in price; the refundable training group is too rare to assume a strong general effect. |
| 15 | Compare four models against the predict-the-average baseline: linear regression, decision tree and MLP (taught in the course) plus random forest | Random forest is usually a strong contender for table data like ours, so we test it alongside the course models. |
| 16 | Keep `seatsRemaining` as recorded (no special handling of Spirit's zeros) | Removing it made the random forest worse in all 5 folds ($63.64 → $64.85), and since only Spirit and Sun Country record 0, the zero can't mislead the model about other airlines. |
| 17 | Final model: random forest (50 trees, `max_depth=30`, `max_features=0.3`) with the full 12-input preprocessing pipeline, refit on all training rows before the one-time test evaluation | "Lowest error" — Anas. Its grouped-CV MAE ($63.64) beat MLP ($66.95), decision tree ($72.93), linear regression ($86.19) and the baseline ($147.02). |
| 18 | No slide deck: prepare the discussion with clean code (one script per pipeline phase), the saved model, the documentation and a code map (`docs/CODE_MAP.md`) | The lecturer's discussion centers on the code ("show me the function that handled missing values"), so we must know where each step lives and what each function does. |
| 19 | Keep the demo isolated in `demo/` (page, panel, logo, notebook, prediction helper) | It's optional and not part of the model code, so it shouldn't add overhead to what we show and defend. |

## Phase 3 closure
Closed on 6 Dec 2026 after Anas confirmed the final notebook review and requested closure. Decisions #5–14 and the existing leakage/splitting rules are implemented in the current 12-input first version. The [Phase 3 recap](JOURNAL.md#phase-3--preprocessing--56-dec-2026--completed) preserve routine implementation settings, evidence, corrections and limitations. No new method, feature removal, or proof of feature usefulness is implied by closing the phase.

## Notes for later steps
- **Split by flight, not by row** (issue #2): all rows of one flight go to training or to testing, never both. Otherwise the model sees the same flight's price on nearby days, which is leakage.
- **`baseFare` is leakage** when predicting `totalFare`: it is almost the same number. Remove it.
