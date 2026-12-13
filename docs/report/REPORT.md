# ATOM: Airfare Timing Optimization Model

**Predicting US economy flight ticket prices with supervised regression**

CS366 Introduction to Artificial Intelligence · Course project · December 2026

Team: [add team member names]

---

## Abstract

ATOM predicts the price of a US domestic economy flight ticket (`totalFare`, in USD) from the flight's route, airline, dates and fare type. We used a public Expedia dataset of 82 million ticket prices recorded in 2022, and sampled 3% of whole flights (2,461,647 tickets). After exploratory analysis, we cleaned the data, split it into training and test sets **by flight**, and built a preprocessing pipeline that fills missing distances, one-hot encodes categories and scales numbers using training data only. We compared a predict-the-average baseline, linear regression, a decision tree, an MLP neural network and a random forest with grouped 5-fold cross-validation. The **random forest** had the lowest error (cross-validation MAE $63.64). On the held-out test set, used once, it scored **MAE $63.61, RMSE $98.33 and R² 0.73**, with 61% of predictions within ±20% of the real price, against $147.54 for the baseline.

---

## 1. Problem statement

Airfares for the same trip vary widely with the route, the airline, the travel month and how far ahead the ticket is bought. ATOM answers one question: **given a flight and the day it is booked, what will the ticket cost?**

- **Task type:** supervised regression. Each training example comes with its real price (the label), and the output is a number.
- **Target:** `totalFare`, the full ticket price in USD.
- **Scope:** US domestic flights between 16 major airports, economy cabin, searches from April to October 2022.
- **Success criterion:** beat a model that always predicts the average price, measured by mean absolute error (MAE) on flights the model has never seen.
- **Out of scope (future work):** a "buy now or wait" recommendation, which would need a forecast of how one flight's price changes day to day.

## 2. Data description

### 2.1 Data acquisition

We compared three public datasets and chose the Expedia flight prices dataset by Dillon Wong (Kaggle, CC BY 4.0).

| Option | Dataset | Size | Outcome |
|---|---|---|---|
| A | EaseMyTrip flights (India, Feb–Mar 2022) | ~300k rows | Rejected: we preferred US data with repeated price checks per flight |
| **B** | **Expedia flights (USA, 2022)** | **82M rows, 31 GB** | **Chosen:** public, documented, and it records the same flight's price on many days |
| C | US DOT Consumer Airfare Report | ~262k rows | Rejected: rows are quarterly route averages, not individual tickets |

The data was collected by a program that searched Expedia every day and recorded the offered itineraries. Each row is one ticket offer on one search date, so **the same flight appears many times** (about 14 rows per flight in our sample).

**Sampling.** The full file (31 GB) does not fit in a laptop's memory (16 GB). We kept about 3% of **whole flights**: each flight ID (`legId`) is mapped to a fixed number from 0 to 99, and flights below 3 are kept with all their rows. This is reproducible and keeps every flight's price history intact.

| | Full dataset | Our sample |
|---|---|---|
| Tickets (rows) | 82,138,753 | **2,461,647** |
| Flights | — | **179,952** |
| Columns | 27 | 27 |
| Search dates | Apr–Oct 2022 | 16 Apr – 5 Oct 2022 |
| Flight dates | Apr–Nov 2022 | 17 Apr – 19 Nov 2022 |

### 2.2 Columns

| Role | Columns |
|---|---|
| Target | `totalFare` |
| Used as inputs | `startingAirport`, `destinationAirport`, `totalTravelDistance`, `isNonStop`, `isBasicEconomy`, `isRefundable`, `seatsRemaining`, `elapsedDays`, plus features derived from `flightDate`, `searchDate`, `travelDuration`, `segmentsAirlineName` |
| Used for splitting only | `legId` (flight ID) |
| Used for filtering only | `segmentsCabinCode` |
| Excluded | `baseFare` (leakage: correlation 0.997 with the target), `fareBasisCode` (12,365 categories; availability at prediction time unverified), per-leg detail columns |

## 3. Exploratory data analysis (EDA)

We explored the sample with eight charts and follow-up tables before changing any data (`notebooks/01_explore.ipynb`).

![Figure 1. Distribution of ticket prices (all cabins). Most fares are $200–500; the tail reaches $4,762.](figures/figure1.png)

*Figure 1. Distribution of ticket prices (all cabins). Most fares are $200–500; the tail reaches $4,762.*

- **Prices are right-skewed:** mean $340, median $304. Rare expensive tickets are expected to produce the largest errors.
- **Cabin drives expensive prices:** 67% of business and 48% of first-class tickets cost over $1,500, against 0.09% of economy. Economy is 99.7% of the rows.

![Figure 2. Average price by days before departure. Cheapest around 45 days out; prices jump in the last 14 and 7 days.](figures/figure2.png)

*Figure 2. Average price by days before departure. Cheapest around 45 days out; prices jump in the last 14 and 7 days.*

- **Booking lead time matters**, but not linearly. A bump 50–60 days out was a mix effect (early searches were for pricier June flights), so **flight month** is also needed.
- **Non-stop vs connecting:** $251 vs $373 on average, but connecting trips are longer; at equal distance the gap is small.

![Figure 3. Correlation between numeric columns.](figures/figure3.png)

*Figure 3. Correlation between numeric columns.*

- `baseFare` correlates 0.997 with `totalFare`: it is almost the answer itself, so it is **leakage** and was excluded.
- Distance (0.49), duration (0.43) and basic economy (−0.34) relate most to price. Days left has a low linear correlation (−0.06) even though Figure 2 shows a clear curve: a low correlation does not mean a feature is useless.
- **Missing values:** `totalTravelDistance` is missing for 7.5% of rows (84% of them Spirit Airlines). Two other columns have gaps (`segmentsEquipmentDescription` 1.9%, `segmentsDistance` 1.1%), but they are not model inputs.
- **Duplicates:** 0 exact duplicate rows.

## 4. Data preprocessing

### 4.1 Data cleaning

1. **Scope filter:** kept tickets with economy (`coach`) on every leg. 2,455,411 kept, 6,236 removed (0.25%), because premium cabins have too few examples to learn from.
2. **Flight-ID audit:** 17 IDs (642 rows) mapped to more than one route or date. We kept them and used the original ID as the split group, so these rows stay together.
3. **Duplicates:** 0 exact duplicate rows in the whole sample, so nothing was removed. Repeated checks of the same flight on different days are real observations with different prices; they are handled by splitting by flight (4.2).
4. **Outliers:** 25,872 training prices (1.31%) lie above the box-plot upper fence ($832.85). They are mostly long, connecting trips, i.e. real tickets, so they were **kept**.

![Figure 4. Training prices: full range (top) and zoom on the box (bottom).](figures/figure4.png)

*Figure 4. Training prices: full range (top) and zoom on the box (bottom).*

### 4.2 Train/test split by flight

We split 80/20 **before learning anything**, with `GroupShuffleSplit` grouped by `legId` (seed 42). All rows of a flight go to the same side; otherwise the model would see a flight's price on one day in training and be tested on almost the same price a day later.

| | Tickets | Flights |
|---|---:|---:|
| Training | 1,967,694 | 141,928 |
| Test | 487,717 | 35,483 |
| Shared flights | — | **0** |

### 4.3 Feature engineering

The model uses **12 inputs**: origin and destination airports, distance, non-stop, basic economy, refundable, seats remaining, elapsed days, and four derived features:

- `days_left` = flight date − search date (booking lead time)
- `flight_month` = month of the flight (treated as a category)
- `airline` = the ordered sequence of airlines on each leg (111 combinations)
- `duration_min` = total travel time in minutes

### 4.4 Data transformation

All transformation steps **learn from training data only** and sit inside each model's pipeline, so cross-validation re-learns them on each fold.

| Step | Method | Detail |
|---|---|---|
| Missing values (imputation) | `RouteDistanceImputer` (our own) | Fills missing distance with the training **median of the same route** (235 routes); 147,405 training and 37,843 test gaps filled |
| Encoding categories | One-hot encoding | Airports, airline sequence, month → 151 binary columns |
| Feature scaling | Standardization (`StandardScaler`) | The 5 numeric inputs, for linear regression and the MLP only; trees do not need it |
| Result | | **12 inputs → 159 columns** |

### 4.5 Challenges

- The raw data was larger than memory; solved by sampling whole flights.
- Averages misled several times (cabin mix, seasonal mix, distance); we used matched comparisons and shares instead of raw counts.
- Sorting airline names erased which airline flew which leg; we kept the original order.
- Trees on the sparse one-hot matrix took over 10 minutes per fit; a dense float32 matrix took about 10 seconds.

## 5. Model selection

| Model | Why we chose it |
|---|---|
| Baseline (predict the average) | The minimum any real model must beat |
| Linear regression | Simple and interpretable; price = starting amount + Σ(weight × input) |
| Decision tree | Captures non-linear rules (e.g. month × route); taught in the course |
| MLP neural network | Learns complex patterns through backpropagation; taught in the course |
| Random forest | An ensemble of decision trees, strong on tabular data; averaging many trees reduces the overfitting of a single tree |

**Validation method.** Grouped 5-fold cross-validation (`GroupKFold`) on the training set only: the training flights are split into 5 groups; each model learns from 4 and is scored on the 5th, five times. A flight never appears in both. **Metric:** MAE, the average number of dollars a prediction is off. The test set was not used for any choice.

**Hyperparameter tuning.** One key setting per model, compared with the same cross-validation: tree depth (5 to unlimited), MLP layer sizes ((64,), (128, 64), 30 epochs) and forest depth (20, 30, 40) with 50 trees and 30% of the columns tried at each split.

## 6. Implementation

**Tools:** Python, pandas, scikit-learn, matplotlib, Jupyter; dependencies pinned with `uv` (`uv.lock`). Random seeds are fixed (42), so every result is reproducible.

**Code structure.** Notebooks run each phase and keep their outputs; scripts hold the functions they call.

| Phase | Notebook | Script |
|---|---|---|
| Data acquisition | — | `scripts/make_sample.py` |
| EDA | `notebooks/01_explore.ipynb` | — |
| Cleaning and split | `notebooks/02_preprocess.ipynb` | `scripts/data.py` |
| Transformation | `notebooks/02_preprocess.ipynb` | `scripts/preprocessing.py` |
| Model building and training | `notebooks/03_modeling.ipynb` | `scripts/models.py` |
| Model evaluation | `notebooks/04_evaluate.ipynb` | `scripts/evaluate.py` |

Key code snippets:

*Listing 1. Train/test split by flight (scripts/data.py)*

```python
def split_by_flight(tickets, test_size=0.20, seed=42):
    """Split 80/20 so each flight lands only in training or only in test."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_rows, test_rows = next(splitter.split(tickets, groups=tickets[FLIGHT_ID]))
    train, test = tickets.iloc[train_rows], tickets.iloc[test_rows]
    assert not set(train[FLIGHT_ID]) & set(test[FLIGHT_ID]), 'A flight is in both sets.'
    return train, test
```

*Listing 2. Missing-value imputation by route (scripts/preprocessing.py)*

```python
class RouteDistanceImputer(TransformerMixin, BaseEstimator):
    """Fill missing totalTravelDistance with the training median of the same route.

    A route never seen in training gets the overall training median instead.
    """

    def fit(self, X, y=None):
        observed = X['totalTravelDistance'].dropna()
        if observed.empty:
            raise ValueError('No observed distances to learn from.')
        self.route_medians_ = X.groupby(ROUTE)['totalTravelDistance'].median()
        self.fallback_median_ = float(observed.median())
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        result = X.copy()
        missing = result['totalTravelDistance'].isna()
        routes = pd.MultiIndex.from_frame(result.loc[missing, ROUTE])
        medians = self.route_medians_.reindex(routes).fillna(self.fallback_median_)
        result.loc[missing, 'totalTravelDistance'] = medians.to_numpy()
        return result

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.copy()
```

*Listing 3. The final model: preprocessing + random forest in one pipeline (scripts/models.py)*

```python
def make_random_forest(max_depth=30, exclude=()):
    """50 trees, each trained on a bootstrap sample and trying 30% of the columns per split."""
    return Pipeline([
        ('prep', make_preprocessor(dense=True, exclude=exclude)),
        ('model', RandomForestRegressor(
            n_estimators=50, max_depth=max_depth, max_features=0.3, n_jobs=-1, random_state=SEED,
        )),
    ])
```

*Listing 4. Grouped 5-fold cross-validation (scripts/models.py)*

```python
CV_FOLDS = GroupKFold(n_splits=5)


def cross_validate_mae(model, X, y, groups, return_models=False):
    """Grouped 5-fold cross-validation, scored by MAE in dollars.

    Returns the training and validation MAE of each fold (and the five
    fitted models if return_models=True).
    """
    scores = cross_validate(
        model, X, y, groups=groups, cv=CV_FOLDS, scoring='neg_mean_absolute_error',
        return_train_score=True, return_estimator=return_models,
    )
    result = {'training_MAE': -scores['train_score'], 'validation_MAE': -scores['test_score']}
    if return_models:
        result['models'] = scores['estimator']
    return result
```

## 7. Results

### 7.1 Model comparison (cross-validation, training data)

| Model | Best setting | Training MAE | Validation MAE | Std across folds |
|---|---|---:|---:|---:|
| Baseline (average) | – | – | $147.02 | $0.27 |
| Linear regression | scaled inputs | – | $86.19 | $0.23 |
| Decision tree | depth 20 | $51.09 | $72.93 | $0.48 |
| MLP | layers (128, 64), 30 epochs | $59.35 | $66.95 | $0.84 |
| **Random forest** | **50 trees, depth 30** | $26.17 | **$63.64** | $0.38 |

- **Tuning:** tree depth 5 / 10 / 15 / 20 / 25 / unlimited → $97.45 / $82.53 / $74.67 / **$72.93** / $74.71 / $82.14. Forest depth 20 / **30** / 40 → $66.56 / **$63.64** / $64.46. MLP (64,) → $70.34.
- **Overfitting:** an unlimited tree was $3 off on its own training rows but $82 off on new flights; a depth-5 tree was too simple ($97 on both). Cross-validation found the balance.
- **Feature check:** removing `seatsRemaining` made the forest worse in all 5 folds ($64.85), so it was kept.

**Final model:** random forest, 50 trees, maximum depth 30, 30% of columns per split, trained once on all 1,967,694 training tickets (59 seconds).

### 7.2 Final evaluation (test set, used once)

| Metric | Random forest | Baseline |
|---|---:|---:|
| MAE (mean absolute error) | **$63.61** | $147.54 |
| RMSE (root mean squared error) | $98.33 | $189.51 |
| R² (coefficient of determination) | **0.731** | 0.000 |
| MAPE (mean absolute percentage error) | 22.1% | — |
| Predictions within ±20% of the real price | **61.0%** | — |
| Predictions within ±$50 | 55.4% | — |

The test MAE ($63.61) matches the cross-validation estimate ($63.64), which shows the validation method was honest. We report regression metrics because ATOM predicts a number; accuracy, precision, recall, F1 and ROC-AUC apply to classification.

![Figure 5. Predicted vs real price on the test set. Points close to the dashed line are accurate.](figures/figure5.png)

*Figure 5. Predicted vs real price on the test set. Points close to the dashed line are accurate.*

![Figure 6. Average error by real price range.](figures/figure6.png)

*Figure 6. Average error by real price range.*

![Figure 7. Average error by airline group (groups with 1,000+ test tickets).](figures/figure7.png)

*Figure 7. Average error by airline group (groups with 1,000+ test tickets).*

### 7.3 Analysis

- The model is most accurate on common fares (under $150: $45 off) and weakest on rare expensive ones ($800+: $267 off, 8,640 tickets), where predictions tend to be too low. This matches the right-skewed price distribution found in the EDA: few expensive examples to learn from.
- Errors are similar across most airline groups ($56–$73 off); Alaska ($80) and Sun Country ($100, only 1,619 test tickets) are the weakest.
- RMSE is well above MAE, showing a minority of large misses, mostly the $800+ fares.

## 8. Limitations

- The test set contains unseen flights from the same 2022 period, not future dates; performance on later years is unknown.
- Economy only; premium cabins are out of scope.
- Tuning was light: one main setting per model, with fixed seeds.
- The meaning of zero `seatsRemaining` (almost all Spirit and Sun Country) could not be verified.
- The model learns associations, not causes: it does not explain why a price changes.

## 9. Conclusions and future work

ATOM predicts US economy ticket prices with an average error of $63.61 on unseen flights, less than half the baseline's error, and explains about 73% of price variation. The most important choices were splitting by flight and learning every preprocessing step from training data only, which kept the evaluation honest: the cross-validation estimate matched the final test score.

**Future work:**

- A "buy now or wait" recommendation, which needs a forecasting model accurate at day-to-day price changes for the same flight, trained on earlier dates and tested on later ones.
- More data (a larger sample) and more tuning (more trees, other settings).
- Separate handling of expensive fares, where the error is largest.

## References

1. Wong, D. (2022). *Flight Prices* [Dataset]. Kaggle. https://www.kaggle.com/datasets/dilwong/flightprices (CC BY 4.0).
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
4. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.
5. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.
6. CS366 Introduction to Artificial Intelligence, course lectures (supervised learning, decision trees, backpropagation), 2026.

The full decision log with the reason for every choice is in `docs/DECISIONS.md`, and the project journal in `docs/JOURNAL.md`.
