# ATOM code map

Where each step of the ML pipeline lives. The **notebooks** run the steps and show the results; the **scripts** hold the functions the notebooks call.

## Files by phase

| Phase | Notebook (runs it, shows results) | Script (the functions) |
|---|---|---|
| Data acquisition | — | `scripts/make_sample.py` |
| Exploratory data analysis (EDA) | `notebooks/01_explore.ipynb` | — |
| Preprocessing: cleaning and split | `notebooks/02_preprocess.ipynb`, Steps 1–4 | `scripts/data.py` |
| Preprocessing: transformation | `notebooks/02_preprocess.ipynb`, Steps 5–7 | `scripts/preprocessing.py` |
| Model building and training | `notebooks/03_modeling.ipynb` | `scripts/models.py` |
| Model evaluation | `notebooks/04_evaluate.ipynb` | `scripts/evaluate.py` |
| Tests | — | `scripts/test_preprocessing.py` (9 unit tests) |
| Demo (optional) | `demo/demo.ipynb` | `demo/` (Streamlit page) |

## "Show me the function that…"

| …does this | File → function | What it does |
|---|---|---|
| Samples the raw data | `make_sample.py` → `flight_bucket`, `main` | Keeps every ticket of about 3% of flights, chosen by `legId` (reproducible) |
| Loads the data | `data.py` → `load_sample` | Reads the 3% sample: 2,461,647 tickets |
| Cleans the data | `data.py` → `keep_economy` | Keeps tickets with economy (coach) on every leg; removes 6,236 |
| Checks duplicates | notebook 01 "Duplicate rows"; notebook 02 "Review · Duplicates and missing values" | 0 exact duplicate rows, so nothing to remove. Repeated checks of the same flight are handled by `split_by_flight` |
| Splits train and test | `data.py` → `split_by_flight` | `GroupShuffleSplit`, 80/20 by `legId`, seed 42; no flight in both sets |
| Creates the features | `data.py` → `make_inputs` | Picks the 12 inputs; derives `days_left`, `flight_month`, `duration_min`; leaves out `totalFare`, `baseFare`, `fareBasisCode`, `legId` |
| Handles missing values | `preprocessing.py` → `RouteDistanceImputer` | Fills missing `totalTravelDistance` with the training median of the same route |
| Encodes categories | `preprocessing.py` → `make_preprocessor` (`OneHotEncoder`) | Airports, airline, month → 0/1 columns; 12 inputs → 159 columns |
| Scales numbers | `preprocessing.py` → `make_preprocessor(scale_numeric=True)` (`StandardScaler`) | Used for linear regression and the MLP only |
| Builds each model | `models.py` → `make_baseline`, `make_linear_regression`, `make_decision_tree`, `make_mlp`, `make_random_forest` | Each is a `Pipeline`: preprocessing + one regressor |
| Cross-validates | `models.py` → `cross_validate_mae` (`CV_FOLDS`) | Grouped 5-fold CV (`GroupKFold`), scored by MAE |
| Trains the final model | notebook 04, Step 1: `make_final_model().fit(X_train, y_train)` | Random forest: 50 trees, depth 30, `max_features=0.3` |
| Saves the model | notebook 04, Step 1: `joblib.dump(final_model, MODEL_PATH)` | `data/models/atom_random_forest.joblib` |
| Computes the metrics | `evaluate.py` → `regression_scores`, `percentage_scores` | MAE, RMSE, R²; MAPE, within ±10% / ±20% / ±$50 |

## How the code flows

```
data.py           load_sample → keep_economy → split_by_flight → make_inputs
                                                   │
                         X_train, y_train ◄────────┴────────► X_test, y_test (unused until notebook 04)
                                   │
models.py         Pipeline = make_preprocessor(...) + regressor
preprocessing.py             ├─ RouteDistanceImputer   fill missing distance
                             ├─ OneHotEncoder          categories → 0/1 columns
                             ├─ StandardScaler         linear regression and MLP only
                             └─ to_dense_float32       trees only (speed)
                                   │
notebook 03       cross_validate_mae on 5 grouped folds → random forest has the lowest MAE
                                   │
notebook 04       make_final_model().fit(X_train, y_train) → save → predict X_test
evaluate.py                         → regression_scores, percentage_scores
```

**Why preprocessing sits inside the model's `Pipeline`:** during cross-validation, each fold re-learns the route medians, category lists and scaling from its own training part only. Nothing leaks from the validation fold or from the test set.

**The three scikit-learn verbs:**
- `fit`: learn from training data (route medians, tree splits, weights)
- `transform`: apply what was learned (fill gaps, encode, scale)
- `predict`: output a price
