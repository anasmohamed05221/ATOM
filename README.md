# ATOM
Airfare Timing Optimization Model: predicting US flight ticket prices with machine learning (CS366 Intro to AI course project).

ATOM is a supervised regression model that predicts a US domestic economy ticket's price (`totalFare`) from its route, airline, dates and fare type. The final model is a random forest. On unseen flights it scores **MAE $63.61**, **RMSE $98.33** and **R² 0.73**, with 61% of predictions within ±20% of the real price. A predict-the-average baseline scores MAE $147.54.

- **Report:** [docs/report/ATOM_Report.pdf](docs/report/ATOM_Report.pdf) ([web version](docs/report/REPORT.md))
- **Where each step lives in the code:** [docs/CODE_MAP.md](docs/CODE_MAP.md)
- **Decisions and why:** [docs/DECISIONS.md](docs/DECISIONS.md)
- **Project journey:** [docs/JOURNAL.md](docs/JOURNAL.md)

## Project structure

```
scripts/      the functions, one file per phase
  make_sample.py      data acquisition (3% sample of whole flights)
  data.py             data cleaning + train/test split by flight
  preprocessing.py    missing values, one-hot encoding, scaling
  models.py           the models + grouped cross-validation
  evaluate.py         evaluation metrics
notebooks/    run each phase and show the results
  01_explore      EDA
  02_preprocess   preprocessing
  03_modeling     model comparison with cross-validation
  04_evaluate     final training + test evaluation
demo/         optional demo: notebook + web page
docs/         report, code map, decisions, journal
```

## How to run

**1. Install.** Install [uv](https://docs.astral.sh/uv/), then run this in the project folder:

```
uv sync
```

**2. Get the data** (not in the repo: 31 GB raw). Download the [Flight Prices dataset](https://www.kaggle.com/datasets/dilwong/flightprices) (Kaggle account and API token needed) and cut it to the 3% sample:

```
uv run kaggle datasets download dilwong/flightprices -p data/raw
uv run python scripts/make_sample.py
```

This creates `data/processed/flights_sample_3pct.parquet` (2,461,647 tickets, 214 MB).

**3. Run the notebooks in order** in Jupyter or VS Code (kernel: the project's `.venv`):

| Notebook | Time |
|---|---|
| `notebooks/01_explore.ipynb` | ~1 min |
| `notebooks/02_preprocess.ipynb` | ~2 min |
| `notebooks/03_modeling.ipynb` | ~40 min (trains 5 model types × 5 folds) |
| `notebooks/04_evaluate.ipynb` | ~2 min; saves the model to `data/models/` (645 MB) |

Every notebook already shows its saved results, so you can read them without running anything.

**4. Tests:**

```
uv run python -m unittest scripts.test_preprocessing
```

**5. Demo (optional).** This needs the model saved by notebook 04:

```
uv run python -m demo.predict      # once: builds the demo lookup table
uv run streamlit run demo/app.py   # web page
```

## Data and license

Data: [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices) by Dillon Wong, CC BY 4.0. Code: MIT License.

**New to the team?** Open [Claude Code](https://claude.com/claude-code) in this repo and say: *"Onboard me using ONBOARDING.md."*
