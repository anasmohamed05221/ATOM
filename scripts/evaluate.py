"""Model evaluation: regression metrics comparing predicted and real prices."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_scores(y_true, y_pred):
    """MAE and RMSE in dollars, and R² (share of price variation explained)."""
    return {
        'MAE_$': mean_absolute_error(y_true, y_pred),
        'RMSE_$': mean_squared_error(y_true, y_pred) ** 0.5,
        'R2': r2_score(y_true, y_pred),
    }


def percentage_scores(y_true, y_pred):
    """How far off predictions are in percent, and how many are close to the real price."""
    real = np.asarray(y_true)
    abs_error = np.abs(np.asarray(y_pred) - real)
    pct_error = abs_error / real
    return {
        'MAPE (average % off)': pct_error.mean() * 100,
        'Median % off': np.median(pct_error) * 100,
        'Within ±10% of real price (% of tickets)': (pct_error <= 0.10).mean() * 100,
        'Within ±20% of real price (% of tickets)': (pct_error <= 0.20).mean() * 100,
        'Within ±$50 (% of tickets)': (abs_error <= 50).mean() * 100,
    }
