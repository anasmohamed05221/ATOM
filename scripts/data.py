"""Rebuild ATOM's economy-only, flight-level train/test split (Phase 3 rules).

Same steps as notebooks/02_preprocess.ipynb: all-coach filter, GroupShuffleSplit
80/20 by `legId` with seed 42, and the 12 approved raw inputs. Nothing is fitted
here; learned preprocessing lives in scripts/preprocessing.py.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SAMPLE_PATH = Path(__file__).resolve().parents[1] / 'data/processed/flights_sample_3pct.parquet'


def make_inputs(rows):
    """Return the 12 raw model inputs; price, ID and fare-code columns stay out."""
    inputs = rows[[
        'startingAirport', 'destinationAirport', 'totalTravelDistance',
        'isNonStop', 'isBasicEconomy', 'seatsRemaining', 'elapsedDays', 'isRefundable',
    ]].copy()
    departure_date = pd.to_datetime(rows['flightDate'], errors='raise')
    search_date = pd.to_datetime(rows['searchDate'], errors='raise')
    inputs['days_left'] = (departure_date - search_date).dt.days
    inputs['flight_month'] = departure_date.dt.month.astype('string')
    inputs['airline'] = rows['segmentsAirlineName'].copy()
    inputs['duration_min'] = (
        pd.to_timedelta(rows['travelDuration'], errors='raise').dt.total_seconds() / 60
    )
    return inputs


def load_split(path=SAMPLE_PATH):
    """Return (X_train, y_train, groups_train, X_test, y_test, groups_test)."""
    sample = pd.read_parquet(path)
    economy_only = sample['segmentsCabinCode'].str.fullmatch(r'coach(?:\|\|coach)*', na=False)
    economy = sample.loc[economy_only]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_pos, test_pos = next(splitter.split(economy, groups=economy['legId']))
    train, test = economy.iloc[train_pos], economy.iloc[test_pos]
    assert not set(train['legId']) & set(test['legId']), 'A flight ID is on both sides.'
    return (
        make_inputs(train), train['totalFare'].copy(), train['legId'].copy(),
        make_inputs(test), test['totalFare'].copy(), test['legId'].copy(),
    )
