"""Data cleaning and train/test split: from the raw sample to model inputs.

Steps: load the 3% sample -> keep economy tickets -> split 80/20 by flight
-> build the 12 model inputs. Nothing is learned from the data here; learned
steps (filling missing distance, encoding, scaling) live in preprocessing.py.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SAMPLE_PATH = Path(__file__).resolve().parents[1] / 'data/processed/flights_sample_3pct.parquet'
TARGET = 'totalFare'   # the price we predict (USD)
FLIGHT_ID = 'legId'    # one flight; it appears once per search date


def load_sample(path=SAMPLE_PATH):
    """Read the 3% flight sample (2.46M tickets, 180k flights)."""
    return pd.read_parquet(path)


def keep_economy(sample):
    """Keep tickets where every leg is in the coach (economy) cabin."""
    all_coach = sample['segmentsCabinCode'].str.fullmatch(r'coach(?:\|\|coach)*', na=False)
    return sample.loc[all_coach].copy()


def split_by_flight(tickets, test_size=0.20, seed=42):
    """Split 80/20 so each flight lands only in training or only in test."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_rows, test_rows = next(splitter.split(tickets, groups=tickets[FLIGHT_ID]))
    train, test = tickets.iloc[train_rows], tickets.iloc[test_rows]
    assert not set(train[FLIGHT_ID]) & set(test[FLIGHT_ID]), 'A flight is in both sets.'
    return train, test


def make_inputs(tickets):
    """Build the 12 model inputs. Price, ID and fare-code columns stay out."""
    inputs = tickets[[
        'startingAirport', 'destinationAirport', 'totalTravelDistance',
        'isNonStop', 'isBasicEconomy', 'seatsRemaining', 'elapsedDays', 'isRefundable',
    ]].copy()
    flight_date = pd.to_datetime(tickets['flightDate'])
    search_date = pd.to_datetime(tickets['searchDate'])
    inputs['days_left'] = (flight_date - search_date).dt.days
    inputs['flight_month'] = flight_date.dt.month.astype('string')
    inputs['airline'] = tickets['segmentsAirlineName']  # ordered, one name per leg
    inputs['duration_min'] = pd.to_timedelta(tickets['travelDuration']).dt.total_seconds() / 60
    return inputs


def load_split(path=SAMPLE_PATH):
    """Run every step above: (X_train, y_train, groups_train, X_test, y_test, groups_test)."""
    economy = keep_economy(load_sample(path))
    train, test = split_by_flight(economy)
    return (
        make_inputs(train), train[TARGET].copy(), train[FLIGHT_ID].copy(),
        make_inputs(test), test[TARGET].copy(), test[FLIGHT_ID].copy(),
    )
