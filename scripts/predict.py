"""Predict one ticket's price with the saved final model (demo helper).

A user knows the route, airline, dates and fare type, but not the itinerary's
distance or exact duration. Distance is left missing so the model's own
route-median imputer fills it; duration, seats and elapsed days come from the
typical values of matching *training* itineraries (demo_lookup.csv).

Build the lookup once:  uv run python -m scripts.predict
"""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[1] / 'data' / 'models'
MODEL_PATH = MODELS_DIR / 'atom_random_forest.joblib'
LOOKUP_PATH = MODELS_DIR / 'demo_lookup.csv'
ROUTE_KEYS = ['startingAirport', 'destinationAirport', 'airline', 'isNonStop']


def build_lookup(X_train):
    """Typical duration/seats/elapsed days per route, airline sequence and stops."""
    lookup = X_train.groupby(ROUTE_KEYS, observed=True).agg(
        duration_min=('duration_min', 'median'),
        seatsRemaining=('seatsRemaining', 'median'),
        elapsedDays=('elapsedDays', 'median'),
        tickets=('duration_min', 'size'),
    ).reset_index()
    lookup['carrier'] = lookup['airline'].str.split('||', regex=False).str[0]
    lookup['same_carrier'] = lookup['airline'].str.split('||', regex=False).map(lambda n: len(set(n)) == 1)
    return lookup


def load_model():
    return joblib.load(MODEL_PATH)


def load_lookup():
    return pd.read_csv(LOOKUP_PATH)


def options(lookup, origin=None, destination=None):
    """Choices that exist in training data: airports, then airlines for a route."""
    if origin is None:
        return sorted(lookup['startingAirport'].unique())
    rows = lookup[lookup['startingAirport'].eq(origin)]
    if destination is None:
        return sorted(rows['destinationAirport'].unique())
    rows = rows[rows['destinationAirport'].eq(destination) & rows['same_carrier']]
    return sorted(rows['carrier'].unique())


def make_ticket(lookup, origin, destination, carrier, nonstop, basic_economy,
                flight_date, booking_date):
    """Return a one-row DataFrame with the model's 12 raw inputs."""
    rows = lookup[lookup['startingAirport'].eq(origin) & lookup['destinationAirport'].eq(destination)
                  & lookup['carrier'].eq(carrier) & lookup['same_carrier']
                  & lookup['isNonStop'].eq(nonstop)]
    if rows.empty:
        raise ValueError(f'No {"non-stop" if nonstop else "connecting"} {carrier} '
                         f'itinerary {origin}→{destination} in the training data.')
    typical = rows.sort_values('tickets', ascending=False).iloc[0]
    days_left = (pd.Timestamp(flight_date) - pd.Timestamp(booking_date)).days
    if days_left < 0:
        raise ValueError('The booking date must be on or before the flight date.')
    return pd.DataFrame([{
        'startingAirport': origin,
        'destinationAirport': destination,
        'totalTravelDistance': np.nan,  # filled by the model's route-median imputer
        'isNonStop': bool(nonstop),
        'isBasicEconomy': bool(basic_economy),
        'seatsRemaining': int(typical['seatsRemaining']),
        'elapsedDays': int(typical['elapsedDays']),
        'isRefundable': False,
        'days_left': days_left,
        'flight_month': str(pd.Timestamp(flight_date).month),
        'airline': typical['airline'],
        'duration_min': float(typical['duration_min']),
    }])


def predict_price(model, ticket):
    return float(model.predict(ticket)[0])


if __name__ == '__main__':
    from scripts.data import load_split
    X_train, *_ = load_split()
    lookup = build_lookup(X_train)
    lookup.to_csv(LOOKUP_PATH, index=False)
    print(f'Saved {LOOKUP_PATH} ({len(lookup):,} itineraries)')
