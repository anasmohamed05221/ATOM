"""Predict one ticket's price with the saved final model (demo helper).

A user knows the route, airline, dates and fare type, but not the itinerary's
distance or exact duration. Distance is left missing so the model's own
route-median imputer fills it; duration, seats and elapsed days come from the
typical values of matching *training* itineraries (demo_lookup.csv).

Build the lookup once:  uv run python -m scripts.predict
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[1] / 'data' / 'models'
MODEL_PATH = MODELS_DIR / 'atom_random_forest.joblib'
LOOKUP_PATH = MODELS_DIR / 'demo_lookup.csv'
ROUTE_KEYS = ['startingAirport', 'destinationAirport', 'airline', 'isNonStop']


TEST_MAE = 63.61  # final model's average error on the held-out test set (Phase 5)


def build_lookup(X_train, y_train):
    """Typical inputs and usual training fares per route, airline sequence and stops."""
    rows = X_train.assign(price=y_train)
    lookup = rows.groupby(ROUTE_KEYS, observed=True).agg(
        duration_min=('duration_min', 'median'),
        seatsRemaining=('seatsRemaining', 'median'),
        elapsedDays=('elapsedDays', 'median'),
        tickets=('duration_min', 'size'),
        price_low=('price', lambda p: p.quantile(0.25)),
        price_median=('price', 'median'),
        price_high=('price', lambda p: p.quantile(0.75)),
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


def nonstop_options(lookup, origin, destination, carrier):
    """Which stop types (True = non-stop) exist in training for this route and airline."""
    rows = lookup[lookup['startingAirport'].eq(origin) & lookup['destinationAirport'].eq(destination)
                  & lookup['carrier'].eq(carrier) & lookup['same_carrier']]
    return sorted(rows['isNonStop'].unique(), reverse=True)


def _typical(lookup, origin, destination, carrier, nonstop):
    rows = lookup[lookup['startingAirport'].eq(origin) & lookup['destinationAirport'].eq(destination)
                  & lookup['carrier'].eq(carrier) & lookup['same_carrier']
                  & lookup['isNonStop'].eq(nonstop)]
    if rows.empty:
        raise ValueError(f'No {"non-stop" if nonstop else "connecting"} {carrier} '
                         f'itinerary {origin}→{destination} in the training data.')
    return rows.sort_values('tickets', ascending=False).iloc[0]


def make_ticket(lookup, origin, destination, carrier, nonstop, basic_economy,
                flight_date, booking_date):
    """Return a one-row DataFrame with the model's 12 raw inputs."""
    typical = _typical(lookup, origin, destination, carrier, nonstop)
    days_left = (pd.Timestamp(flight_date) - pd.Timestamp(booking_date)).days
    if not 1 <= days_left <= 60:
        raise ValueError('Book 1 to 60 days before the flight (the range in our data).')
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


def explain(model, lookup, ticket):
    """Price plus the facts the demo animates: every tree's vote, steps and route context."""
    start = time.perf_counter()
    price = predict_price(model, ticket)
    seconds = time.perf_counter() - start
    prep, forest = model.named_steps['prep'], model.named_steps['model']
    filled = prep.named_steps['route_distance'].transform(ticket)['totalTravelDistance'].iloc[0]
    encoded = prep.transform(ticket)
    votes = [float(tree.predict(encoded)[0]) for tree in forest.estimators_]
    row = ticket.iloc[0]
    typical = _typical(lookup, row['startingAirport'], row['destinationAirport'],
                       row['airline'].split('||')[0], bool(row['isNonStop']))
    low, high = float(typical['price_low']), float(typical['price_high'])
    return {
        'price': price, 'votes': votes, 'seconds': seconds,
        'distance': float(filled), 'features': int(encoded.shape[1]),
        'error': TEST_MAE, 'likely_low': price - TEST_MAE, 'likely_high': price + TEST_MAE,
        'usual_low': low, 'usual_high': high, 'usual_tickets': int(typical['tickets']),
        'verdict': 'Above usual' if price > high else 'Below usual' if price < low else 'Within usual',
    }


if __name__ == '__main__':
    from scripts.data import load_split
    X_train, y_train, *_ = load_split()
    lookup = build_lookup(X_train, y_train)
    lookup.to_csv(LOOKUP_PATH, index=False)
    print(f'Saved {LOOKUP_PATH} ({len(lookup):,} itineraries)')
