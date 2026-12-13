"""Data transformation: fill missing distance, one-hot encode, scale.

Every step here learns from training data only. It sits inside each model's
pipeline, so cross-validation refits it on each fold's training part.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL_INPUTS = ['startingAirport', 'destinationAirport', 'airline', 'flight_month']
NUMERIC_INPUTS = ['totalTravelDistance', 'seatsRemaining', 'days_left', 'duration_min', 'elapsedDays']
BOOLEAN_INPUTS = ['isNonStop', 'isBasicEconomy', 'isRefundable']
ROUTE = ['startingAirport', 'destinationAirport']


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


def to_dense_float32(X):
    """Turn the encoded matrix into a regular float32 array (much faster for trees)."""
    return (X.toarray() if sparse.issparse(X) else np.asarray(X)).astype(np.float32)


def make_preprocessor(scale_numeric=False, dense=False, exclude=()):
    """Return a new, unfitted preprocessing pipeline.

    scale_numeric: standardize numbers (for linear regression and MLP, not trees).
    dense: output a regular array instead of a sparse one (for trees).
    exclude: inputs to leave out, e.g. ('seatsRemaining',).
    """
    def keep(names):
        return [name for name in names if name not in exclude]

    columns = ColumnTransformer(
        transformers=[
            ('categories', OneHotEncoder(handle_unknown='ignore'), keep(CATEGORICAL_INPUTS)),
            ('numeric', StandardScaler() if scale_numeric else 'passthrough', keep(NUMERIC_INPUTS)),
            ('boolean', 'passthrough', keep(BOOLEAN_INPUTS)),
        ],
        remainder='drop',
        sparse_threshold=1.0,
    )
    steps = [('route_distance', RouteDistanceImputer()), ('columns', columns)]
    if dense:
        steps.append(('dense', FunctionTransformer(to_dense_float32, feature_names_out='one-to-one')))
    return Pipeline(steps)
