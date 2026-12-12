"""Training-only preprocessing steps for ATOM's model pipelines."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy import sparse
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


class RouteDistanceImputer(TransformerMixin, BaseEstimator):
    """Fill missing distance with the training median for the directional route.

    If a route has no observed training distance, use the overall training median.
    Put this transformer inside the model pipeline so CV refits it per fold.
    """

    def fit(self, X, y=None):
        route_columns = ['startingAirport', 'destinationAirport']
        distance = X['totalTravelDistance']
        observed = distance.dropna()
        if observed.empty or not np.isfinite(observed).all() or observed.le(0).any():
            raise ValueError('Fitting requires positive, finite observed distances.')
        self.route_medians_ = X.groupby(route_columns)['totalTravelDistance'].median()
        self.fallback_median_ = float(observed.median())
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, ['route_medians_', 'fallback_median_'])
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError('Transform columns must match the fitted input columns.')
        result = X.copy()
        missing = result['totalTravelDistance'].isna()
        routes = pd.MultiIndex.from_frame(
            result.loc[missing, ['startingAirport', 'destinationAirport']]
        )
        estimates = self.route_medians_.reindex(routes).fillna(self.fallback_median_)
        result.loc[missing, 'totalTravelDistance'] = estimates.to_numpy()
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_in_')
        return self.feature_names_in_.copy()


CATEGORICAL_INPUTS = [
    'startingAirport', 'destinationAirport', 'airline', 'flight_month',
]
NUMERIC_INPUTS = [
    'totalTravelDistance', 'seatsRemaining', 'days_left', 'duration_min', 'elapsedDays',
]
BOOLEAN_INPUTS = ['isNonStop', 'isBasicEconomy', 'isRefundable']


def to_dense_float32(X):
    """Convert the encoded matrix to a regular float32 array (fast for trees)."""
    return (X.toarray() if sparse.issparse(X) else np.asarray(X)).astype(np.float32)


def make_preprocessor(scale_numeric=False, dense=False, exclude=()):
    """Return a fresh, unfitted distance-filling and one-hot encoding pipeline.

    Call inside each model pipeline, passing raw X to grouped cross-validation.
    Enable numeric standardization for linear regression/MLP; leave it off for
    trees. Category indicators and boolean inputs are never standardized here.
    `dense=True` outputs a regular float32 array: tree training on our sparse
    matrix took over 10 minutes per fit versus about 10 seconds dense.
    `exclude` drops named inputs (e.g. `('seatsRemaining',)`) to test whether they help.
    """
    keep = lambda names: [name for name in names if name not in exclude]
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
        steps.append(('dense', FunctionTransformer(
            to_dense_float32, feature_names_out='one-to-one',
        )))
    return Pipeline(steps)
