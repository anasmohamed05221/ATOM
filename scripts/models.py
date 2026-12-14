"""Model building and training: each model is preprocessing + one regressor.

All models are compared with the same grouped 5-fold cross-validation on
training data only; the test set is used once, in notebook 04.
"""

from pathlib import Path

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from scripts.preprocessing import make_preprocessor

MODEL_PATH = Path(__file__).resolve().parents[1] / 'data/models/atom_random_forest.joblib'
SEED = 42
CV_FOLDS = GroupKFold(n_splits=5)  # each flight's tickets stay in one fold


def make_baseline():
    """Always predict the training average price."""
    return DummyRegressor(strategy='mean')


def make_linear_regression(scale_numeric=True):
    """Linear regression on scaled numbers and one-hot categories."""
    return Pipeline([
        ('prep', make_preprocessor(scale_numeric=scale_numeric)),
        ('model', LinearRegression()),
    ])


def make_decision_tree(max_depth):
    """One regression tree; max_depth limits how many questions it can ask."""
    return Pipeline([
        ('prep', make_preprocessor(dense=True)),
        ('model', DecisionTreeRegressor(max_depth=max_depth, random_state=SEED)),
    ])


def make_mlp(hidden_layers):
    """MLP neural network trained for 30 epochs, e.g. hidden_layers=(64,)."""
    return Pipeline([
        ('prep', make_preprocessor(scale_numeric=True)),
        ('model', MLPRegressor(hidden_layer_sizes=hidden_layers, max_iter=30, random_state=SEED)),
    ])


def make_random_forest(max_depth=30, exclude=()):
    """50 trees, each trained on a bootstrap sample and trying 30% of the columns per split."""
    return Pipeline([
        ('prep', make_preprocessor(dense=True, exclude=exclude)),
        ('model', RandomForestRegressor(
            n_estimators=50, max_depth=max_depth, max_features=0.3, n_jobs=-1, random_state=SEED,
        )),
    ])


def make_final_model():
    """The chosen model: random forest with depth 30 (lowest cross-validation error)."""
    return make_random_forest(max_depth=30)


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
