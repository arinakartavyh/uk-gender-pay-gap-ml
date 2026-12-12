"""Model factory. Every model is a full sklearn Pipeline: preprocessing is fitted on the training part only."""
from __future__ import annotations

import numpy as np
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import BONUS_SHARE, ENGINEERED, FQ, SIZE_ORDER
from .torch_mlp import TorchMLPRegressor

CONTINUOUS = FQ + BONUS_SHARE + ENGINEERED

# Hyperparameters. sklearn MLP: chosen in the coursework by 5-fold group CV (notebooks/02_ml_research.ipynb).
# Torch MLP and CatBoost: chosen by scripts/tune.py (5-fold group CV on the training part of split 42).
SKLEARN_MLP = dict(hidden_layer_sizes=(128, 64), alpha=1.0, activation="relu", solver="adam",
                   learning_rate_init=1e-3, batch_size=64, max_iter=1000, early_stopping=True,
                   validation_fraction=0.1, n_iter_no_change=20)
TORCH_MLP = dict(hidden=(128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=128, huber_delta=0.3)
CATBOOST = dict(loss_function="MAE", iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=3)
HGB = dict(loss="absolute_error", max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20)


def make_preprocessor(features, size="onehot"):
    cont = [c for c in features if c in CONTINUOUS]
    binary = [c for c in features if c not in CONTINUOUS and c != "EmployerSize"]
    transformers = []
    if cont:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("scale", StandardScaler())]), cont))
    if binary:
        transformers.append(("bin", "passthrough", binary))
    if "EmployerSize" in features:
        if size == "onehot":
            enc = OneHotEncoder(categories=[SIZE_ORDER], handle_unknown="ignore", sparse_output=False)
        else:
            enc = OrdinalEncoder(categories=[SIZE_ORDER], handle_unknown="use_encoded_value", unknown_value=-1)
        transformers.append(("size", enc, ["EmployerSize"]))
    return ColumnTransformer(transformers)


class AveragingRegressor(BaseEstimator, RegressorMixin):
    """Simple average of several fitted pipelines (no stacking, no extra parameters to fit)."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        self.fitted_ = [clone(m).fit(X, y) for m in self.members]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.fitted_], axis=0)


def make_model(name: str, features: list[str], seed: int = 42, params: dict | None = None):
    params = params or {}
    if name == "baseline":
        return Pipeline([("prep", make_preprocessor(features)), ("model", DummyRegressor(strategy="median"))])
    if name == "linear":
        return Pipeline([("prep", make_preprocessor(features)), ("model", LinearRegression())])
    if name == "mlp_sklearn":
        est = MLPRegressor(**{**SKLEARN_MLP, "random_state": seed, **params})
        return Pipeline([("prep", make_preprocessor(features)), ("model", est)])
    if name == "mlp_torch":
        est = TorchMLPRegressor(**{**TORCH_MLP, "random_state": seed, **params})
        return Pipeline([("prep", make_preprocessor(features)), ("model", est)])
    if name == "hgb":
        est = HistGradientBoostingRegressor(**{**HGB, "random_state": seed, **params})
        return Pipeline([("prep", make_preprocessor(features, size="ordinal")), ("model", est)])
    if name == "catboost":
        est = CatBoostRegressor(**{**CATBOOST, "random_seed": seed, "verbose": 0, "thread_count": -1, "allow_writing_files": False, **params})
        return Pipeline([("prep", make_preprocessor(features, size="ordinal")), ("model", est)])
    if name == "ensemble":
        return AveragingRegressor([make_model("mlp_torch", features, seed), make_model("catboost", features, seed)])
    raise ValueError(f"unknown model: {name}")
