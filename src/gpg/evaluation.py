"""Splits, metrics and paired comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

TEST_SIZE = 0.2


def group_split(frame: pd.DataFrame, seed: int, test_size: float = TEST_SIZE):
    """80/20 split where identical joint reports of a company group never land on both sides."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(frame, groups=frame["dup_group"]))


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MedAE": median_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "Bias": float(np.mean(y_pred - y_true))}


def bootstrap_mae_diff(y, p_a, p_b, n_boot: int = 2000, seed: int = 42):
    """MAE(a) - MAE(b) on the same test objects with a paired 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    ea, eb = np.abs(y - p_a), np.abs(y - p_b)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = ea[idx].mean(axis=1) - eb[idx].mean(axis=1)
    return ea.mean() - eb.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)
