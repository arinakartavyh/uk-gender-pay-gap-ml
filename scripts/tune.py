"""Hyperparameter search for the PyTorch MLP and CatBoost.

5-fold group cross-validation on the training part of the main split (seed 42) only;
the test part is never used here. Output: results/tuning.csv.
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpg.data import FULL_FEATURES, ROOT, TARGET, build_dataset  # noqa: E402
from gpg.evaluation import group_split  # noqa: E402
from gpg.models import make_model  # noqa: E402

GRIDS = {
    "catboost": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.05], "l2_leaf_reg": [3, 10]},
    "mlp_torch": {"hidden": [(128, 64), (256, 128), (256, 128, 64)], "dropout": [0.0, 0.1, 0.2],
                  "huber_delta": [0.3, 1.0]},
}


def cv_mae(name, params, X, y, groups):
    scores = []
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
        model = make_model(name, FULL_FEATURES, params=params).fit(X.iloc[tr], y.iloc[tr])
        scores.append(np.mean(np.abs(model.predict(X.iloc[va]) - y.iloc[va])))
    return np.mean(scores), np.std(scores)


def main():
    data = build_dataset()
    tr, _ = group_split(data, 42)
    train = data.iloc[tr]
    X, y, g = train[FULL_FEATURES], train[TARGET], train["dup_group"]
    rows = []
    for name, grid in GRIDS.items():
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid.keys(), values))
            t0 = time.time()
            mean, std = cv_mae(name, params, X, y, g)
            rows.append({"model": name, "params": str(params), "cv_mae": round(mean, 4), "cv_std": round(std, 4)})
            print(f"{name} {params} MAE={mean:.3f}±{std:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows).sort_values(["model", "cv_mae"])
    out.to_csv(ROOT / "results" / "tuning.csv", index=False)
    print(out.groupby("model").head(3).to_string(index=False))


if __name__ == "__main__":
    main()
