"""A small PyTorch MLP regressor with a scikit-learn interface.

Differences from sklearn.neural_network.MLPRegressor used in the coursework:
- the loss is Huber (smooth L1), so training targets the absolute error that we report (MAE)
  and is less sensitive to the long tails of the gap distribution;
- dropout and weight decay (AdamW) for regularisation;
- early stopping on validation MAE with restoring the best epoch;
- the target is standardised inside the model, predictions are transformed back.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, hidden=(128, 64), dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=128,
                 max_epochs=300, patience=25, huber_delta=1.0, validation_fraction=0.1, random_state=0):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.huber_delta = huber_delta
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _build(self, n_in: int) -> nn.Module:
        layers, prev = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() + 1e-8)
        yz = (y - self.y_mean_) / self.y_std_

        idx = rng.permutation(len(X))
        n_val = max(1, int(len(X) * self.validation_fraction))
        val, tr = idx[:n_val], idx[n_val:]
        Xtr, ytr = torch.from_numpy(X[tr]), torch.from_numpy(yz[tr])
        Xval, yval = torch.from_numpy(X[val]), y[val]

        self.model_ = self._build(X.shape[1])
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.HuberLoss(delta=self.huber_delta)

        best_mae, best_state, bad = np.inf, None, 0
        self.history_ = []
        gen = torch.Generator().manual_seed(self.random_state)
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(len(Xtr), generator=gen)
            for start in range(0, len(Xtr), self.batch_size):
                b = perm[start:start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(Xtr[b]).squeeze(1), ytr[b])
                loss.backward()
                opt.step()
            val_mae = float(np.mean(np.abs(self._predict_tensor(Xval) - yval)))
            self.history_.append(val_mae)
            if val_mae < best_mae - 1e-4:
                best_mae, best_state, bad = val_mae, copy.deepcopy(self.model_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_)) + 1
        self.n_epochs_ = len(self.history_)
        return self

    def _predict_tensor(self, X: torch.Tensor) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            z = self.model_(X).squeeze(1).numpy()
        return z * self.y_std_ + self.y_mean_

    def predict(self, X):
        return self._predict_tensor(torch.from_numpy(np.asarray(X, dtype=np.float32)))
