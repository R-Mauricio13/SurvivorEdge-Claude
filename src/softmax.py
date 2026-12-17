"""Within-week softmax share regression.

share_i = 100 * exp(x_i . b) / sum over the week's teams of exp(x_j . b)

Shares are continuous and sum to 100 per week by construction. Two ways to fit b:
- loss="se": minimise squared error on the share scale (the quantity we score).
- loss="ce": minimise cross-entropy between actual and predicted shares (fractional multinomial logit).
The squared-error fit starts from the cross-entropy solution, because its loss is not convex.

There is no intercept: anything that is the same for every team in a week cancels out. Features that are
constant within a week (e.g. season_frac) only matter through interactions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .evaluate import TARGET, WEEK


def _groups(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    g = df.groupby(WEEK, sort=False).ngroup().to_numpy()
    return g, int(g.max()) + 1


def _softmax(z: np.ndarray, g: np.ndarray, n: int) -> np.ndarray:
    zmax = np.full(n, -np.inf)
    np.maximum.at(zmax, g, z)
    e = np.exp(z - zmax[g])
    return e / np.bincount(g, e, n)[g]


class SoftmaxShareModel:
    def __init__(self, features: list[str], loss: str = "se"):
        if loss not in ("se", "ce"):
            raise ValueError("loss must be 'se' or 'ce'")
        self.features = list(features)
        self.loss = loss

    @property
    def name(self) -> str:
        return f"softmax[{self.loss}] ~ " + " + ".join(self.features)

    def _X(self, df):
        return df[self.features].to_numpy(dtype=float) / self.scale_

    def _fit_loss(self, X, y, g, n, kind):
        def f(b):
            s = _softmax(X @ b, g, n)
            if kind == "ce":
                loss = -np.sum(y * np.log(np.clip(s, 1e-300, None)))
                grad_z = s - y * 1.0  # valid because y sums to 1 in every week
            else:
                r = s - y
                loss = np.sum(r ** 2)
                rs = np.bincount(g, r * s, n)[g]
                grad_z = 2 * s * (r - rs)
            return loss / n, (X.T @ grad_z) / n
        return f

    def fit(self, train: pd.DataFrame) -> "SoftmaxShareModel":
        sd = train[self.features].std(ddof=0).to_numpy(dtype=float)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        X = self._X(train)
        y = train[TARGET].to_numpy(dtype=float) / 100.0
        g, n = _groups(train)
        b0 = np.zeros(X.shape[1])
        res = minimize(self._fit_loss(X, y, g, n, "ce"), b0, jac=True, method="L-BFGS-B")
        if self.loss == "se":
            res = minimize(self._fit_loss(X, y, g, n, "se"), res.x, jac=True, method="L-BFGS-B",
                           options={"maxiter": 2000})
        self.converged_ = bool(res.success)
        self.coef_ = res.x
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        g, n = _groups(df)
        return 100.0 * _softmax(self._X(df) @ self.coef_, g, n)

    def params(self) -> dict:
        # Coefficients on the original feature scale.
        return {f"coef_{f}": float(c) for f, c in zip(self.features, self.coef_ / self.scale_)}
