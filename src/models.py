"""Models. Each exposes fit(train_df) and predict(df) -> weekly shares that sum to 100."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .evaluate import TARGET, to_weekly_shares
from .features import add_win_prob


class BaselineOLS:
    """normalized_pick_pct ~ win_prob, ordinary least squares.

    Raw predictions are clipped at 0 and rescaled to 100 per week (to_weekly_shares).
    """

    name = "baseline_ols_win_prob"
    features = ["win_prob"]

    def fit(self, train: pd.DataFrame) -> "BaselineOLS":
        X = add_win_prob(train)[self.features]
        self.model_ = LinearRegression().fit(X, train[TARGET])
        return self

    def predict(self, df: pd.DataFrame):
        X = add_win_prob(df)[self.features]
        return to_weekly_shares(df, self.model_.predict(X))

    def params(self) -> dict:
        return {"intercept": float(self.model_.intercept_),
                **{f"coef_{f}": float(c) for f, c in zip(self.features, self.model_.coef_)}}


class LinearShareModel:
    """OLS on a chosen feature list, optionally with a log-transformed target.

    Expects `df` to already carry the feature columns (features.add_features).
    log_c=None: fit share directly. log_c=c: fit log(share + c), predict exp(.) - c.
    Either way predictions are clipped at 0 and rescaled to 100 per week.
    With features=["win_prob"] and log_c=None this is exactly BaselineOLS.
    """

    def __init__(self, features: list[str], log_c: float | None = None):
        self.features = list(features)
        self.log_c = log_c

    @property
    def name(self) -> str:
        t = f"log(share+{self.log_c})" if self.log_c is not None else "share"
        return f"ols {t} ~ " + " + ".join(self.features)

    def fit(self, train: pd.DataFrame) -> "LinearShareModel":
        y = train[TARGET]
        if self.log_c is not None:
            y = np.log(y + self.log_c)
        self.model_ = LinearRegression().fit(train[self.features], y)
        return self

    def predict(self, df: pd.DataFrame):
        raw = self.model_.predict(df[self.features])
        if self.log_c is not None:
            raw = np.exp(raw) - self.log_c
        return to_weekly_shares(df, raw)

    def params(self) -> dict:
        return {"intercept": float(self.model_.intercept_),
                **{f"coef_{f}": float(c) for f, c in zip(self.features, self.model_.coef_)}}
