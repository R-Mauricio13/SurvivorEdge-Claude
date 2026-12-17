"""Fixed evaluation rules, shared by every stage.

- Predictions are continuous pick shares (percent). `to_weekly_shares` clips them at 0 and rescales so
  each week sums to 100. Every model goes through it before scoring.
- Primary metric: RMSE in percentage points over all team-week rows.
- Also: RMSE on the three most-picked teams each week (by *actual* share), and MAE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEK = ["season", "week"]
TARGET = "normalized_pick_pct"


def to_weekly_shares(df: pd.DataFrame, raw_pred) -> np.ndarray:
    """Clip predictions at 0 and rescale each week to sum to 100 (equal split if a week is all zero)."""
    p = pd.Series(np.clip(np.asarray(raw_pred, dtype=float), 0.0, None), index=df.index)
    keys = [df[k] for k in WEEK]
    total = p.groupby(keys).transform("sum")
    n = p.groupby(keys).transform("size")
    return np.where(total > 0, p * 100.0 / total.where(total > 0, 1.0), 100.0 / n)


def top3_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows that are among the three highest actual shares in their week (ties broken by team code)."""
    order = df.sort_values(WEEK + [TARGET, "team"], ascending=[True, True, False, True])
    rank = order.groupby(WEEK).cumcount()
    return (rank < 3).reindex(df.index).to_numpy()


def rmse_diff_ci(df: pd.DataFrame, pred_new, pred_base, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval for RMSE(new) - RMSE(base) from a paired bootstrap that resamples whole weeks.

    Rows within a week are dependent (shares sum to 100), so weeks are the resampling unit.
    An interval that contains 0 means the difference is within week-to-week noise on these rows.
    """
    y = df[TARGET].to_numpy()
    se_new = (np.asarray(pred_new) - y) ** 2
    se_base = (np.asarray(pred_base) - y) ** 2
    week_id = df.groupby(WEEK).ngroup().to_numpy()
    n_weeks = week_id.max() + 1
    sums_new = np.bincount(week_id, se_new, n_weeks)
    sums_base = np.bincount(week_id, se_base, n_weeks)
    counts = np.bincount(week_id, minlength=n_weeks)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_weeks, size=(n_boot, n_weeks))
    n = counts[idx].sum(axis=1)
    diffs = np.sqrt(sums_new[idx].sum(axis=1) / n) - np.sqrt(sums_base[idx].sum(axis=1) / n)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def score(df: pd.DataFrame, pred) -> dict:
    pred = np.asarray(pred, dtype=float)
    week_sums = pd.Series(pred, index=df.index).groupby([df[k] for k in WEEK]).sum()
    if not np.allclose(week_sums, 100.0, atol=1e-6):
        raise ValueError("predictions must sum to 100 in every week; pass them through to_weekly_shares")
    err = pred - df[TARGET].to_numpy()
    top = top3_mask(df)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "rmse_top3": float(np.sqrt(np.mean(err[top] ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "n_rows": int(len(df)),
        "n_weeks": int(df.groupby(WEEK).ngroups),
    }
