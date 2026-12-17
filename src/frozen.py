"""The frozen Stage 3 model: freeze it once, then predict any season file with it.

Model: within-week softmax fitted by squared error on win_prob + prior_usage + win_prob_rank, trained on
the 2010-2022 training split only. No refit on 2023; no further tuning.

Its three features need only the split-file columns, so a new season file (e.g. 2026 Weeks 1-9) can be
scored from that file alone:
  - win_prob: de-vigged from the two closing moneylines
  - win_prob_rank: rank of win_prob among the week's teams
  - prior_usage: sum of the team's yahoo_pick_pct in earlier weeks of the same season *in the file*
    (identical to the raw-history version on the tune and both test files; checked in stage4_test.py)

Usage:
    python -m src.frozen freeze                 # fit on train.csv, write results/stage4/frozen_model.json
    python -m src.frozen predict <file.csv>     # write <file>_predictions.csv next to results/stage4/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .build_dataset import load_raw, sha256
from .features import _before_week, add_features, add_win_prob
from .softmax import SoftmaxShareModel

FEATURES = ["win_prob", "prior_usage", "win_prob_rank"]
LOSS = "se"
FROZEN_PATH = config.RESULTS_DIR / "stage4" / "frozen_model.json"
REQUIRED = ["season", "week", "game_id", "team", "opponent", "side",
            "team_closing_moneyline", "opponent_closing_moneyline", "yahoo_pick_pct"]


def frozen_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the three features using only the given file (its earlier weeks are the history)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    out = add_win_prob(df)
    out["win_prob_rank"] = out.groupby(["season", "week"])["win_prob"].rank(ascending=False, method="min")
    hist = df[["season", "team", "week", "yahoo_pick_pct"]].sort_values(["season", "team", "week"]).copy()
    hist["prior_usage"] = hist.groupby(["season", "team"])["yahoo_pick_pct"].cumsum()
    out["prior_usage"] = _before_week(out, hist, ["prior_usage"])["prior_usage"].to_numpy()
    return out


def freeze() -> dict:
    train_path = config.PROCESSED_DIR / "train.csv"
    # Training features use the raw Yahoo history (as in Stage 3), so weeks dropped from the training split
    # still count towards prior usage. This makes the frozen model exactly the Stage 3 selection.
    games, picks = load_raw()
    train = add_features(pd.read_csv(train_path), games, picks)
    m = SoftmaxShareModel(FEATURES, LOSS).fit(train)
    spec = {"model": m.name, "features": FEATURES, "loss": LOSS,
            "coef_standardized": m.coef_.tolist(), "scale": m.scale_.tolist(),
            "coef_original_scale": m.params(), "converged": m.converged_,
            "trained_on": "data/processed/train.csv", "train_sha256": sha256(train_path)}
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_PATH.write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def load() -> SoftmaxShareModel:
    spec = json.loads(FROZEN_PATH.read_text())
    m = SoftmaxShareModel(spec["features"], spec["loss"])
    m.coef_ = np.array(spec["coef_standardized"])
    m.scale_ = np.array(spec["scale"])
    return m


def predict(df: pd.DataFrame) -> np.ndarray:
    """Predicted pick share (percent) for every row; sums to 100 within each week."""
    return load().predict(frozen_features(df))


def main(argv: list[str]) -> None:
    if argv[:1] == ["freeze"]:
        spec = freeze()
        print(f"frozen -> {FROZEN_PATH.relative_to(config.ROOT)}: {spec['coef_original_scale']}")
    elif argv[:1] == ["predict"] and len(argv) == 2:
        path = Path(argv[1])
        df = pd.read_csv(path)
        out = config.RESULTS_DIR / "stage4" / f"{path.stem}_predictions.csv"
        df.assign(predicted_pick_pct=predict(df)).to_csv(out, index=False, float_format="%.6f",
                                                          lineterminator="\n")
        print(f"predictions -> {out}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
