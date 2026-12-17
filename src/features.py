"""Pre-game features. Everything here must be known before the week's games kick off.

History-based features (prior usage, record so far) look only at *earlier* weeks of the same season.
`tests_leakage()` in stage2_features.py checks this by perturbing a week's data and confirming that
week's features don't change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def implied_prob(ml) -> np.ndarray:
    """American moneyline -> implied probability (bookmaker margin still included)."""
    ml = np.asarray(ml, dtype=float)
    a = np.abs(ml)
    return np.where(ml < 0, a, 100.0) / (a + 100.0)


def add_win_prob(df: pd.DataFrame) -> pd.DataFrame:
    """De-vigged win probability: the team's implied probability over the sum of both sides'."""
    out = df.copy()
    p_team = implied_prob(out["team_closing_moneyline"])
    p_opp = implied_prob(out["opponent_closing_moneyline"])
    out["win_prob"] = p_team / (p_team + p_opp)
    return out


def _before_week(rows: pd.DataFrame, hist: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """For each (season, team, week) row, the latest cumulative history value from a week strictly earlier."""
    left = rows[["season", "team", "week"]].reset_index().sort_values("week")
    right = hist.sort_values("week")
    m = pd.merge_asof(left, right[["season", "team", "week"] + cols], on="week",
                      by=["season", "team"], allow_exact_matches=False, direction="backward")
    return m.set_index("index").reindex(rows.index)[cols].fillna(0.0)


def add_features(df: pd.DataFrame, games: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Add every candidate feature. `games` and `picks` are the raw files (history source)."""
    out = add_win_prob(df)
    wk = [out["season"], out["week"]]
    wp = out["win_prob"].clip(1e-4, 1 - 1e-4)

    # T2: log-odds of win probability.
    out["logit_win_prob"] = np.log(wp / (1 - wp))

    # T3: position among this week's options.
    out["win_prob_rank"] = out.groupby(wk)["win_prob"].rank(ascending=False, method="min")
    out["win_prob_gap"] = out.groupby(wk)["win_prob"].transform("max") - out["win_prob"]

    # F1: prior usage = sum of the team's reported shares in earlier weeks this season (raw Yahoo,
    # codes mapped, so weeks dropped from the splits still count as history).
    hist = picks.assign(team=picks["team"].replace(config.TEAM_CODE_MAP))
    hist = hist.sort_values(["season", "team", "week"])
    hist["prior_usage"] = hist.groupby(["season", "team"])["yahoo_pick_pct"].cumsum()
    out["prior_usage"] = _before_week(out, hist, ["prior_usage"])["prior_usage"].to_numpy()

    # F2: stage of season (weeks in the season are known from the schedule before it starts).
    n_weeks = games.groupby("season")["week"].max()
    out["season_frac"] = out["week"] / out["season"].map(n_weeks)

    # F3: game context from the raw schedule.
    g = games.set_index("game_id")
    out["is_home"] = (out["side"] == "home").astype(float)
    out["is_neutral"] = (out["game_id"].map(g["location"]) == "Neutral").astype(float)
    out["is_div_game"] = out["game_id"].map(g["div_game"]).astype(float)
    weekday = out["game_id"].map(g["weekday"])
    out["is_thursday"] = (weekday == "Thursday").astype(float)
    out["is_monday"] = (weekday == "Monday").astype(float)

    # F4: record so far this season (results of earlier weeks only). No games yet -> 0.5.
    res = pd.concat([
        pd.DataFrame({"season": games.season, "week": games.week, "team": games.home_team,
                      "pts": games.home_score, "opp": games.away_score}),
        pd.DataFrame({"season": games.season, "week": games.week, "team": games.away_team,
                      "pts": games.away_score, "opp": games.home_score}),
    ]).dropna(subset=["pts", "opp"]).sort_values(["season", "team", "week"])
    res["w"] = np.where(res.pts > res.opp, 1.0, np.where(res.pts == res.opp, 0.5, 0.0))
    res["cum_w"] = res.groupby(["season", "team"])["w"].cumsum()
    res["cum_g"] = res.groupby(["season", "team"]).cumcount() + 1.0
    rec = _before_week(out, res, ["cum_w", "cum_g"])
    out["win_pct_prior"] = np.where(rec["cum_g"] > 0, rec["cum_w"] / rec["cum_g"].where(rec["cum_g"] > 0, 1), 0.5)
    return out


# Feature groups used in Stage 2 measurement.
GROUPS = {
    "T3_week_rank": ["win_prob_rank", "win_prob_gap"],
    "F1_prior_usage": ["prior_usage"],
    "F2_season_stage": ["season_frac"],
    "F3_game_context": ["is_home", "is_neutral", "is_div_game", "is_thursday", "is_monday"],
    "F4_record_so_far": ["win_pct_prior"],
}
