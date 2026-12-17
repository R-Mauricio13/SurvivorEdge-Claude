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

    # M3: estimated fraction of still-alive entries that have already used the team.
    avail = availability_table(games, picks)
    out["used_frac"] = out.merge(avail, on=["season", "week", "team"], how="left")["used_frac"] \
        .fillna(0.0).to_numpy()
    out["log_avail"] = np.log(np.clip(1.0 - out["used_frac"], 1e-3, None))
    # M3 variant without elimination: cumulative earlier share, as a fraction, capped below 1.
    out["log_avail_noelim"] = np.log(np.clip(1.0 - out["prior_usage"] / 100.0, 1e-3, None))

    # M2: interactions (week-constant features only matter in a softmax through these).
    out["wp_x_season"] = out["win_prob"] * out["season_frac"]
    out["wp_x_usage"] = out["win_prob"] * out["prior_usage"]
    out["usage_x_season"] = out["prior_usage"] * out["season_frac"]
    return out


def availability_table(games: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """used_frac for (season, week, team): share of entries alive at the start of `week` that already used `team`.

    Recursion over earlier weeks of the season, using each week's reported shares (rescaled to 1 over the
    teams Yahoo lists) and results:
      - entries on a team that lost (or tied) are eliminated; entries on a team with no game survive;
      - entries that already used T cannot pick T, so they survive at the rate of the other teams' pickers:
        q_T = (S - s_T * won_T) / (1 - s_T), where S is the overall survival rate;
      - used_T' = (used_T * q_T + s_T * won_T) / S.
    Assumes past usage is independent of which other team an entry picks this week.
    """
    p = picks.assign(team=picks["team"].replace(config.TEAM_CODE_MAP))
    res = pd.concat([
        pd.DataFrame({"season": games.season, "week": games.week, "team": games.home_team,
                      "won": games.home_score > games.away_score}),
        pd.DataFrame({"season": games.season, "week": games.week, "team": games.away_team,
                      "won": games.away_score > games.home_score}),
    ])
    rows, n_capped = [], [0]
    for season, gs in games.groupby("season"):
        teams = sorted(set(gs.home_team) | set(gs.away_team))
        used = pd.Series(0.0, index=teams)
        for week in sorted(gs.week.unique()):
            rows += [(season, week, t, u) for t, u in used.items()]
            wk = p[(p.season == season) & (p.week == week)].set_index("team")["yahoo_pick_pct"]
            if wk.sum() <= 0:
                continue  # no reported shares (e.g. projected weeks): state stops updating
            s = (wk / wk.sum()).reindex(teams).fillna(0.0)
            r = res[(res.season == season) & (res.week == week)].set_index("team")["won"]
            won = r.reindex(teams).astype(float).fillna(1.0)  # no game that week: entries survive
            S = float((s * won).sum())
            if S <= 0:
                continue
            # Yahoo's shares are not always consistent with strict elimination: more entries pick T than
            # the model thinks have T left. Cap usage so pickers of T are drawn only from non-users.
            n_capped[0] += int((used > 1.0 - s + 1e-12).sum())
            used = np.minimum(used, 1.0 - s)
            q = ((S - s * won) / (1.0 - s).where(s < 1, np.nan)).fillna(0.0)
            used = (used * q + s * won) / S
    out = pd.DataFrame(rows, columns=["season", "week", "team", "used_frac"])
    out.attrs["n_capped"] = n_capped[0]
    return out


# Feature groups used in Stage 2 measurement.
GROUPS = {
    "T3_week_rank": ["win_prob_rank", "win_prob_gap"],
    "F1_prior_usage": ["prior_usage"],
    "F2_season_stage": ["season_frac"],
    "F3_game_context": ["is_home", "is_neutral", "is_div_game", "is_thursday", "is_monday"],
    "F4_record_so_far": ["win_pct_prior"],
}

# Candidate groups for Stage 3 re-selection under the softmax fit.
GROUPS_STAGE3 = {
    "INT_win_prob_x_season": ["wp_x_season"],
    "INT_win_prob_x_usage": ["wp_x_usage"],
    "INT_usage_x_season": ["usage_x_season"],
    "T2_add_logit_win_prob": ["logit_win_prob"],
    # win_prob_gap is (week max - win_prob): in a softmax that is -win_prob plus a week constant, so it is
    # redundant with win_prob and only the rank is kept.
    "T3_rank_in_week": ["win_prob_rank"],
    "F3_game_context": ["is_home", "is_neutral", "is_div_game", "is_thursday", "is_monday"],
    "F4_record_so_far": ["win_pct_prior"],
}
