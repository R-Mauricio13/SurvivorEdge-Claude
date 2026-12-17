"""One-week survivor pick recommendation, built on the frozen pick-share model.

For each team you still have, the tool estimates your expected share of the pot after this week:

    pot_share(T) = E[ 1{T wins} / (1 + number of other entries that survive) ]

The other (pool_size - 1) entries pick teams at random according to the model's predicted shares, and every
game's winner is drawn from its de-vigged win probability (Monte Carlo, the same draws for every candidate).
Outcomes are linked within a game: if your team wins, its opponent's pickers are eliminated.
`equity` = pot_share × pool_size, so 1.0 is an even share of the pot; above 1 beats the field on average.

Assumptions (stated in the output):
  - one week only: no value is placed on saving a team for later;
  - other entries pick independently, following the predicted shares;
  - if every entry loses, you get nothing (no roll-over rule);
  - ties count as losses.

Usage:
    python -m src.recommend --season 2025 --week 5 --pool-size 100 --used KC,BUF
    python -m src.recommend --file my_2026.csv --season 2026 --week 3 --pool-size 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, frozen

ASSUMPTIONS = ("one-week horizon (no future value); other entries pick independently by predicted share; "
               "no roll-over if everyone loses; ties count as losses")


def season_file(season: int) -> Path:
    for name, (seasons, _) in config.SPLITS.items():
        if season in list(seasons):
            return config.PROCESSED_DIR / f"{name}.csv"
    raise ValueError(f"no split file for season {season}; pass --file")


def week_inputs(season_df: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """The week's rows with win probability and predicted share (history from earlier weeks of the file)."""
    df = season_df[season_df["season"] == season].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"season {season} not in file")
    df = df.assign(predicted_share=frozen.predict(df))
    df = frozen.frozen_features(df).assign(predicted_share=df["predicted_share"])
    wk = df[df["week"] == week].reset_index(drop=True)
    if wk.empty:
        raise ValueError(f"{season} week {week} not in file")
    return wk


def simulate(wk: pd.DataFrame, pool_size: int, n_sims: int = 20000, seed: int = 0,
             shares: np.ndarray | None = None, return_draws: bool = False):
    """Monte Carlo pot share for every team in the week. Returns (mean, standard error) per row,
    plus the (sims × teams) draws if return_draws."""
    if pool_size < 1:
        raise ValueError("pool_size must be at least 1")
    rng = np.random.default_rng(seed)
    s = (wk["predicted_share"].to_numpy() if shares is None else np.asarray(shares)) / 100.0
    s = s / s.sum()
    games = wk["game_id"].to_numpy()
    uniq, gidx = np.unique(games, return_inverse=True)
    home = (wk["side"] == "home").to_numpy()
    p_home = np.zeros(len(uniq))
    p_home[gidx[home]] = wk.loc[home, "win_prob"].to_numpy()
    home_wins = rng.random((n_sims, len(uniq))) < p_home            # (sims, games)
    won = np.where(home, home_wins[:, gidx], ~home_wins[:, gidx])    # (sims, teams)
    picks = rng.multinomial(pool_size - 1, s, size=n_sims)            # other entries per team
    others_alive = (picks * won).sum(axis=1)                          # (sims,)
    value = won / (1.0 + others_alive[:, None])
    mean, se = value.mean(axis=0), value.std(axis=0, ddof=1) / np.sqrt(n_sims)
    return (mean, se, value) if return_draws else (mean, se)


def large_pool(wk: pd.DataFrame, pool_size: int, n_sims: int = 20000, seed: int = 0) -> np.ndarray:
    """Large-pool limit: other entries split exactly by predicted share; only game outcomes are random.

    Used as a cross-check: it should match `simulate` closely for big pools. The simpler formula
    p / (1 + (N-1) * E[surviving share]) is *not* a valid check: survivors vary with game outcomes, and
    E[1/X] > 1/E[X], so that formula understates every team's value (by 3-7% in 2025 W5).
    """
    rng = np.random.default_rng(seed)
    s = wk["predicted_share"].to_numpy() / 100.0
    s = s / s.sum()
    uniq, gidx = np.unique(wk["game_id"].to_numpy(), return_inverse=True)
    home = (wk["side"] == "home").to_numpy()
    p_home = np.zeros(len(uniq))
    p_home[gidx[home]] = wk.loc[home, "win_prob"].to_numpy()
    home_wins = rng.random((n_sims, len(uniq))) < p_home
    won = np.where(home, home_wins[:, gidx], ~home_wins[:, gidx])
    others_alive = (pool_size - 1) * (won * s).sum(axis=1)
    return (won / (1.0 + others_alive[:, None])).mean(axis=0)


def recommend(season_df: pd.DataFrame, season: int, week: int, pool_size: int, used=(),
              n_sims: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Ranked table of the teams you can still pick; the first row is the recommendation."""
    wk = week_inputs(season_df, season, week)
    used = {u.strip().upper() for u in used if u.strip()}
    unknown = used - set(season_df["team"])
    if unknown:
        raise ValueError(f"unknown team codes: {sorted(unknown)}")
    mean, se, draws = simulate(wk, pool_size, n_sims, seed, return_draws=True)
    out = pd.DataFrame({
        "team": wk["team"], "opponent": wk["opponent"], "side": wk["side"],
        "win_prob": wk["win_prob"], "predicted_share": wk["predicted_share"],
        "pot_share": mean, "pot_share_se": se, "equity": mean * pool_size,
        "equity_large_pool": large_pool(wk, pool_size, n_sims, seed + 1) * pool_size,
    })
    out = out[~out["team"].isin(used)]
    if out.empty:
        raise ValueError("every team playing this week has already been used")
    out["safety_rank"] = out["win_prob"].rank(ascending=False, method="min").astype(int)
    order = out.sort_values("pot_share", ascending=False).index
    # Is the top pick clearly ahead of the runner-up? Same draws for both, so use the paired difference.
    if len(order) > 1:
        d = draws[:, order[0]] - draws[:, order[1]]
        diff, diff_se = d.mean() * pool_size, d.std(ddof=1) / np.sqrt(n_sims) * pool_size
    else:
        diff, diff_se = np.nan, np.nan
    out = out.loc[order].reset_index(drop=True)
    out.index = out.index + 1
    out.attrs.update({"lead_over_second": float(diff), "lead_se": float(diff_se)})
    out.attrs.update({**out.attrs, "season": season, "week": week, "pool_size": pool_size, "used": sorted(used),
                      "n_sims": n_sims, "assumptions": ASSUMPTIONS})
    return out


def format_table(t: pd.DataFrame, top: int = 10) -> str:
    a = t.attrs
    best = t.iloc[0]
    lines = [f"{a['season']} week {a['week']}, pool of {a['pool_size']} entries, used: {', '.join(a['used']) or 'none'}",
             f"Recommended pick: {best.team} vs {best.opponent} (win {best.win_prob:.0%}, predicted share "
             f"{best.predicted_share:.1f}%, equity {best.equity:.3f}x an even share)"]
    if len(t) > 1:
        lead, se = a["lead_over_second"], a["lead_se"]
        verdict = ("clearly ahead" if lead > 2 * se else
                   "effectively tied with the next pick: choose on other grounds (e.g. keep the stronger team for later)")
        lines.append(f"Lead over {t.iloc[1].team}: {lead:+.3f} equity (± {2 * se:.3f}): {verdict}.")
    lines.append("")
    show = t.head(top).assign(win_prob=lambda d: (d.win_prob * 100).round(1),
                              predicted_share=lambda d: d.predicted_share.round(1),
                              equity=lambda d: d.equity.round(3),
                              equity_large_pool=lambda d: d.equity_large_pool.round(3),
                              pot_share_se=lambda d: (d.pot_share_se * a["pool_size"]).round(3))
    show = show.rename(columns={"win_prob": "win %", "predicted_share": "picked %",
                                "pot_share_se": "equity_se"}).drop(columns="pot_share")
    lines.append(show.to_string())
    lines += ["", f"Assumptions: {a['assumptions']}. {a['n_sims']} simulations."]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="One-week survivor pick recommendation")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--pool-size", type=int, required=True, help="entries still alive, including yours")
    ap.add_argument("--used", default="", help="comma-separated team codes you have already used")
    ap.add_argument("--file", help="split-format CSV for the season (default: the matching split file)")
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.file or season_file(a.season))
    t = recommend(df, a.season, a.week, a.pool_size, a.used.split(","), a.sims, a.seed)
    sys.stdout.reconfigure(encoding="utf-8")
    print(format_table(t, a.top))


if __name__ == "__main__":
    main()
