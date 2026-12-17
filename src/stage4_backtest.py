"""Stage 4b: backtest the recommendation tool on 2024 and 2025 W1-11 against a "safest pick" strategy.

Each strategy plays one entry through the season. Each week it picks among teams it hasn't used:
  - tool:   highest expected pot share (the recommendation tool, predicted shares, pre-week information only)
  - safest: highest win probability
The entry keeps playing after a loss (a counterfactual), so every week counts and both strategies face the
same weeks. Picks are judged afterwards with information the tool never saw:
  - equity_actual_shares: the pick's expected equity when the other entries follow the *actual* Yahoo
    shares, with game outcomes still random. This measures decision quality with the luck of results removed.
  - realised: whether the pick won, and if so N / (1 + (N-1) × actual surviving share), else 0.

Usage (from the repo root):
    python -m src.stage4_backtest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .build_dataset import load_raw
from .evaluate import TARGET
from .recommend import recommend, simulate, week_inputs
from .stage2_cleaning import load_fixed

OUT_DIR = config.RESULTS_DIR / "stage4"
POOLS = [100, 10000]
SIMS = 20000


def results_table(games: pd.DataFrame) -> pd.DataFrame:
    g = games.dropna(subset=["home_score", "away_score"])
    return pd.concat([
        pd.DataFrame({"season": g.season, "week": g.week, "team": g.home_team, "won": g.home_score > g.away_score}),
        pd.DataFrame({"season": g.season, "week": g.week, "team": g.away_team, "won": g.away_score > g.home_score}),
    ]).set_index(["season", "week", "team"])["won"]


def main() -> None:
    games, _ = load_raw()
    won = results_table(games)
    rows = []
    for split in ["test_2024", "test_2025"]:
        df = load_fixed(split)
        season = int(df["season"].iloc[0])
        for pool in POOLS:
            used = {"tool": [], "safest": []}
            for week in sorted(df["week"].unique()):
                wk = week_inputs(df, season, week)
                actual = wk[TARGET].to_numpy()
                eq_actual = simulate(wk, pool, SIMS, seed=week, shares=actual)[0] * pool
                surv = float((actual / 100.0 * wk["team"].map(lambda t: won[(season, week, t)]).to_numpy()).sum())
                table = {s: recommend(df, season, week, pool, used[s], SIMS, seed=week) for s in used}
                picks = {"tool": table["tool"].iloc[0]["team"],
                         "safest": table["safest"].sort_values("win_prob", ascending=False).iloc[0]["team"]}
                for strat, team in picks.items():
                    i = int(np.flatnonzero(wk["team"].to_numpy() == team)[0])
                    w = bool(won[(season, week, team)])
                    rows.append({"season": season, "pool": pool, "week": int(week), "strategy": strat, "pick": team,
                                 "win_prob": float(wk["win_prob"].iloc[i]),
                                 "predicted_share": float(wk["predicted_share"].iloc[i]),
                                 "actual_share": float(actual[i]),
                                 "equity_predicted": float(table[strat].set_index("team").loc[team, "equity"]),
                                 "equity_actual_shares": float(eq_actual[i]),
                                 "won": w, "realised": pool / (1 + (pool - 1) * surv) if w else 0.0})
                    used[strat].append(team)
    bt = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bt.to_csv(OUT_DIR / "backtest_picks.csv", index=False, float_format="%.6f", lineterminator="\n")

    def first_loss(s):
        lost = s.loc[~s["won"], "week"]
        return int(lost.min()) if len(lost) else None

    summ = (bt.groupby(["season", "pool", "strategy"])
              .apply(lambda s: pd.Series({
                  "weeks": len(s), "picks_won": int(s["won"].sum()),
                  "first_loss_week": first_loss(s),
                  "mean_win_prob": s["win_prob"].mean(),
                  "mean_actual_share_of_pick": s["actual_share"].mean(),
                  "mean_equity_actual_shares": s["equity_actual_shares"].mean(),
                  "mean_realised": s["realised"].mean()}), include_groups=False)
              .reset_index())
    # Paired comparison per week: tool minus safest, on equity with actual shares.
    piv = bt.pivot_table(index=["season", "pool", "week"], columns="strategy", values="equity_actual_shares")
    piv["diff"] = piv["tool"] - piv["safest"]
    paired = piv.groupby(["season", "pool"])["diff"].agg(
        mean="mean", se=lambda d: d.std(ddof=1) / np.sqrt(len(d)),
        weeks_different=lambda d: int((d.abs() > 1e-12).sum())).reset_index()
    (OUT_DIR / "backtest_summary.json").write_text(json.dumps(
        {"summary": summ.to_dict("records"), "paired_tool_minus_safest": paired.to_dict("records")},
        indent=2, default=str) + "\n")

    L = ["# Stage 4b: recommendation tool backtest (2024, 2025 W1-11)", "",
         "Generated by `python -m src.stage4_backtest`. Each strategy plays one entry through the season and keeps "
         "playing after a loss. `equity_actual_shares` = the pick's expected equity (1.0 = an even share of the pot) "
         "if the other entries follow the actual Yahoo shares, with game outcomes still random. This measures decision "
         "quality without the luck of results. `realised` = N / (1 + (N−1) × actual surviving share) if the pick won, else 0.", "",
         "## Summary", "", summ.to_markdown(index=False, floatfmt=".3f"), "",
         "## Tool minus safest, per week (equity with actual shares)", "",
         paired.to_markdown(index=False, floatfmt=".4f"), "",
         "## Picks", "", bt.to_markdown(index=False, floatfmt=".3f")]
    (config.RESULTS_DIR / "stage4_backtest.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(summ.to_string())
    print(paired.to_string())


if __name__ == "__main__":
    main()
