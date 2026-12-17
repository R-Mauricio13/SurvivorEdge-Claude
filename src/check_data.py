"""Stage 1 data check: verify the cleaned splits match the spec and flag anything odd.

Usage (from the repo root, after `python -m src.build_dataset`):
    python -m src.check_data

Hard checks raise on failure. Diagnostics are written to results/stage1_data_check.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .build_dataset import sha256


def implied_prob(ml: pd.Series) -> pd.Series:
    """American moneyline -> implied probability (vig included)."""
    ml = ml.astype(float)
    return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))


def load_splits() -> dict[str, pd.DataFrame]:
    return {n: pd.read_csv(config.PROCESSED_DIR / f"{n}.csv") for n in config.SPLITS}


def run_checks(splits, games, log) -> list[str]:
    passed = []

    def ok(cond, msg):
        if not cond:
            raise AssertionError(f"FAILED: {msg}")
        passed.append(msg)

    df = pd.concat(splits.values(), ignore_index=True)

    for name, part in splits.items():
        ok(list(part.columns) == config.OUTPUT_COLUMNS, f"{name}: columns match spec exactly, in order")
        ok(not part.isna().any().any(), f"{name}: no missing values")
        ok(sha256(config.PROCESSED_DIR / f"{name}.csv") == log["splits"][name]["sha256"],
           f"{name}: file hash matches build log")

    # Split boundaries.
    for name, (seasons, max_week) in config.SPLITS.items():
        part = splits[name]
        ok(set(part["season"]) <= set(seasons), f"{name}: only seasons {min(seasons)}-{max(seasons)}")
        if max_week:
            ok(part["week"].max() <= max_week, f"{name}: no week beyond {max_week}")
    keys = [set(zip(p.season, p.week)) for p in splits.values()]
    ok(all(not (a & b) for i, a in enumerate(keys) for b in keys[i + 1:]), "splits share no season-week")

    # Row structure.
    ok(not df.duplicated(["season", "week", "team"]).any(), "one row per team per week")
    per_game = df.groupby("game_id")
    ok((per_game.size() == 2).all(), "every game_id has exactly two rows")
    ok((per_game["side"].apply(lambda s: sorted(s) == ["away", "home"])).all(), "each game has one home and one away row")
    mirror = df.merge(df, left_on=["game_id", "team"], right_on=["game_id", "opponent"], suffixes=("", "_o"))
    ok(len(mirror) == len(df), "every row has its opponent's mirror row")
    ok((mirror["team_o"] == mirror["opponent"]).all(), "team/opponent codes mirror")
    ok((mirror["team_closing_moneyline"] == mirror["opponent_closing_moneyline_o"]).all(), "moneylines mirror across the pair")
    ok(set(df["side"]) == {"home", "away"}, "side is home/away only")

    # Target.
    ok((df["yahoo_pick_pct"] >= 0).all() and (df["normalized_pick_pct"] >= 0).all(), "no negative shares")
    wk = df.groupby(["season", "week"])
    ok(np.allclose(wk["normalized_pick_pct"].sum(), 100.0, atol=1e-6), "every week sums to 100")
    ratio = (df["normalized_pick_pct"] / df["yahoo_pick_pct"]).where(df["yahoo_pick_pct"] > 0)
    ok((ratio.groupby([df.season, df.week]).agg(lambda r: r.max() - r.min()).fillna(0) < 1e-9).all(),
       "rescaling is a single factor per week (ranks and ratios unchanged)")

    # Agreement with raw nflverse.
    raw = games.set_index("game_id")
    ok(df["game_id"].isin(raw.index).all(), "every game_id exists in raw nflverse")
    r = raw.loc[df["game_id"]]
    home_team = np.where(df["side"] == "home", df["team"], df["opponent"])
    ok((r["home_team"].to_numpy() == home_team).all(), "side matches raw home/away labels")
    ok((r["season"].to_numpy() == df["season"]).all() and (r["week"].to_numpy() == df["week"]).all(),
       "season/week match the raw game")
    team_ml = np.where(df["side"] == "home", r["home_moneyline"], r["away_moneyline"])
    ok((team_ml == df["team_closing_moneyline"]).all(), "team moneyline matches raw")
    ok((df["normalized_pick_pct"] >= 0).all(), "target is continuous and non-negative")
    neutral_raw = set(games.loc[games["location"] == "Neutral", "game_id"])
    neutral_kept = neutral_raw & set(df["game_id"])
    ok(len(neutral_raw) == 60, "raw file has 60 neutral-site games")
    passed.append(f"neutral-site games kept with nominal home/away labels: {len(neutral_kept)} of 60")

    # Coverage: every game in a kept week is present.
    kept_weeks = set(zip(df.season, df.week))
    games_in_kept = games[[(s, w) in kept_weeks for s, w in zip(games.season, games.week)]]
    ok(set(games_in_kept["game_id"]) == set(df["game_id"]), "kept weeks contain every game played that week")
    return passed


def diagnostics(splits) -> list[str]:
    df = pd.concat([p.assign(split=n) for n, p in splits.items()], ignore_index=True)
    p_t = implied_prob(df["team_closing_moneyline"])
    p_o = implied_prob(df["opponent_closing_moneyline"])
    df["overround"] = p_t + p_o
    df["win_prob"] = p_t / df["overround"]
    lines = []

    def table(d: pd.DataFrame) -> str:
        return d.to_markdown(index=False, floatfmt=".3f") if len(d) else "_none_"

    lines += ["## Teams per week", "",
              table(df.groupby(["split", "season", "week"]).size().rename("teams")
                    .reset_index().groupby("split")["teams"].describe().reset_index()), ""]

    lines += ["## Target distribution (normalized_pick_pct)", "",
              table(df.groupby("split")["normalized_pick_pct"]
                    .describe(percentiles=[.5, .9, .99]).reset_index()), "",
              "Share of rows with a reported 0.0%: "
              + ", ".join(f"{n} {(p.yahoo_pick_pct == 0).mean():.1%}" for n, p in splits.items()), ""]

    top = df.loc[df.groupby(["season", "week"])["normalized_pick_pct"].idxmax()]
    lines += ["## Most-picked team per week", "",
              table(top.groupby("split")["normalized_pick_pct"].describe().reset_index()), ""]

    # Was the most-picked team one of the top 3 favourites that week?
    df["fav_rank"] = df.groupby(["season", "week"])["win_prob"].rank(ascending=False, method="min")
    top = df.loc[df.groupby(["season", "week"])["normalized_pick_pct"].idxmax()]
    off = top[top["fav_rank"] > 3]
    lines += [f"## Weeks where the most-picked team was not a top-3 favourite ({len(off)} of {len(top)})", "",
              table(off[["season", "week", "team", "opponent", "normalized_pick_pct", "win_prob", "fav_rank"]]
                    .sort_values(["season", "week"])), ""]

    dog = df[(df["normalized_pick_pct"] >= 5) & (df["win_prob"] < 0.5)]
    lines += [f"## Underdogs (win prob < 50%) with at least 5% of picks ({len(dog)})", "",
              table(dog[["season", "week", "team", "opponent", "team_closing_moneyline",
                         "opponent_closing_moneyline", "normalized_pick_pct"]]), ""]

    lines += ["## Bookmaker overround (sum of both implied probabilities)", "",
              table(df["overround"].describe().to_frame().T), ""]
    odd = df[(df["overround"] < 1.0) | (df["overround"] > 1.10)].drop_duplicates("game_id")
    lines += [f"Games with overround < 1.00 or > 1.10: {len(odd)}", "",
              table(odd[["game_id", "team_closing_moneyline", "opponent_closing_moneyline", "overround"]]), ""]
    ext = df[df["team_closing_moneyline"].abs() >= 1500].drop_duplicates("game_id")
    lines += [f"Games with a moneyline of ±1500 or longer: {len(ext)}", "",
              table(ext[["game_id", "team", "team_closing_moneyline", "opponent_closing_moneyline"]]), ""]

    pk = df[(df["team_closing_moneyline"] < 0) & (df["opponent_closing_moneyline"] < 0)].drop_duplicates("game_id")
    lines += [f"Games with both moneylines negative (near pick'em): {len(pk)}", ""]
    return lines


def main() -> None:
    splits = load_splits()
    games = pd.read_csv(config.RAW_GAMES)
    log = json.loads((config.RESULTS_DIR / "stage1_build_log.json").read_text())
    passed = run_checks(splits, games, log)

    md = ["# Stage 1 data check", "",
          "Generated by `python -m src.check_data`. Do not edit by hand.", "",
          "## Build steps", "", "| step | rows before | rows after | weeks dropped |", "|---|---|---|---|"]
    for e in log["events"]:
        wd = ", ".join(f"{s}-W{w}" for s, w in e.get("weeks_dropped", [])) or "-"
        md.append(f"| {e['step']} | {e['rows_before']} | {e['rows_after']} | {wd} |")
    reasons = next((e.get("reasons") for e in log["events"] if "reasons" in e), {})
    md += ["", "Reasons for incomplete weeks: " + ("; ".join(f"{k}: {v}" for k, v in reasons.items()) or "none"), ""]
    md += ["Yahoo rows with no game that week (dropped before weekly checks, rule B):", "",
           pd.DataFrame(log["yahoo_rows_without_game"]).query("yahoo_pick_pct > 0").to_markdown(index=False)
           + "\n\n(all other such rows are 0.0% bye-week entries, "
           + f"{len(log['yahoo_rows_without_game'])} in total)", ""]
    md += ["## Splits", "", "| split | rows | weeks | sha256 |", "|---|---|---|---|"]
    md += [f"| {n} | {s['rows']} | {s['weeks']} | `{s['sha256'][:16]}…` |" for n, s in log["splits"].items()]
    md += ["", f"## Hard checks ({len(passed)} passed)", ""] + [f"- [x] {p}" for p in passed] + [""]
    md += diagnostics(splits)

    out = config.RESULTS_DIR / "stage1_data_check.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(passed)} checks passed; report -> {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
