"""Build the cleaned team-week dataset and its splits from the two raw files.

Usage (from the repo root):
    python -m src.build_dataset

Every cleaning step can be switched off through `CleaningSteps`, so Stage 2 can
train the baseline with a step undone and measure what that step does.
Interpretation decisions are documented in DATA_NOTES.md.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import pandas as pd

from . import config


@dataclass(frozen=True)
class CleaningSteps:
    reconcile_team_codes: bool = True   # map Yahoo WSH/LAR to nflverse WAS/LA
    drop_projected_weeks: bool = True   # remove 2025 Weeks 12-18
    drop_no_game_rows: bool = True      # rule B: drop bye/postponed/cancelled rows *before* weekly checks
    require_complete_weeks: bool = True # drop a week if any playing team lacks a share or either moneyline
    sum_band_filter: bool = True        # rule A: drop weeks whose total is outside [98, 102]
    rescale_to_100: bool = True         # rescale each kept week to sum to 100


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(config.RAW_GAMES), pd.read_csv(config.RAW_PICKS)


def games_to_team_rows(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, with the team's and opponent's closing moneylines."""
    g = games[games["game_type"] == "REG"]
    home = pd.DataFrame({
        "season": g["season"], "week": g["week"], "game_id": g["game_id"],
        "team": g["home_team"], "opponent": g["away_team"], "side": "home",
        "team_closing_moneyline": g["home_moneyline"],
        "opponent_closing_moneyline": g["away_moneyline"],
    })
    away = pd.DataFrame({
        "season": g["season"], "week": g["week"], "game_id": g["game_id"],
        "team": g["away_team"], "opponent": g["home_team"], "side": "away",
        "team_closing_moneyline": g["away_moneyline"],
        "opponent_closing_moneyline": g["home_moneyline"],
    })
    return pd.concat([home, away], ignore_index=True)


def _weeks(df: pd.DataFrame) -> set[tuple[int, int]]:
    return set(map(tuple, df[["season", "week"]].drop_duplicates().to_numpy().tolist()))


def build_clean(games: pd.DataFrame, picks: pd.DataFrame,
                steps: CleaningSteps = CleaningSteps()) -> tuple[pd.DataFrame, dict]:
    """Return (cleaned team-week rows, log of what each step did)."""
    log: dict = {"steps": asdict(steps), "events": []}

    def record(step, before, after, dropped_weeks=None, **extra):
        entry = {"step": step, "rows_before": int(before), "rows_after": int(after)}
        if dropped_weeks is not None:
            entry["weeks_dropped"] = sorted([list(map(int, w)) for w in dropped_weeks])
        entry.update(extra)
        log["events"].append(entry)

    team_rows = games_to_team_rows(games)
    picks = picks.copy()

    # 1. Team-code reconciliation.
    if steps.reconcile_team_codes:
        n_mapped = int(picks["team"].isin(config.TEAM_CODE_MAP).sum())
        picks["team"] = picks["team"].replace(config.TEAM_CODE_MAP)
        record("reconcile_team_codes", len(picks), len(picks),
               mapping=config.TEAM_CODE_MAP, rows_recoded=n_mapped)
    if picks.duplicated(["season", "week", "team"]).any():
        raise ValueError("Duplicate Yahoo season/week/team rows after code mapping")

    # 2. Projected weeks.
    if steps.drop_projected_weeks:
        is_proj = pd.Series(False, index=picks.index)
        is_proj_g = pd.Series(False, index=team_rows.index)
        for season, weeks in config.PROJECTED_WEEKS.items():
            is_proj |= (picks["season"] == season) & picks["week"].isin(weeks)
            is_proj_g |= (team_rows["season"] == season) & team_rows["week"].isin(weeks)
        dropped = _weeks(team_rows[is_proj_g])
        before = len(team_rows)
        picks, team_rows = picks[~is_proj], team_rows[~is_proj_g]
        record("drop_projected_weeks", before, len(team_rows), dropped,
               yahoo_rows_removed=int(is_proj.sum()))

    # 3. Join. Outer join so rows on either side without a partner are visible.
    merged = team_rows.merge(picks, on=["season", "week", "team"], how="outer", indicator=True)
    no_game = merged[merged["_merge"] == "right_only"]
    log["yahoo_rows_without_game"] = no_game[["season", "week", "team", "yahoo_pick_pct"]] \
        .sort_values(["season", "week", "team"]).to_dict("records")

    # Shares belonging to teams with no game that week (byes, postponements, cancellations).
    no_game_share = no_game.groupby(["season", "week"])["yahoo_pick_pct"].sum()
    playing = merged[merged["_merge"] != "right_only"].drop(columns="_merge")
    record("drop_no_game_rows" if steps.drop_no_game_rows else "keep_no_game_share_in_total",
           len(merged), len(playing),
           yahoo_rows_without_game=int(len(no_game)),
           nonzero_share_rows=int((no_game["yahoo_pick_pct"] > 0).sum()))

    # 4. Completeness: every playing team needs a share and both moneylines.
    incomplete = playing[["yahoo_pick_pct", "team_closing_moneyline",
                          "opponent_closing_moneyline"]].isna().any(axis=1)
    bad_weeks = _weeks(playing[incomplete])
    reasons = {}
    for (s, w), grp in playing[incomplete].groupby(["season", "week"]):
        r = []
        if grp["yahoo_pick_pct"].isna().any():
            r.append("missing share: " + ",".join(sorted(grp.loc[grp["yahoo_pick_pct"].isna(), "team"])))
        ml_na = grp["team_closing_moneyline"].isna() | grp["opponent_closing_moneyline"].isna()
        if ml_na.any():
            r.append("missing moneyline: " + ",".join(sorted(grp.loc[ml_na, "game_id"].unique())))
        reasons[f"{s}-W{w}"] = "; ".join(r)
    before = len(playing)
    if steps.require_complete_weeks:
        key = playing.set_index(["season", "week"]).index
        playing = playing[~key.isin(list(bad_weeks))]
        record("require_complete_weeks", before, len(playing), bad_weeks, reasons=reasons)
    else:
        playing = playing[~incomplete]  # rows without a target/feature cannot be used at all
        record("drop_incomplete_rows_only", before, len(playing), set(), reasons=reasons)

    # 5. Weekly total check and rescaling.
    totals = playing.groupby(["season", "week"])["yahoo_pick_pct"].sum()
    if not steps.drop_no_game_rows:
        totals = totals.add(no_game_share.reindex(totals.index).fillna(0.0))
    playing = playing.join(totals.rename("_week_total"), on=["season", "week"])
    lo, hi = config.SUM_BAND
    out_band = (playing["_week_total"] < lo) | (playing["_week_total"] > hi)
    before = len(playing)
    if steps.sum_band_filter:
        dropped = _weeks(playing[out_band])
        playing = playing[~out_band]
        record("sum_band_filter", before, len(playing), dropped, band=[lo, hi],
               week_total_min=float(totals.min()), week_total_max=float(totals.max()))
    if steps.rescale_to_100:
        playing["normalized_pick_pct"] = playing["yahoo_pick_pct"] * 100.0 / playing["_week_total"]
        record("rescale_to_100", len(playing), len(playing))
    else:
        playing["normalized_pick_pct"] = playing["yahoo_pick_pct"]

    out = (playing[config.OUTPUT_COLUMNS]
           .astype({"season": int, "week": int})
           .sort_values(["season", "week", "game_id", "side"], ascending=[True, True, True, False])
           .reset_index(drop=True))
    log["final_rows"] = int(len(out))
    log["final_weeks"] = int(len(_weeks(out)))
    return out, log


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    parts = {}
    for name, (seasons, max_week) in config.SPLITS.items():
        mask = df["season"].isin(list(seasons))
        if max_week is not None:
            mask &= df["week"] <= max_week
        parts[name] = df[mask].reset_index(drop=True)
    return parts


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    games, picks = load_raw()
    clean, log = build_clean(games, picks)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    log["splits"] = {}
    for name, part in split(clean).items():
        path = config.PROCESSED_DIR / f"{name}.csv"
        part.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        log["splits"][name] = {
            "file": f"data/processed/{name}.csv", "rows": int(len(part)),
            "weeks": int(len(_weeks(part))), "sha256": sha256(path),
        }
    log["raw_sha256"] = {p.name: sha256(p) for p in (config.RAW_GAMES, config.RAW_PICKS)}

    out = config.RESULTS_DIR / "stage1_build_log.json"
    out.write_text(json.dumps(log, indent=2, default=str) + "\n")
    for e in log["events"]:
        print(f"{e['step']:<28} {e['rows_before']:>6} -> {e['rows_after']:>6}"
              + (f"  weeks dropped: {e['weeks_dropped']}" if e.get("weeks_dropped") else ""))
    for name, s in log["splits"].items():
        print(f"{name:<10} rows={s['rows']:>5} weeks={s['weeks']:>3}")
    print(f"log -> {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
