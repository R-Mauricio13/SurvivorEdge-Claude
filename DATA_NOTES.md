# Data notes

How the cleaned splits are built from the two raw files, and every rule that needed interpretation.
Code: `src/build_dataset.py` (build) and `src/check_data.py` (validation). Latest check report:
[`results/stage1_data_check.md`](results/stage1_data_check.md).

## Sources
| file | grain | rows |
|---|---|---|
| `data/raw/nflverse_regular_season_2010_2025.csv` | one regular-season game | 4,175 games (all `game_type == REG`; 60 with `location == Neutral`) |
| `data/raw/yahoo_reported_pick_shares_2010_2025.csv` | season, week, team | 8,293 rows, 270 weeks (2025 ends at Week 11) |

## Output schema (one row = one team in one week)
`season, week, game_id, team, opponent, side, team_closing_moneyline, opponent_closing_moneyline, yahoo_pick_pct, normalized_pick_pct`

- `side` is nflverse's nominal home/away label, including the neutral-site games. Neutral status isn't an
  output column (the spec fixes the columns). It can be re-derived by joining `game_id` to the raw file.
- `normalized_pick_pct` = `yahoo_pick_pct × 100 / weekly total`, so each week sums to exactly 100.

## Cleaning steps, in order
| # | step | effect on current data |
|---|---|---|
| 1 | **Reconcile team codes.** Yahoo `WSH → WAS` (Yahoo switched codes in 2024) and `LAR → LA` (2016+). SD/LAC, OAK/LV and STL/LA relocations are dated identically in both sources and need no mapping. | 192 Yahoo rows recoded |
| 2 | **Remove projected weeks** (2025 Weeks 12–18). | No Yahoo rows removed: the file already stops at 2025 Week 11. The 7 weeks of games are removed. |
| 3 | **Drop Yahoo rows with no game that week (rule B).** These rows are removed *before* the completeness and weekly-total checks. | 160 rows: 157 are 0.0% entries for teams on a bye or with a postponed game (Yahoo lists byes from 2021 on); 3 are non-zero, see below |
| 4 | **Keep only complete weeks.** Every team playing must have a reported share and both closing moneylines; otherwise the whole week is dropped (rule C: no moneyline imputation). | 2 weeks dropped: 2011 W15 (no Yahoo row for CLE), 2017 W4 (no moneylines for `2017_04_NO_MIA`, a London game, so the cleaned data has 59 of the 60 neutral-site games) |
| 5 | **Weekly total band (rule A).** Weeks totalling between 98% and 102% are kept; weeks outside the band are dropped. | none dropped (totals range 98.4–101.6 after step 3) |
| 6 | **Rescale** each kept week to 100. | all 268 weeks |

Result: 8,070 rows in 268 weeks.

## Interpretation decisions (approved)
- **A. Weekly total band:** rescale totals in [98, 102] to 100 and drop weeks outside the band, rather than
  rescaling every week. No week is outside the band today. The rule matters for the 2026 test set.
- **B. Yahoo rows with no game:** drop these rows first, then apply the checks and rescale over the teams that
  actually played. This affects the three non-zero cases:
  - 2020 W5 NE 1.6%: the NE–DEN game was postponed to Week 6 (COVID). The week's raw total of 100.0 becomes 98.4
    and is rescaled by 1.016.
  - 2022 W17 BUF and CIN, 0.1% each: the game was cancelled (nflverse has 271 games in 2022).
  - The alternative (keeping these shares in the weekly total) can be switched on with
    `CleaningSteps(drop_no_game_rows=False)` for the Stage 2 measurement.
- **C. Missing moneylines:** drop the week, as the rule says. We don't impute moneylines from the spread.
  Imputation would be a new cleaning step, to be proposed and measured in Stage 2 if at all.

## Things the data check flagged (no action taken in Stage 1)
- **The most-picked team is often not one of the top-3 favourites:** 75 of 268 weeks. Win probability alone can't
  explain shares, because entrants can't reuse teams and save strong teams for later weeks. This points to
  "team already used" features built from earlier weeks' reported shares, which are known before the week starts.
- **Closing line vs. the line when entrants picked.** Three underdogs drew at least 5% of picks, e.g. 2022 W18
  LAC (+222, 10.1%) and 2017 W17 LA (+241, 5.2%). Both were Week 17–18 games where starters were rested and the
  line moved late. Closing moneylines are the only odds we have, so late line moves are noise we can't remove.
- **2020_01_LV_CAR** has moneylines +134/−124 (implied probabilities sum to 0.981, i.e. negative vig). This is
  probably a stale or best-of-books line. Kept. De-vigging still gives a sensible win probability.
- **18 games have a moneyline of ±1500 or longer** (max −5000). These are real but extreme. If a feature uses
  raw moneylines rather than probabilities, we'll need a transformation (Stage 2).
- **Target precision:** Yahoo reports one decimal place, so 20–33% of rows are exactly 0.0%. The target is
  bounded below and very right-skewed (median 0.2%, weekly maximum 14–78%).
- **Season length:** 2010–2020 have 17 weeks and 2021+ have 18, so week number means a different stage of the
  season before and after 2021.
- **Bye weeks:** teams per week vary from 26 to 32, so a team's average share (100/n) varies by week.

## Reproducing
```bash
python -m src.build_dataset   # writes data/processed/*.csv and results/stage1_build_log.json
python -m src.check_data      # 36 hard checks; writes results/stage1_data_check.md
```
`results/stage1_build_log.json` records the SHA-256 of both raw files and all four split files. The tuning
and test files must not change after Stage 1. `check_data` fails if a hash no longer matches.

## Derived features (Stage 2, `src/features.py`)
All are computed from information published before the week's games. The split files themselves are never changed.
| feature | definition | source |
|---|---|---|
| `win_prob` | team implied prob ÷ (team + opponent implied prob), from closing moneylines | split columns |
| `logit_win_prob` | log(p / (1 − p)), p clipped to [1e-4, 1 − 1e-4] | derived |
| `win_prob_rank`, `win_prob_gap` | rank of win_prob in the week (1 = biggest favourite); week's max win_prob − own | derived |
| `prior_usage` | sum of the team's raw Yahoo shares in earlier weeks of the same season (codes mapped; weeks dropped from the splits still count) | raw Yahoo |
| `season_frac` | week ÷ last regular-season week of that season (17 or 18, known from the schedule) | raw nflverse |
| `is_home`, `is_neutral`, `is_div_game`, `is_thursday`, `is_monday` | from `side`, `location`, `div_game`, `weekday` | raw nflverse via `game_id` |
| `win_pct_prior` | win % in earlier weeks of the season (tie = 0.5; 0.5 before Week 1) | raw nflverse scores |
| `used_frac`, `log_avail` (Stage 3) | estimated share of still-alive entries that already used the team: recursion over earlier weeks where entries on losing or tied teams are eliminated; capped where Yahoo's shares contradict it (307 team-weeks); log(max(1 − used, 0.001)) | raw Yahoo + raw nflverse scores |
| `log_avail_noelim` (Stage 3) | log(max(1 − prior_usage/100, 0.001)) | derived |
| `wp_x_season`, `wp_x_usage`, `usage_x_season` (Stage 3) | products of the named features | derived |

For the 2026 test set, `prior_usage` needs the 2026 Weeks 1..w−1 Yahoo shares. These are published weekly, and
the 2026 file will contain them. `win_pct_prior` needs 2026 results for earlier weeks.
