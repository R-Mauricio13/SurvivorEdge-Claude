# Results log

One row per data-preparation step or model change. All rows are scored on the same evaluation rows
(the 2023 tuning split, `data/processed/tune.csv`: 544 rows, 18 weeks) unless the row says otherwise.
RMSE and MAE are in percentage points. Δ = new − baseline, so a negative Δ is an improvement.
Each run's full output is saved under `results/`.

For a **cleaning step**, "baseline" is the baseline model trained on data with that step undone, and "new" is
the same model trained on the fully cleaned data. For a **model change**, "baseline" is the reference model in
force at that point.

The 95% interval on Δ comes from a paired bootstrap over the 18 tuning weeks. It only covers which weeks
happen to be in the evaluation set, not retraining noise. A narrow interval around a tiny Δ means "consistent
but negligible", not "important".

| # | stage | change | baseline RMSE | new RMSE | Δ RMSE [95% CI] | top-3 RMSE (base → new) | MAE (base → new) | kept? | run file |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | **Reference baseline**: OLS `share ~ win_prob` (de-vigged closing moneyline) on cleaned 2010–2022, predictions clipped at 0 and rescaled to 100 per week. Fit: −8.22 + 23.08 × win_prob | — | 6.5211 | — | — → 18.9536 | — → 3.3723 | reference | `results/stage2/cleaning_ablation.json` |
| 1 | 2 | Clean: reconcile team codes (WSH→WAS, LAR→LA). Undone, training drops to 3,236 rows / 108 weeks | 6.5113 | 6.5211 | +0.0098 [+0.0075, +0.0120] | 18.9163 → 18.9536 | 3.3638 → 3.3723 | yes (required rule; see note 1) | same |
| 2 | 2 | Clean: remove projected 2025 W12–18 | 6.5211 | 6.5211 | 0.0000 (identical training data) | unchanged | unchanged | yes (required rule; affects test_2025 only) | same |
| 3 | 2 | Clean: drop no-game rows before the weekly total (rule B) | 6.5211 | 6.5211 | <0.0001 | unchanged | unchanged | yes (required rule; affects 2 training weeks) | same |
| 4 | 2 | Clean: drop the whole week when any row is incomplete (rule C) | 6.5217 | 6.5211 | −0.0006 [−0.0007, −0.0004] | 18.9558 → 18.9536 | 3.3728 → 3.3723 | yes | same |
| 5 | 2 | Clean: drop weeks outside 98–102% (rule A) | 6.5211 | 6.5211 | 0.0000 (identical training data: no week outside the band) | unchanged | unchanged | yes (required rule; matters for 2026) | same |
| 6 | 2 | Clean: rescale each week to 100 | 6.5211 | 6.5211 | −0.00002 | 18.9537 → 18.9536 | unchanged | yes (required: defines the target) | same |
| 7 | 2 | T1 alone: log target, fit log(share + c), c = 0.05 chosen on 2023 from {0.05, 0.1, 0.5} (0.1 → 5.4899, 0.5 → 5.8011) | 6.5211 | 5.4630 | −1.0581 [−1.9680, −0.1573] | 18.9536 → 14.6388 | 3.3723 → 2.4694 | yes | `results/stage2/feature_measurements.json` |
| 8 | 2 | T2 alone: logit(win_prob) instead of win_prob | 6.5211 | 6.4483 | −0.0728 [−0.1247, −0.0243] | 18.9536 → 18.7716 | 3.3723 → 3.3511 | no (hurts once T1 is in: rows 14–16) | same |
| 9 | 2 | T3 alone: + win-prob rank in week + gap to week's top favourite | 6.5211 | 6.5203 | −0.0008 [−0.0033, +0.0014] | 18.9536 → 18.9514 | 3.3723 → 3.3716 | no (interval includes 0 in every round) | same |
| 10 | 2 | F1 alone: + prior usage (team's summed reported share in earlier weeks of the season) | 6.5211 | 6.3880 | −0.1331 [−0.2233, −0.0431] | 18.9536 → 18.5865 | 3.3723 → 3.3143 | yes | same |
| 11 | 2 | F2 alone: + stage of season (week ÷ weeks in season) | 6.5211 | 6.5231 | +0.0020 [−0.0005, +0.0048] | 18.9536 → 18.9599 | 3.3723 → 3.3728 | yes (helps only with T1 + F1: row 16) | same |
| 12 | 2 | F3 alone: + home, neutral site, division game, Thursday, Monday | 6.5211 | 6.5331 | +0.0120 [−0.0077, +0.0342] | 18.9536 → 18.9974 | 3.3723 → 3.3725 | no (hurts in every round) | same |
| 13 | 2 | F4 alone: + win % so far this season | 6.5211 | 6.5052 | −0.0159 [−0.0300, −0.0005] | 18.9536 → 18.8947 | 3.3723 → 3.3657 | no (no gain once T1 is in) | same |
| 14 | 2 | Forward selection round 1: add T1 (best of 7) | 6.5211 | 5.4630 | −1.0581 [−1.9680, −0.1573] | 18.9536 → 14.6388 | 3.3723 → 2.4694 | yes | same |
| 15 | 2 | Round 2: add F1 to T1 (best of 6) | 5.4630 | 5.0302 | −0.4328 [−0.5196, −0.3351] | 14.6388 → 13.6078 | 2.4694 → 2.3006 | yes | same |
| 16 | 2 | Round 3: add F2 to T1 + F1 (best of 5) | 5.0302 | 4.8493 | −0.1809 [−0.2157, −0.1428] | 13.6078 → 13.1655 | 2.3006 → 2.2295 | yes | same |
| 17 | 2 | Round 4: best remaining is T3 | 4.8493 | 4.8275 | −0.0218 [−0.1283, +0.0988] | 13.1655 → 13.1817 | 2.2295 → 2.2498 | no (interval includes 0; selection stops) | same |
| 18 | 2 | **Selected Stage 2 data prep**: `log(share + 0.05) ~ win_prob + prior_usage + season_frac` (c re-checked: 0.1 → 4.9221, 0.5 → 5.3925) | 6.5211 | **4.8493** | **−1.6718** | 18.9536 → 13.1655 | 3.3723 → 2.2295 | yes (new reference for Stage 3) | `results/stage2/selected_tune_predictions.csv` |
| 19 | 3 | M1: within-week softmax, **cross-entropy** fit, `win_prob + prior_usage` (season_frac drops out: same for every team in a week) | 4.8493 | 4.4065 | −0.4429 [−1.0130, +0.0392] | 13.1655 → 11.5744 | 2.2295 → 1.8470 | no (interval includes 0; squared-error fit is better) | `results/stage3/model_measurements.json` |
| 20 | 3 | M1: within-week softmax, **squared-error** fit, `win_prob + prior_usage` | 4.8493 | 4.1557 | −0.6936 [−1.2144, −0.2479] | 13.1655 → 10.9743 | 2.2295 → 1.7863 | yes | same |
| 21 | 3 | M2 round 1: add rank of win_prob in the week (best of 7 candidates) | 4.1557 | 3.9734 | −0.1822 [−0.3358, −0.0475] | 10.9743 → 10.3309 | 1.7863 → 1.7111 | yes | same |
| 22 | 3 | M2 round 2: add win_prob × season_frac (best of 6) | 3.9734 | 3.8865 | −0.0870 [−0.1973, +0.0279] | 10.3309 → 10.2092 | 1.7111 → 1.7040 | no (interval includes 0; selection stops) | same |
| 23 | 3 | M3: replace prior_usage with log(1 − used share of alive entries), elimination-adjusted | 3.9734 | 4.4677 | +0.4942 [−0.2213, +1.3156] | 10.3309 → 12.7961 | 1.7111 → 1.8450 | no | same |
| 24 | 3 | M3: replace prior_usage with log(1 − cumulative share), no elimination | 3.9734 | 4.1932 | +0.2198 [−0.0289, +0.5182] | 10.3309 → 11.4652 | 1.7111 → 1.7990 | no | same |
| 25 | 3 | M3: add elimination-adjusted log availability alongside prior_usage | 3.9734 | 3.9680 | −0.0054 [−0.0895, +0.0695] | 10.3309 → 10.5156 | 1.7111 → 1.6784 | no (interval includes 0) | same |
| 26 | 3 | M4: gradient-boosted trees on 15 features, best of 16 settings chosen on 2023 | 3.9734 | 4.2419 | +0.2684 [−0.1400, +0.6613] | 10.3309 → 11.4706 | 1.7111 → 1.8158 | no | same |
| 27 | 3 | **Selected Stage 3 model**: softmax (squared-error fit) `win_prob + prior_usage + win_prob_rank`. Coefficients 10.05, −0.0235, −0.0839 | 4.8493 | **3.9734** | **−0.8759** | 13.1655 → 10.3309 | 2.2295 → 1.7111 | yes (frozen candidate for Stage 4) | `results/stage3/selected_tune_predictions.csv` |

Context only, not a baseline: equal shares (100/n) score RMSE 7.9383, top-3 RMSE 23.2603, MAE 4.6905 on the
same rows.

### Notes
1. **Team codes.** Undoing the mapping silently loses 51% of training rows: every 2016–2022 week where the
   Rams played fails the completeness check. The training set falls back to mostly 2010–2015. The slightly
   *lower* RMSE without the step comes from a marginally steeper line (23.56 vs 23.08), i.e. a small era
   difference. It isn't a reason to drop half the data. Without the mapping, the 2024–2025 test weeks would
   also lose every WAS and LA week.
2. **Why every cleaning effect is tiny.** The baseline has two parameters and over 3,000 rows even in the worst
   case. Small changes to the training set barely move the line. The cleaning steps matter for correctness and
   coverage, not for this model's RMSE.
3. **What the baseline gets wrong.** Its largest prediction in any 2023 week is 8.0–12.3%, while the real
   most-picked team takes 20.2–57.6% (mean 34.1%). A straight line in win probability can't produce the
   concentration of picks on one or two teams. That shows in the top-3 RMSE of 19.0 against an overall RMSE of 6.5.
4. **Feature leakage test.** Scrambling 2023 Week 10's scores and Yahoo shares leaves the history features
   (prior usage, record so far) unchanged for Weeks 1–10 and changes them for Week 11. Both features use only
   earlier weeks.
5. **The log target is the big step.** In log space, a linear model makes share grow exponentially with win
   probability, which lets it reach 30%+ for the top favourite. Smaller offsets help, up to a point (on the
   selected set: 0.02 → 4.93, 0.01 → 5.10), so c = 0.05 is an interior optimum, not the edge of the grid. These
   extra values were a one-off check and are not logged as choices.
6. **Prior usage works as expected.** −0.0076 per percentage point in log space: a team that has already drawn
   100 points of cumulative share is predicted at about 0.47× the share it would otherwise get.
   Stage of season is the same for every team in a week, so it can't reorder teams. It acts only through the
   offset: a higher level makes the "− c" floor matter less, so shares spread over more teams. Its +0.39 means
   late-season weeks are less concentrated. The training data agrees: the mean top share is 39% early, 42% mid
   and 35% late in the season, with about 12 teams above 0.5% late vs 10 mid. That fits favourites already
   being used up late in the season.
7. **Why logit(win_prob) and game context hurt in log space.** The log fit gives every row equal weight, and
   most rows are near-zero underdogs. Coefficients are fitted to that bulk and then misfire on the few
   favourites that drive RMSE. Example: `is_home` gets −0.47 (at equal win probability, the away team is the
   stronger team, so it is picked more). That holds for the bulk, but adding it raises 2023 RMSE by 0.39. This
   mismatch between the fitting loss and the RMSE target is the main lead for Stage 3.
8. **Top-3 RMSE is still 13.2.** Better than 19.0, but the most-picked teams are still the main error source.
9. **Softmax: squared error beats cross-entropy.** Both use the same form. Fitting the loss that is scored
   gives −0.25 more. The interval excludes 0 only for the squared-error fit.
10. **Rank in week replaces the gap feature.** In a softmax, "gap to the week's top favourite" equals
    −win_prob plus a constant for the week, so it is redundant. The first run included it and gave identical
    predictions with split coefficients (5.19 and −4.86, summing to the 10.05 above). It was removed so the
    coefficients can be read directly. The rank coefficient is −0.084 per place, beyond what win probability
    explains.
11. **Why the availability feature (M3) failed.** On training data its coefficient is 0.97, close to the
    theoretical 1 (share proportional to entrants who still have the team). But Yahoo's population is not a
    closed pool with strict elimination. In 307 team-weeks more entrants picked a team than the model thinks
    still had it, so it had to be capped. In 2023, DAL drew 14.4% in Week 18 after 99.9 points of cumulative
    share, and BUF drew 14.3% in Week 17 after 106.5. A log(1 − used) term sends those teams' predictions to
    near zero, and that costs a lot of squared error. The linear prior_usage penalty degrades more gently and
    wins. This suggests Yahoo's figures mix pools with different rules (re-entry, strikes, late joins), which
    is a property of the data source.
12. **Trees (M4) lose.** The best of the 16 settings (4.24) sat at the grid edge. A one-off check of more
    regularised settings reached 4.21 at best, still well behind 3.97. These extra settings are not logged
    as choices. Trees predict each team separately and only see the competition between teams through the
    rank and gap features. The softmax builds that competition into its form.
13. **Remaining error.** Top-3 RMSE is 10.3, down from 19.0 for the baseline. The interaction win_prob ×
    season_frac (row 22) points the right way (−0.09) but is within noise on 18 weeks.

## Held-out test results (Stage 4)
The frozen model is in `results/stage4/frozen_model.json`: the row-27 model, trained on 2010–2022 only, with no
refit and no tuning after 2023. Each test set is scored separately. Baseline = row 0 trained on the same
training split. Δ = frozen − baseline; 95% interval from a paired bootstrap over that test set's weeks.
Run: `python -m src.frozen freeze && python -m src.stage4_test` → `results/stage4/test_results.json`,
`results/stage4_test_results.md`.

| test set | rows (weeks) | baseline RMSE | frozen RMSE | Δ RMSE [95% CI] | top-3 RMSE (base → frozen) | MAE (base → frozen) | Stage 2 model RMSE (context) | top pick identified |
|---|---|---|---|---|---|---|---|---|
| 2024 | 544 (18) | 5.6578 | **3.7107** | −1.9471 [−2.7076, −1.1631] | 16.3276 → 9.2986 | 2.9562 → 1.6658 | 4.0152 | 11 of 18 weeks |
| 2025 W1–11 | 328 (11) | 6.3446 | **3.3379** | −3.0067 [−3.9736, −2.0971] | 18.2704 → 9.3593 | 3.3581 → 1.4502 | 3.9321 | 7 of 11 weeks |

Context only: equal shares score 7.1517 (2024) and 7.9654 (2025).

### Test notes
14. **Test RMSE is lower than tuning RMSE (3.97).** This isn't a warning sign. 2023 had the hardest late
    season (2 of 8 top picks found from Week 11 on), and 2025 covers only Weeks 1–11, where usage effects are
    small. The order of the models (baseline > Stage 2 > frozen) is the same in all three years.
15. **The top pick is still under-predicted,** but less: mean error −5.6 (2024) and −3.9 (2025), against
    −14.8 for the Stage 2 model on 2023.
16. **The largest misses are popular non-favourites:** 2024 W3 TB (30.1% actual, 9.9% predicted), 2024 W13 TB
    (23.2% vs 8.5%), 2025 W10 CAR (30.2% vs 12.0%). The model sees only closing odds and earlier shares. Line
    moves between when entrants picked and closing time, and "save the big favourites" reasoning, aren't in
    its inputs.

## Recommendation tool backtest (Stage 4b)
The tool (`src/recommend.py`) is not a model change, so it isn't scored by RMSE. It was checked by a backtest
(`python -m src.stage4_backtest` → `results/stage4_backtest.md`, `results/stage4/backtest_picks.csv`).

Setup: one entry per strategy, playing every week of 2024 and 2025 W1–11 and continuing after a loss.
**Tool** = highest expected pot share. **Safest** = highest win probability. Each picks only from its own
unused teams. Decisions use pre-week information only. They are judged with each pick's expected equity when
the other entries follow the **actual** Yahoo shares (1.0 = an even share of the pot; game outcomes still
random), and with the realised result.

| season | pool | strategy | picks won | first loss | mean win prob | mean actual share of pick | mean equity (actual shares) | mean realised |
|---|---|---|---|---|---|---|---|---|
| 2024 | 100 | safest | 13 of 18 | W1 | 0.775 | 25.6% | 1.023 | 1.097 |
| 2024 | 100 | tool | 14 of 18 | W2 | 0.762 | 19.4% | **1.045** | 1.000 |
| 2025 | 100 | safest | 10 of 11 | W5 | 0.835 | 30.3% | 1.063 | 1.156 |
| 2025 | 100 | tool | **11 of 11** | none | 0.840 | 30.0% | **1.078** | 1.330 |

Pool 10,000 gives the same picks and near-identical figures (see the report).

Tool minus safest, per week, on equity with actual shares: **+0.022 (s.e. 0.021) in 2024** over 12 weeks
where the picks differ, and **+0.016 (s.e. 0.011) in 2025** over 4 such weeks.

### Tool notes
17. **The tool picks better on average, but the sample is small.** It has the higher equity in both seasons,
    by about one standard error in each. With 29 weeks this is consistent evidence, not proof.
18. **Realised results are luck-dominated.** In 2024 the safest strategy's realised mean is higher even though
    its picks were worse beforehand. Both strategies lost in Week 1 or 2 (CIN in W1, BAL in W2). Equity under
    actual shares is the fairer comparison.
19. **The tool doesn't just fade the public.** In 2025 its picks had a higher average win probability than
    "safest" (0.840 vs 0.835). Safest took LA in W5 (its only loss) and was left with LAC in W9, while the tool,
    having taken DEN in W4 and DET in W5, still had LA for W9. A one-week tool doesn't plan ahead, so this
    is a side effect, not something it was designed to do.
20. **Cross-check of the simulation.** For large pools, the Monte Carlo result agrees within simulation noise
    with the large-pool limit (other entries at their expected counts, game outcomes simulated). The simpler
    formula p / (1 + (N−1) × E[surviving share]) understates every team's value by 3–7%, because the number of
    survivors depends on which games go which way and E[1/X] > 1/E[X]. It was dropped as a check.
21. **Near-ties are flagged.** When the top two picks are within twice the standard error of their paired
    difference, the tool says so (e.g. 2025 W5 at 100,000 entries: DET vs BUF, +0.001 ± 0.014).

## Stage 1: data check (no model yet)
- Built the cleaned splits: train 6,654 rows / 221 weeks, tune 544 / 18, test_2024 544 / 18, test_2025 328 / 11.
- 36 hard checks passed. See [`results/stage1_data_check.md`](results/stage1_data_check.md) and
  [`DATA_NOTES.md`](DATA_NOTES.md).
