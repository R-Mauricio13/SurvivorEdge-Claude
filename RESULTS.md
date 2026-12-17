# Results log

One row per data-preparation step or model change. All rows are scored on the same evaluation rows
(the 2023 tuning split, `data/processed/tune.csv`) unless the row says otherwise.
RMSE and MAE are in percentage points. Δ = new − baseline, so a negative Δ is an improvement.
Each run's full output is saved under `results/`.

| # | stage | change | baseline RMSE | new RMSE | Δ RMSE | top-3 RMSE (base → new) | MAE (base → new) | kept? | run file |
|---|---|---|---|---|---|---|---|---|---|

## Stage 1: data check (no model yet)
- Built the cleaned splits: train 6,654 rows / 221 weeks, tune 544 / 18, test_2024 544 / 18, test_2025 328 / 11.
- 36 hard checks passed. See [`results/stage1_data_check.md`](results/stage1_data_check.md) and
  [`DATA_NOTES.md`](DATA_NOTES.md).
- The cleaning steps are measured against the baseline in Stage 2, once the baseline exists.
