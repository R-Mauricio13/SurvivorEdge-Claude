# SurvivorEdge

COMP 333 project: predict the share of NFL survivor-pool entries that pick each team in a regular-season
week (a regression target that sums to 100% per week), then use those predictions in a one-week pick
recommendation tool.

## Layout
```
data/raw/          the two provided raw files (unchanged)
data/processed/    cleaned splits: train (2010-2022), tune (2023), test_2024, test_2025 (W1-11)
src/               pipeline code (run as modules from the repo root)
results/           saved output of every run
notebooks/         Colab entry point
DATA_NOTES.md      cleaning rules and interpretation decisions
RESULTS.md         running log of every data-prep step and model change
```

## Run
Locally (Python 3.10+):
```bash
pip install -r requirements.txt
python -m src.build_dataset
python -m src.check_data
python -m src.stage2_cleaning   # baseline + cleaning-step measurements
python -m src.stage2_features   # transformations, features, forward selection
python -m src.stage3_models     # softmax, re-selection, availability, trees
python -m src.frozen freeze      # freeze the selected model (train split only)
python -m src.stage4_test       # score test_2024 and test_2025 separately
python -m src.frozen predict <file.csv>   # score a new season file, e.g. 2026 W1-9
python -m src.stage4_backtest   # tool vs safest-pick backtest on 2024-2025
```

## Recommendation tool
```bash
python -m src.recommend --season 2025 --week 5 --pool-size 100 --used KC,BUF
python -m src.recommend --file my_2026.csv --season 2026 --week 3 --pool-size 500
```
In Google Colab: open `notebooks/run_pipeline.ipynb` and run all cells.

## Status
- [x] Stage 1: data check, cleaned splits
- [x] Stage 2: data preparation
- [x] Stage 3: modeling
- [x] Stage 4: held-out testing and recommendation tool (pending review)
