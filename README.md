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
```
In Google Colab: open `notebooks/run_pipeline.ipynb` and run all cells.

## Status
- [x] Stage 1: data check, cleaned splits
- [x] Stage 2: data preparation
- [x] Stage 3: modeling (pending review)
- [ ] Stage 4: testing and recommendation tool
