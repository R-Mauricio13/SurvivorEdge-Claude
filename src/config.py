"""Shared paths and constants for the SurvivorEdge pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

RAW_GAMES = RAW_DIR / "nflverse_regular_season_2010_2025.csv"
RAW_PICKS = RAW_DIR / "yahoo_reported_pick_shares_2010_2025.csv"

# Yahoo/SurvivorGrid code -> nflverse code. Relocations (SD->LAC, OAK->LV,
# STL->LA) are dated the same way in both sources, so they need no mapping.
TEAM_CODE_MAP = {"WSH": "WAS", "LAR": "LA"}

# Weeks whose Yahoo shares were projected rather than reported.
PROJECTED_WEEKS = {2025: range(12, 19)}

# Weekly totals inside this band are rescaled to 100; outside it the week is dropped.
SUM_BAND = (98.0, 102.0)

OUTPUT_COLUMNS = [
    "season", "week", "game_id", "team", "opponent", "side",
    "team_closing_moneyline", "opponent_closing_moneyline",
    "yahoo_pick_pct", "normalized_pick_pct",
]

# name -> (seasons, optional max week)
SPLITS = {
    "train": (range(2010, 2023), None),
    "tune": ([2023], None),
    "test_2024": ([2024], None),
    "test_2025": ([2025], 11),
}
