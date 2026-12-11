"""Stage 1 check: load the collected data and print a quick summary."""

from pathlib import Path

import pandas as pd

DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "laliga_2025-26_top50_sofascore_stats.csv"
)


def load_players() -> pd.DataFrame:
    """Return one row per player-season."""
    return pd.read_csv(DATA_FILE, dtype={"sofascore_id": str})


if __name__ == "__main__":
    df = load_players()
    print(f"{len(df)} players, {df.shape[1]} columns\n")
    print(df[["rank", "Player", "Team", "Minutes played",
              "Average Sofascore Rating", "Goals", "Assists", "Yellow cards", "Red cards"]]
          .head(30).to_string(index=False))
