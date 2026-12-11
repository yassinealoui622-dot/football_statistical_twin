"""Stage 2: clean and filter the raw player data.

What this script does, in order:
  1. Load the raw CSV of each season (one row per player-season) and stack them.
  2. Make sure every stat column is a number.
  3. Remove duplicate players.
  4. Keep only players with enough minutes to be meaningful.
  5. Split goalkeepers from outfield players (they are compared separately).
  6. Fill the remaining blanks.
  7. Save the cleaned tables to data/processed/.

Run it from the project folder:
    python src/clean.py
"""

from pathlib import Path

import pandas as pd

# --- Settings you can change -------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
# One file per season, all in the same format (see import_sofascore.py).
SEASONS = {
    "2025/26": RAW_DIR / "top5_leagues_2025-26_sofascore_stats.csv",
    "2024/25": RAW_DIR / "top5_leagues_2024-25_sofascore_stats.csv",
}
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

MIN_MINUTES = 900  # roughly 10 full matches; below this one good game skews everything

# Columns that describe WHO the player is, not WHAT he did. They stay as text.
ID_COLUMNS = ["rank", "Player", "Team", "League", "Position", "sofascore_id", "reep_id", "Season", "uid"]


# --- Step 1: load ------------------------------------------------------------

def season_uid(sofascore_id: str, season: str) -> str:
    """One key per player-season: Sofascore's player id + the season, e.g. '288205-2526'."""
    return f"{sofascore_id}-{season[2:4]}{season[5:7]}"


def load_raw(seasons: dict) -> pd.DataFrame:
    """Read every season's CSV and stack them, with a Season column and a
    player-season key (uid). IDs are read as text so leading zeros are never lost."""
    frames = []
    for season, path in seasons.items():
        if not path.exists():
            print(f"  {season}: {path.name} not found, skipped")
            continue
        df = pd.read_csv(path, dtype={"sofascore_id": str, "reep_id": str})
        df["Season"] = season
        df["uid"] = [season_uid(i, season) for i in df["sofascore_id"]]
        print(f"  {season}: {len(df)} rows")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# --- Step 2: make every stat column numeric ---------------------------------

def to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Turn every stat column into numbers.

    Anything that cannot be read as a number (an empty cell, a stray symbol)
    becomes NaN, which pandas uses to mean 'missing'.
    """
    df = df.copy()
    stat_columns = [c for c in df.columns if c not in ID_COLUMNS]
    df[stat_columns] = df[stat_columns].apply(pd.to_numeric, errors="coerce")
    return df


# --- Step 3: remove duplicates ----------------------------------------------

def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per player and season.

    A player who changed clubs (or leagues) mid-season can appear twice in the
    same season. We keep the row with the most minutes, because that is where
    his profile is most reliable. The same player in another season stays.
    """
    before = len(df)
    df = (df.sort_values("Minutes played", ascending=False)
            .drop_duplicates(subset="uid", keep="first"))
    removed = before - len(df)
    if removed:
        print(f"  Removed {removed} duplicate row(s)")
    return df


# --- Step 4: minimum minutes ------------------------------------------------

def filter_minutes(df: pd.DataFrame, min_minutes: int) -> pd.DataFrame:
    """Drop players who played too little for their stats to mean much."""
    kept = df.loc[df["Minutes played"] >= min_minutes]
    print(f"  Kept {len(kept)} of {len(df)} players with {min_minutes}+ minutes")
    return kept


# --- Step 5: goalkeepers vs outfield players -------------------------------

def split_goalkeepers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate goalkeepers from outfield players, using Sofascore's position."""
    is_goalkeeper = df["Position"] == "Goalkeeper"
    goalkeepers = df.loc[is_goalkeeper]
    outfield = df.loc[~is_goalkeeper]
    print(f"  Found {len(goalkeepers)} goalkeepers and {len(outfield)} outfield players")
    return goalkeepers, outfield


# --- Step 6: fill blanks ----------------------------------------------------

def fill_missing(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Report the blanks, then fill them with 0.

    In this data a blank stat means 'never happened' (for example, a goalkeeper
    with no shots has no xG), so 0 is the honest value.
    """
    df = df.copy()
    stat_columns = [c for c in df.columns if c not in ID_COLUMNS]
    missing = df[stat_columns].isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print(f"  {label}: no blanks")
    else:
        for column, count in missing.items():
            print(f"  {label}: {count} blank(s) in '{column}', filled with 0")
    df[stat_columns] = df[stat_columns].fillna(0)
    return df


# --- Run all the steps ------------------------------------------------------

def main() -> None:
    print("Loading")
    df = load_raw(SEASONS)
    print(f"  {len(df)} rows, {df.shape[1]} columns")

    print("Cleaning")
    df = to_numeric(df)
    df = drop_duplicates(df)
    df = filter_minutes(df, MIN_MINUTES)

    print("Splitting by role")
    goalkeepers, outfield = split_goalkeepers(df)

    print("Filling blanks")
    goalkeepers = fill_missing(goalkeepers, "Goalkeepers")
    outfield = fill_missing(outfield, "Outfield")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outfield.to_csv(OUTPUT_DIR / "outfield_clean.csv", index=False)
    goalkeepers.to_csv(OUTPUT_DIR / "goalkeepers_clean.csv", index=False)
    print(f"Saved to {OUTPUT_DIR.relative_to(PROJECT_DIR)}/")


if __name__ == "__main__":
    main()
