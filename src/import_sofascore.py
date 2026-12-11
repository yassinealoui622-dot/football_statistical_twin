"""Stage 1b: turn one season's Sofascore downloads into a raw data file.

The collector (collector.js, run in the Sofascore page) saves, per league:
    sofascore_<League>_<season>.csv            the stats of the top 200 players
    sofascore_positions_<League>_<season>.csv  each player's broad position (G/D/M/F)

This script stacks the five leagues and writes
    data/raw/top5_leagues_<season>_sofascore_stats.csv
in exactly the format of the 2025/26 file, so clean.py can read every season
the same way.

Run it from the project folder, pointing at the folder with the downloads:
    python src/import_sofascore.py 2024/25 ~/Downloads

It also refreshes data/raw/top5_leagues_all_seasons_sofascore_stats.csv: every
season, league and column in one file, with a Season column.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
REEP_FILE = RAW_DIR / "sofascore_reep_ids.csv"  # Sofascore id -> reep id (from the reep register)
TEMPLATE = RAW_DIR / "top5_leagues_2025-26_sofascore_stats.csv"  # the column order to copy

LEAGUES = ["Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1"]
POSITION_NAMES = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Attacker"}


def load_league(folder: Path, league: str, season: str) -> pd.DataFrame:
    tag = f"{league.replace(' ', '_')}_{season.replace('/', '-')[2:]}"   # e.g. La_Liga_24-25
    stats = pd.read_csv(folder / f"sofascore_{tag}.csv", dtype={"id": str})
    positions = pd.read_csv(folder / f"sofascore_positions_{tag}.csv", dtype=str)
    stats["Position"] = stats["id"].map(dict(zip(positions["sofascore_id"], positions["position"]))).map(POSITION_NAMES)
    stats["rank"] = range(1, len(stats) + 1)  # files are already ordered by average rating
    return stats


def main(season: str, folder: Path) -> None:
    frames = []
    for league in LEAGUES:
        try:
            frames.append(load_league(folder, league, season))
        except FileNotFoundError:
            print(f"  {league}: no download yet, skipped")
    df = pd.concat(frames, ignore_index=True).rename(columns={"id": "sofascore_id", "name": "Player", "team": "Team"})
    reep = pd.read_csv(REEP_FILE, dtype=str).drop_duplicates("sofascore_id")
    df["reep_id"] = df["sofascore_id"].map(dict(zip(reep["sofascore_id"], reep["reep_id"])))

    columns = list(pd.read_csv(TEMPLATE, nrows=0, encoding="utf-8-sig").columns)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns missing from the downloads: {missing}")
    if df["Position"].isna().any():
        raise SystemExit(f"{df['Position'].isna().sum()} players have no position")

    out = RAW_DIR / f"top5_leagues_{season.replace('/', '-')}_sofascore_stats.csv"
    df[columns].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {out.relative_to(PROJECT_DIR)}: {len(df)} players")
    print(df.groupby("League").size().to_string())
    combine_seasons()


def combine_seasons() -> None:
    """Stack every season's file into one, with a Season column after League."""
    frames = []
    for path in sorted(RAW_DIR.glob("top5_leagues_20??-??_sofascore_stats.csv"), reverse=True):
        season = path.name.split("_")[2].replace("-", "/")          # 2024-25 -> 2024/25
        df = pd.read_csv(path, dtype={"sofascore_id": str, "reep_id": str}, encoding="utf-8-sig")
        df.insert(df.columns.get_loc("League") + 1, "Season", season)
        frames.append(df)
    out = RAW_DIR / "top5_leagues_all_seasons_sofascore_stats.csv"
    pd.concat(frames, ignore_index=True).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {out.relative_to(PROJECT_DIR)}: {sum(len(f) for f in frames)} player-seasons")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python src/import_sofascore.py 2024/25 <folder with the downloads>")
    main(sys.argv[1], Path(sys.argv[2]).expanduser())
