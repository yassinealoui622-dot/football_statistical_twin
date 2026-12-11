
from pathlib import Path

import pandas as pd

DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data" / "processed" / "outfield_clean.csv"
)
OUTPUT_FILE = DATA_FILE.parent / "outfield_per90.csv"

# Stats that are season totals: they get divided by minutes and scaled to 90.
PER90_COLUMNS = [
    "Total shots",
    "Shots on target",
    "Expected goals (xG)",
    "Goals",
    "Big chances missed",
    "Key passes",
    "Big chances created",
    "Accurate crosses",
    "Succ. dribbles",
    "Was fouled",
    "Possession lost",
    "Total passes",
    "Aerial duels won",
    "Ground duels (won)",
    "Tackles",
    # added for the position profiles
    "Interceptions",
    "Clearances",
    # "Blocks made (defensive)" is left out: Sofascore has it for 2025/26 only
    "Dribbled past",
    "Long balls (accurate)",
    "Accurate final third passes",
    "Passes in opposition half (acc.)",
    "Passes in own half (acc.)",
    "Assists",
    "Dispossessed",
    "Fouls",
    # added for the "where he plays" features
    "Offsides",
]

# Stats that are already rates: they stay exactly as they are.
RATE_COLUMNS = [
    "Successful dribbles %",
    "Accurate passes %",
    "Accurate long balls %",
    "Accurate crosses %",
    "Ground duels won %",
    "Aerial duels won %",
    "Total duels won %",
]

# Columns that say WHO the player is. Kept in the output so you can read it.
ID_COLUMNS = ["Player", "Team", "League", "Position", "sofascore_id", "reep_id", "Season", "uid", "Minutes played"]

PENALTY_XG = 0.76  # the usual xG value of one penalty kick


# --- Step 1: load ------------------------------------------------------------

def load_players() -> pd.DataFrame:
    """Return one row per player-season."""
    return pd.read_csv(DATA_FILE, dtype={"sofascore_id": str})


# --- Step 2: remove penalties ------------------------------------------------

def add_non_penalty_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Add goals and xG without penalties.

    Who takes penalties is the coach's choice, not part of a player's style,
    so we take them out before comparing players.
    """
    df = df.copy()
    df["Non-penalty goals"] = df["Goals"] - df["Penalty goals"]
    df["Non-penalty xG"] = df["Expected goals (xG)"] - PENALTY_XG * df["Penalties taken"]
    return df


# --- Step 3: convert totals to per 90 ----------------------------------------

def add_per90(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """For every column, add '<column> p90' = total / minutes * 90."""
    df = df.copy()
    for column in columns:
        df[f"{column} p90"] = df[column] / df["Minutes played"] * 90
    return df


# --- Step 4: ratios ----------------------------------------------------------

def safe_divide(df: pd.DataFrame, numerator: str, denominator: str) -> pd.Series:
    """Divide one column by another, but give 0 when the denominator is 0.

    Example: a player with 0 goals has no 'share of headed goals'.
    0 / 0 would give NaN and 5 / 0 would give infinity; both become 0 here.
    """
    top = pd.Series(df[numerator])
    bottom = pd.Series(df[denominator])
    return (top / bottom).where(bottom != 0, 0)


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add ratio stats. These describe HOW a player plays, so no per-90 needed."""
    df = df.copy()
    df["xG per shot"] = safe_divide(df, "Expected goals (xG)", "Total shots")
    df["Outside box goal share"] = safe_divide(df, "Goals from outside the box", "Goals")
    df["Headed goal share"] = safe_divide(df, "Headed goals", "Goals")
    df["Shot accuracy"] = safe_divide(df, "Shots on target", "Total shots")

    # Where he plays. We have no tracking data, so these ratios stand in for it:
    # - the share of his accurate passes made in the opposition half says how
    #   high up the pitch he usually is (centre-backs ~0.34, strikers ~0.67);
    # - the share of his passes that are crosses says how wide he plays.
    # (Offsides per 90, the third one, says how often he plays on the last line.)
    df = df.copy()
    df["Opp-half pass share"] = (
        df["Passes in opposition half (acc.)"]
        / (df["Passes in opposition half (acc.)"] + df["Passes in own half (acc.)"])
    ).where(df["Passes in opposition half (acc.)"] + df["Passes in own half (acc.)"] != 0, 0)
    df["Cross share"] = safe_divide(df, "Accurate crosses", "Total passes")
    return df


RATIO_COLUMNS = ["xG per shot", "Outside box goal share", "Headed goal share", "Shot accuracy",
                 "Goals minus xG p90", "Opp-half pass share", "Cross share"]


# --- Step 5: keep only what the next stages need -----------------------------

def select_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the identity columns plus the new per-90, rate and ratio columns."""
    p90_columns = [c for c in df.columns if c.endswith(" p90")]
    return df.loc[:, ID_COLUMNS + p90_columns + RATE_COLUMNS + RATIO_COLUMNS]


if __name__ == "__main__":
    df = load_players()
    print(f"{len(df)} players, {df.shape[1]} columns\n")

    df = add_non_penalty_stats(df)
    df = add_per90(df, PER90_COLUMNS + ["Non-penalty goals", "Non-penalty xG"])
    df = add_ratios(df)
    df["Goals minus xG p90"] = df["Non-penalty goals p90"] - df["Non-penalty xG p90"]
    df = select_columns(df)

    stat_columns = [c for c in df.columns if c not in ID_COLUMNS]
    blanks = df[stat_columns].isna().sum().sum()
    print(f"Result: {df.shape[1]} columns, {blanks} blank stat value(s)")

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE.name}\n")

    # --- Sanity check: the biggest shooters should be attackers ------------
    print("Top 5 by shots per 90:")
    top = df.sort_values("Total shots p90", ascending=False).head(5)
    print(top[["Player", "Team", "Total shots p90"]].round(2).to_string(index=False))
