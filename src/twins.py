"""Stages 6 and 7: find a player's statistical twins and explain them.

Stage 6 - measure distance
    Every player becomes a point in space, one dimension per feature
    (the z-scores from features.py, whitened by distance_space so that
    plain distance equals Mahalanobis distance). A candidate from another
    role is pushed a little further away (features.ROLE_PENALTY), then the
    twins are the closest points. This is k-nearest neighbours (k-NN).

Stage 7 - rank and explain
    Distances become a similarity score from 0 to 100, and for each twin
    we show the real values of the stats where the two players match best
    and differ most.

By default a player is described with the stats of his role (centre-back,
full-back, defensive / box-to-box / attacking midfielder, winger, striker)
and compared with every outfield player.

Usage (from the project folder):
    python src/twins.py "Pedri"
    python src/twins.py "Muriqi" --profile all-round
    python src/twins.py "Oblak" --top 5
    python src/twins.py "Hakimi" --role-penalty 0     (no same-role preference)
"""

from __future__ import annotations

import argparse
import unicodedata

import numpy as np
import pandas as pd

from features import (FEATURE_SETS, ROLE_PENALTY, ROLE_PROFILE, distance_space, load_profile,
                      pair_distances, player_distances, standardize)

DEFAULT_TOP = 3        # how many twins to return
STATS_TO_EXPLAIN = 3   # how many alike / different stats to show per twin
COLUMN_WIDTH = 15      # width of each player's column in the report


# --- Finding the player -----------------------------------------------------

def simplify(text: str) -> str:
    """Lowercase and remove accents, so 'mbappe' matches 'Kylian Mbappé'."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def find_player(df: pd.DataFrame, name: str, season: str | None = None) -> int:
    """Return the row of the player whose name contains `name`.

    The data holds one row per player and season, so the same name can appear
    more than once: `season` (e.g. "2024/25") picks one; without it, the most
    recent season is used.
    """
    names = [str(player) for player in df["Player"]]
    seasons = [str(x) for x in df["Season"]]
    exact = [i for i, player in enumerate(names) if simplify(name) == simplify(player)]
    rows = exact if len({df.at[i, "sofascore_id"] for i in exact}) == 1 else \
        [i for i, player in enumerate(names) if simplify(name) in simplify(player)]
    if not rows:
        raise ValueError(f"No player matching '{name}'. Try part of the name, e.g. 'mbappe'.")
    if len({df.at[i, "sofascore_id"] for i in rows}) > 1:  # "Rodri" finds Rodri, not every "Rodriguez"
        options = ", ".join(sorted({names[i] for i in rows}))
        raise ValueError(f"'{name}' matches several players: {options}. Be more specific.")
    if season is not None:
        rows = [i for i in rows if seasons[i] == season]
        if not rows:
            raise ValueError(f"No {season} season for '{name}'.")
    return max(rows, key=lambda i: seasons[i])  # latest season


def profile_for(name: str, season: str | None = None) -> str:
    """Return the profile that matches the player's role (in that season)."""
    outfield, _ = load_profile("all-round")
    goalkeepers, _ = load_profile("goalkeeper")
    everyone = pd.concat([outfield, goalkeepers], ignore_index=True)
    row = find_player(everyone, name, season)
    return ROLE_PROFILE[str(everyone.at[row, "Role"])]


# --- Stage 6: distances -----------------------------------------------------

def similarity_scores(all_pairs: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Turn distances into a 0-100 similarity score.

    The score says how this pair compares with every other pair of players:
    90 means these two are closer than 90% of all pairs in the data.
    That is easier to read than a raw distance like 2.37.
    all_pairs: every pair's distance, sorted (features.pair_distances).
    """
    further = len(all_pairs) - np.searchsorted(all_pairs, distances, side="right")
    return np.minimum(100 * further / len(all_pairs), 99)  # 100% would read as "identical"


def find_twins(name: str, profile: str = "auto", top: int = DEFAULT_TOP,
               penalty: float = ROLE_PENALTY, season: str | None = None):
    """Return all players, the twins table, the z-scores, the features, the target row
    and the profile used. profile="auto" uses the profile of the player's role.
    penalty: same-role preference (features.ROLE_PENALTY; 0 = off).
    season: which of the player's seasons (default: the latest). Twins can come
    from any season, including the player's own other seasons."""
    if profile == "auto":
        profile = profile_for(name, season)
    df, features = load_profile(profile)
    z = standardize(df, features)    # per-stat z-scores: used to explain twins
    space = distance_space(z)         # whitened z-scores: used to measure distance
    target = find_player(df, name, season)

    distances = player_distances(space, df["Role"], penalty)
    order = np.argsort(distances[target], kind="stable")
    order = order[order != target]   # the player himself is not his own twin
    twin_rows = order[:top]
    twin_distances = distances[target, twin_rows]

    twins = df.loc[twin_rows, ["Player", "Season", "Team", "League", "Role", "Minutes played"]].copy()
    twins["row"] = twin_rows  # each twin's row number, used by explain()
    twins["distance"] = twin_distances.round(2)
    twins["similarity"] = similarity_scores(pair_distances(distances), twin_distances).round(0).astype(int)
    return df, twins, z, features, target, profile


# --- Stage 7: explanations --------------------------------------------------

def explain(z: pd.DataFrame, a: int, b: int,
            n: int = STATS_TO_EXPLAIN) -> tuple[list[str], list[str]]:
    """Return the features where players a and b are most alike and most different.

    The gap is measured in z-scores, so a gap of 1.0 means one standard
    deviation: a big difference whatever the stat.
    """
    gap = pd.Series(z.loc[b] - z.loc[a]).abs()
    alike = [str(f) for f in gap.nsmallest(n).index]
    different = [str(f) for f in gap.nlargest(n).index]
    return alike, different


def label(feature: str) -> str:
    """Make a column name readable: 'Key passes p90' -> 'Key passes /90'."""
    return feature.replace(" p90", " /90")


def fmt(value: float) -> str:
    """Show a value with 2 decimals."""
    return f"{value:.2f}"


def short_name(full_name: str) -> str:
    """'Frenkie de Jong' -> 'de Jong', 'Pedri' -> 'Pedri' (fits in a column)."""
    parts = full_name.split()
    if len(parts) >= 3 and parts[-2][0].islower():  # e.g. 'de Jong', 'van Dijk'
        short = " ".join(parts[-2:])
    else:
        short = parts[-1]
    return short[:COLUMN_WIDTH - 2]  # leave a gap between the two columns


def stat_table(df: pd.DataFrame, features: list[str], a: int, b: int,
               title: str, show_direction: bool) -> list[str]:
    """Build the lines of a small table comparing two players on some stats."""
    name_a = short_name(str(df.at[a, "Player"]))
    name_b = short_name(str(df.at[b, "Player"]))
    w = COLUMN_WIDTH
    lines = [f"   {title:<30}{name_a:>{w}}{name_b:>{w}}"]
    for feature in features:
        value_a = float(df.at[a, feature])
        value_b = float(df.at[b, feature])
        line = f"   {label(feature):<30}{fmt(value_a):>{w}}{fmt(value_b):>{w}}"
        if show_direction and value_a != value_b:
            line += "   ▲ higher" if value_b > value_a else "   ▼ lower"
        lines.append(line)
    return lines


def print_report(df: pd.DataFrame, twins: pd.DataFrame, z: pd.DataFrame,
                 features: list[str], target: int, profile: str) -> None:
    player = df.loc[target]
    print(f"\nStatistical twins of {player['Player']} {player['Season']} ({player['Role']}, {player['Team']}, {player['League']})")
    print(f"Profile: {profile} ({len(features)} stats), "
          f"compared with {len(z) - 1} other players")

    for rank, twin in enumerate(twins.to_dict("records"), start=1):
        row = int(twin["row"])
        alike, different = explain(z, target, row)
        print(f"\n{rank}. {twin['Player']} {twin['Season']} ({twin['Role']}, {twin['Team']}, {twin['League']}) - {twin['similarity']}% similar")
        for line in stat_table(df, alike, target, row, "Most alike", False):
            print(line)
        print()
        for line in stat_table(df, different, target, row, "Biggest differences", True):
            print(line)
    print()


def main(player_name: str, profile: str = "auto", top: int = DEFAULT_TOP,
         show_report: bool = True, penalty: float = ROLE_PENALTY, season: str | None = None) -> list[str]:
    """Take a player's name and return the names of his top twins.

    Example:
        >>> main("pedri", season="2024/25")   # returns "Name (season)" for each twin

    Set show_report=False to get only the list, without the printed details.
    """
    df, twins, z, features, target, profile = find_twins(player_name, profile, top, penalty, season)
    if show_report:
        print_report(df, twins, z, features, target, profile)
    return [f"{name} ({season})" for name, season in zip(twins["Player"], twins["Season"])]


if __name__ == "__main__":
    # Command line: python src/twins.py "pedri" [--profile attacker] [--top 3]
    # With no name given, the script asks for one.
    parser = argparse.ArgumentParser(description="Find a player's statistical twins.")
    parser.add_argument("player", nargs="?", help="Player name or part of it, e.g. 'pedri'")
    parser.add_argument("--profile", default="auto", choices=["auto", *FEATURE_SETS],
                        help="Which stats to compare on (default: auto = the player's role)")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP,
                        help=f"How many twins to show (default: {DEFAULT_TOP})")
    parser.add_argument("--season", default=None,
                        help="Which of the player's seasons, e.g. 2024/25 (default: the latest)")
    parser.add_argument("--role-penalty", type=float, default=ROLE_PENALTY,
                        help=f"Same-role preference, 0 = off (default: {ROLE_PENALTY})")
    args = parser.parse_args()

    name = args.player or input("Player name: ")
    try:
        twin_names = main(name, args.profile, args.top, penalty=args.role_penalty, season=args.season)
        print("Top twins:", twin_names)
    except ValueError as error:
        print(error)
