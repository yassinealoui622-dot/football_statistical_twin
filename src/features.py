"""Stages 4 and 5: pick the features that define a style, then standardize them.

Stage 4 - pick features
    The features decide what "similar" means. Each profile below is a list
    of columns. By default a player uses the profile of his role
    (ROLE_PROFILE, roles come from assign_roles.py); --profile in twins.py
    picks another one.

Stage 5 - standardize
    Shots per 90 sit around 0-5, passes per 90 around 10-90. Without scaling,
    passes would dominate every distance. Turning each column into a z-score
    ("how many standard deviations above or below the average player")
    puts every feature on the same scale.

    distance_space() then "whitens" the z-scores so that plain distance in the
    new space equals Mahalanobis distance (see MAHALANOBIS_STRENGTH below).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUTFIELD_FILE = PROCESSED_DIR / "outfield_per90.csv"
GOALKEEPER_FILE = PROCESSED_DIR / "goalkeepers_clean.csv"
ROLES_FILE = PROCESSED_DIR / "roles.csv"  # written by assign_roles.py

ID_COLUMNS = ["Player", "Team", "League", "Position", "Role", "sofascore_id", "reep_id", "Season", "uid", "Minutes played"]


# --- Stage 4: feature sets ---------------------------------------------------

FEATURE_SETS = {
    # --- Role profiles -------------------------------------------------------
    # A player is described with the stats that matter for HIS role (see
    # assign_roles.py), but he is still compared with every outfield player.
    "centre-back": [
        "Tackles p90", "Interceptions p90", "Clearances p90",
        "Dribbled past p90", "Aerial duels won p90", "Aerial duels won %", "Ground duels (won) p90",
        "Total passes p90", "Accurate passes %", "Long balls (accurate) p90", "Accurate long balls %",
    ],
    "full-back": [
        "Tackles p90", "Interceptions p90", "Dribbled past p90", "Ground duels (won) p90",
        "Ground duels won %", "Accurate crosses p90", "Accurate crosses %", "Key passes p90",
        "Big chances created p90", "Succ. dribbles p90", "Accurate final third passes p90",
        "Total passes p90",
    ],
    "defensive midfielder": [
        "Tackles p90", "Interceptions p90", "Ground duels (won) p90", "Ground duels won %",
        "Aerial duels won p90", "Dribbled past p90", "Total passes p90", "Accurate passes %",
        "Passes in opposition half (acc.) p90", "Long balls (accurate) p90", "Accurate long balls %",
        "Possession lost p90",
    ],
    "box-to-box midfielder": [
        "Total passes p90", "Accurate passes %", "Passes in opposition half (acc.) p90",
        "Accurate final third passes p90", "Tackles p90", "Interceptions p90", "Ground duels (won) p90",
        "Aerial duels won p90", "Succ. dribbles p90", "Was fouled p90", "Total shots p90",
        "Non-penalty xG p90", "Key passes p90",
    ],
    "attacking midfielder": [
        "Key passes p90", "Big chances created p90", "Assists p90", "Accurate final third passes p90",
        "Total shots p90", "Non-penalty xG p90", "Non-penalty goals p90", "Succ. dribbles p90",
        "Successful dribbles %", "Was fouled p90", "Possession lost p90", "Total passes p90",
        "Tackles p90",
    ],
    "winger": [
        "Succ. dribbles p90", "Successful dribbles %", "Was fouled p90", "Possession lost p90",
        "Key passes p90", "Big chances created p90", "Accurate crosses p90", "Accurate crosses %",
        "Total shots p90", "Non-penalty xG p90", "Non-penalty goals p90", "Tackles p90",
        "Ground duels (won) p90",
    ],
    "striker": [
        "Non-penalty goals p90", "Non-penalty xG p90", "Goals minus xG p90", "Total shots p90",
        "Shot accuracy", "xG per shot", "Headed goal share", "Key passes p90", "Big chances created p90",
        "Aerial duels won p90", "Aerial duels won %", "Was fouled p90", "Tackles p90",
    ],
    # --- Other profiles ------------------------------------------------------
    # Balanced profile for any outfield player: the role shows up in the stats.
    "all-round": [
        "Total shots p90", "Non-penalty xG p90", "Key passes p90", "Big chances created p90",
        "Accurate crosses p90", "Succ. dribbles p90", "Possession lost p90", "Total passes p90",
        "Aerial duels won p90", "Ground duels (won) p90", "Tackles p90",
    ],
    # Goalkeepers: shot-stopping, command of the box, distribution.
    "goalkeeper": [
        "Total saves p90", "Saves from inside box p90", "Punches p90", "High claims p90",
        "Runs out p90", "Long balls (accurate) p90", "Accurate long balls %", "Total passes p90",
    ],
}

# "Where he plays" features, added to every outfield profile. Without them a
# full-back who crosses and dribbles a lot looks just like a winger. They come
# from per90.py: how high up the pitch he passes, how wide (crosses), and how
# often he is caught on the last line (offsides).
POSITION_FEATURES = ["Opp-half pass share", "Cross share", "Offsides p90"]
for _name, _features in FEATURE_SETS.items():
    if _name != "goalkeeper":
        _features.extend(f for f in POSITION_FEATURES if f not in _features)

# Which profile each role uses by default.
ROLE_PROFILE = {
    "Centre-back": "centre-back",
    "Full-back": "full-back",
    "Defensive midfielder": "defensive midfielder",
    "Box-to-box midfielder": "box-to-box midfielder",
    "Attacking midfielder": "attacking midfielder",
    "Winger": "winger",
    "Striker": "striker",
    "Goalkeeper": "goalkeeper",
}

# How distance between players is measured (stage 6 uses this space).
# MAHALANOBIS_STRENGTH goes from 0 to 1:
#   1.0  full Mahalanobis: stats that move together (shots and xG, say) are
#        not counted twice, and an unusual COMBINATION of stats counts more.
#        Side effect: the main pattern of a role (e.g. clearances + blocks +
#        aerials for centre-backs) is scaled down like any other pattern.
#   0.0  plain Euclidean distance on the z-scores: every stat counts the same,
#        even when two stats measure the same thing.
#   0.5  halfway: double counting is reduced but role patterns keep most of
#        their weight.
MAHALANOBIS_STRENGTH = 0.5

# How much each feature counts in the distance. 1.0 = normal.
# Example: set "Non-penalty xG p90": 2.0 to make finishing count double.
# The weights are applied AFTER whitening (see distance_space): Mahalanobis
# distance ignores any rescaling of a stat, so a weight applied before it
# would simply be cancelled out.
WEIGHTS: dict[str, float] = {}

# Same-role preference. Twins can come from any role, but a candidate from
# another role is pushed a little further away:
#     distance = sqrt( stats_distance^2 + (ROLE_PENALTY * gap)^2 )
# gap = 0 for the same role, 0.5 for a neighbouring role (e.g. full-back and
# winger), 1 for any other role. For scale: two random players are about 4.4
# apart. 0 switches the preference off; 1.5 raises same-role twins from
# 26-92% to 46-96% depending on the role, while the twins chosen are on
# average at most 5% further apart in pure stats than without it.
ROLE_PENALTY = 1.5
ROLE_PENALTY_LEVELS = {"Off": 0.0, "Light": 1.0, "Medium": 1.5, "Strong": 3.0}  # for the report page
ROLE_ORDER = ["Centre-back", "Full-back", "Defensive midfielder", "Box-to-box midfielder",
              "Attacking midfielder", "Winger", "Striker"]
NEIGHBOUR_ROLES = [
    ("Centre-back", "Full-back"), ("Centre-back", "Defensive midfielder"),
    ("Full-back", "Defensive midfielder"), ("Full-back", "Winger"),
    ("Defensive midfielder", "Box-to-box midfielder"), ("Box-to-box midfielder", "Attacking midfielder"),
    ("Attacking midfielder", "Winger"), ("Attacking midfielder", "Striker"), ("Winger", "Striker"),
]


# --- Loading ----------------------------------------------------------------

def load_goalkeepers() -> pd.DataFrame:
    """Load goalkeepers and add the per-90 columns their feature set needs.

    per90.py only handles outfield players, so goalkeepers are converted here.
    """
    df = pd.read_csv(GOALKEEPER_FILE, dtype={"sofascore_id": str})
    for column in ["Total saves", "Saves from inside box", "Punches",
                   "High claims", "Runs out", "Long balls (accurate)", "Total passes"]:
        df[f"{column} p90"] = df[column] / df["Minutes played"] * 90
    return df


def load_profile(profile: str) -> tuple[pd.DataFrame, list[str]]:
    """Return the right players and feature list for a profile."""
    if profile not in FEATURE_SETS:
        raise ValueError(f"Unknown profile '{profile}'. Choose from: {', '.join(FEATURE_SETS)}")
    if profile == "goalkeeper":
        df = load_goalkeepers()
        df["Role"] = "Goalkeeper"
    else:
        df = pd.read_csv(OUTFIELD_FILE, dtype={"sofascore_id": str})
        roles = pd.read_csv(ROLES_FILE, dtype={"sofascore_id": str})
        role_of = dict(zip(roles["uid"], roles["Role"]))   # role per player-season
        df["Role"] = [role_of.get(i) for i in df["uid"]]
    return df.reset_index(drop=True), FEATURE_SETS[profile]


# --- Stage 5: standardize ---------------------------------------------------

def standardize(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return a table of z-scores: (value - average) / standard deviation.

    A feature where every player has the same value would divide by zero,
    so its z-scores are set to 0 (it can't tell players apart anyway).
    """
    values = df[features]
    std = pd.Series(values.std()).replace(0, 1)
    return (values - values.mean()) / std


# --- Stage 6 helper: the space in which distances are measured ---------------

def whitening_matrix(z: pd.DataFrame) -> np.ndarray:
    """Return W so that Mahalanobis distance = plain distance after z @ W.

    Mahalanobis distance between two players a and b:
        d = sqrt( (a - b)^T  S^-1  (a - b) )      S = covariance of the stats
    Writing S^-1 = W W^T (with W = S^(-1/2)) turns it into ordinary distance:
        d = | (a - b) W |
    so we can transform every player once and keep using normal
    nearest-neighbour search.

    S is estimated with Ledoit-Wolf shrinkage: it nudges the measured
    covariance slightly towards "no correlation", which keeps S^-1 stable
    (a raw inverse can turn tiny quirks of the data into huge effects).
    """
    k = z.shape[1]
    if MAHALANOBIS_STRENGTH == 0:
        w = np.eye(k)
    else:
        covariance = LedoitWolf().fit(z.to_numpy(dtype=float)).covariance_
        # Blend with "no correlation" (the identity matrix): strength 1 keeps
        # the full covariance (Mahalanobis), strength 0 would give Euclidean.
        s = MAHALANOBIS_STRENGTH
        covariance = s * covariance + (1 - s) * np.eye(k)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        # S^(-1/2) = U diag(1/sqrt(lambda)) U^T  ("ZCA" whitening: stays close
        # to the original stat axes, so weights below still act per stat)
        w = eigenvectors @ np.diag(1 / np.sqrt(eigenvalues)) @ eigenvectors.T
    weights = np.array([WEIGHTS.get(str(c), 1.0) for c in z.columns])
    return w @ np.diag(weights)


def distance_space(z: pd.DataFrame) -> pd.DataFrame:
    """The players' coordinates used to measure distance (see MAHALANOBIS_STRENGTH)."""
    w = whitening_matrix(z)
    return pd.DataFrame(z.to_numpy(dtype=float) @ w, index=z.index, columns=z.columns)


def role_gap(role_a: str, role_b: str) -> float:
    """0 for the same role, 0.5 for neighbouring roles, 1 otherwise."""
    if role_a == role_b:
        return 0.0
    if (role_a, role_b) in NEIGHBOUR_ROLES or (role_b, role_a) in NEIGHBOUR_ROLES:
        return 0.5
    return 1.0


def role_gap_matrix(roles) -> np.ndarray:
    """role_gap for every pair of players (rows and columns follow `roles`)."""
    names = sorted(set(str(r) for r in roles))
    small = np.array([[role_gap(a, b) for b in names] for a in names])
    index = np.array([names.index(str(r)) for r in roles])
    return small[np.ix_(index, index)]


def player_distances(space: pd.DataFrame, roles, penalty: float = ROLE_PENALTY) -> np.ndarray:
    """Distance between every pair of players: stats distance + role penalty.

    space: the whitened z-scores from distance_space(); roles: each player's role.
    Returns an n x n matrix; the diagonal (a player and himself) is 0.
    """
    values = space.to_numpy(dtype=float)
    squared = (values ** 2).sum(axis=1)
    stats_d2 = np.maximum(squared[:, None] + squared[None, :] - 2 * values @ values.T, 0)
    d2 = stats_d2 + (penalty * role_gap_matrix(roles)) ** 2
    np.fill_diagonal(d2, 0)
    return np.sqrt(d2)


def pair_distances(distances: np.ndarray) -> np.ndarray:
    """Every pair's distance once, sorted: the reference for similarity scores."""
    upper = np.triu_indices(len(distances), k=1)
    return np.sort(distances[upper])


if __name__ == "__main__":
    # Quick look: show each profile's z-scores for the first 3 players.
    for name in FEATURE_SETS:
        players, features = load_profile(name)
        z = standardize(players, features)
        print(f"\n{name}: {len(players)} players, {len(features)} features")
        print(z.head(3).round(2).set_index(players["Player"].head(3)).to_string())
