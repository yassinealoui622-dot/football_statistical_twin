"""Give every outfield player one of seven roles.

Roles: Centre-back, Full-back, Defensive midfielder, Box-to-box midfielder,
Attacking midfielder, Winger, Striker.

Where the roles come from
    Sofascore lists players by detailed position (centre defender, left
    defender, defensive midfielder, ...). These lists describe the player, not
    one season, so the same list applies to each of his seasons. Those lists cover about two thirds
    of our players, and many players appear under several positions.

How the gaps are filled (a small machine-learning step)
    A logistic-regression classifier learns what each role looks like in the
    stats (per 90 and rates, scaled to z-scores). It is trained on every
    player Sofascore lists; a player listed under 2 roles counts half for each.
    Then:
      - a player listed under several roles gets the most likely of THOSE roles
      - a player not listed gets the most likely role that fits his broad
        Sofascore position (a defender can only become a centre-back or a
        full-back, and so on)

Run after per90.py:
    python src/assign_roles.py
It writes data/processed/roles.csv and prints how accurate the classifier is.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

PROJECT_DIR = Path(__file__).resolve().parent.parent
PER90_FILE = PROJECT_DIR / "data" / "processed" / "outfield_per90.csv"
POSITIONS_FILE = PROJECT_DIR / "data" / "raw" / "sofascore_detailed_positions_2025-26.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "roles.csv"

ROLES = ["Centre-back", "Full-back", "Defensive midfielder", "Box-to-box midfielder",
         "Attacking midfielder", "Winger", "Striker"]

# Sofascore detailed position -> our role
SOFASCORE_TO_ROLE = {
    "Centre defender": "Centre-back",
    "Left defender": "Full-back",
    "Right defender": "Full-back",
    "Defensive midfielder": "Defensive midfielder",
    "Centre midfielder": "Box-to-box midfielder",
    "Attacking midfielder": "Attacking midfielder",
    "Left midfielder": "Winger",
    "Right midfielder": "Winger",
    "Left winger": "Winger",
    "Right winger": "Winger",
    "Striker": "Striker",
}

# Roles a player can get from his broad Sofascore position, when he is not listed.
ALLOWED = {
    "Defender": ["Centre-back", "Full-back"],
    "Midfielder": ["Defensive midfielder", "Box-to-box midfielder", "Attacking midfielder", "Winger", "Full-back"],
    "Attacker": ["Striker", "Winger", "Attacking midfielder"],
}

ID_COLUMNS = ["Player", "Team", "League", "Position", "sofascore_id", "reep_id", "Season", "uid", "Minutes played"]


def load() -> tuple[pd.DataFrame, np.ndarray]:
    """Players, their Sofascore roles (a list, maybe empty) and a z-scored stat matrix."""
    df = pd.read_csv(PER90_FILE, dtype={"sofascore_id": str, "reep_id": str})
    listed = pd.read_csv(POSITIONS_FILE, dtype=str)
    roles = {str(pid): sorted({SOFASCORE_TO_ROLE[p] for p in str(positions).split("|")})
             for pid, positions in zip(listed["sofascore_id"], listed["positions"])}
    df["sofascore_roles"] = df["sofascore_id"].map(lambda i: roles.get(i, []))
    stats = df.drop(columns=ID_COLUMNS + ["sofascore_roles"]).astype(float)
    z = ((stats - stats.mean()) / pd.Series(stats.std()).replace(0, 1)).to_numpy()
    return df, z


def training_rows(df: pd.DataFrame, rows: list[int]) -> tuple[list[int], list[str], list[float]]:
    """Expand players into (row, role, weight): a player with k roles counts 1/k for each."""
    X, y, w = [], [], []
    for r in rows:
        roles = df.at[r, "sofascore_roles"]
        for role in roles:
            X.append(r)
            y.append(role)
            w.append(1 / len(roles))
    return X, y, w


def fit(z: np.ndarray, X: list[int], y: list[str], w: list[float]) -> LogisticRegression:
    model = LogisticRegression(max_iter=2000, C=0.5)
    model.fit(z[X], y, sample_weight=w)
    return model


def best_role(model: LogisticRegression, z_row: np.ndarray, allowed: list[str]) -> tuple[str, float]:
    """The most likely role among the allowed ones, with its probability (rescaled to the allowed set)."""
    probs = dict(zip(model.classes_, model.predict_proba(z_row.reshape(1, -1))[0]))
    options = {r: probs.get(r, 0.0) for r in allowed}
    total = sum(options.values()) or 1.0
    role = max(options, key=lambda r: options[r])
    return role, options[role] / total


def check_accuracy(df: pd.DataFrame, z: np.ndarray) -> float:
    """5-fold test on players with exactly ONE Sofascore role: hide the role, predict it."""
    single = [r for r in range(len(df)) if len(df.at[r, "sofascore_roles"]) == 1]
    labels = [df.at[r, "sofascore_roles"][0] for r in single]
    listed = [r for r in range(len(df)) if df.at[r, "sofascore_roles"]]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    correct = 0
    for train_idx, test_idx in folds.split(single, labels):
        test_players = {single[i] for i in test_idx}
        model = fit(z, *training_rows(df, [r for r in listed if r not in test_players]))
        for i in test_idx:
            r = single[i]
            role, _ = best_role(model, z[r], ALLOWED[str(df.at[r, "Position"])])
            correct += role == labels[i]
    return correct / len(single)


def main() -> None:
    df, z = load()
    accuracy = check_accuracy(df, z)

    listed = [r for r in range(len(df)) if df.at[r, "sofascore_roles"]]
    model = fit(z, *training_rows(df, listed))

    out = []
    for r in range(len(df)):
        roles = df.at[r, "sofascore_roles"]
        if len(roles) == 1:
            role, conf, source = roles[0], 1.0, "Sofascore"
        elif roles:
            role, conf = best_role(model, z[r], roles)
            source = "Sofascore (main role chosen by model)"
        else:
            role, conf = best_role(model, z[r], ALLOWED[str(df.at[r, "Position"])])
            source = "Model"
        out.append({"uid": df.at[r, "uid"], "sofascore_id": df.at[r, "sofascore_id"],
                    "Season": df.at[r, "Season"], "Player": df.at[r, "Player"],
                    "Position": df.at[r, "Position"], "Role": role,
                    "role_source": source, "role_confidence": round(conf, 2)})

    result = pd.DataFrame(out)
    result.to_csv(OUTPUT_FILE, index=False)
    print(f"Classifier accuracy on players with one known role (5-fold test): {accuracy:.0%}")
    print(result["role_source"].value_counts().to_string())
    print()
    print(result["Role"].value_counts().reindex(ROLES).to_string())
    print(f"\nSaved {OUTPUT_FILE.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
