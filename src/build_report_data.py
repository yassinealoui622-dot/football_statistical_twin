"""Build the data behind the twin report page (report/twin_report.html).

For every player it stores:
  - the stats shown in the report (per 90 where it makes sense), with a list
    of areas for each role (centre-back, full-back, ..., striker, goalkeeper)
  - his top 3 twins for each profile, computed with the same code as twins.py
    (the page uses the profile of his role by default)

Run it after clean.py, per90.py and assign_roles.py:
    python src/build_report_data.py
It writes report/report_data.json and the finished page, report/twin_report.html
(open that file in any browser).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import (FEATURE_SETS, NEIGHBOUR_ROLES, ROLE_PENALTY, ROLE_PENALTY_LEVELS, ROLE_PROFILE,
                      distance_space, load_profile, pair_distances, player_distances, standardize,
                      whitening_matrix)
from clean import SEASONS, load_raw
from twins import similarity_scores

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_DIR / "report" / "report_data.json"
TEMPLATE_FILE = PROJECT_DIR / "report" / "template.html"
ROLES_FILE = PROJECT_DIR / "data" / "processed" / "roles.csv"
PAGE_FILE = PROJECT_DIR / "report" / "twin_report.html"
TOP = 3

# --- What the report shows --------------------------------------------------
# Each stat: (label, how to compute it, unit, lower_is_better)
# "p90" = per 90 minutes, "%" = a rate, "ratio" = a plain ratio, "n" = a count.

def p90(column):
    return lambda d: d[column] / d["Minutes played"] * 90


def rate(column):
    return lambda d: d[column]


def ratio(top, bottom):
    return lambda d: (d[top] / d[bottom]).where(d[bottom] != 0, 0)


def p90_sum(*columns):
    return lambda d: sum(d[c] for c in columns) / d["Minutes played"] * 90


def npxg(d):
    return (d["Expected goals (xG)"] - 0.76 * d["Penalties taken"]).clip(lower=0)


# Every outfield stat the report can show: label -> (compute, unit, lower_is_better)
OUTFIELD_STATS = {
    # shooting
    "Shots": (p90("Total shots"), "p90", False),
    "Shots on target": (p90("Shots on target"), "p90", False),
    "Shot accuracy": (lambda d: 100 * ratio("Shots on target", "Total shots")(d), "%", False),
    "Non-penalty xG": (lambda d: npxg(d) / d["Minutes played"] * 90, "p90", False),
    "Non-penalty goals": (lambda d: (d["Goals"] - d["Penalty goals"]) / d["Minutes played"] * 90, "p90", False),
    "Goals minus xG": (lambda d: ((d["Goals"] - d["Penalty goals"]) - npxg(d)) / d["Minutes played"] * 90, "p90", False),
    "xG per shot": (ratio("Expected goals (xG)", "Total shots"), "ratio", False),
    "Goal conversion": (rate("Goal conversion %"), "%", False),
    "Big chances missed": (p90("Big chances missed"), "p90", True),
    "Goals from outside the box": (p90("Goals from outside the box"), "p90", False),
    "Headed goals": (p90("Headed goals"), "p90", False),
    "Goals inside the box (share)": (ratio("Goals from inside the box", "Goals"), "share", False),
    "Headed goals (share)": (ratio("Headed goals", "Goals"), "share", False),
    "Goals outside the box (share)": (ratio("Goals from outside the box", "Goals"), "share", False),
    # creating
    "Key passes": (p90("Key passes"), "p90", False),
    "Big chances created": (p90("Big chances created"), "p90", False),
    "Assists": (p90("Assists"), "p90", False),
    "Accurate crosses": (p90("Accurate crosses"), "p90", False),
    "Cross accuracy": (rate("Accurate crosses %"), "%", False),
    # passing
    "Passes": (p90("Total passes"), "p90", False),
    "Pass accuracy": (rate("Accurate passes %"), "%", False),
    "Own-half passes": (p90("Passes in own half (acc.)"), "p90", False),
    "Opposition-half passes": (p90("Passes in opposition half (acc.)"), "p90", False),
    "Final-third passes": (p90("Accurate final third passes"), "p90", False),
    "Accurate long balls": (p90("Long balls (accurate)"), "p90", False),
    "Long ball accuracy": (rate("Accurate long balls %"), "%", False),
    # carrying
    "Successful dribbles": (p90("Succ. dribbles"), "p90", False),
    "Dribble success": (rate("Successful dribbles %"), "%", False),
    "Fouls won": (p90("Was fouled"), "p90", False),
    "Possession lost": (p90("Possession lost"), "p90", True),
    "Dispossessed": (p90("Dispossessed"), "p90", True),
    "Offsides": (p90("Offsides"), "p90", True),
    # where he plays (stand-ins for positional data, see per90.py)
    "Opp-half pass share": (lambda d: 100 * ratio("Passes in opposition half (acc.)", "_half_passes")(
        d.assign(_half_passes=d["Passes in opposition half (acc.)"] + d["Passes in own half (acc.)"])), "%", False),
    "Cross share of passes": (lambda d: 100 * ratio("Accurate crosses", "Total passes")(d), "%", False),
    # defending
    "Tackles": (p90("Tackles"), "p90", False),
    "Interceptions": (p90("Interceptions"), "p90", False),
    "Clearances": (p90("Clearances"), "p90", False),
    "Dribbled past": (p90("Dribbled past"), "p90", True),
    "Errors leading to a shot": (p90("Errors leading to shot"), "p90", True),
    "Errors leading to a goal": (p90("Errors leading to goal"), "p90", True),
    "Penalties committed": (p90("Penalties committed"), "p90", True),
    # duels
    "Ground duels won": (p90("Ground duels (won)"), "p90", False),
    "Ground duel win rate": (rate("Ground duels won %"), "%", False),
    "Aerial duels won": (p90("Aerial duels won"), "p90", False),
    "Aerial duel win rate": (rate("Aerial duels won %"), "%", False),
    "Overall duel win rate": (rate("Total duels won %"), "%", False),
    # discipline
    "Fouls committed": (p90("Fouls"), "p90", True),
    "Yellow cards": (p90("Yellow cards"), "p90", True),
    "Red cards": (p90_sum("Red cards"), "p90", True),
}

# Which stats each role's report shows, area by area.
ROLE_AREAS = {
    "Centre-back": {
        "Defending": ["Tackles", "Interceptions", "Clearances", "Dribbled past",
                      "Errors leading to a shot", "Errors leading to a goal", "Penalties committed"],
        "Duels": ["Aerial duels won", "Aerial duel win rate", "Ground duels won", "Ground duel win rate",
                  "Overall duel win rate"],
        "Build-up": ["Passes", "Pass accuracy", "Own-half passes", "Opposition-half passes",
                     "Accurate long balls", "Long ball accuracy"],
        "Set pieces": ["Headed goals"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
        "Discipline": ["Fouls committed", "Yellow cards", "Red cards"],
    },
    "Full-back": {
        "Defending": ["Tackles", "Interceptions", "Dribbled past", "Clearances"],
        "Duels": ["Ground duels won", "Ground duel win rate", "Aerial duels won", "Aerial duel win rate"],
        "Going forward": ["Accurate crosses", "Cross accuracy", "Key passes", "Big chances created",
                          "Assists", "Successful dribbles", "Final-third passes"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
        "Build-up": ["Passes", "Pass accuracy", "Opposition-half passes", "Possession lost"],
        "Discipline": ["Fouls committed", "Yellow cards"],
    },
    "Defensive midfielder": {
        "Winning the ball": ["Tackles", "Interceptions", "Ground duels won", "Ground duel win rate",
                             "Aerial duels won", "Dribbled past"],
        "Distribution": ["Passes", "Pass accuracy", "Own-half passes", "Opposition-half passes",
                         "Accurate long balls", "Long ball accuracy"],
        "Keeping the ball": ["Possession lost", "Dispossessed", "Fouls won"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
        "Discipline": ["Fouls committed", "Yellow cards"],
    },
    "Box-to-box midfielder": {
        "Passing and progression": ["Passes", "Pass accuracy", "Opposition-half passes",
                                    "Final-third passes", "Accurate long balls"],
        "Winning the ball": ["Tackles", "Interceptions", "Ground duels won", "Aerial duels won"],
        "Ball carrying": ["Successful dribbles", "Dribble success", "Fouls won", "Possession lost"],
        "Goal contribution": ["Shots", "Non-penalty xG", "Non-penalty goals", "Key passes", "Assists",
                              "Big chances created"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
        "Discipline": ["Fouls committed", "Yellow cards"],
    },
    "Attacking midfielder": {
        "Creating": ["Key passes", "Big chances created", "Assists", "Final-third passes", "Accurate crosses"],
        "Goal threat": ["Shots", "Non-penalty xG", "Non-penalty goals", "Goals from outside the box",
                        "xG per shot"],
        "Ball carrying": ["Successful dribbles", "Dribble success", "Fouls won", "Possession lost", "Dispossessed"],
        "Passing": ["Passes", "Pass accuracy", "Opposition-half passes"],
        "Pressing": ["Tackles", "Interceptions"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
    },
    "Winger": {
        "Ball carrying": ["Successful dribbles", "Dribble success", "Fouls won", "Possession lost", "Dispossessed"],
        "Creating": ["Key passes", "Big chances created", "Assists", "Accurate crosses", "Cross accuracy"],
        "Goal threat": ["Shots", "Non-penalty xG", "Non-penalty goals", "xG per shot", "Goals minus xG",
                        "Big chances missed"],
        "Defensive work": ["Tackles", "Interceptions", "Ground duels won", "Dribbled past"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
    },
    "Striker": {
        "Finishing": ["Non-penalty goals", "Non-penalty xG", "Goals minus xG", "Shots", "Shot accuracy",
                      "xG per shot", "Goal conversion", "Big chances missed"],
        "Shot profile": ["Goals inside the box (share)", "Headed goals (share)", "Goals outside the box (share)"],
        "Link-up play": ["Key passes", "Big chances created", "Assists", "Passes", "Pass accuracy",
                         "Possession lost"],
        "Physical": ["Aerial duels won", "Aerial duel win rate", "Ground duels won", "Fouls won"],
        "Pressing": ["Tackles", "Interceptions"],
        "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
    },
}

GOALKEEPER_STATS = {
    "Saves": (p90("Total saves"), "p90", False),
    "Save rate": (lambda d: 100 * d["Total saves"] / (d["Total saves"] + d["Goals conceded inside the box"] + d["Goals conceded outside the box"]), "%", False),
    "Goals conceded": (p90_sum("Goals conceded inside the box", "Goals conceded outside the box"), "p90", True),
    "Saves inside the box": (p90("Saves from inside box"), "p90", False),
    "Penalties saved": (rate("Penalties saved"), "n", False),
    "High claims": (p90("High claims"), "p90", False),
    "Punches": (p90("Punches"), "p90", False),
    "Runs out": (p90("Runs out"), "p90", False),
    "Successful runs out": (ratio("Successful runs out", "Runs out"), "share", False),
    "Crosses not claimed": (p90("Crosses not claimed"), "p90", True),
    "Passes": (p90("Total passes"), "p90", False),
    "Pass accuracy": (rate("Accurate passes %"), "%", False),
    "Accurate long balls": (p90("Long balls (accurate)"), "p90", False),
    "Long ball accuracy": (rate("Accurate long balls %"), "%", False),
    "Errors leading to a shot": (rate("Errors leading to shot"), "n", True),
    "Errors leading to a goal": (rate("Errors leading to goal"), "n", True),
}

GOALKEEPER_AREAS = {
    "Goalkeeper": {
        "Shot-stopping": ["Saves", "Save rate", "Goals conceded", "Saves inside the box", "Penalties saved"],
        "Commanding the box": ["High claims", "Punches", "Runs out", "Successful runs out", "Crosses not claimed"],
        "Distribution": ["Passes", "Pass accuracy", "Accurate long balls", "Long ball accuracy"],
        "Errors": ["Errors leading to a shot", "Errors leading to a goal"],
    },
}

# Every stat grouped by area, for the "compare two players" page.
OUTFIELD_GROUPS = {
    "Shooting": ["Shots", "Shots on target", "Shot accuracy", "Non-penalty xG", "Non-penalty goals",
                 "Goals minus xG", "xG per shot", "Goal conversion", "Big chances missed",
                 "Goals from outside the box", "Headed goals", "Goals inside the box (share)",
                 "Headed goals (share)", "Goals outside the box (share)"],
    "Creating": ["Key passes", "Big chances created", "Assists", "Accurate crosses", "Cross accuracy"],
    "Passing": ["Passes", "Pass accuracy", "Own-half passes", "Opposition-half passes", "Final-third passes",
                "Accurate long balls", "Long ball accuracy"],
    "Ball carrying": ["Successful dribbles", "Dribble success", "Fouls won", "Possession lost", "Dispossessed"],
    "Where he plays": ["Opp-half pass share", "Cross share of passes", "Offsides"],
    "Defending": ["Tackles", "Interceptions", "Clearances", "Dribbled past",
                  "Errors leading to a shot", "Errors leading to a goal", "Penalties committed"],
    "Duels": ["Ground duels won", "Ground duel win rate", "Aerial duels won", "Aerial duel win rate",
              "Overall duel win rate"],
    "Discipline": ["Fouls committed", "Yellow cards", "Red cards"],
}
GOALKEEPER_GROUPS = {
    "Shot-stopping": ["Saves", "Save rate", "Goals conceded", "Saves inside the box", "Penalties saved"],
    "Commanding the box": ["High claims", "Punches", "Runs out", "Successful runs out", "Crosses not claimed"],
    "Distribution": ["Passes", "Pass accuracy", "Accurate long balls", "Long ball accuracy"],
    "Errors": ["Errors leading to a shot", "Errors leading to a goal"],
}

# Readable names for the twin-search features (used in "most alike" chips).
FEATURE_LABELS = {
    "Total shots p90": "Shots", "Non-penalty xG p90": "Non-penalty xG",
    "Key passes p90": "Key passes", "Big chances created p90": "Big chances created",
    "Accurate crosses p90": "Accurate crosses", "Succ. dribbles p90": "Successful dribbles",
    "Possession lost p90": "Possession lost", "Total passes p90": "Passes",
    "Aerial duels won p90": "Aerial duels won", "Ground duels (won) p90": "Ground duels won",
    "Tackles p90": "Tackles", "xG per shot": "xG per shot",
    "Non-penalty goals p90": "Non-penalty goals", "Total saves p90": "Saves",
    "Saves from inside box p90": "Saves inside the box", "Punches p90": "Punches",
    "High claims p90": "High claims", "Runs out p90": "Runs out",
    "Long balls (accurate) p90": "Accurate long balls",
    "Accurate long balls %": "Long ball accuracy",
    "Interceptions p90": "Interceptions", "Clearances p90": "Clearances",
    "Dribbled past p90": "Dribbled past",
    "Aerial duels won %": "Aerial duel win rate", "Accurate passes %": "Pass accuracy",
    "Passes in opposition half (acc.) p90": "Opposition-half passes",
    "Accurate final third passes p90": "Final-third passes", "Was fouled p90": "Fouls won",
    "Ground duels won %": "Ground duel win rate", "Accurate crosses %": "Cross accuracy",
    "Assists p90": "Assists", "Successful dribbles %": "Dribble success",
    "Goals minus xG p90": "Goals minus xG", "Shot accuracy": "Shot accuracy",
    "Headed goal share": "Headed goals (share)",
    "Opp-half pass share": "Opp-half pass share", "Cross share": "Cross share of passes",
    "Offsides p90": "Offsides",
}


def stat_table(raw: pd.DataFrame, catalog: dict, layouts: dict) -> tuple[list, np.ndarray, dict]:
    """Compute every stat in the catalog for every player.

    Returns the stat list, a value matrix (players x stats) and, for each
    position, its areas as [area name, [stat indices]].
    """
    labels = list(catalog)
    stats, columns = [], []
    for label in labels:
        compute, unit, lower = catalog[label]
        values = pd.Series(compute(raw), index=raw.index).replace([np.inf, -np.inf], np.nan).fillna(0)
        stats.append({"label": label, "unit": unit, "lowerIsBetter": lower})
        columns.append(values.to_numpy(dtype=float))
    areas = {pos: [[area, [labels.index(s) for s in names]] for area, names in layout.items()]
             for pos, layout in layouts.items()}
    return stats, np.column_stack(columns), areas


def twins_for_profile(profile: str, penalty: float, index: dict) -> dict:
    """Top-3 twins for every player in one profile, exactly as twins.py finds them.

    Stored compactly as [twin, similarity, twin, similarity, ...], where twin is
    the twin's position in the page's player list (index: uid -> position).
    The page works out which stats are most alike / different from the z-scores
    it already has, the same way twins.explain does.
    """
    df, features = load_profile(profile)
    z = standardize(df, features)
    space = distance_space(z)          # whitened: measure distance (as twins.py)
    distances = player_distances(space, df["Role"], penalty)
    all_pairs = pair_distances(distances)

    result = {}
    for row in range(len(df)):
        order = np.argsort(distances[row], kind="stable")
        twin_rows = order[order != row][:TOP]
        scores = similarity_scores(all_pairs, distances[row, twin_rows]).round(0).astype(int)
        packed = []
        for twin_row, score in zip(twin_rows, scores):
            packed += [index[str(df.at[int(twin_row), "uid"])], int(score)]
        result[str(index[str(df.at[row, "uid"])])] = packed
    return result


def map_for_profile(profile: str, index: dict) -> dict:
    """Data for the similarity map of one profile.

    - z: every player's z-scores
    - w: the whitening matrix; distance between two players = |(z_a - z_b) w|,
      exactly the distance the twin search uses (see features.distance_space)
    - axes: the two directions in which players differ most (principal
      components), with the stats that pull each way, used to place points
      around the centre so similar differences end up on the same side
    - quantiles: for each same-role preference level, the distances at every
      percentile of all player pairs (role penalty included), used for the
      similarity rings and the similarity shown on hover
    The page adds the role penalty itself: sqrt(d^2 + (penalty * gap)^2).
    """
    df, features = load_profile(profile)
    z = standardize(df, features)
    values = z.to_numpy(dtype=float)

    # Principal directions of the z-scores (no extra library needed).
    centred = values - values.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axes = []
    for k in range(2):
        loading = vt[k]
        if loading[np.argmax(np.abs(loading))] < 0:  # make the biggest weight point "positive"
            loading = -loading
        order = np.argsort(loading)
        names = [FEATURE_LABELS.get(features[j], features[j]) for j in range(len(features))]
        axes.append({
            "w": [round(float(x), 4) for x in loading],
            "plus": [names[j] for j in order[::-1][:2]],
            "minus": [names[j] for j in order[:2]],
        })

    w = whitening_matrix(z)
    space = distance_space(z)
    quantiles = {}
    for level, penalty in ROLE_PENALTY_LEVELS.items():
        all_pairs = pair_distances(player_distances(space, df["Role"], penalty))
        quantiles[level] = [round(float(q), 4) for q in np.quantile(all_pairs, np.linspace(0, 1, 101))]

    return {
        # z-scores in the page's player order (position i = player i)
        "z": [[round(float(x), 6) for x in values[i]]
              for i in sorted(range(len(df)), key=lambda i: index[str(df.at[i, "uid"])])],
        "w": [[round(float(x), 7) for x in row] for row in w],
        "axes": axes,
        "quantiles": quantiles,
    }


def build_group(raw: pd.DataFrame, ids: set, catalog: dict, layouts: dict, profiles: list[str],
                stat_groups: dict) -> dict:
    """Package one group (outfield players or goalkeepers) for the page."""
    grouped = [label for labels in stat_groups.values() for label in labels]
    assert sorted(grouped) == sorted(catalog), "every stat must be in exactly one area"
    group = pd.DataFrame(raw.loc[raw["uid"].isin(list(ids))])
    # same rule as clean.py: one row per player-season, the one with most minutes
    group = (group.sort_values("Minutes played", ascending=False, kind="stable")
                  .drop_duplicates("uid").sort_index().reset_index(drop=True))
    roles = pd.read_csv(ROLES_FILE, dtype={"sofascore_id": str}).set_index("uid").to_dict("index")
    index = {str(u): i for i, u in enumerate(group["uid"])}   # uid -> position in the player list
    stats, values, areas = stat_table(group, catalog, layouts)
    players = []
    for i, row in group.iterrows():
        players.append({
            "id": str(row["uid"]),            # one id per player-season
            "pid": str(row["sofascore_id"]),  # Sofascore's player id (same in every season)
            "season": str(row["Season"]),
            "name": str(row["Player"]),
            "team": str(row["Team"]),
            "league": str(row["League"]),
            "position": str(row["Position"]),
            "role": str(roles.get(str(row["uid"]), {}).get("Role", "Goalkeeper")),
            "roleSource": str(roles.get(str(row["uid"]), {}).get("role_source", "Sofascore")),
            "roleConfidence": float(roles.get(str(row["uid"]), {}).get("role_confidence", 1.0)),
            "minutes": int(row["Minutes played"]),
            "apps": int(row["Appearances"]),
            "starts": int(row["Started"]),
            "rating": float(row["Average Sofascore Rating"]),
            "goals": int(row["Goals"]),
            "assists": int(row["Assists"]),
            "v": [round(float(x), 3) for x in values[int(str(i))]],
        })
    return {
        "stats": stats,
        "areas": areas,
        "statGroups": [[area, [[st["label"] for st in stats].index(x) for x in names]]
                       for area, names in stat_groups.items()],
        "players": players,
        "roleProfile": {role: prof for role, prof in ROLE_PROFILE.items() if prof in profiles},
        "twins": {level: {p: twins_for_profile(p, penalty, index) for p in profiles}
                  for level, penalty in ROLE_PENALTY_LEVELS.items()},
        "features": {p: [FEATURE_LABELS.get(f, f) for f in FEATURE_SETS[p]] for p in profiles},
        "map": {p: map_for_profile(p, index) for p in profiles},
    }


def main() -> None:
    raw = load_raw(SEASONS)
    outfield, _ = load_profile("all-round")
    goalkeepers, _ = load_profile("goalkeeper")
    data = {
        "seasons": sorted(raw["Season"].unique().tolist(), reverse=True),
        "source": "Sofascore season totals, top 200 players per league (900+ minutes)",
        "penaltyLevels": ROLE_PENALTY_LEVELS,
        "defaultLevel": next(k for k, v in ROLE_PENALTY_LEVELS.items() if v == ROLE_PENALTY),
        "neighbourRoles": [list(pair) for pair in NEIGHBOUR_ROLES],
        "outfield": build_group(raw, set(outfield["uid"]), OUTFIELD_STATS, ROLE_AREAS,
                                [ROLE_PROFILE[r] for r in ROLE_AREAS] + ["all-round"], OUTFIELD_GROUPS),
        "goalkeeper": build_group(raw, set(goalkeepers["uid"]), GOALKEEPER_STATS, GOALKEEPER_AREAS,
                                  ["goalkeeper"], GOALKEEPER_GROUPS),
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    OUTPUT_FILE.write_text(text, encoding="utf-8")
    n = len(data["outfield"]["players"]) + len(data["goalkeeper"]["players"])
    print(f"Saved {OUTPUT_FILE.relative_to(PROJECT_DIR)} ({n} players, {OUTPUT_FILE.stat().st_size // 1024} KB)")

    # Put the data inside the page so it works as one file, even offline.
    # "</" is escaped so a name can never close the <script> tag early.
    page = TEMPLATE_FILE.read_text(encoding="utf-8").replace("__DATA__", text.replace("</", "<\\/"))
    PAGE_FILE.write_text(page, encoding="utf-8")
    print(f"Saved {PAGE_FILE.relative_to(PROJECT_DIR)} - open it in your browser")


if __name__ == "__main__":
    main()
