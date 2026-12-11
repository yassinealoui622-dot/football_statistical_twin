# Football statistical twin finder

**Which players have the closest statistical profile to a given player?**
This project answers that question for the top 5 European leagues. For any of
1,996 player-seasons (2024/25 and 2025/26, 900+ minutes), it finds the 3
closest "statistical twins", gives each a similarity score, and explains which
stats make them alike and which set them apart.

**[Open the interactive report](https://yassinealoui622-dot.github.io/football_statistical_twin/)**

![Player file: Harry Kane and his closest matches](docs/images/player_file.png)

## Highlights

- **End-to-end pipeline:** a browser scraper collects 77 stats per player from
  Sofascore. Python scripts then clean them, convert them to per-90 values
  (with non-penalty goals and xG) and add positional indicators.
- **Role classification:** a logistic-regression classifier gives every
  outfield player one of 7 roles. It is constrained by his broad position and
  is 87% accurate in 5-fold cross-validation.
- **Similarity search:** k-nearest neighbours on standardized, role-specific
  stats. The distance is a 50/50 blend of Euclidean and Mahalanobis distance
  (Ledoit-Wolf covariance), so correlated stats are not counted twice. A
  tunable same-role penalty raises the share of same-role twins, for example
  from 30% to 62% for box-to-box midfielders.
- **Interactive report:** a self-contained HTML page with player files, radar
  charts, a similarity map (PCA) and a page to compare any two players on 49
  metrics. It was checked against the Python program on thousands of cases
  and shows exactly the same twins and scores.

**Stack:** Python 3.9 (pandas, NumPy, scikit-learn), vanilla JavaScript, HTML/CSS.

## Quick start

```bash
pip install -r requirements.txt

python src/clean.py          # clean and filter
python src/per90.py          # convert to per 90
python src/assign_roles.py   # give every player a role
python src/twins.py "pedri"  # find Pedri's twins
```

More examples:

```bash
python src/twins.py "muriqi" --profile all-round
python src/twins.py "oblak" --top 5
python src/twins.py "pedri" --season 2024/25
python src/twins.py "hakimi" --role-penalty 0
```

Names don't need accents or capitals: `mbappe` finds Kylian Mbappé. Without
`--season`, the player's latest season is used.

Example output:

```
1. Frenkie de Jong (FC Barcelona) - 90% similar
   Most alike                              Pedri        de Jong
   Accurate crosses /90                     0.21           0.22
   Aerial duels won /90                     0.43           0.44
   Non-penalty xG /90                       0.07           0.06

   Biggest differences                     Pedri        de Jong
   Succ. dribbles /90                       1.62           0.27   ▼ lower
   Possession lost /90                     11.40           6.71   ▼ lower
   Key passes /90                           2.73           1.92   ▼ lower
```

- **Similarity %**: how close the pair is compared with every other pair of
  players. 90% means these two are closer than 90% of all pairs.
- **Most alike / Biggest differences**: the 3 stats with the smallest and
  largest gaps, with both players' real per-90 values.

## Interactive report

`report/twin_report.html` works offline in any browser. It has two pages:

- **Player file:** the player's 3 closest matches, a head-to-head radar, a stat
  sheet with percentiles, and a map of the players around him.
- **Compare two players:** any two players side by side, with their similarity
  and every metric, grouped by area or sorted by biggest gap.

![Compare two players: Pedri and Frenkie de Jong](docs/images/compare.png)

To rebuild it after changing the data or the algorithm:

```bash
python src/build_report_data.py
```

## How it works

| Stage | File | What it does |
|---|---|---|
| 1. Collect | `scraper/collector.js`, `src/import_sofascore.py` | Top 200 players per league by rating (900+ min), 77 stats, one file per season |
| 2. Clean | `src/clean.py` | Seasons stacked, numbers only, duplicates removed, 900+ minutes, goalkeepers split off |
| 3. Per 90 | `src/per90.py` | Totals to per-90, penalties removed, ratios and positional indicators added |
| 4. Roles | `src/assign_roles.py` | Sofascore positions where known, logistic regression otherwise |
| 5. Features | `src/features.py` | One stat profile per role (7 outfield roles + goalkeeper) plus `all-round` |
| 6. Distance | `src/features.py` | Z-scores, Mahalanobis blend, same-role penalty |
| 7. Rank and explain | `src/twins.py` | k-NN, similarity score, most alike / most different stats |

### Why a Mahalanobis blend

Plain Euclidean distance counts every stat equally, even when two stats measure
the same thing. Shots and xG have a correlation of 0.88, so "shoots a lot" was
counted twice. Mahalanobis distance learns how stats move together and
discounts that. Used alone, it also weakens each role's typical pattern, so the
project blends the two 50/50 (`MAHALANOBIS_STRENGTH = 0.5`).

### Where he plays, and the same-role preference

Without positional data, a full-back who crosses and dribbles a lot looks like a
winger. Two additions address this:

- **Positional indicators**, added to every outfield profile: the share of
  accurate passes made in the opposition half (how high he plays), crosses as a
  share of passes (how wide), and offsides per 90 (how often he is on the last
  line).
- **Same-role penalty:** distance becomes
  `sqrt(stats_distance² + (penalty × gap)²)`, where gap is 0 for the same role,
  0.5 for a neighbouring role and 1 otherwise. Two random players are about 4.4
  apart, so the default of 1.5 is a nudge, not a wall.

Share of twins with the same role (%), 1,787 outfield player-seasons:

| Penalty | CB | FB | DM | B2B | AM | W | ST |
|---|---|---|---|---|---|---|---|
| Off (0) | 92 | 47 | 57 | 30 | 39 | 53 | 70 |
| Light (1) | 94 | 58 | 66 | 47 | 46 | 61 | 74 |
| **Medium (1.5, default)** | 96 | 68 | 74 | 62 | 55 | 67 | 78 |
| Strong (3) | 100 | 95 | 95 | 93 | 85 | 92 | 90 |

### Roles

Sofascore's detailed positions give the role directly when a player is listed
under exactly one. For players listed under several, or not listed at all, a
logistic-regression classifier trained on the listed players picks the most
likely role allowed by his broad position (a defender can't become a winger).
About 30% of roles are estimated this way, and the report marks them.

## Data

| File | Content |
|---|---|
| `data/raw/top5_leagues_<season>_sofascore_stats.csv` | One file per season: 1,000 players (top 200 per league), 84 columns |
| `data/raw/top5_leagues_all_seasons_sofascore_stats.csv` | Both seasons in one file, with a `Season` column |
| `data/raw/sofascore_detailed_positions_2025-26.csv` | Detailed positions, used to train the role classifier |
| `data/processed/` | Output of the pipeline (clean, per-90, roles) |

Each player-season is a separate row, so a player's twin can be his own other
season. 504 outfield players appear in both seasons, and for 15% of their
seasons the closest twin is their own other season. Players who moved between
two of the leagues mid-season keep the row with more minutes.

**Data source:** all statistics come from [Sofascore](https://www.sofascore.com).
They are used here for a non-commercial, educational project, and all rights
remain with Sofascore.

## Adding a season

1. On a league's Sofascore page (Stats > Detailed, desktop width), paste
   `scraper/collector.js` into the browser console and run `SC.season('23/24')`.
   It collects all five leagues, can resume after an interruption, and
   downloads two files per league.
2. Run `python src/import_sofascore.py 2023/24 ~/Downloads`.
3. Add the new file to `SEASONS` in `src/clean.py` and re-run the pipeline.

Sofascore has xG only from 2022/23 onwards and no xA in its detailed table.
"Blocks made (defensive)" is missing for 2024/25, so it is left out of the
model.

## Settings

| Setting | File | Effect |
|---|---|---|
| `MIN_MINUTES` | `clean.py` | Minutes filter (900) |
| `FEATURE_SETS` | `features.py` | Stats used by each profile |
| `WEIGHTS` | `features.py` | Make a stat count more, e.g. `{"Non-penalty xG p90": 2.0}` |
| `MAHALANOBIS_STRENGTH` | `features.py` | 0 = Euclidean, 1 = full Mahalanobis (0.5) |
| `ROLE_PENALTY`, `NEIGHBOUR_ROLES` | `features.py` | Same-role preference (1.5) and neighbouring roles |
| `DEFAULT_TOP`, `STATS_TO_EXPLAIN` | `twins.py` | Number of twins and of explained stats (3) |

## Limits

- Only the top 200 players per league by average rating are included.
- Two seasons so far. Earlier seasons are possible back to 2022/23, the first
  with xG.
- Without heatmaps, positional information is approximated from pass and
  cross shares.

## Documentation

Detailed documentation, in French, is in [`docs/`](docs/):

- [Project report](docs/Statistical_Twin_Finder_dossier_du_projet.pdf): the
  approach, every decision and the results.
- [Technical documentation](docs/Statistical_Twin_Finder_documentation_technique.pdf):
  the code, every function, and how the modules fit together.

## License

Code released under the [MIT License](LICENSE). The data belongs to Sofascore.
