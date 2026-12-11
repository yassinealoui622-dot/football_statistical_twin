# Statistical twin finder

Find the players whose statistical profile is closest to a chosen player.
The data covers two seasons, 2024/25 and 2025/26: each player is in once per
season, so a player's twin can come from either season (including his own
other season).

## Quick start

```bash
pip install -r requirements.txt

python src/clean.py         # stage 2: clean and filter
python src/per90.py         # stage 3: convert to per 90
python src/assign_roles.py  # give every player a role
python src/twins.py "pedri"
```

More examples:

```bash
python src/twins.py "muriqi" --profile all-round
python src/twins.py "oblak" --top 5
python src/twins.py "pedri" --season 2024/25
```

Names don't need accents or capitals: `mbappe` finds Kylian Mbappé. Without
`--season`, the player's latest season is used.

## Report page

`report/twin_report.html` is an interactive report: type a player's name and it
compares him with his top 3 twins, area by area, with percentile bars. Open the
file in any browser (it works offline). To rebuild it after changing the data
or the algorithm:

```bash
python src/build_report_data.py
```

The "Same-role preference" switch (Off / Light / Medium / Strong) sets the
role penalty described below; Medium is the default and matches `twins.py`.
The page uses exactly the same twins as `twins.py`. `report/template.html` holds
its design; `report/report_data.json` holds the data it shows.

## Adding a season

1. In the Sofascore page of any of the five leagues (desktop width, Stats >
   Detailed), run `scraper/collector.js` in the browser console, then
   `SC.season('23/24')`. It reads the detailed table 6 columns at a time,
   keeps each league's top 200 players by average rating with 900+ minutes,
   saves its progress (so it can resume) and downloads two files per league.
   About 10-15 minutes per league; keep the page visible.
2. `python src/import_sofascore.py 2023/24 ~/Downloads` turns them into
   `data/raw/top5_leagues_2023-24_sofascore_stats.csv`.
3. Add that file to `SEASONS` in `src/clean.py` and re-run the pipeline.

Sofascore has xG only from 2022/23 on, and no xA in its detailed table, so
earlier seasons would lack stats the profiles use. It also has no "Blocks made
(defensive)" for 2024/25, so that stat is left out of the twin search and the
report for every season (it stays in the raw files).

## The data

- `data/raw/top5_leagues_<season>_sofascore_stats.csv`: one file per season,
  all five leagues and all 81 columns, top 200 per league by average rating
  among players with 900+ minutes.
- `data/raw/top5_leagues_all_seasons_sofascore_stats.csv`: every season in
  one file, with a Season column.
- A player who moved between two of the leagues mid-season appears in both;
  `clean.py` keeps the row with more minutes (4 players in 2024/25, e.g.
  Marmoush and Kvaratskhelia). In total: 1,996 player-seasons, 1,787 outfield
  and 209 goalkeepers. 504 outfield players appear in both seasons; for 15% of
  their seasons the closest twin is their own other season.

## Pipeline

| Stage | File | What it does |
|---|---|---|
| 1. Collect data | `scraper/collector.js`, `src/import_sofascore.py`, `data/raw/` | One row per player-season (Sofascore, top 5 leagues, 2024/25 and 2025/26) |
| 2. Clean and filter | `src/clean.py` | Numbers only, no duplicates, 900+ minutes, goalkeepers split off |
| 3. Convert to per 90 | `src/per90.py` | Totals to per-90, penalties removed, ratios added |
| 4. Pick features | `src/assign_roles.py`, `src/features.py` | One feature set per role (7 outfield roles + goalkeeper) plus `all-round` |
| 5. Standardize | `src/features.py` | Z-scores so every stat counts equally |
| 6. Measure distance | `src/features.py`, `src/twins.py` | k-nearest neighbours, using a 50/50 blend of plain and Mahalanobis distance plus a same-role preference |
| 7. Rank and explain | `src/twins.py` | Similarity score plus most alike / most different stats |

## Reading the output

The program shows the **top 3 twins** by default (change it with `--top`).
For each twin:

- **Similarity %** – how close the pair is compared with every other pair of
  players in the data. 90% means these two are closer than 90% of all pairs.
- **Most alike** – the 3 stats where the two players are closest, with both
  players' real per-90 values side by side.
- **Biggest differences** – the 3 stats with the biggest gaps, with both
  values and an arrow: ▲ higher / ▼ lower means the twin is higher or lower
  than the chosen player.

Example:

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

Inside Python, `main("pedri")` returns the list of twin names, e.g.
`['Frenkie de Jong', 'Koke', 'Aleix Febas']`.

## Things to tweak

- `MIN_MINUTES` in `clean.py` – the minutes filter.
- `FEATURE_SETS` in `features.py` – add or remove stats, or make a new profile.
- `DEFAULT_TOP` and `STATS_TO_EXPLAIN` in `twins.py` – how many twins and
  how many alike / different stats to show.
- `MAHALANOBIS_STRENGTH` in `features.py` – 0 = plain distance, 1 = full
  Mahalanobis, 0.5 = the blend used now.
- `WEIGHTS` in `features.py` – make a stat count more, e.g. `{"Non-penalty xG p90": 2.0}`.
- `ROLE_PENALTY` in `features.py` – the same-role preference: 0 = off, 1.5 = now.
  Also `--role-penalty` on the command line, e.g. `python src/twins.py "Hakimi" --role-penalty 0`.
- `NEIGHBOUR_ROLES` in `features.py` – which roles count as neighbours (half penalty).

## Distance: why a Mahalanobis blend

Plain (Euclidean) distance counts every stat equally, even when two stats
measure the same thing: shots and xG move together (correlation 0.88), so
"shoots a lot" was counted twice. Mahalanobis distance learns how stats move
together across all players and discounts that, while an unusual combination
(lots of shots, little xG) counts more. It is computed by "whitening" the
z-scores (`distance_space` in `features.py`) and then using normal distance.

Full Mahalanobis has a side effect: it also shrinks each role's main pattern
(clearances + blocks + aerials for centre-backs), so twins match quirky
combinations more than roles (centre-back twins sharing the role: 92% -> 83%).
The project therefore uses a 50/50 blend (`MAHALANOBIS_STRENGTH = 0.5`):
double counting is reduced and role patterns keep most of their weight
(centre-backs 89%). Set it to 0 for plain distance or 1 for full Mahalanobis.

## Where he plays, and the same-role preference

Without positional data, a full-back who crosses and dribbles a lot looks just
like a winger, so only 24-51% of midfielders', full-backs' and wingers' twins
shared their role. Two changes address this:

- **Where-he-plays features** (`POSITION_FEATURES` in `features.py`, computed in
  `per90.py`), added to every outfield profile: the share of his accurate
  passes made in the opposition half (how high he plays: centre-backs ~0.34,
  strikers ~0.67), crosses as a share of his passes (how wide), and offsides
  per 90 (how often he is on the last line). Sofascore's season heatmaps would
  be better; collecting them takes a separate scraping run.
- **Same-role preference** (`ROLE_PENALTY`): twins can still come from any
  role, but distance becomes `sqrt(stats_distance^2 + (ROLE_PENALTY * gap)^2)`
  with gap 0 for the same role, 0.5 for a neighbouring role, 1 otherwise. Two
  random players are about 4.4 apart, so 1.5 is a nudge, not a wall: the twins
  it picks are on average at most about 5% further apart in pure stats.

Same-role twins (%), both seasons (1,787 outfield player-seasons), by preference level:

| Level (penalty) | CB | FB | DM | B2B | AM | W | ST |
|---|---|---|---|---|---|---|---|
| Off (0) | 92 | 47 | 57 | 30 | 39 | 53 | 70 |
| Light (1) | 94 | 58 | 66 | 47 | 46 | 61 | 74 |
| Medium (1.5, default) | 96 | 68 | 74 | 62 | 55 | 67 | 78 |
| Strong (3) | 100 | 95 | 95 | 93 | 85 | 92 | 90 |

## Roles

Every outfield player has one of seven roles: centre-back, full-back,
defensive midfielder, box-to-box midfielder, attacking midfielder, winger or
striker (goalkeepers stay goalkeepers). `src/assign_roles.py` decides them:

- Sofascore's detailed positions (`data/raw/sofascore_detailed_positions_2025-26.csv`)
  give the role when a player is listed under exactly one (298 players).
- A logistic-regression classifier, trained on the listed players, picks the
  main role for players listed under several (330) and estimates the role of
  players Sofascore doesn't list (266), keeping it consistent with their broad
  position. Tested on players with a known role, it is right 87% of the time.
  It uses every per-90 stat, including the where-he-plays features.

By default a player is described with the stats of **his** role (`FEATURE_SETS`
in `features.py`), but his twins are searched among **all** outfield players,
so a full-back can have a midfielder as his twin. Use `--profile all-round` to
compare everyone on the same 11 stats.

## Limits of the current data

- **1,000 players, one season.** The top 200 per league (by average rating,
  900+ minutes) in the Premier League, La Liga, Serie A, Bundesliga and
  Ligue 1. Twins can come from any of the five leagues. Players outside each
  league's top 200 are not included.
- **The 5/10/15/20-year window needs more seasons.** The code compares
  everyone in the file. Once the raw data holds several seasons, add a
  `season` column, standardize within each season (stage 5), and filter by
  window before stage 6.
- **Some roles are estimated.** About 30% of roles come from the classifier
  rather than Sofascore; the report marks those as "estimated".

## Data

- `data/raw/top5_leagues_2025-26_sofascore_stats.csv` – **the file the
  pipeline uses.** 1,000 players: the top 200 per league (900+ minutes,
  ranked by average Sofascore rating), season totals, with `League`,
  `Position`, `rank` (within the league), `sofascore_id` and `reep_id`. 64 players have
  no `reep_id` because the database has no confident match for them.
- `data/raw/raw_sofascore_top5_leagues.csv` – the same data exactly as collected.
- `data/raw/laliga_2025-26_top50_sofascore_stats.csv` and
  `data/raw/raw_sofascore.csv` – the earlier La Liga top-50 file, kept for
  reference.
