# Serie A Pipeline — DATA CATALOG

*The hand-written sections were last checked against the files on disk on 2026-12-06. The per-file audit at the end
is generated (`python -m scripts.diagnostics.data_catalog_audit`) and says when it was taken.*

> ## The system since the 2026-12 rebuild
>
> The pipeline was rebuilt from scratch in December 2026 on ONE source, ESPN, and is Serie A only. The sections that
> described the system before it (FBref, Sofascore's own feed, Understat, the EPL files, a fallback matrix) were
> removed from this document on 2026-12-06 with the April column audit; `git log -- DATA_CATALOG.md` holds them.
> **None of those scrapers is reachable from this machine** (Sofascore 403, FotMob 401, FBref 403, worldfootball 403,
> Understat maintenance page). Reachable without a key: ESPN, football-data.co.uk, Transfermarkt, Open-Meteo.
>
> **Raw archive** (`scraper/espn_archive.py`, one gzip per object, never re-fetched once final):
>
> | Path | What | Coverage |
> |---|---|---|
> | `data/external/espn/scoreboards/{season}/{yyyymmdd}.json.gz` | every match day's fixtures, scores, status | 2006-07 → |
> | `data/external/espn/summaries/{season}/{event_id}.json.gz` | boxscore, rosters, key events, commentary, officials, shots | stats 2010-11 →, shot coordinates 2012-13 → |
> | `data/external/espn/schedules/{season}/{team_id}.json.gz` | each club's calendar across ALL competitions (congestion) | per archived season |
> | `data/external/espn/athletes/{player_id}.json.gz` | birth date, height, weight, citizenship, position | fetched once per player |
> | `data/external/espn/cups/{season}/{event_id}.json.gz` | the summary (team sheets, minutes, events) of every match a Serie A club plays OUTSIDE the league: Coppa Italia, UEFA cups, Supercoppa, friendlies. Listed from the club schedules above (`espn_archive.cup_events`), fetched once played (`archive_cup_summaries`, `--cups`; the daily ingest keeps this season's; a match ESPN has no summary of is an empty file with `_archive.missing`, so that it is not asked for at every run) | 2010-11 → (2,109 matches on 2026-12-07) |
>
> **Tables built from it** (`scripts/data/build_espn_record.py`; `--refresh` = daily ingest, `--full` = re-parse all).
> They keep the pre-rebuild PATHS so no reader changed; every row carries `source="espn"`.
>
> | Path | Grain | Notes |
> |---|---|---|
> | `data/external/espn/matches.parquet` | one row per ESPN event | the index: ids, kickoff, score, HT, formations, referee, attendance, home/away xG |
> | `data/external/espn/lineups.parquet` | player × match | starters, bench, shirt, formation place. One row per athlete per match (273,497 rows, 0 duplicates). `role` is the feed's flag except in a side listed with more than eleven starters (`espn_record.roster_entries`, see below) |
> | `data/external/espn/players.parquet` | player | directory with profile fields (`has_profile`) |
> | `data/external/espn/cup_lineups.parquet` | player × match outside the league | who started and who was on the bench in a Serie A club's cup ties, European nights and friendlies, with minutes (`build_espn_record.write_cup_lineups`; 1,956 matches with a sheet, 2010-11 →; a match whose summary has no usable sheet is one marker row with no player, so it is not parsed again). Only the Serie A club's side is kept. Read by the line-up predictor alone: no feature of the frame is built from it |
> | `data/external/sofascore/player_match_stats.parquet` | player × match | minutes, goals, assists, shots, SoT, fouls, cards, saves, `xg`, `xa` (shot model). One row per athlete who played (181,254 rows, 0 duplicates). `second_yellow` (2026-12-05): 1 = sent off for two cautions (the red-card event's text opens "Second yellow"; 566 rows), 0 = not, blank = the match has no key events (none today). On such a row the feed's own `yellow_cards` is 0 on some matches and 1 on others, so the flag is the fact, and neither caution counts toward the season's ban |
> | `data/external/sofascore/match_team_stats.parquet` | team × match × period | 14 stats per side + `xg` |
> | `data/external/sofascore/match_incidents.parquet` | event | goals, cards, substitutions with minute. `card_type` / `incident_class`: `yellow`, `red` (straight, 883) or `yellowRed` (a second yellow, 566; every one was `red` before 2026-12-05) |
> | `data/external/sofascore/all_shots_with_xg.parquet` | shot | coordinates (0–1 through 2025-26, raw Opta 0–100 from 2026-27, normalised on parse), situation, body part, `xg` |
> | `data/external/sofascore/shotmap_stats.parquet` | team × match | shot aggregates |
> | `data/parsed/matches.parquet` | match | GROUND TRUTH. Spine = football-data.co.uk (results, 2005-06 →); ESPN fills stats, referee, attendance, formations and appends every match since the import; xG is the shot model's and follows the ESPN index on every row (section 1). `match_id` = `{date}_{home}_{away}` |
> | `data/parsed/european_matches.json`, `coppa_italia_matches.json` | club match outside the league | every UEFA match (1,124) and every Coppa Italia / Supercoppa match (627) of a Serie A club, 2010-11 →, from ESPN's all-competition club calendars (`data/external/espn/schedules/{season}/{team_id}.json.gz`; `build_espn_record.write_cup_matches`). `played` false = still to play on its listed day (the current season's file holds the played listing and the `fixture=true` one); a postponed or cancelled tie is not a row. `season` is the calendar's. Rewritten only when the matches change (the served fixture rows are stale when one is newer than they are). The FotMob cup scraper that used to write them is deleted |
> | `data/parsed/club_calendars.json` | club × season | which club's calendar is on file and when it was last listed (`build_espn_record.calendar_coverage`). A club-season not in it has BLANK cup columns in the frame, never 0: no row in the cup files then means "not archived", not "played no cup match". `health_check.check_club_calendars` WARNs on a club with a fixture and no calendar, one not listed for days, or a training season without |
> | `data/features/features_serie_a.parquet` | match | ~900 columns; the `es_*` block is built from the tables above (`features/espn_features.py`) |
> | `data/features/upcoming_features_serie_a.parquet` | upcoming fixture | the same pipeline run on unplayed rows; what the models are served. `matchweek` is the calendar's (`roundInfo.round` of the fixtures file), `built_at` when, `built_by` the feature code's signature (`features.build.feature_code_signature`): rows of earlier code are stale (`upcoming_rows_stale`) |
> | `data/features/served_rows_serie_a.parquet` | fixture, last row served | the newest row each fixture was served as, kept 45 days past its match (`features.build.archive_served_rows`); once the match is played `health_check.check_served_vs_trained` puts it next to the training row (only a row today's feature code built: `built_by`, a hash of what the modules of `features/` do, not of their bytes) |
> | `data/monitoring/served_replay.json` | one replayed day | `health_check.check_served_replay`: the busiest played day of the last eight built again as fixtures, every model-eligible column beside the training row. `differs` {column: matches} is what the trainers leave out (`ml.feature_selection.replay_named_columns`, only while `built_by` is today's feature code AND `frame` [mtime ns, size] is the frame on file); `calendar_matchweeks` = replayed fixtures that carried the calendar's own matchweek; `key` = code signature, day, frame stamp. Taken only on a frame today's code built |
> | `data/monitoring/served_vs_trained.json` | one line | when `health_check.check_served_vs_trained` last had enough comparable matches (`compared_at`), or since when it has not (`blind_since`); 21 days of the latter with played rows on file is a WARNING |
> | `data/features/features_serie_a.parquet`, `features.parquet` (file metadata) | key `built_by` | the feature-code signature that built the frame (`features.build.frame_built_by`); the replay and the served-vs-trained check compare only against a frame of today's code, and the incremental run rebuilds one that is not |
>
> **Who started (`espn_record.roster_entries`, 2026-12-05).** ESPN's roster contradicts itself in two ways, both settled from the same
> summary. (1) The same athlete is listed twice, 788 times (a man of the eleven also on the bench list in 2010-11 / 2011-12;
> 20 keepers of 2018-19 twice word for word): he is one row now, and a season no longer counts him twice (Handanovic 2018-19:
> 39 appearances in 38 matches). (2) A side is listed with more than eleven starters, 329 times, up to 16, nearly all in
> 2010-11 / 2011-12: the men a substitution brought on (flagged `subbedIn`, named coming on in the key events) are substitutes,
> and the men with no appearance in their own stats whom nobody replaced did not start (267 and 269 men). 12,412 of 12,424
> sides now have eleven starters; 5 are listed with ten and 7 keep twelve (six of 2016-17: twelve different men who all
> played). **A side listed with eleven is left as the feed has it**: in a match stopped and finished another day the first
> eleven go off and are named coming back on (Fiorentina v Inter, December 2024), and they started. The rebuild changed
> 38 of the frame's 960 columns, all in the line-up block (`*_es_sq_*`, `*_es_sub_goal_inv_15`, `*_net_squad_delta`); of
> the live models O/U 1.5 reads one of them (`home_es_sq_age`, 39 cells from 2017-18 on, median change 0.08 years); 1X2
> and O/U 2.5 read none. (The draw detector, which read all of them, was deleted 2026-12-05.)
>
> **xG is our own model** (`data/models/shot_xg/model.json`): ESPN publishes no xG. Fitted on the shot table,
> leave-one-season-out skill 0.165 vs the base rate; season xG totals reconcile with goals.
>
> **Odds:** closing 1X2 / O/U 2.5 history = football-data.co.uk season files (in the spine). Upcoming fixtures =
> the Odds API free plan (500 credits/month) and, when it returns nothing (no key, quota stop, network),
> football-data.co.uk `fixtures.csv` (`scripts/data/fd_fixture_odds.py`, keyless, refreshed Tue/Fri: 1X2 from seven
> books; O/U 2.5 from Bet365, the Betfair Exchange and the site's market average, carried as ONE entry titled
> `Market average (football-data)`; no Pinnacle, no 1.5 line). `odds_fetcher.fetch_and_save_odds` takes the file
> only when it is newer than the odds on disk. **No price history exists for the 1.5 line**, which is why that
> model cannot be scored against the market.
>
> **Every odds row says where its price came from and when the source sampled it** (`source`, `priced_at`, on the
> file and on each match in `odds_full.json`; `fetched_at` is only the download). The fixtures file is priced at
> its `Last-Modified`, hours to days before kickoff. The engine ages a price by `priced_at`
> (`betting_unified.price_is_takeable`: a live capture, at most 3h old); anything else is journaled on PAPER with
> `extra.takeable_price = false` and is not evidence for the promotion gate.
>
> **Columns removed on 2026-12-04 because a fixture cannot know them:** `capacity_ratio` (the match's own attendance over capacity; 0.0 on every
> fixture, and both O/U models read it). The league table (`*_league_pos`, `*_league_points`, zones, points gaps, position momentum) now counts
> only matches dated before the match's own day; it used to include results of the same day.
>
> **Venue columns, 2026-12-04:** `travel_distance_km`, `travel_distance_norm`, `altitude_diff`, `long_travel`, `altitude_advantage`,
> `home_stadium_capacity` and `*_travel_fatigue` come from one hand-kept table, `features.venue.SERIE_A_STADIUMS` (46 clubs: everyone in the
> record since 2005-06). A club not in it is blank on all of them; until that day it read 0.0 km (2,869 of 8,111 rows), and Atalanta's
> ground stood at 352 m (measured: 265).
> `features/enhanced_weather.py` (typical weather by month and city when the archive was missing) is deleted: no `weather.parquet` = no
> weather columns and a build WARNING.
>
> **Known gaps after the rebuild:** no Understat / FBref columns (`us_*`, `fb_roll_*` are absent from the frame),
> no Sofascore ratings, no per-player passes / tackles / duels (ESPN does not publish them), xG only where shot
> coordinates exist (2012-13 →).

**Purpose:** the reference for every data file of the pipeline: what it holds, who writes it, how it is refreshed
and what reads it. A number in a hand-written section is a measurement of the day named beside it; the shape of a
file today is in the generated audit.

---

## TABLE OF CONTENTS

1. [Data flow](#data-flow)
2. [Ground truth: matches.parquet](#1-ground-truth--matchesparquet)
3. [Features: features_serie_a.parquet](#2-features--features_serie_aparquet)
4. [Other sources: weather, Transfermarkt, injuries, the press, pictures for the live cards, prices](#3-other-sources)
5. [Canonical id to ESPN event id: match_id_mapping.parquet](#4-cross-source-mapping--match_id_mappingparquet)
6. [What refreshes what](#5-what-refreshes-what)
7. [Column glossary: what each feature family means](#6-column-glossary--what-each-feature-family-means)
8. [Join recipes](#7-join-recipes)
9. [Feature provenance: the clean-up after the steps](#8-feature-provenance--the-clean-up-after-the-steps)
10. [Per-file audit (generated)](#per-file-audit-generated)
11. [Fantacalcio](#fantacalcio-datafantacalcio)

---

## Data flow

```
ESPN (no key)                      football-data.co.uk (no key)      Transfermarkt        Open-Meteo
scoreboards, summaries,            season files: results and         squads, values,      measured and
club calendars, profiles           closing prices; fixtures.csv      managers, injuries   forecast weather
        |                                   |                              |                   |
        v                                   v                              v                   v
data/external/espn/ (raw gzip)     data/external/odds/I1_*.csv       data/external/       data/external/
        |                                   |                        transfermarkt/,      weather*.parquet
        v                                   |                        injuries/                 |
scripts/data/build_espn_record.py           |                              |                   |
  the record's tables (old paths under      |                              |                   |
  data/external/sofascore/, espn/)          |                              |                   |
        |                                   |                              |                   |
        +--------------> data/parsed/matches.parquet <-- results spine ----+                   |
                                |                                                              |
                                v                                                              |
            features/build.py (38 steps)  <----------------------------------------------------+
              data/features/features_serie_a.parquet            one row per played match (training)
              data/features/upcoming_features_serie_a.parquet   the same steps on the fixtures (serving)
                                |
                                v
            trained models (data/models/universal/): 1X2, xG home / away, O/U 1.5 / 2.5
                                |
                                v
            scripts/prediction/ensemble_prediction_engine.py -> data/upcoming/predictions.json
            scripts/models/over_under_model.py              -> data/upcoming/goal_predictions.json
                                |
                                v            prices: data/upcoming/odds_full.json (Odds API, else fixtures.csv)
            scripts/betting/betting_unified.py -> data/upcoming/unified_bet_slip.json
                                |
                                v
            data/betting/bet_journal.json (THE record of a real bet) ; paper_journal.json, picks_journal.json
            data/betting/priced_rows.parquet: every row the pick engine priced at T-30, graded (not a bet)
            bankroll.json / history.json are rebuilt from the journal
```

---

## 1. Ground truth — matches.parquet

**Role:** The foundation table. One row per Serie A match played, with the result and the team counts. The feature
frame is built from it (`features/base.py`), the prediction grader reads it, the dashboard's standings are computed
from it.

**Path:** `data/parsed/matches.parquet`
**Rows × columns (2026-12-06):** 8,118 × 76, Serie A only, 22 seasons, 2005-08-27 → today.
**Rows by writer (`data_source`):** `football-data.co.uk` 8,110 (the import of 2026-12), `espn` 8 (every match
finished since: appended by the ESPN build, and the row follows the ESPN index from then on; the importer is run by
hand and never adds a pairing already on file).

### Who owns which cell

| Cells | Owner | Rule |
|---|---|---|
| `match_id` (`{date}_{home}_{away}`), `season`, `match_date`, `home_team`, `away_team`, `home_score`, `away_score`, `home_ht_score`, `away_ht_score`, shots / shots on target, fouls, corners, yellow and red cards | football-data.co.uk (`scraper/historical.py`) on the rows it imported | never written by ESPN there, empty or not (`tests/test_build_espn_record.py`); on a row ESPN appended they are ESPN's |
| possession, passes and passing accuracy, saves, crosses, tackles, interceptions, clearances, offsides, long balls, formations, attendance, referee | ESPN (`build_espn_record.update_matches`) | filled where empty (from 2010-11); on a row ESPN appended itself, corrected whenever the summary is |
| `home_xg`, `away_xg` | our shot model on ESPN's shots (`scripts/models/shot_xg.py`), 2012-13 → | **follows the ESPN index on every row, at every build** (see below) |
| `result` (H / D / A) | derived from the score on every write (`match_results`) | None for a row with no score |
| `venue` | a table typed by home club (`scraper/historical.TEAM_VENUES`: today's stadium name and the club's town) | **not where the match was played.** Blank for the seven clubs the table does not hold (Pisa's 2025-26 among them). Its one reader is the weather fetch, for the town. The ESPN index (`data/external/espn/matches.parquet`, `venue` and `city`) holds each match's own ground from 2010-11: 41 home matches were played in another city (Cagliari in Trieste 11 times, Spezia in Cesena 5), and its 2011-12 season is unreliable (a city on 22% of rows; Fiorentina's home filed under Siena's ground of the same name). Not joined: a fixture row would need the same place. |

Fill (all seasons): result 100%, half-time score 100%, fouls / corners 99.9%, possession 75%, formation 76%,
xG 67% (100% from 2012-13), attendance 67%, referee 30% (ESPN names one for 2010-11, 2016-17 in part, 2022-23 to
September 2026 and none since: `health_check.check_referee_coverage` holds it as a watch). The closing prices are
NOT in this table: they are joined into the frame from the football-data season files (`features/build._add_odds`).

### xG is the record's, on every row (2026-12-06)

The shot model is fitted again whenever the shots of its training seasons change and when a season joins them
(`shot_xg.assign`); the shots table, `match_team_stats.xg` and the index's `home_xg` / `away_xg` take the new number
at the next build. Until 2026-12-06 this table filled its empty xG cells once and kept them: 5,442 of the 5,454
rows with an xG held an earlier fit's (mean 1.40 a home side where the record says 1.47; the rolling columns built
from it stood about 0.45 sd low in the seasons since 2022-23), the eight rows appended since the present one's.
Found by building the table from an empty folder (`cli.py import-historical`, then the ESPN merge) and comparing it
with the live one: identical in every other column. `update_matches` now writes the index's xG into every row; the
table as it stood is `data/parsed/matches.parquet.pre-xg-follow-20261206`. The frame is rebuilt when the refresh
reports cells changed in rows already on file (`cells_changed`), not only for a new match.

### How it's written

1. **From nothing:** `python cli.py import-historical` (football-data.co.uk season files; never adds a pairing
   already on file; holds the record's `refresh_lock`).
2. **Every ingest** (`build_espn_record.refresh`, called by the settlement job every five minutes, the
   morning / evening run and the weekly job): `update_matches` fills and corrects as in the table above and appends
   a finished match the importer does not have, refusing a club name that is not canonical.
3. **The season file** (`scraper/odds.refresh_season_file`, at most once in `SEASON_FILE_MAX_AGE_H`) brings the
   closing prices the frame scores every model against.

### When a source fails

A refused ESPN stops the fetch, never the build (`fetch_error` in the refresh summary), and a match is not in
the table until ESPN has been read. There is no second source of a result on this machine: Sofascore, FotMob, FBref and worldfootball all refuse it.

### `result` is written on every write, and the grader does not read it

The column was missing twice (141 rows with a score and no result until 2026-09-07; the whole column after the
rebuild, until 2026-12-05) and both times every reader that filtered on it graded nothing, in silence.
`build_espn_record.match_results` now derives it from the score for every row on every write (`H` / `D` / `A`, None
with no score), the prediction grader reads the score itself (`feedback_analyzer.read_grading_table`,
`GRADER_COLUMNS`) and raises `GradingUnavailable` on a table it cannot use, and
`health_check.check_predictions_graded` is CRITICAL on that. `component_ledger.settle` is the one reader of the
column. `tests/test_matches_result_column.py` holds the live table to it.

---

## 2. Features — features_serie_a.parquet

**Role:** The merged table the models consume: one row per played match, every column a value known before
kickoff. Rebuilt from scratch by `features/build.py` (38 steps, ~40 s) from the match record and the external
tables below.

**Path:** `data/features/features_serie_a.parquet` (`features.parquet` is the same frame under its all-leagues name)
**Shape (2026-12-06):** 8,118 rows x 963 columns, 2005-08-27 → today; the generated audit has today's.
**Signed:** the parquet's own metadata carries `built_by`, the signature of the feature code that built it
(`features.build.frame_built_by`).

### The feature pipeline: 38 steps, each with a source on this machine

Steps in `features/build.py::_create_pipeline()`, in run order. The last column is how many of the
step's columns reach the frame (measured 2026-12-05 by wrapping every step of a real build; 8,112 rows
x 960 columns). A dash is a team-level step: its columns arrive through the pivot.

| # | Step | Reads | Adds | Columns in the frame |
|---|------|-------|------|----------------------|
| 1 | `backfill_managers` | `config.managers` + matches | fills `home_manager` / `away_manager` on the match table | — |
| 2 | `team_match_log` | matches.parquet | one row per team per match (intermediate) | — |
| 3 | `rolling_stats` | team log | rolling means and variances (5/10 matches) | — |
| 4 | `home_away_splits` | team log | venue-specific rolling | — |
| 5 | `xg_trends` | team log | xG trend and over/under-performance | — |
| 6 | `strength_ratings` | team log | attack / defence strength | — |
| 7 | `rest_days` | team log | rest days | — |
| 8 | `momentum_streaks` | team log | streaks, form points, momentum (unplayed rows skipped) | — |
| 9 | `derived_team_features` | team log | form volatility and other team-level derivations | — |
| 10 | `pivot_to_match_level` | team log | pivots the team log to one row per match (`home_*` / `away_*`) | 302 |
| 11 | `h2h` | matches | `h2h_*` | 13 |
| 12 | `elo_ratings` | matches | `home_elo`, `away_elo`, `elo_diff` | 3 |
| 13 | `referee` | `matches.referee` (ESPN names it post-match) | `ref_*` | 17 |
| 14 | `match_patterns` | matches | match-pattern rates | 11 |
| 15 | `creative_factors` | matches | `is_run_in`, `promoted_vs_established`, matchweek averages | 22 |
| 16 | `card_timing` | match_incidents.parquet | card-timing rates | 30 |
| 17 | `league_position` | matches | table position, zone flags, position momentum | 30 |
| 18 | `league_position_context` | matches | `points_to_cl_zone`, `points_to_relegation` | 2 |
| 19 | `manager` | matches + `config.managers` (the dated history, `manager_history_serie_a.parquet`) | `*_manager_tenure` / `_days` / `_is_new` / `_changed`, `manager_h2h_matches` / `_home_winrate` | 10 |
| 20 | `congestion` | matches | fixture density | 7 |
| 21 | `suspensions` | match-level yellow cards | `home_total_yellows`, `away_total_yellows`: the yellow cards each club had this season before the match | 2 |
| 22 | `formations` | lineups from the ESPN record | `formation_*` | 14 |
| 23 | `derived_match_level` | frame | Poisson outputs, Elo/form blends | 33 |
| 24 | `derby` | `config.leagues` | `is_derby` and derby adjustments | 3 |
| 25 | `goal_features` | frame | league and rolling goal averages | 18 |
| 26 | `league_draw` | frame | `league_draw_rate`, draw tendencies, competitiveness | 13 |
| 27 | `venue` | `features.venue.SERIE_A_STADIUMS` | travel distance, altitude, capacity (blank for a club with no ground on file) | 6 |
| 28 | `weather` | weather.parquet + weather_forecast.parquet | `weather_*` | 12 |
| 29 | `odds` | football-data.co.uk season files | `odds_*` (never a model input; benchmark and market features) | 52 |
| 30 | `derived_odds` | `odds_*` | `market_*_prob`, `pinnacle_*_prob`, overround | 24 |
| 31 | `market_data` | Transfermarkt market values + odds | squad value, sharp/soft divergence | 24 |
| 32 | `transfer_impact` | Transfermarkt transfers | post-window squad changes | 9 |
| 33 | `interactions` | frame | `elo_x_form` and the other cross terms | 14 |
| 34 | `contextual` | frame | `is_midweek`, kickoff time, season phase | 15 |
| 35 | `shot_level_xg` | ESPN shot coordinates + our shot model | shot-level xG rollups | 32 |
| 36 | `situational_xg` | ESPN shots | xG by situation and zone | 32 |
| 37 | `european_congestion` | ESPN club calendars (all competitions) | per side: UEFA and Coppa matches in the last 7 / 14 days, league + cup congestion over 7 / 14 days (76.6% filled: blank for a club-season with no calendar on file, 2005-06 to 2009-10 have none) and `days_since_european` (since the club's last UEFA night of the row's season, 24% filled). A tie still to play counts like a played one. Windows are `[date - N, date)` | 14 |
| 38 | `espn_record` | the ESPN match record | `es_*`: rolling team xG, squad xG/90, line-up mix | 182 |

**A step with no source is not registered.** Until 2026-12-05 the build ran 58 steps. Twenty of them read
tables that no longer exist (FBref `player_stats` / `goalkeeper_stats` / `shots`, Understat players and PPDA,
worldfootball referee assignments, Sofascore's 80-column player vocabulary, captains and per-match JSON, a
substitution ledger only a dashboard button wrote): none added a column that reached the frame, and together
they wrote 23 warnings into every build log. They were deleted with their 19 modules after the frame was
rebuilt without them and compared cell for cell (0 differences). The retired families (`ss_roll_*`, `fb_roll_*`,
`us_*`, `*_ppda`, `lineup_xg_*`, `xi_*`, `fh_*`, captain, missing-players) are not in the frame; the ESPN
block (`es_*`, step 38) is the player/team step for the record that exists.

### Refresh

- **Whenever a result is ingested or a table of the record is corrected** (`build_espn_record.refresh` reports new
  matches or `cells_changed`): the settlement job, every five minutes, is nearly always the first to see it.
- **Whenever the code under `features/` changes**: a frame of earlier code is rebuilt by the same job's follow
  (`run_full_pipeline.predictions_follow_the_frame` → `_frame_follows_its_code`).
- The fixture rows, `predictions.json` and `goal_predictions.json` follow the frame through the same function
  (`upcoming_rows_stale`, `_predictions_behind`).
- By hand: `python cli.py features`.

### Failure modes

- The frame and the fixture rows are written to a temp file of their own and renamed (`_atomic_to_parquet`,
  `config.settings.unique_tmp_path`): a build that raises leaves the frame of before on disk.
- A build that could not bring a file up to its sources is named in `data/pipeline/served_follow_state.json` and by
  `health_check.check_served_follow`.
- A column a fixture is served differently from how it is trained is named by `health_check.check_served_replay`
  and `check_served_vs_trained` (`data/monitoring/served_replay.json`).

---

## 3. Other sources

### `data/external/weather.parquet`, `weather_forecast.parquet`

- **Source:** Open-Meteo (`scraper/weather.py`; archive API for played matches, forecast API for fixtures; no key).
- `weather.parquet`: measured weather, one row per played match. Its one writer is the weekly job (step 3); the
  archive is about five days behind the calendar, so the newest matches have no row yet.
- `weather_forecast.parquet`: the forecast for the fixtures still to play (`fetch_forecast_weather_for_fixtures`), merged over the archive when the fixture rows are built.
- **Weather is forecast when served and measured when trained, by design.** No archive on disk = no weather columns
  and a build WARNING (there is no typical-weather stand-in).
- The place is the home club's (`scraper.weather.match_places`, one rule for a played match and a fixture): its town in `TEAM_TO_CITY`, and for a club with no line there its ground in `features.venue.SERIE_A_STADIUMS`, the table `health_check.check_stadiums_on_file` asks for. A club with neither is named in a WARNING and gets no row. Sassuolo's weather is its town's, 23 km from the ground in Reggio Emilia; Carpi's 15 km from Modena. A fetch that times out writes no row (a row of blanks once counted as cached for ever).

### `data/external/odds/I1_{yyzz}.csv` (football-data.co.uk season files)

- Results and closing prices of every Serie A season from 2005-06 (`scraper/odds.py`, `scraper/historical.py`).
- **The results spine of the match table** (`cli.py import-historical`) and **the price history every model is
  scored against** (`features/build._add_odds` joins the `odds_*` columns into the frame; they are never a model
  input).
- The season in play is asked for again by the daily ingest (at most once in 20 hours) and by the weekly job.
- O/U 2.5 closing prices exist; **no file prices the 1.5 line**.

### `data/external/transfermarkt/`

| File | What | Writer |
|---|---|---|
| `market_values_{season}.parquet` | each club's squad with market values: `team, player_name, position, age, market_value_eur, nationality`. The current season's is the squad as the site lists it today | `scraper/transfermarkt.scrape_squad_market_values` |
| `transfers_{season}.parquet` | arrivals and departures with fee, loan flag and window | `scrape_transfers` (inside a transfer window only) |
| `prior_season_squads_{season}.parquet` | each club's squad of the season before, for the turnover columns | `scrape_prior_season_squads` |
| `squad_snapshot_{season}.json` | the squads as last seen: what `scripts/data/transfer_change_detector.py` diffs a new listing against | the change detector |
| `manager_history_serie_a.parquet`, `manager_history_serie_a_status.json` | dated manager tenures and when they were last confirmed (section 6.17) | `refresh_manager_history` |

- **Refresh:** `com.seriea-pipeline.transfer-refresh` (06:00 and 18:00) runs `scripts/data/refresh_transfers.py`.
  Outside a transfer window it refreshes the squads, the manager history and the change detection only; inside one
  it also takes the confirmed transfers and three display-only files that are **not on disk outside a window**:
  `rumors_{season}.parquet` (with the append-only `rumor_history.parquet`, `scripts/data/rumor_history.py`),
  `wiki_transfers_{season}.parquet` (Wikipedia's dated list, `scraper/wiki_transfers.py`) and
  `salaries_{season}.parquet` (Capology's estimates, `scraper/capology_salaries.py`). None of the three is a model
  input.
- **Read by:** the `market_data` and `transfer_impact` steps (squad value, post-window squad changes,
  `*_net_squad_delta`), the player page's Transfermarkt join (`scripts/analysis/player_history.py`: a value is the
  player's own or nobody's) and the squads pages.
- A club's name is the record's; the site's club ids are ONE hand-kept table
  (`scraper.transfermarkt.SERIE_A_TEAMS_TM`, every Serie A club since 2005-06), read by the squad, transfer and injury
  fetches alike. A club of the season with no id is named by `health_check.check_transfermarkt_ids_on_file`.

### `data/external/injuries/injuries_{date}.parquet`

- **One list per day** (Transfermarkt), taken by the first pipeline run of the day
  (`scraper.injuries.get_current_injuries(auto_scrape=True)`); a list that cannot be taken is asked for again after
  `SCRAPE_RETRY_HOURS` (6). The archive starts 2026-12-04.
- **Which clubs:** this season's, from the calendar and the match table
  (`scripts.utils.match_timing.clubs_of_season`), that have an id in the table above.
- **Not a feature source.** The line-up predictor leaves a listed man out of an eleven (a list at most two days
  old), and a prediction's `injury_adjustments` lists who is out; it moves no number. The press's own "unavailable"
  list is a second, separate rule with its own measurement (next section).

### `data/external/gazzetta/` (the press's probable line-ups)

- **Source:** La Gazzetta dello Sport's "probabili formazioni" page (`scraper/gazzetta_probabili.py`): for each match of
  the coming round, each club's eleven with shirt numbers, the bench, who is unavailable, who is banned, and the places
  two men contest with each man's share. The one source that knows what no record holds yet (a knock in training, a
  choice the manager announced). No key. The live page answers a plain client; the Internet Archive holds its captures
  of earlier rounds.
- **Raw:** `snapshots/{utc stamp}.html.gz`, one file per capture, never rewritten. The live page is asked by the
  pipeline's line-up step (`press_lineups.refresh`: the two daily runs and, with a kickoff ahead, every cycle of the
  15-minute match clock), at most once in `LIVE_MIN_GAP_H` (2h, `live_state.json`) and hourly on the eve of a
  kickoff (`LIVE_EVE_GAP_H`; `kickoff_on_its_eve`: a league kickoff 90 minutes to 18 hours ahead). An unchanged
  page writes no file until the newest capture is `KEEP_UNCHANGED_H` (6h) old, one hour on an eve: a capture's
  `lead_h` is when the page was READ, and the distance a fixture is served at is its newest capture's. A refusal is
  reported and never retried in the same run; a page up with no line-ups in it (between two rounds) is
  `no_lineups` and has not answered; a page that carries line-ups the parser cannot read (`outcome: unparsed`: the
  layout moved) has not answered either, and one specimen of it is kept. The archive's captures are fetched by a hand-started, resumable backfill
  (`python -m scraper.gazzetta_probabili --backfill`: this season's rounds, then last season's, then this season's
  match-eve captures beside the rounds of two seasons ago (`capture_order`); one capture per round before any second one,
  30 s between requests; a 429 is waited out for 300 s or the server's `Retry-After`, whichever is longer, and the pace
  is slower afterwards; five captures in a row that could not be had, or one 403, end the run).
  `wayback_index.json` is the archive's own list of captures.
- **Tables:** `probabili.parquet` (the captures as parsed, names as the paper writes them; a capture is parsed once) and
  `press_lineups.parquet` (`scripts/data/press_lineups.py`: the same rows with the fixture each capture was written for
  (`match_id`, `kickoff_utc`, `lead_h`) and each man's `player_id`). A capture belongs to the club pair's next match
  after it, inside 8 days and at least 90 minutes before the kickoff (later than that the official sheets are out). A
  name is a man when the club's squad AS IT STOOD BEFORE THE CAPTURE'S DAY (this season's sheets up to then, any
  competition, then last season's squad) holds one man written that way; the shirt number settles two (a number he
  had worn before that day); a short word with a full stop is the start of a first name ("Esposito Se."); of two
  men who fit, the one whose name holds the page's word whole is the man ("Obert" is Adam Obert, not five letters
  of Roberto Gagliardini); anything else is blank, never a guess (99% of the men listed have an id on 2026-12-07). A man whose first sheet for the club is the
  capture's own match has no id in it: a played match is read with what a run on the capture's day could read.
- **Who reads it:** the line-up predictor (`lineup_predictor.load_press`), which uses a capture only when at least
  nine of its eleven have an id. What it may do with it is decided by `data/models/lineup/backtest.json` → `press`.
- **Not a feature source.** No column of the frame is built from it and no model that prices a match reads it.

### `data/external/desks/` (two more desks' probable line-ups, kept for a measurement)

- **Source:** fantacalcio.it's and SosFanta's probable line-ups pages, each with a start % per man
  (`scripts/fantacalcio/probabili.py`, fetched for the fantacalcio advisor, whose caches `data/fantacalcio/probabili.json`
  and `sosfanta.json` hold the LAST reading only).
- **Raw:** `<desk>/{utc stamp}.json.gz` (`fantacalcio`, `sosfanta`): the parser's own output for one reading, named by
  when the page was read (`keep_reading`). A page that says the same is kept again after 6h. The archive starts
  2026-12-07; the press step asks both desks (`press_lineups.read_desks`: a reading on file stands six hours, one hour
  on the eve of a kickoff).
- **`<desk>_asked.json`:** when the desk's page was last asked and how it went (`asked_at`, `outcome`: ok / http
  <status> / unparsed / error <type>, `refused`), written at every request. A feed serves its last reading on any
  failure, so the step (every 15 minutes with a kickoff ahead) paces itself on this file: two hours after a failure,
  six after a refusal.
- **Joined, not stored:** `press_lineups.desk_table(desk)` builds the press table's columns plus `start_pct` from the
  readings at call time (the pair the page puts a club in is held to the calendar: a match the page still shows after
  it was played has no row; names by the press table's rule, with no shirt number to settle two men).
- **Who reads it:** the line-up gate alone (`lineup_predictor.desks_record` → `data/models/lineup/backtest.json` →
  `desks`: each desk's own eleven against the team sheets on the club-matches played since its archive began, by
  distance from the kickoff, with the press's own eleven on the same club-matches). **Nothing served reads a desk**: it
  becomes a model input through `ClubHistory.rows` and a walk-forward of its own, once its readings span enough
  played club-matches to fit on.

### `data/external/lega/` and `data/external/espn/crests/` (pictures for the live Telegram cards)

Decoration only: no number on any page or card is read from here, and nothing here is a model input.

- **Source:** Lega Serie A's own site (`scraper/lega_seriea.py`, no key): a transparent cut-out of every squad player
  in his club's shirt, in a celebration pose (`_celeb`) and two plainer ones (`_middle`, `_left`). The live goal card
  shows the scorer's. The site's terms discourage automated collection, so the client is a light one: the season is
  read from the league's competition page (never typed), the season's fixture list is asked at most once a day, a
  match's line-up once, a picture once.
- **`source.json`:** the season (`id`, `title`, `asked_at`), the fixture list (`rows`: the league's match id, the two
  clubs, the day), `parked_until` after a refusal (401 / 403 / 429 parks the whole source six hours) and the last
  twenty `attempts` (`at`, `what`, `outcome`).
- **`lineups/<matchId>.json`:** one match's line-up cut to what the join needs: per side, each player's id, shirt
  number, name and picture addresses. Asked at the match's first sight by the live loop; a sheet with players on both
  sides is never asked for again, an empty one three times at most.
- **`player_images/<playerId>_<pose>.webp`** and **`player_images.json`** (the index: file, pose, the names it was
  matched under, when; `missing` + `asked_at` for a man with no picture, asked again after 30 days). A picture is
  downloaded when its man scores and kept. An id from the league's answer is kept only when it is letters, digits, "-"
  and "_": it names these files.
- **Join to the record:** none stored. At a goal the scorer is found in the match's line-up by his side and the shirt
  number of ESPN's team sheet, confirmed by a word of his name; two men who fit, or none, is no picture (the card goes
  out with the crests alone). Never another man's picture.
- **`data/external/espn/crests/<espnTeamId>.png`:** each club's crest from ESPN's image host, fetched once
  (`scripts/data/live_cards.py::crest_bytes`; the address is the one `web/crests.py` reads from the club calendars,
  else the live feed's own header).
- **Switch:** `GOAL_CARD_PLAYER_PHOTOS=off` in the environment asks the league's site nothing; the cards go out
  without the cut-out.

### `data/pipeline/live_cards_sent.json` (what the live loop sent to Telegram)

`scripts/data/live_cards.py`. Keyed by `<home> vs <away>|<day>` (a fixture is its clubs and its day). Per match:
`events` (each goal, red card and commentary notice under the feed's own id: `sent`, `seen_at`, and for a sent card
its `message_id`, `transport` photo / text and `delivered` (the chat took it; the Mac's banner is not counted); a goal or a red card also holds `alias`, the same event
by kind, minute with added time and man, for a feed that gives it a new id; a goal holds the scorer, the clock and the
score it was announced at, and `cancelled` / `cancelled_by` / `correction` once it was ruled out, with
`cancelled_on_a_reading` when no line of the feed named it, `missing_since` while it is gone from the feed's list,
`back_since` while a goal struck on a reading is listed and counted again, and `stands_again` / `stands_card` once it
has been for as long as it took to strike it), `latches` (`half_time`, `half_time_card`, `full_time`), `clock_high` and
`feed_high` (the latest match clock read and, within that minute, the highest commentary line: a look behind either
is an older copy of the feed and nothing is read off it) and `board_agreed` (the ruling after which the scoreboard
has shown the corrected score, and is believed again). A goal the matchday file already held when this file first saw
the match is written down unsent. Written right after each send, before the next card is built, under a lock
(`data/pipeline/.live_cards.lock`: the dashboard's "poll now" runs the same poll in another process; a caller that is
not given the turn in four seconds writes nothing and leaves its look to the next); matches older
than four days are dropped at the next write; a file that cannot be read is set aside as
`live_cards_sent.unreadable.json` (the first one is kept) and a new one started. The matchday file
(`data/live/<day>.json`) gained fields and lost none: each live event also carries the feed's `id`, `clock`, `text`,
`play_type`, `at`, `player_id` and, on a goal, `shirt`; each match `live_teams`, and `_cards_owed` between a look
that announced nothing (another process had the turn, the look failed) and the next one that runs to its end: the
goals and red cards that look was the first to hold, which a match's first sight must not take for said. The in-play
engine and the bet tracker read what they read before.

### Prices for the fixtures

`data/upcoming/odds_full.json` (`scripts/data/odds_fetcher.py`): the Odds API when a key is set, else
football-data.co.uk's free `fixtures.csv` (`scripts/data/fd_fixture_odds.py`, cached in
`data/cache/odds/fd_fixtures.json`). Every row carries `source` and `priced_at`; see the block at the top.

---

## 4. Cross-source mapping — match_id_mapping.parquet

**File:** `data/parsed/match_id_mapping.parquet` — one row per `matches.parquet` row (8,111 on 2026-12-05).
**Columns:** `match_id` (canonical `{date}_{home}_{away}`), `match_date`, `home_team`, `away_team`, `season`, `league`, `sofascore_id`.

`sofascore_id` is **ESPN's event id, as text** (the column keeps the name every reader selects; the tables under `data/external/sofascore/` are the ESPN record's since the 2026-12 rebuild). It is the only join between those tables (keyed on the event id) and the features (keyed on the canonical id): shot-level xG, situational xG, first-half splits and the goal timeline all inner-join on it, so a match missing here has shots and incidents on disk that no feature reads.

### Coverage (2026-12-05)
- 6,211 of 8,111 rows carry an event id: every match from 2010-11 on. 2005-06 to 2009-10 exist only in the football-data.co.uk spine and have none.
- There is no `fbref_hash` and no `understat_id` any more: neither source is read.

### How it's built
`scripts.data.build_espn_record.write_match_id_mapping`, at the end of **every** ESPN build (so with every daily ingest). Joined on `(season, home, away)`, the key `update_matches` uses: a pairing is played once a season and the two feeds do not always agree on the day (football-data.co.uk has Roma v Inter on 2012-02-04, ESPN on the 5th). Written only when it differs from the file on disk.

> **Until 2026-12-05 a separate script (`build_match_id_mapping.py`, deleted) built this file and only the weekly job ran it.** The copy on disk predated the archive's extension back to 2010-11: ids for 2,281 of the record's 6,211 matches, nothing before 2020-21. 64 shot-quality columns (`*_shot_*`, `*_xg_share_*`, `*_xg_conceded_share_*`; eight of them inputs of each O/U model) were blank for ten seasons of shots lying next to them, and the goal timeline held 2,124 matches. `health_check._mapping_coverage` now counts the record's matches the mapping does not hold (it used to warn only when no row had an id), and `goal_process.build_goal_timeline` rebuilds when the mapping is newer than its watermark, not only the incidents.

---

---

## 5. What refreshes what

launchd is the one schedule (`config/launchd/`, installed by `scripts/utils/install_launchd.py`); the dashboard
starts nothing by the clock.

| Job | When | What it refreshes |
|---|---|---|
| `settlement` | every 5 min | ingests finished matches (`build_espn_record.refresh`), settles the journals, then the follow: frame → fixture rows → `predictions.json` → `goal_predictions.json`, each only when behind its sources |
| `morning`, `evening` | 08:00, 20:00 | the full run: ingest (the cup and friendly sheets with it), the day's injury list, the press's probable line-ups (one request to the live page, at most every 2h), the line-up gate again when the press table has grown past it (`lineup_predictor.gate_behind_the_press`), the predicted elevens, prices, predictions, candidates (no journal write) |
| `pre-kickoff-monitor` | every 15 min | per fixture: odds stages, team sheets, and the T-30 run that journals the bets; then, with a kickoff ahead, the press's page (2h, hourly on an eve), the two other desks' readings, and the predicted elevens when they are behind a source (`scheduler._lineups_follow_their_sources`) |
| `live-loop` | always on | live scores and events from ESPN during a match window (`data/live/{date}.json`) |
| `transfer-refresh` | 06:00, 18:00 | Transfermarkt squads, manager history, change detection (section 3) |
| `weekly-data-refresh` | Monday 05:00 | the table below |
| `matchweek-retrain` | Tuesday 04:00 | the three served models, each through its own gate, when a matchweek was played since the last retrain |
| `health-monitor` | every 30 min | `data/monitoring/health_status.json` |
| `odds-line-movement` | hourly | `data/odds_snapshots/`, `odds_movement.json` |
| `fanta-tracker` | four times a day | the fantacalcio files |
| `daily-digest`, `state-backup` | 09:00 / 04:45 | the digest card; the off-disk backup of the state files |
| `code-sync` | every 5 min | the CODE, not a data file: a push to `origin/main` is fetched, tested in a worktree of its own and fast-forwarded into this checkout when its tests pass (`scripts/pipeline/code_sync.py`); what each cycle found is `data/pipeline/code_sync_state.json` |
| `remote-control` | every 5 min, and at load | no data file but its own notes (`data/monitoring/remote_control.json`): keeps the Claude Remote Control session of this project up in tmux, on a tmux server of its own (`tmux -L seriea-rc`; `scripts/pipeline/remote_control.py`) |
| `telegram-bot`, `web-dashboard` | always on | the bot; the pages (they read, and write only what a person asks for) |

### Weekly
**`com.seriea-pipeline.weekly-data-refresh.plist`** (Monday 05:00) runs `scripts/pipeline/refresh_weekly_data.py`: nine in-process steps, rewritten 2026-12-05 for the rebuilt sources.

| # | Step | What it runs | Output |
|---|------|--------------|--------|
| 1 | `espn_record` | `build_espn_record.refresh()` (the daily ingest's own call) | the ESPN tables, `matches.parquet` cells, `match_id_mapping.parquet` |
| 2 | `football_data` | `scraper.odds.refresh_season_file(max_age_hours=0)` | `data/external/odds/I1_<season>.csv` (results and closing prices of the season in play) |
| 3 | `weather` | `scraper.weather.fetch_weather_for_matches(played matches)` | `data/external/weather.parquet` (measured weather; this job is its only writer, the archive is ~5 days behind) |
| 4 | `id_mapping` | `health_check._mapping_coverage` | a check: every match of the record is in the mapping |
| 5 | `player_floors` | `player_predictions.train()`: the player model scored walk-forward on the last four seasons and fitted on every row (~6 min, no network) | `data/models/player_floors/fits/model_<stamp>/`, `model.json` (the fit in use and the one before), `backtest.json`, `halves_backtest.json`, `oof.parquet` |
| 6 | `lineup_gate` | `lineup_predictor.validate()` (walk-forward on the league's sheets, the sheets outside the league and the press captures on disk; ~2 min, no network) | `data/models/lineup/backtest.json` (the record model's gate per horizon, `press`: whether the model that reads the press is served and whether its "unavailable" list is used, and `desks`: the two other desks' own elevens against the sheets, to watch) |
| 7 | `who_makes_more` | `comparative_markets.validate()` (walk-forward, ~2 s, no network) | `data/models/comparative/backtest.json` |
| 8 | `goal_timing` | `goal_process.retake()` (profile and red-card multipliers on every season of the record, rare-event table, the gate walk-forward on the served row; ~2 min, no network) | `data/models/goal_process/profile.json`, `rare_events.json`, `backtest.json` |
| 9 | `count_totals` | `count_totals.validate()` (corners won and yellow cards per side and in total: expected counts from each club's for and against, a negative binomial at the league's dispersion, mixed 0.3 / 0.7 with the league's last 200 matches; walk-forward from 2017-18, ~10 s, no network) | `data/models/count_totals/backtest.json` (per line: skill, paired z, n; the match page shows a line only while it passes) |

Each step is independent; the exit code is 1 when any failed. **A step is added only if it can succeed from this machine.** The schedule this replaced (FBref download and five parsers, a Sofascore scrape, Understat, worldfootball referees, a Sofascore-to-FBref fill) read five sources that all refuse this machine: it could only exit 1, and a Sofascore scrape that answered would have written over the ESPN record. Those scripts are deleted.

**The season's football-data.co.uk file is also asked for by the daily ingest** (`run_matchday_update`, at most once in 20 hours): `download_odds` is cache-first and until 2026-12-05 nothing ever asked the site again, so no match played after the first download had a closing price in the feature frame.

Logs: `logs/launchd-weekly-data-refresh.log` + `logs/weekly-data-refresh.log`

Manual trigger:
```
launchctl kickstart gui/$(id -u)/com.seriea-pipeline.weekly-data-refresh
```

---

---

## 6. Column glossary — what each feature family means

The frame's columns by family (963 columns on 2026-12-06; the generated audit lists every one with its fill rate). **Every rolling feature uses `shift(1)` before aggregation: a value comes from matches BEFORE the row's own.** A name in a table below is in the frame as written, or with `home_` / `away_` in front.

### 6.1 Primary keys

| Column | Type | Meaning |
|--------|------|---------|
| `match_id` | str | Primary key: `YYYY-MM-DD_Home_Away` on every row |
| `home_team`, `away_team` | str | Normalized team names (via `config.team_names.normalize_team`) |
| `match_date` | datetime | Match date (no time component usually) |
| `home_score`, `away_score` | float | Final score (int semantically) |
| `result` | str | 'H' / 'D' / 'A' (home win / draw / away win) |
| `season` | str | e.g. '2025-2026' (hyphen-separated, Aug-May) |
| `league` | str | 'serie_a' |
| `matchweek` | float | Round number within the season (1-38): the calendar's own count on a fixture row |

### 6.2 Elo ratings

| Column | Meaning |
|--------|---------|
| `home_elo`, `away_elo` | **PRE-MATCH** Elo rating. Updated chronologically after each match. Season-boundary regression: `0.75 * old_elo + 0.25 * ELO_INITIAL`. Newly promoted teams start at `ELO_PROMOTED` (below average). |
| `elo_diff` | `home_elo - away_elo` (positive = home favored) |
| `elo_diff_log` | `sign(elo_diff) * log(1 + abs(elo_diff))` — log-scaled for non-linear models |
| `home_elo_momentum`, `away_elo_momentum` | Change in Elo over last 5 matches (positive = improving) |
| `elo_momentum_diff` | `home_elo_momentum - away_elo_momentum` |
| `elo_form_blend_diff`, `elo_form_disagreement`, `form_elo_signal` | Derived signals from form against Elo (a side in form its rating does not show) |

**Source:** `features/strength.py::add_elo_ratings()`, step `elo_ratings`.
**Leakage:** Safe — Elo at row N uses only matches 0..N-1.

### 6.3 Poisson xG model

| Column | Meaning |
|--------|---------|
| `poisson_home_xg`, `poisson_away_xg` | Expected goals from a simple Poisson model: `team_attack × opponent_defense × league_avg_goals`. NOT from shot-level xG — this is a team-rate estimate. |
| `poisson_prob_H`, `poisson_prob_D`, `poisson_prob_A` | P(outcome) derived from bivariate Poisson(home_xg, away_xg) |
| `poisson_over_1_5`, `poisson_over_2_5`, `poisson_over_3_5` | P(total goals > N) from the Poisson model |
| `poisson_btts` | P(both teams score) |

**Source:** `features/derived.py`, steps `derived_team_features` and `derived_match_level`.

### 6.4 Rolling team stats

Pattern: `{home|away}_roll_{N}_{stat}` where N ∈ {3, 5, 10} and stat ∈ {goals_scored, goals_conceded, shots_on_target, corners, fouls, yellow_cards, red_cards, points, clean_sheet, win_rate}.

Also variance versions: `_std` suffix (e.g., `home_roll_5_goals_scored_std`).

| Pattern | Meaning |
|---------|---------|
| `home_roll_5_goals_scored` | Mean goals scored by home team over last 5 matches (excluding current) |
| `home_roll_10_points` | Total league points earned in last 10 matches |
| `home_roll_5_points_std` | Standard deviation of points over last 5 matches (measures consistency) |
| `home_goals_scored_trend`, `home_points_trend` | Slope of the last-N trend (positive = improving) |

**Source:** `features/rolling.py::add_rolling_features()` — uses `.shift(1).rolling(N).mean()` for leakage safety.

### 6.5 Venue-specific rolling

Same as rolling above, but limited to matches played at home / away: `home_venue_roll_{N}_{stat}`. Captures home/away advantage specific to each team.

### 6.6-11.8 Sofascore rolling, FBref rolling, Understat (retired 2026-12)

`*_ss_roll_*`, `ss_idx_*`, `*_fb_roll_*`, `fb_diff_*` and `*_us_*` are not in the frame. Their sources refuse
this machine and their steps and modules were deleted on 2026-12-05 (section 2). The per-team and per-player
block built on the record that exists is `es_*` (`features/espn_features.py`).

### 6.9 H2H

| Pattern | Meaning |
|---------|---------|
| `h2h_matches_played` | Total head-to-head meetings (capped at 7 recent per config) |
| `h2h_home_wins`, `h2h_away_wins`, `h2h_draws` | Historical outcome counts |
| `h2h_draw_rate`, `h2h_home_win_rate`, `h2h_weighted_home_win_rate`, `h2h_recent_5_win_rate` | Outcome rates; an uninformative prior when the two have no history |
| `h2h_goals_avg`, `h2h_home_goals_avg`, `h2h_away_goals_avg`, `h2h_btts_rate`, `h2h_over25_rate` | Goal patterns in head-to-head |
| `h2h_last_result`, `h2h_home_dominance`, `h2h_competitiveness_signal` | The last meeting and derived signals |
| `manager_h2h_home_winrate`, `manager_h2h_matches` | Head-to-head between the two managers at any clubs, counted from played matches before the row (see 6.17) |

**Source:** `features/h2h.py`, step `h2h`.
**Leakage safety:** Uses `match_date` cutoff — only H2H meetings BEFORE current match are counted.

### 6.10 Odds + market

| Pattern | Meaning |
|---------|---------|
| `odds_B365H/D/A` | Bet365 pre-match odds for home/draw/away |
| `odds_AvgH/D/A` | Bookmaker average (roughly 20 books) |
| `odds_MaxH/D/A` | Highest odds across bookmakers |
| `odds_PSH/D/A` | Pinnacle pre-match odds |
| `odds_PSCH/D/A`, `odds_AvgCH/D/A`, `odds_B365CH/D/A`, `odds_MaxCH/D/A` | The same books at the CLOSE (`C`): the price a model is scored against |
| `odds_Avg_gt_2.5` / `odds_Avg_lt_2.5` (and `B365`, `Max`, `P`; `C` for the close) | Over / Under 2.5 goals. The file's `>` and `<` are written `_gt_` and `_lt_` |
| `odds_AHh`, `odds_AHCh`, `odds_*AHH` / `odds_*AHA` | Asian handicap line (pre-match, close) and its two prices |
| `market_home_prob`, `market_draw_prob`, `market_away_prob` | Implied probabilities (overround-adjusted) |
| `pinnacle_home_prob/draw_prob/away_prob` | Pinnacle-only implied probs (sharpest) |
| `sharp_soft_home_div` | Divergence between sharp (Pinnacle) and soft books — positive = value opportunity |
| `line_vel_*` | Line movement velocity (from snapshots; 0 for historical) |
| `overround` | Total implied probability sum — 1.0; measures book margin |

**Source:** `features/build.py` (`_add_odds`, `_add_market_data`) + `features/odds_features.py`, steps `odds`, `derived_odds`, `market_data`.
**Never a model input:** the `odds_*` and market columns are the benchmark, not a candidate feature of any trainer.
**Gap:** Pinnacle and the Asian handicap are filled for the seasons the site's files carry them only (the audit has each column's fill rate).

#### Odds API market availability (probed 2026-06-01 against historical SA events)

What The Odds API actually offers for Serie A, by endpoint — **memorise this; invalid market×endpoint combos STILL cost credits (422 INVALID_MARKET)**:

| Market | Endpoint | Books available | Status in this repo |
|---|---|---|---|
| `h2h` (1X2) | `/odds/` bulk + `/historical/.../odds/` | many (incl. Pinnacle) | Fetched, used |
| `totals` (O/U goals) | bulk + historical | many | Fetched, used |
| `spreads` (AH goals) | bulk + historical | many | Fetched, used |
| `btts`, `double_chance`, `team_totals`, `draw_no_bet`, `alternate_totals/spreads` | `/events/{id}/odds/` per-event only | varies | Fetched with a key; `alternate_totals` carries the 1.5 line. Only O/U Over 1.5 / 2.5 is bet |
| **`alternate_totals_corners`** | per-event + historical per-event | **Pinnacle ONLY (6/6 SA events), full line ladder 8.0–11.5** | **NOT fetched** by `odds_fetcher.py`. Real sharp market EXISTS. |
| `totals_corners` (standard corner line) | — | — | **INVALID_MARKET (422)** — only the `alternate_` form works |
| **`alternate_totals_cards` / `totals_cards`** | — | **0 books / INVALID_MARKET** | No card market exists for SA at all |

No corners or cards model is on file (measured skill ≤ 0, deleted 2026-12-05): the corners market above is not fetched.

### 6.11 Weather

| Column | Unit | Meaning |
|--------|------|---------|
| `weather_temperature_2m_max/min/mean` | °C | Match-day temperature |
| `weather_apparent_temperature_max/min` | °C | "Feels like" temperature |
| `weather_precipitation_sum`, `weather_rain_sum`, `weather_snowfall_sum` | mm | Total precipitation |
| `weather_wind_speed_10m_max`, `weather_wind_gusts_10m_max` | km/h | Wind |
| `weather_wind_direction_10m_dominant` | degrees | 0-360° |
| `weather_relative_humidity_2m_mean` | % | |

**Source:** `scraper/weather.py` (Open-Meteo), step `weather`: measured on a played row, forecast on a fixture row.

### 6.12 Referee

| Column | Meaning |
|--------|---------|
| `referee` | Referee name (string) |
| `ref_matches_officiated` | Total matches this ref has officiated (in our data) |
| `ref_avg_yellows`, `ref_avg_reds`, `ref_avg_fouls` | Career averages — approximates strictness |
| `ref_strictness_score` | Composite 0-1 score (higher = stricter) |
| `ref_strictness_trend` | Is this ref getting stricter over time? |
| `ref_home_bias`, `ref_home_cards_bias` | Historical card rate home vs away for this ref |
| `ref_home_team_cards`, `ref_away_team_cards` | Cards this ref has given to THIS home/away team historically |
| `ref_vs_home_team_bias`, `ref_vs_away_team_bias` | Ref-vs-team interaction |
| `ref_last_match_reds`, `ref_last_match_cards` | Signal of current ref "temperament" |
| `ref_big_match_cards` | Card tendency in high-pressure matches |
| `ref_regression_signal` | Mean-reversion signal (was this ref recently unusual?) |

**Source:** `features/referee.py`, step `referee`, on the match table's `referee` (ESPN names one after the match, and none since September 2026).
**No trainer may select a `ref_*` column:** nobody names the referee before a match, so a fixture row cannot hold them (`ml.feature_selection.unserved_columns`).

### 6.13 League position + zone flags

| Column | Meaning |
|--------|---------|
| `home_league_pos`, `away_league_pos` | Table position at start of match (1-20) |
| `home_league_points`, `home_league_gd` | Points and goal difference before the match |
| `home_in_relegation_zone` | 1 if position ≥ 18 |
| `home_in_cl_zone` | 1 if position ≤ 4 (Champions League spots) |
| `home_in_el_zone` | 1 if position in [5, 6] (Europa League spots) |
| `home_in_title_race` | 1 if position ≤ 2 |
| `league_position_diff` | home_pos - away_pos (negative = home higher) |
| `home_position_momentum`, `away_position_momentum` | Places gained/lost over last 5 matches |
| `home_points_to_cl_zone`, `home_points_to_relegation` | Distance to qualification / relegation |

**Source:** `features/league_position.py`, steps `league_position` and `league_position_context`.
**Leakage safety:** the table counts only matches dated before the row's own day (same-day results were counted until 2026-12-04).

### 6.14 Strength ratings

| Column | Meaning |
|--------|---------|
| `home_attack_strength` | `team_goals_scored_per_game / league_avg_goals_scored` — league-relative attack rating (1.0 = league average) |
| `home_defense_strength` | `league_avg_goals_conceded / team_goals_conceded_per_game` — higher = better defense |
| `home_xg_attack_strength`, `home_xg_defense_strength` | Same but using xG instead of goals (less noise) |
| `attack_strength_diff`, `defense_strength_diff` | home - away versions |
| `attack_mismatch_score`, `defense_mismatch_score`, `attack_defense_mismatch` | Matchup terms: one side's attack against the other's defence |

**Source:** `features/strength.py::add_strength_ratings()`, step `strength_ratings`.

### 6.15 Squad and cards

| Column | Meaning |
|--------|---------|
| `home_total_yellows`, `away_total_yellows` | The club's yellow cards this season before the match (`features/suspensions.py`, step `suspensions`) |
| `*_es_sq_*` | Who the club fields, from the record's line-ups: squad xG/90, age, rotation against the last eleven, minutes mix, the keeper's goals prevented (`features/espn_features.py`, step `espn_record`) |
| `*_squad_value`, `*_avg_player_value`, `*_median_player_value`, `*_max_player_value`, `squad_value_diff`, `squad_value_ratio` | Transfermarkt market values of the season's squad (step `market_data`) |
| `*_net_squad_delta`, `net_squad_delta_diff`, `*_transfers_in` / `_out`, `*_jan_arrivals`, `*_jan_spend` | Squad changes after a transfer window (step `transfer_impact`) |

**No injury column is in the frame** (`features/injury_impact.py` deleted 2026-12-04): the daily lists start that
day, and a column that is zero when trained and real when served is not a feature. No suspension count either: the
line-up predictor applies the ban rules to the man (`lineup_predictor.is_ban_count`).

### 6.16 Formation

| Column | Meaning |
|--------|---------|
| `home_formation`, `away_formation` | e.g., '4-3-3', '3-5-2' |
| `home_formation_flexibility` | How often this team changes formation (high = adaptable) |
| `formation_matchup_home_rate` | Historical home-win rate for THIS formation-vs-that-formation combination |
| `formation_matchup_draw_rate`, `formation_total_advantage`, `formation_matchup_n` | The pairing's history before the row, and how many matches stand behind it |
| `*_formation_defenders`, `*_formation_forwards`, `*_formation_changed_recently`, `*_expected_formation` | The shape's lines, whether it changed lately, and the shape the club most used before the row |

**Source:** `features/formation_analysis.py`, step `formations`, on the record's line-ups.

### 6.17 Manager

| Column | Meaning |
|--------|---------|
| `home_manager`, `away_manager` | Who was in charge on the match day (`config.managers.resolve_manager`, accents folded: one spelling per man). Filled on 16,221 of 16,224 team-matches; the three blanks are days between two tenures, all before 2013 |
| `{side}_manager_tenure` | The club's matches in the record under this spell, this one included. A spell is a man and his appointment date: a second stay starts at 1, a manager back from a ban carries on |
| `{side}_manager_days` | Days since he was appointed (exact where the match count cannot be: a manager who arrived while the club was outside the record) |
| `{side}_manager_changed` | 1 when the bench changed since the club's previous league match. For a club that was outside the record last season: was he appointed after the last day anybody played before this season? Blank when that cannot be told |
| `{side}_manager_is_new` | Within the first three matches of a spell that began with a change |
| `manager_h2h_matches` | Played matches between the two managers before the row, either way round, at any clubs (max 25: Allegri v Gasperini) |
| `manager_h2h_home_winrate` | Share of those won by today's home manager. **Blank when they have never met** (38% of rows); the trainer writes the fit rows' median into a blank, as it does for `_manager_days` |

**Source:** `features/manager.py`, step `manager`, on names written by the `backfill_managers` pre-step.

**Rewritten 2026-12-05.** Before: the names came from a table typed into `config/managers.py` (wrong man on 639 of the 7,970 team-matches from 2016-17 on, nobody on 591; in 2026-27 15% of rows blank and 12 of 20 clubs under the wrong manager). The head-to-head was computed at a pair's FIRST meeting in a given home/away order and reused for every later one, so `manager_h2h_matches` never exceeded 3 and "never met" read as a 0.0 win rate; O/U 2.5 read that count. A promoted club's long-standing manager was "new" and "changed". `manager_h2h_confidence` (a bucket of the count) is gone.

### `data/external/transfermarkt/manager_history_serie_a.parquet` (who managed each club, dated to the day)

- **3,906 tenures, 45 clubs** (every club of the record since 2005-06, back to each club's first manager). Columns: `team` (the record's name), `manager` (as the site spells it), `start_date`, `end_date` (ISO; blank while in post), `tm_club_id`, `source`, `fetched_at`.
- **Writer:** `scraper/transfermarkt.refresh_manager_history(league, members=None, full=False)`, called by `scripts/data/refresh_transfers.py` on every run (06:00 and 18:00, in and out of the transfer window) with this season's clubs (`current_league_teams`, already read by that job). One request, the league's managers page; a club's own staff-history page is fetched only when that page names somebody the file does not have in post there, when the file has no rows for the club, or when the page does not list one of this season's clubs at all (it is one row per club that HAS a manager: a sacking with nobody appointed yet is a row that disappears). `full=True` re-reads all 45 clubs (one page each, about three minutes). A refusal, an unparsed page or a page that cannot be fetched keeps what is on disk, and one club's failure does not stop the others.
- **Confirmed or not:** each run writes `manager_history_serie_a_status.json` beside the file (`config.managers.manager_history_status`). `confirmed_at` moves only on a run that left nothing open (`config.managers.MANAGER_OPEN_ENDS`): `missing` (a club of the record with no rows), `unparsed`, `unread` (page not fetched), `unconfirmed` (the club's own page and the league's page disagree about who is in post, either way round), `unmapped` (a club on the league's page that is not in the team map), `unknown_members` (this season's clubs could not be read, so an unlisted club could not be noticed). `absent` lists the clubs the league's page did not name; each is re-read.
- **Reader:** `config/managers.py` (`manager_spell`, `resolve_manager`), the only source of who was in charge. No file = every manager column blank.
- **Rules of the lookup** (`_in_charge`): the match on a handover day belongs to the outgoing manager; a stand-in's spell inside a manager's wins while it lasts; rows that end before they start (eleven, all before 1990) hold no day. 140 team-matches are held by more than one tenure.
- **Standing check:** `health_check.check_managers_on_file` (WARNING): a club with a fixture coming and nobody on file, no file, or a file not confirmed for 3 days.

### 6.18 Rest + congestion

| Column | Meaning |
|--------|---------|
| `home_rest_days`, `away_rest_days` | Days since previous match |
| `rest_advantage` | `home_rest_days - away_rest_days` (capped at ±5) |
| `congestion_asymmetry` | One team mid-week, other not? |
| `home_short_rest` | 1 if home had <4 days rest |
| `home_congestion_3`, `home_congestion_5` | League matches in the club's recent days |
| `*_total_congestion_7_including_cups`, `*_total_congestion_14_including_cups`, `*_european_*`, `*_coppa_*`, `*_days_since_european` | League + cup matches from the club's own ESPN calendar, played and still to play. **Blank for a club-season with no calendar on file**, never 0 (step `european_congestion`) |

**Source:** `features/congestion.py` (step `congestion`), `features/european_congestion.py`. A fixture still to play counts toward rest and congestion on purpose.

### 6.19 Draw-specific signals

| Column | Meaning |
|--------|---------|
| `league_draw_rate` | Expanding-window mean draw rate in the league |
| `home_draw_tendency_10`, `home_draw_tendency_5` | Rolling draw frequency for home team |
| `combined_draw_tendency` | Avg of both teams' draw tendency |
| `defense_similarity` | `1 / (1 + |home_def - away_def|)` — similar defenses → higher draw probability |
| `low_scoring_signal` | Avg recent goals conceded (low = defensive matchup) |
| `both_defenses_strong` | min(home_def, away_def) — mutual impermeability |

**Source:** `_add_league_draw_features` in `features/build.py`, step `league_draw`. They are columns a model may select; nothing is laid over the served 1X2 from them.

### 6.20 The rest

- `es_*` (182 columns): the block built on the ESPN record (`features/espn_features.py`): rolling team xG and
  shot quality, squad xG/90, line-up mix.
- `*_shot_*`, `*_xg_share_*`, `*_xg_conceded_share_*` (steps `shot_level_xg`, `situational_xg`): rollups of our
  shot model's xG by situation and zone, from 2012-13 on.
- `ct_*` (step `card_timing`): when a club's cards come.
- Interaction terms (`elo_x_form`, `rest_x_close_elo`, `sharp_soft_x_elo`) and context flags (`is_derby`,
  `is_midweek`, `is_run_in`, kickoff time, season phase).
- Venue (`travel_distance_km`, `altitude_diff`, `home_stadium_capacity`, `*_travel_fatigue`): blank for a club with
  no ground on file (`features.venue.SERIE_A_STADIUMS`).

---

## 7. Join recipes

Each was run against the files on disk on 2026-12-06. Three things bite: the record's tables are keyed on ESPN's
event id, the frame on the canonical id; the shots table types that id as a STRING and the other tables as an int;
the mapping's column is still called `sofascore_id`.

```python
import json
import pandas as pd

# 1. One match's feature row (963 columns)
frame = pd.read_parquet("data/features/features_serie_a.parquet")
row = frame[frame.match_id == "2026-12-06_Milan_Parma"]

# 2. Canonical id -> ESPN event id
mapping = pd.read_parquet("data/parsed/match_id_mapping.parquet")
event = mapping.loc[mapping.match_id == "2026-12-06_Milan_Parma", "sofascore_id"].iloc[0]   # text

# 3. The match's shots, with our xG (match_id is a STRING here)
shots = pd.read_parquet("data/external/sofascore/all_shots_with_xg.parquet")
match_shots = shots[shots.match_id == str(event)]            # 23 shots, xG 1.71
# shot_y < 50 is the shooter's RIGHT: mirror one side to draw both ends of a pitch

# 4. The match's players and line-ups (match_id is an int here)
players = pd.read_parquet("data/external/sofascore/player_match_stats.parquet")
match_players = players[players.match_id == int(event)]      # 32 rows: minutes, goals, total_shots, xg ...
lineups = pd.read_parquet("data/external/espn/lineups.parquet")
match_lineups = lineups[lineups.match_id == int(event)]      # role: starter / substitute

# 5. A played match's closing prices beside its result (blank until the season file has the match)
prices = frame.loc[frame.match_id == "2026-12-06_Milan_Parma",
                   ["result", "odds_PSCH", "odds_PSCD", "odds_PSCA", "odds_AvgC_gt_2.5", "odds_AvgC_lt_2.5"]]

# 6. A fixture: the row it is served on, its 1X2 and its goal row
rows = pd.read_parquet("data/features/upcoming_features_serie_a.parquet")
served = json.load(open("data/upcoming/predictions.json"))   # header: one_x_two_sources, no_row
p = served["predictions"][0]                                  # probabilities, one_x_two_source, component_predictions
its_row = rows[(rows.home_team == p["home_team"]) & (rows.away_team == p["away_team"])]
goal_rows = json.load(open("data/upcoming/goal_predictions.json"))["predictions"]
```

A player across clubs is his `player_id` (one name on two ids: 13 in the record). A fixture recurs every season:
a lookup by the two clubs alone finds last season's match, so carry the date.

---

## 8. Feature provenance — the clean-up after the steps

Run the feature pipeline: `python cli.py features` (entry point: `features.build.build_features()`).

The step table is in section 2 (one table, measured from a real build, so the two cannot drift).

**Cleanup after plugins:**
1. Drop `Unnamed:` / `level_0_` artifacts from HTML parsing
2. Drop constant (zero-variance) columns
3. Drop columns with >95% null
4. Drop numeric columns that copy an earlier column value for value, blanks included (`features.build.identical_columns`).
   Until 2026-12-04 this was "|r| ≥ 0.999 on a random 2,000-row sample", which made the column set depend on the day's rows:
   the same code dropped 37 columns at 18:47 and 42 at 21:34, and the training frame held `odds_AvgH` while the fixture rows held `odds_PSH`.
   Rescaled and near-identical columns now stay (960 columns on 2026-12-04, 8 copies dropped); the trainers choose among inputs.
5. Sanitize column names (XGBoost rejects `<`, `>`, `[`, `]` → replaced with `_lt_`, `_gt_`, etc.)

---

## Per-file audit (generated)

Everything from here to the fantacalcio section is written by `scripts/diagnostics/data_catalog_audit.py` from the
files on disk. `--check` exits 1 when a data file is on disk and not in the audit, or the other way round
(`tests/test_data_catalog_audit.py` runs it on a tree of its own). What a file is FOR is the `DESCRIPTIONS` table in
that module.

<!-- audit:begin (python -m scripts.diagnostics.data_catalog_audit rewrites everything down to audit:end) -->

*Taken 2026-12-09 15:13 from the files on disk: 280 files in 169 entries. Generated: change the data or `DESCRIPTIONS` in `scripts/diagnostics/data_catalog_audit.py` and run it again; an edit here is lost at the next run.*

*Filled % = not null and not an empty string. Distinct counts the filled values. A family of dated or per-season files is one entry, audited on its newest member. "Named in code by" is a text search for the file's name: where to look first, not a proof of who writes it. A name several files share is narrowed to the modules that also name the file's own folder.*

## Audit: `data/parsed/`

### `data/parsed/matches.parquet`

**The match table.** One row per Serie A match since 2005-06 (results from football-data.co.uk's spine, stats from ESPN 2010-11 on, xG from our shot model). Every row is `source="espn"`; `result` says who won. An unplayed fixture is not in it.

- **Size:** 505.1 KB · **Written:** 2026-12-09 15:11
- **Named in code by:** `cli.py`, `config/settings.py`, `features/base.py`, `features/build.py`, `features/formation_analysis.py`, `features/shot_level_xg.py`, `scraper/gazzetta_probabili.py`, `scraper/historical.py` (+22 more) (1 other file has this name: of the 34 modules that name it, those that also name `parsed`)
- **Rows:** 8,120 · **Columns:** 76
- **`match_date`:** 2005-08-27 → 2026-12-07
- **Seasons:** 22 (2005-2006 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 8,120 | '2005-08-27_Fiorentina_Sampdo… | — | — |
| 2 | `season` | object | 100.0% | 22 | '2005-2006' | — | — |
| 3 | `league` | object | 100.0% | 1 | 'serie_a' | — | — |
| 4 | `league_name` | object | 100.0% | 1 | 'Serie A' | — | — |
| 5 | `match_date` | datetime64[ns] | 100.0% | 2,162 | — | 2005-08-27 | 2026-12-07 |
| 6 | `kickoff_time` | object | 34.5% | 20 | '19:45' | — | — |
| 7 | `matchweek` | int64 | 100.0% | 38 | median 19 | 1 | 38 |
| 8 | `home_team` | object | 100.0% | 45 | 'Fiorentina' | — | — |
| 9 | `away_team` | object | 100.0% | 45 | 'Sampdoria' | — | — |
| 10 | `home_score` | float64 | 100.0% | 9 | median 1 | 0 | 8 |
| 11 | `away_score` | float64 | 100.0% | 8 | median 1 | 0 | 7 |
| 12 | `venue` | object | 97.4% | 34 | 'Stadio Artemio Franchi, Fire… | — | — |
| 13 | `attendance` | float64 | 66.6% | 4,073 | median 2.013e+04 | 100 | 8.002e+04 |
| 14 | `referee` | object | 29.5% | 102 | 'G Gava' | — | — |
| 15 | `home_manager` | object | 0.0% | 0 | — | — | — |
| 16 | `away_manager` | object | 0.0% | 0 | — | — | — |
| 17 | `home_captain` | object | 0.0% | 0 | — | — | — |
| 18 | `away_captain` | object | 0.0% | 0 | — | — | — |
| 19 | `home_formation` | object | 76.4% | 21 | '4-1-2-1-2' | — | — |
| 20 | `away_formation` | object | 76.4% | 21 | '4-3-3' | — | — |
| 21 | `home_fouls` | float64 | 99.9% | 39 | median 14 | 1 | 48 |
| 22 | `away_fouls` | float64 | 99.9% | 39 | median 15 | 1 | 41 |
| 23 | `home_corners` | float64 | 99.9% | 22 | median 5 | 0 | 21 |
| 24 | `away_corners` | float64 | 99.9% | 20 | median 4 | 0 | 19 |
| 25 | `home_yellow_cards` | float64 | 100.0% | 8 | median 2 | 0 | 7 |
| 26 | `away_yellow_cards` | float64 | 100.0% | 9 | median 2 | 0 | 8 |
| 27 | `home_red_cards` | float64 | 100.0% | 4 | median 0 | 0 | 3 |
| 28 | `away_red_cards` | float64 | 100.0% | 4 | median 0 | 0 | 3 |
| 29 | `home_shots_on_target_total` | float64 | 99.8% | 41 | median 13 | 1 | 46 |
| 30 | `home_shots_on_target_count` | float64 | 99.8% | 18 | median 5 | 0 | 18 |
| 31 | `away_shots_on_target_total` | float64 | 99.8% | 34 | median 11 | 0 | 34 |
| 32 | `away_shots_on_target_count` | float64 | 99.8% | 17 | median 4 | 0 | 16 |
| 33 | `home_shots_on_target` | float64 | 99.8% | 211 | median 36.36 | 0 | 100 |
| 34 | `away_shots_on_target` | float64 | 99.7% | 167 | median 35.71 | 0 | 250 |
| 35 | `home_ht_score` | float64 | 100.0% | 6 | median 0 | 0 | 5 |
| 36 | `away_ht_score` | float64 | 100.0% | 6 | median 0 | 0 | 5 |
| 37 | `home_xg` | float64 | 67.2% | 4,935 | median 1.358 | 0.0203 | 6.789 |
| 38 | `away_xg` | float64 | 67.2% | 4,853 | median 1.08 | 0 | 6.368 |
| 39 | `home_possession` | float64 | 75.3% | 524 | median 50.55 | 19.7 | 81.8 |
| 40 | `away_possession` | float64 | 75.3% | 524 | median 49.5 | 18.2 | 80.3 |
| 41 | `home_passing_accuracy` | float64 | 75.3% | 350 | median 81.4 | 47.9 | 93.8 |
| 42 | `away_passing_accuracy` | float64 | 75.3% | 357 | median 80.9 | 46.2 | 94.6 |
| 43 | `home_saves` | float64 | 75.3% | 13 | median 2 | 0 | 12 |
| 44 | `away_saves` | float64 | 75.3% | 17 | median 3 | 0 | 17 |
| 45 | `home_cards` | object | 0.0% | 0 | — | — | — |
| 46 | `away_cards` | object | 0.0% | 0 | — | — | — |
| 47 | `home_crosses` | float64 | 75.3% | 63 | median 20 | 0 | 70 |
| 48 | `away_crosses` | float64 | 75.3% | 56 | median 17 | 0 | 59 |
| 49 | `home_touches` | object | 0.0% | 0 | — | — | — |
| 50 | `away_touches` | object | 0.0% | 0 | — | — | — |
| 51 | `home_tackles` | float64 | 75.3% | 41 | median 17 | 0 | 44 |
| 52 | `away_tackles` | float64 | 75.3% | 43 | median 17 | 0 | 45 |
| 53 | `home_interceptions` | float64 | 45.9% | 28 | median 8 | 0 | 28 |
| 54 | `away_interceptions` | float64 | 45.9% | 29 | median 8 | 0 | 31 |
| 55 | `home_aerials_won` | object | 0.0% | 0 | — | — | — |
| 56 | `away_aerials_won` | object | 0.0% | 0 | — | — | — |
| 57 | `home_clearances` | float64 | 75.3% | 59 | median 17 | 0 | 61 |
| 58 | `away_clearances` | float64 | 75.3% | 63 | median 20 | 0 | 62 |
| 59 | `home_offsides` | float64 | 75.3% | 14 | median 2 | 0 | 13 |
| 60 | `away_offsides` | float64 | 75.3% | 12 | median 2 | 0 | 12 |
| 61 | `home_goal_kicks` | object | 0.0% | 0 | — | — | — |
| 62 | `away_goal_kicks` | object | 0.0% | 0 | — | — | — |
| 63 | `home_throw_ins` | object | 0.0% | 0 | — | — | — |
| 64 | `away_throw_ins` | object | 0.0% | 0 | — | — | — |
| 65 | `home_long_balls` | float64 | 75.3% | 91 | median 54 | 0 | 117 |
| 66 | `away_long_balls` | float64 | 75.3% | 89 | median 55 | 0 | 114 |
| 67 | `home_passing_accuracy_count` | float64 | 75.3% | 582 | median 350 | 0 | 887 |
| 68 | `home_passing_accuracy_total` | float64 | 75.3% | 576 | median 430 | 0 | 969 |
| 69 | `away_passing_accuracy_count` | float64 | 75.3% | 563 | median 340 | 0 | 818 |
| 70 | `away_passing_accuracy_total` | float64 | 75.3% | 561 | median 422 | 0 | 902 |
| 71 | `home_saves_count` | object | 0.0% | 0 | — | — | — |
| 72 | `home_saves_total` | object | 0.0% | 0 | — | — | — |
| 73 | `away_saves_count` | object | 0.0% | 0 | — | — | — |
| 74 | `away_saves_total` | object | 0.0% | 0 | — | — | — |
| 75 | `data_source` | object | 100.0% | 2 | 'football-data.co.uk' | — | — |
| 76 | `result` | object | 100.0% | 3 | 'H' | — | — |

### `data/parsed/club_calendars.json`

Which club-season has a calendar on file: a club-season not in it gets blank cup columns, never 0.

- **Size:** 15.7 KB · **Written:** 2026-12-09 15:11
- **Named in code by:** `features/european_congestion.py`, `scripts/data/build_espn_record.py`, `scripts/pipeline/health_check.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'seasons'` | dict[17] | records with `Milan`, `Roma`, `Bari`, `Bologna`, `Brescia`, `Fiorentina`, `Inter`, `Juventus`, `Lazio`, `Lecce`, `Napoli`, `Parma`, `Udinese`, `Chievo` (+6 more) |

### `data/parsed/coppa_italia_matches.json`

Every Coppa Italia tie from the same calendars.

- **Size:** 113.6 KB · **Written:** 2026-12-05 18:01
- **Named in code by:** `features/european_congestion.py`, `scripts/data/build_espn_record.py`
- **Top level:** a list of 627
- **A record's fields:** `event_id`, `date`, `home_team`, `away_team`, `competition`, `season`, `played`, `source`

### `data/parsed/european_matches.json`

Every UEFA match of a Serie A club from the clubs' ESPN calendars, played and still to play (`build_espn_record.write_cup_matches`): the cup-congestion columns read it.

- **Size:** 204.8 KB · **Written:** 2026-12-08 18:05
- **Named in code by:** `features/european_congestion.py`, `scripts/data/build_espn_record.py`
- **Top level:** a list of 1,124
- **A record's fields:** `event_id`, `date`, `home_team`, `away_team`, `competition`, `season`, `played`, `source`

### `data/parsed/goal_timeline.parquet`

One row per goal with its minute bin, built from the incidents (`goal_process.build_goal_timeline`): the goal-timing simulator's input.

- **Size:** 167.3 KB · **Written:** 2026-12-08 04:08
- **Named in code by:** `scripts/betting/picks.py`, `scripts/data/live_espn.py`, `scripts/models/goal_process.py`
- **Rows:** 16,822 · **Columns:** 11
- **Seasons:** 17 (2010-2011 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 5,760 | '2010-08-28_Udinese_Genoa' | — | — |
| 2 | `sofascore_id` | int64 | 100.0% | 5,760 | median 5.225e+05 | 3.046e+05 | 4.019e+08 |
| 3 | `season` | object | 100.0% | 17 | '2010-2011' | — | — |
| 4 | `league` | object | 100.0% | 1 | 'serie_a' | — | — |
| 5 | `side` | object | 100.0% | 2 | 'away' | — | — |
| 6 | `minute` | int64 | 100.0% | 90 | median 52 | 1 | 90 |
| 7 | `added_time` | int64 | 100.0% | 14 | median 0 | 0 | 14 |
| 8 | `bin` | int64 | 100.0% | 92 | median 52 | 0 | 91 |
| 9 | `half` | int64 | 100.0% | 2 | median 2 | 1 | 2 |
| 10 | `goal_type` | object | 100.0% | 3 | 'regular' | — | — |
| 11 | `source_mtime` | float64 | 100.0% | 1 | median 1.797e+09 | 1.797e+09 | 1.797e+09 |

### `data/parsed/goal_timeline_universe.parquet`

The matches the goal timeline covers (a match with no goal is a row here and none there).

- **Size:** 64.0 KB · **Written:** 2026-12-08 04:08
- **Named in code by:** `scripts/models/goal_process.py`
- **Rows:** 6,218 · **Columns:** 3
- **Seasons:** 17 (2010-2011 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 6,218 | '2010-08-28_Roma_Cesena' | — | — |
| 2 | `season` | object | 100.0% | 17 | '2010-2011' | — | — |
| 3 | `league` | object | 100.0% | 1 | 'serie_a' | — | — |

### `data/parsed/match_id_mapping.parquet`

Canonical `{date}_{home}_{away}` id against the source's numeric id.

- **Size:** 154.5 KB · **Written:** 2026-12-07 16:49
- **Named in code by:** `features/shot_level_xg.py`, `features/situational_xg.py`, `scraper/sofascore_events.py`, `scripts/data/build_espn_record.py`, `scripts/data/write_shot_level_xg.py`, `scripts/models/goal_process.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/refresh_weekly_data.py`
- **Rows:** 8,120 · **Columns:** 7
- **`match_date`:** 2005-08-27 → 2026-12-07
- **Seasons:** 22 (2005-2006 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 8,120 | '2005-08-27_Fiorentina_Sampdo… | — | — |
| 2 | `match_date` | datetime64[ns] | 100.0% | 2,162 | — | 2005-08-27 | 2026-12-07 |
| 3 | `home_team` | object | 100.0% | 45 | 'Fiorentina' | — | — |
| 4 | `away_team` | object | 100.0% | 45 | 'Sampdoria' | — | — |
| 5 | `season` | object | 100.0% | 22 | '2005-2006' | — | — |
| 6 | `league` | object | 100.0% | 1 | 'serie_a' | — | — |
| 7 | `sofascore_id` | object | 76.6% | 6,220 | '304673' | — | — |

## Audit: `data/external/`

### `data/external/weather.parquet`

Measured weather per played match (Open-Meteo archive).

- **Size:** 201.9 KB · **Written:** 2026-12-04 20:26
- **Named in code by:** `features/build.py`, `scraper/weather.py`
- **Rows:** 8,110 · **Columns:** 13

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 8,110 | '2026-11-29_Udinese_Fiorentin… | — | — |
| 2 | `weather_temperature_2m_max` | float64 | 100.0% | 366 | median 16.3 | -6.1 | 38.1 |
| 3 | `weather_temperature_2m_min` | float64 | 100.0% | 334 | median 8.5 | -18.4 | 26.5 |
| 4 | `weather_temperature_2m_mean` | float64 | 100.0% | 336 | median 12.4 | -11.3 | 30.3 |
| 5 | `weather_apparent_temperature_max` | float64 | 100.0% | 431 | median 15 | -9.7 | 40.6 |
| 6 | `weather_apparent_temperature_min` | float64 | 100.0% | 407 | median 6.6 | -22.6 | 31.6 |
| 7 | `weather_precipitation_sum` | float64 | 100.0% | 404 | median 0 | 0 | 100.4 |
| 8 | `weather_rain_sum` | float64 | 100.0% | 400 | median 0 | 0 | 100.4 |
| 9 | `weather_snowfall_sum` | float64 | 100.0% | 59 | median 0 | 0 | 11.2 |
| 10 | `weather_wind_speed_10m_max` | float64 | 100.0% | 358 | median 11.8 | 3.1 | 52.9 |
| 11 | `weather_wind_gusts_10m_max` | float64 | 100.0% | 218 | median 27.4 | 6.8 | 122.4 |
| 12 | `weather_wind_direction_10m_dominant` | float64 | 100.0% | 361 | median 146 | 0 | 360 |
| 13 | `weather_relative_humidity_2m_mean` | float64 | 100.0% | 69 | median 78 | 28 | 99 |

### `data/external/weather_forecast.parquet`

Forecast weather for the fixtures still to play.

- **Size:** 13.1 KB · **Written:** 2026-12-09 14:48
- **Named in code by:** `features/build.py`, `scraper/weather.py`
- **Rows:** 24 · **Columns:** 16

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 24 | '2026-12-05_Monza_Como' | — | — |
| 2 | `weather_temperature_2m_max` | float64 | 100.0% | 23 | median 10.6 | 2.3 | 17.7 |
| 3 | `weather_temperature_2m_min` | float64 | 100.0% | 23 | median 2.25 | -2.8 | 10.7 |
| 4 | `weather_temperature_2m_mean` | float64 | 100.0% | 23 | median 5.95 | -0.1 | 14.1 |
| 5 | `weather_apparent_temperature_max` | float64 | 100.0% | 24 | median 8.4 | -0.3 | 15.2 |
| 6 | `weather_apparent_temperature_min` | float64 | 100.0% | 21 | median -0.8 | -5.6 | 9.3 |
| 7 | `weather_precipitation_sum` | float64 | 100.0% | 6 | median 0 | 0 | 30.6 |
| 8 | `weather_rain_sum` | float64 | 100.0% | 6 | median 0 | 0 | 9.2 |
| 9 | `weather_snowfall_sum` | float64 | 100.0% | 1 | median 0 | 0 | 0 |
| 10 | `weather_wind_speed_10m_max` | float64 | 100.0% | 22 | median 6.8 | 3.1 | 29.1 |
| 11 | `weather_wind_gusts_10m_max` | float64 | 100.0% | 21 | median 17.3 | 7.9 | 56.9 |
| 12 | `weather_wind_direction_10m_dominant` | float64 | 100.0% | 24 | median 171.5 | 12 | 355 |
| 13 | `weather_relative_humidity_2m_mean` | float64 | 100.0% | 21 | median 79.5 | 50 | 98 |
| 14 | `is_forecast` | bool | 100.0% | 1 | true 100% | — | — |
| 15 | `forecast_fetched_at` | object | 100.0% | 10 | '2026-12-05T03:45:11.665893+0… | — | — |
| 16 | `forecast_for` | object | 100.0% | 9 | '2026-12-05' | — | — |

### `data/external/desks/fantacalcio_asked.json`

When fantacalcio.it's probable line-ups page was last asked and how it went (`asked_at`, `outcome`, `refused`), written at every request (`scripts/fantacalcio/probabili.py::_asked`); the press step waits 2h after a failure and 6h after a refusal (`press_lineups.read_desks`).

- **Size:** 83 B · **Written:** 2026-12-09 13:03
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'asked_at'` | str | `'2026-12-09T18:03:44.208722+00:00'` |
| `'outcome'` | str | `'ok'` |
| `'refused'` | bool | `False` |

### `data/external/desks/sosfanta_asked.json`

The same for SosFanta's page.

- **Size:** 83 B · **Written:** 2026-12-09 13:03
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'asked_at'` | str | `'2026-12-09T18:03:44.672845+00:00'` |
| `'outcome'` | str | `'ok'` |
| `'refused'` | bool | `False` |

### `data/external/espn/cup_lineups.parquet`

Who started and who was on the bench in a Serie A club's matches OUTSIDE the league, one row per athlete per match with his minutes (`build_espn_record.write_cup_lineups`, from `external/espn/cups/`; a match with no usable sheet is one marker row with no player). The line-up predictor reads it: who was rested in a tie since the last league match, who started the pre-season. Sheets from 2010-11.

- **Size:** 803.4 KB · **Written:** 2026-12-09 03:00
- **Named in code by:** `scripts/data/build_espn_record.py`, `scripts/data/press_lineups.py`, `scripts/pipeline/health_check.py`, `scripts/prediction/lineup_predictor.py`
- **Rows:** 82,839 · **Columns:** 17
- **`date`:** 2010-07-29 → 2026-12-08
- **Seasons:** 17 (2010-2011 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | int64 | 100.0% | 2,111 | median 5.857e+05 | 3.045e+05 | 4.019e+08 |
| 2 | `season` | object | 99.8% | 17 | '2010-2011' | — | — |
| 3 | `date` | object | 99.8% | 1,113 | '2010-07-29' | — | — |
| 4 | `kickoff_utc` | datetime64[ns, UTC] | 99.8% | 1,662 | — | 2010-07-29 | 2026-12-08 |
| 5 | `competition` | object | 99.8% | 15 | 'uefa.europa' | — | — |
| 6 | `team` | object | 99.8% | 318 | 'Juventus' | — | — |
| 7 | `opponent` | object | 99.8% | 320 | 'Shamrock Rovers' | — | — |
| 8 | `is_home` | boolean | 99.8% | 2 | true 50% | — | — |
| 9 | `formation` | object | 75.5% | 21 | '4-2-3-1' | — | — |
| 10 | `player_id` | float64 | 99.8% | 14,530 | median 1.8e+05 | 2663 | 5.334e+06 |
| 11 | `player_name` | object | 99.8% | 14,324 | 'Marco Storari' | — | — |
| 12 | `shirt_number` | float64 | 99.6% | 101 | median 19 | 1 | 205 |
| 13 | `role` | object | 99.8% | 2 | 'starter' | — | — |
| 14 | `position` | object | 56.7% | 4 | 'G' | — | — |
| 15 | `position_detail` | object | 98.5% | 26 | 'G' | — | — |
| 16 | `minutes` | float64 | 99.7% | 91 | median 45 | 0 | 90 |
| 17 | `source_mtime` | float64 | 100.0% | 2,111 | median 1.797e+09 | 1.797e+09 | 1.797e+09 |

### `data/external/espn/lineups.parquet`

Who started and who sat on the bench, one row per athlete per match (`espn_record.roster_entries`: one row per athlete, a side over eleven settled on the summary's own evidence).

- **Size:** 1.4 MB · **Written:** 2026-12-08 02:49
- **Named in code by:** `features/formation_analysis.py`, `scraper/espn_archive.py`, `scripts/data/build_espn_record.py`, `scripts/data/press_lineups.py`, `scripts/pipeline/health_check.py`, `scripts/prediction/lineup_predictor.py`, `web/app.py`
- **Rows:** 273,829 · **Columns:** 14
- **`date`:** 2010-08-28 → 2026-12-07
- **Seasons:** 17 (2010-2011 → 2026-2027)
- **`source`:** espn 273,829

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | int64 | 100.0% | 6,218 | median 5.226e+05 | 3.046e+05 | 4.019e+08 |
| 2 | `season` | object | 100.0% | 17 | '2010-2011' | — | — |
| 3 | `date` | object | 100.0% | 1,798 | '2010-08-28' | — | — |
| 4 | `team` | object | 100.0% | 41 | 'Udinese' | — | — |
| 5 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 6 | `formation` | object | 99.7% | 22 | '3-4-2-1' | — | — |
| 7 | `player_id` | int64 | 100.0% | 4,350 | median 1.617e+05 | 2663 | 5.335e+06 |
| 8 | `player_name` | object | 100.0% | 4,332 | 'Samir Handanovic' | — | — |
| 9 | `shirt_number` | float64 | 100.0% | 99 | median 19 | 1 | 99 |
| 10 | `role` | object | 100.0% | 2 | 'starter' | — | — |
| 11 | `position` | object | 94.1% | 4 | 'G' | — | — |
| 12 | `position_detail` | object | 96.5% | 26 | 'G' | — | — |
| 13 | `formation_place` | float64 | 58.8% | 12 | median 0 | 0 | 11 |
| 14 | `source` | object | 100.0% | 1 | 'espn' | — | — |

### `data/external/espn/matches.parquet`

The ESPN record's own match rows as parsed from the raw archive, before they are laid over the spine into `parsed/matches.parquet`.

- **Size:** 521.2 KB · **Written:** 2026-12-08 02:49
- **Named in code by:** `cli.py`, `config/settings.py`, `features/build.py`, `features/espn_features.py`, `features/formation_analysis.py`, `scraper/gazzetta_probabili.py`, `scraper/historical.py`, `scripts/analysis/feedback_analyzer.py` (+12 more) (1 other file has this name: of the 34 modules that name it, those that also name `espn`)
- **Rows:** 6,220 · **Columns:** 64
- **`date`:** 2010-08-28 → 2026-12-07
- **Seasons:** 17 (2010-2011 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `event_id` | int64 | 100.0% | 6,220 | median 5.225e+05 | 3.046e+05 | 4.019e+08 |
| 2 | `season` | object | 100.0% | 17 | '2010-2011' | — | — |
| 3 | `kickoff_utc` | datetime64[ns, UTC] | 100.0% | 4,165 | — | 2010-08-28 | 2026-12-07 |
| 4 | `date` | object | 100.0% | 1,798 | '2010-08-28' | — | — |
| 5 | `home_team` | object | 100.0% | 41 | 'Udinese' | — | — |
| 6 | `away_team` | object | 100.0% | 41 | 'Genoa' | — | — |
| 7 | `home_score` | int64 | 100.0% | 9 | median 1 | 0 | 8 |
| 8 | `away_score` | int64 | 100.0% | 8 | median 1 | 0 | 7 |
| 9 | `matchweek` | int64 | 100.0% | 38 | median 19 | 1 | 38 |
| 10 | `venue` | object | 99.9% | 58 | 'Bluenergy Stadium' | — | — |
| 11 | `city` | object | 94.9% | 36 | 'Udine' | — | — |
| 12 | `attendance` | float64 | 87.0% | 4,073 | median 2.013e+04 | 100 | 8.002e+04 |
| 13 | `referee` | object | 38.5% | 102 | 'G Rocchi' | — | — |
| 14 | `home_formation` | object | 99.7% | 21 | '3-4-2-1' | — | — |
| 15 | `away_formation` | object | 99.7% | 21 | '3-4-3' | — | — |
| 16 | `home_ht_score` | float64 | 100.0% | 6 | median 0 | 0 | 5 |
| 17 | `away_ht_score` | float64 | 100.0% | 6 | median 0 | 0 | 5 |
| 18 | `home_possession` | float64 | 98.3% | 524 | median 50.55 | 19.7 | 81.8 |
| 19 | `home_shots` | float64 | 98.3% | 42 | median 14 | 1 | 47 |
| 20 | `home_shots_on_target` | float64 | 98.3% | 18 | median 4 | 0 | 18 |
| 21 | `home_blocked_shots` | float64 | 98.3% | 18 | median 3 | 0 | 18 |
| 22 | `home_corners` | float64 | 98.3% | 22 | median 5 | 0 | 21 |
| 23 | `home_fouls` | float64 | 98.3% | 29 | median 13 | 1 | 29 |
| 24 | `home_offsides` | float64 | 98.3% | 14 | median 2 | 0 | 13 |
| 25 | `home_saves` | float64 | 98.3% | 13 | median 2 | 0 | 12 |
| 26 | `home_yellow_cards` | float64 | 98.3% | 8 | median 2 | 0 | 7 |
| 27 | `home_red_cards` | float64 | 98.3% | 4 | median 0 | 0 | 3 |
| 28 | `home_passes` | float64 | 98.3% | 576 | median 430 | 0 | 969 |
| 29 | `home_accurate_passes` | float64 | 98.3% | 582 | median 350 | 0 | 887 |
| 30 | `home_crosses` | float64 | 98.3% | 63 | median 20 | 0 | 70 |
| 31 | `home_accurate_crosses` | float64 | 98.3% | 20 | median 5 | 0 | 19 |
| 32 | `home_long_balls` | float64 | 98.3% | 91 | median 54 | 0 | 117 |
| 33 | `home_accurate_long_balls` | float64 | 98.3% | 80 | median 28 | 0 | 93 |
| 34 | `home_tackles` | float64 | 98.3% | 41 | median 17 | 0 | 44 |
| 35 | `home_tackles_won` | float64 | 98.3% | 33 | median 11 | 0 | 32 |
| 36 | `home_interceptions` | float64 | 59.9% | 28 | median 8 | 0 | 28 |
| 37 | `home_clearances` | float64 | 98.3% | 59 | median 17 | 0 | 61 |
| 38 | `home_penalty_goals` | float64 | 98.3% | 5 | median 0 | 0 | 4 |
| 39 | `home_penalty_shots` | float64 | 98.3% | 4 | median 0 | 0 | 3 |
| 40 | `away_possession` | float64 | 98.3% | 524 | median 49.5 | 18.2 | 80.3 |
| 41 | `away_shots` | float64 | 98.3% | 35 | median 11 | 0 | 39 |
| 42 | `away_shots_on_target` | float64 | 98.3% | 16 | median 4 | 0 | 15 |
| 43 | `away_blocked_shots` | float64 | 98.3% | 16 | median 3 | 0 | 16 |
| 44 | `away_corners` | float64 | 98.3% | 20 | median 4 | 0 | 19 |
| 45 | `away_fouls` | float64 | 98.3% | 30 | median 14 | 1 | 32 |
| 46 | `away_offsides` | float64 | 98.3% | 12 | median 2 | 0 | 12 |
| 47 | `away_saves` | float64 | 98.3% | 17 | median 3 | 0 | 17 |
| 48 | `away_yellow_cards` | float64 | 98.3% | 9 | median 2 | 0 | 8 |
| 49 | `away_red_cards` | float64 | 98.3% | 4 | median 0 | 0 | 3 |
| 50 | `away_passes` | float64 | 98.3% | 561 | median 422 | 0 | 902 |
| 51 | `away_accurate_passes` | float64 | 98.3% | 563 | median 340 | 0 | 818 |
| 52 | `away_crosses` | float64 | 98.3% | 56 | median 17 | 0 | 59 |
| 53 | `away_accurate_crosses` | float64 | 98.3% | 19 | median 4 | 0 | 19 |
| 54 | `away_long_balls` | float64 | 98.3% | 89 | median 55 | 0 | 114 |
| 55 | `away_accurate_long_balls` | float64 | 98.3% | 70 | median 27 | 0 | 87 |
| 56 | `away_tackles` | float64 | 98.3% | 43 | median 17 | 0 | 45 |
| 57 | `away_tackles_won` | float64 | 98.3% | 35 | median 11 | 0 | 42 |
| 58 | `away_interceptions` | float64 | 59.9% | 29 | median 8 | 0 | 31 |
| 59 | `away_clearances` | float64 | 98.3% | 63 | median 20 | 0 | 62 |
| 60 | `away_penalty_goals` | float64 | 98.3% | 4 | median 0 | 0 | 3 |
| 61 | `away_penalty_shots` | float64 | 98.3% | 4 | median 0 | 0 | 3 |
| 62 | `source_mtime` | float64 | 100.0% | 6,220 | median 1.796e+09 | 1.796e+09 | 1.797e+09 |
| 63 | `home_xg` | float64 | 87.7% | 4,935 | median 1.358 | 0.0203 | 6.789 |
| 64 | `away_xg` | float64 | 87.7% | 4,853 | median 1.08 | 0 | 6.368 |

### `data/external/espn/players.parquet`

The player directory of the record: one row per ESPN athlete id (name, position, date of birth, height, nationality where ESPN holds them).

- **Size:** 251.4 KB · **Written:** 2026-12-09 15:11
- **Named in code by:** `config/settings.py`, `features/espn_features.py`, `scripts/data/build_espn_record.py`, `scripts/data/build_player_metadata.py`, `scripts/fantacalcio/backtest.py`, `scripts/fantacalcio/build_auction_board.py`, `scripts/fantacalcio/build_auction_page.py`, `scripts/prediction/lineup_predictor.py` (+1 more)
- **Rows:** 4,350 · **Columns:** 25

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `player_id` | int64 | 100.0% | 4,350 | median 2.108e+05 | 2663 | 5.335e+06 |
| 2 | `player_name` | object | 100.0% | 4,331 | 'Javier Zanetti' | — | — |
| 3 | `first_date` | object | 100.0% | 1,009 | '2010-08-30' | — | — |
| 4 | `last_date` | object | 100.0% | 938 | '2014-05-18' | — | — |
| 5 | `last_team` | object | 100.0% | 41 | 'Inter' | — | — |
| 6 | `clubs` | int64 | 100.0% | 9 | median 1 | 1 | 9 |
| 7 | `squads` | int64 | 100.0% | 370 | median 30 | 1 | 603 |
| 8 | `appearances` | float64 | 72.5% | 309 | median 27 | 1 | 464 |
| 9 | `starts` | float64 | 72.5% | 270 | median 16 | 0 | 462 |
| 10 | `minutes` | float64 | 72.5% | 2,253 | median 1496 | 1 | 4.131e+04 |
| 11 | `goals` | float64 | 72.5% | 88 | median 1 | 0 | 201 |
| 12 | `assists` | float64 | 72.5% | 63 | median 1 | 0 | 83 |
| 13 | `shots` | float64 | 72.5% | 350 | median 13 | 0 | 1120 |
| 14 | `shots_on_target` | float64 | 72.5% | 181 | median 4 | 0 | 465 |
| 15 | `yellow_cards` | float64 | 72.5% | 79 | median 3 | 0 | 92 |
| 16 | `red_cards` | float64 | 72.5% | 10 | median 0 | 0 | 9 |
| 17 | `xg` | float64 | 66.5% | 2,286 | median 1.008 | 0 | 163.4 |
| 18 | `xa` | float64 | 66.5% | 2,271 | median 0.7801 | 0 | 73.59 |
| 19 | `position` | object | 100.0% | 4 | 'M' | — | — |
| 20 | `date_of_birth` | object | 98.9% | 3,427 | '1973-08-10' | — | — |
| 21 | `height_cm` | float64 | 89.2% | 20 | median 182.9 | 81.3 | 205.7 |
| 22 | `weight_kg` | float64 | 82.9% | 52 | median 76.2 | 52.2 | 167.8 |
| 23 | `citizenship` | object | 94.8% | 116 | 'Argentina' | — | — |
| 24 | `listed_position` | object | 100.0% | 4 | 'M' | — | — |
| 25 | `has_profile` | bool | 100.0% | 1 | true 100% | — | — |

### `data/external/gazzetta/live_state.json`

When the live page was last asked and what came back (new, unchanged, refused, unreachable, no_lineups), and when it last answered: the 2h gap between requests and the health check read it.

- **Size:** 123 B · **Written:** 2026-12-09 14:55
- **Named in code by:** `scraper/gazzetta_probabili.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'asked_at'` | str | `'2026-12-09T19:55:19.792916+00:00'` |
| `'outcome'` | str | `'unchanged'` |
| `'answered_at'` | str | `'2026-12-09T19:55:19.792916+00:00'` |

### `data/external/gazzetta/press_lineups.parquet`

The same rows joined to the record: the fixture each capture was written for (`match_id`, `kickoff_utc`, `lead_h` = hours before kickoff) and each name's `player_id` (surname and shirt number against the club's squads; blank when the record cannot say who he is). `scripts/data/press_lineups.py`. The line-up predictor's press inputs.

- **Size:** 980.0 KB · **Written:** 2026-12-09 14:36
- **Named in code by:** `scripts/data/press_lineups.py`, `scripts/prediction/lineup_predictor.py`
- **Rows:** 224,207 · **Columns:** 16
- **Seasons:** 6 (2021-2022 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `captured_at` | datetime64[ns, UTC] | 100.0% | 559 | — | 2021-11-30 | 2026-12-09 |
| 2 | `match_id` | int64 | 100.0% | 1,590 | median 6.794e+05 | 6.145e+05 | 4.019e+08 |
| 3 | `season` | object | 100.0% | 6 | '2021-2022' | — | — |
| 4 | `kickoff_utc` | datetime64[ns, UTC] | 100.0% | 1,330 | — | 2021-11-30 | 2026-12-14 |
| 5 | `lead_h` | float64 | 100.0% | 3,382 | median 39 | 1.501 | 185.9 |
| 6 | `team` | object | 100.0% | 27 | 'Fiorentina' | — | — |
| 7 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 8 | `formation` | object | 100.0% | 15 | '4-3-3' | — | — |
| 9 | `coach` | object | 100.0% | 156 | 'Italiano' | — | — |
| 10 | `name` | object | 100.0% | 3,692 | 'TERRACCIANO' | — | — |
| 11 | `number` | float64 | 83.0% | 100 | median 20 | 1 | 147 |
| 12 | `player_id` | Int64 | 97.7% | 1,942 | median 2.507e+05 | 6729 | 5.334e+06 |
| 13 | `role` | object | 100.0% | 5 | 'starter' | — | — |
| 14 | `note` | object | 12.5% | 448 | 'da valutare' | — | — |
| 15 | `warned` | bool | 100.0% | 2 | true 5% | — | — |
| 16 | `ballot_pct` | float64 | 9.5% | 20 | median 45 | 10 | 90 |

### `data/external/gazzetta/probabili.parquet`

The press's probable line-ups as parsed from the captures: one row per man per club per match per capture (role: starter, bench, out, banned, other; the shirt number; the share of a contested place). Names as the paper writes them, no ids (`scraper.gazzetta_probabili.build_table`, incremental: a capture is parsed once).

- **Size:** 872.8 KB · **Written:** 2026-12-09 14:36
- **Named in code by:** `scraper/gazzetta_probabili.py`, `scripts/data/press_lineups.py`
- **Rows:** 287,380 · **Columns:** 16

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `captured_at` | datetime64[ns, UTC] | 100.0% | 564 | — | 2021-11-30 | 2026-12-09 |
| 2 | `home` | object | 100.0% | 27 | 'Atalanta' | — | — |
| 3 | `away` | object | 100.0% | 27 | 'Venezia' | — | — |
| 4 | `when` | object | 100.0% | 1,423 | 'Martedì 30 novembre - 18.30' | — | — |
| 5 | `updated` | object | 100.0% | 3,330 | 'Ultimo aggiornamento: 30 nov… | — | — |
| 6 | `team` | object | 100.0% | 27 | 'Atalanta' | — | — |
| 7 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 8 | `formation` | object | 100.0% | 15 | '3-4-1-2' | — | — |
| 9 | `coach` | object | 100.0% | 156 | 'Gasperini' | — | — |
| 10 | `name` | object | 100.0% | 3,722 | 'MUSSO' | — | — |
| 11 | `number` | float64 | 82.8% | 100 | median 20 | 1 | 147 |
| 12 | `role` | object | 100.0% | 5 | 'starter' | — | — |
| 13 | `note` | object | 12.3% | 467 | '10 giorni' | — | — |
| 14 | `warned` | bool | 100.0% | 2 | true 5% | — | — |
| 15 | `ballot_pct` | float64 | 9.9% | 20 | median 49 | 10 | 90 |
| 16 | `ballot_with` | object | 9.9% | 1,524 | 'Toloi' | — | — |

### `data/external/gazzetta/wayback_index.json`

The Internet Archive's list of captures of the page (stamp, status, digest): what the backfill still has to ask for.

- **Size:** 347.2 KB · **Written:** 2026-12-07 16:32
- **Named in code by:** `scraper/gazzetta_probabili.py`
- **Top level:** a list of 2,454
- **A record's fields:** `timestamp`, `original`, `digest`

### `data/external/injuries/.last_attempt.json`

When the day's injury list was last asked for (a list that cannot be taken is asked again after `SCRAPE_RETRY_HOURS`).

- **Size:** 51 B · **Written:** 2026-12-09 08:00
- **Named in code by:** `scraper/injuries.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'serie_a'` | str | `'2026-12-09T13:00:03.742521+00:00'` |

### `data/external/injuries/injuries_{date}.parquet`

The day's Transfermarkt injury list, one file per day since 2026-12-04 (`scraper.injuries.get_current_injuries`). Not a feature source; the line-up predictor leaves a listed man out.

- **Family:** 6 files, `injuries_2026-12-04.parquet` → `injuries_2026-12-09.parquet` (45.6 KB in all); audited: `injuries_2026-12-09.parquet`
- **Size:** 7.5 KB · **Written:** 2026-12-09 08:00
- **Named in code by:** `scraper/injuries.py`, `scripts/fantacalcio/build_auction_board.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/ensemble_prediction_engine.py`, `scripts/prediction/generate_epl_supplementary.py`, `scripts/prediction/lineup_predictor.py`, `web/app.py`
- **Rows:** 67 · **Columns:** 8
- **`scraped_at`:** 2026-12-09 → 2026-12-09
- **`source`:** transfermarkt 67

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `player_name` | object | 100.0% | 67 | 'Marco Carnesecchi' | — | — |
| 2 | `team` | object | 100.0% | 20 | 'Atalanta' | — | — |
| 3 | `injury_type` | object | 100.0% | 36 | 'Meniscus tear' | — | — |
| 4 | `start_date` | object | 0.0% | 0 | — | — | — |
| 5 | `expected_return` | object | 59.7% | 25 | 2026-12-31 | — | — |
| 6 | `is_currently_out` | bool | 100.0% | 1 | true 100% | — | — |
| 7 | `source` | object | 100.0% | 1 | 'transfermarkt' | — | — |
| 8 | `scraped_at` | datetime64[ns, UTC] | 100.0% | 67 | — | 2026-12-09 | 2026-12-09 |

### `data/external/odds/I1_{yyzz}.csv`

football-data.co.uk's season file: results and closing prices from several books. The results spine of the match table and the price history the market benchmark reads.

- **Family:** 22 files, `I1_0506.csv` → `I1_2627.csv` (2.6 MB in all); audited: `I1_2627.csv`
- **Size:** 64.9 KB · **Written:** 2026-12-08 21:05
- **Named in code by:** `features/build.py`, `scraper/odds.py`, `scripts/betting/auto_settle.py`, `scripts/betting/bet_journal.py`, `scripts/betting/betting_unified.py`, `scripts/betting/clv_capture.py`, `scripts/betting/inplay.py`, `scripts/betting/ledger.py` (+18 more)
- **Rows:** 140 · **Columns:** 113
- **Columns:** `Ã¯Â»Â¿Div`, `Date`, `Time`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `HTHG`, `HTAG`, `HTR`, `HxG`, `AxG`, `HS`, `AS`, `HST`, `AST`, `HF`, `AF`, `HC`, `AC`, `HY`, `AY`, `HR`, `AR`, `B365H`, `B365D`, `B365A`, `BFDH`, `BFDD`, `BFDA`, `BVH`, `BVD`, `BVA`, `BWH`, `BWD`, `BWA`, `PPH`, `PPD`, `PPA`, `SKBH`, `SKBD`, `SKBA`, `MaxH`, `MaxD`, `MaxA`, `AvgH`, `AvgD`, `AvgA`, `BFEH`, `BFED`, `BFEA`, `B365>2.5`, `B365<2.5`, `Max>2.5`, `Max<2.5`, `Avg>2.5`, `Avg<2.5`, `BFE>2.5`, `BFE<2.5` (+53 more)

### `data/external/sofascore/all_shots_with_xg.parquet`

One row per shot with its coordinates (2012-13 on) and our shot model's xG (`data/models/shot_xg/`). `match_id` is a STRING here and an int in the other tables.

- **Size:** 3.1 MB · **Written:** 2026-12-08 02:49
- **Named in code by:** `features/_utils.py`, `features/build.py`, `features/espn_features.py`, `features/shot_level_xg.py`, `scripts/betting/player_predictions.py`, `scripts/data/build_espn_record.py`, `scripts/data/write_shot_level_xg.py`, `scripts/models/goal_process.py` (+2 more)
- **Rows:** 140,852 · **Columns:** 37
- **Seasons:** 15 (2012-2013 → 2026-2027)
- **`source`:** espn 140,852

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `season` | object | 100.0% | 15 | '2012-2013' | — | — |
| 2 | `match_id` | object | 100.0% | 5,456 | '352087' | — | — |
| 3 | `is_home` | bool | 100.0% | 2 | true 55% | — | — |
| 4 | `player_id` | float64 | 99.9% | 2,335 | median 1.648e+05 | 2663 | 3.123e+06 |
| 5 | `player_name` | object | 100.0% | 2,409 | 'Manuel Pasqual' | — | — |
| 6 | `shot_x` | float64 | 96.8% | 496 | median 14 | 0 | 67.1 |
| 7 | `shot_y` | float64 | 96.8% | 868 | median 50.1 | 0.3 | 99.8 |
| 8 | `gm_x` | object | 0.0% | 0 | — | — | — |
| 9 | `gm_y` | object | 0.0% | 0 | — | — | — |
| 10 | `gm_z` | object | 0.0% | 0 | — | — | — |
| 11 | `situation` | object | 100.0% | 7 | 'assisted' | — | — |
| 12 | `body_part` | object | 100.0% | 4 | 'right-foot' | — | — |
| 13 | `shot_type` | object | 100.0% | 5 | 'miss' | — | — |
| 14 | `xg` | float64 | 100.0% | 6,607 | median 0.0597 | 0.0001 | 0.9789 |
| 15 | `xgot` | object | 0.0% | 0 | — | — | — |
| 16 | `is_goal` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 17 | `time` | int64 | 100.0% | 90 | median 50 | 1 | 90 |
| 18 | `distance` | float64 | 96.8% | 20,957 | median 19.77 | 0.583 | 81.18 |
| 19 | `angle` | float64 | 96.8% | 33,455 | median 32.71 | 0 | 90 |
| 20 | `is_header` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 21 | `is_right` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 22 | `is_left` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 23 | `is_penalty` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 24 | `is_freekick` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 25 | `is_set_piece` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 26 | `is_fast_break` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 27 | `xg_predicted` | float64 | 100.0% | 6,607 | median 0.0597 | 0.0001 | 0.9789 |
| 28 | `source` | object | 100.0% | 1 | 'espn' | — | — |
| 29 | `minute` | int64 | 100.0% | 90 | median 50 | 1 | 90 |
| 30 | `added_time` | int64 | 100.0% | 16 | median 0 | 0 | 15 |
| 31 | `period` | int64 | 100.0% | 2 | median 2 | 1 | 2 |
| 32 | `zone` | object | 94.2% | 16 | 'the left side of the box' | — | — |
| 33 | `from_cross` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 34 | `from_through_ball` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 35 | `from_headed_pass` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 36 | `assist_player_id` | float64 | 75.1% | 2,361 | median 1.642e+05 | 2663 | 3.123e+06 |
| 37 | `assist_player_name` | object | 75.1% | 2,386 | 'Stevan Jovetic' | — | — |

### `data/external/sofascore/fixtures_{season}.json`

The season calendar as ESPN lists it (old path), one file per season: every fixture with its kickoff, status and `roundInfo.round`. The prediction run and the fixture rows list their fixtures from the current one.

- **Family:** 17 files, `fixtures_2010_2011.json` → `fixtures_2026_2027.json` (2.0 MB in all); audited: `fixtures_2026_2027.json`
- **Size:** 112.0 KB · **Written:** 2026-12-09 15:11
- **Named in code by:** `features/build.py`, `scripts/data/build_espn_record.py`, `scripts/data/live_monitor.py`, `scripts/data/matchday_updater.py`, `scripts/data/odds_fetcher.py`, `scripts/data/press_lineups.py`, `scripts/data/scrape_sofascore.py`, `scripts/fantacalcio/xi_advisor.py` (+6 more)
- **Top level:** a list of 380
- **A record's fields:** `id`, `homeTeam`, `awayTeam`, `startTimestamp`, `status`, `homeScore`, `awayScore`, `roundInfo`, `venue`, `source`

### `data/external/sofascore/match_incidents.parquet`

The event timeline (old path, ESPN rows): goals, cards, substitutions with their minute; `card_type: yellowRed` for a second yellow.

- **Size:** 784.2 KB · **Written:** 2026-12-08 02:49
- **Named in code by:** `features/card_timing.py`, `scraper/sofascore_events.py`, `scripts/data/build_espn_record.py`, `scripts/data/live_espn.py`, `scripts/data/matchday_updater.py`, `scripts/models/goal_process.py`, `scripts/pipeline/health_check.py`, `web/advisor.py` (+1 more)
- **Rows:** 88,796 · **Columns:** 15
- **`source`:** espn 88,796

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | int64 | 100.0% | 6,218 | median 5.542e+05 | 3.046e+05 | 4.019e+08 |
| 2 | `incident_type` | object | 100.0% | 3 | 'substitution' | — | — |
| 3 | `incident_class` | object | 100.0% | 6 | 'regular' | — | — |
| 4 | `minute` | int64 | 100.0% | 90 | median 66 | 1 | 90 |
| 5 | `added_time` | int64 | 100.0% | 16 | median 0 | 0 | 15 |
| 6 | `player_name` | object | 100.0% | 2,633 | 'Andrea Coda' | — | — |
| 7 | `player_id` | object | 100.0% | 2,647 | '41558' | — | — |
| 8 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 9 | `player_in_name` | object | 50.3% | 2,926 | 'Almen Abdi' | — | — |
| 10 | `player_in_id` | object | 50.3% | 2,940 | '33627' | — | — |
| 11 | `card_type` | object | 30.7% | 3 | 'yellow' | — | — |
| 12 | `goal_type` | object | 18.9% | 3 | 'regular' | — | — |
| 13 | `assist_player` | object | 12.1% | 1,579 | 'Alberto Aquilani' | — | — |
| 14 | `confirmed` | object | 0.0% | 0 | — | — | — |
| 15 | `source` | object | 100.0% | 1 | 'espn' | — | — |

### `data/external/sofascore/match_team_stats.parquet`

Per-team per-match stats (old path, ESPN rows): possession, shots, corners, fouls, cards, offsides, saves.

- **Size:** 650.7 KB · **Written:** 2026-12-08 02:49
- **Named in code by:** `scripts/data/build_espn_record.py`, `web/app.py`
- **Rows:** 34,250 · **Columns:** 37
- **`date`:** 2010-08-28 → 2026-12-07
- **Seasons:** 17 (2010-2011 → 2026-2027)
- **`source`:** espn 34,250

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `season` | object | 100.0% | 17 | '2010-2011' | — | — |
| 2 | `match_id` | int64 | 100.0% | 6,213 | median 5.228e+05 | 3.046e+05 | 4.019e+08 |
| 3 | `date` | object | 100.0% | 1,795 | '2010-08-28' | — | — |
| 4 | `round` | Int64 | 100.0% | 38 | median 19 | 1 | 38 |
| 5 | `home_team` | object | 100.0% | 41 | 'Udinese' | — | — |
| 6 | `away_team` | object | 100.0% | 41 | 'Genoa' | — | — |
| 7 | `home_score` | int64 | 100.0% | 9 | median 1 | 0 | 8 |
| 8 | `away_score` | int64 | 100.0% | 8 | median 1 | 0 | 7 |
| 9 | `period` | object | 100.0% | 3 | 'ALL' | — | — |
| 10 | `team` | object | 100.0% | 41 | 'Udinese' | — | — |
| 11 | `opponent` | object | 100.0% | 41 | 'Genoa' | — | — |
| 12 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 13 | `possession` | float64 | 35.7% | 559 | median 50 | 18.2 | 81.8 |
| 14 | `total_shots` | float64 | 99.4% | 43 | median 8 | 0 | 47 |
| 15 | `shots_on_target` | float64 | 99.4% | 18 | median 2 | 0 | 18 |
| 16 | `shots_off_target` | float64 | 99.4% | 22 | median 3 | 0 | 21 |
| 17 | `blocked_shots` | float64 | 99.4% | 19 | median 2 | 0 | 18 |
| 18 | `corners` | float64 | 99.4% | 22 | median 3 | 0 | 21 |
| 19 | `fouls` | float64 | 99.4% | 32 | median 8 | 0 | 32 |
| 20 | `offsides` | float64 | 99.4% | 14 | median 1 | 0 | 13 |
| 21 | `gk_saves` | float64 | 35.7% | 17 | median 3 | 0 | 17 |
| 22 | `yellow_cards` | float64 | 99.4% | 9 | median 1 | 0 | 8 |
| 23 | `red_cards` | float64 | 99.4% | 4 | median 0 | 0 | 3 |
| 24 | `total_passes` | float64 | 35.7% | 625 | median 426 | 0 | 969 |
| 25 | `accurate_passes` | float64 | 35.7% | 627 | median 345 | 0 | 887 |
| 26 | `total_crosses` | float64 | 35.7% | 65 | median 18 | 0 | 70 |
| 27 | `accurate_crosses` | float64 | 35.7% | 20 | median 4 | 0 | 19 |
| 28 | `total_long_balls` | float64 | 35.7% | 96 | median 54 | 0 | 117 |
| 29 | `accurate_long_balls` | float64 | 35.7% | 81 | median 28 | 0 | 93 |
| 30 | `total_tackles` | float64 | 35.7% | 45 | median 17 | 0 | 45 |
| 31 | `tackles_won` | float64 | 35.7% | 36 | median 11 | 0 | 42 |
| 32 | `interceptions` | float64 | 21.8% | 29 | median 8 | 0 | 31 |
| 33 | `clearances` | float64 | 35.7% | 63 | median 18 | 0 | 62 |
| 34 | `penalty_goals` | float64 | 35.7% | 5 | median 0 | 0 | 4 |
| 35 | `penalty_shots` | float64 | 35.7% | 4 | median 0 | 0 | 3 |
| 36 | `xg` | float64 | 95.6% | 16,551 | median 0.728 | 0 | 6.789 |
| 37 | `source` | object | 100.0% | 1 | 'espn' | — | — |

### `data/external/sofascore/player_match_stats.parquet`

**The player table** (old path, ESPN rows): one row per player per match with what ESPN counts (minutes, goals, assists, shots, shots on target, fouls, cards, saves; `second_yellow`). No passes, tackles, duels or ratings: ESPN has none.

- **Size:** 2.0 MB · **Written:** 2026-12-08 02:49
- **Named in code by:** `features/_utils.py`, `features/build.py`, `features/espn_features.py`, `features/player_xg_model.py`, `features/referee.py`, `features/suspensions.py`, `features/transfer_impact_analysis.py`, `scripts/analysis/player_history.py` (+10 more)
- **Rows:** 181,474 · **Columns:** 35
- **`date`:** 2010-08-28 → 2026-12-07
- **Seasons:** 17 (2010-2011 → 2026-2027)
- **`source`:** espn 181,474

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `season` | object | 100.0% | 17 | '2010-2011' | — | — |
| 2 | `match_id` | int64 | 100.0% | 6,218 | median 5.227e+05 | 3.046e+05 | 4.019e+08 |
| 3 | `date` | object | 100.0% | 1,798 | '2010-08-28' | — | — |
| 4 | `round` | Int64 | 100.0% | 38 | median 19 | 1 | 38 |
| 5 | `home_team` | object | 100.0% | 41 | 'Udinese' | — | — |
| 6 | `away_team` | object | 100.0% | 41 | 'Genoa' | — | — |
| 7 | `home_score` | int64 | 100.0% | 9 | median 1 | 0 | 8 |
| 8 | `away_score` | int64 | 100.0% | 8 | median 1 | 0 | 7 |
| 9 | `team` | object | 100.0% | 41 | 'Udinese' | — | — |
| 10 | `opponent` | object | 100.0% | 41 | 'Genoa' | — | — |
| 11 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 12 | `player_id` | int64 | 100.0% | 3,152 | median 1.543e+05 | 2663 | 3.13e+06 |
| 13 | `player_name` | object | 100.0% | 3,138 | 'Samir Handanovic' | — | — |
| 14 | `position` | object | 99.3% | 4 | 'G' | — | — |
| 15 | `position_detail` | object | 98.4% | 26 | 'G' | — | — |
| 16 | `shirt_number` | int64 | 100.0% | 99 | median 18 | 1 | 99 |
| 17 | `is_starter` | bool | 100.0% | 2 | true 75% | — | — |
| 18 | `minutes` | float64 | 100.0% | 90 | median 90 | 1 | 90 |
| 19 | `goals` | float64 | 99.9% | 6 | median 0 | 0 | 5 |
| 20 | `assists` | float64 | 99.9% | 4 | median 0 | 0 | 3 |
| 21 | `total_shots` | float64 | 99.9% | 15 | median 0 | 0 | 14 |
| 22 | `shots_on_target` | float64 | 99.9% | 10 | median 0 | 0 | 10 |
| 23 | `fouls` | float64 | 99.9% | 11 | median 1 | 0 | 10 |
| 24 | `was_fouled` | float64 | 99.9% | 13 | median 1 | 0 | 12 |
| 25 | `offsides` | float64 | 93.0% | 10 | median 0 | 0 | 10 |
| 26 | `saves` | float64 | 7.0% | 15 | median 2 | 0 | 17 |
| 27 | `yellow_cards` | float64 | 99.9% | 3 | median 0 | 0 | 2 |
| 28 | `red_cards` | float64 | 99.9% | 2 | median 0 | 0 | 1 |
| 29 | `second_yellow` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 30 | `own_goals` | float64 | 99.9% | 2 | median 0 | 0 | 1 |
| 31 | `goals_conceded` | float64 | 6.8% | 9 | median 1 | 0 | 8 |
| 32 | `shots_faced` | float64 | 6.8% | 34 | median 0 | 0 | 43 |
| 33 | `xg` | float64 | 87.8% | 9,383 | median 0 | 0 | 4.089 |
| 34 | `xa` | float64 | 88.4% | 7,262 | median 0 | 0 | 2.45 |
| 35 | `source` | object | 100.0% | 1 | 'espn' | — | — |

### `data/external/sofascore/shotmap_stats.parquet`

Per-team per-match shot aggregates built from the shot rows (counts, xG, situations).

- **Size:** 380.4 KB · **Written:** 2026-12-08 02:49
- **Named in code by:** `features/shot_level_xg.py`, `scripts/data/build_espn_record.py`, `scripts/data/write_shot_level_xg.py`
- **Rows:** 10,912 · **Columns:** 31
- **`date`:** 2012-08-25 → 2026-12-07
- **Seasons:** 15 (2012-2013 → 2026-2027)
- **`source`:** espn 10,912

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `season` | object | 100.0% | 15 | '2012-2013' | — | — |
| 2 | `match_id` | int64 | 100.0% | 5,456 | median 5.543e+05 | 3.517e+05 | 4.019e+08 |
| 3 | `date` | object | 100.0% | 1,618 | '2013-05-19' | — | — |
| 4 | `round` | object | 0.0% | 0 | — | — | — |
| 5 | `home_team` | object | 100.0% | 39 | 'Siena' | — | — |
| 6 | `away_team` | object | 100.0% | 39 | 'Milan' | — | — |
| 7 | `team` | object | 100.0% | 39 | 'Siena' | — | — |
| 8 | `opponent` | object | 100.0% | 39 | 'Milan' | — | — |
| 9 | `is_home` | bool | 100.0% | 2 | true 50% | — | — |
| 10 | `source` | object | 100.0% | 1 | 'espn' | — | — |
| 11 | `shots_total` | int64 | 100.0% | 42 | median 12 | 0 | 47 |
| 12 | `shots_on_target` | int64 | 100.0% | 18 | median 4 | 0 | 17 |
| 13 | `shots_inside_box` | int64 | 100.0% | 31 | median 7 | 0 | 33 |
| 14 | `shots_header` | int64 | 100.0% | 13 | median 2 | 0 | 12 |
| 15 | `shots_right_foot` | int64 | 100.0% | 27 | median 6 | 0 | 29 |
| 16 | `shots_left_foot` | int64 | 100.0% | 18 | median 4 | 0 | 17 |
| 17 | `shots_open_play` | int64 | 100.0% | 19 | median 2 | 0 | 20 |
| 18 | `shots_set_piece` | int64 | 100.0% | 13 | median 2 | 0 | 12 |
| 19 | `shots_counter` | int64 | 100.0% | 6 | median 0 | 0 | 5 |
| 20 | `shots_penalty` | int64 | 100.0% | 4 | median 0 | 0 | 3 |
| 21 | `total_xg` | float64 | 100.0% | 8,818 | median 1.211 | 0 | 6.789 |
| 22 | `total_xgot` | float64 | 100.0% | 1 | median 0 | 0 | 0 |
| 23 | `avg_shot_xg` | float64 | 100.0% | 2,038 | median 0.0955 | 0 | 0.7768 |
| 24 | `max_shot_xg` | float64 | 100.0% | 4,984 | median 0.3281 | 0 | 0.9789 |
| 25 | `goals_from_shots` | int64 | 100.0% | 10 | median 1 | 0 | 9 |
| 26 | `big_chance_shots` | object | 0.0% | 0 | — | — | — |
| 27 | `avg_shot_distance` | float64 | 99.9% | 1,571 | median 19.91 | 7.39 | 35.43 |
| 28 | `median_shot_distance` | float64 | 99.9% | 1,938 | median 19.91 | 7.16 | 36.45 |
| 29 | `shot_distance_std` | float64 | 99.7% | 1,036 | median 7.56 | 0.19 | 20.67 |
| 30 | `close_range_pct` | float64 | 100.0% | 175 | median 20 | 0 | 100 |
| 31 | `shots_hit_post` | int64 | 100.0% | 5 | median 0 | 0 | 4 |

### `data/external/transfermarkt/manager_history_serie_a.parquet`

Dated manager tenures per club (`scraper.transfermarkt.refresh_manager_history`); `config.managers.manager_spell` is the one reader.

- **Size:** 58.3 KB · **Written:** 2026-12-05 11:55
- **Named in code by:** `config/managers.py`, `scraper/transfermarkt.py`
- **Rows:** 3,906 · **Columns:** 7
- **`source`:** transfermarkt 3,906

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `team` | object | 100.0% | 45 | 'Ascoli' | — | — |
| 2 | `manager` | object | 100.0% | 1,310 | 'Francesco Tomei' | — | — |
| 3 | `start_date` | object | 100.0% | 1,972 | '2025-07-03' | — | — |
| 4 | `end_date` | object | 98.9% | 1,949 | '2025-06-20' | — | — |
| 5 | `tm_club_id` | int64 | 100.0% | 45 | median 1025 | 5 | 8970 |
| 6 | `source` | object | 100.0% | 1 | 'transfermarkt' | — | — |
| 7 | `fetched_at` | object | 100.0% | 45 | '2026-12-05T16:49:12+00:00' | — | — |

### `data/external/transfermarkt/manager_history_serie_a_status.json`

When the manager history was last confirmed against the league page, and what it left open.

- **Size:** 336 B · **Written:** 2026-12-09 06:01
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 15 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched'` | list[0] | empty |
| `'changed'` | list[0] | empty |
| `'absent'` | list[0] | empty |
| `'missing'` | list[0] | empty |
| `'unparsed'` | list[0] | empty |
| `'unread'` | list[0] | empty |
| `'unconfirmed'` | list[0] | empty |
| `'unmapped'` | list[0] | empty |
| `'unknown_members'` | bool | `False` |
| `'rows'` | int | `3906` |
| `'blocked'` | bool | `False` |
| `'error'` | null | `None` |
| `'confirmed'` | bool | `True` |
| `'checked_at'` | str | `'2026-12-09T11:01:34+00:00'` |
| `'confirmed_at'` | str | `'2026-12-09T11:01:34+00:00'` |

### `data/external/transfermarkt/market_values_{season}.parquet`

Squad listing with market values, one file per season.

- **Family:** 22 files, `market_values_2005_2006.parquet` → `market_values_2026_2027.parquet` (471.8 KB in all); audited: `market_values_2026_2027.parquet`
- **Size:** 19.0 KB · **Written:** 2026-12-09 06:01
- **Named in code by:** `config/settings.py`, `features/build.py`, `features/transfer_impact_analysis.py`, `scraper/capology_salaries.py`, `scraper/transfermarkt.py`, `scripts/data/refresh_transfers.py`, `scripts/data/transfer_change_detector.py`, `scripts/fantacalcio/build_auction_board.py` (+1 more)
- **Rows:** 578 · **Columns:** 8

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `team` | object | 100.0% | 20 | 'Atalanta' | — | — |
| 2 | `player_name` | object | 100.0% | 578 | 'Marco Carnesecchi' | — | — |
| 3 | `position` | object | 96.5% | 13 | 'Goalkeeper' | — | — |
| 4 | `age` | int64 | 100.0% | 24 | median 25 | 16 | 41 |
| 5 | `contract_until` | object | 100.0% | 11 | '2028-06-30' | — | — |
| 6 | `joined_date` | object | 97.4% | 232 | '2019-07-01' | — | — |
| 7 | `market_value_eur` | float64 | 100.0% | 73 | median 6e+06 | 5e+04 | 8.5e+07 |
| 8 | `nationality` | object | 100.0% | 71 | 'Italy' | — | — |

### `data/external/transfermarkt/prior_season_squads_{season}.parquet`

Each club's squad of the season before, for the squad-turnover columns.

- **Family:** 22 files, `prior_season_squads_2005_2006.parquet` → `prior_season_squads_2026_2027.parquet` (180.0 KB in all); audited: `prior_season_squads_2026_2027.parquet`
- **Size:** 7.8 KB · **Written:** 2026-12-04 20:40
- **Named in code by:** `features/transfer_impact_analysis.py`, `scraper/transfermarkt.py`
- **Rows:** 112 · **Columns:** 7

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `team` | object | 100.0% | 3 | 'Frosinone' | — | — |
| 2 | `player_name` | object | 100.0% | 112 | 'Lorenzo Palmisani' | — | — |
| 3 | `position` | object | 97.3% | 13 | 'Goalkeeper' | — | — |
| 4 | `age` | int64 | 100.0% | 18 | median 24.5 | 17 | 34 |
| 5 | `joined_date` | object | 85.7% | 60 | '2023-07-01' | — | — |
| 6 | `market_value_eur` | float64 | 100.0% | 39 | median 9e+05 | 0 | 2e+07 |
| 7 | `nationality` | object | 100.0% | 40 | 'Italy' | — | — |

### `data/external/transfermarkt/squad_snapshot_2026_2027.json`

The squads as last seen, the basis `transfer_change_detector` diffs a new listing against.

- **Size:** 71.8 KB · **Written:** 2026-12-09 06:01
- **Named in code by:** `scripts/data/transfer_change_detector.py`
- **Top level:** a map of 20 records (e.g. `'Atalanta'`, `'Bologna'`, `'Cagliari'`)
- **A record's fields:** `marco carnesecchi`, `marco sportiello`, `thomas pompei`, `giorgio scalvini`, `isak hien`, `thomas kristensen`, `odilon kossounou`, `sead kolasinac`, `relja obric`, `lorenzo bernasconi`, `raoul bellanova`, `davide zappacosta`, `gianluca gaetano`, `ederson`, `franck kessie`, `mario pasalic`, `nicola zalewski`, `charles de ketelaere`, `lazar samardzic`, `eljif elmas`, `jonathan rowe`, `kamaldeen sulemana`, `giacomo raspadori`, `nikola krstovic`, `gianluca scamacca`

### `data/external/transfermarkt/transfer_changes_2026_2027.json`

_No line in `DESCRIPTIONS` says what this file is for._

- **Size:** 312 B · **Written:** 2026-12-09 06:01
- **Named in code by:** `scripts/data/transfer_change_detector.py`
- **Top level:** a list of 1
- **A record's fields:** `type`, `club`, `player`, `position`, `value`, `contract_until`, `prev_contract_until`, `detail`, `at`

### `data/external/transfermarkt/transfers_{season}.parquet`

Arrivals and departures with fees, one file per season.

- **Family:** 22 files, `transfers_2005_2006.parquet` → `transfers_2026_2027.parquet` (867.9 KB in all); audited: `transfers_2026_2027.parquet`
- **Size:** 33.1 KB · **Written:** 2026-12-04 19:30
- **Named in code by:** `features/transfer_impact_analysis.py`, `scraper/transfermarkt.py`, `scraper/wiki_transfers.py`, `scripts/analysis/roster_reconciliation.py`, `scripts/data/refresh_transfers.py`, `scripts/data/rumor_history.py`, `scripts/fantacalcio/build_auction_board.py`, `scripts/fantacalcio/import_rosters.py` (+1 more)
- **Rows:** 1,022 · **Columns:** 13

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `team` | object | 100.0% | 20 | 'Atalanta' | — | — |
| 2 | `transfer_type` | object | 100.0% | 2 | 'in' | — | — |
| 3 | `player_name` | object | 100.0% | 649 | 'Gianluca Gaetano' | — | — |
| 4 | `position` | object | 100.0% | 13 | 'Defensive Midfield' | — | — |
| 5 | `nationality` | object | 100.0% | 79 | 'Italy' | — | — |
| 6 | `age` | int64 | 100.0% | 23 | median 23 | 16 | 38 |
| 7 | `from_club` | object | 99.7% | 268 | 'Cagliari Calcio' | — | — |
| 8 | `to_club` | object | 99.7% | 243 | 'Atalanta' | — | — |
| 9 | `market_value_at_transfer` | float64 | 100.0% | 79 | median 2.1e+06 | 0 | 6e+07 |
| 10 | `fee_text` | object | 100.0% | 113 | '€12.00M' | — | — |
| 11 | `fee_eur` | float64 | 41.2% | 90 | median 1e+06 | 0 | 7.31e+07 |
| 12 | `is_loan` | bool | 100.0% | 2 | true 63% | — | — |
| 13 | `window` | object | 100.0% | 2 | 'summer' | — | — |

## Audit: `data/features/`

### `data/features/features_serie_a.parquet`

**The training frame.** One row per played match, every column a value known before kickoff (`python cli.py features`, 38 steps). Signed with the feature code that built it.

- **Size:** 19.5 MB · **Written:** 2026-12-08 04:01
- **Named in code by:** `features/build.py`, `ml/feature_selection.py`, `scraper/weather.py`, `scripts/fantacalcio/xi_advisor.py`, `scripts/models/goal_process.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/run_full_pipeline.py`, `storage/paths.py`
- **Rows:** 8,120 · **Columns:** 963
- **`match_date`:** 2005-08-27 → 2026-12-07
- **Seasons:** 22 (2005-2006 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 8,120 | '2005-08-27_Fiorentina_Sampdo… | — | — |
| 2 | `season` | object | 100.0% | 22 | '2005-2006' | — | — |
| 3 | `league` | object | 100.0% | 1 | 'serie_a' | — | — |
| 4 | `match_date` | datetime64[ns] | 100.0% | 2,162 | — | 2005-08-27 | 2026-12-07 |
| 5 | `kickoff_time` | object | 34.5% | 20 | '19:45' | — | — |
| 6 | `matchweek` | int64 | 100.0% | 38 | median 19 | 1 | 38 |
| 7 | `home_team` | object | 100.0% | 45 | 'Fiorentina' | — | — |
| 8 | `away_team` | object | 100.0% | 45 | 'Sampdoria' | — | — |
| 9 | `home_score` | float64 | 100.0% | 9 | median 1 | 0 | 8 |
| 10 | `away_score` | float64 | 100.0% | 8 | median 1 | 0 | 7 |
| 11 | `venue` | object | 97.4% | 34 | 'Stadio Artemio Franchi, Fire… | — | — |
| 12 | `attendance` | float64 | 66.6% | 4,073 | median 2.013e+04 | 100 | 8.002e+04 |
| 13 | `referee` | object | 29.5% | 102 | 'G Gava' | — | — |
| 14 | `home_manager` | object | 100.0% | 170 | 'Cesare Prandelli' | — | — |
| 15 | `away_manager` | object | 100.0% | 167 | 'Walter Novellino' | — | — |
| 16 | `home_formation` | object | 76.4% | 21 | '4-1-2-1-2' | — | — |
| 17 | `away_formation` | object | 76.4% | 21 | '4-3-3' | — | — |
| 18 | `home_fouls` | float64 | 99.9% | 39 | median 14 | 1 | 48 |
| 19 | `away_fouls` | float64 | 99.9% | 39 | median 15 | 1 | 41 |
| 20 | `home_corners` | float64 | 99.9% | 22 | median 5 | 0 | 21 |
| 21 | `away_corners` | float64 | 99.9% | 20 | median 4 | 0 | 19 |
| 22 | `home_yellow_cards` | float64 | 100.0% | 8 | median 2 | 0 | 7 |
| 23 | `away_yellow_cards` | float64 | 100.0% | 9 | median 2 | 0 | 8 |
| 24 | `home_red_cards` | float64 | 100.0% | 4 | median 0 | 0 | 3 |
| 25 | `away_red_cards` | float64 | 100.0% | 4 | median 0 | 0 | 3 |
| 26 | `home_shots_on_target_total` | float64 | 99.8% | 41 | median 13 | 1 | 46 |
| 27 | `home_shots_on_target_count` | float64 | 99.8% | 18 | median 5 | 0 | 18 |
| 28 | `away_shots_on_target_total` | float64 | 99.8% | 34 | median 11 | 0 | 34 |
| 29 | `away_shots_on_target_count` | float64 | 99.8% | 17 | median 4 | 0 | 16 |
| 30 | `home_shots_on_target` | float64 | 99.8% | 211 | median 36.36 | 0 | 100 |
| 31 | `away_shots_on_target` | float64 | 99.7% | 167 | median 35.71 | 0 | 250 |
| 32 | `home_ht_score` | float64 | 100.0% | 6 | median 0 | 0 | 5 |
| 33 | `away_ht_score` | float64 | 100.0% | 6 | median 0 | 0 | 5 |
| 34 | `home_xg` | float64 | 67.2% | 4,935 | median 1.358 | 0.0203 | 6.789 |
| 35 | `away_xg` | float64 | 67.2% | 4,853 | median 1.08 | 0 | 6.368 |
| 36 | `home_possession` | float64 | 75.3% | 524 | median 50.55 | 19.7 | 81.8 |
| 37 | `away_possession` | float64 | 75.3% | 524 | median 49.5 | 18.2 | 80.3 |
| 38 | `home_passing_accuracy` | float64 | 75.3% | 350 | median 81.4 | 47.9 | 93.8 |
| 39 | `away_passing_accuracy` | float64 | 75.3% | 357 | median 80.9 | 46.2 | 94.6 |
| 40 | `home_saves` | float64 | 75.3% | 13 | median 2 | 0 | 12 |
| 41 | `away_saves` | float64 | 75.3% | 17 | median 3 | 0 | 17 |
| 42 | `home_crosses` | float64 | 75.3% | 63 | median 20 | 0 | 70 |
| 43 | `away_crosses` | float64 | 75.3% | 56 | median 17 | 0 | 59 |
| 44 | `home_tackles` | float64 | 75.3% | 41 | median 17 | 0 | 44 |
| 45 | `away_tackles` | float64 | 75.3% | 43 | median 17 | 0 | 45 |
| 46 | `home_interceptions` | float64 | 45.9% | 28 | median 8 | 0 | 28 |
| 47 | `away_interceptions` | float64 | 45.9% | 29 | median 8 | 0 | 31 |
| 48 | `home_clearances` | float64 | 75.3% | 59 | median 17 | 0 | 61 |
| 49 | `away_clearances` | float64 | 75.3% | 63 | median 20 | 0 | 62 |
| 50 | `home_offsides` | float64 | 75.3% | 14 | median 2 | 0 | 13 |
| 51 | `away_offsides` | float64 | 75.3% | 12 | median 2 | 0 | 12 |
| 52 | `home_long_balls` | float64 | 75.3% | 91 | median 54 | 0 | 117 |
| 53 | `away_long_balls` | float64 | 75.3% | 89 | median 55 | 0 | 114 |
| 54 | `home_passing_accuracy_count` | float64 | 75.3% | 582 | median 350 | 0 | 887 |
| 55 | `home_passing_accuracy_total` | float64 | 75.3% | 576 | median 430 | 0 | 969 |
| 56 | `away_passing_accuracy_count` | float64 | 75.3% | 563 | median 340 | 0 | 818 |
| 57 | `away_passing_accuracy_total` | float64 | 75.3% | 561 | median 422 | 0 | 902 |
| 58 | `data_source` | object | 100.0% | 2 | 'football-data.co.uk' | — | — |
| 59 | `result` | object | 100.0% | 3 | 'H' | — | — |
| 60 | `home_roll_3_goals_scored` | float64 | 97.3% | 21 | median 1.333 | 0 | 6 |
| 61 | `home_roll_3_goals_conceded` | float64 | 97.3% | 20 | median 1.333 | 0 | 5 |
| 62 | `home_roll_3_xg_for` | float64 | 65.4% | 5,168 | median 1.243 | 0.0581 | 4.368 |
| 63 | `home_roll_3_xg_against` | float64 | 65.4% | 5,171 | median 1.313 | 0.1101 | 5.176 |
| 64 | `home_roll_3_possession` | float64 | 74.2% | 1,900 | median 49.8 | 19.7 | 80.3 |
| 65 | `home_roll_3_passing_accuracy` | float64 | 74.2% | 1,355 | median 80.53 | 55.1 | 93.95 |
| 66 | `home_roll_3_shots_on_target` | float64 | 97.3% | 49 | median 4.333 | 0 | 15 |
| 67 | `home_roll_3_tackles` | float64 | 74.2% | 101 | median 17 | 0 | 36 |
| 68 | `home_roll_3_interceptions` | float64 | 48.1% | 79 | median 8 | 0 | 31 |
| 69 | `home_roll_3_corners` | float64 | 97.3% | 46 | median 4.667 | 0 | 12.67 |
| 70 | `home_roll_3_fouls` | float64 | 97.3% | 100 | median 14.67 | 4 | 33.33 |
| 71 | `home_roll_3_yellow_cards` | float64 | 97.3% | 25 | median 2.333 | 0 | 7 |
| 72 | `home_roll_3_red_cards` | float64 | 97.3% | 8 | median 0 | 0 | 1.667 |
| 73 | `home_roll_3_points` | float64 | 97.3% | 11 | median 1.333 | 0 | 3 |
| 74 | `home_roll_3_clean_sheet` | float64 | 97.3% | 5 | median 0.3333 | 0 | 1 |
| 75 | `home_roll_3_win_rate` | float64 | 97.3% | 5 | median 0.3333 | 0 | 1 |
| 76 | `home_roll_5_goals_scored` | float64 | 97.3% | 41 | median 1.2 | 0 | 6 |
| 77 | `home_roll_5_goals_conceded` | float64 | 97.3% | 42 | median 1.333 | 0 | 5 |
| 78 | `home_roll_5_xg_for` | float64 | 65.4% | 5,185 | median 1.263 | 0.0581 | 4.368 |
| 79 | `home_roll_5_xg_against` | float64 | 65.4% | 5,197 | median 1.315 | 0.1101 | 5.176 |
| 80 | `home_roll_5_possession` | float64 | 74.3% | 2,477 | median 49.76 | 19.7 | 80.3 |
| 81 | `home_roll_5_passing_accuracy` | float64 | 74.2% | 2,013 | median 80.42 | 55.1 | 91.9 |
| 82 | `home_roll_5_shots_on_target` | float64 | 97.3% | 94 | median 4.4 | 0 | 15 |
| 83 | `home_roll_5_tackles` | float64 | 74.3% | 202 | median 16.8 | 0 | 36 |
| 84 | `home_roll_5_interceptions` | float64 | 49.0% | 159 | median 8.2 | 0 | 31 |
| 85 | `home_roll_5_corners` | float64 | 97.3% | 94 | median 4.8 | 0 | 12 |
| 86 | `home_roll_5_fouls` | float64 | 97.3% | 193 | median 14.67 | 4 | 32 |
| 87 | `home_roll_5_yellow_cards` | float64 | 97.3% | 49 | median 2.2 | 0 | 7 |
| 88 | `home_roll_5_red_cards` | float64 | 97.3% | 13 | median 0 | 0 | 1.5 |
| 89 | `home_roll_5_points` | float64 | 97.3% | 28 | median 1.333 | 0 | 3 |
| 90 | `home_roll_5_clean_sheet` | float64 | 97.3% | 11 | median 0.2 | 0 | 1 |
| 91 | `home_roll_5_win_rate` | float64 | 97.3% | 11 | median 0.4 | 0 | 1 |
| 92 | `home_roll_10_goals_scored` | float64 | 97.3% | 102 | median 1.25 | 0 | 6 |
| 93 | `home_roll_10_goals_conceded` | float64 | 97.3% | 97 | median 1.3 | 0 | 5 |
| 94 | `home_roll_10_xg_for` | float64 | 65.4% | 5,257 | median 1.274 | 0.0581 | 4.368 |
| 95 | `home_roll_10_xg_against` | float64 | 65.4% | 5,258 | median 1.316 | 0.1101 | 5.176 |
| 96 | `home_roll_10_possession` | float64 | 74.3% | 3,693 | median 49.75 | 19.7 | 80.3 |
| 97 | `home_roll_10_passing_accuracy` | float64 | 74.3% | 3,144 | median 80.34 | 55.1 | 91.9 |
| 98 | `home_roll_10_shots_on_target` | float64 | 97.3% | 228 | median 4.3 | 0 | 15 |
| 99 | `home_roll_10_tackles` | float64 | 74.3% | 459 | median 16.8 | 0 | 36 |
| 100 | `home_roll_10_interceptions` | float64 | 50.7% | 341 | median 8.5 | 0 | 31 |
| 101 | `home_roll_10_corners` | float64 | 97.3% | 214 | median 5 | 0 | 12 |
| 102 | `home_roll_10_fouls` | float64 | 97.3% | 471 | median 14.62 | 4 | 32 |
| 103 | `home_roll_10_yellow_cards` | float64 | 97.3% | 114 | median 2.2 | 0 | 7 |
| 104 | `home_roll_10_red_cards` | float64 | 97.3% | 26 | median 0.1 | 0 | 1.5 |
| 105 | `home_roll_10_points` | float64 | 97.3% | 89 | median 1.3 | 0 | 3 |
| 106 | `home_roll_10_clean_sheet` | float64 | 97.3% | 32 | median 0.2857 | 0 | 1 |
| 107 | `home_roll_10_win_rate` | float64 | 97.3% | 33 | median 0.3 | 0 | 1 |
| 108 | `home_roll_5_goals_scored_std` | float64 | 91.9% | 310 | median 1 | 0 | 3.786 |
| 109 | `home_roll_5_goals_conceded_std` | float64 | 91.9% | 312 | median 1 | 0 | 3.367 |
| 110 | `home_roll_5_shots_on_target_std` | float64 | 91.9% | 990 | median 2.074 | 0 | 6.058 |
| 111 | `home_roll_5_xg_for_std` | float64 | 61.7% | 5,011 | median 0.619 | 0.02906 | 2.588 |
| 112 | `home_roll_5_points_std` | float64 | 91.9% | 135 | median 1.304 | 0 | 1.732 |
| 113 | `home_roll_10_goals_scored_std` | float64 | 91.9% | 921 | median 1.033 | 0 | 3.786 |
| 114 | `home_roll_10_goals_conceded_std` | float64 | 91.9% | 909 | median 1.059 | 0 | 3.367 |
| 115 | `home_roll_10_shots_on_target_std` | float64 | 91.9% | 2,429 | median 2.163 | 0 | 5.568 |
| 116 | `home_roll_10_xg_for_std` | float64 | 61.7% | 5,011 | median 0.6508 | 0.02906 | 2.106 |
| 117 | `home_roll_10_points_std` | float64 | 91.9% | 398 | median 1.252 | 0 | 1.732 |
| 118 | `home_goals_scored_trend` | float64 | 97.3% | 373 | median 0 | -1.867 | 2.167 |
| 119 | `home_goals_conceded_trend` | float64 | 97.3% | 364 | median 0 | -1.667 | 2.2 |
| 120 | `home_shots_on_target_trend` | float64 | 97.3% | 697 | median 0 | -4.875 | 4.433 |
| 121 | `home_xg_for_trend` | float64 | 65.4% | 4,856 | median 0 | -1.289 | 1.691 |
| 122 | `home_points_trend` | float64 | 97.3% | 337 | median 0 | -1.9 | 1.9 |
| 123 | `home_venue_roll_3_goals_scored` | float64 | 99.4% | 19 | median 1.333 | 0 | 5 |
| 124 | `home_venue_roll_3_goals_conceded` | float64 | 99.4% | 18 | median 1 | 0 | 5.5 |
| 125 | `home_venue_roll_3_xg_for` | float64 | 66.8% | 5,357 | median 1.412 | 0.1101 | 3.854 |
| 126 | `home_venue_roll_3_xg_against` | float64 | 66.8% | 5,333 | median 1.168 | 0.0581 | 3.991 |
| 127 | `home_venue_roll_3_points` | float64 | 99.4% | 11 | median 1.667 | 0 | 3 |
| 128 | `home_venue_roll_3_clean_sheet` | float64 | 99.4% | 5 | median 0.3333 | 0 | 1 |
| 129 | `home_venue_roll_5_goals_scored` | float64 | 99.4% | 37 | median 1.4 | 0 | 4.6 |
| 130 | `home_venue_roll_5_goals_conceded` | float64 | 99.4% | 36 | median 1.2 | 0 | 5.5 |
| 131 | `home_venue_roll_5_xg_for` | float64 | 66.8% | 5,299 | median 1.421 | 0.1101 | 3.293 |
| 132 | `home_venue_roll_5_xg_against` | float64 | 66.8% | 5,303 | median 1.18 | 0.0581 | 3.991 |
| 133 | `home_venue_roll_5_points` | float64 | 99.4% | 28 | median 1.6 | 0 | 3 |
| 134 | `home_venue_roll_5_clean_sheet` | float64 | 99.4% | 11 | median 0.4 | 0 | 1 |
| 135 | `home_venue_roll_10_goals_scored` | float64 | 99.4% | 88 | median 1.4 | 0 | 3.4 |
| 136 | `home_venue_roll_10_goals_conceded` | float64 | 99.4% | 86 | median 1.1 | 0 | 5.5 |
| 137 | `home_venue_roll_10_xg_for` | float64 | 66.8% | 5,353 | median 1.428 | 0.1101 | 3.053 |
| 138 | `home_venue_roll_10_xg_against` | float64 | 66.8% | 5,337 | median 1.179 | 0.0581 | 3.991 |
| 139 | `home_venue_roll_10_points` | float64 | 99.4% | 78 | median 1.6 | 0 | 3 |
| 140 | `home_venue_roll_10_clean_sheet` | float64 | 99.4% | 30 | median 0.3 | 0 | 1 |
| 141 | `home_xg_diff_roll_3` | float64 | 67.0% | 5,416 | median -0.02425 | -2.326 | 2.989 |
| 142 | `home_xg_against_diff_roll_3` | float64 | 67.0% | 5,424 | median 0.0046 | -2.791 | 3.51 |
| 143 | `home_xg_diff_roll_5` | float64 | 67.0% | 5,426 | median -0.00395 | -1.859 | 1.831 |
| 144 | `home_xg_against_diff_roll_5` | float64 | 67.0% | 5,425 | median 0.00785 | -1.952 | 3.51 |
| 145 | `home_xg_diff_roll_10` | float64 | 67.0% | 5,430 | median 0.002725 | -1.313 | 1.77 |
| 146 | `home_xg_against_diff_roll_10` | float64 | 67.0% | 5,436 | median 0.01539 | -1.606 | 3.51 |
| 147 | `home_xg_for_cumulative` | float64 | 65.4% | 5,295 | median 1.271 | 0.0581 | 4.368 |
| 148 | `home_xg_against_cumulative` | float64 | 65.4% | 5,298 | median 1.312 | 0.1101 | 5.176 |
| 149 | `home_goals_minus_xg_cumulative` | float64 | 65.4% | 5,292 | median 0.0807 | -21.83 | 30.47 |
| 150 | `home_goals_conceded_minus_xga_cumulative` | float64 | 65.4% | 5,295 | median 0.2906 | -17.41 | 24.95 |
| 151 | `home_attack_strength` | float64 | 100.0% | 6,672 | median 0.963 | 0 | 4.848 |
| 152 | `home_defense_strength` | float64 | 100.0% | 6,574 | median 1 | 0 | 4.848 |
| 153 | `home_xg_attack_strength` | float64 | 100.0% | 5,312 | median 1 | 0.05912 | 3.194 |
| 154 | `home_xg_defense_strength` | float64 | 100.0% | 5,312 | median 1 | 0.1101 | 4.194 |
| 155 | `home_rest_days` | float64 | 97.3% | 19 | median 7 | 3 | 21 |
| 156 | `home_is_congested` | bool | 100.0% | 2 | true 10% | — | — |
| 157 | `home_win_streak` | float64 | 99.8% | 17 | median 0 | 0 | 17 |
| 158 | `home_unbeaten_run` | float64 | 99.8% | 41 | median 1 | 0 | 49 |
| 159 | `home_winless_run` | float64 | 99.8% | 26 | median 1 | 0 | 26 |
| 160 | `home_loss_streak` | float64 | 99.8% | 13 | median 0 | 0 | 14 |
| 161 | `home_scoring_streak` | float64 | 99.8% | 44 | median 2 | 0 | 44 |
| 162 | `home_clean_sheet_streak` | float64 | 99.8% | 11 | median 0 | 0 | 10 |
| 163 | `home_form_points_3` | float64 | 99.8% | 9 | median 4 | 0 | 9 |
| 164 | `home_form_points_5` | float64 | 99.8% | 15 | median 7 | 0 | 15 |
| 165 | `home_adj_attack_5` | float64 | 97.3% | 7,332 | median 1.269 | 0 | 24.92 |
| 166 | `home_adj_defense_5` | float64 | 97.3% | 7,328 | median 1.325 | 0 | 16.18 |
| 167 | `home_adj_attack_10` | float64 | 97.3% | 7,398 | median 1.278 | 0 | 23.73 |
| 168 | `home_adj_defense_10` | float64 | 97.3% | 7,392 | median 1.333 | 0 | 16.18 |
| 169 | `home_opp_difficulty_roll_5` | float64 | 99.8% | 8,068 | median 0.9975 | 0.396 | 3.167 |
| 170 | `home_form_overperformance` | float64 | 99.8% | 7,641 | median 5.966 | -1.776 | 15 |
| 171 | `home_gd_roll_3` | float64 | 99.8% | 32 | median 0 | -4 | 4.333 |
| 172 | `home_gd_roll_5` | float64 | 99.8% | 50 | median 0 | -3 | 3.2 |
| 173 | `home_gd_per_match` | float64 | 97.3% | 1,239 | median -0.07143 | -5 | 5 |
| 174 | `home_goals_per_shot_roll_5` | float64 | 99.5% | 6,556 | median 0.1085 | 0 | 0.375 |
| 175 | `home_xg_overperformance_roll_5` | float64 | 66.8% | 5,407 | median -0.00374 | -1.859 | 1.831 |
| 176 | `home_momentum_gradient` | float64 | 98.6% | 101 | median -1.622e-16 | -0.9 | 0.9 |
| 177 | `home_ewma_form` | float64 | 99.2% | 8,034 | median 1.283 | 0 | 3 |
| 178 | `home_last3_vs_prev3` | float64 | 98.6% | 19 | median 0 | -9 | 9 |
| 179 | `home_adj_xg_attack_5` | float64 | 66.7% | 5,416 | median 1.363 | 0.3759 | 11.09 |
| 180 | `home_adj_xg_defense_5` | float64 | 66.7% | 5,416 | median 1.404 | 0.2404 | 7.033 |
| 181 | `home_adj_xg_balance_5` | float64 | 66.6% | 5,408 | median -0.06444 | -5.745 | 9.856 |
| 182 | `away_roll_3_goals_scored` | float64 | 97.3% | 22 | median 1.333 | 0 | 5.333 |
| 183 | `away_roll_3_goals_conceded` | float64 | 97.3% | 21 | median 1.333 | 0 | 5 |
| 184 | `away_roll_3_xg_for` | float64 | 65.4% | 5,186 | median 1.314 | 0.1101 | 5.176 |
| 185 | `away_roll_3_xg_against` | float64 | 65.4% | 5,174 | median 1.262 | 0.0581 | 4.13 |
| 186 | `away_roll_3_possession` | float64 | 74.2% | 1,912 | median 49.97 | 23.55 | 74.6 |
| 187 | `away_roll_3_passing_accuracy` | float64 | 74.2% | 1,337 | median 80.62 | 53.4 | 92.2 |
| 188 | `away_roll_3_shots_on_target` | float64 | 97.3% | 48 | median 4.333 | 0 | 13 |
| 189 | `away_roll_3_tackles` | float64 | 74.2% | 101 | median 17 | 1.5 | 36 |
| 190 | `away_roll_3_interceptions` | float64 | 48.1% | 77 | median 8 | 0 | 31 |
| 191 | `away_roll_3_corners` | float64 | 97.3% | 49 | median 5 | 0 | 12.67 |
| 192 | `away_roll_3_fouls` | float64 | 97.3% | 102 | median 14.67 | 5 | 36 |
| 193 | `away_roll_3_yellow_cards` | float64 | 97.3% | 25 | median 2 | 0 | 7 |
| 194 | `away_roll_3_red_cards` | float64 | 97.3% | 8 | median 0 | 0 | 2 |
| 195 | `away_roll_3_points` | float64 | 97.3% | 11 | median 1.333 | 0 | 3 |
| 196 | `away_roll_3_clean_sheet` | float64 | 97.3% | 5 | median 0.3333 | 0 | 1 |
| 197 | `away_roll_3_win_rate` | float64 | 97.3% | 5 | median 0.3333 | 0 | 1 |
| 198 | `away_roll_5_goals_scored` | float64 | 97.3% | 45 | median 1.2 | 0 | 5 |
| 199 | `away_roll_5_goals_conceded` | float64 | 97.3% | 40 | median 1.2 | 0 | 5 |
| 200 | `away_roll_5_xg_for` | float64 | 65.4% | 5,189 | median 1.299 | 0.1101 | 5.176 |
| 201 | `away_roll_5_xg_against` | float64 | 65.4% | 5,200 | median 1.286 | 0.0581 | 3.634 |
| 202 | `away_roll_5_possession` | float64 | 74.2% | 2,445 | median 49.83 | 23.55 | 74.6 |
| 203 | `away_roll_5_passing_accuracy` | float64 | 74.2% | 2,021 | median 80.45 | 53.4 | 92.2 |
| 204 | `away_roll_5_shots_on_target` | float64 | 97.3% | 96 | median 4.4 | 0 | 13 |
| 205 | `away_roll_5_tackles` | float64 | 74.2% | 209 | median 16.8 | 1.5 | 36 |
| 206 | `away_roll_5_interceptions` | float64 | 49.0% | 150 | median 8.2 | 0 | 31 |
| 207 | `away_roll_5_corners` | float64 | 97.3% | 96 | median 5 | 0 | 12 |
| 208 | `away_roll_5_fouls` | float64 | 97.3% | 202 | median 14.6 | 5 | 36 |
| 209 | `away_roll_5_yellow_cards` | float64 | 97.3% | 50 | median 2.2 | 0 | 7 |
| 210 | `away_roll_5_red_cards` | float64 | 97.3% | 12 | median 0 | 0 | 2 |
| 211 | `away_roll_5_points` | float64 | 97.3% | 28 | median 1.4 | 0 | 3 |
| 212 | `away_roll_5_clean_sheet` | float64 | 97.3% | 11 | median 0.2 | 0 | 1 |
| 213 | `away_roll_5_win_rate` | float64 | 97.3% | 11 | median 0.4 | 0 | 1 |
| 214 | `away_roll_10_goals_scored` | float64 | 97.3% | 110 | median 1.3 | 0 | 5 |
| 215 | `away_roll_10_goals_conceded` | float64 | 97.3% | 96 | median 1.3 | 0 | 5 |
| 216 | `away_roll_10_xg_for` | float64 | 65.4% | 5,249 | median 1.293 | 0.1101 | 5.176 |
| 217 | `away_roll_10_xg_against` | float64 | 65.4% | 5,241 | median 1.294 | 0.0581 | 3.634 |
| 218 | `away_roll_10_possession` | float64 | 74.3% | 3,686 | median 49.7 | 23.55 | 74.6 |
| 219 | `away_roll_10_passing_accuracy` | float64 | 74.3% | 3,153 | median 80.38 | 53.4 | 92.2 |
| 220 | `away_roll_10_shots_on_target` | float64 | 97.3% | 224 | median 4.4 | 0 | 13 |
| 221 | `away_roll_10_tackles` | float64 | 74.3% | 480 | median 16.8 | 1.5 | 36 |
| 222 | `away_roll_10_interceptions` | float64 | 50.7% | 338 | median 8.444 | 0 | 31 |
| 223 | `away_roll_10_corners` | float64 | 97.3% | 211 | median 5 | 0 | 12 |
| 224 | `away_roll_10_fouls` | float64 | 97.3% | 474 | median 14.6 | 5 | 36 |
| 225 | `away_roll_10_yellow_cards` | float64 | 97.3% | 113 | median 2.2 | 0 | 7 |
| 226 | `away_roll_10_red_cards` | float64 | 97.3% | 26 | median 0.1 | 0 | 2 |
| 227 | `away_roll_10_points` | float64 | 97.3% | 91 | median 1.333 | 0 | 3 |
| 228 | `away_roll_10_clean_sheet` | float64 | 97.3% | 32 | median 0.3 | 0 | 1 |
| 229 | `away_roll_10_win_rate` | float64 | 97.3% | 33 | median 0.3333 | 0 | 1 |
| 230 | `away_roll_5_goals_scored_std` | float64 | 91.9% | 308 | median 1 | 0 | 3.215 |
| 231 | `away_roll_5_goals_conceded_std` | float64 | 91.9% | 299 | median 1 | 0 | 3.786 |
| 232 | `away_roll_5_shots_on_target_std` | float64 | 91.8% | 1,000 | median 2.074 | 0 | 6.658 |
| 233 | `away_roll_5_xg_for_std` | float64 | 61.7% | 5,009 | median 0.6242 | 0.04482 | 2.541 |
| 234 | `away_roll_5_points_std` | float64 | 91.9% | 132 | median 1.304 | 0 | 1.732 |
| 235 | `away_roll_10_goals_scored_std` | float64 | 91.9% | 911 | median 1.054 | 0 | 3.215 |
| 236 | `away_roll_10_goals_conceded_std` | float64 | 91.9% | 891 | median 1.059 | 0 | 3.786 |
| 237 | `away_roll_10_shots_on_target_std` | float64 | 91.9% | 2,426 | median 2.173 | 0 | 6.658 |
| 238 | `away_roll_10_xg_for_std` | float64 | 61.7% | 5,009 | median 0.6575 | 0.04482 | 2.192 |
| 239 | `away_roll_10_points_std` | float64 | 91.9% | 387 | median 1.258 | 0 | 1.732 |
| 240 | `away_goals_scored_trend` | float64 | 97.3% | 373 | median 0 | -2.067 | 2.733 |
| 241 | `away_goals_conceded_trend` | float64 | 97.3% | 359 | median 0 | -2.067 | 2.5 |
| 242 | `away_shots_on_target_trend` | float64 | 97.3% | 712 | median 0 | -3.9 | 4.833 |
| 243 | `away_xg_for_trend` | float64 | 65.4% | 4,851 | median 0 | -1.38 | 1.427 |
| 244 | `away_points_trend` | float64 | 97.3% | 343 | median 0 | -1.867 | 1.9 |
| 245 | `away_venue_roll_3_goals_scored` | float64 | 99.4% | 20 | median 1 | 0 | 5.333 |
| 246 | `away_venue_roll_3_goals_conceded` | float64 | 99.4% | 20 | median 1.333 | 0 | 5 |
| 247 | `away_venue_roll_3_xg_for` | float64 | 66.8% | 5,341 | median 1.155 | 0.0581 | 3.991 |
| 248 | `away_venue_roll_3_xg_against` | float64 | 66.8% | 5,343 | median 1.418 | 0.141 | 3.761 |
| 249 | `away_venue_roll_3_points` | float64 | 99.4% | 11 | median 1 | 0 | 3 |
| 250 | `away_venue_roll_3_clean_sheet` | float64 | 99.4% | 5 | median 0.3333 | 0 | 1 |
| 251 | `away_venue_roll_5_goals_scored` | float64 | 99.4% | 34 | median 1.2 | 0 | 5 |
| 252 | `away_venue_roll_5_goals_conceded` | float64 | 99.4% | 41 | median 1.4 | 0 | 5 |
| 253 | `away_venue_roll_5_xg_for` | float64 | 66.8% | 5,310 | median 1.163 | 0.0581 | 3.991 |
| 254 | `away_venue_roll_5_xg_against` | float64 | 66.8% | 5,333 | median 1.433 | 0.141 | 3.586 |
| 255 | `away_venue_roll_5_points` | float64 | 99.4% | 25 | median 1 | 0 | 3 |
| 256 | `away_venue_roll_5_clean_sheet` | float64 | 99.4% | 11 | median 0.2 | 0 | 1 |
| 257 | `away_venue_roll_10_goals_scored` | float64 | 99.4% | 76 | median 1.1 | 0 | 5 |
| 258 | `away_venue_roll_10_goals_conceded` | float64 | 99.4% | 85 | median 1.5 | 0 | 5 |
| 259 | `away_venue_roll_10_xg_for` | float64 | 66.8% | 5,345 | median 1.169 | 0.0581 | 3.991 |
| 260 | `away_venue_roll_10_xg_against` | float64 | 66.8% | 5,338 | median 1.437 | 0.141 | 3.586 |
| 261 | `away_venue_roll_10_points` | float64 | 99.4% | 73 | median 1.1 | 0 | 3 |
| 262 | `away_venue_roll_10_clean_sheet` | float64 | 99.4% | 24 | median 0.2 | 0 | 1 |
| 263 | `away_xg_diff_roll_3` | float64 | 67.0% | 5,406 | median -0.006467 | -2.666 | 3.092 |
| 264 | `away_xg_against_diff_roll_3` | float64 | 67.0% | 5,418 | median -0.0061 | -2.536 | 2.543 |
| 265 | `away_xg_diff_roll_5` | float64 | 67.0% | 5,414 | median 0.00592 | -2.485 | 1.913 |
| 266 | `away_xg_against_diff_roll_5` | float64 | 67.0% | 5,425 | median 0.00866 | -1.801 | 2.097 |
| 267 | `away_xg_diff_roll_10` | float64 | 67.0% | 5,428 | median 0.00547 | -1.606 | 1.578 |
| 268 | `away_xg_against_diff_roll_10` | float64 | 67.0% | 5,426 | median 0.0122 | -1.55 | 2.097 |
| 269 | `away_xg_for_cumulative` | float64 | 65.4% | 5,291 | median 1.283 | 0.1101 | 5.176 |
| 270 | `away_xg_against_cumulative` | float64 | 65.4% | 5,293 | median 1.298 | 0.0581 | 3.634 |
| 271 | `away_goals_minus_xg_cumulative` | float64 | 65.4% | 5,295 | median 0.1169 | -23.07 | 30.69 |
| 272 | `away_goals_conceded_minus_xga_cumulative` | float64 | 65.4% | 5,282 | median 0.241 | -17.55 | 24.76 |
| 273 | `away_attack_strength` | float64 | 100.0% | 6,701 | median 0.972 | 0 | 5.333 |
| 274 | `away_defense_strength` | float64 | 100.0% | 6,589 | median 0.9982 | 0 | 3.684 |
| 275 | `away_xg_attack_strength` | float64 | 100.0% | 5,310 | median 1 | 0.1101 | 4.194 |
| 276 | `away_xg_defense_strength` | float64 | 100.0% | 5,309 | median 1 | 0.05287 | 2.956 |
| 277 | `away_rest_days` | float64 | 97.3% | 19 | median 7 | 3 | 21 |
| 278 | `away_is_congested` | bool | 100.0% | 2 | true 10% | — | — |
| 279 | `away_win_streak` | float64 | 99.7% | 17 | median 0 | 0 | 16 |
| 280 | `away_unbeaten_run` | float64 | 99.7% | 39 | median 1 | 0 | 47 |
| 281 | `away_winless_run` | float64 | 99.7% | 25 | median 1 | 0 | 25 |
| 282 | `away_loss_streak` | float64 | 99.7% | 13 | median 0 | 0 | 13 |
| 283 | `away_scoring_streak` | float64 | 99.7% | 44 | median 2 | 0 | 43 |
| 284 | `away_clean_sheet_streak` | float64 | 99.7% | 11 | median 0 | 0 | 10 |
| 285 | `away_form_points_3` | float64 | 99.7% | 9 | median 4 | 0 | 9 |
| 286 | `away_form_points_5` | float64 | 99.7% | 15 | median 7 | 0 | 15 |
| 287 | `away_adj_attack_5` | float64 | 97.3% | 7,334 | median 1.277 | 0 | 22.88 |
| 288 | `away_adj_defense_5` | float64 | 97.3% | 7,335 | median 1.284 | 0 | 20.6 |
| 289 | `away_adj_attack_10` | float64 | 97.3% | 7,367 | median 1.282 | 0 | 26.74 |
| 290 | `away_adj_defense_10` | float64 | 97.3% | 7,386 | median 1.315 | 0 | 20.6 |
| 291 | `away_opp_difficulty_roll_5` | float64 | 99.7% | 8,065 | median 0.9989 | 0.3143 | 2.238 |
| 292 | `away_form_overperformance` | float64 | 99.7% | 7,616 | median 6.274 | -1.462 | 15 |
| 293 | `away_gd_roll_3` | float64 | 99.7% | 30 | median 0 | -4.333 | 4 |
| 294 | `away_gd_roll_5` | float64 | 99.7% | 53 | median 0 | -3.5 | 3.6 |
| 295 | `away_gd_per_match` | float64 | 97.3% | 1,242 | median -0.02857 | -4 | 4 |
| 296 | `away_goals_per_shot_roll_5` | float64 | 99.4% | 6,633 | median 0.11 | 0 | 0.3699 |
| 297 | `away_xg_overperformance_roll_5` | float64 | 66.7% | 5,394 | median 0.006 | -2.485 | 1.913 |
| 298 | `away_momentum_gradient` | float64 | 98.6% | 101 | median -8.108e-17 | -0.9 | 0.9 |
| 299 | `away_ewma_form` | float64 | 99.1% | 8,024 | median 1.375 | 0 | 3 |
| 300 | `away_last3_vs_prev3` | float64 | 98.6% | 19 | median 0 | -9 | 9 |
| 301 | `away_adj_xg_attack_5` | float64 | 66.6% | 5,410 | median 1.392 | 0.3528 | 11.1 |
| 302 | `away_adj_xg_defense_5` | float64 | 66.6% | 5,408 | median 1.377 | 0.2475 | 7.386 |
| 303 | `away_adj_xg_balance_5` | float64 | 66.5% | 5,403 | median -0.006658 | -6.36 | 9.837 |
| 304 | `h2h_matches_played` | int64 | 100.0% | 8 | median 7 | 0 | 7 |
| 305 | `h2h_home_wins` | float64 | 91.2% | 8 | median 2 | 0 | 7 |
| 306 | `h2h_away_wins` | float64 | 91.2% | 8 | median 2 | 0 | 7 |
| 307 | `h2h_draws` | float64 | 91.2% | 7 | median 1 | 0 | 6 |
| 308 | `h2h_draw_rate` | float64 | 91.2% | 19 | median 0.2857 | 0 | 1 |
| 309 | `h2h_goals_avg` | float64 | 91.2% | 90 | median 2.6 | 0 | 8 |
| 310 | `h2h_home_goals_avg` | float64 | 91.2% | 73 | median 1.286 | 0 | 7 |
| 311 | `h2h_away_goals_avg` | float64 | 91.2% | 77 | median 1.286 | 0 | 7 |
| 312 | `h2h_home_win_rate` | float64 | 91.2% | 19 | median 0.2857 | 0 | 1 |
| 313 | `h2h_last_result` | float64 | 91.2% | 3 | median 0 | -1 | 1 |
| 314 | `h2h_weighted_home_win_rate` | float64 | 91.2% | 3,735 | median 0.3135 | 0 | 1 |
| 315 | `h2h_recent_5_win_rate` | float64 | 91.2% | 11 | median 0.4 | 0 | 1 |
| 316 | `h2h_recent_3_total_goals` | float64 | 91.2% | 31 | median 2.67 | 0 | 8 |
| 317 | `home_elo` | float64 | 100.0% | 8,074 | median 1480 | 1251 | 1810 |
| 318 | `away_elo` | float64 | 100.0% | 8,068 | median 1479 | 1255 | 1811 |
| 319 | `elo_diff` | float64 | 100.0% | 8,103 | median -0.0998 | -494.5 | 456.5 |
| 320 | `ref_avg_yellows` | float64 | 28.2% | 320 | median 4.21 | 1 | 13 |
| 321 | `ref_avg_reds` | float64 | 28.2% | 310 | median 0.182 | 0 | 2 |
| 322 | `ref_avg_fouls` | float64 | 28.2% | 178 | median 26.4 | 13 | 49 |
| 323 | `ref_matches_officiated` | float64 | 29.5% | 96 | median 19 | 0 | 95 |
| 324 | `ref_strictness_score` | float64 | 28.2% | 558 | median 0.292 | 0 | 1 |
| 325 | `ref_home_bias` | float64 | 28.2% | 488 | median 0 | -0.364 | 0.557 |
| 326 | `ref_home_cards_bias` | float64 | 28.2% | 448 | median 0.091 | -1 | 1 |
| 327 | `ref_avg_total_goals` | float64 | 28.2% | 198 | median 2.62 | 0 | 8 |
| 328 | `ref_strictness_trend` | float64 | 28.2% | 1,038 | median 0 | -0.1215 | 0.1162 |
| 329 | `ref_big_match_cards` | float64 | 28.2% | 600 | median 1 | 0.4 | 2.333 |
| 330 | `ref_home_team_cards` | float64 | 28.2% | 203 | median 1.95 | 0 | 5 |
| 331 | `ref_away_team_cards` | float64 | 28.2% | 217 | median 2.29 | 0 | 8 |
| 332 | `ref_vs_home_team_bias` | float64 | 28.2% | 809 | median 0 | -2.423 | 2.968 |
| 333 | `ref_vs_away_team_bias` | float64 | 28.2% | 853 | median 0 | -2.028 | 2.857 |
| 334 | `ref_last_match_reds` | float64 | 28.2% | 4 | median 0 | 0 | 3 |
| 335 | `ref_last_match_cards` | float64 | 28.2% | 17 | median 4 | 0 | 17 |
| 336 | `ref_regression_signal` | float64 | 28.2% | 754 | median -0.1 | -5.64 | 12.05 |
| 337 | `h2h_home_dominance` | float64 | 82.4% | 65 | median 0.5 | 0 | 1 |
| 338 | `h2h_goals_diff` | float64 | 82.4% | 172 | median 0 | -5 | 5 |
| 339 | `h2h_btts_rate` | float64 | 82.4% | 33 | median 0.5 | 0 | 1 |
| 340 | `h2h_over25_rate` | float64 | 82.4% | 33 | median 0.5 | 0 | 1 |
| 341 | `h2h_meetings` | float64 | 82.4% | 9 | median 10 | 2 | 10 |
| 342 | `home_comeback_rate` | float64 | 98.6% | 422 | median 0.273 | 0 | 1 |
| 343 | `away_comeback_rate` | float64 | 98.6% | 428 | median 0.273 | 0 | 1 |
| 344 | `home_ht_lead_hold` | float64 | 98.6% | 425 | median 0.727 | 0 | 1 |
| 345 | `away_ht_lead_hold` | float64 | 98.6% | 424 | median 0.727 | 0 | 1 |
| 346 | `home_losing_at_ht_rate` | float64 | 98.6% | 462 | median 0.294 | 0 | 0.857 |
| 347 | `away_losing_at_ht_rate` | float64 | 98.6% | 478 | median 0.294 | 0 | 0.875 |
| 348 | `kickoff_hour` | float64 | 100.0% | 9 | median 15 | 11 | 20 |
| 349 | `is_night_match` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 350 | `day_of_week` | int32 | 100.0% | 7 | median 6 | 0 | 6 |
| 351 | `is_weekend` | int64 | 100.0% | 2 | median 1 | 0 | 1 |
| 352 | `is_midweek` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 353 | `season_phase` | float64 | 100.0% | 5 | median 3 | 1 | 5 |
| 354 | `home_post_intl_break` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 355 | `away_post_intl_break` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 356 | `is_no_crowd_match` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 357 | `five_sub_era` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 358 | `var_era` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 359 | `congestion_asymmetry` | float64 | 100.0% | 26 | median 0 | -18 | 18 |
| 360 | `any_team_fatigued` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 361 | `matchweek_avg_goals` | float64 | 99.3% | 1,775 | median 2.6 | 0.5 | 5 |
| 362 | `home_is_promoted` | float64 | 95.3% | 2 | median 0 | 0 | 1 |
| 363 | `away_is_promoted` | float64 | 95.3% | 2 | median 0 | 0 | 1 |
| 364 | `promoted_derby` | float64 | 95.3% | 2 | median 0 | 0 | 1 |
| 365 | `promoted_vs_established` | float64 | 95.3% | 2 | median 0 | 0 | 1 |
| 366 | `home_seasons_since_topflight` | float64 | 95.3% | 10 | median 0 | 0 | 10 |
| 367 | `away_seasons_since_topflight` | float64 | 95.3% | 10 | median 0 | 0 | 10 |
| 368 | `home_previously_in_league` | float64 | 95.3% | 2 | median 0 | 0 | 1 |
| 369 | `away_previously_in_league` | float64 | 95.3% | 2 | median 0 | 0 | 1 |
| 370 | `home_ct_first_card_min_r5` | float64 | 74.4% | 365 | median 44.6 | 9.4 | 90 |
| 371 | `home_ct_cards_before_30_r5` | float64 | 74.4% | 16 | median 0.4 | 0 | 1.8 |
| 372 | `home_ct_cards_after_75_r5` | float64 | 74.4% | 21 | median 0.6 | 0 | 2.6 |
| 373 | `home_ct_card_timing_spread_r5` | float64 | 74.4% | 5,296 | median 11.77 | 0 | 29.52 |
| 374 | `home_ct_first_goal_min_r5` | float64 | 74.4% | 409 | median 54.2 | 7 | 90 |
| 375 | `home_ct_goals_first_15_r5` | float64 | 74.4% | 10 | median 0.2 | 0 | 1.2 |
| 376 | `home_ct_goals_last_15_r5` | float64 | 74.4% | 13 | median 0.2 | 0 | 1.4 |
| 377 | `home_ct_total_goals_scored_r5` | float64 | 74.4% | 32 | median 1.2 | 0 | 4 |
| 378 | `home_ct_conceded_last_15_r5` | float64 | 74.4% | 15 | median 0.2 | 0 | 1.6 |
| 379 | `home_ct_total_goals_conceded_r5` | float64 | 74.4% | 36 | median 1.4 | 0 | 4.2 |
| 380 | `home_ct_first_sub_min_r5` | float64 | 74.4% | 245 | median 55.6 | 28.4 | 78.67 |
| 381 | `home_ct_early_sub_r5` | float64 | 74.4% | 11 | median 0.6 | 0 | 1 |
| 382 | `home_ct_goals_first_15_rate` | float64 | 74.4% | 51 | median 0.1 | 0 | 1 |
| 383 | `home_ct_goals_last_15_rate` | float64 | 74.4% | 63 | median 0.2 | 0 | 1 |
| 384 | `home_ct_conceded_last_15_rate` | float64 | 74.4% | 62 | median 0.2 | 0 | 1 |
| 385 | `away_ct_first_card_min_r5` | float64 | 74.3% | 360 | median 45.4 | 13.2 | 90 |
| 386 | `away_ct_cards_before_30_r5` | float64 | 74.3% | 15 | median 0.4 | 0 | 1.8 |
| 387 | `away_ct_cards_after_75_r5` | float64 | 74.3% | 20 | median 0.6 | 0 | 2.6 |
| 388 | `away_ct_card_timing_spread_r5` | float64 | 74.3% | 5,288 | median 11.55 | 0 | 28.07 |
| 389 | `away_ct_first_goal_min_r5` | float64 | 74.3% | 400 | median 53.6 | 8.2 | 90 |
| 390 | `away_ct_goals_first_15_r5` | float64 | 74.3% | 10 | median 0.2 | 0 | 1.2 |
| 391 | `away_ct_goals_last_15_r5` | float64 | 74.3% | 13 | median 0.2 | 0 | 1.4 |
| 392 | `away_ct_total_goals_scored_r5` | float64 | 74.3% | 32 | median 1.2 | 0 | 4.2 |
| 393 | `away_ct_conceded_last_15_r5` | float64 | 74.3% | 15 | median 0.2 | 0 | 1.8 |
| 394 | `away_ct_total_goals_conceded_r5` | float64 | 74.3% | 32 | median 1.2 | 0 | 4.2 |
| 395 | `away_ct_first_sub_min_r5` | float64 | 74.3% | 248 | median 55.6 | 28.4 | 78.8 |
| 396 | `away_ct_early_sub_r5` | float64 | 74.3% | 11 | median 0.6 | 0 | 1 |
| 397 | `away_ct_goals_first_15_rate` | float64 | 74.3% | 59 | median 0.1053 | 0 | 1 |
| 398 | `away_ct_goals_last_15_rate` | float64 | 74.3% | 68 | median 0.2 | 0 | 1 |
| 399 | `away_ct_conceded_last_15_rate` | float64 | 74.3% | 63 | median 0.2 | 0 | 1 |
| 400 | `home_league_pos` | float64 | 97.3% | 20 | median 11 | 1 | 20 |
| 401 | `home_league_points` | float64 | 100.0% | 95 | median 22 | 0 | 99 |
| 402 | `home_league_gd` | float64 | 100.0% | 114 | median -1 | -53 | 67 |
| 403 | `home_league_goals_for` | float64 | 100.0% | 90 | median 22 | 0 | 98 |
| 404 | `home_league_wins` | float64 | 100.0% | 32 | median 6 | 0 | 32 |
| 405 | `home_league_draws` | float64 | 100.0% | 19 | median 4 | 0 | 18 |
| 406 | `home_league_losses` | float64 | 100.0% | 29 | median 6 | 0 | 28 |
| 407 | `away_league_pos` | float64 | 97.3% | 20 | median 11 | 1 | 20 |
| 408 | `away_league_points` | float64 | 100.0% | 94 | median 22 | 0 | 96 |
| 409 | `away_league_gd` | float64 | 100.0% | 113 | median 0 | -52 | 67 |
| 410 | `away_league_goals_for` | float64 | 100.0% | 92 | median 22 | 0 | 96 |
| 411 | `away_league_wins` | float64 | 100.0% | 31 | median 6 | 0 | 31 |
| 412 | `away_league_draws` | float64 | 100.0% | 20 | median 4 | 0 | 19 |
| 413 | `away_league_losses` | float64 | 100.0% | 29 | median 6 | 0 | 28 |
| 414 | `home_points_to_cl_zone` | float64 | 99.3% | 87 | median -8 | -58 | 35 |
| 415 | `home_points_to_relegation` | float64 | 99.3% | 80 | median 7 | -17 | 70 |
| 416 | `home_position_momentum` | float64 | 83.8% | 30 | median 0 | -16 | 18 |
| 417 | `away_points_to_cl_zone` | float64 | 99.3% | 88 | median -7 | -56 | 35 |
| 418 | `away_points_to_relegation` | float64 | 99.3% | 81 | median 7 | -18 | 67 |
| 419 | `away_position_momentum` | float64 | 83.7% | 30 | median 0 | -14 | 17 |
| 420 | `home_in_relegation_zone` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 421 | `home_in_cl_zone` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 422 | `home_in_el_zone` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 423 | `home_in_title_race` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 424 | `away_in_relegation_zone` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 425 | `away_in_cl_zone` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 426 | `away_in_el_zone` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 427 | `away_in_title_race` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 428 | `league_position_diff` | float64 | 97.2% | 38 | median 1 | -19 | 19 |
| 429 | `position_momentum_diff` | float64 | 100.0% | 43 | median 0 | -23 | 24 |
| 430 | `home_position_zone` | float64 | 97.3% | 5 | median 4 | 1 | 5 |
| 431 | `away_position_zone` | float64 | 97.3% | 5 | median 4 | 1 | 5 |
| 432 | `home_manager_tenure` | float64 | 100.0% | 263 | median 23 | 1 | 342 |
| 433 | `home_manager_is_new` | float64 | 99.6% | 2 | median 0 | 0 | 1 |
| 434 | `home_manager_changed` | float64 | 99.9% | 2 | median 0 | 0 | 1 |
| 435 | `home_manager_days` | float64 | 100.0% | 1,573 | median 263 | 1 | 3250 |
| 436 | `away_manager_tenure` | float64 | 100.0% | 263 | median 23 | 1 | 341 |
| 437 | `away_manager_is_new` | float64 | 99.6% | 2 | median 0 | 0 | 1 |
| 438 | `away_manager_changed` | float64 | 99.9% | 2 | median 0 | 0 | 1 |
| 439 | `away_manager_days` | float64 | 100.0% | 1,585 | median 264 | 1 | 3242 |
| 440 | `manager_h2h_home_winrate` | float64 | 62.2% | 78 | median 0.2857 | 0 | 1 |
| 441 | `manager_h2h_matches` | float64 | 100.0% | 26 | median 1 | 0 | 25 |
| 442 | `home_short_rest` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 443 | `away_short_rest` | float64 | 97.3% | 2 | median 0 | 0 | 1 |
| 444 | `home_congestion_3` | int64 | 100.0% | 6 | median 2 | 0 | 5 |
| 445 | `away_congestion_3` | int64 | 100.0% | 5 | median 2 | 0 | 4 |
| 446 | `home_congestion_5` | int64 | 100.0% | 10 | median 4 | 0 | 9 |
| 447 | `away_congestion_5` | int64 | 100.0% | 10 | median 4 | 0 | 9 |
| 448 | `rest_advantage` | float64 | 100.0% | 11 | median 0 | -5 | 5 |
| 449 | `home_total_yellows` | int64 | 100.0% | 111 | median 40 | 0 | 111 |
| 450 | `away_total_yellows` | int64 | 100.0% | 109 | median 40 | 0 | 108 |
| 451 | `home_formation_defenders` | float64 | 76.4% | 3 | median 4 | 3 | 5 |
| 452 | `away_formation_defenders` | float64 | 76.3% | 3 | median 4 | 3 | 5 |
| 453 | `home_formation_forwards` | float64 | 76.4% | 3 | median 2 | 1 | 3 |
| 454 | `away_formation_forwards` | float64 | 76.3% | 4 | median 2 | 0 | 3 |
| 455 | `home_formation_flexibility` | float64 | 75.4% | 2,764 | median 0.685 | 0 | 1 |
| 456 | `away_formation_flexibility` | float64 | 75.3% | 2,756 | median 0.6853 | 0 | 1 |
| 457 | `home_formation_changed_recently` | float64 | 75.9% | 2 | median 1 | 0 | 1 |
| 458 | `away_formation_changed_recently` | float64 | 75.8% | 2 | median 1 | 0 | 1 |
| 459 | `formation_matchup_n` | float64 | 76.2% | 272 | median 25 | 0 | 291 |
| 460 | `formation_matchup_home_rate` | float64 | 76.2% | 5,769 | median 0.4552 | 0.2596 | 0.6221 |
| 461 | `formation_matchup_draw_rate` | float64 | 76.2% | 5,756 | median 0.2555 | 0.1103 | 0.4358 |
| 462 | `formation_total_advantage` | float64 | 76.2% | 5,579 | median 0 | -0.1829 | 0.1617 |
| 463 | `home_expected_formation` | object | 76.4% | 20 | '4-1-2-1-2' | — | — |
| 464 | `away_expected_formation` | object | 76.3% | 20 | '4-1-2-1-2' | — | — |
| 465 | `home_ht_scoring_pct_roll_5` | float64 | 99.1% | 248 | median 0.4333 | 0 | 1 |
| 466 | `home_ht_goals_roll_5` | float64 | 99.4% | 26 | median 0.6 | 0 | 3 |
| 467 | `away_ht_scoring_pct_roll_5` | float64 | 99.1% | 197 | median 0.4167 | 0 | 1 |
| 468 | `away_ht_goals_roll_5` | float64 | 99.4% | 21 | median 0.4 | 0 | 3 |
| 469 | `home_ppg_pace` | float64 | 100.0% | 915 | median 1.182 | 0 | 2.706 |
| 470 | `home_relegation_gap` | float64 | 100.0% | 915 | median 0.2318 | -0.95 | 1.756 |
| 471 | `away_ppg_pace` | float64 | 100.0% | 925 | median 1.206 | 0 | 3 |
| 472 | `away_relegation_gap` | float64 | 100.0% | 925 | median 0.2559 | -0.95 | 2.05 |
| 473 | `form_diff` | float64 | 99.6% | 31 | median 0 | -15 | 15 |
| 474 | `momentum_diff` | float64 | 99.6% | 30 | median 0 | -16 | 17 |
| 475 | `attack_strength_diff` | float64 | 100.0% | 7,172 | median 0 | -5.333 | 3.879 |
| 476 | `defense_strength_diff` | float64 | 100.0% | 7,082 | median 0 | -2.857 | 3.879 |
| 477 | `rolling_gd_diff` | float64 | 99.6% | 157 | median 0 | -5.4 | 4.9 |
| 478 | `rolling_goals_diff` | float64 | 97.2% | 147 | median 0 | -4 | 4.5 |
| 479 | `rolling_xg_diff` | float64 | 65.3% | 5,268 | median -0.03638 | -4.585 | 2.932 |
| 480 | `elo_diff_log` | float64 | 100.0% | 4,712 | median -0.095 | -6.206 | 6.126 |
| 481 | `attack_strength_diff_log` | float64 | 100.0% | 5,550 | median 0 | -1.846 | 1.585 |
| 482 | `home_adj_attack_5_sqrt` | float64 | 100.0% | 5,535 | median 1.113 | 0 | 4.992 |
| 483 | `home_adj_attack_10_sqrt` | float64 | 100.0% | 5,407 | median 1.119 | 0 | 4.872 |
| 484 | `away_adj_attack_5_sqrt` | float64 | 100.0% | 5,515 | median 1.117 | 0 | 4.783 |
| 485 | `away_adj_attack_10_sqrt` | float64 | 100.0% | 5,358 | median 1.121 | 0 | 5.171 |
| 486 | `home_form_points_5_sq` | float64 | 100.0% | 15 | median 0.2178 | 0 | 1 |
| 487 | `away_form_points_5_sq` | float64 | 100.0% | 15 | median 0.2178 | 0 | 1 |
| 488 | `home_elo_momentum` | float64 | 94.5% | 1,931 | median -1.7 | -276 | 177.4 |
| 489 | `away_elo_momentum` | float64 | 94.5% | 1,959 | median -1.3 | -260.6 | 165.5 |
| 490 | `elo_momentum_diff` | float64 | 100.0% | 2,537 | median 0 | -259 | 294.3 |
| 491 | `elo_form_blend_diff` | float64 | 100.0% | 3,768 | median -0.4 | -404.2 | 369 |
| 492 | `elo_form_disagreement` | float64 | 100.0% | 1,270 | median -1.1 | -97.4 | 90.3 |
| 493 | `poisson_home_xg` | float64 | 100.0% | 2,353 | median 1.242 | 0.1 | 5 |
| 494 | `poisson_away_xg` | float64 | 100.0% | 2,412 | median 1.27 | 0.1 | 5 |
| 495 | `poisson_prob_H` | float64 | 100.0% | 4,979 | median 0.3594 | 0.0008 | 0.9319 |
| 496 | `poisson_prob_D` | float64 | 100.0% | 2,512 | median 0.2402 | 0.0095 | 0.8269 |
| 497 | `poisson_prob_A` | float64 | 100.0% | 5,013 | median 0.3708 | 0.0008 | 0.9321 |
| 498 | `is_derby` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 499 | `derby_intensity` | int64 | 100.0% | 4 | median 0 | 0 | 3 |
| 500 | `derby_home_advantage_boost` | float64 | 100.0% | 3 | median 0 | -0.05 | 0 |
| 501 | `total_xg_expected` | float64 | 100.0% | 2,609 | median 2.652 | 0.2 | 9.656 |
| 502 | `combined_goals_per_game` | float64 | 100.0% | 80 | median 1.3 | 0 | 4.167 |
| 503 | `combined_goals_conceded` | float64 | 100.0% | 74 | median 1.3 | 0 | 3.5 |
| 504 | `attack_mismatch_score` | float64 | 100.0% | 1,413 | median 1 | 0 | 33.33 |
| 505 | `defense_mismatch_score` | float64 | 100.0% | 1,426 | median 1 | 0 | 53.33 |
| 506 | `scoring_variance` | float64 | 100.0% | 474 | median 1 | 0 | 2.866 |
| 507 | `home_scoring_rate_5` | float64 | 100.0% | 41 | median 0.6988 | 0 | 0.9975 |
| 508 | `home_conceding_rate_5` | float64 | 100.0% | 12 | median 0.8 | 0 | 1 |
| 509 | `away_scoring_rate_5` | float64 | 100.0% | 45 | median 0.6988 | 0 | 0.9933 |
| 510 | `away_conceding_rate_5` | float64 | 100.0% | 12 | median 0.8 | 0 | 1 |
| 511 | `btts_probability_naive` | float64 | 100.0% | 289 | median 0.4597 | 0 | 0.9688 |
| 512 | `poisson_over_1_5` | float64 | 100.0% | 2,581 | median 0.7426 | 0.0175 | 0.9993 |
| 513 | `poisson_over_2_5` | float64 | 100.0% | 2,608 | median 0.4947 | 0.0011 | 0.9963 |
| 514 | `poisson_over_3_5` | float64 | 100.0% | 2,604 | median 0.2755 | 0.0001 | 0.9867 |
| 515 | `poisson_btts` | float64 | 100.0% | 3,899 | median 0.4736 | 0.0091 | 0.9838 |
| 516 | `h2h_goals_vs_avg` | float64 | 91.2% | 90 | median 0.974 | 0 | 2.996 |
| 517 | `clean_sheet_matchup` | float64 | 100.0% | 27 | median 0.3 | 0 | 1 |
| 518 | `derby_goal_suppression` | float64 | 100.0% | 4 | median 0 | -0.45 | -0 |
| 519 | `league_home_win_rate` | float64 | 100.0% | 2,105 | median 0.4631 | 0.4424 | 1 |
| 520 | `league_draw_rate` | float64 | 100.0% | 2,121 | median 0.2705 | 0 | 0.3068 |
| 521 | `league_avg_goals` | float64 | 100.0% | 2,142 | median 2.607 | 2.2 | 3 |
| 522 | `home_draw_tendency_10` | float64 | 99.4% | 28 | median 0.3 | 0 | 1 |
| 523 | `home_draw_tendency_5` | float64 | 99.4% | 11 | median 0.2 | 0 | 1 |
| 524 | `away_draw_tendency_10` | float64 | 99.4% | 26 | median 0.3 | 0 | 1 |
| 525 | `away_draw_tendency_5` | float64 | 99.4% | 11 | median 0.2 | 0 | 1 |
| 526 | `matchup_competitiveness` | float64 | 100.0% | 8,103 | median 0.814 | 0.4472 | 1 |
| 527 | `both_defenses_strong` | float64 | 100.0% | 6,360 | median 0.8425 | 0 | 2.4 |
| 528 | `both_attacks_weak` | float64 | 100.0% | 1,990 | median 0 | 0 | 1 |
| 529 | `combined_draw_tendency` | float64 | 100.0% | 119 | median 0.25 | 0 | 1 |
| 530 | `defense_similarity` | float64 | 100.0% | 6,513 | median 0.7816 | 0.205 | 1 |
| 531 | `low_scoring_signal` | float64 | 100.0% | 94 | median 1.3 | 0 | 3.5 |
| 532 | `travel_distance_km` | float64 | 100.0% | 545 | median 323.1 | 0 | 1047 |
| 533 | `altitude_diff` | int64 | 100.0% | 425 | median 0 | -325 | 325 |
| 534 | `home_stadium_capacity` | float64 | 100.0% | 41 | median 3.66e+04 | 1e+04 | 7.592e+04 |
| 535 | `long_travel` | float64 | 100.0% | 2 | median 0 | 0 | 1 |
| 536 | `altitude_advantage` | float64 | 100.0% | 2 | median 0 | 0 | 1 |
| 537 | `travel_distance_norm` | float64 | 100.0% | 545 | median 0.2154 | 0 | 0.6979 |
| 538 | `weather_temperature_2m_max` | float64 | 100.0% | 366 | median 16.3 | -6.1 | 38.1 |
| 539 | `weather_temperature_2m_min` | float64 | 100.0% | 334 | median 8.5 | -18.4 | 26.5 |
| 540 | `weather_temperature_2m_mean` | float64 | 100.0% | 336 | median 12.4 | -11.3 | 30.3 |
| 541 | `weather_apparent_temperature_max` | float64 | 100.0% | 431 | median 15 | -9.7 | 40.6 |
| 542 | `weather_apparent_temperature_min` | float64 | 100.0% | 407 | median 6.6 | -22.6 | 31.6 |
| 543 | `weather_precipitation_sum` | float64 | 100.0% | 404 | median 0 | 0 | 100.4 |
| 544 | `weather_rain_sum` | float64 | 100.0% | 400 | median 0 | 0 | 100.4 |
| 545 | `weather_snowfall_sum` | float64 | 100.0% | 59 | median 0 | 0 | 11.2 |
| 546 | `weather_wind_speed_10m_max` | float64 | 100.0% | 358 | median 11.8 | 3.1 | 52.9 |
| 547 | `weather_wind_gusts_10m_max` | float64 | 100.0% | 218 | median 27.4 | 6.8 | 122.4 |
| 548 | `weather_wind_direction_10m_dominant` | float64 | 100.0% | 361 | median 146 | 0 | 360 |
| 549 | `weather_relative_humidity_2m_mean` | float64 | 100.0% | 69 | median 78 | 28 | 99 |
| 550 | `odds_AHCh` | float64 | 34.5% | 22 | median -0.25 | -2.75 | 2.5 |
| 551 | `odds_AHh` | float64 | 34.5% | 20 | median -0.25 | -2.5 | 2.25 |
| 552 | `odds_Avg_lt_2.5` | float64 | 34.5% | 192 | median 1.96 | 1.41 | 3.86 |
| 553 | `odds_Avg_gt_2.5` | float64 | 34.5% | 149 | median 1.85 | 1.24 | 2.86 |
| 554 | `odds_AvgA` | float64 | 34.5% | 827 | median 3.2 | 1.17 | 25.09 |
| 555 | `odds_AvgAHA` | float64 | 34.5% | 54 | median 1.91 | 1.29 | 5.37 |
| 556 | `odds_AvgAHH` | float64 | 34.5% | 49 | median 1.92 | 1.7 | 3.61 |
| 557 | `odds_AvgC_lt_2.5` | float64 | 34.5% | 209 | median 1.95 | 1.36 | 5.04 |
| 558 | `odds_AvgC_gt_2.5` | float64 | 34.5% | 169 | median 1.86 | 1.16 | 3.05 |
| 559 | `odds_AvgCA` | float64 | 34.5% | 847 | median 3.25 | 1.14 | 24.67 |
| 560 | `odds_AvgCD` | float64 | 34.5% | 409 | median 3.59 | 1.72 | 11.6 |
| 561 | `odds_AvgCH` | float64 | 34.5% | 589 | median 2.31 | 1.08 | 20.76 |
| 562 | `odds_AvgD` | float64 | 34.5% | 391 | median 3.64 | 2.74 | 10.06 |
| 563 | `odds_AvgH` | float64 | 34.5% | 572 | median 2.31 | 1.1 | 16.81 |
| 564 | `odds_B365_lt_2.5` | float64 | 34.4% | 71 | median 2 | 1.4 | 4 |
| 565 | `odds_B365_gt_2.5` | float64 | 34.4% | 66 | median 1.9 | 1.25 | 3 |
| 566 | `odds_B365A` | float64 | 99.9% | 125 | median 3.5 | 1.1 | 34 |
| 567 | `odds_B365AHA` | float64 | 34.4% | 47 | median 1.95 | 1.27 | 2.17 |
| 568 | `odds_B365AHH` | float64 | 34.4% | 47 | median 1.95 | 1.7 | 3.55 |
| 569 | `odds_B365C_lt_2.5` | float64 | 34.5% | 73 | median 1.98 | 1.36 | 5 |
| 570 | `odds_B365C_gt_2.5` | float64 | 34.5% | 77 | median 1.9 | 1.16 | 3.2 |
| 571 | `odds_B365CA` | float64 | 34.5% | 106 | median 3.25 | 1.14 | 26 |
| 572 | `odds_B365CAHA` | float64 | 34.5% | 51 | median 1.95 | 1.65 | 2.25 |
| 573 | `odds_B365CAHH` | float64 | 34.5% | 50 | median 1.95 | 1.63 | 2.2 |
| 574 | `odds_B365CD` | float64 | 34.5% | 43 | median 3.6 | 2.63 | 12 |
| 575 | `odds_B365CH` | float64 | 34.5% | 108 | median 2.3 | 1.07 | 17 |
| 576 | `odds_B365D` | float64 | 99.9% | 77 | median 3.5 | 1.4 | 15 |
| 577 | `odds_B365H` | float64 | 99.9% | 125 | median 2.2 | 1.06 | 21 |
| 578 | `odds_Max_lt_2.5` | float64 | 34.5% | 173 | median 2.04 | 1.45 | 4.1 |
| 579 | `odds_Max_gt_2.5` | float64 | 34.5% | 150 | median 1.91 | 1.27 | 3.04 |
| 580 | `odds_MaxA` | float64 | 34.5% | 477 | median 3.35 | 1.2 | 34 |
| 581 | `odds_MaxAHA` | float64 | 34.5% | 54 | median 1.98 | 1.33 | 22 |
| 582 | `odds_MaxAHH` | float64 | 34.5% | 53 | median 1.98 | 1.73 | 3.75 |
| 583 | `odds_MaxC_lt_2.5` | float64 | 34.5% | 199 | median 2.05 | 1.4 | 5.61 |
| 584 | `odds_MaxC_gt_2.5` | float64 | 34.5% | 173 | median 1.95 | 1.19 | 3.27 |
| 585 | `odds_MaxCA` | float64 | 34.5% | 622 | median 3.445 | 1.17 | 34 |
| 586 | `odds_MaxCD` | float64 | 34.5% | 350 | median 3.75 | 1.75 | 14.3 |
| 587 | `odds_MaxCH` | float64 | 34.5% | 532 | median 2.425 | 1.12 | 29 |
| 588 | `odds_MaxD` | float64 | 34.5% | 297 | median 3.83 | 2.87 | 11 |
| 589 | `odds_MaxH` | float64 | 34.5% | 420 | median 2.39 | 1.13 | 19.62 |
| 590 | `odds_P_lt_2.5` | float64 | 30.5% | 191 | median 2.02 | 1.41 | 3.86 |
| 591 | `odds_P_gt_2.5` | float64 | 30.5% | 151 | median 1.88 | 1.28 | 3.04 |
| 592 | `odds_PAHA` | float64 | 30.5% | 50 | median 1.95 | 1.33 | 2.21 |
| 593 | `odds_PAHH` | float64 | 30.5% | 51 | median 1.96 | 1.74 | 3.63 |
| 594 | `odds_PC_lt_2.5` | float64 | 30.5% | 211 | median 2.01 | 1.37 | 5.53 |
| 595 | `odds_PC_gt_2.5` | float64 | 30.5% | 174 | median 1.89 | 1.17 | 3.26 |
| 596 | `odds_PCAHA` | float64 | 30.5% | 58 | median 1.96 | 1.7 | 2.33 |
| 597 | `odds_PCAHH` | float64 | 30.5% | 56 | median 1.96 | 1.68 | 2.29 |
| 598 | `odds_PSA` | float64 | 63.2% | 1,172 | median 3.5 | 1.159 | 41 |
| 599 | `odds_PSCA` | float64 | 63.3% | 1,154 | median 3.5 | 1.14 | 50 |
| 600 | `odds_PSCD` | float64 | 63.3% | 527 | median 3.63 | 2.2 | 17 |
| 601 | `odds_PSCH` | float64 | 63.3% | 734 | median 2.28 | 1.06 | 22 |
| 602 | `odds_PSD` | float64 | 63.2% | 511 | median 3.67 | 2.2 | 19 |
| 603 | `odds_PSH` | float64 | 63.2% | 719 | median 2.27 | 1.06 | 23.6 |
| 604 | `pinnacle_home_prob` | float64 | 63.2% | 5,063 | median 0.43 | 0.04134 | 0.9245 |
| 605 | `pinnacle_draw_prob` | float64 | 63.2% | 5,031 | median 0.2658 | 0.05158 | 0.4433 |
| 606 | `pinnacle_away_prob` | float64 | 63.2% | 5,067 | median 0.2793 | 0.0239 | 0.8418 |
| 607 | `pinnacle_overround` | float64 | 63.2% | 4,999 | median 1.024 | 1.016 | 1.06 |
| 608 | `market_home_prob` | float64 | 34.5% | 2,780 | median 0.4124 | 0.05711 | 0.8672 |
| 609 | `market_draw_prob` | float64 | 34.5% | 2,780 | median 0.2616 | 0.09482 | 0.3421 |
| 610 | `market_away_prob` | float64 | 34.5% | 2,783 | median 0.2978 | 0.03802 | 0.8206 |
| 611 | `market_overround` | float64 | 34.5% | 2,771 | median 1.048 | 0.9939 | 1.08 |
| 612 | `pinnacle_ou_over_prob` | float64 | 30.5% | 664 | median 0.5179 | 0.3169 | 0.751 |
| 613 | `pinnacle_ou_under_prob` | float64 | 30.5% | 664 | median 0.4821 | 0.249 | 0.6831 |
| 614 | `pinnacle_ou_overround` | float64 | 30.5% | 455 | median 1.031 | 1.022 | 1.064 |
| 615 | `market_ou_over_prob` | float64 | 34.5% | 832 | median 0.5147 | 0.3302 | 0.7569 |
| 616 | `market_ou_under_prob` | float64 | 34.5% | 832 | median 0.4853 | 0.2431 | 0.6698 |
| 617 | `market_ou_overround` | float64 | 34.5% | 565 | median 1.051 | 1.041 | 1.075 |
| 618 | `home_prob_best` | float64 | 67.1% | 5,385 | median 0.4284 | 0.04134 | 0.9245 |
| 619 | `draw_prob_best` | float64 | 67.1% | 5,353 | median 0.2656 | 0.05158 | 0.4433 |
| 620 | `away_prob_best` | float64 | 67.1% | 5,389 | median 0.2799 | 0.0239 | 0.8418 |
| 621 | `ou_over_prob_best` | float64 | 34.5% | 857 | median 0.515 | 0.3169 | 0.7569 |
| 622 | `ou_under_prob_best` | float64 | 34.5% | 855 | median 0.485 | 0.2431 | 0.6831 |
| 623 | `sharp_soft_home_div` | float64 | 30.5% | 282 | median 0.0006 | -0.0227 | 0.0252 |
| 624 | `sharp_soft_draw_div` | float64 | 30.5% | 250 | median -0.0003 | -0.0192 | 0.0201 |
| 625 | `sharp_soft_away_div` | float64 | 30.5% | 276 | median -0.0013 | -0.0219 | 0.0325 |
| 626 | `sharp_soft_ou_div` | float64 | 30.5% | 320 | median -0.0001 | -0.0627 | 0.0355 |
| 627 | `ah_line_abs` | float64 | 34.5% | 11 | median 0.5 | 0 | 2.5 |
| 628 | `odds_home_fav` | float64 | 67.1% | 2 | median 1 | 0 | 1 |
| 629 | `market_goal_total` | float64 | 34.5% | 83 | median 2.53 | 2.13 | 3.01 |
| 630 | `odds_consistency` | float64 | 30.5% | 430 | median 0.9904 | 0.8869 | 1 |
| 631 | `ou_consistency` | float64 | 30.5% | 327 | median 0.9919 | 0.9092 | 1 |
| 632 | `line_vel_pin_home` | float64 | 63.1% | 1,256 | median -0.0023 | -0.1239 | 0.1442 |
| 633 | `line_vel_pin_draw` | float64 | 63.1% | 721 | median 0.0018 | -0.0674 | 0.0812 |
| 634 | `line_vel_pin_away` | float64 | 63.1% | 1,217 | median -0.0012 | -0.165 | 0.1593 |
| 635 | `line_vel_mkt_home` | float64 | 34.5% | 996 | median -0.0029 | -0.1175 | 0.1393 |
| 636 | `line_vel_mkt_draw` | float64 | 34.5% | 577 | median 0.0031 | -0.0761 | 0.2756 |
| 637 | `line_vel_mkt_away` | float64 | 34.5% | 976 | median -0.0015 | -0.1838 | 0.1728 |
| 638 | `line_vel_ou_over` | float64 | 30.5% | 995 | median -0.00405 | -0.1309 | 0.1098 |
| 639 | `line_vel_ou_under` | float64 | 30.5% | 1,005 | median 0.00245 | -0.109 | 0.1276 |
| 640 | `ah_line_movement` | float64 | 34.5% | 8 | median 0 | -0.75 | 1.5 |
| 641 | `steam_move_flag` | float64 | 63.1% | 2 | median 0 | 0 | 1 |
| 642 | `home_squad_value` | float64 | 99.9% | 1,437 | median 1.101e+08 | 1.412e+07 | 8.698e+08 |
| 643 | `home_avg_player_value` | float64 | 99.9% | 1,548 | median 3.292e+06 | 5.003e+05 | 3.022e+07 |
| 644 | `home_median_player_value` | float64 | 99.9% | 150 | median 2.2e+06 | 2.25e+05 | 2.75e+07 |
| 645 | `home_max_player_value` | float64 | 99.9% | 87 | median 1.5e+07 | 1.5e+06 | 1.2e+08 |
| 646 | `home_squad_size` | float64 | 100.0% | 51 | median 39 | 21 | 88 |
| 647 | `home_squad_avg_age` | float64 | 100.0% | 1,128 | median 25.13 | 21.55 | 29.29 |
| 648 | `away_squad_value` | float64 | 99.9% | 1,456 | median 1.1e+08 | 1.182e+07 | 8.698e+08 |
| 649 | `away_avg_player_value` | float64 | 99.9% | 1,573 | median 3.303e+06 | 4.927e+05 | 3.022e+07 |
| 650 | `away_median_player_value` | float64 | 99.9% | 153 | median 2.2e+06 | 2.25e+05 | 2.75e+07 |
| 651 | `away_max_player_value` | float64 | 99.9% | 87 | median 1.5e+07 | 1.1e+06 | 1.2e+08 |
| 652 | `away_squad_size` | float64 | 100.0% | 51 | median 39 | 21 | 88 |
| 653 | `away_squad_avg_age` | float64 | 100.0% | 1,121 | median 25.13 | 21.55 | 29.29 |
| 654 | `squad_value_diff` | float64 | 99.7% | 6,866 | median 4.75e+05 | -8.231e+08 | 8.341e+08 |
| 655 | `squad_value_ratio` | float64 | 99.7% | 8,088 | median 1.004 | 0.04343 | 24.36 |
| 656 | `home_transfer_spend` | float64 | 100.0% | 694 | median 2.455e+07 | 0 | 2.653e+08 |
| 657 | `home_transfer_income` | float64 | 100.0% | 652 | median 2.063e+07 | 0 | 2.082e+08 |
| 658 | `home_transfers_in` | float64 | 100.0% | 38 | median 15 | 4 | 109 |
| 659 | `home_transfers_out` | float64 | 100.0% | 73 | median 29 | 8 | 211 |
| 660 | `home_net_spend` | float64 | 100.0% | 784 | median 2.285e+06 | -1.656e+08 | 1.713e+08 |
| 661 | `away_transfer_spend` | float64 | 100.0% | 694 | median 2.455e+07 | 0 | 2.653e+08 |
| 662 | `away_transfer_income` | float64 | 100.0% | 652 | median 2.05e+07 | 0 | 2.082e+08 |
| 663 | `away_transfers_in` | float64 | 100.0% | 38 | median 15 | 4 | 109 |
| 664 | `away_transfers_out` | float64 | 100.0% | 73 | median 29 | 8 | 211 |
| 665 | `away_net_spend` | float64 | 100.0% | 784 | median 2.285e+06 | -1.656e+08 | 1.713e+08 |
| 666 | `home_jan_arrivals` | int64 | 100.0% | 25 | median 0 | 0 | 56 |
| 667 | `home_jan_spend` | int64 | 100.0% | 209 | median 0 | 0 | 1.058e+08 |
| 668 | `home_squad_disruption` | float64 | 100.0% | 24 | median 0 | 0 | 1 |
| 669 | `home_net_squad_delta` | float64 | 100.0% | 438 | median -0.1282 | -3.575 | 2.775 |
| 670 | `away_jan_arrivals` | int64 | 100.0% | 25 | median 0 | 0 | 56 |
| 671 | `away_jan_spend` | int64 | 100.0% | 209 | median 0 | 0 | 1.058e+08 |
| 672 | `away_squad_disruption` | float64 | 100.0% | 24 | median 0 | 0 | 1 |
| 673 | `away_net_squad_delta` | float64 | 100.0% | 438 | median -0.1291 | -3.575 | 2.775 |
| 674 | `net_squad_delta_diff` | float64 | 100.0% | 7,819 | median 0.00025 | -5.962 | 5.962 |
| 675 | `elo_x_form` | float64 | 100.0% | 6,379 | median 3.083 | -41.09 | 116.7 |
| 676 | `attack_defense_mismatch` | float64 | 100.0% | 2,283 | median 0 | -53.33 | 32.73 |
| 677 | `league_pos_diff` | float64 | 100.0% | 39 | median -1 | -19 | 19 |
| 678 | `rest_x_close_elo` | float64 | 100.0% | 20 | median 0 | -18 | 8 |
| 679 | `xg_overperformance_diff` | float64 | 100.0% | 2,432 | median 0 | -4 | 3.88 |
| 680 | `defensive_form_diff` | float64 | 100.0% | 75 | median 0 | -5 | 4 |
| 681 | `attack_form_alignment` | float64 | 100.0% | 1,274 | median 0.049 | -1.32 | 4.421 |
| 682 | `h2h_competitiveness_signal` | float64 | 100.0% | 867 | median -0.1155 | -0.5 | 0.499 |
| 683 | `form_elo_signal` | float64 | 100.0% | 5,911 | median 1.707 | -14.64 | 58.34 |
| 684 | `sharp_soft_x_elo` | float64 | 100.0% | 2,275 | median 0 | -3.041 | 5.341 |
| 685 | `market_elo_disagreement` | float64 | 100.0% | 2,330 | median -0.0188 | -0.3855 | 0.2691 |
| 686 | `goal_total_vs_xg` | float64 | 100.0% | 3,087 | median -0.183 | -6.153 | 2.84 |
| 687 | `ah_x_form` | float64 | 100.0% | 120 | median 0 | -0.63 | 0.3 |
| 688 | `draw_convergence_x_competitiveness` | float64 | 100.0% | 3,229 | median 0.2022 | 0 | 0.8566 |
| 689 | `is_early_kickoff` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 690 | `is_evening_kickoff` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 691 | `is_primetime` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 692 | `is_friday_night` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 693 | `is_monday_night` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 694 | `is_early_season` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 695 | `is_mid_season` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 696 | `is_late_season` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 697 | `is_run_in` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 698 | `is_august` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 699 | `is_december` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 700 | `is_january` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 701 | `is_may` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 702 | `home_travel_fatigue` | float64 | 97.3% | 2,605 | median 48.79 | 0 | 349 |
| 703 | `away_travel_fatigue` | float64 | 97.3% | 2,554 | median 48.93 | 0 | 349 |
| 704 | `home_shot_shot_xg_mean_roll_5` | float64 | 67.0% | 5,439 | median 0.1016 | 0.01452 | 0.2679 |
| 705 | `away_shot_shot_xg_mean_roll_5` | float64 | 66.8% | 5,428 | median 0.1024 | 0.02753 | 0.2507 |
| 706 | `home_shot_shot_dist_mean_roll_5` | float64 | 67.0% | 5,440 | median 19.97 | 14.52 | 29.48 |
| 707 | `away_shot_shot_dist_mean_roll_5` | float64 | 66.8% | 5,428 | median 19.94 | 14.44 | 29.97 |
| 708 | `home_shot_openplay_xg_roll_5` | float64 | 67.0% | 5,313 | median 0.9117 | 0.0344 | 2.356 |
| 709 | `away_shot_openplay_xg_roll_5` | float64 | 66.8% | 5,315 | median 0.9295 | 0.1101 | 2.576 |
| 710 | `home_shot_setpiece_xg_roll_5` | float64 | 67.0% | 5,234 | median 0.2247 | 0 | 0.9373 |
| 711 | `away_shot_setpiece_xg_roll_5` | float64 | 66.8% | 5,192 | median 0.2326 | 0 | 1.005 |
| 712 | `home_shot_counter_xg_roll_5` | float64 | 67.0% | 2,234 | median 0.04872 | 0 | 0.7793 |
| 713 | `away_shot_counter_xg_roll_5` | float64 | 66.8% | 2,200 | median 0.04922 | 0 | 0.7793 |
| 714 | `home_shot_penalty_xg_roll_5` | float64 | 67.0% | 151 | median 0.1554 | 0 | 0.9338 |
| 715 | `away_shot_penalty_xg_roll_5` | float64 | 66.8% | 157 | median 0.1554 | 0 | 0.9338 |
| 716 | `home_shot_bigchance_rate_roll_5` | float64 | 67.0% | 3,674 | median 0.06247 | 0 | 0.3333 |
| 717 | `away_shot_bigchance_rate_roll_5` | float64 | 66.8% | 3,744 | median 0.06324 | 0 | 0.3 |
| 718 | `home_shot_close_rate_roll_5` | float64 | 67.0% | 5,164 | median 0.274 | 0 | 0.6 |
| 719 | `away_shot_close_rate_roll_5` | float64 | 66.8% | 5,171 | median 0.2758 | 0 | 0.6667 |
| 720 | `home_shot_shot_xg_mean_roll_10` | float64 | 67.0% | 5,440 | median 0.1028 | 0.01452 | 0.2026 |
| 721 | `away_shot_shot_xg_mean_roll_10` | float64 | 66.8% | 5,428 | median 0.103 | 0.02753 | 0.1998 |
| 722 | `home_shot_shot_dist_mean_roll_10` | float64 | 67.0% | 5,440 | median 19.99 | 14.95 | 29.48 |
| 723 | `away_shot_shot_dist_mean_roll_10` | float64 | 66.8% | 5,428 | median 19.98 | 15.26 | 29.97 |
| 724 | `home_shot_openplay_xg_roll_10` | float64 | 67.0% | 5,368 | median 0.9129 | 0.0344 | 2.17 |
| 725 | `away_shot_openplay_xg_roll_10` | float64 | 66.8% | 5,339 | median 0.9239 | 0.1101 | 2.18 |
| 726 | `home_shot_setpiece_xg_roll_10` | float64 | 67.0% | 5,193 | median 0.2364 | 0 | 0.7944 |
| 727 | `away_shot_setpiece_xg_roll_10` | float64 | 66.8% | 5,177 | median 0.2394 | 0 | 1.005 |
| 728 | `home_shot_counter_xg_roll_10` | float64 | 67.0% | 2,638 | median 0.06103 | 0 | 0.51 |
| 729 | `away_shot_counter_xg_roll_10` | float64 | 66.8% | 2,637 | median 0.06033 | 0 | 0.4704 |
| 730 | `home_shot_penalty_xg_roll_10` | float64 | 67.0% | 384 | median 0.09741 | 0 | 0.7807 |
| 731 | `away_shot_penalty_xg_roll_10` | float64 | 66.8% | 385 | median 0.1548 | 0 | 0.7788 |
| 732 | `home_shot_bigchance_rate_roll_10` | float64 | 67.0% | 4,762 | median 0.06437 | 0 | 0.25 |
| 733 | `away_shot_bigchance_rate_roll_10` | float64 | 66.8% | 4,737 | median 0.0649 | 0 | 0.2056 |
| 734 | `home_shot_close_rate_roll_10` | float64 | 67.0% | 5,392 | median 0.2746 | 0 | 0.6 |
| 735 | `away_shot_close_rate_roll_10` | float64 | 66.8% | 5,383 | median 0.2753 | 0 | 0.6667 |
| 736 | `home_xg_share_openplay_roll_5` | float64 | 67.0% | 5,432 | median 0.7259 | 0.2683 | 1 |
| 737 | `away_xg_share_openplay_roll_5` | float64 | 66.8% | 5,421 | median 0.7232 | 0.2966 | 1 |
| 738 | `home_xg_conceded_share_openplay_roll_5` | float64 | 67.0% | 5,436 | median 0.7254 | 0.2913 | 1 |
| 739 | `away_xg_conceded_share_openplay_roll_5` | float64 | 66.8% | 5,415 | median 0.7254 | 0.2831 | 1 |
| 740 | `home_xg_share_setpiece_roll_5` | float64 | 67.0% | 5,425 | median 0.1749 | 0 | 0.5985 |
| 741 | `away_xg_share_setpiece_roll_5` | float64 | 66.8% | 5,415 | median 0.176 | 0 | 0.6284 |
| 742 | `home_xg_conceded_share_setpiece_roll_5` | float64 | 67.0% | 5,431 | median 0.1763 | 0 | 0.7087 |
| 743 | `away_xg_conceded_share_setpiece_roll_5` | float64 | 66.8% | 5,406 | median 0.1738 | 0 | 0.6773 |
| 744 | `home_xg_share_counter_roll_5` | float64 | 67.0% | 3,339 | median 0.03815 | 0 | 0.5068 |
| 745 | `away_xg_share_counter_roll_5` | float64 | 66.8% | 3,336 | median 0.03724 | 0 | 0.4294 |
| 746 | `home_xg_conceded_share_counter_roll_5` | float64 | 67.0% | 3,346 | median 0.03825 | 0 | 0.4888 |
| 747 | `away_xg_conceded_share_counter_roll_5` | float64 | 66.8% | 3,294 | median 0.03828 | 0 | 0.4872 |
| 748 | `home_xg_share_penalty_roll_5` | float64 | 67.0% | 3,001 | median 0.08875 | 0 | 0.6646 |
| 749 | `away_xg_share_penalty_roll_5` | float64 | 66.8% | 3,010 | median 0.08835 | 0 | 0.5295 |
| 750 | `home_xg_conceded_share_penalty_roll_5` | float64 | 67.0% | 3,083 | median 0.09127 | 0 | 0.5663 |
| 751 | `away_xg_conceded_share_penalty_roll_5` | float64 | 66.8% | 3,036 | median 0.09122 | 0 | 0.7169 |
| 752 | `home_xg_share_openplay_roll_10` | float64 | 67.0% | 5,434 | median 0.7202 | 0.2873 | 1 |
| 753 | `away_xg_share_openplay_roll_10` | float64 | 66.8% | 5,421 | median 0.7203 | 0.303 | 1 |
| 754 | `home_xg_conceded_share_openplay_roll_10` | float64 | 67.0% | 5,437 | median 0.7206 | 0.2958 | 1 |
| 755 | `away_xg_conceded_share_openplay_roll_10` | float64 | 66.8% | 5,420 | median 0.7198 | 0.2831 | 1 |
| 756 | `home_xg_share_setpiece_roll_10` | float64 | 67.0% | 5,434 | median 0.1807 | 0 | 0.4825 |
| 757 | `away_xg_share_setpiece_roll_10` | float64 | 66.8% | 5,421 | median 0.1824 | 0 | 0.552 |
| 758 | `home_xg_conceded_share_setpiece_roll_10` | float64 | 67.0% | 5,434 | median 0.1809 | 0 | 0.5941 |
| 759 | `away_xg_conceded_share_setpiece_roll_10` | float64 | 66.8% | 5,416 | median 0.1797 | 0 | 0.578 |
| 760 | `home_xg_share_counter_roll_10` | float64 | 67.0% | 4,416 | median 0.04683 | 0 | 0.5068 |
| 761 | `away_xg_share_counter_roll_10` | float64 | 66.8% | 4,407 | median 0.04638 | 0 | 0.3755 |
| 762 | `home_xg_conceded_share_counter_roll_10` | float64 | 67.0% | 4,428 | median 0.04873 | 0 | 0.3219 |
| 763 | `away_xg_conceded_share_counter_roll_10` | float64 | 66.8% | 4,412 | median 0.04924 | 0 | 0.3195 |
| 764 | `home_xg_share_penalty_roll_10` | float64 | 67.0% | 4,238 | median 0.08734 | 0 | 0.5525 |
| 765 | `away_xg_share_penalty_roll_10` | float64 | 66.8% | 4,239 | median 0.08789 | 0 | 0.4699 |
| 766 | `home_xg_conceded_share_penalty_roll_10` | float64 | 67.0% | 4,310 | median 0.08949 | 0 | 0.5237 |
| 767 | `away_xg_conceded_share_penalty_roll_10` | float64 | 66.8% | 4,276 | median 0.089 | 0 | 0.7169 |
| 768 | `home_european_matches_last_7d` | float64 | 76.6% | 2 | median 0 | 0 | 1 |
| 769 | `home_european_matches_last_14d` | float64 | 76.6% | 3 | median 0 | 0 | 2 |
| 770 | `home_coppa_matches_last_7d` | float64 | 76.6% | 2 | median 0 | 0 | 1 |
| 771 | `home_coppa_matches_last_14d` | float64 | 76.6% | 3 | median 0 | 0 | 2 |
| 772 | `home_days_since_european` | float64 | 24.1% | 174 | median 17 | 3 | 335 |
| 773 | `home_total_congestion_7_including_cups` | float64 | 76.6% | 3 | median 1 | 0 | 2 |
| 774 | `home_total_congestion_14_including_cups` | float64 | 76.6% | 5 | median 2 | 0 | 4 |
| 775 | `away_european_matches_last_7d` | float64 | 76.6% | 2 | median 0 | 0 | 1 |
| 776 | `away_european_matches_last_14d` | float64 | 76.6% | 3 | median 0 | 0 | 2 |
| 777 | `away_coppa_matches_last_7d` | float64 | 76.6% | 2 | median 0 | 0 | 1 |
| 778 | `away_coppa_matches_last_14d` | float64 | 76.6% | 3 | median 0 | 0 | 2 |
| 779 | `away_days_since_european` | float64 | 24.0% | 179 | median 17 | 3 | 339 |
| 780 | `away_total_congestion_7_including_cups` | float64 | 76.6% | 3 | median 1 | 0 | 2 |
| 781 | `away_total_congestion_14_including_cups` | float64 | 76.6% | 5 | median 2 | 0 | 4 |
| 782 | `home_es_xg_5` | float64 | 66.1% | 5,271 | median 1.282 | 0.3305 | 3.227 |
| 783 | `home_es_xg_against_5` | float64 | 66.1% | 5,282 | median 1.32 | 0.2647 | 3.504 |
| 784 | `home_es_xg_15` | float64 | 65.0% | 5,233 | median 1.299 | 0.4871 | 2.635 |
| 785 | `home_es_xg_against_15` | float64 | 65.0% | 5,227 | median 1.314 | 0.4736 | 2.5 |
| 786 | `home_es_npxg_5` | float64 | 66.1% | 5,260 | median 1.148 | 0.2352 | 3.173 |
| 787 | `home_es_npxg_against_5` | float64 | 66.1% | 5,240 | median 1.18 | 0.2551 | 3.348 |
| 788 | `home_es_npxg_15` | float64 | 65.0% | 5,228 | median 1.162 | 0.4567 | 2.505 |
| 789 | `home_es_npxg_against_15` | float64 | 65.0% | 5,220 | median 1.174 | 0.447 | 2.345 |
| 790 | `home_es_shots_5` | float64 | 75.0% | 161 | median 12.8 | 4.2 | 24 |
| 791 | `home_es_shots_against_5` | float64 | 75.0% | 165 | median 13 | 5.2 | 27.2 |
| 792 | `home_es_shots_15` | float64 | 73.7% | 541 | median 12.93 | 6 | 21.73 |
| 793 | `home_es_shots_against_15` | float64 | 73.7% | 534 | median 13.07 | 6.333 | 23 |
| 794 | `home_es_sot_5` | float64 | 75.0% | 76 | median 4.2 | 0.8 | 10 |
| 795 | `home_es_sot_against_5` | float64 | 75.0% | 78 | median 4.4 | 0.8 | 9.8 |
| 796 | `home_es_sot_15` | float64 | 73.7% | 286 | median 4.25 | 1.533 | 8.4 |
| 797 | `home_es_sot_against_15` | float64 | 73.7% | 279 | median 4.333 | 1.533 | 8 |
| 798 | `home_es_clear_5` | float64 | 66.1% | 25 | median 0.6 | 0 | 3 |
| 799 | `home_es_clear_against_5` | float64 | 66.1% | 27 | median 0.6 | 0 | 3 |
| 800 | `home_es_clear_15` | float64 | 65.0% | 98 | median 0.6667 | 0 | 2 |
| 801 | `home_es_clear_against_15` | float64 | 65.0% | 108 | median 0.6667 | 0 | 2.333 |
| 802 | `home_es_box_shots_5` | float64 | 66.1% | 103 | median 6.8 | 1.6 | 16.4 |
| 803 | `home_es_box_shots_against_5` | float64 | 66.1% | 112 | median 7 | 1.4 | 16.6 |
| 804 | `home_es_box_shots_15` | float64 | 65.0% | 324 | median 6.867 | 2.714 | 14.07 |
| 805 | `home_es_box_shots_against_15` | float64 | 65.0% | 338 | median 6.933 | 2.4 | 13.8 |
| 806 | `home_es_xg_per_shot_5` | float64 | 66.1% | 5,371 | median 0.09239 | 0.04018 | 0.1901 |
| 807 | `home_es_xg_per_shot_against_5` | float64 | 66.1% | 5,371 | median 0.09311 | 0.03541 | 0.1963 |
| 808 | `home_es_xg_per_shot_15` | float64 | 65.0% | 5,276 | median 0.09359 | 0.05187 | 0.1432 |
| 809 | `home_es_xg_per_shot_against_15` | float64 | 65.0% | 5,276 | median 0.09315 | 0.0532 | 0.151 |
| 810 | `home_es_corners_15` | float64 | 73.7% | 302 | median 5.067 | 1.571 | 9.2 |
| 811 | `home_es_corners_against_15` | float64 | 73.7% | 308 | median 5.067 | 2.067 | 8.8 |
| 812 | `home_es_setpiece_xg_15` | float64 | 65.0% | 5,093 | median 0.2407 | 0.011 | 0.6761 |
| 813 | `home_es_setpiece_xg_against_15` | float64 | 65.0% | 5,072 | median 0.2393 | 0.02844 | 0.654 |
| 814 | `home_es_fastbreak_xg_15` | float64 | 65.0% | 2,762 | median 0.06365 | 0 | 0.4285 |
| 815 | `home_es_fastbreak_xg_against_15` | float64 | 65.0% | 2,769 | median 0.0673 | 0 | 0.4172 |
| 816 | `home_es_xg_1h_15` | float64 | 65.0% | 5,189 | median 0.5743 | 0.1524 | 1.298 |
| 817 | `home_es_xg_1h_against_15` | float64 | 65.0% | 5,189 | median 0.5816 | 0.1739 | 1.675 |
| 818 | `home_es_xg_2h_15` | float64 | 65.0% | 5,195 | median 0.7239 | 0.1728 | 1.586 |
| 819 | `home_es_xg_2h_against_15` | float64 | 65.0% | 5,212 | median 0.7286 | 0.2068 | 1.587 |
| 820 | `home_es_possession_15` | float64 | 73.7% | 4,207 | median 49.85 | 33.2 | 65.17 |
| 821 | `home_es_pass_acc_15` | float64 | 73.7% | 5,981 | median 0.8029 | 0.6288 | 0.9013 |
| 822 | `home_es_long_share_15` | float64 | 73.7% | 5,981 | median 0.132 | 0.06377 | 0.2591 |
| 823 | `home_es_cross_share_15` | float64 | 73.7% | 5,981 | median 0.0446 | 0.0212 | 0.09619 |
| 824 | `home_es_passes_per_def_action_15` | float64 | 46.6% | 3,756 | median 12.43 | 6.749 | 23.36 |
| 825 | `home_es_fouls_15` | float64 | 73.7% | 460 | median 13.73 | 8 | 21.14 |
| 826 | `home_es_yellow_cards_15` | float64 | 73.7% | 154 | median 2.143 | 0.8 | 3.857 |
| 827 | `home_es_offsides_15` | float64 | 73.7% | 236 | median 2 | 0.3571 | 5.857 |
| 828 | `home_es_saves_15` | float64 | 73.7% | 238 | median 3 | 1.133 | 6.714 |
| 829 | `home_es_interceptions_15` | float64 | 46.6% | 450 | median 8.2 | 0 | 16.75 |
| 830 | `home_es_clearances_15` | float64 | 73.7% | 816 | median 18.93 | 8.4 | 40.47 |
| 831 | `home_es_tackles_won_rate_15` | float64 | 73.7% | 5,966 | median 0.6633 | 0.4485 | 0.8619 |
| 832 | `home_es_header_xg_15` | float64 | 65.0% | 5,090 | median 0.21 | 0.01794 | 0.6236 |
| 833 | `home_es_goals_minus_xg_15` | float64 | 65.0% | 5,262 | median 0.01171 | -1.003 | 1.253 |
| 834 | `home_es_conceded_minus_xga_15` | float64 | 65.0% | 5,258 | median 0.01111 | -1.115 | 1.341 |
| 835 | `home_es_sub_goal_inv_15` | float64 | 74.1% | 58 | median 0.2667 | 0 | 1.133 |
| 836 | `away_es_xg_5` | float64 | 66.0% | 5,282 | median 1.316 | 0.3642 | 3.355 |
| 837 | `away_es_xg_against_5` | float64 | 66.0% | 5,271 | median 1.294 | 0.2115 | 3.479 |
| 838 | `away_es_xg_15` | float64 | 64.9% | 5,230 | median 1.307 | 0.5282 | 2.714 |
| 839 | `away_es_xg_against_15` | float64 | 64.9% | 5,233 | median 1.308 | 0.4627 | 2.492 |
| 840 | `away_es_npxg_5` | float64 | 66.0% | 5,265 | median 1.18 | 0.3552 | 3.273 |
| 841 | `away_es_npxg_against_5` | float64 | 66.0% | 5,253 | median 1.159 | 0.2115 | 3.323 |
| 842 | `away_es_npxg_15` | float64 | 64.9% | 5,224 | median 1.167 | 0.4622 | 2.506 |
| 843 | `away_es_npxg_against_15` | float64 | 64.9% | 5,224 | median 1.166 | 0.435 | 2.233 |
| 844 | `away_es_shots_5` | float64 | 74.8% | 157 | median 13 | 4.6 | 25.25 |
| 845 | `away_es_shots_against_5` | float64 | 74.8% | 163 | median 12.8 | 4.2 | 26.8 |
| 846 | `away_es_shots_15` | float64 | 73.6% | 528 | median 13 | 6.467 | 21.67 |
| 847 | `away_es_shots_against_15` | float64 | 73.6% | 532 | median 12.93 | 6.133 | 22.5 |
| 848 | `away_es_sot_5` | float64 | 74.8% | 76 | median 4.2 | 0.8 | 10 |
| 849 | `away_es_sot_against_5` | float64 | 74.8% | 81 | median 4.2 | 0.6 | 9.6 |
| 850 | `away_es_sot_15` | float64 | 73.6% | 281 | median 4.267 | 1.667 | 8.2 |
| 851 | `away_es_sot_against_15` | float64 | 73.6% | 290 | median 4.267 | 1.467 | 8 |
| 852 | `away_es_clear_5` | float64 | 66.0% | 25 | median 0.6 | 0 | 2.8 |
| 853 | `away_es_clear_against_5` | float64 | 66.0% | 26 | median 0.6 | 0 | 3 |
| 854 | `away_es_clear_15` | float64 | 64.9% | 98 | median 0.6667 | 0 | 2 |
| 855 | `away_es_clear_against_15` | float64 | 64.9% | 103 | median 0.6667 | 0 | 2.067 |
| 856 | `away_es_box_shots_5` | float64 | 66.0% | 101 | median 7 | 1.8 | 17.2 |
| 857 | `away_es_box_shots_against_5` | float64 | 66.0% | 108 | median 6.8 | 1 | 17.4 |
| 858 | `away_es_box_shots_15` | float64 | 64.9% | 318 | median 6.933 | 2.867 | 14 |
| 859 | `away_es_box_shots_against_15` | float64 | 64.9% | 316 | median 6.867 | 2.267 | 14 |
| 860 | `away_es_xg_per_shot_5` | float64 | 66.0% | 5,362 | median 0.09284 | 0.04398 | 0.1823 |
| 861 | `away_es_xg_per_shot_against_5` | float64 | 66.0% | 5,363 | median 0.0928 | 0.03604 | 0.1765 |
| 862 | `away_es_xg_per_shot_15` | float64 | 64.9% | 5,270 | median 0.09364 | 0.05451 | 0.1396 |
| 863 | `away_es_xg_per_shot_against_15` | float64 | 64.9% | 5,270 | median 0.09328 | 0.05328 | 0.1551 |
| 864 | `away_es_corners_15` | float64 | 73.6% | 293 | median 5.067 | 1.75 | 9.5 |
| 865 | `away_es_corners_against_15` | float64 | 73.6% | 308 | median 5.067 | 2.133 | 8.875 |
| 866 | `away_es_setpiece_xg_15` | float64 | 64.9% | 5,067 | median 0.2418 | 0.01471 | 0.6763 |
| 867 | `away_es_setpiece_xg_against_15` | float64 | 64.9% | 5,065 | median 0.2369 | 0.0205 | 0.672 |
| 868 | `away_es_fastbreak_xg_15` | float64 | 64.9% | 2,788 | median 0.06387 | 0 | 0.459 |
| 869 | `away_es_fastbreak_xg_against_15` | float64 | 64.9% | 2,763 | median 0.06644 | 0 | 0.3956 |
| 870 | `away_es_xg_1h_15` | float64 | 64.9% | 5,170 | median 0.5773 | 0.1465 | 1.314 |
| 871 | `away_es_xg_1h_against_15` | float64 | 64.9% | 5,171 | median 0.5777 | 0.197 | 1.522 |
| 872 | `away_es_xg_2h_15` | float64 | 64.9% | 5,186 | median 0.7291 | 0.1846 | 1.605 |
| 873 | `away_es_xg_2h_against_15` | float64 | 64.9% | 5,201 | median 0.7256 | 0.2059 | 1.512 |
| 874 | `away_es_possession_15` | float64 | 73.6% | 4,205 | median 49.91 | 33.08 | 65.87 |
| 875 | `away_es_pass_acc_15` | float64 | 73.6% | 5,975 | median 0.8034 | 0.6253 | 0.9025 |
| 876 | `away_es_long_share_15` | float64 | 73.6% | 5,975 | median 0.1318 | 0.06046 | 0.2596 |
| 877 | `away_es_cross_share_15` | float64 | 73.6% | 5,975 | median 0.04487 | 0.02103 | 0.09646 |
| 878 | `away_es_passes_per_def_action_15` | float64 | 46.6% | 3,763 | median 12.43 | 6.851 | 22.48 |
| 879 | `away_es_fouls_15` | float64 | 73.6% | 471 | median 13.73 | 7.667 | 21.5 |
| 880 | `away_es_yellow_cards_15` | float64 | 73.6% | 153 | median 2.143 | 0.8 | 3.833 |
| 881 | `away_es_offsides_15` | float64 | 73.6% | 230 | median 2 | 0.3333 | 5.714 |
| 882 | `away_es_saves_15` | float64 | 73.6% | 229 | median 3 | 1.133 | 6.667 |
| 883 | `away_es_interceptions_15` | float64 | 46.6% | 448 | median 8.143 | 0 | 17.29 |
| 884 | `away_es_clearances_15` | float64 | 73.6% | 807 | median 18.8 | 8.067 | 41.13 |
| 885 | `away_es_tackles_won_rate_15` | float64 | 73.6% | 5,965 | median 0.6638 | 0.4609 | 0.857 |
| 886 | `away_es_header_xg_15` | float64 | 64.9% | 5,073 | median 0.213 | 0.01095 | 0.621 |
| 887 | `away_es_goals_minus_xg_15` | float64 | 64.9% | 5,254 | median 0.01474 | -1.053 | 1.281 |
| 888 | `away_es_conceded_minus_xga_15` | float64 | 64.9% | 5,255 | median 0.00753 | -0.8969 | 1.191 |
| 889 | `away_es_sub_goal_inv_15` | float64 | 74.0% | 59 | median 0.2667 | 0 | 1.167 |
| 890 | `home_es_rt_att` | float64 | 65.5% | 5,307 | median 0.01452 | -0.4767 | 0.9626 |
| 891 | `home_es_rt_def` | float64 | 65.5% | 5,307 | median 0.01611 | -0.6303 | 0.9136 |
| 892 | `away_es_rt_att` | float64 | 65.5% | 5,307 | median 0.01665 | -0.4658 | 0.947 |
| 893 | `away_es_rt_def` | float64 | 65.5% | 5,307 | median 0.01507 | -0.6279 | 0.835 |
| 894 | `es_rt_exp_xg_home` | float64 | 65.5% | 5,309 | median 1.451 | 0.5244 | 2.821 |
| 895 | `es_rt_exp_xg_away` | float64 | 65.5% | 5,306 | median 1.17 | 0.2 | 2.673 |
| 896 | `es_rt_exp_xg_total` | float64 | 65.5% | 5,309 | median 2.671 | 1.558 | 3.837 |
| 897 | `es_rt_exp_xg_diff` | float64 | 65.5% | 5,309 | median 0.2886 | -1.509 | 2.167 |
| 898 | `home_es_sq_xg90` | float64 | 66.5% | 5,402 | median 1.306 | 0 | 2.992 |
| 899 | `home_es_sq_xa90` | float64 | 66.5% | 5,402 | median 0.8844 | 0.03864 | 1.782 |
| 900 | `home_es_sq_shots90` | float64 | 75.8% | 6,154 | median 12.87 | 4.348 | 20.87 |
| 901 | `home_es_sq_sot90` | float64 | 75.8% | 6,154 | median 4.181 | 0.9454 | 8.024 |
| 902 | `home_es_sq_top_xg90` | float64 | 66.5% | 5,291 | median 0.4109 | 0 | 1.502 |
| 903 | `home_es_sq_coverage` | float64 | 75.8% | 3,015 | median 0.9885 | 0 | 1 |
| 904 | `home_es_sq_experience` | float64 | 75.8% | 6,154 | median 77.82 | 1.7 | 199.7 |
| 905 | `home_es_sq_rotation` | float64 | 75.8% | 21 | median 18 | 11 | 31 |
| 906 | `home_es_sq_continuity` | float64 | 75.8% | 15 | median 0.7273 | 0.09091 | 1 |
| 907 | `home_es_sq_gk_prevented` | float64 | 62.7% | 5,082 | median 0.01222 | -1.324 | 1.168 |
| 908 | `home_es_sq_age` | float64 | 75.8% | 6,155 | median 27.44 | 23.64 | 32.72 |
| 909 | `away_es_sq_xg90` | float64 | 66.5% | 5,395 | median 1.312 | 0 | 2.914 |
| 910 | `away_es_sq_xa90` | float64 | 66.5% | 5,397 | median 0.8839 | 0.1271 | 2.241 |
| 911 | `away_es_sq_shots90` | float64 | 75.7% | 6,147 | median 12.96 | 1.833 | 21.42 |
| 912 | `away_es_sq_sot90` | float64 | 75.7% | 6,146 | median 4.201 | 0.7421 | 8.058 |
| 913 | `away_es_sq_top_xg90` | float64 | 66.4% | 5,247 | median 0.4121 | 0 | 1.502 |
| 914 | `away_es_sq_coverage` | float64 | 75.7% | 3,001 | median 0.9883 | 0 | 1 |
| 915 | `away_es_sq_experience` | float64 | 75.7% | 6,147 | median 78.13 | 1.647 | 200.4 |
| 916 | `away_es_sq_rotation` | float64 | 75.7% | 21 | median 18 | 11 | 31 |
| 917 | `away_es_sq_continuity` | float64 | 75.7% | 16 | median 0.7273 | 0 | 1 |
| 918 | `away_es_sq_gk_prevented` | float64 | 62.6% | 5,080 | median 0.008642 | -1.004 | 1.225 |
| 919 | `away_es_sq_age` | float64 | 75.7% | 6,148 | median 27.44 | 23.54 | 32.68 |
| 920 | `es_mix_xg_home_5` | float64 | 65.4% | 5,243 | median 1.309 | 0.5014 | 2.775 |
| 921 | `es_mix_xg_away_5` | float64 | 65.4% | 5,246 | median 1.332 | 0.5242 | 2.67 |
| 922 | `es_mix_xg_total_5` | float64 | 65.4% | 5,245 | median 2.673 | 1.479 | 4.233 |
| 923 | `es_mix_xg_diff_5` | float64 | 65.4% | 5,285 | median -0.02512 | -1.738 | 1.82 |
| 924 | `es_mix_npxg_home_5` | float64 | 65.4% | 5,236 | median 1.175 | 0.4538 | 2.539 |
| 925 | `es_mix_npxg_away_5` | float64 | 65.4% | 5,238 | median 1.198 | 0.4759 | 2.437 |
| 926 | `es_mix_npxg_total_5` | float64 | 65.4% | 5,255 | median 2.404 | 1.351 | 3.889 |
| 927 | `es_mix_npxg_diff_5` | float64 | 65.4% | 5,286 | median -0.0267 | -1.521 | 1.664 |
| 928 | `es_mix_shots_home_5` | float64 | 73.6% | 454 | median 13 | 6 | 22.7 |
| 929 | `es_mix_shots_away_5` | float64 | 73.6% | 468 | median 13.2 | 6.2 | 21.9 |
| 930 | `es_mix_shots_total_5` | float64 | 73.6% | 578 | median 26.2 | 17.93 | 35.4 |
| 931 | `es_mix_shots_diff_5` | float64 | 73.6% | 963 | median -0.3 | -12.6 | 13.6 |
| 932 | `es_mix_clear_home_5` | float64 | 65.4% | 81 | median 0.6 | 0 | 2.2 |
| 933 | `es_mix_clear_away_5` | float64 | 65.4% | 80 | median 0.7 | 0 | 2.2 |
| 934 | `es_mix_clear_total_5` | float64 | 65.4% | 125 | median 1.3 | 0.2 | 3.2 |
| 935 | `es_mix_clear_diff_5` | float64 | 65.4% | 212 | median 0 | -1.7 | 1.8 |
| 936 | `es_mix_xg_home_15` | float64 | 63.5% | 5,134 | median 1.322 | 0.6028 | 2.353 |
| 937 | `es_mix_xg_away_15` | float64 | 63.5% | 5,120 | median 1.329 | 0.618 | 2.409 |
| 938 | `es_mix_xg_total_15` | float64 | 63.5% | 5,133 | median 2.673 | 1.746 | 3.941 |
| 939 | `es_mix_xg_diff_15` | float64 | 63.5% | 5,150 | median -0.008497 | -1.182 | 1.382 |
| 940 | `es_mix_npxg_home_15` | float64 | 63.5% | 5,119 | median 1.191 | 0.5768 | 2.069 |
| 941 | `es_mix_npxg_away_15` | float64 | 63.5% | 5,118 | median 1.193 | 0.5395 | 2.215 |
| 942 | `es_mix_npxg_total_15` | float64 | 63.5% | 5,137 | median 2.407 | 1.587 | 3.691 |
| 943 | `es_mix_npxg_diff_15` | float64 | 63.5% | 5,145 | median -0.007947 | -1.089 | 1.227 |
| 944 | `es_mix_shots_home_15` | float64 | 71.7% | 1,659 | median 13 | 7.967 | 19.4 |
| 945 | `es_mix_shots_away_15` | float64 | 71.7% | 1,665 | median 13.1 | 7.933 | 19.67 |
| 946 | `es_mix_shots_total_15` | float64 | 71.7% | 1,741 | median 26.17 | 20.17 | 33.64 |
| 947 | `es_mix_shots_diff_15` | float64 | 71.7% | 2,441 | median -0.1 | -9.4 | 9.667 |
| 948 | `es_mix_clear_home_15` | float64 | 63.5% | 371 | median 0.6667 | 0.1333 | 1.633 |
| 949 | `es_mix_clear_away_15` | float64 | 63.5% | 374 | median 0.6667 | 0.1333 | 1.842 |
| 950 | `es_mix_clear_total_15` | float64 | 63.5% | 444 | median 1.333 | 0.4667 | 2.733 |
| 951 | `es_mix_clear_diff_15` | float64 | 63.5% | 615 | median 0 | -1.3 | 1.233 |
| 952 | `es_sq_xg90_diff` | float64 | 66.0% | 5,360 | median -0.01107 | -2.128 | 1.826 |
| 953 | `es_sq_xg90_sum` | float64 | 66.0% | 5,360 | median 2.663 | 0.165 | 4.366 |
| 954 | `es_sq_xa90_diff` | float64 | 66.0% | 5,360 | median -0.004768 | -1.367 | 1.052 |
| 955 | `es_sq_xa90_sum` | float64 | 66.0% | 5,360 | median 1.814 | 0.3334 | 3.586 |
| 956 | `es_sq_shots90_diff` | float64 | 75.2% | 6,108 | median -0.0359 | -11.14 | 10.67 |
| 957 | `es_sq_shots90_sum` | float64 | 75.2% | 6,108 | median 26.07 | 9.396 | 39.17 |
| 958 | `es_sq_experience_diff` | float64 | 75.2% | 6,108 | median -0.1288 | -162.1 | 167.7 |
| 959 | `es_sq_experience_sum` | float64 | 75.2% | 6,107 | median 160.5 | 3.591 | 360.3 |
| 960 | `es_sq_gk_prevented_diff` | float64 | 59.2% | 4,809 | median -0.006807 | -1.79 | 1.259 |
| 961 | `es_sq_gk_prevented_sum` | float64 | 59.2% | 4,810 | median 0.00947 | -1.654 | 1.407 |
| 962 | `es_sq_age_diff` | float64 | 75.2% | 6,108 | median -0.03177 | -6.544 | 7.276 |
| 963 | `es_sq_age_sum` | float64 | 75.2% | 6,108 | median 54.92 | 48.82 | 62.34 |

### `data/features/features.parquet`

The same frame under its all-leagues name (Serie A is the one league).

- **Size:** 19.5 MB · **Written:** 2026-12-08 04:01
- **Named in code by:** `features/build.py`, `ml/data.py`, `scripts/data/matchday_updater.py`, `scripts/models/retrain_no_odds_catboost.py`, `scripts/models/train_epl.py`, `scripts/models/train_league.py`, `scripts/models/train_xg.py`, `scripts/pipeline/health_check.py` (+7 more)
- **Rows:** 8,120 · **Columns:** 963
- **`match_date`:** 2005-08-27 → 2026-12-07
- **Seasons:** 22 (2005-2006 → 2026-2027)
- **Columns:** the 963 of `data/features/features_serie_a.parquet`. The table is not repeated; what differs:
- **Blank on every row here, filled there (0):** none

### `data/features/player_metadata.json`

Per-player bio from the record's player directory (see the notes above the audit).

- **Size:** 756.7 KB · **Written:** 2026-12-08 02:50
- **Named in code by:** `scripts/data/build_player_metadata.py`, `scripts/data/matchday_updater.py`, `web/advisor.py`, `web/app.py`, `web/match_record.py`
- **Top level:** a map of 4,350 records (e.g. `'2663'`, `'3368'`, `'4605'`)
- **A record's fields:** `name`, `position`, `nationality`, `team`, `date_of_birth`, `age`, `height`

### `data/features/player_xg_profiles.json`

Per-player xG per 90 from the record, written by the line-up xG leg (`features/player_xg_model.py`).

- **Size:** 1.8 MB · **Written:** 2026-12-09 14:50
- **Named in code by:** `features/player_xg_model.py`, `scraper/lineup_fetcher.py`, `web/app.py`
- **Top level:** a map of 5,318 records (e.g. `'Samir Handanovic\|Udinese'`, `'Juan\|Roma'`, `'Philippe Mexes\|Roma'`)
- **A record's fields:** `player_name`, `team`, `position`, `matches_played`, `total_minutes`, `total_xg`, `total_xa`, `xg_per_90`, `xa_per_90`, `xg_xa_per_90`, `recent_form_xg`, `recent_form_xa`

### `data/features/served_rows_serie_a.parquet`

The last row each fixture was served, kept 45 days: `check_served_vs_trained` compares it with the training row once the match is played.

- **Size:** 712.1 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `features/build.py`, `scripts/pipeline/health_check.py`
- **Rows:** 24 · **Columns:** 967
- **`match_date`:** 2026-12-05 → 2026-12-19
- **Seasons:** 1 (2026-2027 → 2026-2027)
- **Columns:** the 963 of `data/features/features_serie_a.parquet`, 4 of its own. The table is not repeated; what differs:
- **Only here:** `manager_h2h_confidence`, `built_at`, `known_results`, `built_by`
- **Blank on every row here, filled there (158):** `kickoff_time`, `home_score`, `away_score`, `venue`, `attendance`, `referee`, `home_formation`, `away_formation`, `home_fouls`, `away_fouls`, `home_corners`, `away_corners`, `home_yellow_cards`, `away_yellow_cards`, `home_red_cards`, `away_red_cards`, `home_shots_on_target_total`, `home_shots_on_target_count`, `away_shots_on_target_total`, `away_shots_on_target_count`, `home_shots_on_target`, `away_shots_on_target`, `home_ht_score`, `away_ht_score`, `home_xg`, `away_xg`, `home_possession`, `home_passing_accuracy`, `away_passing_accuracy`, `home_saves`, `away_saves`, `home_crosses`, `away_crosses`, `home_tackles`, `away_tackles`, `home_interceptions`, `away_interceptions`, `home_clearances`, `away_clearances`, `home_offsides`, `away_offsides`, `home_long_balls`, `away_long_balls`, `home_passing_accuracy_count`, `home_passing_accuracy_total`, `away_passing_accuracy_count`, `away_passing_accuracy_total`, `data_source`, `ref_avg_yellows`, `ref_avg_reds`, `ref_avg_fouls`, `ref_matches_officiated`, `ref_strictness_score`, `ref_home_bias`, `ref_home_cards_bias`, `ref_avg_total_goals`, `ref_strictness_trend`, `ref_big_match_cards`, `ref_home_team_cards`, `ref_away_team_cards`, `ref_vs_home_team_bias`, `ref_vs_away_team_bias`, `ref_last_match_reds`, `ref_last_match_cards`, `ref_regression_signal`, `odds_B365CAHH`, `odds_MaxCH`, `odds_PSH`, `odds_PAHH`, `odds_B365D`, `odds_B365CA`, `odds_B365C_lt_2.5`, `odds_AvgD`, `odds_MaxCA`, `odds_B365CH`, `odds_AvgA`, `odds_Max_lt_2.5`, `odds_B365AHA`, `odds_B365H`, `odds_B365_lt_2.5` (+78 more)
- **Filled at least 5 points differently (8):** `home_days_since_european` 38% (there 24%), `manager_h2h_home_winrate` 71% (there 62%), `home_manager` 92% (there 100%), `home_manager_tenure` 92% (there 100%), `home_manager_is_new` 92% (there 100%), `home_manager_changed` 92% (there 100%), `home_manager_days` 92% (there 100%), `away_manager_days` 92% (there 100%)

### `data/features/upcoming_features_serie_a.parquet`

**The fixture rows.** The same pipeline run on the unplayed fixtures of the next ten days: the row each model is fed. A fixture with no row here has no prediction.

- **Size:** 675.6 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `features/build.py`, `scraper/weather.py`, `scripts/pipeline/health_check.py`
- **Rows:** 15 · **Columns:** 965
- **`match_date`:** 2026-12-11 → 2026-12-19
- **Seasons:** 1 (2026-2027 → 2026-2027)
- **Columns:** the 963 of `data/features/features_serie_a.parquet`, 2 of its own. The table is not repeated; what differs:
- **Only here:** `built_at`, `built_by`
- **Blank on every row here, filled there (158):** `kickoff_time`, `home_score`, `away_score`, `venue`, `attendance`, `referee`, `home_formation`, `away_formation`, `home_fouls`, `away_fouls`, `home_corners`, `away_corners`, `home_yellow_cards`, `away_yellow_cards`, `home_red_cards`, `away_red_cards`, `home_shots_on_target_total`, `home_shots_on_target_count`, `away_shots_on_target_total`, `away_shots_on_target_count`, `home_shots_on_target`, `away_shots_on_target`, `home_ht_score`, `away_ht_score`, `home_xg`, `away_xg`, `home_possession`, `away_possession`, `home_passing_accuracy`, `away_passing_accuracy`, `home_saves`, `away_saves`, `home_crosses`, `away_crosses`, `home_tackles`, `away_tackles`, `home_interceptions`, `away_interceptions`, `home_clearances`, `away_clearances`, `home_offsides`, `away_offsides`, `home_long_balls`, `away_long_balls`, `home_passing_accuracy_count`, `home_passing_accuracy_total`, `away_passing_accuracy_count`, `away_passing_accuracy_total`, `data_source`, `ref_avg_yellows`, `ref_avg_reds`, `ref_avg_fouls`, `ref_matches_officiated`, `ref_strictness_score`, `ref_home_bias`, `ref_home_cards_bias`, `ref_avg_total_goals`, `ref_strictness_trend`, `ref_big_match_cards`, `ref_home_team_cards`, `ref_away_team_cards`, `ref_vs_home_team_bias`, `ref_vs_away_team_bias`, `ref_last_match_reds`, `ref_last_match_cards`, `ref_regression_signal`, `odds_AHCh`, `odds_AHh`, `odds_Avg_lt_2.5`, `odds_Avg_gt_2.5`, `odds_AvgA`, `odds_AvgAHA`, `odds_AvgAHH`, `odds_AvgC_lt_2.5`, `odds_AvgC_gt_2.5`, `odds_AvgCA`, `odds_AvgCD`, `odds_AvgCH`, `odds_AvgD`, `odds_AvgH` (+78 more)
- **Filled at least 5 points differently (2):** `away_days_since_european` 33% (there 24%), `home_days_since_european` 47% (there 24%)

## Audit: `data/upcoming/`

### `data/upcoming/betting_candidates.json`

The morning / evening run's candidates (no journal write).

- **Size:** 76 B · **Written:** 2026-12-09 08:04
- **Named in code by:** `scripts/betting/ledger.py`, `scripts/betting/picks.py`, `scripts/pipeline/notify.py`, `scripts/pipeline/run_full_pipeline.py`, `web/app.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T13:04:49.431364+00:00'` |
| `'candidates'` | list[0] | empty |

### `data/upcoming/bookmaker_analysis.json`

Per-match comparison of the books (the sharp books' de-vigged 1X2 beside the recreational books', and their largest gap): display.

- **Size:** 16.2 KB · **Written:** 2026-12-09 08:00
- **Named in code by:** `features/bookmaker_analysis.py`, `scripts/data/odds_tracker.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/ensemble_prediction_engine.py`, `scripts/prediction/generate_epl_supplementary.py`, `scripts/utils/data_validator.py`, `web/advisor.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'analyzed_at'` | str | `'2026-12-09T13:00:03.710449+00:00'` |
| `'matches'` | dict[21] | records with `match`, `bookmakers_total`, `sharp_consensus`, `soft_consensus`, `market_consensus`, `divergence`, `has_sharp_data`, `sharp_count`, `soft_count`, `mid_count`, `unknown_count`, `divergence_detail`, `league` |
| `'summary'` | dict[2] | keys `'total_matches'`, `'with_sharp_data'` |

### `data/upcoming/confirmed_lineups.json`

Team sheets fetched before kickoff, each with `confirmed_at`; a sheet is its match's for 12h (`lineup_fetcher.fresh_sheets`, `official_side`: the club page's official eleven).

- **Size:** 3.6 KB · **Written:** 2026-12-07 14:14
- **Named in code by:** `scraper/espn_lineups.py`, `scraper/footballdata_lineups.py`, `scraper/lineup_fetcher.py`, `scripts/analysis/player_history.py`, `scripts/betting/player_predictions.py`, `scripts/fantacalcio/lineup_check.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/scheduler.py` (+3 more)
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-07T19:14:58.618632+00:00'` |
| `'sources'` | list[1] | ['espn'] |
| `'matches'` | dict[2] | keys `'Venezia vs Sassuolo'`, `'Fiorentina vs Cagliari'` |

### `data/upcoming/current_form.json`

Each club's current form as the prediction run computed it, for the pages.

- **Size:** 28.3 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `scripts/prediction/generate_epl_supplementary.py`, `scripts/utils/data_validator.py`, `web/advisor.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'calculated_at'` | str | `'2026-12-09T19:50:21.293000+00:00'` |
| `'teams'` | dict[20] | records with `team`, `last_n`, `total_points`, `total_matches`, `goals_scored`, `goals_conceded`, `wins`, `draws`, `losses`, `ppg`, `gpg`, `home_points`, `home_matches`, `away_points` (+5 more) |
| `'matchups'` | dict[14] | records with `home_team`, `away_team`, `home_form`, `away_form`, `head_to_head`, `elo_diff`, `factors` |

### `data/upcoming/extended_markets.json`

Display rows for markets no model was scored on (both teams to score and the like), graded against the base rate.

- **Size:** 187.5 KB · **Written:** 2026-12-09 15:06
- **Named in code by:** `scripts/betting/extended_markets.py`, `scripts/pipeline/run_full_pipeline.py`, `web/advisor.py`, `web/app.py`, `web/match_markets.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T20:06:54.490095+00:00'` |
| `'match_count'` | int | `15` |
| `'markets_available'` | list[16] | ['double_chance', 'team_totals', 'first_half', 'exact_score'] |
| `'matches'` | dict[15] | records with `match`, `league`, `home_team`, `away_team`, `home_xg`, `away_xg`, `double_chance`, `team_totals`, `first_half`, `exact_score`, `multi_goal`, `htft`, `win_to_nil`, `goal_both_halves` (+8 more) |

### `data/upcoming/goal_predictions.json`

**The served goal row**: the O/U models' Over 1.5 / 2.5 and the Poisson ladder built on them. The file the betting engine prices.

- **Size:** 8.7 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/models/over_under_model.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/component_ledger.py`, `web/advisor.py`, `web/app.py`, `web/match_markets.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T19:50:29.544168+00:00'` |
| `'model'` | str | `'ou_models_poisson_ladder'` |
| `'predictions'` | list[15] | records with `match`, `date`, `league`, `expected_home_goals`, `expected_away_goals`, `expected_total_goals`, `over_0_5`, `over_1_5`, `over_2_5`, `over_3_5`, `over_4_5`, `total_from_line`, `ou_ml`, `ou_poisson` (+1 more) |

### `data/upcoming/h2h_upcoming.json`

Head-to-head history of each upcoming pair, for the pages.

- **Size:** 2.9 KB · **Written:** 2026-12-09 08:04
- **Named in code by:** `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/h2h_generator.py`, `web/advisor.py`, `web/app.py`, `web/match_page.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T13:04:49.375422+00:00'` |
| `'match_count'` | int | `12` |
| `'h2h'` | dict[12] | records with `total_meetings`, `home_wins`, `away_wins`, `draws`, `home_goals_avg`, `away_goals_avg`, `last_result`, `last_score` |

### `data/upcoming/lineup_chain_status.json`

What each team-sheet source answered at the last fetch (ESPN, football-data.org, API-Football).

- **Size:** 451 B · **Written:** 2026-12-09 08:00
- **Named in code by:** `scraper/lineup_fetcher.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/scheduler.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'checked_at'` | str | `'2026-12-09T13:00:03.706627+00:00'` |
| `'n_matches'` | int | `21` |
| `'confirmed'` | list[0] | empty |
| `'sources'` | dict[3] | records with `n` |
| `'reason'` | str | `'ESPN: XI non ancora pubblicata · football-data.org: nessuna formazio…` |

### `data/upcoming/lineup_predictions.json`

The predicted elevens (see the notes above the audit).

- **Size:** 750.3 KB · **Written:** 2026-12-09 14:57
- **Named in code by:** `scripts/betting/player_predictions.py`, `scripts/pipeline/health_check.py`, `scripts/prediction/generate_epl_supplementary.py`, `scripts/prediction/lineup_predictor.py`, `scripts/utils/data_validator.py`, `web/advisor.py`, `web/app.py`
- **Top level:** a dict of 9 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T19:57:07.260279+00:00'` |
| `'source'` | str | `'match record'` |
| `'gate'` | dict[2] | keys `'1'`, `'2'` |
| `'press_gate'` | dict[8] | keys `'ships'`, `'ships_leads'`, `'measured_by_lead'`, `'out_rule'`, `'out_rule_leads'`, `'eleven_right'`, `'record_model_eleven_right'`, `'club_matches'` |
| `'inputs'` | dict[2] | keys `'cup_sheets'`, `'press_club_matches'` |
| `'match_count'` | int | `15` |
| `'team_count'` | int | `20` |
| `'matches'` | dict[15] | records with `match`, `home_team`, `away_team`, `date`, `home_lineup`, `away_lineup` |
| `'teams'` | dict[20] | records with `team`, `formation`, `predicted_xi`, `bench`, `unavailable`, `changes`, `suspension_risk`, `yellow_cards`, `horizon`, `provisional`, `ties_before`, `press`, `record_through` |

### `data/upcoming/manual_matches.json`

Fixtures typed in by hand; empty in normal running.

- **Size:** 4.7 KB · **Written:** 2026-12-09 08:00
- **Named in code by:** `scripts/data/odds_fetcher.py`, `scripts/pipeline/scheduler.py`, `scripts/prediction/current_form_calculator.py`, `scripts/prediction/predict_unified.py`, `scripts/prediction/weather_integration.py`, `scripts/utils/match_timing.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'matches'` | list[20] | records with `home_team`, `away_team`, `date`, `time`, `commence_time`, `venue`, `matchweek` |
| `'matchweek'` | int | `0` |
| `'season'` | str | `'2025-26'` |
| `'updated_at'` | str | `'2026-12-09T13:00:03.707164+00:00'` |
| `'source'` | str | `'synced_from_odds_api'` |

### `data/upcoming/matches.json`

_No line in `DESCRIPTIONS` says what this file is for._

- **Size:** 5.5 KB · **Written:** 2026-12-09 08:00
- **Named in code by:** `features/european_congestion.py`, `scripts/data/build_espn_record.py`, `scripts/data/fetch_upcoming_matches.py`, `scripts/data/odds_fetcher.py`, `scripts/data/scrape_sofascore.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/notify.py`, `scripts/pipeline/scheduler.py` (+4 more)
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T13:00:02.136371+00:00'` |
| `'matches'` | list[20] | records with `home_team`, `away_team`, `date`, `time`, `commence_time`, `league`, `event_id`, `source` |
| `'count'` | int | `20` |

### `data/upcoming/odds.json`

The 1X2 prices per match in the old flat shape (`odds_full.json` is the file with `source` and `priced_at`).

- **Size:** 1.7 KB · **Written:** 2026-12-07 14:30
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/betting/clv_capture.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/ensemble_prediction_engine.py`
- **Top level:** a map of 21 records (e.g. `'Fiorentina vs Cagliari'`, `'Udinese vs Frosinone'`, `'Cagliari vs Venezia'`)
- **A record's fields:** `home`, `draw`, `away`

### `data/upcoming/odds_bookmakers.json`

Per-book 1X2 prices, the input of the bookmaker comparison.

- **Size:** 80.2 KB · **Written:** 2026-12-07 14:30
- **Named in code by:** `features/bookmaker_analysis.py`, `scripts/data/odds_tracker.py`, `scripts/pipeline/run_full_pipeline.py`, `web/app.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-07T19:30:17.488860+00:00'` |
| `'matches'` | dict[21] | records with `h2h`, `totals_2.5`, `totals_2.75` |

### `data/upcoming/odds_extra_markets.json`

The per-event markets the Odds API sells one match at a time (alternate totals, where the 1.5 line lives; both teams to score, double chance, draw no bet), with `fetched_at` and a per-match `captured` stamp. Written only by a run with a key (`odds_fetcher`); the pick engine's price book and the O/U 1.5 scan read it.

- **Size:** 9.5 KB · **Written:** 2026-12-07 14:30
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/betting/clv_capture.py`, `scripts/betting/picks.py`, `scripts/data/odds_tracker.py`
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-07T19:30:23.678852+00:00'` |
| `'source'` | str | `'the-odds-api.com (per-event endpoint)'` |
| `'markets'` | list[1] | ['alternate_totals'] |
| `'match_count'` | int | `1` |
| `'matches'` | dict[1] | keys `'Fiorentina vs Cagliari'` |
| `'captured'` | dict[1] | keys `'Fiorentina vs Cagliari'` |

### `data/upcoming/odds_full.json`

The prices on file (1X2, totals) with `source` and `priced_at` per row.

- **Size:** 108.0 KB · **Written:** 2026-12-07 14:30
- **Named in code by:** `scraper/footballdata_lineups.py`, `scraper/lineup_fetcher.py`, `scripts/betting/betting_unified.py`, `scripts/betting/clv_capture.py`, `scripts/betting/picks.py`, `scripts/data/live_monitor.py`, `scripts/data/odds_tracker.py`, `scripts/fantacalcio/xi_advisor.py` (+9 more)
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-07T19:30:17.481956+00:00'` |
| `'priced_at'` | str | `'2026-12-07T19:30:17.476774+00:00'` |
| `'source'` | str | `'the-odds-api.com'` |
| `'league'` | str | `'serie_a'` |
| `'markets'` | list[3] | ['h2h', 'totals', 'spreads'] |
| `'matches'` | dict[21] | records with `home_team`, `away_team`, `commence_time`, `h2h`, `totals`, `spreads`, `match_window`, `source`, `priced_at` |

### `data/upcoming/odds_movement.json`

Each 1X2 price at its first capture and now (`scripts/data/odds_tracker.py`): prices, no label.

- **Size:** 7.6 KB · **Written:** 2026-12-09 08:00
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/data/odds_tracker.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/utils/data_validator.py`, `web/advisor.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'analyzed_at'` | str | `'2026-12-09T08:00:03.764066-05:00'` |
| `'matches'` | dict[20] | records with `match`, `current_home`, `current_draw`, `current_away`, `opening_home`, `opening_draw`, `opening_away`, `home_movement`, `draw_movement`, `away_movement`, `snapshots_count`, `hours_tracked` |
| `'summary'` | dict[1] | keys `'total_matches'` |

### `data/upcoming/odds_totals.json`

The totals lines per match in the old flat shape.

- **Size:** 39.7 KB · **Written:** 2026-12-07 14:30
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/pipeline/run_full_pipeline.py`
- **Top level:** a map of 21 records (e.g. `'Fiorentina vs Cagliari'`, `'Udinese vs Frosinone'`, `'Cagliari vs Venezia'`)
- **A record's fields:** `home_team`, `away_team`, `totals`

### `data/upcoming/picks.json`

The pick engine's line per match (VALUE copied from the slip, LEAN, NO EDGE).

- **Size:** 24.2 KB · **Written:** 2026-12-07 14:15
- **Named in code by:** `scripts/betting/picks.py`, `scripts/pipeline/notify.py`, `scripts/pipeline/telegram_bot.py`, `web/advisor.py`, `web/app.py`, `web/match_page.py`, `web/templates/match_night.html`
- **Top level:** a dict of 7 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-07T19:15:04.690789+00:00'` |
| `'league'` | str | `'serie_a'` |
| `'band'` | list[2] | [3.0, 7.0] |
| `'overconfidence_cap'` | float | `12.0` |
| `'counts'` | dict[3] | keys `'VALUE'`, `'LEAN'`, `'NO_EDGE'` |
| `'n_journaled'` | int | `1` |
| `'picks'` | list[11] | records with `match`, `n_rows`, `n_priced`, `n_positive`, `n_overconfident`, `n_longshot_edges`, `alternatives`, `exotic`, `n_exotic_positive`, `label`, `pick`, `reason`, `lineup_state`, `date` (+7 more) |

### `data/upcoming/predictions.json`

**The served 1X2 and xG**, one row per fixture; the engine is its one writer. Header: what stands behind each 1X2, fixtures with no row.

- **Size:** 66.5 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `config/leagues.py`, `scripts/analysis/feedback_analyzer.py`, `scripts/betting/betting_unified.py`, `scripts/betting/extended_markets.py`, `scripts/betting/picks.py`, `scripts/betting/player_predictions.py`, `scripts/fantacalcio/xi_advisor.py`, `scripts/models/__init__.py` (+19 more)
- **Top level:** a dict of 9 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T19:50:29.504102+00:00'` |
| `'league'` | str | `'serie_a'` |
| `'model_version'` | str | `'v5.0-gated-model'` |
| `'one_x_two_sources'` | dict[1] | keys `'model'` |
| `'methods_available'` | list[4] | ['xg', 'ml', 'player_xg', 'market'] |
| `'weights'` | dict[3] | keys `'ml'`, `'xg'`, `'player_xg'` |
| `'no_row'` | list[0] | empty |
| `'predictions'` | list[15] | records with `match`, `home_team`, `away_team`, `predicted_outcome`, `probabilities`, `betting_probabilities`, `confidence`, `methods_used`, `weights_applied`, `one_x_two_source`, `lineup_source`, `ml_reasons`, `ml_drift`, `component_predictions` (+19 more) |
| `'summary'` | dict[3] | keys `'total_matches'`, `'high_confidence'`, `'medium_confidence'` |

### `data/upcoming/predictions_archive.json`

The forecast each match was served with at kickoff: what the grader reads.

- **Size:** 45.1 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `scripts/analysis/feedback_analyzer.py`, `scripts/betting/inplay.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/run_full_pipeline.py`, `web/app.py`
- **Top level:** a map of 24 records (e.g. `'Inter vs Torino_2026-12-13'`, `'Juventus vs Monza_2026-12-14'`, `'Milan vs Parma_2026-12-06'`)
- **A record's fields:** `match`, `home_team`, `away_team`, `commence_time`, `predicted_outcome`, `confidence_level`, `confidence`, `home_xg`, `away_xg`, `probabilities`, `betting_probabilities`, `one_x_two_source`, `component_predictions`, `methods_used`, `weights_applied`, `home_factors`, `away_factors`, `neutral_factors`, `n_factors`, `lineup_source`, `date`, `made_at`, `archived_at`, `first_archived_at`

### `data/upcoming/results.json`

The latest results fetch (settlement reads it).

- **Size:** 2.1 KB · **Written:** 2026-12-09 15:10
- **Named in code by:** `ml/ensemble.py`, `scripts/analysis/feedback_analyzer.py`, `scripts/data/matchday_updater.py`, `scripts/data/results_fetcher.py`, `scripts/models/validate_league_deployment.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/pipeline/scheduler.py` (+2 more)
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T20:10:58.172044+00:00'` |
| `'results'` | dict[6] | records with `match`, `home_team`, `away_team`, `home_score`, `away_score`, `result`, `total_goals`, `btts`, `commence_time`, `day`, `completed` |

### `data/upcoming/standings.json`

The league table computed from the match record.

- **Size:** 11.1 KB · **Written:** 2026-12-09 15:11
- **Named in code by:** `scripts/data/matchday_updater.py`, `scripts/fantacalcio/tracker.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/standings_generator.py`, `scripts/utils/data_validator.py`, `web/advisor.py`, `web/app.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T20:11:02.777768+00:00'` |
| `'season'` | str | `'2026-2027'` |
| `'team_count'` | int | `20` |
| `'standings'` | dict[20] | records with `position`, `team`, `played`, `wins`, `draws`, `losses`, `gf`, `ga`, `gd`, `points`, `form_last5`, `home`, `away` |

### `data/upcoming/unified_bet_slip.json`

The engine's slip at the last T-30 run: selected bets, near misses, what was filtered and why.

- **Size:** 4.3 KB · **Written:** 2026-12-07 14:15
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/betting/picks.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/notify.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/pipeline/scheduler.py`, `scripts/prediction/ensemble_prediction_engine.py`, `scripts/prediction/predict_league.py` (+2 more)
- **Top level:** a dict of 8 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-07T19:15:04.680720+00:00'` |
| `'bankroll'` | float | `1019.19` |
| `'summary'` | dict[6] | keys `'total_bets'`, `'total_stake'`, `'expected_profit'`, `'expected_roi_pct'`, `'exposure_pct'`, `'matches_covered'` |
| `'selected_bets'` | list[0] | empty |
| `'paper_bets'` | list[0] | empty |
| `'all_value_bets_found'` | int | `0` |
| `'rejected_bets'` | list[0] | empty |
| `'near_misses'` | list[10] | records with `match`, `date`, `market`, `selection`, `model_prob`, `sharp_prob`, `effective_model_prob`, `edge_pct`, `min_edge`, `max_edge`, `gap_pp`, `best_odds`, `pinnacle_odds`, `reason` |

### `data/upcoming/weather.json`

The forecast per fixture as the prediction run fetched it.

- **Size:** 3.2 KB · **Written:** 2026-12-09 14:50
- **Named in code by:** `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/generate_epl_supplementary.py`, `scripts/prediction/weather_integration.py`, `scripts/utils/data_validator.py`, `web/advisor.py`, `web/app.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T19:50:28.076100+00:00'` |
| `'matches'` | dict[9] | records with `temperature`, `precipitation`, `wind_speed`, `weather_code`, `city`, `source`, `conditions`, `labels` |

## Audit: `data/predictions/`

### `data/predictions/component_ledger.json`

Every leg's own number per match, graded: the record a leg must earn a share on.

- **Size:** 36.9 KB · **Written:** 2026-12-09 15:12
- **Named in code by:** `scripts/prediction/component_ledger.py`, `web/match_page.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'matches'` | dict[24] | records with `date`, `home`, `away`, `kickoff_ts`, `snapshot_at`, `frozen_at`, `components`, `weights_applied`, `ensemble`, `ml_reasons`, `ml_drift`, `settled_at`, `outcome`, `grades` (+3 more) |
| `'alarm_state'` | dict[0] | keys  |
| `'updated_at'` | str | `'2026-12-09T20:12:08.293689+00:00'` |

## Audit: `data/betting/`

### `data/betting/bankroll.json`

Snapshot of the balance, rebuilt from the journal (`ledger.rebuild_caches`).

- **Size:** 244 B · **Written:** 2026-12-09 15:10
- **Named in code by:** `scripts/betting/auto_settle.py`, `scripts/betting/bankroll_loader.py`, `scripts/betting/bet_journal.py`, `scripts/betting/ledger.py`, `scripts/data/results_fetcher.py`, `scripts/pipeline/monitor.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/pipeline/scheduler.py`
- **Top level:** a dict of 8 keys

| Key | Holds | Detail |
|---|---|---|
| `'initial_balance'` | float | `1000.0` |
| `'current_balance'` | float | `1019.19` |
| `'available_balance'` | float | `1019.19` |
| `'peak_balance'` | float | `1253.62` |
| `'lowest_balance'` | float | `946.08` |
| `'pending_bets'` | int | `0` |
| `'pending_stakes'` | int | `0` |
| `'updated_at'` | str | `'2026-12-09T20:10:58.175381+00:00'` |

### `data/betting/bet_journal.json`

**The one record of a real bet**: price, stake, status, profit, closing price. Everything else about bets is derived from it.

- **Size:** 184.2 KB · **Written:** 2026-12-05 22:57
- **Named in code by:** `config/bankroll.yaml`, `scripts/betting/bankroll_loader.py`, `scripts/betting/bet_journal.py`, `scripts/betting/ledger.py`, `scripts/betting/live_bet_context.py`, `scripts/data/results_fetcher.py`, `scripts/diagnostics/print_model_status.py`, `scripts/pipeline/health_check.py` (+3 more)
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'metadata'` | dict[6] | keys `'created_at'`, `'version'`, `'updated_at'`, `'total_bets'`, `'initial_bankroll'`, `'initial_bankroll_set_at'` |
| `'bets'` | dict[203] | records with `bet_id`, `match`, `date`, `market`, `selection`, `model_prob`, `sharp_implied_prob`, `edge_pct`, `odds`, `bookmaker`, `avg_odds`, `pinnacle_odds`, `stake`, `confidence` (+10 more) |

### `data/betting/drift_alerts.json`

Calibration-drift alerts `auto_settle` writes and the health check reads.

- **Size:** 287 B · **Written:** 2026-12-09 15:10
- **Named in code by:** `scripts/betting/auto_settle.py`, `scripts/pipeline/health_check.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'checked_at'` | str | `'2026-12-09T20:10:58.192016+00:00'` |
| `'alerts'` | list[1] | records with `level`, `metric`, `message` |
| `'has_critical'` | bool | `False` |
| `'has_warning'` | bool | `False` |

### `data/betting/history.json`

Snapshot of the settled bets, rebuilt from the journal. No reader opens it; kept as a courtesy copy.

- **Size:** 97.8 KB · **Written:** 2026-12-09 15:10
- **Named in code by:** `ml/feature_selection.py`, `scripts/betting/auto_settle.py`, `scripts/betting/bet_journal.py`, `scripts/betting/betting_unified.py`, `scripts/betting/ledger.py`, `scripts/data/results_fetcher.py`, `scripts/pipeline/monitor.py`, `scripts/pipeline/notify.py` (+5 more)
- **Top level:** a list of 191
- **A record's fields:** `id`, `match`, `date`, `market`, `selection`, `odds`, `stake`, `status`, `profit`, `result`, `settled_at`, `match_kickoff_at`, `confidence`, `value_pct`, `league`, `closing_odds`, `clv_pct`, `closing_source`

### `data/betting/inplay_journal.json`

The in-play paper engine's picks.

- **Size:** 4.9 KB · **Written:** 2026-09-13 13:56
- **Named in code by:** `scripts/betting/inplay.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'metadata'` | dict[4] | keys `'created_at'`, `'version'`, `'updated_at'`, `'total_bets'` |
| `'bets'` | dict[3] | records with `bet_id`, `match`, `date`, `league`, `market`, `selection`, `model_prob`, `sharp_implied_prob`, `edge_pct`, `odds`, `bookmaker`, `avg_odds`, `pinnacle_odds`, `entry_sharp_odds` (+20 more) |

### `data/betting/market_promotion.json`

The promotion gate's state: per market, paper or real and at what stake, with the reason.

- **Size:** 12.9 KB · **Written:** 2026-12-07 16:48
- **Named in code by:** `scripts/betting/market_promotion.py`, `scripts/diagnostics/print_model_status.py`, `web/app.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'markets'` | dict[12] | records with `status`, `since`, `record_from`, `paper`, `real`, `distance`, `paper_indicative` |
| `'updated_at'` | str | `'2026-12-07T21:48:54.799073+00:00'` |
| `'bar'` | dict[5] | keys `'min_settled'`, `'min_roi_pct'`, `'min_z'`, `'min_clv_pct'`, `'min_clv_n'` |
| `'demotion_bar'` | dict[3] | keys `'min_real_bets'`, `'max_roi_pct'`, `'max_z'` |
| `'incumbents'` | dict[2] | keys `'ou_over_1_5'`, `'ou_over_2_5'` |

### `data/betting/paper_journal.json`

The engine's paper bets (a market on paper, a price nobody can take, real stakes off).

- **Size:** 1.2 KB · **Written:** 2026-09-04 14:26
- **Named in code by:** `scripts/betting/bet_journal.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'metadata'` | dict[4] | keys `'created_at'`, `'version'`, `'updated_at'`, `'total_bets'` |
| `'bets'` | dict[1] | keys `'2026-09-12_Sunderland_vs_Ars…` |

### `data/betting/picks_journal.json`

The pick engine's paper record, per market: what the promotion gate scores.

- **Size:** 193.4 KB · **Written:** 2026-12-07 16:48
- **Named in code by:** `scripts/betting/picks.py`, `scripts/pipeline/health_check.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'metadata'` | dict[4] | keys `'created_at'`, `'version'`, `'updated_at'`, `'total_bets'` |
| `'bets'` | dict[141] | records with `bet_id`, `match`, `date`, `league`, `market`, `selection`, `model_prob`, `sharp_implied_prob`, `edge_pct`, `odds`, `bookmaker`, `avg_odds`, `pinnacle_odds`, `stake` (+16 more) |

### `data/betting/risk_state.json`

The risk gates' last verdict (drawdown, losing run, floor, stopped families).

- **Size:** 2.0 KB · **Written:** 2026-12-09 08:04
- **Named in code by:** `scripts/betting/betting_unified.py`, `scripts/betting/risk_controls.py`, `web/advisor.py`, `web/app.py`, `web/match_page.py`, `web/money_page.py`
- **Top level:** a dict of 8 keys

| Key | Holds | Detail |
|---|---|---|
| `'allow_betting'` | bool | `True` |
| `'reduce_stakes'` | bool | `True` |
| `'stake_multiplier'` | float | `0.5` |
| `'stress_multiplier'` | float | `0.5` |
| `'reason'` | str | `'Drawdown 18.7% approaching limit 25.0%. Stakes reduced by 50%.'` |
| `'checks'` | dict[4] | records with `current_pnl`, `peak_pnl`, `max_drawdown`, `max_drawdown_pct`, `current_drawdown_pct`, `status`, `message` |
| `'timestamp'` | str | `'2026-12-09T13:04:49.425507+00:00'` |
| `'n_settled'` | int | `191` |

## Audit: `data/models/`

### `data/models/deployment_state.json`

Which leagues may bet (`_league_betting_enabled`); Serie A is always on.

- **Size:** 3.3 KB · **Written:** 2026-12-08 04:03
- **Named in code by:** `scripts/betting/bet_journal.py`, `scripts/betting/betting_unified.py`, `scripts/models/retrain_no_odds_catboost.py`, `scripts/models/validate_league_deployment.py`, `scripts/pipeline/health_check.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'active_ml_model'` | dict[5] | keys `'name'`, `'path'`, `'metadata_path'`, `'n_features'`, `'last_trained'` |
| `'metrics'` | dict[5] | keys `'accuracy'`, `'log_loss'`, `'brier'`, `'rps'`, `'ece'` |
| `'history'` | list[11] | records with `timestamp`, `action`, `model`, `n_features`, `metrics` |

### `data/models/retrain_history.jsonl`

One line per trainer per retrain, with its verdict.

- **Size:** 14.2 KB · **Written:** 2026-12-08 04:11
- **Named in code by:** `scripts/pipeline/weekly_retrain.py`
- **Lines:** 27
- **The last line's fields:** `mode`, `timestamp`, `dry_run`, `promoted`, `completed`, `served_replay`, `archive_path`, `served`, `predictions_refreshed_for`, `goal_timing_gate`, `training_time_seconds`, `comparison`

### `data/models/retrain_state.json`

Which matchweek was last retrained.

- **Size:** 238 B · **Written:** 2026-12-08 04:11
- **Named in code by:** `scripts/pipeline/weekly_retrain.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'last_retrained_matchweek'` | int | `14` |
| `'last_retrained_season'` | str | `'2026-2027'` |
| `'last_retrained_at'` | str | `'2026-12-08T09:11:43.273224+00:00'` |
| `'last_mode'` | str | `'matchweek'` |
| `'last_verdict'` | str | `'1X2 released; xG released; O/U 1.5 held, 2.5 promoted'` |

### `data/models/comparative/backtest.json`

The who-makes-more rows' gate.

- **Size:** 1.9 KB · **Written:** 2026-12-07 05:04
- **Named in code by:** `scripts/prediction/comparative_markets.py`, `scripts/prediction/count_totals.py`, `web/advisor.py`, `web/app.py` (5 other files have this name: of the 11 modules that name it, those that also name `comparative`)
- **Top level:** a dict of 7 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-07T10:04:35+00:00'` |
| `'first_test_season'` | str | `'2021-2022'` |
| `'model_share'` | float | `0.3` |
| `'window'` | int | `10` |
| `'gate_rule'` | dict[3] | keys `'min_skill'`, `'min_z'`, `'min_matches'` |
| `'stats'` | dict[4] | records with `n`, `logloss`, `logloss_base_rate`, `skill`, `z`, `said_home_more`, `home_made_more`, `raw_skellam` |
| `'gate'` | dict[4] | records with `passed`, `skill`, `z`, `n`, `reason` |

### `data/models/count_totals/backtest.json`

The corners and yellow-cards lines' gate (count_totals.validate, the weekly job's step 9).

- **Size:** 5.3 KB · **Written:** 2026-12-09 15:06
- **Named in code by:** `scripts/pipeline/health_check.py`, `scripts/prediction/count_totals.py`, `web/match_markets.py` (5 other files have this name: of the 11 modules that name it, those that also name `count_totals`)
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T20:06:32+00:00'` |
| `'first_test_season'` | str | `'2021-2022'` |
| `'model_share'` | float | `0.3` |
| `'gate_rule'` | dict[3] | keys `'min_skill'`, `'min_z'`, `'min_matches'` |
| `'lines'` | dict[12] | records with `n`, `over_rate`, `said_over`, `logloss`, `logloss_base_rate`, `skill`, `z`, `raw_model` |
| `'gate'` | dict[12] | records with `passed`, `skill`, `z`, `n`, `reason` |

### `data/models/goal_process/backtest.json`

The goal-timing simulator's gate, of the models it names.

- **Size:** 9.2 KB · **Written:** 2026-12-08 04:11
- **Named in code by:** `scripts/betting/inplay.py`, `scripts/data/live_engine.py`, `scripts/models/goal_process.py`, `scripts/pipeline/health_check.py`, `web/app.py`, `web/match_markets.py` (5 other files have this name: of the 11 modules that name it, those that also name `goal_process`)
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-08T09:11:43.268361+00:00'` |
| `'row'` | str | `'the goal row rebuilt from the out-of-fold numbers of the models in u…` |
| `'inputs'` | dict[3] | keys `'xg'`, `'ou'`, `'ou_blend'` |
| `'unmeasured'` | null | `None` |
| `'test_seasons'` | list[4] | ['2022-2023', '2023-2024', '2024-2025', '2025-2026'] |
| `'n_matches'` | int | `1520` |
| `'n_sims'` | int | `3000` |
| `'gate'` | dict[40] | records with `n`, `n_events`, `base_rate`, `brier`, `brier_base`, `skill`, `z`, `passed` |
| `'skill_gate'` | float | `0.02` |
| `'z_gate'` | float | `2.5` |
| `'n_gate'` | int | `200` |

### `data/models/goal_process/profile.json`

The league's goal hazard by minute and score state, and the red-card multipliers.

- **Size:** 3.3 KB · **Written:** 2026-12-07 17:06
- **Named in code by:** `scripts/models/goal_process.py`
- **Top level:** a dict of 7 keys

| Key | Holds | Detail |
|---|---|---|
| `'hazard'` | list[92] | [0.005135904860639425, 0.00594621003586792, 0.006816096473980861, 0.0… |
| `'state_mult'` | dict[2] | keys `'home'`, `'away'` |
| `'total'` | dict[3] | keys `'mu'`, `'beta'`, `'xt_mean'` |
| `'fitted_on'` | null | `None` |
| `'n_matches'` | int | `6216` |
| `'red_mult'` | dict[6] | keys `'short'`, `'opp'`, `'n_matches'`, `'goals_after'`, `'measured_on'`, `'league'` |
| `'stoppage'` | dict[4] | keys `'measured_on'`, `'seasons'`, `'1h'`, `'2h'` |

### `data/models/goal_process/rare_events.json`

Base rates of rare events (own goal, red card, penalty, VAR) and the measured-dead conditioning.

- **Size:** 2.8 KB · **Written:** 2026-12-07 05:04
- **Named in code by:** `scripts/models/goal_process.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-07T10:04:37.712260+00:00'` |
| `'league'` | str | `'serie_a'` |
| `'seasons'` | list[4] | ['2023-2024', '2024-2025', '2025-2026', '2026-2027'] |
| `'rates'` | dict[7] | records with `rate`, `n_matches`, `n_events` |
| `'conditioning'` | dict[8] | records with `ref`, `teams`, `both` |

### `data/models/inplay/backtest.json`

The in-play paper engine's verdict against the in-play market.

- **Size:** 4.6 KB · **Written:** 2026-12-09 15:10
- **Named in code by:** `scripts/betting/inplay.py`, `scripts/data/live_engine.py`, `web/app.py` (5 other files have this name: of the 11 modules that name it, those that also name `inplay`)
- **Top level:** a dict of 22 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T20:10:58.184092+00:00'` |
| `'files'` | int | `3` |
| `'matches'` | int | `0` |
| `'matches_without_baseline'` | int | `0` |
| `'matches_other_league_skipped'` | int | `0` |
| `'league'` | str | `'serie_a'` |
| `'priced_snapshots'` | int | `0` |
| `'baseline_fallback'` | dict[4] | keys `'window_min'`, `'tolerance'`, `'n_matches'`, `'drift_by_minute'` |
| `'skill_vs_inplay_market_1x2'` | null | `None` |
| `'skill_ci95_by_match_bootstrap'` | null | `None` |
| `'skill_pickable_window_le85'` | null | `None` |
| `'shrink'` | dict[5] | keys `'w_latest'`, `'trail'`, `'skill_blend_vs_market_walk_f…`, `'skill_raw_vs_market_same_row…`, `'rows_scored_with_a_weight'` |
| `'brier'` | dict[2] | keys `'fair'`, `'market'` |
| `'skill_by_minute'` | dict[0] | keys  |
| `'snapshots_by_minute'` | dict[0] | keys  |
| `'picks'` | dict[2] | keys `'state_change'`, `'any_snapshot'` |
| `'picks_over_cap'` | dict[2] | keys `'state_change'`, `'any_snapshot'` |
| `'rule'` | dict[7] | keys `'edge_floor'`, `'minute_cutoff'`, `'baseline'`, `'red_cards_modelled'`, `'red_mult'`, `'pick_markets'`, `'totals_feed'` |
| `'gate'` | dict[5] | keys `'skill_min'`, `'n_min'`, `'skill_leg'`, `'record_leg'`, `'passes'` |
| `'passes_gate'` | bool | `False` |
| `'sample_picks'` | dict[2] | keys `'state_change'`, `'any_snapshot'` |
| `'model_variant'` | dict[20] | keys `'generated_at'`, `'files'`, `'matches'`, `'matches_without_baseline'`, `'matches_other_league_skipped'`, `'league'`, `'priced_snapshots'`, `'baseline_fallback'` … |

### `data/models/lineup/backtest.json`

The line-up predictor's gate: the record model per horizon, `press` (the model that reads the press, by distance from the kickoff, and the out rule), `desks` (two other desks' own elevens against the sheets: numbers to watch), `inputs.press_played_readings` (what `gate_behind_the_press` holds the press table to).

- **Size:** 15.9 KB · **Written:** 2026-12-09 08:04
- **Named in code by:** `scripts/betting/player_predictions.py`, `scripts/pipeline/health_check.py`, `scripts/prediction/lineup_predictor.py`, `web/advisor.py`, `web/app.py`, `web/match_markets.py` (5 other files have this name: of the 11 modules that name it, those that also name `lineup`)
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T13:00:45.734946+00:00'` |
| `'train_from'` | str | `'2017-2018'` |
| `'window'` | int | `10` |
| `'decay'` | float | `0.75` |
| `'inputs'` | dict[3] | keys `'cup_sheets'`, `'press_club_matches'`, `'press_played_readings'` |
| `'horizons'` | dict[2] | keys `'1'`, `'2'` |
| `'gate'` | dict[2] | keys `'1'`, `'2'` |
| `'press'` | dict[20] | keys `'ships'`, `'source'`, `'club_matches_with_a_capture'`, `'own_eleven_right'`, `'started_by_role'`, `'out_rule'`, `'club_matches'`, `'test_seasons'` … |
| `'desks'` | dict[2] | keys `'fantacalcio'`, `'sosfanta'` |
| `'bans'` | dict[4] | keys `'red_card'`, `'into_next_season'`, `'yellow_count'`, `'ban_counts'` |
| `'formation'` | dict[3] | keys `'n'`, `'hit_rate'`, `'press'` |

### `data/models/player_floors/backtest.json`

The player-prop engine's gate per market and role.

- **Size:** 9.6 KB · **Written:** 2026-12-07 05:00
- **Named in code by:** `scripts/betting/player_predictions.py`, `web/advisor.py`, `web/app.py`, `web/match_markets.py` (5 other files have this name: of the 11 modules that name it, those that also name `player_floors`)
- **Top level:** a dict of 7 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-07T10:00:23.132799+00:00'` |
| `'league'` | str | `'serie_a'` |
| `'test_seasons'` | list[4] | ['2023-2024', '2024-2025', '2025-2026', '2026-2027'] |
| `'rows'` | str | `"appearances priced from the player's own rate, at the minutes of the…` |
| `'gate_rule'` | dict[2] | keys `'skill_vs_position'`, `'min_of_both_outcomes'` |
| `'markets'` | dict[2] | keys `'starter'`, `'sub'` |
| `'gate'` | dict[2] | keys `'starter'`, `'sub'` |

### `data/models/player_floors/halves_backtest.json`

The per-half player markets' gate.

- **Size:** 2.0 KB · **Written:** 2026-12-07 05:00
- **Named in code by:** `scripts/betting/player_predictions.py`, `web/match_markets.py`
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-07T10:00:23.773212+00:00'` |
| `'league'` | str | `'serie_a'` |
| `'test_seasons'` | list[4] | ['2023-2024', '2024-2025', '2025-2026', '2026-2027'] |
| `'half_shares'` | dict[2] | keys `'shots_on_target'`, `'total_shots'` |
| `'per_half'` | dict[8] | records with `n`, `n_events`, `base_rate`, `brier`, `brier_position`, `skill`, `passed` |
| `'gate'` | dict[3] | records with `passed`, `skill` |

### `data/models/shot_xg/model.json`

Our shot xG model.

- **Size:** 19.7 KB · **Written:** 2026-12-04 21:33
- **Named in code by:** `scripts/models/shot_xg.py`
- **Top level:** a dict of 7 keys

| Key | Holds | Detail |
|---|---|---|
| `'seasons'` | list[14] | ['2012-2013', '2013-2014', '2014-2015', '2015-2016'] |
| `'features'` | list[14] | ['dist_m', 'log_dist', 'goal_angle', 'header'] |
| `'folds'` | dict[14] | records with `mean`, `std`, `coef`, `intercept` |
| `'all'` | dict[4] | keys `'mean'`, `'std'`, `'coef'`, `'intercept'` |
| `'penalty_rate'` | dict[15] | keys `'2012-2013'`, `'2013-2014'`, `'2014-2015'`, `'2015-2016'`, `'2016-2017'`, `'2017-2018'`, `'2018-2019'`, `'2019-2020'` … |
| `'zones'` | dict[17] | keys `'*'`, `'a difficult angle and long r…`, `'a difficult angle and long r…`, `'a difficult angle on the lef…`, `'a difficult angle on the rig…`, `'long range on the left'`, `'long range on the right'`, `'more than 35 yards'` … |
| `'metrics'` | dict[9] | keys `'validation'`, `'shots'`, `'goals'`, `'penalties'`, `'log_loss'`, `'base_rate_log_loss'`, `'skill'`, `'xg_total'` … |

### `data/models/universal/catboost_no_odds_metadata.json`

The served 1X2 model's record: features, walk-forward, release gate, the class bias it is served through.

- **Size:** 6.0 KB · **Written:** 2026-12-08 04:03
- **Named in code by:** `ml/ensemble.py`, `scripts/diagnostics/print_model_status.py`, `scripts/models/retrain_no_odds_catboost.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/ensemble_prediction_engine.py`, `web/match_markets.py`
- **Top level:** a dict of 16 keys

| Key | Holds | Detail |
|---|---|---|
| `'model_type'` | str | `'catboost'` |
| `'variant'` | str | `'universal/no_odds'` |
| `'n_features'` | int | `33` |
| `'feature_names'` | list[33] | ['elo_diff', 'matchup_competitiveness', 'home_venue_roll_3_points', '… |
| `'saved_at'` | str | `'2026-12-08T09:03:17.381600+00:00'` |
| `'version'` | str | `'20261208T090317'` |
| `'training_method'` | str | `'walk_forward_last_fold'` |
| `'trained_through'` | str | `'2025-2026'` |
| `'release_gate'` | dict[11] | keys `'mode'`, `'reason'`, `'n_folds'`, `'n_matches'`, `'candidate_log_loss'`, `'naive_log_loss'`, `'skill_vs_naive'`, `'vs_naive_z'` … |
| `'market_benchmark'` | dict[7] | keys `'n'`, `'price'`, `'model_log_loss'`, `'market_log_loss'`, `'model_vs_market'`, `'model_vs_market_z'`, `'verdict'` |
| `'calibration'` | dict[7] | keys `'method'`, `'bias'`, `'ships'`, `'bar_z'`, `'walk_forward'`, `'n_fit'`, `'reason'` |
| `'feature_selection'` | dict[3] | keys `'method'`, `'source'`, `'note'` |
| `'phase5_config'` | dict[7] | keys `'walkforward_final'`, `'include_new_features'`, `'n_seeds'`, `'seeds_tried'`, `'selected_seed'`, `'fit_calibrator'`, `'variant_suffix'` |
| `'metrics'` | dict[32] | keys `'accuracy'`, `'log_loss'`, `'brier_score'`, `'rps'`, `'ece'`, `'kelly_roi'`, `'macro_f1'`, `'n_samples'` … |
| `'cv_summary'` | dict[7] | keys `'all_folds_accuracy'`, `'all_folds_logloss'`, `'last3_accuracy'`, `'last3_logloss'`, `'last3_brier'`, `'last3_draw_f1'`, `'folds'` |
| `'feature_importance'` | dict[33] | keys `'elo_diff'`, `'matchup_competitiveness'`, `'home_venue_roll_3_points'`, `'away_es_long_share_15'`, `'away_es_xg_15'`, `'h2h_goals_vs_avg'`, `'es_mix_xg_diff_5'`, `'home_gd_per_match'` … |

### `data/models/universal/feature_quantiles.json`

Quantiles of the served rows' inputs, rewritten by every prediction run (not a model file: a release is not read from it).

- **Size:** 1.9 KB · **Written:** 2026-12-08 04:06
- **Named in code by:** `scripts/prediction/ensemble_prediction_engine.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'source_mtime'` | float | `1796720491.0345504` |
| `'built_at'` | str | `'2026-12-08T09:06:34.124070+00:00'` |
| `'n_features'` | int | `33` |
| `'quantiles'` | dict[33] | keys `'elo_diff'`, `'matchup_competitiveness'`, `'home_venue_roll_3_points'`, `'away_es_long_share_15'`, `'away_es_xg_15'`, `'h2h_goals_vs_avg'`, `'es_mix_xg_diff_5'`, `'home_gd_per_match'` … |

### `data/models/universal/xg_metadata.json`

The xG regressors' record: features, walk-forward, gate, the goal shift measured.

- **Size:** 6.7 KB · **Written:** 2026-12-08 04:05
- **Named in code by:** `scripts/models/goal_process.py`, `scripts/models/train_xg.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/ensemble_prediction_engine.py`
- **Top level:** a dict of 10 keys

| Key | Holds | Detail |
|---|---|---|
| `'model'` | str | `'xg_regressors'` |
| `'trained_at'` | str | `'2026-12-08T09:05:26.040467+00:00'` |
| `'trained_through'` | str | `'2026-12-07'` |
| `'n_matches'` | int | `8120` |
| `'feature_names'` | list[120] | ['squad_value_diff', 'squad_value_ratio', 'elo_form_blend_diff', 'hom… |
| `'n_features'` | int | `120` |
| `'config'` | dict[14] | keys `'top_k_features'`, `'corr_threshold'`, `'nan_threshold'`, `'n_cv_splits'`, `'min_train_seasons'`, `'train_val_ratio'`, `'final_train_ratio'`, `'iterations'` … |
| `'walk_forward'` | dict[10] | keys `'n'`, `'deviance'`, `'naive_deviance'`, `'skill'`, `'vs_naive'`, `'vs_naive_z'`, `'folds'`, `'mean_error_home'` … |
| `'gate'` | dict[7] | keys `'min_skill'`, `'min_z'`, `'baseline'`, `'vs_incumbent'`, `'final_fit'`, `'passed'`, `'rejections'` |
| `'calibration'` | dict[7] | keys `'method'`, `'shift'`, `'ships'`, `'bar_z'`, `'n_fit'`, `'walk_forward'`, `'reason'` |

### `data/models/universal/xg_oof.parquet`

The xG regressors' out-of-fold predictions, stamped with the release they belong to.

- **Size:** 63.4 KB · **Written:** 2026-12-08 04:05
- **Named in code by:** `scripts/models/goal_process.py`, `scripts/models/train_xg.py`
- **Rows:** 1,660 · **Columns:** 14
- **`match_date`:** 2022-08-13 → 2026-12-07
- **Seasons:** 5 (2022-2023 → 2026-2027)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 1,660 | '2022-08-13_Lecce_Inter' | — | — |
| 2 | `season` | object | 100.0% | 5 | '2022-2023' | — | — |
| 3 | `match_date` | datetime64[ns] | 100.0% | 574 | — | 2022-08-13 | 2026-12-07 |
| 4 | `n_train` | int64 | 100.0% | 5 | median 7220 | 6460 | 7980 |
| 5 | `n_test` | int64 | 100.0% | 2 | median 380 | 140 | 380 |
| 6 | `pred_home` | float64 | 100.0% | 1,660 | median 1.454 | 0.6722 | 2.924 |
| 7 | `naive_home` | float64 | 100.0% | 5 | median 1.509 | 1.49 | 1.519 |
| 8 | `home_goals` | float64 | 100.0% | 9 | median 1 | 0 | 8 |
| 9 | `trees_home` | int64 | 100.0% | 5 | median 359 | 94 | 592 |
| 10 | `pred_away` | float64 | 100.0% | 1,660 | median 1.121 | 0.5439 | 2.393 |
| 11 | `naive_away` | float64 | 100.0% | 5 | median 1.18 | 1.179 | 1.181 |
| 12 | `away_goals` | float64 | 100.0% | 7 | median 1 | 0 | 6 |
| 13 | `trees_away` | int64 | 100.0% | 5 | median 167 | 125 | 396 |
| 14 | `trained_at` | object | 100.0% | 1 | '2026-12-08T09:05:26.040467+0… | — | — |

### `data/models/universal/over_under/ou_1_5_catboost_metadata.json`

The O/U 1.5 model's record: features, walk-forward, market benchmark, promotion decision.

- **Size:** 5.2 KB · **Written:** 2026-12-06 18:13
- **Named in code by:** `scripts/betting/market_promotion.py`, `scripts/diagnostics/print_model_status.py`, `scripts/models/goal_process.py`, `scripts/models/train_over_under.py`, `scripts/prediction/ensemble_prediction_engine.py`
- **Top level:** a dict of 12 keys

| Key | Holds | Detail |
|---|---|---|
| `'line'` | float | `1.5` |
| `'feature_names'` | list[45] | ['any_team_fatigued', 'home_manager_is_new', 'total_xg_expected', 'bo… |
| `'n_features'` | int | `45` |
| `'base_rate'` | float | `0.7631` |
| `'cv_metrics'` | dict[12] | keys `'overall_log_loss'`, `'overall_naive_log_loss'`, `'overall_naive_brier'`, `'skill_vs_naive'`, `'vs_naive_z'`, `'overall_brier'`, `'overall_accuracy'`, `'overall_calibration_gap'` … |
| `'eval_metrics'` | dict[3] | keys `'log_loss'`, `'brier'`, `'calibration_gap'` |
| `'quality_gates'` | dict[3] | keys `'log_loss_pass'`, `'brier_pass'`, `'calibration_pass'` |
| `'promotion'` | dict[4] | keys `'promoted'`, `'reason'`, `'decided_at'`, `'holdout'` |
| `'market_benchmark'` | dict[3] | keys `'line'`, `'verdict'`, `'note'` |
| `'top_20_features'` | list[20] | [['any_team_fatigued', 0.0041790193936321884], ['home_manager_is_new'… |
| `'trained_at'` | str | `'2026-12-06T23:13:50.586486+00:00'` |
| `'n_training_rows'` | int | `3558` |

### `data/models/universal/over_under/ou_1_5_oof.parquet`

O/U 1.5 out-of-fold probabilities (the goal-timing gate reads them).

- **Size:** 32.6 KB · **Written:** 2026-12-06 18:13
- **Named in code by:** `scripts/models/goal_process.py`, `scripts/models/train_over_under.py`, `scripts/models/train_xg.py` (`data/models/universal/over_under/candidate/ou_1_5_oof.parquet` has the same name: the search cannot tell them apart)
- **Rows:** 1,520 · **Columns:** 5
- **Seasons:** 4 (2022-2023 → 2025-2026)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 1,520 | '2022-08-13_Lecce_Inter' | — | — |
| 2 | `season` | object | 100.0% | 4 | '2022-2023' | — | — |
| 3 | `p_over` | float64 | 100.0% | 1,520 | median 0.7598 | 0.5785 | 0.8669 |
| 4 | `over` | int64 | 100.0% | 2 | median 1 | 0 | 1 |
| 5 | `trained_at` | object | 100.0% | 1 | '2026-12-06T23:13:50.586486+0… | — | — |

### `data/models/universal/over_under/ou_2_5_catboost_metadata.json`

The O/U 2.5 model's record.

- **Size:** 6.5 KB · **Written:** 2026-12-08 04:08
- **Named in code by:** `scripts/betting/market_promotion.py`, `scripts/diagnostics/print_model_status.py`, `scripts/models/goal_process.py`, `scripts/models/train_over_under.py`, `scripts/prediction/ensemble_prediction_engine.py`
- **Top level:** a dict of 12 keys

| Key | Holds | Detail |
|---|---|---|
| `'line'` | float | `2.5` |
| `'feature_names'` | list[50] | ['long_travel', 'away_in_cl_zone', 'derby_goal_suppression', 'away_se… |
| `'n_features'` | int | `50` |
| `'base_rate'` | float | `0.523` |
| `'cv_metrics'` | dict[12] | keys `'overall_log_loss'`, `'overall_naive_log_loss'`, `'overall_naive_brier'`, `'skill_vs_naive'`, `'vs_naive_z'`, `'overall_brier'`, `'overall_accuracy'`, `'overall_calibration_gap'` … |
| `'eval_metrics'` | dict[3] | keys `'log_loss'`, `'brier'`, `'calibration_gap'` |
| `'quality_gates'` | dict[3] | keys `'log_loss_pass'`, `'brier_pass'`, `'calibration_pass'` |
| `'promotion'` | dict[4] | keys `'promoted'`, `'reason'`, `'decided_at'`, `'holdout'` |
| `'market_benchmark'` | dict[15] | keys `'line'`, `'n'`, `'price'`, `'model_log_loss'`, `'market_log_loss'`, `'model_vs_market'`, `'model_vs_market_z'`, `'blend_weight_latest'` … |
| `'top_20_features'` | list[20] | [['long_travel', 0.003328103448438924], ['away_in_cl_zone', 0.0029627… |
| `'trained_at'` | str | `'2026-12-08T09:08:00.630693+00:00'` |
| `'n_training_rows'` | int | `3560` |

### `data/models/universal/over_under/ou_2_5_oof.parquet`

O/U 2.5 out-of-fold probabilities.

- **Size:** 32.1 KB · **Written:** 2026-12-08 04:08
- **Named in code by:** `scripts/models/goal_process.py`, `scripts/models/train_over_under.py`, `scripts/models/train_xg.py` (`data/models/universal/over_under/candidate/ou_2_5_oof.parquet` has the same name: the search cannot tell them apart)
- **Rows:** 1,520 · **Columns:** 5
- **Seasons:** 4 (2022-2023 → 2025-2026)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 1,520 | '2022-08-13_Lecce_Inter' | — | — |
| 2 | `season` | object | 100.0% | 4 | '2022-2023' | — | — |
| 3 | `p_over` | float64 | 100.0% | 1,459 | median 0.5063 | 0.3824 | 0.6857 |
| 4 | `over` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 5 | `trained_at` | object | 100.0% | 1 | '2026-12-08T09:08:00.630693+0… | — | — |

### `data/models/universal/over_under/training_report.json`

The last O/U training run's report (both lines).

- **Size:** 10.4 KB · **Written:** 2026-12-08 04:08
- **Named in code by:** `scripts/models/train_league.py`, `scripts/models/train_over_under.py`, `scripts/models/validate_league_deployment.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'timestamp'` | str | `'2026-12-08T09:05:26.835764+00:00'` |
| `'variant'` | str | `'over_under'` |
| `'n_features_original'` | int | `871` |
| `'n_features_after_odds_exclusion'` | int | `768` |
| `'lines'` | dict[2] | keys `'1.5'`, `'2.5'` |

### `data/models/universal/over_under/candidate/ou_1_5_catboost_candidate_metadata.json`

The last O/U 1.5 candidate's record, released or held. No loader reads `candidate/`.

- **Size:** 5.3 KB · **Written:** 2026-12-08 04:06
- **Named in code by:** `scripts/models/train_over_under.py`
- **Top level:** a dict of 12 keys

| Key | Holds | Detail |
|---|---|---|
| `'line'` | float | `1.5` |
| `'feature_names'` | list[46] | ['home_draw_tendency_5', 'derby_intensity', 'home_in_cl_zone', 'rolli… |
| `'n_features'` | int | `46` |
| `'base_rate'` | float | `0.7632` |
| `'cv_metrics'` | dict[12] | keys `'overall_log_loss'`, `'overall_naive_log_loss'`, `'overall_naive_brier'`, `'skill_vs_naive'`, `'vs_naive_z'`, `'overall_brier'`, `'overall_accuracy'`, `'overall_calibration_gap'` … |
| `'eval_metrics'` | dict[3] | keys `'log_loss'`, `'brier'`, `'calibration_gap'` |
| `'quality_gates'` | dict[3] | keys `'log_loss_pass'`, `'brier_pass'`, `'calibration_pass'` |
| `'promotion'` | dict[4] | keys `'promoted'`, `'reason'`, `'decided_at'`, `'holdout'` |
| `'market_benchmark'` | dict[3] | keys `'line'`, `'verdict'`, `'note'` |
| `'top_20_features'` | list[20] | [['home_draw_tendency_5', 0.003797375538852066], ['derby_intensity', … |
| `'trained_at'` | str | `'2026-12-08T09:06:51.294475+00:00'` |
| `'n_training_rows'` | int | `3560` |

### `data/models/universal/over_under/candidate/ou_1_5_oof.parquet`

The last O/U 1.5 candidate's out-of-fold probabilities.

- **Size:** 32.6 KB · **Written:** 2026-12-08 04:06
- **Named in code by:** `scripts/models/train_over_under.py`, `scripts/models/train_xg.py` (1 other file has this name: of the 3 modules that name it, those that also name `candidate`)
- **Rows:** 1,520 · **Columns:** 5
- **Seasons:** 4 (2022-2023 → 2025-2026)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 1,520 | '2022-08-13_Lecce_Inter' | — | — |
| 2 | `season` | object | 100.0% | 4 | '2022-2023' | — | — |
| 3 | `p_over` | float64 | 100.0% | 1,520 | median 0.7648 | 0.525 | 0.916 |
| 4 | `over` | int64 | 100.0% | 2 | median 1 | 0 | 1 |
| 5 | `trained_at` | object | 100.0% | 1 | '2026-12-08T09:06:51.294475+0… | — | — |

### `data/models/universal/over_under/candidate/ou_2_5_catboost_candidate_metadata.json`

The last O/U 2.5 candidate's record, released or held.

- **Size:** 6.3 KB · **Written:** 2026-12-06 18:14
- **Named in code by:** `scripts/models/train_over_under.py`
- **Top level:** a dict of 12 keys

| Key | Holds | Detail |
|---|---|---|
| `'line'` | float | `2.5` |
| `'feature_names'` | list[48] | ['home_is_promoted', 'home_venue_roll_5_goals_scored', 'home_roll_3_w… |
| `'n_features'` | int | `48` |
| `'base_rate'` | float | `0.5228` |
| `'cv_metrics'` | dict[12] | keys `'overall_log_loss'`, `'overall_naive_log_loss'`, `'overall_naive_brier'`, `'skill_vs_naive'`, `'vs_naive_z'`, `'overall_brier'`, `'overall_accuracy'`, `'overall_calibration_gap'` … |
| `'eval_metrics'` | dict[3] | keys `'log_loss'`, `'brier'`, `'calibration_gap'` |
| `'quality_gates'` | dict[3] | keys `'log_loss_pass'`, `'brier_pass'`, `'calibration_pass'` |
| `'promotion'` | dict[4] | keys `'promoted'`, `'reason'`, `'decided_at'`, `'holdout'` |
| `'market_benchmark'` | dict[15] | keys `'line'`, `'n'`, `'price'`, `'model_log_loss'`, `'market_log_loss'`, `'model_vs_market'`, `'model_vs_market_z'`, `'blend_weight_latest'` … |
| `'top_20_features'` | list[20] | [['home_is_promoted', 0.003962235503422562], ['home_venue_roll_5_goal… |
| `'trained_at'` | str | `'2026-12-06T23:14:31.028506+00:00'` |
| `'n_training_rows'` | int | `3558` |

### `data/models/universal/over_under/candidate/ou_2_5_oof.parquet`

The last O/U 2.5 candidate's out-of-fold probabilities.

- **Size:** 31.4 KB · **Written:** 2026-12-06 18:14
- **Named in code by:** `scripts/models/train_over_under.py`, `scripts/models/train_xg.py` (1 other file has this name: of the 3 modules that name it, those that also name `candidate`)
- **Rows:** 1,520 · **Columns:** 5
- **Seasons:** 4 (2022-2023 → 2025-2026)

| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | `match_id` | object | 100.0% | 1,520 | '2022-08-13_Lecce_Inter' | — | — |
| 2 | `season` | object | 100.0% | 4 | '2022-2023' | — | — |
| 3 | `p_over` | float64 | 100.0% | 1,373 | median 0.5028 | 0.2629 | 0.6944 |
| 4 | `over` | int64 | 100.0% | 2 | median 0 | 0 | 1 |
| 5 | `trained_at` | object | 100.0% | 1 | '2026-12-06T23:14:31.028506+0… | — | — |

### `data/models/universal/over_under/prev/ou_1_5_catboost_prev_metadata.json`

The O/U 1.5 model the one in use replaced.

- **Size:** 5.2 KB · **Written:** 2026-12-05 17:36
- **Named in code by:** `scripts/models/train_over_under.py`
- **Top level:** a dict of 14 keys

| Key | Holds | Detail |
|---|---|---|
| `'line'` | float | `1.5` |
| `'feature_names'` | list[45] | ['any_team_fatigued', 'home_is_promoted', 'away_post_intl_break', 'aw… |
| `'n_features'` | int | `45` |
| `'base_rate'` | float | `0.7631` |
| `'cv_metrics'` | dict[11] | keys `'overall_log_loss'`, `'overall_naive_log_loss'`, `'overall_naive_brier'`, `'skill_vs_naive'`, `'vs_naive_z'`, `'overall_brier'`, `'overall_accuracy'`, `'overall_calibration_gap'` … |
| `'eval_metrics'` | dict[3] | keys `'log_loss'`, `'brier'`, `'calibration_gap'` |
| `'quality_gates'` | dict[3] | keys `'log_loss_pass'`, `'brier_pass'`, `'calibration_pass'` |
| `'promotion'` | dict[4] | keys `'promoted'`, `'reason'`, `'decided_at'`, `'holdout'` |
| `'market_benchmark'` | dict[3] | keys `'line'`, `'verdict'`, `'note'` |
| `'tuned_params'` | dict[0] | keys  |
| `'n_tune_trials'` | int | `0` |
| `'top_20_features'` | list[20] | [['any_team_fatigued', 0.004724882077425718], ['home_is_promoted', 0.… |
| `'trained_at'` | str | `'2026-12-05T22:36:58.484677+00:00'` |
| `'n_training_rows'` | int | `3554` |

### `data/models/universal/over_under/prev/ou_2_5_catboost_prev_metadata.json`

The O/U 2.5 model the one in use replaced.

- **Size:** 6.4 KB · **Written:** 2026-12-06 12:31
- **Named in code by:** `scripts/models/train_over_under.py`
- **Top level:** a dict of 14 keys

| Key | Holds | Detail |
|---|---|---|
| `'line'` | float | `2.5` |
| `'feature_names'` | list[50] | ['away_in_el_zone', 'derby_home_advantage_boost', 'home_venue_roll_5_… |
| `'n_features'` | int | `50` |
| `'base_rate'` | float | `0.5228` |
| `'cv_metrics'` | dict[11] | keys `'overall_log_loss'`, `'overall_naive_log_loss'`, `'overall_naive_brier'`, `'skill_vs_naive'`, `'vs_naive_z'`, `'overall_brier'`, `'overall_accuracy'`, `'overall_calibration_gap'` … |
| `'eval_metrics'` | dict[3] | keys `'log_loss'`, `'brier'`, `'calibration_gap'` |
| `'quality_gates'` | dict[3] | keys `'log_loss_pass'`, `'brier_pass'`, `'calibration_pass'` |
| `'promotion'` | dict[4] | keys `'promoted'`, `'reason'`, `'decided_at'`, `'holdout'` |
| `'market_benchmark'` | dict[15] | keys `'line'`, `'n'`, `'price'`, `'model_log_loss'`, `'market_log_loss'`, `'model_vs_market'`, `'model_vs_market_z'`, `'blend_weight_latest'` … |
| `'tuned_params'` | dict[0] | keys  |
| `'n_tune_trials'` | int | `0` |
| `'top_20_features'` | list[20] | [['away_in_el_zone', 0.0037217107601463795], ['derby_home_advantage_b… |
| `'trained_at'` | str | `'2026-12-06T17:31:33.145405+00:00'` |
| `'n_training_rows'` | int | `3556` |

## Audit: `data/pipeline/`

### `data/pipeline/day_wrap_state.json`

Which day's wrap-up card was last sent.

- **Size:** 45 B · **Written:** 2026-12-04 22:53
- **Named in code by:** `scripts/pipeline/scheduler.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'date'` | str | `'2026-12-04'` |
| `'wrapped'` | bool | `True` |

### `data/pipeline/pre_kickoff_state.json`

Which pre-kickoff stages ran for which match (the 15-minute monitor's memory).

- **Size:** 7.9 KB · **Written:** 2026-12-09 15:12
- **Named in code by:** `scripts/pipeline/scheduler.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'processed'` | dict[13] | records with `date`, `stages` |
| `'missed_alerts'` | dict[1] | keys `'Monza vs Como'` |
| `'last_check'` | str | `'2026-12-09T20:12:08.133637+00:00'` |

### `data/pipeline/proof_of_edge_state.json`

The last proof-of-edge card sent.

- **Size:** 24 B · **Written:** 2026-12-06 17:03
- **Named in code by:** `scripts/pipeline/scheduler.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'week'` | str | `'2026-W49'` |

### `data/pipeline/risk_check_state.json`

The newest settlement the risk announcement has seen, and the verdict it announced.

- **Size:** 106 B · **Written:** 2026-12-05 17:19
- **Named in code by:** `scripts/pipeline/scheduler.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'settled_at'` | str | `'2026-12-05T03:53:38.839736+00:00'` |
| `'checked_at'` | str | `'2026-12-05T22:19:46.155174+00:00'` |

### `data/pipeline/t30_ticket_state.json`

Which T-30 tickets were sent.

- **Size:** 116 B · **Written:** 2026-12-07 14:15
- **Named in code by:** `scripts/betting/ledger.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/pipeline/telegram_bot.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'date'` | str | `'2026-12-07'` |
| `'matches'` | list[2] | ['Fiorentina vs Cagliari', 'Venezia vs Sassuolo'] |
| `'bets'` | dict[0] | keys  |

### `data/pipeline/validation_alert_state.json`

_No line in `DESCRIPTIONS` says what this file is for._

- **Size:** 152 B · **Written:** 2026-12-09 08:04
- **Named in code by:** `scripts/pipeline/run_full_pipeline.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'sig'` | str | `'70baf17f03953d657c1813957920ea62'` |
| `'issues'` | list[1] | ['odds_full.json: 41.6h old (limit 12h)'] |
| `'updated'` | str | `'2026-12-09T13:04:49+00:00'` |

## Audit: `data/monitoring/`

### `data/monitoring/chat_usage.json`

The web chat's spend, one row a day (requests, tokens, estimated USD); `web.advisor.chat_budget` reads today's row against CHAT_DAILY_USD.

- **Size:** 243 B · **Written:** 2026-12-07 10:28
- **Named in code by:** `web/advisor.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'daily'` | dict[1] | keys `'2026-12-07'` |
| `'total'` | dict[0] | keys  |

### `data/monitoring/engine_row_parity.json`

Whether each predictor was fed its trainer's row on the served fixtures.

- **Size:** 384 B · **Written:** 2026-12-09 14:53
- **Named in code by:** `scripts/pipeline/health_check.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'key'` | str | `'069f2cc733dba0510cd18f503fbf2b06'` |
| `'measured_at'` | str | `'2026-12-09T19:53:45+00:00'` |
| `'fixtures'` | int | `15` |
| `'models'` | dict[4] | records with `inputs`, `differ` |

### `data/monitoring/health_state.json`

The health card's dedup state: which issues were already announced.

- **Size:** 431 B · **Written:** 2026-12-09 14:53
- **Named in code by:** `scripts/pipeline/notify.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'overall_status'` | str | `'WARNING'` |
| `'odds_status'` | str | `'OK'` |
| `'issue_keys'` | dict[1] | keys `'WARNING\|[health_check] Data …` |
| `'recently_resolved'` | dict[0] | keys  |
| `'updated'` | str | `'2026-12-09T14:53:47-05:00'` |

### `data/monitoring/health_status.json`

The last health report.

- **Size:** 2.4 KB · **Written:** 2026-12-09 14:53
- **Named in code by:** `scripts/betting/ledger.py`, `scripts/pipeline/monitor.py`, `scripts/pipeline/notify.py`, `web/app.py`, `web/today.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'timestamp'` | str | `'2026-12-09T19:53:41.094044+00:00'` |
| `'overall_status'` | str | `'WARNING'` |
| `'checks'` | dict[13] | records with `status`, `detail`, `issues` |
| `'issues'` | list[1] | [['WARNING', '[health_check] Data file stale: odds_data (2.0d ago)']] |

### `data/monitoring/ingest_chain_status.json`

The old fallback ingest chain's last status (FotMob / ESPN stand-ins); not written since the rebuild.

- **Size:** 944 B · **Written:** 2026-09-30 04:23
- **Named in code by:** `scripts/data/match_record_chain.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'serie_a'` | dict[13] | keys `'generated_at'`, `'league'`, `'season'`, `'dry_run'`, `'finished_fixtures'`, `'matches_missing_before'`, `'matches_filled'`, `'matches_partial'` … |
| `'premier_league'` | dict[13] | keys `'generated_at'`, `'league'`, `'season'`, `'dry_run'`, `'finished_fixtures'`, `'matches_missing_before'`, `'matches_filled'`, `'matches_partial'` … |

### `data/monitoring/launchd_install.json`

What the launchd installer last installed and retired.

- **Size:** 179 B · **Written:** 2026-12-06 22:08
- **Named in code by:** `scripts/utils/install_launchd.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'repo'` | str | `'/Users/nicoladebbia/dev/seriea-pipeline'` |
| `'python'` | str | `'/Users/nicoladebbia/dev/seriea-pipeline/.venv/bin/python'` |
| `'installed_at'` | str | `'2026-12-07T03:08:34.069696+00:00'` |

### `data/monitoring/live_loop_status.json`

The live loop's heartbeat.

- **Size:** 306 B · **Written:** 2026-12-09 15:13
- **Named in code by:** `scripts/data/live_monitor.py`, `scripts/pipeline/health_check.py`, `web/app.py`
- **Top level:** a dict of 13 keys

| Key | Holds | Detail |
|---|---|---|
| `'active'` | bool | `False` |
| `'interval'` | int | `120` |
| `'next_at'` | float | `0.0` |
| `'fast_interval'` | int | `3` |
| `'fast_at'` | float | `0.0` |
| `'fast_refreshed'` | int | `0` |
| `'has_live'` | bool | `False` |
| `'stopped_at'` | float | `1796680257.2507148` |
| `'polls'` | int | `0` |
| `'heartbeat'` | float | `1796847181.087432` |
| `'pid'` | int | `7331` |
| `'live_prices'` | bool | `False` |
| `'live_prices_note'` | str | `'no live prices on the lean Odds API profile'` |

### `data/monitoring/scheduler_state.json`

Each scheduled job's last run and outcome, as the cards read it.

- **Size:** 505 B · **Written:** 2026-12-09 08:04
- **Named in code by:** `scripts/pipeline/notify.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'morning'` | dict[5] | keys `'status'`, `'last_run'`, `'duration_sec'`, `'details'`, `'error'` |
| `'weekly-data-refresh'` | dict[5] | keys `'status'`, `'last_run'`, `'duration_sec'`, `'details'`, `'error'` |
| `'evening'` | dict[5] | keys `'status'`, `'last_run'`, `'duration_sec'`, `'details'`, `'error'` |

### `data/monitoring/served_replay.json`

A played day rebuilt as fixtures and compared with its training rows: the columns a fixture is served differently.

- **Size:** 301 B · **Written:** 2026-12-08 04:02
- **Named in code by:** `ml/feature_selection.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/weekly_retrain.py`
- **Top level:** a dict of 9 keys

| Key | Holds | Detail |
|---|---|---|
| `'key'` | str | `'b0fd8728582b:2026-12-06:1796720490618373620:20419037'` |
| `'built_by'` | str | `'b0fd8728582b'` |
| `'frame'` | list[2] | [1796720490618373620, 20419037] |
| `'measured_at'` | str | `'2026-12-08T09:02:58+00:00'` |
| `'day'` | str | `'2026-12-06'` |
| `'matches'` | int | `4` |
| `'columns'` | int | `866` |
| `'differs'` | dict[0] | keys  |
| `'calendar_matchweeks'` | int | `4` |

### `data/monitoring/served_vs_trained.json`

When a kept served row was last compared with its training row.

- **Size:** 48 B · **Written:** 2026-12-06 13:39
- **Named in code by:** `scripts/pipeline/health_check.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'blind_since'` | str | `'2026-12-06T18:39:28+00:00'` |

### `data/monitoring/sofascore_cooldown.json`

The Sofascore client's parked-until stamp (API tier). Only the unused second-league path can ask.

- **Size:** 191 B · **Written:** 2026-12-05 15:49
- **Named in code by:** `scraper/sofascore_client.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'tier'` | str | `'api'` |
| `'set_at'` | str | `'2026-12-05T20:49:09.709449+00:00'` |
| `'until_ts'` | float | `1796507349.709449` |
| `'minutes'` | int | `60` |
| `'reason'` | str | `'HTTP 403 on https://api.sofascore.com/api/v1/event/401874788/inciden…` |

### `data/monitoring/sofascore_cooldown_www.json`

The same for the www tier.

- **Size:** 321 B · **Written:** 2026-09-13 23:12
- **Named in code by:** `scraper/sofascore_client.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'tier'` | str | `'www'` |
| `'set_at'` | str | `'2026-09-14T03:12:20.323834+00:00'` |
| `'until_ts'` | float | `1789359140.323834` |
| `'minutes'` | int | `60` |
| `'reason'` | str | `'ConnectionError: Failed to perform, curl: (7) Failed to connect to w…` |

### `data/monitoring/state_backup.json`

Heartbeat of the daily off-disk backup (`scripts/utils/state_backup.py`).

- **Size:** 204 B · **Written:** 2026-12-09 04:45
- **Named in code by:** `scripts/pipeline/monitor.py`, `scripts/utils/state_backup.py`, `web/app.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'ran_at'` | str | `'2026-12-09T09:45:05.104889+00:00'` |
| `'dest'` | str | `'/Users/nicoladebbia/Library/Mobile Documents/com~apple~CloudDocs/ser…` |
| `'bytes'` | int | `1081832` |
| `'kept'` | int | `14` |

### `data/monitoring/tg_ai_usage.json`

The Telegram bot's model usage today: questions asked and USD spent (`_ai_day`; limits TG_AI_DAILY_CALLS and TG_AI_DAILY_USD).

- **Size:** 59 B · **Written:** 2026-12-07 12:10
- **Named in code by:** `scripts/pipeline/telegram_bot.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'date'` | str | `'2026-12-07'` |
| `'calls'` | int | `6` |
| `'usd'` | float | `0.201162` |

### `data/monitoring/alerts/alerts.json`

The monitor's alert log.

- **Size:** 12.5 KB · **Written:** 2026-08-31 06:00
- **Named in code by:** `scripts/betting/auto_settle.py`, `scripts/pipeline/health_check.py`
- **Top level:** a list of 31
- **A record's fields:** `id`, `timestamp`, `severity`, `type`, `message`, `metadata`, `acknowledged`

### `data/monitoring/service_code/live-loop.json`

Whether the live loop runs the code on disk.

- **Size:** 581 B · **Written:** 2026-12-09 15:12
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'service'` | str | `'live-loop'` |
| `'pid'` | int | `7331` |
| `'started_at'` | float | `1796682895.3` |
| `'checked_at'` | float | `1796847153.0` |
| `'behind'` | list[1] | ['scripts/data/odds_fetcher.py'] |
| `'behind_since'` | float | `1796846728.2` |
| `'restarts_by_itself'` | bool | `True` |
| `'ended'` | dict[3] | keys `'at'`, `'pid'`, `'for'` |
| `'not_cured'` | bool | `False` |
| `'import_error'` | null | `None` |
| `'uncommitted'` | list[1] | ['scripts/data/odds_fetcher.py'] |

### `data/monitoring/service_code/telegram-bot.json`

Whether the Telegram bot runs the code on disk.

- **Size:** 360 B · **Written:** 2026-12-09 15:13
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'service'` | str | `'telegram-bot'` |
| `'pid'` | int | `7325` |
| `'started_at'` | float | `1796682886.4` |
| `'checked_at'` | float | `1796847189.5` |
| `'behind'` | list[0] | empty |
| `'behind_since'` | null | `None` |
| `'restarts_by_itself'` | bool | `True` |
| `'ended'` | dict[3] | keys `'at'`, `'pid'`, `'for'` |
| `'not_cured'` | bool | `False` |
| `'import_error'` | null | `None` |
| `'uncommitted'` | null | `None` |

### `data/monitoring/service_code/web-dashboard.json`

Whether the dashboard runs the code on disk (`scripts/utils/service_code.py`).

- **Size:** 857 B · **Written:** 2026-12-09 15:12
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'service'` | str | `'web-dashboard'` |
| `'pid'` | int | `7342` |
| `'started_at'` | float | `1796682898.7` |
| `'checked_at'` | float | `1796847162.3` |
| `'behind'` | list[4] | ['scripts/betting/extended_markets.py', 'scripts/betting/picks.py', '… |
| `'behind_since'` | float | `1796846620.5` |
| `'restarts_by_itself'` | bool | `True` |
| `'ended'` | dict[3] | keys `'at'`, `'pid'`, `'for'` |
| `'not_cured'` | bool | `False` |
| `'import_error'` | null | `None` |
| `'uncommitted'` | list[4] | ['scripts/betting/extended_markets.py', 'scripts/betting/picks.py', '… |

## Audit: `data/live/`

### `data/live/{date}.json`

The live monitor's day: scores, events and stats per match as ESPN reported them.

- **Family:** 3 files, `2026-12-05.json` → `2026-12-07.json` (675.6 KB in all); audited: `2026-12-07.json`
- **Size:** 136.9 KB · **Written:** 2026-12-07 16:50
- **Named in code by:** `config/settings.py`, `scripts/betting/inplay.py`, `scripts/data/backfill_historical_odds.py`, `scripts/data/live_engine.py`, `scripts/data/live_monitor.py`, `scripts/fantacalcio/xi_advisor.py`, `scripts/pipeline/notify.py`, `scripts/pipeline/telegram_bot.py` (+7 more)
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'date'` | str | `'2026-12-07'` |
| `'polls'` | int | `134` |
| `'api_calls'` | int | `0` |
| `'matches'` | dict[2] | keys `'Venezia vs Sassuolo'`, `'Fiorentina vs Cagliari'` |
| `'bet_tracking'` | list[0] | empty |
| `'live_prices_note'` | str | `'no live prices on the lean Odds API profile'` |

## Audit: `data/lineup_history/`

### `data/lineup_history/predictions_{yyyymmdd}.json`

The day's last predicted elevens, kept so what was said before a match stays on file.

- **Family:** 5 files, `predictions_20261205.json` → `predictions_20261209.json` (2.6 MB in all); audited: `predictions_20261209.json`
- **Size:** 606.0 KB · **Written:** 2026-12-09 14:57
- **Named in code by:** `cli.py`, `config/leagues.py`, `scripts/analysis/feedback_analyzer.py`, `scripts/betting/betting_unified.py`, `scripts/betting/extended_markets.py`, `scripts/betting/inplay.py`, `scripts/betting/picks.py`, `scripts/data/build_espn_record.py` (+18 more)
- **Top level:** a dict of 9 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T19:57:07.260279+00:00'` |
| `'source'` | str | `'match record'` |
| `'gate'` | dict[2] | keys `'1'`, `'2'` |
| `'press_gate'` | dict[8] | keys `'ships'`, `'ships_leads'`, `'measured_by_lead'`, `'out_rule'`, `'out_rule_leads'`, `'eleven_right'`, `'record_model_eleven_right'`, `'club_matches'` |
| `'inputs'` | dict[2] | keys `'cup_sheets'`, `'press_club_matches'` |
| `'match_count'` | int | `15` |
| `'team_count'` | int | `20` |
| `'matches'` | dict[15] | records with `match`, `home_team`, `away_team`, `date`, `home_lineup`, `away_lineup` |
| `'teams'` | dict[20] | records with `team`, `formation`, `predicted_xi`, `bench`, `unavailable`, `changes`, `suspension_risk`, `yellow_cards`, `horizon`, `provisional`, `ties_before`, `press`, `record_through` |

## Audit: `data/feedback/`

### `data/feedback/analysis.json`

The grader's report: served predictions against results.

- **Size:** 8.3 KB · **Written:** 2026-12-09 08:04
- **Named in code by:** `features/bookmaker_analysis.py`, `scripts/analysis/feedback_analyzer.py`, `scripts/data/odds_tracker.py`, `scripts/pipeline/run_full_pipeline.py`, `scripts/prediction/ensemble_prediction_engine.py`, `scripts/prediction/generate_epl_supplementary.py`, `scripts/utils/data_validator.py`, `web/advisor.py` (+1 more)
- **Top level:** a dict of 8 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T13:04:49.494382+00:00'` |
| `'n_settled'` | int | `9` |
| `'overall'` | dict[11] | keys `'n_settled'`, `'mean_brier'`, `'accuracy'`, `'accuracy_ci_lo'`, `'accuracy_ci_hi'`, `'reliability'`, `'correct'`, `'sig_vs_random_p'` … |
| `'method_brier_scores'` | dict[5] | records with `mean_brier`, `n_predictions`, `rank` |
| `'factor_effectiveness'` | dict[9] | records with `applied`, `correct`, `accuracy`, `ci_lo`, `ci_hi`, `reliability`, `base_rate`, `lift`, `lift_ci_lo`, `lift_ci_hi`, `p_value`, `significant`, `fdr_significant`, `type` (+1 more) |
| `'factor_count_accuracy'` | dict[4] | records with `total`, `correct`, `accuracy`, `ci_lo`, `ci_hi`, `reliability`, `warning` |
| `'xg_accuracy'` | dict[7] | keys `'n_matches'`, `'home_mae'`, `'away_mae'`, `'home_mean_error'`, `'away_mean_error'`, `'home_bias'`, `'away_bias'` |
| `'matched_predictions'` | list[9] | records with `match`, `predicted`, `actual`, `correct`, `confidence`, `date` |

## Audit: `data/fantacalcio/`

### `data/fantacalcio/auction_board.json`

The auction board's player values.

- **Size:** 561.9 KB · **Written:** 2026-12-05 10:40
- **Named in code by:** `scripts/fantacalcio/build_auction_board.py`, `scripts/fantacalcio/build_auction_page.py`, `scripts/fantacalcio/import_rosters.py`, `scripts/fantacalcio/lineup_check.py`, `scripts/fantacalcio/news.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/xi_advisor.py`
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-09-01T18:20:23.365748+00:00'` |
| `'settings'` | dict[11] | keys `'budget'`, `'teams'`, `'roster'`, `'clean_sheet_bonus'`, `'mod_difesa'`, `'mod_table'`, `'mod_sd'`, `'mod_office'` … |
| `'validation'` | dict[10] | keys `'source'`, `'folds'`, `'auctions'`, `'spearman_model'`, `'spearman_naive'`, `'auction_wins'`, `'auction_n'`, `'auction_edge_median_pct'` … |
| `'bidding'` | dict[2] | keys `'rate'`, `'players'` |
| `'counts'` | dict[6] | keys `'listone'`, `'departed'`, `'blind'`, `'foreign'`, `'estimated'`, `'new'` |
| `'replacement'` | dict[4] | keys `'A'`, `'C'`, `'D'`, `'P'` |
| `'plan'` | dict[2] | keys `'spend'`, `'score'` |
| `'modifier'` | dict[6] | keys `'table'`, `'points'`, `'iterations'`, `'median_avg'`, `'chosen_lambda'`, `'true_total'` |
| `'squad'` | list[25] | records with `id`, `nome`, `R`, `RM`, `team`, `fvm`, `qt`, `status`, `note`, `age`, `mv`, `joined`, `new`, `blind` (+30 more) |
| `'players'` | list[607] | records with `id`, `nome`, `R`, `RM`, `team`, `fvm`, `qt`, `status`, `note`, `age`, `mv`, `joined`, `new`, `blind` (+25 more) |
| `'mercato_synced_at'` | str | `'2026-12-05T15:40:34.527308+00:00'` |

### `data/fantacalcio/backtest_auctions.csv`

Auction backtest: one row per simulated auction.

- **Size:** 932 B · **Written:** 2026-08-26 15:03
- **Named in code by:** `scripts/fantacalcio/backtest.py`, `scripts/fantacalcio/build_auction_board.py`
- **Rows:** 8 · **Columns:** 10
- **Columns:** `ty`, `target`, `model`, `model_spend`, `room`, `room_spend`, `oracle`, `oracle_spend`, `edge_pct`, `capture`

### `data/fantacalcio/backtest_candidates.csv`

Auction backtest: the candidate valuations compared.

- **Size:** 1.5 KB · **Written:** 2026-08-26 13:47
- **Named in code by:** `scripts/fantacalcio/backtest.py`
- **Rows:** 6 · **Columns:** 14
- **Columns:** `ty`, `n`, `sp_current`, `t30_current`, `t60_current`, `sp_refit`, `t30_refit`, `t60_refit`, `sp_refit+off`, `t30_refit+off`, `t60_refit+off`, `sp_off_only`, `t30_off_only`, `t60_off_only`

### `data/fantacalcio/backtest_folds.csv`

Auction backtest: per-fold results.

- **Size:** 2.4 KB · **Written:** 2026-08-26 15:02
- **Named in code by:** `scripts/fantacalcio/backtest.py`, `scripts/fantacalcio/build_auction_board.py`
- **Rows:** 8 · **Columns:** 19
- **Columns:** `ty`, `target`, `n`, `coverage`, `sp_model`, `sp_prev_bonus`, `sp_prev_fanta`, `top30_model`, `top30_model_played`, `top30_prev`, `top30_prev_played`, `top60_model`, `top60_model_played`, `top60_prev`, `top60_prev_played`, `top120_model`, `top120_model_played`, `top120_prev`, `top120_prev_played`

### `data/fantacalcio/indisponibili.json`

Players listed as unavailable for the round.

- **Size:** 16.3 KB · **Written:** 2026-12-09 09:15
- **Named in code by:** `scripts/fantacalcio/probabili.py`, `scripts/pipeline/monitor.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T14:15:08.873209+00:00'` |
| `'teams'` | dict[20] | keys `'Atalanta'`, `'Bologna'`, `'Cagliari'`, `'Como'`, `'Fiorentina'`, `'Frosinone'`, `'Genoa'`, `'Inter'` … |

### `data/fantacalcio/league_rosters.json`

Every squad of the fantacalcio league (`import_rosters.py`).

- **Size:** 27.6 KB · **Written:** 2026-12-05 10:40
- **Named in code by:** `scripts/fantacalcio/import_rosters.py`, `scripts/fantacalcio/pred_ledger.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/trades.py`, `scripts/fantacalcio/xi_advisor.py`, `web/app.py`, `web/fanta_page.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-05T15:40:34.631983+00:00'` |
| `'source_file'` | str | `'/Users/nicoladebbia/dev/seriea-pipeline/data/fantacalcio/league_rost…` |
| `'my_team'` | str | `'Whisky Palermo'` |
| `'teams'` | dict[10] | records with `spent`, `n`, `roster`, `unmatched` |

### `data/fantacalcio/league_schedule.json`

The fantacalcio league's own calendar.

- **Size:** 42.7 KB · **Written:** 2026-09-02 15:38
- **Named in code by:** `scripts/fantacalcio/import_rosters.py`, `scripts/fantacalcio/pred_ledger.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/xi_advisor.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-09-02T19:38:19.659009+00:00'` |
| `'competitions'` | dict[2] | keys `'Coppa Del Nonno'`, `'Hunger Games'` |

### `data/fantacalcio/league_standings.json`

The fantacalcio league table.

- **Size:** 258 B · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/tracker.py`, `web/app.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:06.540282+00:00'` |
| `'competitions'` | dict[2] | keys `'Coppa Del Nonno'`, `'Hunger Games'` |

### `data/fantacalcio/my_team.json`

The owner's fantacalcio squad.

- **Size:** 1.0 KB · **Written:** 2026-12-05 10:40
- **Named in code by:** `scripts/fantacalcio/import_rosters.py`, `scripts/fantacalcio/news.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/xi_advisor.py`, `web/app.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'team_name'` | str | `'Whisky Palermo'` |
| `'budget'` | int | `500` |
| `'imported_at'` | str | `'2026-12-05T15:40:34.631983+00:00'` |
| `'roster'` | list[25] | records with `id`, `paid` |
| `'unmatched'` | list[0] | empty |

### `data/fantacalcio/news.json`

News items attached to the squad's players.

- **Size:** 8.5 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/news.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/xi_advisor.py`, `web/app.py`, `web/fanta_page.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:04.950494+00:00'` |
| `'items'` | list[15] | records with `source`, `title`, `desc`, `link`, `published`, `players`, `seen_at` |

### `data/fantacalcio/player_rates.json`

Per-player scoring and bonus rates from the match record.

- **Size:** 153.7 KB · **Written:** 2026-12-08 09:47
- **Named in code by:** `scripts/fantacalcio/player_rates.py`
- **Top level:** a dict of 8 keys

| Key | Holds | Detail |
|---|---|---|
| `'built_at'` | str | `'2026-12-08T14:47:45.838947+00:00'` |
| `'era_start'` | str | `'2022-07-01'` |
| `'c_goal'` | float | `0.9049` |
| `'c_assist'` | float | `0.9957` |
| `'league_xg90'` | float | `0.1271` |
| `'league_ast90'` | float | `0.0823` |
| `'players'` | dict[1358] | records with `xg90`, `ast90`, `min_pa`, `n_app` |
| `'source_mtime'` | float | `1796716167.046006` |

### `data/fantacalcio/pred_ledger.json`

The advisor's predicted votes against the published ones.

- **Size:** 81.4 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/pred_ledger.py`, `scripts/fantacalcio/scorer_check.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'season'` | str | `'2026-27'` |
| `'rounds'` | dict[6] | records with `snapshot_at`, `first_kickoff`, `frozen_at`, `reconciled_at`, `module`, `predicted_total`, `predicted_exp_total`, `modifier`, `players`, `h2h`, `metrics` |
| `'updated_at'` | str | `'2026-12-09T17:45:05.668642+00:00'` |

### `data/fantacalcio/probabili.json`

Probable line-ups scraped for the round (`probabili.py`).

- **Size:** 46.8 KB · **Written:** 2026-12-09 13:03
- **Named in code by:** `scripts/fantacalcio/import_rosters.py`, `scripts/fantacalcio/probabili.py`, `scripts/pipeline/monitor.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T18:03:44.202226+00:00'` |
| `'matchweek'` | int | `15` |
| `'teams'` | dict[20] | records with `formation`, `starters`, `reserves` |
| `'ballots'` | dict[86] | keys `'4263'`, `'2404'`, `'4994'`, `'6925'`, `'4952'`, `'5757'`, `'5998'`, `'6204'` … |

### `data/fantacalcio/rigoristi.json`

Each club's penalty takers.

- **Size:** 4.3 KB · **Written:** 2026-12-09 09:15
- **Named in code by:** `scripts/fantacalcio/probabili.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T14:15:09.367883+00:00'` |
| `'teams'` | dict[20] | keys `'Atalanta'`, `'Bologna'`, `'Cagliari'`, `'Como'`, `'Fiorentina'`, `'Frosinone'`, `'Genoa'`, `'Inter'` … |

### `data/fantacalcio/rival_modules.json`

The formations rivals fielded.

- **Size:** 38 B · **Written:** 2026-09-03 18:49
- **Named in code by:** `scripts/fantacalcio/lineup_check.py`, `scripts/fantacalcio/xi_advisor.py`, `web/app.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'Munnezz FC'` | dict[1] | keys `'3'` |

### `data/fantacalcio/rivals.json`

The league's other squads as the tracker scores them.

- **Size:** 29.8 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/lineup_check.py`, `scripts/fantacalcio/tracker.py`, `scripts/pipeline/telegram_bot.py`, `web/app.py`, `web/fanta_page.py`
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:05.661171+00:00'` |
| `'round'` | int | `15` |
| `'next_opponents'` | list[2] | records with `competition`, `opponent`, `league_round`, `home` |
| `'me'` | dict[6] | keys `'team'`, `'module'`, `'total'`, `'exp_total'`, `'sd'`, `'congested'` |
| `'rivals'` | list[9] | records with `team`, `module`, `module_src`, `module_grid`, `total`, `exp_total`, `sd`, `p_win`, `p_draw`, `p_loss`, `e_pts`, `n_missing`, `meetings`, `xi` (+1 more) |
| `'rosters_age_d'` | float | `4.1` |

### `data/fantacalcio/round_context.json`

The next round's context for the advisor (fixtures, rest, who is doubtful).

- **Size:** 4.7 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/xi_advisor.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'round'` | int | `15` |
| `'generated_at'` | str | `'2026-12-09T17:45:05.178734+00:00'` |
| `'fixtures'` | list[10] | records with `home`, `away`, `ts`, `hub`, `mine` |

### `data/fantacalcio/scorer_edges.json`

Anytime-scorer edges of ONE priced match; applied only while that match is still to play.

- **Size:** 12.2 KB · **Written:** 2026-09-20 13:49
- **Named in code by:** `scripts/fantacalcio/scorer_check.py`, `scripts/fantacalcio/xi_advisor.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'built_at'` | str | `'2026-09-20T17:49:51.615185+00:00'` |
| `'matches'` | list[29] | records with `event`, `home`, `away`, `commence`, `priced`, `matched` |
| `'by_pid'` | dict[43] | records with `nome`, `team`, `p_raw`, `lam_mkt`, `lam_own`, `n_app`, `n_books`, `edge` |

### `data/fantacalcio/scorer_odds_raw.json`

The anytime-scorer prices as fetched.

- **Size:** 67.4 KB · **Written:** 2026-09-20 13:49
- **Named in code by:** `scripts/data/odds_fetcher.py`, `scripts/fantacalcio/scorer_check.py`, `scripts/fantacalcio/xi_advisor.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'events'` | dict[29] | records with `home`, `away`, `commence`, `fetched_at`, `prices` |
| `'fetched_at'` | str | `'2026-09-20T17:49:50.932507+00:00'` |

### `data/fantacalcio/sosfanta.json`

The SOS Fanta source's listing for the round.

- **Size:** 29.4 KB · **Written:** 2026-12-09 13:03
- **Named in code by:** `scripts/fantacalcio/probabili.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'fetched_at'` | str | `'2026-12-09T18:03:44.670005+00:00'` |
| `'matches'` | list[10] | records with `home`, `away`, `kickoff` |
| `'teams'` | dict[20] | records with `formation`, `kickoff`, `players`, `starters`, `out`, `doubt` |

### `data/fantacalcio/svincolati.json`

Free agents worth a look.

- **Size:** 6.0 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/tracker.py`, `web/app.py`, `web/fanta_page.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:06.539552+00:00'` |
| `'round'` | int | `15` |
| `'n_free'` | int | `299` |
| `'picks'` | dict[4] | keys `'P'`, `'D'`, `'C'`, `'A'` |

### `data/fantacalcio/team_pulse.json`

Per-club form summary for the advisor.

- **Size:** 545.2 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/team_pulse.py`
- **Top level:** a dict of 6 keys

| Key | Holds | Detail |
|---|---|---|
| `'teams'` | dict[21] | records with `pulse`, `n_items`, `updated_at`, `recent` |
| `'nb'` | dict[4] | keys `'pos'`, `'neg'`, `'n_pos'`, `'n_neg'` |
| `'pending'` | list[258] | records with `club`, `sa_round`, `words` |
| `'seen'` | list[2000] | ['https://www.corrieredellosport.it/news/calcio/serie-a/2026/09/05-15… |
| `'generated_at'` | str | `'2026-12-09T17:45:06.488226+00:00'` |
| `'labeled_this_run'` | int | `0` |

### `data/fantacalcio/tracker.json`

The season tracker: round by round, settable against hindsight.

- **Size:** 96.4 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/betting/auto_settle.py`, `scripts/data/live_monitor.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/xi_advisor.py`, `web/app.py`
- **Top level:** a dict of 10 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:04.157167+00:00'` |
| `'season'` | str | `'2026-27'` |
| `'source'` | str | `'saved'` |
| `'roster_n'` | int | `25` |
| `'spent'` | int | `353` |
| `'rounds_played'` | int | `14` |
| `'totals'` | dict[2] | keys `'settable'`, `'hindsight'` |
| `'average'` | dict[2] | keys `'settable'`, `'hindsight'` |
| `'rounds'` | list[14] | records with `round`, `settable`, `hindsight` |
| `'players'` | list[23] | records with `nome`, `R`, `team`, `starts`, `points`, `rounds`, `prior_level`, `live_level`, `delta`, `n_rounds`, `live_voto` |

### `data/fantacalcio/tracker_heartbeat.json`

The fanta-tracker job's heartbeat.

- **Size:** 81 B · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/tracker.py`, `scripts/pipeline/monitor.py`, `web/app.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'ran_at'` | str | `'2026-12-09T17:45:06.571603+00:00'` |
| `'ok'` | bool | `True` |
| `'error'` | null | `None` |

### `data/fantacalcio/trades.json`

Trade ideas (`trades.py`).

- **Size:** 1.2 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/trades.py`, `web/app.py`
- **Top level:** a dict of 4 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:06.569653+00:00'` |
| `'my_team'` | str | `'Whisky Palermo'` |
| `'windows'` | list[1] | records with `rival`, `give`, `give_R`, `give_score`, `get`, `get_R`, `get_score`, `my_gain`, `their_gain` |
| `'strengths'` | list[10] | records with `team`, `strength`, `module`, `me` |

### `data/fantacalcio/xi_advice.json`

The XI advisor's line-up for the next round, with its reasons.

- **Size:** 15.7 KB · **Written:** 2026-12-09 12:45
- **Named in code by:** `scripts/fantacalcio/lineup_check.py`, `scripts/fantacalcio/pred_ledger.py`, `scripts/fantacalcio/tracker.py`, `scripts/fantacalcio/xi_advisor.py`, `scripts/pipeline/monitor.py`, `scripts/pipeline/telegram_bot.py`, `web/app.py`, `web/fanta_page.py`
- **Top level:** a dict of 18 keys

| Key | Holds | Detail |
|---|---|---|
| `'generated_at'` | str | `'2026-12-09T17:45:05.176461+00:00'` |
| `'round'` | int | `15` |
| `'source'` | str | `'saved'` |
| `'first_kickoff'` | int | `1797018300` |
| `'feed_ages'` | dict[4] | keys `'probabili_h'`, `'indisponibili_h'`, `'sosfanta_h'`, `'scorer_h'` |
| `'module'` | str | `'4-3-3'` |
| `'total'` | float | `61.95` |
| `'bench_ev'` | float | `4.94` |
| `'exp_total'` | float | `66.89` |
| `'xi_sd'` | float | `5.63` |
| `'modifier'` | float | `1.0` |
| `'xi'` | list[11] | records with `id`, `nome`, `R`, `team`, `level`, `level_src`, `voto`, `p_play`, `p_play_src`, `sd`, `voto_sd`, `n_rounds`, `n_level`, `rest_d` (+13 more) |
| `'bench'` | list[9] | records with `id`, `nome`, `R`, `team`, `level`, `level_src`, `voto`, `p_play`, `p_play_src`, `sd`, `voto_sd`, `n_rounds`, `n_level`, `rest_d` (+12 more) |
| `'tribuna'` | list[5] | records with `id`, `nome`, `R`, `team`, `level`, `level_src`, `voto`, `p_play`, `p_play_src`, `sd`, `voto_sd`, `n_rounds`, `n_level`, `rest_d` (+11 more) |
| `'risky'` | list[0] | empty |
| `'unavailable'` | list[0] | empty |
| `'p_cs'` | float | `0.142` |
| `'pin'` | dict[3] | keys `'status'`, `'pinned_at'`, `'swaps'` |

### `data/fantacalcio/xi_notify_state.json`

Which line-up cards were already sent.

- **Size:** 1.6 KB · **Written:** 2026-12-05 18:19
- **Named in code by:** `scripts/fantacalcio/lineup_check.py`, `scripts/fantacalcio/tracker.py`, `web/app.py`
- **Top level:** a dict of 9 keys

| Key | Holds | Detail |
|---|---|---|
| `'round'` | int | `14` |
| `'sent_at'` | str | `'2026-12-05T15:40:50.358162+00:00'` |
| `'final_checked'` | bool | `True` |
| `'advice'` | dict[4] | keys `'module'`, `'xi'`, `'bench'`, `'vs'` |
| `'risk_alerts'` | dict[8] | keys `'Simeone\|mercato-out'`, `'Skorupski\|infortunio'`, `'Gonzalez N.\|mercato-out'`, `'Dimarco\|infortunio'`, `'Simeone\|infortunio'`, `'Rodriguez Je.\|mercato-out'`, `'Adams A.\|infortunio'`, `'Isaksen\|infortunio'` |
| `'digest_round'` | int | `14` |
| `'p_win'` | dict[1] | keys `'Hunger Games'` |
| `'shot_reminder'` | int | `14` |
| `'official_sig'` | str | `'{"bench": ["Odenthal", "Amey", "Pieragnolo", "Gonzalez N.", "Lontani…` |

### `data/fantacalcio/xi_pin.json`

A line-up choice pinned by hand over the advisor's.

- **Size:** 570 B · **Written:** 2026-12-07 18:30
- **Named in code by:** `scripts/fantacalcio/xi_advisor.py`
- **Top level:** a dict of 8 keys

| Key | Holds | Detail |
|---|---|---|
| `'round'` | int | `15` |
| `'pinned_at'` | str | `'2026-12-07T23:30:11.216425+00:00'` |
| `'first_kickoff'` | int | `1797018300` |
| `'module'` | str | `'4-3-3'` |
| `'xi'` | list[11] | [133, 254, 5675, 4952] |
| `'xi_names'` | dict[11] | keys `'133'`, `'254'`, `'5675'`, `'4952'`, `'554'`, `'6398'`, `'7551'`, `'5687'` … |
| `'bench'` | list[9] | [2815, 7154, 7156, 5424] |
| `'risky'` | list[0] | empty |

## Audit: `data/cache/`

### `data/cache/espn_results.json`

The results fetcher's cache of ESPN's scoreboard.

- **Size:** 3.7 KB · **Written:** 2026-12-07 16:48
- **Named in code by:** `scripts/data/results_fetcher.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'days'` | dict[3] | records with `events`, `waiting`, `asked_at` |

### `data/cache/odds_h2h+totals_b9f62f1e95c8.json`

The Odds API's last answer for the bulk markets (1X2, totals), kept `CACHE_DURATION_MINUTES` so a second run inside the hour spends no credit (`odds_fetcher._get_cache_path`; one file per league and market list).

- **Size:** 165.4 KB · **Written:** 2026-12-07 14:30
- **Named in code by:** nothing by this name (a name put together at run time is not found by a text search; ask before deleting)
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'cached_at'` | str | `'2026-12-07T19:30:17.452664+00:00'` |
| `'market'` | str | `'h2h,totals'` |
| `'data'` | list[22] | records with `id`, `sport_key`, `sport_title`, `commence_time`, `home_team`, `away_team`, `bookmakers` |

### `data/cache/odds_lean_state.json`

What the lean odds profile has already spent on today: the day of the one bulk call and the captures taken per kickoff slot (`odds_fetcher.LEAN_STATE_FILE`).

- **Size:** 240 B · **Written:** 2026-12-07 14:30
- **Named in code by:** `scripts/data/odds_fetcher.py`
- **Top level:** a dict of 2 keys

| Key | Holds | Detail |
|---|---|---|
| `'bulk_day'` | dict[1] | keys `'serie_a'` |
| `'capture'` | dict[1] | keys `'serie_a'` |

### `data/cache/odds/fd_fixtures.json`

football-data.co.uk's free fixtures file as last downloaded, with its `Last-Modified`.

- **Size:** 45.8 KB · **Written:** 2026-12-07 08:00
- **Named in code by:** `scripts/data/fd_fixture_odds.py`
- **Top level:** a dict of 3 keys

| Key | Holds | Detail |
|---|---|---|
| `'text'` | str | `"Div,Date,Time,HomeTeam,AwayTeam,Referee,B365H,B365D,B365A,BFDH,BFDD,…` |
| `'fetched_at'` | str | `'2026-12-07T13:00:05.365979+00:00'` |
| `'last_modified'` | str | `'2026-12-04T14:39:27+00:00'` |

## Audit: files at the root of `data/`

### `data/.pipeline_recovery_dedup.json`

The monitor's memory of recoveries already announced.

- **Size:** 56 B · **Written:** 2026-12-04 22:26
- **Named in code by:** `scripts/pipeline/monitor.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'last_attempt'` | str | `'2026-12-05T03:26:19.059868+00:00'` |

### `data/.telegram_conversation.json`

The Telegram chat's last twenty entries (questions, tool calls and results, answers), kept so a restart does not lose the thread; /clear empties it.

- **Size:** 15.5 KB · **Written:** 2026-12-07 12:10
- **Named in code by:** `scripts/pipeline/telegram_bot.py`
- **Top level:** a list of 14
- **A record's fields:** `role`, `content`

### `data/.telegram_keyboard.json`

Which keyboard layout the Telegram chat was last sent: the keyboard goes out once per layout, and again on /start or /help.

- **Size:** 462 B · **Written:** 2026-12-07 12:09
- **Named in code by:** `scripts/pipeline/telegram_bot.py`
- **Top level:** a dict of 1 keys

| Key | Holds | Detail |
|---|---|---|
| `'633060326'` | str | `'{"input_field_placeholder": "Ask about a team, a player or a match",…` |

### `data/api_usage.json`

The Odds API's credit ledger: real credits by day and month (from the response headers), the last calls, what is left on the plan (`scripts/data/odds_fetcher.track_api_call`). The plan's stops read it; nothing else writes it.

- **Size:** 37.9 KB · **Written:** 2026-12-09 15:12
- **Named in code by:** `scripts/data/odds_fetcher.py`, `scripts/pipeline/monitor.py`, `web/advisor.py`
- **Top level:** a dict of 11 keys

| Key | Holds | Detail |
|---|---|---|
| `'total_calls'` | int | `12` |
| `'request_count'` | int | `3053` |
| `'daily_calls'` | dict[3] | keys `'2026-12-07'`, `'2026-12-08'`, `'2026-12-09'` |
| `'monthly_calls'` | dict[1] | keys `'2026-12'` |
| `'undercount_events'` | int | `0` |
| `'last_call'` | str | `'2026-12-09T20:12:32.991450+00:00'` |
| `'remaining_credits'` | int | `485` |
| `'history'` | list[200] | records with `timestamp`, `endpoint`, `credits_used`, `estimated`, `remaining` |
| `'remaining_at'` | str | `'2026-12-09T20:12:32.991450+00:00'` |
| `'api_used'` | int | `15` |
| `'api_used_at'` | str | `'2026-12-09T20:12:32.991450+00:00'` |

### `data/notification_history.jsonl`

Every notification sent (the macOS body, not the Telegram HTML).

- **Size:** 25.7 KB · **Written:** 2026-12-09 14:53
- **Named in code by:** `scripts/pipeline/notify.py`
- **Lines:** 86
- **The last line's fields:** `timestamp`, `title`, `message`, `level`, `category`, `channels`

### `data/notification_preferences.json`

The notification settings a person chose on /system (channels, categories, quiet hours, mute); the code's defaults when absent.

- **Size:** 547 B · **Written:** 2026-12-07 09:56
- **Named in code by:** `scripts/pipeline/notify.py`
- **Top level:** a dict of 5 keys

| Key | Holds | Detail |
|---|---|---|
| `'channels'` | dict[2] | keys `'macos'`, `'telegram'` |
| `'categories'` | dict[5] | records with `macos`, `telegram` |
| `'quiet_hours'` | dict[3] | keys `'enabled'`, `'start'`, `'end'` |
| `'mute_all'` | bool | `False` |
| `'sound'` | str | `'Basso'` |

### `data/pipeline_state.json`

The pipeline's running state: what was predicted and settled, last fetches, the live loop's requests.

- **Size:** 7.9 KB · **Written:** 2026-12-09 08:04
- **Named in code by:** `scraper/sofascore_client.py`, `scripts/betting/inplay.py`, `scripts/data/live_monitor.py`, `scripts/data/odds_fetcher.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/monitor.py`, `scripts/pipeline/notify.py`, `scripts/pipeline/pipeline_state.py` (+4 more)
- **Top level:** a dict of 13 keys

| Key | Holds | Detail |
|---|---|---|
| `'last_run'` | str | `'2026-12-09T13:04:49.862513+00:00'` |
| `'last_odds_fetch'` | str | `'2026-12-07T19:30:17.494951+00:00'` |
| `'last_results_fetch'` | str | `'2026-12-07T12:12:21.205737+00:00'` |
| `'last_features_rebuild'` | null | `None` |
| `'predicted_matches'` | list[154] | ['Atalanta vs Bologna_2026-05-17', 'Atalanta vs Cagliari_2026-09-12',… |
| `'settled_matches'` | list[61] | ['Atalanta vs Juventus_2026-04-11', 'Atalanta vs Napoli_2026-02-22', … |
| `'last_predictions_hash'` | null | `None` |
| `'last_run_status'` | str | `'success'` |
| `'live_poll_interval'` | int | `120` |
| `'sofascore_api_blocked_until'` | float | `1788736336.2500217` |
| `'live_fast_interval'` | int | `3` |
| `'inplay_pings'` | str | `'off'` |
| `'last_odds_source'` | str | `'the-odds-api.com'` |

## Audit: folders counted, not walked

| Folder | Files | Size | Newest | What |
|---|---|---|---|---|
| `data/betting/archive/` | 26 | 1.2 MB | `parlay_stats.json` (2026-12-06) | kept copies of what a deleted or replaced writer left |
| `data/betting/legacy/` | 5 | 43.9 KB | `bet_history.json` (2026-02-13) | kept copies of what a deleted or replaced writer left |
| `data/external/desks/fantacalcio/` | 8 | 59.2 KB | `20261209180344.json.gz` (2026-12-09) | fantacalcio.it's probable line-ups, one gzip per reading named by the UTC time it was read (the parser's own output: a card per club with its eleven, the bench and a start % per man); kept from 2026-12-07 for the line-up predictor's measurement; `scripts/fantacalcio/probabili.py::keep_reading` |
| `data/external/desks/sosfanta/` | 7 | 42.6 KB | `20261209180344.json.gz` (2026-12-09) | SosFanta's probable line-ups, one gzip per reading (matches, each club's eleven under `starters`, a start % per name, who is out or doubtful); same writer and reader as the folder beside it |
| `data/external/espn/athletes/` | 4,350 | 4.3 MB | `3097232.json.gz` (2026-12-07) | the raw archive: one profile per player of the record |
| `data/external/espn/cups/` | 2,111 | 37.4 MB | `401915287.json.gz` (2026-12-09) | the raw archive: one gzip per match of a Serie A club OUTSIDE the league (Coppa Italia, UEFA cups, Supercoppa, friendlies), per season; `scraper/espn_archive.py --cups` |
| `data/external/espn/schedules/` | 340 | 4.9 MB | `4057.json.gz` (2026-12-08) | the raw archive: each club's calendar across all competitions, per season |
| `data/external/espn/scoreboards/` | 1,833 | 8.3 MB | `20270530.json.gz` (2026-12-08) | the raw archive: one gzip per match day (fixtures, scores, status); `scraper/espn_archive.py` |
| `data/external/espn/summaries/` | 6,221 | 144.3 MB | `401875107.json.gz` (2026-12-08) | the raw archive: one gzip per match (boxscore, rosters, key events, shots, officials) |
| `data/external/gazzetta/snapshots/` | 603 | 18.9 MB | `20260818172154.html.gz` (2026-12-09) | La Gazzetta's probable line-ups page as captured, one gzip per capture named by its UTC stamp: the live page (asked by the pipeline's line-up step, at most every 2h) and the Internet Archive's copies of earlier rounds; `scraper/gazzetta_probabili.py` |
| `data/fantacalcio/voti/` | 61 | 763.5 KB | `round_2026_27_14.parquet` (2026-12-09) | published fantavoti, one file per round |
| `data/feedback/archive/` | 8 | 245.7 KB | `lessons.json` (2026-12-05) | kept copies of what a deleted or replaced writer left |
| `data/models/universal/archive/` | 150 | 17.4 MB | `feature_quantiles.json` (2026-12-08) | the served models as they stood before each retrain (`weekly_retrain`; what `--rollback` restores), and the last files of deleted models |
| `data/monitoring/archive/` | 30 | 2.2 MB | `cycle_20260831_060019.json` (2026-08-31) | kept copies of what a deleted or replaced writer left |
| `data/odds_snapshots/` | 74 | 1.3 MB | `extra_20261209_080003.json` (2026-12-09) | tagged odds captures (opening, T-6h, T-3h, closing), one file per capture |
| `data/upcoming/archive/` | 11 | 865.5 KB | `market_intelligence.json` (2026-12-06) | kept copies of what a deleted or replaced writer left |

## Audit: model files

| File | Size | Written |
|---|---|---|
| `data/models/universal/catboost_no_odds.cbm` | 288.7 KB | 2026-12-08 04:03 |
| `data/models/universal/over_under/candidate/ou_1_5_catboost_candidate.cbm` | 126.2 KB | 2026-12-08 04:06 |
| `data/models/universal/over_under/candidate/ou_2_5_catboost_candidate.cbm` | 103.6 KB | 2026-12-06 18:14 |
| `data/models/universal/over_under/ou_1_5_catboost_latest.cbm` | 117.2 KB | 2026-12-06 18:13 |
| `data/models/universal/over_under/ou_2_5_catboost_latest.cbm` | 81.1 KB | 2026-12-08 04:08 |
| `data/models/universal/over_under/prev/ou_1_5_catboost_prev.cbm` | 118.2 KB | 2026-12-05 17:36 |
| `data/models/universal/over_under/prev/ou_2_5_catboost_prev.cbm` | 59.5 KB | 2026-12-06 12:31 |
| `data/models/universal/xg_away.cbm` | 285.5 KB | 2026-12-08 04:05 |
| `data/models/universal/xg_home.cbm` | 330.7 KB | 2026-12-08 04:05 |

## Audit: backups a repair left beside a file

| File | Size | Written |
|---|---|---|
| `data/betting/bankroll.json.pre-reconcile` | 54 B | 2026-04-28 12:03 |
| `data/betting/bet_journal.json.pre-clv-repair-20261205` | 183.9 KB | 2026-12-05 14:06 |
| `data/betting/bet_journal.json.pre-settle` | 173.3 KB | 2026-04-27 14:21 |
| `data/betting/bet_journal.json.pre-settle-20260824` | 177.6 KB | 2026-08-24 18:33 |
| `data/betting/history.json.pre-append` | 74.0 KB | 2026-04-27 11:47 |
| `data/models/universal/catboost_no_odds.cbm.bak` | 675.8 KB | 2026-12-06 18:12 |
| `data/parsed/matches.parquet.pre-xg-follow-20261206` | 504.7 KB | 2026-12-06 18:02 |

*Not audited (locks, logs, spreadsheets and the like): 1 `.html`, 1 `.last_health_alert`, 6 `.lock`, 1 `.log`, 1 `.pid`, 5 `.xlsx`.*

<!-- audit:end -->

---

## Fantacalcio (`data/fantacalcio/`)

Auction and season-scoring data for the private Fantacalcio league. Independent of the
betting pipeline — nothing here feeds `features_*.parquet` or any model.

| File | Written by | What it is |
|---|---|---|
| `listone_2026_2027.xlsx` | manual download | Official listone. `Id` is the fantacalcio player id and is the join key for everything below. |
| `auction_board.json` | `scripts/fantacalcio/build_auction_board.py` | Projections, prices, walk-away caps, fallback chains. Served by `/fantacalcio`. |
| `backtest_*.csv` | `scripts/fantacalcio/backtest.py` | Walk-forward validation of the projection over eight past auctions. |
| `voti/stats_{season}.parquet` | `scripts/fantacalcio/voti.py` | Season-aggregate media voto / fantamedia per player. |
| `voti/round_{season}_{rr}.parquet` | `scripts/fantacalcio/live_scores.py` | **Per-round voti.** One row per player who appeared: `pid, slug, team, role, voto, cards, bonus, fantavoto, played`. |
| `my_team.json` | `scripts/fantacalcio/import_rosters.py` (since 2026-09-02; previously `POST /api/fantacalcio/my-team`) | The squad actually won at auction (budget 500). Derived from the league export below; re-import overwrites it. |
| `league_rosters_source.xlsx` | manual download (Leghe "Rose" export) | All 10 league squads, 3-column blocks. Drop a fresh one + re-run the importer after any trade. |
| `league_rosters.json` | `scripts/fantacalcio/import_rosters.py` | All 10 squads matched to board ids, spent/unmatched per team. Served by `/api/fantacalcio/league`. |
| `tracker.json` | `scripts/fantacalcio/tracker.py` | Per-round scores for that squad. Rebuilt on demand by `/api/fantacalcio/tracker` when the roster moves or the file is >6h old. |
| `xi_advice.json` | `scripts/fantacalcio/xi_advisor.py` | Who to field next giornata: module + XI + bench (the league's 9 ordered slots: 1P/3D/3C/2A) + tribuna, from live levels x fixture terms x p_play. Priors for vote-less players follow `_board_priors`: auction model (season_points/mv_hat) > real latest-season record shrunk by LEVEL_K (e.g. David 6.33/30g) > 6.0 floor — never a bare 6.0 when history exists. Rebuilt on demand by `/api/fantacalcio/xi-advisor` when roster/tracker move or >6h old. |
| `indisponibili.json` | `scripts/fantacalcio/probabili.fetch_indisponibili` | Per-club injured/suspended lists from fantacalcio.it/indisponibili-serie-a (names only, no pids — matched by accent-folded surname WITHIN the club, ambiguity fails open). 6h TTL, stale-on-failure, sentinel >=15 clubs incl. Inter. Default for an injured row is OUT (specimen 2026-09-02: 42/43 were hard outs); doubt needs an explicit this-round-hope marker. Drives p_play for players the probabili page does not list: squalificato 0.02, infortunato 0.05, dubbio cap 0.35; title-bound news risk hits are the weakest tier (cap 0.60, never zeroes). Hierarchy: probabili listing (pid-exact fresh) always wins, the injury then rides along as `avail_note`. Every tier labels `p_play_src`, so pred_ledger grades each source against who actually got a voto (the refit path). |
| `tracker_heartbeat.json` | `scripts/fantacalcio/tracker._write_heartbeat` | Liveness stamp written on EVERY tracker run (`ran_at`, `ok`, `error` — a push failure lands in `error` with `ok: true`). `monitor.check_fantacalcio_health` alarms on absence (>30h CRITICAL — job runs 4×/day), on `ok: false`, and — only when `xi_advice.first_kickoff` is within 10 days — on probabili/indisponibili `fetched_at` older than 30h (the caches serve stale-forever on failure by design, so this check is their only alarm; off-season staleness is legitimate and ignored). |
| `probabili.json` | `scripts/fantacalcio/probabili.py` | Probable lineups from fantacalcio.it (starters/reserves/ballot pcts per pid + since 2026-09-02 the page's own per-player titolarità bar, `pct` — verified live: 479/479 players, starters 55–90, reserves 1–60). 6h-TTL cache; on fetch/schema failure the last good cache is served. p_play ladder: ballottaggio pct > titolarità bar (src `titolarita`) > flat P_STARTER/P_RESERVE fallback > model. NOTE: the bar measures P(starts), which understates a regular sub's P(voto) — the ledger's per-src buckets are the refit path. |
| *(consumes)* `data/upcoming/confirmed_lineups.json` | `scripts/fantacalcio/lineup_check.py` (reader; writer is the betting pipeline's `lineup_fetch` stage, T-55) | Official XIs at T-60: the scheduler's lineup_fetch hook calls `run_official_lineup_check()` — accent-folded token-suffix name matching (initial-aware: "Gaspar K." ↔ "Kialonda Gaspar") scoped per club, uniqueness both sides, ambiguity fails open; p_play overrides 0.97 titolare / 0.15 panchina / 0.03 escluso (`official_out` only when ≥70% of the club's board rows matched — a rename must not read as an exclusion). Sources labeled `official_xi/official_bench/official_out` for pred_ledger. Rebuilds xi_advice and pushes a 🚨 diff only while the league deadline (round's first kickoff) is still open; feed older than 3h is refused. |
| `calendar_coppa_del_nonno.xlsx` / `calendar_hunger_games.xlsx` | manual download (Leghe calendar exports) | Both competitions' full schedules. Re-import: `python3 -m scripts.fantacalcio.import_rosters --calendars`. |
| `league_schedule.json` | `scripts/fantacalcio/import_rosters.py --calendars` | Parsed calendars: CDN 10 group rounds (gironi A/B, SA 3..29, Riposa rows), HG 36 rounds (SA 3..38). Name-validated parse (never positional — score cells fill in as rounds play). |
| `team_pulse.json` | `scripts/fantacalcio/team_pulse.py` (tracker job) | Press pulse per club: Italian-lexicon headline scores with 7d half-life decay + a Naive Bayes that trains on each settled round's result (headlines parked per (club, sa_round), win/loss-labeled; NB blended in by evidence volume). Zero paid API (the anti-Groq design). Served by `/api/fantacalcio/team-pulse`. |
| board `mercato_synced_at` + `sync_mercato` | `scripts/fantacalcio/import_rosters.sync_mercato` (tracker job, weekly TTL) | Reconciles auction_board.json against the LIVE fantacalcio.it quotazioni page: placeholder-pid adoption (auction-time 99xxx ids -> real pids, auction priors kept), intra-SA club moves (`team_listone` preserves the original), status verification, new-arrival rows. Deliberately NEVER marks departures: the quotazioni page keeps rows of players who left Serie A (measured 2026-09-02 — Di Gregorio still listed under JUV a week after Bournemouth), so DEPARTED belongs to the wiki-transfers pass alone: `_mark_departures` (same job) name-matches wiki_transfers rows (last-name token + from_club[:5], latest move) whose to_club is outside the live SA club set — BUT a pid on the current probabili page refutes ANY departure mark (pid-exact + fresh beats name-matched; restored 8 false marks incl. MW3 starters Mandas/Oyono A. on 2026-09-02). |
| `trades.json` | `scripts/fantacalcio/trades.build_trades` (tracker job) | Trade windows: best swap per (rival, my-role -> their-role) where the EXACT best-XI delta is positive on BOTH sides (cheap starter-line prefilter, then team_strength both ways), plus a full team-strength table. Offer evaluator: `python3 -m scripts.fantacalcio.trades --offer --give "X" --get "Y,Z"`. Served by `/api/fantacalcio/trades`. |
| `league_standings.json` | `scripts/fantacalcio/tracker._standings_from_schedule` (tracker job) | Real H2H tables per competition from the calendar exports' score cells (the Leghe page 404s anonymously — probed 2026-09-02). A fixture counts only when its score cell matches N-N, so unplayed/unknown shapes yield an empty table, never a wrong one. Refresh path: re-drop the two calendar xlsx + `--calendars` after each giornata. Served by `/api/fantacalcio/standings`. |
| `svincolati.json` | `scripts/fantacalcio/xi_advisor.build_svincolati` (tracker job) | Free-agent radar: the unowned half of the listone enriched with the same machinery as any roster (live levels, probabili, discipline), ranked by p_play x level per role; `upgrade_over` names my weakest same-role player on the SAME score basis (never raw level vs prior). Served by `/api/fantacalcio/svincolati`. |
| `rivals.json` | `scripts/fantacalcio/xi_advisor.build_rivals` (tracker job) | + since 2026-09-02: `next_opponents` per competition from league_schedule.json, per-rival future `meetings`, each rival's predicted `xi`, congestion flags both sides. Rival matrix: every league team's expected XI total (their roster through the SAME advise machinery, incl. their defense modifier; since 2026-09-02 restricted to that rival's OBSERVED module repertoire when rival_modules.json holds any — `module_src`: osservato/stimato) + my P(win) per opponent (normal approx, per-player sd measured on 2 seasons of voti, split-half r=0.47) + risk-tilted alternative XI when it gains ≥1pp. Calendar-free: covers both competitions (Coppa Del Nonno groups + Hunger Games). Served by `/api/fantacalcio/rivals`. |
| `rival_modules.json` | `scripts/fantacalcio/xi_advisor.record_fielded` | Per-rival ledger of ACTUALLY fielded modules `{team: [{round, module, at}]}`. Fed three ways: Telegram screenshot of the Leghe formation page (bot vision auto-records via the `Modulo avversario osservato: <squadra> <modulo>` reply convention), `python3 -m scripts.fantacalcio.xi_advisor --fielded "Team=4-4-2" [--round N]`, or telling Claude in-session. `_observed_modules` returns the repertoire most-recent-first; build_rivals restricts each rival's advise() to it (full-MODULES fallback if the observed set can't field an XI). |
| `pred_ledger.json` | `scripts/fantacalcio/pred_ledger.py` | Predicted-vs-actual loop: per-giornata forecast frozen EX-ANTE at first kickoff (post-kickoff writes refused), reconciled vs the round voti parquet after a 4-day grace, per-player err_fv + play Brier + per-source p_play calibration. Since 2026-09-04 the loop CLOSES: `frozen_entry` serves the stored forecast as the advice mid-round (no remaining-fixture churn), and `exp_bias()` writes the shrunk per-role error correction (n/(n+60), cap ±0.5) back into the next round's exp via `_apply_exp_bias` — self-arming, no manual refit. Served by `/api/fantacalcio/pred-ledger`. |
| `news.json` | `scripts/fantacalcio/news.py` | Player headlines from Gazzetta/CorSport/Tuttosport RSS, surname-matched to the 25-man roster. 14-day accumulator, dedup by link. Display-only (`/api/fantacalcio/news`); refreshed by the tracker job. |
| `player_rates.json` | `scripts/fantacalcio/player_rates.py` | Per-player xg90/ast90 from the record's `player_match_stats` — **xG-era rows only (2022-23+)**: pre-era xG is 0%-filled, and mixing it in as zeros deflated every prior 4× (measured 2026-09-04); within the era NaN xg == "no shots" (0 goals across 18,496 NaN rows) so it imputes 0. Shrunk 900 pseudo-min toward league mean + era moment-match multipliers (c≈0.98/0.99). Gated BEFORE wiring: held-out 2025-26+ walk-forward P(goal) skill +0.073, P(assist) +0.020. Watermark cache (`source_mtime`), rebuilds when the parquet moves. Feeds `_apply_rates`: ⚽/🅰 percentages everywhere + the role-mean-relative rate tilt (fades LEVEL_K/(LEVEL_K+n_level), cap ±0.35, never on market-priced players). Cards were measured the same day and REJECTED (skill +0.018 < 0.02, tails miscalibrated) — don't re-run. |
| `round_context.json` | `scripts/fantacalcio/xi_advisor.build_round_context` (tracker job) | Hub→fanta bridge: for every fixture of the advice round (played included), the main prediction system's card from `data/upcoming/predictions.json` — 1X2 probs, xG, draw score, confidence, market presence — plus which of MY players are exposed. Row-level league gate (the 2026-08-27 leak class). Attached to the `/api/fantacalcio/xi-advisor` payload when rounds match; rendered as the per-game strip on `/fantacalcio`. |

### Per-round voti — parsing facts that are not on the rules page

These were established by reconciling 936 of 942 published fantavoti in round 1 of
2025-26, not by reading documentation. Each one is a silent wrong answer if missed:

- **`data-value="55"` is the senza-voto sentinel**, not a rating. Whole ratings render bare
  (`6` = 6.0) and halves carry a comma (`6,5`). The count matches the sv total exactly in
  every round checked (33/33, 36/36, 33/33). The parser rejects anything outside `[0,10]`
  rather than special-casing the literal.
- **"Player of the match" is a bonus column worth ZERO.** Weighting it +1 is wrong for the
  nine players a round who get it.
- **Cards are not bonus columns.** They live in the grade span's class
  (`player-grade yellow-card`), so a `player-bonus`-only parser misses every booking.
  Yellow −0.5, red −1.0.
- **The fantavoto must not be range-guarded** — it legitimately exceeds 10 and can go
  negative. The `[0,10]` guard applies to the *voto* alone.
- **Three `.pill` blocks per player are three independent voti providers** and they
  genuinely disagree (143 of 314 rows in round 1). `LIST_DEFAULT = 0` is Fantacalcio
  Italia, which is what FantaLeghe uses.
- **A round that parses <100 rows is treated as NOT PLAYED.** An unplayed round and a
  broken selector both return HTTP 200 with zero rows; only one is benign, so
  `played_rounds()` stops at the first empty round rather than scanning past it.

### Season scoring

`tracker.py` reports two numbers per round and the gap between them is the point:
`settable` is the eleven that could actually have been fielded (module and XI chosen from
the projection *before* kickoff, then up to three same-role substitutions for starters with
no voto), and `hindsight` is the best eleven the roster could have produced knowing every
result. The ceiling is unattainable by construction; reporting it as "my score" would be a
lie, which is why both are computed and the page labels them.

The modificatore di difesa is scored on the **raw voto** of the keeper plus the best three
fielded defenders, using the same table and voto d'ufficio the auction board priced with. A
three-defender module forfeits it entirely, so the module search compares four- and
three-defender shapes on total points *including* the modifier.

### Pick engine artifacts (2026-09-05)

| File | Writer | Shape | Notes |
|---|---|---|---|
| `data/upcoming/picks.json` | `scripts/betting/picks.build_picks` (via `save_bet_slip`, morning dry + T-30) | `{generated_at, league, band, counts{VALUE,LEAN,NO_EDGE}, n_journaled, picks[{match, date, kickoff_utc, label, stage?, pick, lean?, alternatives[3], most_probable?, reason, n_rows, n_priced, n_positive, n_overconfident, n_longshot_edges, journaled_bet_id?, prices_fetched_at}]}` | Read by Telegram `/picks`, `/api/dashboard` (`pick`), `/api/match-markets` (`pick`). VALUE copied from the slip, never recomputed. |
| `data/upcoming/pick_markets_raw.json` | `odds_fetcher.fetch_pick_markets` (the T-30 commit slot always; on a plan that affords them, `lean_pick_plan`, also the closing slot and one early look at T-3h; on the full profile the T-6h/T-3h stages and every pre-kickoff cycle; an event is asked again after 45 min, 10 at the closing slot, 120 for the early look; never once it has kicked off) | `{fetched_at, league, events{<odds_api_event_id>: {home, away, home_raw, away_raw, commence, fetched_at (when that answer came back), stage (commit / closing / early: the capture that bought it), bookmakers[{title, markets[{key, outcomes[{name, description, point, price}]}]}]}}}` | RAW outcome naming kept verbatim (team names in `h2h_h1`, `Juventus/Draw` in HT/FT, `Juventus:1\|AC Milan:0` in correct score, full player names in `description`). One credit per market and region: `PICK_EVENT_MARKETS` (10) on the full profile, `LEAN_PICK_MARKETS` (9) on the free plan, `WIDE_PICK_MARKETS` (13) on a lean plan that affords them. An event is dropped 21 days after its kickoff (`PICK_STORE_KEEP_DAYS`; every capture is kept in `data/odds_snapshots/pick_markets_<ts>.json.gz`); a pairing's stored prices are its newest fixture's (`picks._pick_event_for`). |
| `data/betting/picks_journal.json` | `picks.journal_lean` (T-30 only, kickoff ≤ 3h; headline + best exotic + every in-band row of the whole ranked list, one line per outcome family (`picks.outcome_family`), dedup per market+date) | bet_journal schema + `extra{bet_type, player, team, source, tier, side, line, lineup, start_pct}`; `market` = Odds API key, `selection` embeds the player; `sharp_implied_prob` is null (1/odds of the placed price made every CLV a fake 0.0 until 2026-09-05); `closing_odds` set by the grader from the feed's last price | Flat €10 paper. Settled by `picks.settle_picks` from auto_settle; `picks.picks_record()` = per-market ROI/CLV bar. Never touches bankroll/history. |
| `data/betting/priced_rows.parquet` | `priced_rows.record` (from `picks.build_picks(journal=True)`: T-30, fixtures with kickoff inside 3h and still ahead) and `priced_rows.grade_pending` (the settlement job, after `settle_picks`); one writer under `.priced_rows.lock` | One row per fixture + price key + player (`row_key`). identity: `row_key`, `fixture_id`, `match`, `date`, `kickoff_utc`, `league`, `home_team`, `away_team`; the bet: `group`, `bet_type`, `selection`, `side`, `line`, `player`, `team`, `family`; the price key: `market`, `price_selection`, `price_point`, `price_player`; the model: `model_prob`, `push_prob`, `tier`, `skill`, `source`, `basis`, `role`, `lineup`, `start_pct`, `start_prob`, `thin_history`, `model_stamp`; the price: `odds`, `book`, `n_books`, `avg_odds`, `other_odds`, `fair_prob`, `edge_pct`, `rank`, `in_band`, `overconfident`, `longshot`, `thin`, `priced_at`, `price_source`, `takeable`, `why_not_takeable`; captures: `first_odds`, `first_priced_at`, `first_recorded_at`, `recorded_at`, `n_captures`, `superseded`; the grade: `status`, `actual`, `result_score`, `graded_at`, `closing_odds`, `closing_priced_at`, `closing_checked_at` | **Every row the pick engine priced, not a record of bets** (the journal is) and not a scanner (nothing is priced here). A later run before kickoff replaces the fixture's rows and keeps each key's first price; a key the newest run did not price is kept with `superseded` true and is in no count; rows of a started match are frozen. `fair_prob` / `other_odds` exist only where the feed quotes both sides (player lines are one-sided: null). `model_prob` is the probability of winning, `push_prob` of a refund; `edge_pct` = `model_prob`·`odds` + `push_prob` − 1 as `picks.annotate_rows` computed it. `status` pending / won / lost / push / void by `picks.SettlingRun` (the pick journal's grader); `actual` is the count or score it was graded on. `closing_odds` only from a capture later than the row's own and before kickoff (a row priced once has none). `model_stamp` is the fit that made the number: on a player row the learned model priced (`basis` `model`), the `trained_at` of the fit in use (`player_model.read_pointer`, the pointer the gates are held to); null on every other row until its model stamps its rows. `thin_history` is the model's own flag on a player row (scored among men with a short record), null on a match row. A file that cannot be read raises `PricedRowsUnreadable` and is never written over. |
| `data/betting/priced_rows_report.json` | `priced_rows.write_report` (after a settlement that graded a row; `python -m scripts.betting.priced_rows --report`) | `{generated_at, table{rows, fixtures, graded, fixtures_graded, pending, superseded, first_recorded_at, last_recorded_at, last_graded_at}, policies{<key>: words}, all{...}, players{...}, markets{<market key>: {all, by_tier, by_role, by_lineup, by_fit}}}`; a block = `{rows, fixtures, families, won, lost, push, void, hit_rate, mean_model_prob, vs_fair_price, vs_raw_price: {rows, fixtures, hit_rate, mean_model_prob, mean_price_prob, brier_model, brier_price, brier_z, logloss_model, logloss_price, logloss_z} or null, policies{edge_ge_0, in_band, in_band_takeable: {rows, fixtures, families, won, push, mean_odds, profit_units, roi_pct, se_pp, z, z_per_row, note}}, reliability[{from, to, rows, fixtures, mean_model_prob, hit_rate}]}` | A pure function of the table (`priced_rows.report`), kept as a file for a reader with no pandas; the Money page and `/props` compute it from the table at the request. Every z has the FIXTURE as its unit (None with one fixture). `vs_raw_price` scores the model against one over the best price, which holds the margin: not an edge. |
| `data/betting/market_promotion.json` | `market_promotion.evaluate_promotions` (after every `settle_picks`; idempotent) | `{updated_at, bar, demotion_bar, markets{<market key>: {status: paper\|promoted, since, record_from, paper{n, won, roi_pct, z (the fixture as its unit since 2026-12-14), z_per_bet, n_fixtures, profit, mean_clv_pct, n_clv}, real{...}\|null, distance, reason, snapshot, promoted_at, demoted_at}}}` | Which paper markets have earned REAL stakes (≥50 settled, ROI>0, z≥1, CLV>0 when ≥20 closing prices). A promoted market's LEAN is mirrored into `bet_journal.json` (`pipeline_status: pick:promoted`, `extra.picks_ref`, Kelly×0.5 cap 1.5%) and settled with its paper entry. Rendered by `/record` and the Monday digest. **Never hand-edit** — the gate is the product. |
| `data/pipeline/risk_check_state.json` | `scheduler._after_a_new_settlement` (the settlement job, every tick) | `{settled_at, checked_at, verdict}` | the newest real-journal `settled_at` the loss-streak card and the risk gates have been run on: they run once per settlement, whoever settled it. `verdict` (`allow_betting`, `reduce_stakes`, `stake_multiplier`, `stopped` = family -> its record) is the gates' answer at that check: the next check pushes a card only for what changed (a pause that begins, another stake level, a market family stopped or back). Delete it and they run once more on the next tick. |


### Reliability state files (added 2026-09-06)

| File | Writer | Reader | What it is |
|---|---|---|---|
| `data/monitoring/live_loop_status.json` | `scripts/data/live_monitor.py --loop` (the `com.seriea-pipeline.live-loop` launchd job) on every state change and every 15s | `web/app.py` (`/api/live`, scheduler status), `health_check.check_live_loop` | `active`, `interval`, `next_at`, `fast_interval`, `fast_at`, `has_live`, `stopped_at`, `polls`, `heartbeat` (epoch), `pid`. A heartbeat older than 180s reads as a dead loop (`alive: false`, `active` forced false). |
| `data/monitoring/service_code/<job>.json` (`web-dashboard`, `live-loop`, `telegram-bot`) | each always-on process, about once a minute (`scripts/utils/service_code.report`) | `health_check.check_services_run_the_code_on_disk` | `pid`, `started_at` (epoch, from the process table), `checked_at`, `behind` (the process's own modules that changed on disk since it began), `behind_since`, `restarts_by_itself` (launchd runs it), `ended` (`{at, pid, for: {file: mtime}}`: what the last process to end itself ended for), `not_cured` (this process is behind those very files: it does not end again), `import_error` (`{at, for, error}`: the code on disk did not import when the service was about to end, so it stays up), `uncommitted` (the changed files git holds an uncommitted change for: the service waits for the commit). A service behind and idle ends itself and is started on the code on disk once the change is committed, so `behind` is normally empty outside a work session; WARNING when it stays behind 3h with nothing uncommitted, waits for a commit for 24h, is behind and was started by hand, carries `not_cured` or `import_error`, or `checked_at` is older than 15 min. |
| `data/.telegram_restart_offset.json` | `scripts/pipeline/telegram_bot.py` when its loop ends cleanly (new code on disk, a stop signal) | the bot's next start, once (the file is removed when read) | `{offset, at}`: the bot's place in Telegram's update queue. Read only when under 300s old; with none, the bot skips the queue as before (a command is never run twice). |
| `data/.telegram_keyboard.json` | `scripts/pipeline/telegram_bot._keyboard_was_sent`, after a message that carried the keyboard was taken by Telegram | `telegram_bot._keyboard_to_send`, before every answer | `{<chat id>: <the layout as sent>}`: which keyboard layout the chat holds. The keyboard goes out once per layout (sent with every answer it opened under each one); a file that is missing or cannot be read sends it again, and so do /start and /help. |
| `data/monitoring/sofascore_cooldown.json` | `scraper/sofascore_client.py` on the first 401/403/429 from `api.sofascore.com` | every Sofascore caller through `sofascore_client.get_json`; `matchday_updater` (ingest skip) | `{tier, set_at, until_ts, minutes, reason}`; 60 min; never extended by a second denial. |
| `data/monitoring/sofascore_cooldown_www.json` | same client, `www.sofascore.com` tier (HTML pages and the `/api/v1` proxy) | nobody since 2026-12-05 (the standings scraper and the dashboard's match-page scrape were its only writers' callers; both deleted) | same shape; the two tiers are denied independently (the API-only "challenge" shape leaves www answering). |
| `data/betting/history.json` | `scripts/betting/ledger.rebuild_caches()` | nobody on the web since 2026-09-06 (`ledger.get_history_view()` derives the same view from `bet_journal.json`) | courtesy snapshot for humans; never a source of truth. |
| `pipeline_state.json` keys `live_loop_request`, `live_poll_interval`, `live_fast_interval` | `web/app.py` (`/api/live/auto-poll`, `/api/live/config`) | the live loop, on its next tick / next poll | `{"action": "start"|"stop", "at": iso}` consumed once by its timestamp; the intervals chosen on `/live`. The old `sofascore_api_blocked_until` key is dead (cooldown file replaces it). |
