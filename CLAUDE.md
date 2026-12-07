# seriea-pipeline — Serie A Betting Intelligence

Serie A only (the EPL was removed in the 2026-12 rebuild). ESPN match record → ~900 features → CatBoost models (O/U 1.5 / 2.5, 1X2, xG) → betting engine with a promotion gate → Flask dashboard and Telegram.

## 2026-12 rebuild — read this first

The system was off from 2026-09-30 (paid Odds API plan cancelled) and was rebuilt from scratch in December 2026. Anything below this section that contradicts it describes the old system.

- **Match record = ESPN, nothing else.** Sofascore (403), FotMob (401), FBref (403), worldfootball (403) and Understat (maintenance page) all refuse this machine. `scraper/espn_archive.py` keeps one raw file per match under `data/external/espn/` (scoreboards, summaries, club schedules, athlete profiles; no key); `scripts/data/build_espn_record.py` parses them into the tables everything reads. **The tables keep their old paths** (`data/external/sofascore/*.parquet`, `data/parsed/matches.parquet`) so readers did not change, but every row is `source="espn"` — do not run a Sofascore-era writer over them. Coverage: results from 2005-06 (football-data.co.uk spine), line-ups and stats from 2010-11, shot coordinates from 2012-13. xG is our own shot model (`data/models/shot_xg/`, skill 0.165 vs base rate, leave-one-season-out).
- **Daily ingest:** `python -m scripts.data.build_espn_record --refresh` (fetch what is new, parse it, fetch new players' profiles). `run_matchday_update` calls the same function for Serie A (`ESPN_RECORD_LEAGUE`); `--full` re-parses every file. A refused ESPN stops the fetch, never the build (`fetch_error` in the summary).
- **Features:** `python cli.py features` (~40 s, 8k matches × ~900 columns). `features/espn_features.py` holds the ESPN-based block (`es_*`: rolling team xG, squad xG/90, line-up mix). Upcoming fixtures are served from `data/features/upcoming_features_serie_a.parquet` (`features.build.build_upcoming_feature_rows`, the real pipeline run on the unplayed rows) — if a model input is NaN there and filled in training, that is a bug (found and fixed twice on 2026-12-05: shot families, xG models reading odds).
- **A played match is trained on the row it was served as (2026-12-04).** Found by rebuilding two played matchweeks as fixtures with every input table cut at their date and diffing against the training rows: `capacity_ratio` (the match's own attendance, in both O/U models), a league table that read same-day results, an engine replacing the pipeline row's values with its own, and a column set that changed between builds (the |r| ≥ 0.999 sample dedup; now `features.build.identical_columns`, value-for-value copies only). After the fixes the first-day matches of both hidden matchweeks reproduce every ML-safe column. The standing version is `health_check.check_served_vs_trained`: every fixture's last served row is kept (`served_rows_serie_a.parquet`) and compared with its training row once played; a WARNING names the inputs that differ. Weather is forecast when served and measured when trained, by design. Rows are compared only when built on the same results (`known_results` on the served row = played matches dated before the match's day; no calendar: a build at 21:56 in New York is match day in Rome).
- **And each model is fed its trainer's row (`health_check.check_engine_row_parity`).** The other half of the same rule: what the engine does to the pipeline row on the way to the models. The row is a `_PipelineRow` (an assignment to a value the pipeline holds does nothing; the old code put it back at the end, after every formula had read the replaced Elo), a column the pipeline holds BLANK is dropped from the engine row, and every predictor builds its matrix in `_prepare_features` with `fill_blanks_as_trained`: a blank is the number the model's own trainer wrote into one (`ml.data.blank_fill_values` runs the trainer's imputer over the frame plus one blank row; `impute_by_name` for the xG regressors). Serving had three rules of its own (frame median, 0.0-or-NaN, a table of "sensible defaults": Frosinone trained at capacity 0, served at 30,000). The check runs every served fixture through the real predictors, ~2 s, once per build (kept in `data/monitoring/engine_row_parity.json`, re-taken when the served file, frame, models or code change). **A new predictor needs a `_prepare_features` and a line in `_measure_engine_row_parity`.**
- **The 1X2 release gate is relative** (`retrain_no_odds_catboost.evaluate_gate`): against the incumbent on the same matches, or with no incumbent against the base rate on the same matches (skill ≥ 0.02, paired z ≥ 2.5) plus catastrophic floors. The fixed 1.0000 log-loss bar rejected a retrain at 1.0001 on seed noise. The log and the status print also score it against the de-vigged 1X2 price, where it trails; it places no bet.
- **Models were retrained from an empty folder on 2026-12-05** (the matchweek retrain's three trainers, see "The matchweek retrain is the three served models" below: 1X2 no-odds, xG home/away without odds inputs, O/U 1.5 / 2.5; the draw detector trained with them was deleted the same day, see below). `python scripts/diagnostics/print_model_status.py` is still the only place to read performance.
- **The bar is the price, not the base rate.** `train_over_under.market_benchmark` scores each O/U line's out-of-fold probabilities against the de-vigged pre-match market. On the 2026-12-04 retrain (1,520 matches): O/U 2.5 **loses** to the market (log-loss 0.698 vs 0.6847, z −2.89; "Over when model ≥ market + 2pp" −2.2% on 867 bets); O/U 1.5 has no price history to be measured against. Blending the model into the market adds +0.0001 (noise). **Do not read "beats naive" as an edge** — and neither line is told apart from the base rate either: on the same walk-forward rows 1.5 is ahead by 0.0008 (z 0.3) and 2.5 by 0.0035 (z 0.8). The trainer stamps that z (`cv_metrics.vs_naive_z`) and the status print reads it against 2.5 (`naive_line`); the naive beside the CV numbers is the trainer's same-row one (the whole-sample one printed 0.6921 beside a model whose honest naive was 0.7014).
- **So the incumbents are on PAPER (rung zero, `market_promotion.price_evidence`).** O/U Over 1.5 / 2.5 stake real money only when the trainer's benchmark says `beats_market` or the market's paper record since go-live (2026-12-05, `INCUMBENT_LIVE_FROM`) clears `PROMOTION_BAR`. `evaluate_promotions` writes `real_stakes` / `real_stakes_reason` per incumbent; no evaluated state = paper. The half/full stake ladder described further down applies only above this rung. A flip pushes a Telegram card.
- **The engine refuses an O/U line with no promoted model behind it** (`has_ou_model_leg`): a goal row with no `ou_ml` entry for the line is not priced. Since 2026-12-05 such a row has no ladder at all (None); before, `over_X_Y` was a Poisson total that had once been priced as if it were the blend.
- **The served O/U probability IS the trained model's** (`over_under_model.DEFAULT_ML_BLEND_WEIGHT` = 1.0, was 0.65). 35% of the number that decides a bet was a Poisson total nobody had measured, and the trainer's benchmark (the evidence that unlocks real stakes) scored the other 65% alone. Measured 2026-12-04, walk-forward, same 1,520 matches, with the CLEAN leg (the frame's strength-based expected goals, no `GOAL_FACTORS`): corr with goals 0.045, log-loss worse than the base rate on both lines (z +5.3 / +4.2), the 65/35 blend worse than the model on 1.5 (+0.0050, z +1.8) and level on 2.5; a weight fitted on earlier seasons came out 1.0 / 0.9 / 1.0. The served leg was that plus stacked typed-in modifiers (Frosinone v Inter: 3.92 expected goals, Over 2.5 at 75% beside the model's 54%). Both legs stay on the prediction (`ou_ml` / `ou_poisson`) so the ledger keeps grading the Poisson one. **`component_ledger` refits deploy on a paired z ≥ 2.5 over the holdout (`REFIT_Z`)**, not on a lower mean: on 400 no-signal ledgers the old rule deployed a new weight 48.5% of the time, the z rule 0.8%. The injury xG shift (key attacker out −½ xG/90, keeper +0.15, two defenders +0.10) is gone with it: typed in, never measured, and the line-up leg already prices the eleven. `injury_adjustments` on a prediction now only lists who is out.
- **No injury columns in the frame** (`features/injury_impact.py` deleted). The step wrote 0 into every played row and today's Transfermarkt list into every row dated today or later: real when served, zero when trained, and a column set that changed with the day (all-zero copies of one another are dropped; one match-day row with a count keeps five). The daily snapshots are kept under `data/external/injuries/` (the archive starts 2026-12-04); the columns come back joined as-of the match day when it spans enough played matches to be measured. **A snapshot is a DAY's list (`scraper.injuries.get_current_injuries(auto_scrape=True)`, the first pipeline run of the day).** Until 2026-12-05 evening one was taken only when no file of the last seven days existed: a weekly list, while the line-up predictor drops one more than two days old, so four days of seven nobody was left out of an eleven for injury and nothing said so; and the incremental run's own refresh died on `if injuries:` (a DataFrame) at every run. A list that cannot be taken is asked for again after `SCRAPE_RETRY_HOURS` (6), not by every run; a request path never asks; the line-up file is stale the moment a new day's list lands (`lineup_predictor.is_stale`); `check_lineup_predictions` WARNs on a list older than the predictor accepts. `tests/test_injury_list.py`. The club id table (`scraper.transfermarkt.SERIE_A_TEAMS_TM`, the one table since 2026-12-06) is kept by hand: `teams_to_scrape` asks only for this season's clubs (`match_timing.clubs_of_season`) and names one with no id in a WARNING, as does `health_check.check_transfermarkt_ids_on_file`.
- **An unplayed fixture row is not a result** (`tests/test_unplayed_rows_are_not_results.py`). The served frame looks two rounds ahead, so a club's second fixture has its first (no score) in its history. Found by rebuilding the second round without the first in the frame: the streak loop counted the unplayed match as a 0-0 nobody won (every streak reset, a clean sheet more, a match of form points fewer), `momentum_gradient` and the draw tendencies of the next row were blank, a rolling clean-sheet rate read it as a goal conceded, position momentum counted it as one of "the last five". O/U 1.5 reads three of those columns, O/U 2.5 one. Fixed in `features/base.py` (clean sheet NaN), `enhanced_momentum`, `derived._add_momentum_sequences` (`_before_each_row`), `build._add_league_draw_features`, `league_position`; the training frame is identical cell for cell. A rolling MEAN over a window with the unplayed row in it is the mean of the other N−1 and was left alone; rest days and congestion count the fixture on purpose. **A new per-club loop or rolling SUM must skip rows with no score.**
- **Odds without a key, and the price rule.** When the Odds API returns nothing (no key, quota stop, network) `odds_fetcher.fetch_and_save_odds` prices the slate from football-data.co.uk's free `fixtures.csv` (`fd_fixture_odds`: 1X2 from seven books, O/U 2.5 from Bet365, the exchange and the site's market average; no Pinnacle, no 1.5 line; refreshed Tue/Fri), but only when that file is newer than the odds on disk. Every odds row carries `source` and `priced_at` (when the SOURCE sampled the price; the file's `Last-Modified`, never the download time). **A price nobody can take is never money** (`betting_unified.price_is_takeable`: source in `LIVE_PRICE_SOURCES` and at most `PRICE_MAX_AGE_H` = 3h old; undated = no): `stamp_prices` moves such a real candidate to PAPER before the books are selected, the paper entry records `extra.takeable_price`, and `market_promotion.counts_toward_price_evidence` keeps it out of the record that unlocks real stakes (`paper_indicative_since_live` holds those; the reason string says "N more settled on old prices, not counted"). The dashboard's odds clock is the price's age.
- **The pick journal follows the same price rule (2026-12-05).** `picks.build_price_book` stamps every entry with `source` / `priced_at` (the bulk row's own, the extras file's per-match `captured` stamp, the per-event capture's `fetched_at`); `journal_lean` records `extra.takeable_price` / `price_source` / `priced_at` by `price_is_takeable`. `market_promotion.pick_counts_as_evidence` decides what promotes a market: a stamped pick counts when takeable, an unstamped one only when it predates `PICK_PRICE_STAMP_FROM` (all 133 are September live captures); the rest are `paper_indicative` and named in the row's `distance`. `journal_promoted` mirrors only a takeable price into the real journal. Before this a keyless slate (free file, best of market over a day-old sample) built the record that unlocks real stakes. The /picks card says once when its paper prices cannot be taken (`_paper_price_note`, asked again at every render).
- **A feature step with no source is not registered (2026-12-05).** The build ran 58 steps; 20 read FBref / Understat / worldfootball / Sofascore files that no longer exist, added no column that reached the frame and wrote 23 warnings into every build log. They are deleted with their 19 modules; the frame rebuilt without them is identical cell for cell (8,112 x 960, 38 steps). DATA_CATALOG.md section 2 has the measured step table. To check a step: wrap each plugin's `apply`, record the columns it adds, intersect with the final frame. The same comparison found the `odds_*` columns in a different order on every build (`ODDS_COLUMNS` is a set; now sorted): the copy-dedup keeps the EARLIER of two equal columns, so column order is not free.
- **A club with no stadium on file is blank, not 0 km** (`features/venue.py`). The table is kept by hand; 23 clubs were missing and 35% of all rows said the away side had not travelled (`travel_distance_km` 0.0, `altitude_diff` 0.0, capacity NaN), next to 113 real same-ground derbies. All clubs since 2005-06 are in it now, an unknown club gives NaN and a build WARNING, `health_check.check_stadiums_on_file` names a club with a fixture and no ground, and `tests/test_venue_features.py` fails on the record until a promoted club gets its line. Altitude is the ground's elevation (Atalanta stood at 352 m; measured 265). `*_travel_fatigue` is blank with the distance. `features/enhanced_weather.py` (typical weather by month, Rome's for an unknown club, a second altitude table defaulting to 100 m) is deleted: no weather archive = no weather columns and a WARNING.
- **Managers come from a dated history, not a typed table (2026-12-05).** `config/managers.py` WAS the data: 460 typed lines, "approximate to the week". Measured against Transfermarkt's staff history on the 7,970 team-matches from 2016-17 on: the wrong man on 639 (every one that could be checked was the table's mistake), nobody on 591, and in 2026-27 12 of 20 clubs under the wrong manager. The table is deleted. `data/external/transfermarkt/manager_history_serie_a.parquet` (3,906 tenures, 45 clubs) is kept by `scraper.transfermarkt.refresh_manager_history` on every transfer-refresh run (06:00 / 18:00; ONE request, a club's own page only when the league page names somebody the file does not have in post or does not list one of this season's clubs at all: that page is one row per club that HAS a manager, so a sacking with nobody appointed yet is a row that disappears, and the first version kept the sacked man in post and stamped the file confirmed; the file's age is when it was last confirmed, and a run confirms only when it left nothing open, `config.managers.MANAGER_OPEN_ENDS`) and read by `config.managers.manager_spell` alone: the match on a handover day is the outgoing man's, a stand-in's spell inside a manager's wins while it lasts, nobody on file is None. `features/manager.py` was rewritten on it. The head-to-head had been computed at a pair's FIRST meeting and reused for every later one (`manager_h2h_matches` never above 3 in twenty seasons, 25 now; O/U 2.5 was reading it) and "never met" read as a 0.0 win rate (blank now; the trainer writes the fit median into that and into `*_manager_days`, `ml/data.py`). A promoted club's manager of three years was "new" and "changed": a spell is a man and his appointment date, and for a club that was outside the record last season `changed` asks whether he was appointed since that season ended. `*_manager_days` is new, `manager_h2h_confidence` is gone. `changed` means another man, not another appointment of the same one (a caretaker confirmed as manager). O/U 2.5 (which read these columns) was retrained with no incumbent; the new one selects no manager column. `health_check.check_managers_on_file` WARNs on a club with a fixture and nobody on file, no file, or a file not confirmed for 3 days.
- **The validator holds the odds file to what its source prices** (`data_validator._check_cross_coverage`): predictions look two rounds ahead, the free file lists one, so the second round is an info line, not "missing 10/19" CRITICAL on every keyless run. A match played today or tomorrow is always expected, and so is everything when the file prices nothing dated. **Its age is held the same way (2026-12-05, `_keyless_odds_age`):** the free file changes twice a week and the keyless refresh rightly leaves the odds file alone in between, so "odds_full.json: 14.3h old (limit 12h)" was a CRITICAL on every run from the second morning on. A file priced from the free source is aged by the ASKING (`fd_fixture_odds.source_state`: the site not asked for 12h, or a newer file published than the one on disk = WARNING); a file from the paid feed, or one that does not say where or when its prices were sampled, is still aged by the clock. **The health report kept a third clock until 2026-12-06** (`check_data_freshness`: 48h on the file's date): "Data file stale: odds_data (2.0d ago)" from every Sunday evening until Tuesday, beside a validator, a monitor line and a system page that said the prices were the newest there are. It asks `data_validator.odds_file_age` now (`rule: source`); a paid feed's file keeps the 48h. **And a predictions file is stale only when a fixture is owed one** (`_predictions_owed`): in a calendar break the engine rightly writes no file (`fixtures_due` 0: 54 hours from 21 December, 90 in the March internationals) and the last round's file was called stale after 48. A calendar that cannot be read is not a break. `tests/test_health_report.py`. **A question two checks ask has one function that answers it: the third clock is the one nobody updated.**
- **The dashboard reads the match record and opens no other site (2026-12-05).** `web/app.py` still asked Sofascore for the league table on every standings request and for the match page on every match view (with ESPN's event id), outside the one Sofascore client. The refusal came back as a challenge page, was read as "the page layout changed", and `/api/data-freshness` held a red "CRITICAL — Sofascore schema break" banner on every page over a table that was complete (131 played of 130 expected). The table is `_compute_standings` (the record), attendance is the record's column, and the freshness verdict is one question: is a played match missing from the served table (`table_behind`)? `scraper/sofascore_standings.py` and `scripts/data/sofascore_watcher.py` are deleted. `tests/test_data_freshness_dormancy.py` fails if `web/app.py` names that host again. The older "staleness banner is red" section below describes the HTML-first tree this replaced.
- **The pages read the match record too (2026-12-05).** The dashboard got its own Sofascore-free banner earlier that day; the pages under it still read Sofascore-era inputs and nobody saw it, because a missing column or file is a dash, not an error. Players: six columns blank on every row. Team: a `const` declared twice stopped the whole script for seven months (`tests/test_page_scripts_parse.py` now runs `node --check` on every page's inline script). Teams table, head-to-head, match form: `*_ss_roll_*` columns the build no longer makes. Match page: built on one Sofascore JSON per match, so Stats had five rows and Shot Map / Lineups said "no data"; it reads the record's tables now (`web/app.py::_record_rows`, `_match_stat_rows`, `_match_shots`, `_load_match_lineup`, `_match_player_stats`; tests `test_match_page.py`, `test_team_page.py`, `test_players_page.py`). Things that bit: the shots table types `match_id` as a STRING and the other tables as an int (`build_espn_record.TABLES`; every match looked shot-less on a plain join); `shot_y` < 50 is the shooter's RIGHT (the feed's own zone text, 30,000 shots), so the two ends of the shot map are mirrored against each other; the (date, home, away) → id lookup was built once per process, so a match ingested after the dashboard started had no page until a restart (rebuilt on the table's mtime now). **A number with no source is not on a page: no rating, key passes, duels, big chances, territory. A count the record does not hold is None in the payload and an empty cell on the page, never 0.**
- **The player page is the record's rows for one player id, and a Transfermarkt number is his own or nobody's (2026-12-05).** `/player/<team>/<name>` still drew a rating chart of fifteen empty bars, showed career goals as 0 for everyone (a profile file with no such key, read with a default of 0) and put Josep Martínez's EUR 14M fee on Lautaro Martínez's profile: the Transfermarkt lookups took the first row whose name CONTAINED the surname. `web/app.py::api_player_detail` (the payload is `web.match_record.player_payload`, see the next bullet) finds the player by club and name, then follows his `player_id` across clubs (`player_totals`, `match_log_entry`; per-90 rates divide by the minutes of the matches that carry the stat); `scripts/analysis/player_history.py` owns the Transfermarkt join (`squad_listing_for` on the page of a club the record has him at; elsewhere only the full name, and only at a club of his: `_same_name`) and reads its seasons from the record and the folder (both season lists were literals that stopped at 2025-26). The payload's `record` says "ok" / "no_player" / "unreadable". `shots_faced` is not on the page: saves + conceded equals it on 2% of keeper rows. A page passes a name to its script with `|tojson` (HTML-escaped, `M'Bala Nzola` never reached the API). An arrival is bounded by his own time at the club and his own flag (`arrival_at(through=, nationality=)`: the pages are twenty years of one club's signings and a name comes back; measured on 1,083 players, the bounds drop no real fee). The header and the bar name the club he is AT (`player.team` = his latest in the record), not the club whose page the link was on. The Telegram card dates a value that is not this season's. Tests: `tests/test_player_page.py`.
- **The chat advisor says what the pages say, from the same functions (2026-12-05, `web/match_record.py`).** The pages were moved onto the match record that morning; the advisor (`web/advisor.py`: the web chat bubble and Telegram free text) still answered player and team questions from four sources' files that no longer exist, each read inside a broad `except`. Called on that day's data: `get_player_stats("Lautaro Martinez")` had no season goals or assists at all, a "Season 2025-26" block of 38 matches (a date literal that joined two seasons) with tackles 0, touches 0 and big chances 0 under "Exact numbers — do not modify", and his matches with a rating of "-"; "Martinez" at Inter came back as Lautaro's matches beside Josep Martínez's market value (a name match of its own, first row that fits); `get_match_players` answered `{"error": "'rating'"}` for every match (a sort on a column the record does not hold); `get_team_detail` had no scorers and one "recent result" (the last results fetch's snapshot). `web/app.py` imports the advisor's blueprint, so the advisor cannot call a page's code: the page's builders moved to `web/match_record.py` (`player_payload`, `player_totals`, `season_sum`, `match_players`, `match_events`: functions over frames the caller read) and both call them. `get_player_stats` is the page's payload cut for a chat answer (`_player_answer`), the team tool's scorers are `player_totals` per player id and its results the match table's played rows, `get_match_players` is the match page's team sheets and events for the last PLAYED meeting (`not_yet_played` names a fixture of the same two clubs), and the scorers tool's season totals are `season_sum` (a blank was `int(sum())`, a 0). Every answer carries `record`: ok / no_player / no_match / ambiguous / unreadable (`_record_table` raises `RecordUnreadable` naming the file and which of missing, damaged, empty, short a column). A page link carries a name the record wrote; a chat question is free text over 3,138 names, so the advisor does not ask the page's matcher. The first version did, and its review found what that costs: `picks._match_player` ends on "same last word, same first letter", and for a question of one word the first letter is the surname's own ("Lopez" was Lisandro López out of seven men, "Maggio" Mattia, "Motta" Marco); its folding leaves ø and ı whole ("Hojlund": "the match record holds no player called 'Hojlund'"); and looking at this season's men first hid a whole name behind a longer one ("Robinho" was Robinho Junior). `_find_player` folds a name as the line-up predictor does, fits a man when every word of the question is in his name (a single letter is an initial) and answers only when ONE man is left: listed under exactly those words and playing this season; else listed under exactly those words whenever, or playing this season and fitting; else anybody the words fit. More than one names them all and picks nobody (`record: ambiguous`, `candidates`). A man is his player id (one name on two ids: 13 in the record); with a club, a name as the record writes it is the man who played there last under it, the page's rule. Measured: all 3,152 men are reached by their own name and club, and each of the season's 512 by full name alone; 498 have a Transfermarkt listing, 14 none (`transfermarkt: no_listing`, never another man's value). The join skips a page it cannot read and logs it, which read as "no page names him": `player_history.unreadable_pages` is asked when nothing was found (`transfermarkt: unreadable`, `transfermarkt_arrival: unreadable`). Gone with the old readers and with the prompt lines that told the model to quote them ("exact Sofascore ratings — COPY THEM VERBATIM"): match ratings, key passes, duels, wages (no salaries file is on disk), an "availability" guess from gaps in the log, World Cup form. Telegram cuts a tool answer at 6,000 characters from the end, so `record` and the note come first and the seasons by club last (46 of the 512 player answers are longer; what is cut is the oldest seasons). `tests/test_advisor_tools.py`. **A page and a tool that say the same thing call the same function: a second reader of the same data is a second set of bugs nobody opens. The prompt that tells the model a field exists is part of the reader: it changes in the same commit. And a matcher is fit for the input it was measured on: a squad of thirty names a page wrote is not twenty seasons of names somebody typed.**
- **The player-prop engine prices what the record counts, by role, and its tier is a file (2026-12-05, `scripts/betting/player_predictions.py`).** No player row had been served since the rebuild: `TARGETS` still listed ten markets on tackles, passes, duels and interceptions, the ESPN player table has no such columns, and the first one raised `KeyError: 'accurate_passes'` inside the priors, which every caller caught as "no player rows" (15 warnings a day, nobody read them). Those markets are deleted with the negative-binomial tail and the possession leg only passes used; `load_player_data` raises `PlayerRecordUnusable` naming the column. Ten markets are left (goal, assist, shots ×3, shots on target ×2, fouls ×2, fouls drawn). Four more things found by scoring it walk-forward on the record: (1) the next match was priced on the priors of the player's LATEST row, which leave that match out (one match stale; `next_match_priors`); (2) the calibration map was one per market over starters and substitutes together, at mean minutes over all appearances: it made a starter's number worse than raw on six markets of ten and a substitute's far worse (shots over 0.5: 0.2547 Brier against 0.2095 raw). A player is now priced GIVEN his role (starter at his mean minutes when starting, substitute at `SUB_MINUTES` = 20, measured mean 21.1), with a map and a position base rate per role; the caller cannot pass minutes; (3) a blank count was read as 0; (4) the per-half backtest and the old `validate` scored against the all-positions rate, which a forward beats by being a forward: both are against the POSITION's rate now. `validate()` writes `data/models/player_floors/backtest.json` (per role; skill >= 0.02 and 200 of both outcomes; first run: 9/10 markets pass for a starter, assists do not; 5/10 for a substitute) and `web/match_markets._player_tier` reads the tier from it at request time: A passed, B measured and short, C the position's base rate or nothing measured. **No file, no tier above C; never write a tier as a constant.** A predicted starter's blend (`role: "mixed"`, start% × starter + the rest × substitute) is B at best with no skill of its own, and a per-half split has a tier only on a starter's row: the backtests score a starter and a substitute, each at his own minutes, and nobody has scored the blend. A match already in the record is priced as before it everywhere (`played_fixture_rows` → `as_of`): the player's rows, the position base rates and the calibration maps all end the day before (`_engine_as_of`; the maps and base rates were the whole frame's, and the match page priced a fixture played that afternoon with the match itself in every rate). The weekly job's `player_floors` step re-takes both files. Same day: `/api/projections` called every upcoming fixture "played" (it took the two clubs' last meeting on file, any season, either ground) and graded this week's numbers against that result; `_actual_xi` asks for the fixture's own date, and a played match is priced `as_of` its day. Predicted line-ups came back the same day (next bullet).
- **Who starts is a model on the match record, and its start % is on file only while its gate passes (2026-12-05, `scripts/prediction/lineup_predictor.py`).** The 2,600-line predictor read one Sofascore JSON per match and pre-season friendlies: nothing had been predicted since the rebuild, and the one time its start% was measured a 'certain' 99.7% started 82%. It is rewritten (1,200 lines) on `lineups.parquet` and the player table alone: one gradient-boosted classifier on what the record held BEFORE the match (how often and how long the man played in the club's last ten matches, whether he started the last two, squads missed in a row, a red card or a 5th / 10th / 15th yellow in the last match, rest days, his line), fitted at run time on every match since 2017-18: no model file. `ClubHistory.rows` is THE row builder for a played match and a fixture alike (`test_a_fixture_is_served_on_the_row_it_is_trained_on_once_played`). `validate` scores it walk-forward against "the eleven that started last time start again" and writes `data/models/lineup/backtest.json` (first run, 2,544 club-matches: skill 0.39, z 48, 8.60 of the eleven right against 8.23; what it calls 90% started 91%; a red card's man starts the next match 0.3% of the time, a 5th yellow's 2.9%). **The ban count is the cautions that count, on the rulebook's ladder** (`YELLOW_BAN_COUNTS` = 5, 10, 14, 17, 19, then every one; `is_ban_count`): the first version banned at every fifth (15, not 14: after a 14th a man started 2 of 7) and counted the cautions of a sending-off for two yellows, which do not count (those men started 40% of the matches after their "5th"; left out, 3%). The count is the MAN's, not the club's (a January move inside the league keeps it: 29 bans fell on a count the club-by-club tally had lower, none of those men started), and a ban earned in a season's last round is served in the next season's opener (34 cautions and 18 red cards since 2017-18, none started; `bans.into_next_season` in the gate file), never by a club back after a season elsewhere. Transfermarkt's injury names are folded before the join (`_fold`: "Yıldız" is "Yildiz"; NFKD leaves ı ø ł đ ß whole). The record could not tell such a sending-off from a straight red: ESPN gives both the slug `red-card` and only the event's text says "Second yellow card to ..." (`live_espn._is_second_yellow` → `card_type: yellowRed` in the incidents, `second_yellow` on the player row; 340 of 778 red cards since 2017-18). A player table without the column raises `LineupRecordUnusable` naming it; `read_gate` reads the gate from that file (skill >= 0.02, paired z >= 2.5 with the club-match as the unit, 200 club-matches). **No passed gate, no `start_pct` in the file**: the eleven is still listed and the prop engine prices it by where each man is listed, like the last eleven. A club's SECOND unplayed fixture has its own model (no ban inputs: the ban is served in the match between) and is `provisional`. A man on the day's Transfermarkt injury list (at most `INJURY_MAX_AGE_DAYS` = 2 old) is left out with the list's own reason: a rule, not a measurement, and the row says so. The formation is the club's most used shape lately (right 64% of the time; shown as "8 of last 10", a count, never a %); `position_label` is the place a man most often held, for display only. `player_predictions.predict_match_players` prices a man of a predicted squad as P(starts) x starter + (1 - P(starts)) x substitute, in the eleven or behind it (a man at 48% on the bench and one at 52% in the eleven are nearly the same bet); the isotonic `start_calibration.json` of the old predictor is gone with it. The file is rewritten when the fixture list or the day's injury list moved (`is_stale`, pipeline step 5c), the gate is re-taken by the weekly job (`lineup_gate`), `health_check.check_lineup_predictions` WARNs on a fixture with no predicted eleven or a gate that has not passed, `/api/lineup-accuracy` and the team page (`lineup_prediction.measured`) show the gate beside the numbers. The pre-season friendlies path (`scraper/sofascore_friendlies.py`, `player_positions.py`, `backtest_preseason_signal.py`, `check_preseason_coverage`) is deleted. **A new input goes into `ClubHistory.rows` + `FEATURES` and is re-validated; never write a start % the backtest has not scored.**
- **Nothing moves the 1X2 after calibration (2026-12-05).** A "Step 18" of the full run (`intelligence_integrator.apply_all_intelligence`) shifted the calibrated probabilities by up to 15 points on three typed-in signals: a 0-100 "squad strength" (`player_analyzer`: 60 + minutes / 100 per man, "key matchups" of 85 v 63), web sentiment, and the market's own direction; it then re-derived the pick. Nothing had measured any of them (the archive holds no adjusted prediction with a result), the release gate scores the model without them, and only the full run applied them, so the incremental refresh served a different number for the same match. Both modules (1,790 lines), steps 17 / 18, `player_analysis.json` and every page block that showed them (squad bars, "Key Players & Matchups", "Probability Adjustments", the analytics card that scored them) are deleted. The team page's squad block is the record's rows and their summed xG. `tests/test_prediction_confidence_matches_pick.py::test_nothing_moves_the_1x2_after_calibration` fails if either module or the step comes back. The calibration step itself held one more until the same evening (`features/prediction_calibration.LiveBiasCorrector`; the whole module was deleted later that night with the typed blend): a "live bias" read from `fair_odds_ledger.json` took 5 points off every home win (H −0.050, D +0.029, A +0.021). The ledger was written by a GET on `/api/dashboard` and settled by a second settlement loop inside the web process: 126 settled rows, 60 of them Premier League, the whole home bias from May (−17pp on 40 rows; the Serie A rows −0.7pp), fitted on the models replaced that day. Walk-forward on its own ledger the correction made the log-loss worse (+0.0054, z +0.2). It also reached the paper picks (the ensemble 1x2 row against a real price). The corrector, a table of typed home/away scaling factors beside it (already off), `scripts/betting/fair_odds_tracker.py` and `/api/fair-odds/summary` are deleted; `test_calibration_hands_back_the_probabilities_it_was_given`. The two draw adjustments that were still laid over the blend went the same evening (next bullet but one). **A signal that is to move a served probability goes into the model's frame and through its gate, never onto the number afterwards.**
- **Who started is the feed's flag, except where the summary itself says otherwise (2026-12-05, `espn_record.roster_entries`).** ESPN lists some athletes twice (788 times; every table had two rows of him: Handanovic 2018-19, 39 appearances in 38 matches) and 329 sides with more than eleven starters, up to 16, nearly all in 2010-11 / 2011-12. One row per athlete now. In a side over eleven, a "starter" flagged `subbedIn` whom the key events name coming on is a substitute, and one with no appearance in his stats whom nobody replaced did not start; with more such men than the side is over by, only those in a formation place another starter holds are dropped (Matri played ninety minutes for Cagliari with an appearance count of 0). 12,412 of 12,424 sides end at eleven; 7 keep twelve because nothing in the summary settles them. **A side listed with eleven is never touched, and evidence never takes a side under eleven**: the first version of this rule demoted on the `subbedIn` flag alone and left both sides of Fiorentina v Inter (stopped at 16', finished in February) with nine starters, because a resumed match has its first eleven go off and come back on. The frame moved in 38 line-up columns (`*_es_sq_*`, `*_net_squad_delta`); no model was retrained for it (O/U 1.5 reads one of them, 39 cells in its window; the matchweek retrain picks the frame up through the gate). A hand-run `build_espn_record` holds `refresh_lock` like the scheduled refresh.
- **No scheduled path asks Sofascore (2026-12-05).** The dashboard stopped that morning; the live loop and the team-sheet chain had not. Every match id on file is ESPN's since the rebuild, so the live loop requested `api.sofascore.com/event/<ESPN id>/incidents` on every live window (a 403 that parked the shared client for an hour; another match's events had it answered) and the chain asked `/event/<ESPN id>/lineups` first on every run. `scripts/data/live_sofascore.py`, `scraper/sofascore_lineups.py` and their specimens are deleted. `live_espn.fetch_live_data_for_matches` is the monitor's slow cycle (the fast tick already read ESPN; a match ESPN did not answer for is omitted and keeps its last good data, `LAST_ERRORS` says why), `_apply_live_data` has no source precedence left, and the chain is ESPN → football-data.org → API-Football, a backup asked only for a match inside the lineup window that still has no sheet (it was asked on every run, whatever ESPN had delivered). The live loop is a KeepAlive process that ran the code it started with (the 403 above came from a loop started before the same-day fix to the id lookup); since 2026-12-06 it ends itself for new code at its first idle minute (see "An always-on process ends itself" below). The Sofascore sections of the bug catalogue below describe the system this replaced; `scraper/sofascore_client.py` and `sofascore_events.py` remain for `matchday_updater`'s unused non-Serie-A path only. The fantacalcio rest flag was the last caller (`xi_advisor._club_congestion`: one request per club past a 12h cache, a cache last written on 28 September): it reads the ESPN club calendars on file now (`build_espn_record.club_matches`, league + cups + Europe, played and still to play, no request) and says nothing for a club whose calendar was not listed in the last 48h. `tests/test_data_freshness_dormancy.py::test_only_the_unused_second_league_path_can_ask_sofascore` lists the client's importers; a new one fails there.
- **A team sheet stays on file while its match is played (2026-12-05).** Every lineup-fetch run replaced `confirmed_lineups.json` with what it had just fetched. The run for the 20:45 kickoff does not get the 18:00 match's sheet back, so that sheet vanished from the file at T-40 of the NEXT match and `check_lineup_sources` (which looks 3h past kickoff) put a CRITICAL "no team sheet for Frosinone vs Inter (nessun run del fetcher registrato)" in the report for a match whose sheet had been fetched at T-55 and priced. A run now writes its sheets plus the ones on file confirmed in the last 12h (`lineup_fetcher.merge_sheets`, `SHEET_KEEP_HOURS`; each sheet carries `confirmed_at`), the health check reads them through `fresh_sheets` (a sheet of another day or one nobody can date is not counted), and its reason says which of "no fetch run on file" and "the last run had sheets for other matches only" happened. The scheduler's "Lineups confirmed for ..." names the matches that stage asked for, not everything in the file. **A file a later run overwrites cannot answer a question about an earlier run: keep what is still true, dated.**
- **Two jobs may write the same file in the same second (2026-12-05).** launchd starts the weekly data job, the morning/evening run and the settlement ingest independently and all three rebuild the ESPN record. `atomic_write_parquet` wrote through one shared `<name>.parquet.tmp`: one process renamed it into place, the other's rename found nothing (`[Errno 2] ... 'players.parquet.tmp'`, logged as "ESPN record refresh failed"), and the same interleave can rename a file the other is still writing. Every writer on a scheduled path now has its own temp file (`config.settings.unique_tmp_path`: the record's tables, the raw archive, the feature store, the served rows, the football-data season file) and `build_espn_record.refresh` holds `refresh_lock` (flock on `data/external/espn/.refresh.lock`): the second caller waits, then finds nothing new. `tests/test_concurrent_writers.py`. **A new atomic writer takes `unique_tmp_path`, never `path.with_suffix('.tmp')`.**
- **Player-xG leg:** `features/player_xg_model.LineupXGPredictor` reads team rates, the default eleven and the home/away split from the match record (it read Understat files that no longer exist and priced Inter at 3.5 xG). Measured on 3,949 team-matches: starters' summed xG/90 = team xG (ratio 1.004), half line-up / half team rate.
- **Tests may not write the repo's `data/` or `logs/`** (`tests/conftest.py` refuses the write and fails the test). Redirect the path constant to `tmp_path`, or use the `ledger_in_tmp` / `engine_artifacts_in_tmp` fixtures. `REAL_TREE_SCAN=0 pytest` when a backfill or a hand-started job is writing the tree (the stat scan cannot tell its writes from a test's; it stands down by itself once launchd jobs are installed).
- **Tests may not open the network, and a check that fails must fail its test (2026-12-05).** `tests/conftest.py::_no_real_network` refuses every non-local connection (Python sockets and curl_cffi) and then fails the test, naming the host: the code under test nearly always catches a refused fetch, so the refusal alone was invisible (two smoke tests asked Open-Meteo for a forecast per fixture on every run). Stub the fetch. Seven older files recorded a failed check in a list and printed it: 62 passes over 22 failed checks (three routes deleted long ago, a scheduler path that never existed, a results file no trainer writes). Two are deleted, `tests/test_pipeline.py` is rewritten in asserts, and in the other four `Results.add_fail` is `pytest.fail`. A test of a live file skips when the file is absent and fails when it is wrong, never passes on both.
- **The match table says who won (`result`, 2026-12-05), and a table the grader cannot read is not an empty record.** The rebuilt table had no `result` column, so the prediction grader's read failed inside `except Exception: return []` and Track Record, Analytics, the learning loop and calibration drift all said "no archived prediction joined a result" over 8,112 played matches. `build_espn_record.match_results` writes the column on every write (the component ledger and the shadow-log settlement read it). The grader (`feedback_analyzer.read_grading_table`) no longer reads `result` at all (the grade is the score; this is the second time that column emptied the record, 141 rows in September) and raises `GradingUnavailable` on a table it cannot use; its callers name the reason. The September test written for this exact hole skipped: it read the live column inside `except (OSError, ValueError): pytest.skip`, and a missing column is a ValueError. **A live-file test checks `exists()` to skip and reads outside any `try`. A reader that gets nothing back from a table says which of "nothing there yet" and "could not read it" happened.**
- **Whatever a health check says reaches the report (2026-12-05).** `run_health_check` runs every check into one dict and turns each verdict into an `issues` line by hand, further down. `check_managers_on_file` was registered and never read (the third after the scheduled jobs and the live loop): nobody on file for a club, or a history unconfirmed for days, left the report HEALTHY. A sub-check's WARNING with no `issues` list was dropped (probabilities not summing to one; a second, naive predictions-against-odds check that warned on every keyless run and is deleted: the validator owns that question), and a check that raised inside itself came back ERROR / UNKNOWN, which nothing read. All said now (`_sub_check_issues`, "Health check X could not run"). `tests/test_health_report.py` takes the registered checks from the source of `run_health_check` and fails for any whose problem leaves the report HEALTHY. New: `check_predictions_graded` (CRITICAL when the grader cannot use the match table; WARNING naming an archived prediction with no grade 36h after its match day). **A new check gets its line in the wiring; the test will say so if it does not.**
- **One job settles unattended, and what follows a settlement reads the journal (2026-12-05).** A thread inside the web process settled the journal every five minutes beside the launchd `settlement` job, which does the same every five minutes. It was armed for good by twelve superseded rows of last spring (63 runs in one day's log), it also settled the fair-odds ledger nobody else touched, and it ran a shorter list of steps than the job. The job's loss-streak card and risk-gate check ran only when the job's OWN call settled something, so whichever path got there first decided whether a drawdown that pauses betting was announced. The thread is deleted with `/api/settle/scheduler` (`tests/test_dashboard_ou_signal.py::test_the_web_process_runs_no_settlement_loop`); `POST /api/settle` stays as the button for a person (an open betting page presses it a minute after the whistle). `scheduler._after_a_new_settlement` runs the streak card and the gates once per settlement the real journal holds and they have not seen (`data/pipeline/risk_check_state.json` keeps the newest `settled_at` checked), whoever settled it (the job no longer stops early on a day with no match: see "A live card names a bet by its fixture" below). **A step that must follow an event is keyed on the record of the event, never on "my call did it".**
- **Cup congestion is counted from every club's own calendar, and a club with no calendar on file is blank (2026-12-05).** The seven cup columns per side (`features/european_congestion.py`: UEFA and Coppa matches in the last 7 / 14 days, days since Europe, league + cup congestion) read two lists a FotMob scraper once wrote. Since the rebuild only the CURRENT season's ESPN calendars had been fetched, so every earlier row said 0: Inter three days after a Champions League night in 2023 read as a free week, the same thing this season as two matches in seven days. Real when served, zero when trained, in the 1X2 model and O/U 1.5. The all-competition calendars are archived for every club from 2010-11 (`python -m scraper.espn_archive --schedules --from 2010-2011`, 340 club-seasons; the daily refresh keeps this season's), `build_espn_record.write_cup_matches` writes `data/parsed/{european_matches,coppa_italia_matches}.json` and `club_calendars.json` (which club-season is on file), and a club-season not in that file gets NaN, never 0 (2005-06 to 2009-10: 23% of club-rows). **A tie still to play is a row too (`played` false).** ESPN's calendar request lists the matches PLAYED; the ones to come are a second listing (`fixture=true`) and the current season's file holds both (`_archive.fixtures`; both or no file). The first version read the played ones alone, so the row served on Thursday for Sunday said "no cup match this week" and the row trained on Monday said one: on 2026-12-05 seven clubs' next-round rows were short a European night (Inter v Torino on the 13th, four days after Dortmund away: 0 served, 1 trained). A postponed or cancelled tie is not a match of its day; of a tie listed in two clubs' files the played copy wins. `*_days_since_european` is new and stays inside the row's season (blank with no UEFA night earlier in it): across seasons it read 4,840 days for a club last in Europe in 2013, a clock that started where the archive starts. The frame is 8,114 x 963; the models that read a cup column were retrained through their own gates (1X2 passed and reads `home_total_congestion_14_including_cups`; O/U 1.5 promoted within tolerance and selects `home_total_congestion_7_including_cups`). `scraper/xcomp_scraper.py` and the engine's `XCompLoader` (a second reader of the same lists, applied to nothing) are deleted. `health_check.check_club_calendars` WARNs on a club with a fixture and no calendar, a calendar not listed for `CLUB_CALENDAR_MAX_AGE_DAYS`, or a training season without one. **A count over a source that covers only some seasons is blank where the source is silent: 0 is a measurement. And a row served before an event must be built from the list of what is TO happen, not of what has.**
- **The served rows follow the frame, and the predictions follow the rows (2026-12-05).** The fixture rows were rebuilt when "the run that calls me rebuilt the frame itself, or the file is a day old". The frame is nearly always rebuilt by the settlement job (every five minutes, the first to see a final whistle): Saturday's last result reached the frame at 16:44 and every later prediction, T-30 runs included, was served from the 14:32 rows for up to a day. `features.build.upcoming_rows_stale` is the one rule (no rows, the frame or a cup list is newer than the rows, or the rows are a day old; the cup lists are rewritten only when their matches change) and it reads the files, never the caller. `run_full_pipeline.predictions_follow_the_frame` builds stale rows again, then `predictions.json` when it is older than the rows (archived first, for the grader), then `goal_predictions.json` (the file the O/U gate prices; it used to wait for the next full run, and the incremental refresh now writes it too). `scheduler.run_post_matchday_ingest` calls it after every ingest, also when it ingested nothing (`result["served"]`); nothing behind costs three stat() calls. A step that leaves its file behind (the rows build wrote nothing, the prediction run raised or wrote no file) is named in `served.error`, the goals file is left alone (it is made FROM `predictions.json`: refreshing it re-stamped the old numbers), and the step waits `FOLLOW_RETRY_MIN` (30) before it is tried on the same input again (`served.waiting`; `data/pipeline/served_follow_state.json`): the first version retried a failing rebuild at every five-minute tick. Never on the T-30 path: that run only reads the rows. **A released model is a source too (2026-12-06, `_predictions_behind`):** the predictions are behind when the rows OR one of `served_model_files()` (the three models' files and the metadata their serving corrections are read from; not `feature_quantiles.json`, which every prediction run writes) is newer than they are, so a retrain's release, a hand-run trainer and a rollback are all followed within five minutes by the same function; `weekly_retrain` calls it and runs no engine of its own, and `rollback` restores with `shutil.copy` (a file put back with its old date looked older than the predictions of the model it replaced). **A break in the calendar leaves nothing behind (`match_timing.fixtures_due`):** the horizon is ten days and 20 December to 2 January is thirteen (the March internationals fourteen): the frame is rebuilt after the last result, no row can be built, and every half hour said "fixture rows still behind after a rebuild". With no fixture inside the horizon the follow answers `idle` and does nothing; a calendar that cannot be read is None, not 0, and the build is still asked. Tests: `tests/test_upcoming_feature_rows.py`. **A file derived from another is stale the moment its source is rewritten: compare the two files, not the clock. And list every source: the one left out is refreshed by whoever remembers.**
- **A prediction run logs a warning only for something wrong (2026-12-05).** Two lines were in every run's log. (1) "Meta-learner not loaded — falling back to fixed-weight blending": the engine tried `meta_learner.pkl` at every start; no trainer in the tree writes it, and the blend it would have replaced the weights with took the market as an input. The class and its branch of `_combine_predictions` are deleted (the 16 predictions on file are identical to the last digit). (2) "ANOMALY: Milan vs Parma: Odds ratio 10.4x": `odds_fetcher.detect_market_anomaly` called a lopsided match an anomaly. Measured on 8,102 Serie A matches with a Bet365 price, "longest price over shortest above 10" is 335 of them (4.1%) and "one outcome above 80%" 138, against 7 with the draw above 55% and none with the overround out of range: the two rules are deleted, the rest (a price list that cannot be a league match's) stays. Tests in `tests/test_prediction_confidence_matches_pick.py`. **A warning that fires on a normal week is deleted or measured, never left to train the reader.**
- **A fantacalcio scorer edge is the price of one match, and gone once it is played (2026-12-05, `xi_advisor._scorer_by_pid`).** `scorer_edges.json` is rebuilt when an anytime-scorer price is fetched and kept until the next one. The advisor read it whole on every build, so with no Odds API key since September the 43 players priced on 20 September still carried that match's tilt and goal rate, and had their penalty premium dropped, on every row since (one of this week's squad rows among them). An edge is applied only while its match (`matches[].commence` + `SCORER_MATCH_H`) is still to be played. The rebuild itself had raised on every run since the rebuild: the player's own scoring record came from Understat's season table, a file that no longer exists (`FileNotFoundError` inside the scheduler's guard). It is the match record's player table now (`_scoring_record`: matches with minutes and goals for THIS club, this season and the last). Tests in `tests/test_fanta_tracker.py`. **A file kept "until the next fetch" needs its own expiry: the next fetch may never come.**
- **The 1X2 model is served through the correction its walk-forward measured, or raw (2026-12-05, `ml.calibration.class_bias_walk_forward`).** The trainer weights the classes to find draws, so the raw model says home 32.3% / draw 35.1% / away 32.5% where the matches went 41.0 / 26.9 / 32.1. The engine served it through three isotonic curves fitted on ONE season (`lean_calibrators.pkl`): a step function with a bottom step of exactly 0 (an away win at 0.000 in three of that week's sixteen fixtures, the same 78.8 / 21.2 / 0.0 for three different matches; a 0 on some outcome in 96 of 1,274 walk-forward matches, which happened in 16), log-loss 1.386 against 1.001 raw (z +3.8). The release gate scored the raw model, so neither number was the one served. The correction is two numbers, a constant on the draw's and the away win's log-probability (`apply_class_bias`), fitted on earlier folds only: 0.980 against 1.001 raw on the same 1,274 matches (z −3.4), better in every fold, accuracy 51.3% → 53.5%, never a 0 or a 1. A temperature or per-class slopes on top add nothing (z +0.7 / +0.1). The trainer re-measures it at every retrain (`--fit-calibrator`) and writes the verdict into `catboost_no_odds_metadata.json` → `calibration` (`ships` only at z ≤ −2.5 on ≥ 200 scored matches); the engine reads it through `served_class_bias` and serves the raw model when it does not ship. The status print's "Served through" line says which. Tests: `tests/test_class_bias.py`. **The number a gate scores must be the number that is served: a step after the model is measured on the model's own out-of-fold predictions, or it is not applied.**
- **No draw adjustment is laid over the 1X2 blend (2026-12-05).** Two were, and neither had been measured against what is served. (1) A binary draw model (`draw_detector.cbm`, 770 inputs, retrained every matchweek) mixed into the draw at 0.32: its trainer scored the mix on a stand-in three-class model, took the unweighted mean of three seasons (134 matches counting as much as 380) and wrote a verdict, `blend_enabled`, that nothing read. (2) A typed score of "draw indicators" (`features/draw_detection.py`: derby 0.15, tight Elo 0.15, head-to-head draws 0.20 ...) that added up to 15 points to the draw, its thresholds chosen on the two seasons they were scored on, its team draw rates taken over all history. Scored on the 1X2 model's own 1,274 walk-forward matches, through the class bias it is served with: the model mix +0.0004 log-loss (z +0.2; no weight helps, best z −0.6; its own draw probability lost to the base rate, 0.68 against 0.58, and its isotonic curve said draw 0% on 17 matches, 2 of them draws); the typed score −0.0019 (z −1.8; where it fired, 82 matches, draws were 45% against 34.5% served: a hint, on in-sample thresholds, short of the 2.5 everything else must clear). Both are deleted with the trainer, the weekly retrain step, the `draw_analysis` block of every payload and page (Draw Score, Draw Alert, DRAW CANDIDATE) and the parlay bonus that read it; the last model files are under `data/models/universal/archive/draw_detector_removed_20261205/`. The step that held it is gone (the pick is the engine's `pick_of`). `tests/test_prediction_confidence_matches_pick.py::test_no_draw_adjustment_is_laid_over_the_blend`. **A draw signal worth having is a column in the 1X2 model's frame, selected and released through its gate.**
- **The served 1X2 is the gate's model alone: no typed table and no price is mixed into it (2026-12-05, `ensemble_prediction_engine.ENSEMBLE_WEIGHTS`).** It was a blend on typed weights: 60.5% the model, 20.5% the bookmakers' price, 12.4% the xG models' Poisson, 3.5% a table of typed "factor lifts" (`predict_unified.FACTOR_LIFTS`: big stadium +15, home favourite +12, stacking bonuses) and 3.2% line-up xG; and with no price on file a second typed table in which the factor lifts carried 35% and the gate's model 20% (10 of the 16 fixtures on file that evening: the free odds file prices one round, predictions look two ahead). Scored on the model's own 1,274 walk-forward matches (log-loss): model 0.9797, xG leg 0.9822, factor leg 1.0235 (z +4.9 against the model; it said home 35% where home won 24%), the no-price blend 0.9832 (z +0.7: no better than the model it diluted to a fifth); no share of the factor leg over the model helps (best z −0.7). With a price: blend 0.9666, model 0.9765, the price 0.9569: the blend beat the model by the price inside it (z −5.0) and lost to the price (z +2.7). **The 1X2 model trails the price, as O/U 2.5 does; it places no bet.** Now `weights_applied` is `{"ml": 1.0}` and `one_x_two_source` is `model`, or `stand_in` when no 1X2 model is on file and the xG models' Poisson answers (0.9822, z +0.4 against the model); with neither there is no prediction for the match, and a run with nothing to serve writes no file. Every leg is still computed, kept under `component_predictions` and graded by `component_ledger`; a leg other than the model gets a share only from that ledger's refit (`MIX` = the engine's `MIX_LEGS`, paired z ≥ `REFIT_Z`, `data/models/ensemble_weights.json`). The price is graded beside them and is never a candidate. Deleted: the typed tables, `factor_predict` / `UnifiedPredictor` / `run_predictions` and their CLI (`predict_unified.py` is the fixture loader and the situation labels, 145 lines of 1,700), step 11's factor-only fallback (a run whose engine raised wrote the typed table's numbers into `predictions.json`), `scripts/models/weight_optimizer.py` and step 29 (an optimizer of the old weights; its last file said `cold_start`, 0 settled), `features/value_betting.py` (its only caller was that CLI), the pages' weight-optimization blocks. `identify_all_factors` still labels a match (`home_factors`, the page's chips); a label moves no number. Found by the review of that change and closed with it: (1) when the gated model failed to load, `MLClassifier` tried a three-model blend and then `catboost_upcoming.cbm` (trained WITH the odds), and whichever loaded was served as "the model"; the gated model loads or nothing does, and a file that is there and cannot be read is an ERROR. (2) Nothing read `one_x_two_source` or `feature_source`: a failed load meant sixteen stand-in numbers under a header that said "gated model", and a fixture scored on the team-cache row (no served row for it) was invisible to `check_engine_row_parity`, which walks the served rows. `health_check.check_served_1x2` WARNs and names both (the team-cache row itself was deleted on 2026-12-06: see "A fixture is scored on the row the feature build made for it" below); the file header carries `one_x_two_sources`; the advisor says whose number it quotes. (3) Weights handed to `EnsemblePredictor` skipped the filter the weights file goes through (`{"ml": 0.5, "market": 0.5}` served half the price): a share for a leg outside `MIX_LEGS` raises, and `_mix_weights` reads `MIX_LEGS` only. (4) `DRAW_BOOST` (an environment variable that multiplied the draw after the class bias), the torch "deep" leg's hook and `features/prediction_calibration.py` (typed "strategy" weight tables nothing read, a "strong bet, 2 units" label on a market that places no bet) are deleted; the pick is `pick_of`. The prediction page counts agreement over the legs BESIDE the model (it counted the model agreeing with itself and the price as a "model": "4/4 models agree"). Tests: `tests/test_served_1x2.py`. **A leg earns a share of a served number on the walk-forward or in the ledger, never in a table; and a fallback that serves under the primary's name is not a fallback, it is a different product nobody chose.**
- **No running correction waits behind a switch (2026-12-05).** `ml/correction_layer.py` was an exponential average of the last errors per (pick, confidence band), added back onto the served 1X2. Off since August (it had served 14 of 20 fixtures at 0.98 / 0.01 / 0.01), and still fed: every prediction run appended to `data/predictions/prediction_ledger.jsonl` and every settlement updated the averages (buckets holding +0.60 on one match). Walk-forward on the model's own 1,274 out-of-fold matches, served through the class bias: worse at every setting tried (as shipped +0.0377 log-loss, z +4.0; the mildest, 50 matches per bucket, +0.0136, z +2.1). Deleted with its switch (`ENABLE_CORRECTION_LAYER`), the ledger writer, the scheduler's updater, the trainer's "step 6", the engine's `live_mode` flag (its only use was that ledger) and the formation adjustment that stood beside it under `if False`; the last state is under `data/models/universal/archive/correction_layer_removed_20261205/`. The archived predictions and `component_ledger.json` are the record of what was served. `tests/test_prediction_confidence_matches_pick.py::test_no_running_correction_waits_behind_a_switch`. **Code that is off is deleted or measured: a switch nobody sets is a number nobody checked, one environment variable from being served.**
- **No lesson waits in shadow, and one path releases a model (2026-12-05).** A "learning loop" ran after every full run (`scripts/pipeline/learning_loop.py` + `lesson_writer.py`, 970 lines) and the engine carried its other half. (1) **Lessons**: typed corrections written from the settled predictions and the betting record (a team's xG moved by its mean error, a confidence band's top probability shifted by half its miss, every 1X2 probability pulled toward one third because the 1X2 BETS had lost money), applied "in shadow" since April: never served, computed at every run, two fields on every prediction row and a rewrite of `lessons.json` to count applications. The two on file were the market kind (from 23 and 5 bets), 19 of 20 applications used, none graded; nothing could promote one. Not measured on their own: the confidence-band shift is the correction layer's mechanism (measured worse at every setting), the pull toward uniform is a temperature (measured, adds nothing), and the per-team xG shift has no walk-forward (no out-of-fold xG on file); a correction laid over the served number is refused by the rule above whatever it measures. (2) `market_adjustments.json`: a stake multiplier per market from as few as THREE bets (BTTS ×0.5 on 5, O/U 3.5 ×0.5 on 4), read by a function in the betting engine that nobody called. (3) A "drift report": a two-sample test of the last two seasons against the twenty before on every numeric column at p < 0.05, 624 of 942 "drifted" at every run, red on the system page above 50. (4) `roi_report.json`: a second count of the journal for the analytics page, won and lost bets only (188 settled / EUR 2,296 beside the header's 191 / EUR 2,359), with a "Kelly Quality" tile that could only say Clean and a CLV count that disagreed with the CLV card beside it. The page's table is the ledger's own grouping now (`metrics.roi.by_market`; the rows add up to the tiles). (5) `scripts/models/model_challenger.py` (`run_full_pipeline.py --challenger`): retrained the xG and 1X2 models and copied them over the served ones when a "high-confidence accuracy" beat the number in `extended_model_metadata.json` by half a point; no trainer has written that file since the rebuild, so the incumbent scored 0 and any candidate won: a release with no gate, one flag away. All deleted; the 16 predictions on file are identical to the last digit. The last report files are under `data/feedback/archive/learning_loop_removed_20261205/`. `data/feedback/` holds `analysis.json` (the grader's report) and nothing else. Tests: `tests/test_prediction_confidence_matches_pick.py` (three guards), `tests/test_page_scripts_parse.py::test_the_analytics_market_table_is_the_ledgers_record_and_adds_up_to_its_total`. The page-function cutter those tests use reads comments, template literals and regular expressions as what they are (an apostrophe in a comment used to decide where a function ended). **A file written after every run needs a reader that decides something; a count shown on a page comes from the ledger, never from a second pass over a snapshot of it.**
- **The engine's file is the file, and a name a function imports is not read above the import (2026-12-05).** Every full run lost the header the engine had just written on `predictions.json` (`model_version`, `one_x_two_sources`, the weights, the summary): `run_pipeline` read the file back and wrote it again "preserving the wrapper", and its `json.load` raised `UnboundLocalError` every time, because an `import json` 200 lines further down, inside one branch, makes the name local to the WHOLE function. The `except Exception:` beside it answered as if the file could not be read and built a bare `{"predictions": [...]}`. An August fix had patched the symptom (`generated_at` missing: "Preds: N/A") with a `setdefault` and blamed "a bare wrapper that self-perpetuates". The write-back is deleted (the enrichment steps it served are gone; the engine is the one writer), with the two local imports. Ruff cannot see it (the module imports `json` too). `tests/test_names_bound_before_use.py` reads every module for a name bound in a function only by imports and read above the first of them; it found this one case in the tree. Verified on a scheduled run through launchd: header on file, no warning in the log. **An `except Exception` around a read hides the difference between "the file is bad" and "my code is"; a fallback that rewrites the file makes the bug permanent and quiet.**
- **A bet is judged against its market's band and the price checks, nothing else (2026-12-05, `betting_unified._make_bet`).** Between the model and the slip stood a stack of rules, each typed from a journal bucket of 7 to 49 bets on models since replaced. Measured on the O/U models' own 1,520 walk-forward matches and, for what needs no model, on every priced match since 2019-20 (2,788; Over 2.5 at the best price on offer): (1) a table moving the edge bar by situation (derby +3, midweek +2; promoted home side, short rest, the week after an international break −1 each): in the three that LOWERED the bar Over landed less often than the model said on both lines (residuals −0.01 to −0.07, |z| ≤ 1.4), midweek z < 1; the derby is the one entry with a hint (145 derbies in twenty seasons: Over 2.5 43% against 50%, z −1.7 against the season's rate, −1.7 against the price on the 49 priced), short of the bar, and `is_derby` is a column the O/U model can select; (2) "odds 1.50–2.00 is a dead zone", refused outright: that zone is +3.1% over 1,532 matches (over-market z +2.1), the "golden" 2.00–2.50 is −5.2% over 1,025; (3) no bet on a Monday or a Friday, refused with no near-miss (the page said "no signal"): Monday +8.0% (263), Friday +3.3% (181); (4) a bar that moved with the model's own probability (−1.5 points at 55% or more, which is every Over 1.5 ever priced: the config's 5.0 was 3.5 on that line); (5) a stake of ×1.2 at an edge of 3–5 points and ×0.85 above 5; (6) a lower bar at odds 2.00–2.50 and on "away" selections, applied after the bar had been checked (it did nothing) and, the second, to any selection with a "2" in it. All deleted with the per-season promoted-club tables and `situational_context` on the prediction row. None of the differences is significant in either direction, which is the reason to have no rule, not the opposite one. **Fixed with it:** `apply_intelligence_filters` put totals bets through the 1X2 steam / sharp-side branches (a bet with no side: any steam move was "with" it, stake ×1.15; a sharp lean to either club "disagreed", ×0.70); they applied to a bet with a side only until the function was deleted on 2026-12-07 (see "A price is shown as it is" below). The order bets are taken in when a cap binds (one a match) was a 0–100 "confidence score" typed from the same buckets; it is the engine's expected profit (stake × EV). **What was NOT changed:** Kelly 0.15 / cap 2.5% / the ladder (the owner's), and the per-line edge bands and shrinkage (5–7 on 1.5 shrunk to 0.6, 7–10 on 2.5). The bands have no support either: by edge bucket on the walk-forward, 3–5 points −3.6% (198 bets), 5–7 −0.7% (163), 7–10 −10.5% (221), 10+ +9.5% (198), none told apart from zero; they are settings, not evidence, and real stakes stay behind `price_evidence`. `confidence_tier` (ELITE / STRONG by edge size) is still on every bet: a label of the edge, not a measure of the bet. **One reader of the band (`BettingConfig.band_of`)**: the bet builder, the /betting market table (`web/app.py::_market_rules_view`, which was a table typed in February: Double Chance ON, O/U Over from 6.0, "+25% backtest"), the open-bets card and the T-30 ticket's price floor all call it; the table also says whose money each line is (REAL / PAPER and the gate's reason, from `real_stakes_allowed`). The "Alt_OU" rule and `scan_alt_totals_market` are deleted: the alternate lines (where 1.5 lives) have been merged into the O/U scan since September, the second scanner was never called, and the status print and the track record listed it as a second enabled market. The comments beside `market_rules` no longer quote a return: they were buckets of 2 to 46 bets. Tests: `tests/test_edge_band_config.py` (bottom section), `tests/test_near_miss_logging.py`, `tests/test_page_scripts_parse.py::test_the_betting_pages_market_table_renders_what_the_engine_holds` (runs the page's renderer in node: `node --check` had passed a call to a helper the page never defined). **A rule on which bets are taken is measured on every priced match there is, not on the journal's last twenty: a bucket of twenty bets has a standard error of twenty points of ROI.**
- **No web "sentiment" waits behind a switch (2026-12-05).** Two modules, 1,780 lines: `scripts/prediction/sentiment_analyzer.py` (Gemini / Groq web searches per match scored into "fan confidence", "media hype" and a "sentiment edge") and `features/sentiment_analysis.py` (motivation and pressure "factors" from typed tables over the league position and cached headlines nobody fetched). Off behind `RUN_SENTIMENT` since May, never measured against a result (no archived prediction carries one). While off, every prediction row still carried a `sentiment_analysis` block of 0.5 / 0.5 / 0.5 / 0.5 / 0.0, the prediction page drew a Sentiment card that said "No sentiment data", the monitor kept a Gemini and a Groq key probe (the first described as "AI match reasoning", which is OpenAI's), and setting the variable would have moved a parlay leg's quality score by typed points (−10 / −5 / +5 / +3). All deleted with the pipeline's step 16, the incremental run's step 4, the validator's expected file, the `ai` extra's two SDKs and the `.env.example` keys. The 16 predictions on file are identical to the last digit. On the prediction page Conditions sits beside Cross-Market. `tests/test_health_report.py::test_no_sentiment_waits_behind_a_switch`. (The parlay generator whose leg score it would have moved was deleted the next day, see below.)
- **A goal row is the O/U models' numbers and one Poisson ladder; no side model writes a bet (2026-12-05, `scripts/models/over_under_model.py`).** `goal_predictions.json` carried `over_1_5` / `over_2_5` from the trained classifiers beside a total, a ladder (0.5 / 3.5 / 4.5) and "factors" from a team-strength table with stacked typed modifiers ("big stadium" +0.05 goals, "strong home favourite" +0.30, "derby" −0.20): Inter v Torino read Over 2.5 55% (the model) beside Over 3.5 45% (the table), a 10% chance of exactly three goals. On the O/U models' 1,520 walk-forward matches the table's total lost to the base rate on every line (z +3.8 / +4.0 / +2.5; squared error z +6.2). Now the total is the Poisson mean that gives the served Over 2.5 (`poisson_mean_for`; the 1.5 model's when it is the only one promoted), the unmodelled lines are that Poisson's (against the rate: 3.5 z −2.3, 4.5 z −2.7, 0.5 z −0.8; display, never a bet), the two sides share the total in the ratio of the xG models' numbers, and **with no promoted model there is no ladder and no total (None)**. `ou_poisson` (the second leg the ledger grades) is the Poisson of the xG models' own total. Two classifiers that contradict each other (Over 1.5 below Over 2.5: 1 of 1,520) are logged and left alone. Deleted with the table: the module's second list of "recommended" bets (`over_under_bets.json`: Over and Under, any line, raw price, no band) and four typed side models with theirs (`handicap_model`, `cards_model`, `btts_corners_model`, `ml_market_predictions`, plus `predict_walkforward_markets`, `italian_market_standards`, `generate_unified_report`, `generate_match_reasoning`, `build_team_rates`, `features/lineup_stats`): corners and cards had measured skill ≤ 0, both teams to score from the xG models' score matrix is z +0.01 against the base rate, the handicap table was never scored. The betting page showed their lists as bets ("Top Value Bet" on a match where the engine had selected nothing); its top block is the engine's selected bets now, the prediction page's permanently empty Match Intelligence card and `/api/match-intel` are gone, and the last files are under `data/upcoming/archive/side_models_removed_20261205/`. Both teams to score is a row of `extended_markets.json` (display, base-rate grade). **One engine ranks a match's angles** (`scripts/betting/picks.py` → `picks.json`): `betting_unified.best_pick_per_match`, an older ranking by edge against the best price on offer that called every ladder line "validated", is deleted, and the daily digest's "Best angles" lines read the pick engine's file (`notify.pick_headlines`: VALUE or in-band LEAN, nothing from a file older than 48h). Found by the review of that change and closed with it: (1) the row of a match with no model holds None where the old writer put a Poisson float, and `scan_ou_market` compared it with 0: a TypeError that ended the scan, so one fixture the engine could not score left the whole slate without a slip, a journal entry or a near miss. The scan asks `has_ou_model_leg` before it reads the number; a priced line with no model is named in the build WARNING only when it is a line the engine bets. The test that should have caught it fed a row typed in the test (a float); the tests now build their rows with `predict_goals`. (2) The digest's filter asked every pick for `in_band`, a key a VALUE pick (the engine's own bet) never carries: it dropped exactly the real bets; that fixture too was typed with a key the real row lacks, and is built by `picks.build_match_pick` now. A paper angle on a price nobody can take says "indicative price" (`price_is_takeable`). (3) `_make_bet`, the engine's market switches and the parlay filter asked the rule table with a default of ON: with the BTTS / corners / cards rules gone a bet there would have been built on the default band. **A market with no rule is off.** Tests: `tests/test_over_under_model.py`, `tests/test_best_picks.py`, `tests/test_aux_predictions_league_gate.py`. **A market gets a number on a page from a model that was scored, and a bet only from the engine's slip.** **A test's input is made by the code that writes the real one, or it tests a file nobody has.**
- **One engine prices a match; there is no second scanner (2026-12-05).** `scripts/betting/odds_edge_monitor.py` (960 lines, its own launchd job, `/api/edge-scan`) scanned the odds on disk against the predictions with rules of its own. Its O/U "model" was `over_25` on the 1X2 prediction row, a BOOLEAN ("the two xG numbers add up to more than 2.5") read as a probability: True was 1.0 and thrown away as "an edge above 50%" (7 of that evening's 9 priced matches), False fell back to a Poisson of the two xG numbers (Genoa v Torino Over 2.5 at 37.5% beside the engine's 48.4%), judged unshrunk against the engine's band. It kept a 1X2 "watchlist" (88 entries, never pruned) on a market that places no bet, a second in-play "value" detector beside `inplay.py`, and pushed "New Value Discovered" at urgent priority; off on the free plan as a daemon, it still ran on any GET of its endpoint. Deleted with its job (`install_launchd.RETIRED_JOBS`), `/api/edge-scan`, `/api/best-bets` (a typed "confidence x edge" re-ranking of the slip) and `/api/odds-improved` (no page called any of the three), the bot's unreachable "all bets" button and the `over_25` flag. The team page's "Over 2.5 YES / NO" was that flag: it is the O/U model's probability from the goal row now, or absent with no promoted model, and its "Market Edge" tile says what it is ("Model - Market, 1X2, no bet"). The last state files are under `data/betting/archive/edge_monitor_removed_20261205/`. The slip's `near_misses` are the watchlist; `picks.json` is the paper angles. Found on the same card: the team page took the FIRST row of the predictions file that named the club as its next match, and the file looks two rounds ahead in no order (Genoa's card showed Atalanta away on the 14th the evening before Torino at home on the 6th); it is the earliest fixture still to play, and the head-to-head beside it is that fixture's. `/team/<name>#next` opens on a tab. `tests/test_team_page.py` (bottom). **A number is read by the name of what it is: a flag called like a probability gets used as one.**
- **One record per bet: the journal (2026-12-05).** Five more files held bets or their closing prices, each with its own writer and its own lookup by club names. (1) `clv_history.json`, written at settlement by `scripts/betting/clv_tracker.py`: it found a bet's match by the two clubs alone, and a Serie A fixture comes round every season, so a February bet took December's price (Lazio v Atalanta: a "close" of 1.976 and a CLV of +64.5% on a home win journaled at 3.25; Genoa v Torino's draw 3.105 for 3.008). Both rows were put back from the August backup (`bet_journal.json.pre-settle-20260824`); the journal as it stood is `bet_journal.json.pre-clv-repair-20261205`. (2) A "CLV kill-switch" at the head of `apply_intelligence_filters` read that file (no bet on a market whose last 50 closing-line values averaged below zero): the number is the entry spread restated (0 of 50 below zero on O/U 1.5, 2 of 46 on 2.5), it never fired, and a market it blocked could place no bet to move its own window. (3) `placed_bets_log.json`: every run appended its bets and a second settlement pass marked them off the history snapshot; 133 rows, 21 of them "pending" for ever, and `/api/analytics` counted them into its totals beside the journal's. (4) `placed_bets.json`, a placement log the parlay generator read to know which singles were open. (5) `data/upcoming/bet_history.json`, settled by typing W / L at a prompt; gone since the rebuild, its reader printed the track record. All deleted with `clv_tracker.py`, `scripts/analysis/performance_tracker.py` (a third count of the same bets, no caller), the journal's February migration code and the analytics page's backtest block (no trainer writes those files); the last copies are under `data/betting/archive/second_bet_stores_removed_20261205/`. `clv_capture` is the ONE writer of a closing price, for the bet's own match only (`is_the_bets_fixture`: the clubs AND the day), replaced at every pre-kickoff cycle and frozen at kickoff; a quote of 1.0 or less is not a price. `save_bet_slip` journals the sharp entry quote with the bet (through `journal_real_bets`, next bullet), the parlay overlap read `get_pending_bets` (it went with the generator the next day, see below), and `/api/analytics`, its CSV and the page's CLV card are `ledger.get_metrics()` / `get_history_view()` (`metrics.clv` carries `positive_n` / `negative_n` / `sourced_n` / `by_market`; each history row shows its own closing price). **170 of the 174 closing prices on file name no source** (`sourced_n` 4): they are the deleted tracker's, read after the match, and the card says so in a line of its own; only the capture's are dated. A league chosen on the page is the ledger computed over that league's rows (`web/app.py::_ledger_metrics_for`): tiles, market table, open bets and closing prices all from one set of rows (the first version filtered the settled counts alone, and the Premier League view listed Serie A's open bet). The older sections below that name `clv_tracker` as "the other writer" describe what this replaced; `update_clv`'s rule that an untagged price never overwrites a tagged close stays. Tests: `tests/test_bet_journal.py::test_no_second_record_of_a_bet_is_written_or_read` (no module under the code folders may name one of those files outside prose), the capture tests above it, `tests/test_page_scripts_parse.py` (the analytics page rendered in node from a journal in `tmp_path`). **A lookup on a recurring event carries the date (the third time: the journal's dedup in September, the projections' "played" flag, this). And a count on a page has one source: two stores of the same bets disagree the day one of them misses a write.**
- **A real bet is taken at its own match's T-30 and stands once the match starts (2026-12-05, `betting_unified.journal_real_bets`).** Found by the review of the bet-record change. Every T-30 run prices the whole slate on fresh quotes and journaled every real selection on it: the run for Saturday's first kickoff put Sunday's bets in a day early (the timing measured at -5% against +63% inside 24h; /open-bets flagged them EARLY and nothing stopped them). The paper journal has had the window since the rebuild; the money path did not. And the runner journaled the same bets a second time (`run_full_pipeline._journal_current_bets`: fewer fields, a count of what it offered, not of what the journal accepted) and then withdrew every pending bet of a DATE the run had selected on and no longer listed: the run for the 20:45 kickoff would supersede the bet placed on the 18:00 match while it was being played, and a superseded bet is never settled (no row on file shows it happened: real stakes were rare after go-live). Now ONE function writes an engine bet: a selection is journaled only when its kickoff is inside `JOURNAL_WINDOW_H` (3h, the paper journal's and the pick journal's) and still ahead; no kickoff time on the odds row = not journaled and a WARNING naming the bet; a pending engine row (`pipeline_status: current`) is withdrawn only for a match this run priced (`kickoffs`), on that match's day, still inside its window and no longer selected; a match that has kicked off is never re-priced and never withdrawn. `save_bet_slip` logs "recorded N of M due now (K selected for a later kickoff, W withdrawn)". A row somebody else wrote (a promoted pick, a parlay placed through the chat) is not the engine's to withdraw. Tests: `tests/test_bet_journal.py` ("A real bet is taken at its own match's T-30": each fails with the window or the rule removed), `test_the_engines_bets_have_one_writer`. **The paper path and the money path are one rule written once: a fix that lands on one of two writers has not landed. And "withdraw what this run no longer selects" needs the list of what the run had an opinion on.**
- **The matchweek retrain is the three served models, each through its own gate (2026-12-06, `scripts/pipeline/weekly_retrain.py`).** The job first trained a three-model blend (XGBoost, LightGBM, CatBoost; an Optuna search of 2-3 hours whenever no tuned parameters were on file, which was always since the rebuild) that nothing has loaded since the served 1X2 became the gated model alone, called the models that ARE served "auxiliary", and recorded the matchweek as retrained only when the blend was "promoted". Now: rebuild the frame, keep a copy of the models (`archive/<timestamp>`), then `retrain_no_odds` (1X2, a subprocess), `retrain_xg_models` (in-process) and `_retrain_ou_classifiers`; the predictions are made again once, after all three, when anything was released, by the pipeline's own follow (next sentence but one of the "served rows follow the frame" bullet: the retrain ran the engine itself, on the fixture rows of before the frame it had just rebuilt, and logged "0 matches predicted with new model" over thirteen). **A held candidate is a verdict, a crash is an error**: the 1X2 trainer exits `EXIT_HELD` (3) when its gate holds the candidate (it exited 1, the same code as a traceback, and the job reported every held candidate as a failed retrain); the matchweek is stamped as retrained when every trainer ran to a verdict, and a dry run stamps nothing. `--quick` / `--full` are gone; `--check`, `--force`, `--dry-run`, `--rollback [VERSION]`, `--history` remain, and `cli.py ml retrain` calls the same functions. The Telegram card (`notify_retrain`) is one line per model: new model in use / kept the current one / FAILED. **The xG regressors have a trainer with a gate (`scripts/models/train_xg.py`).** It was `train_unified.py`: seven modes, of which the retrain used one (`xg_only`) and released whatever it had fitted when the process exited 0; the other six wrote model files with no gate (`fast` wrote `catboost_no_odds.cbm`, the served 1X2 model's own file, with no validation at all). `train_xg` scores the candidate walk-forward (the last five seasons, each predicted by a fit on the seasons before it) and releases the two files, their metadata and their out-of-fold predictions together only when `evaluate_gate` passes: Poisson-deviance skill >= 0.02 and paired z >= 2.5 over the training seasons' average on the same matches, not measurably worse than the regressors on file on the matches both have out-of-fold predictions for (`xg_oof.parquet`), and a final fit with at least 20 trees and predictions that vary. First release, 2026-12-06: skill +0.099, z 9.5 on 1,520 matches. **The engine's two typed corrections of those numbers are gone** (`XGPredictor`): 0.09 / 0.04 goals subtracted from every prediction (fitted in 2025 on regressors that read the odds) and a table that inflated the draw by up to 1.55 after the Poisson (on the present regressors' 1,654 out-of-fold matches: level with the plain Poisson, z +0.1, and it said draw 30.6% where 26.8% were drawn). The regressors do run high (home +0.14, away +0.07 goals): the trainer measures that shift walk-forward at every retrain (`ml.calibration.goal_shift_walk_forward`) and the engine applies it only while it ships (`served_goal_shift`, deviance z <= -2.5 on >= 200 scored matches; first run z -2.35: served as they are). The xG leg's 1X2 is `ml.poisson.poisson_win_prob`, nothing after it. Tests: `tests/test_train_xg.py`, `tests/test_weekly_retrain.py`, `tests/test_integration.py::test_the_trainer_has_one_job`. **A trainer has one job and one gate: a mode that writes a served model's file without its gate is a release nobody decided. And an exit code says which of "the gate said no" and "I crashed" happened, or the job that reads it cannot.**
- **A fixture is built on its calendar's matchweek, and a played day is built again as fixtures to say what else differs (2026-12-06, `health_check.check_served_replay`).** `_fixture_frame` gave every fixture "the round after the last one played in its season": one too many for each fixture of a round already begun (Monza v Como, the day after the round's first match: served as matchweek 15, 10 points / 15; trained as 14). `home_ppg_pace`, `home_relegation_gap` and the manager tenure columns read it, and that morning's retrain had selected the points pace for O/U 2.5 and both xG regressors. Found by `check_served_vs_trained` on five played matches, days after the first wrong row. A fixture now carries the calendar's own count (`roundInfo.round` in the fixtures file, `build_espn_record.matchweeks`: the home side's n-th league match; `_load_sofascore_fixtures` hands it on as `matchweek`), and one that comes without is counted by the same rule (`_nth_match_of_home_side`). **The replay is the check that does not wait for a match to be played:** the busiest played day of the last eight (`_day_to_replay`; a day inside a round, with results after it, so a training value that reads a later result shows too) is rebuilt as fixtures on the results dated before it and all ~866 model-eligible columns are put next to the training rows (~50 s; kept in `data/monitoring/served_replay.json`, taken again when the day, the feature code or the frame changes). A column it names is a WARNING with the model that reads it, and is not a candidate input for any trainer (`ml.feature_selection.unserved_columns` reads the file; the matchweek retrain takes the replay on the frame it has just rebuilt, `weekly_retrain._replay_the_frame`). Four days replayed on 2026-12-06: no column differs. It cannot see an input that leaks through a table other than the results (attendance, a list scraped today): the kept served rows can. **Rows are signed with the code that built them** (`built_by` = `features.build.feature_code_signature`, a hash of what each module of `features/` does: its syntax tree, docstrings dropped; it was the bytes, so a comment or a formatter pass made every kept row "earlier code"): `upcoming_rows_stale` calls rows of earlier code stale (the fix was on disk at noon and every fixture was still served the old rows until the settlement tick after the rule landed), and `check_served_vs_trained` compares a kept row only when today's code built it (`earlier_code` counts the rest): a fixed input was otherwise named for the 45 days its row is kept. Bump `SERVED_ROWS_EPOCH` when something outside `features/` changes what a fixture row holds. The retrain's summary line is each model's own verdict (`verdict_line`; it said "3 released" the morning O/U 1.5 was held). **Closed by the review of that change, the same day.** (1) The 1X2 trainer reuses its deployed list and never asked what a fixture is served: it went on fitting a column the replay had named while the xG and O/U trainers dropped it. `load_current_feature_set` selects a list from the frame when the deployed one holds an unserved input, and every trainer names what the replay made it drop. (2) **The frame is signed too** (`frame_built_by`: `build_features` writes the signature into the parquet's own metadata). A replay on a frame of earlier code named every column the code had since fixed, under today's signature, and the trainers read that list; a replay that failed left the file of the build before. Now the replay and `check_served_vs_trained` wait for a frame today's code built (the settlement job's follow rebuilds one that is not, see the end of this bullet), and `replay_named_columns` counts only a replay of the frame on file (`frame` in the state file). (3) The replay handed the pipeline no matchweek, so it tested the fallback and not the calendar's number; it carries the calendar's now (`_calendar_matchweeks`; `calendar_matchweeks` in the file). (4) A row is never built again once its match is played, so changes under `features/` that come faster than rounds are played leave `check_served_vs_trained` nothing to compare: `SERVED_TRAINED_BLIND_DAYS` (21) of that is a WARNING (`data/monitoring/served_vs_trained.json` keeps when it last compared). (5) A process that loaded the feature code before its last change (the dashboard) builds no fixture rows and takes no replay (`runs_the_code_on_disk`); the stale rule reads the code on disk. (6) `train_xg.release` moved the metadata and the out-of-fold file into place before the models; all four are staged, then renamed models first. `rollback` to a copy the retrain made removes what the copy does not hold (the out-of-fold predictions of regressors released after it) and keeps what it replaced under `archive/<timestamp>_before_rollback`; a hand-named folder removes nothing. A dry run sends no matchweek card. Tests: `tests/test_served_inputs.py` (replay section; `columns_built_differently` is the comparison, tested on its own), `tests/test_upcoming_feature_rows.py`, `tests/test_weekly_retrain.py`, `tests/test_train_xg.py`, `tests/test_no_odds_trainer_bootstrap.py`. **Closed by the second review, the same evening.** (7) Nothing scheduled built a frame again for its code: only `run_incremental` did, and no launchd job is an incremental run, so after a change under `features/` both checks said "OK, compared once it is built again (the daily run does)" until the next result was ingested, two weeks in the winter break. `predictions_follow_the_frame` does it first (`_frame_follows_its_code`, every five minutes with the settlement job, also in a calendar break; `frame_rebuilt` / `frame_error` / `frame_waiting`; verified live: the frame was rebuilt four minutes after this change landed), and a frame still behind `FRAME_BEHIND_CODE_MAX_H` (3) after the code last changed is a WARNING in both checks (`_frame_of_earlier_code`); the blind clock of `check_served_vs_trained` runs in that state too. (8) The signature was taken at its first call, which in a frame build was the WRITE: an edit that landed while the settlement job was rebuilding left a frame of the old code signed with the new signature, the exact frame (3) refuses. It is pinned when `features.build` is loaded, and a build signs with `signature_of_this_build()`, which is None when the code on disk moved under the build (an unsigned file is of earlier code to every reader, and is built again). (9) `replay_named_columns` answers [] both for "the replay named nothing" and for "there is no replay of this frame" (it raised, found no played day, met an unsigned frame): the matchweek retrain went on and every trainer selected from the whole frame. `ml.feature_selection.replay_gap` tells them apart and `run_retrain` trains nothing while there is a gap (the card names it; the matchweek stays owed). **The code is a source of a derived file like any table: sign what you build, both sides of a comparison, and a finding is of the files it was measured on. A rule every trainer must follow is enforced where the trainers meet (the candidate list), and a trainer that keeps its own list is asked by name.** **And a wait is a state with a clock: "OK, done at the next run" names the run and says when it is late.**
- **No parlay generator: a multiple is arithmetic on the engine's own bets, at a person's request (2026-12-06).** `scripts/betting/parlay_generator.py` (2,895 lines, step 25 of the full run) was a second scan of the slate with rules of its own. Its legs were the slip's selected bets plus "value legs" it priced itself (`load_all_value_legs`: raw `goal_predictions.json` probabilities, a bivariate-Poisson score matrix on the two xG numbers for same-game combos, a 1X2 blend it rebuilt), ranked by a typed "leg quality" score (threshold 30), a typed confidence map, "combo multipliers" learned from the journal's market pairs and a "draw quality boost", then given a Monte Carlo "hit probability" and a Kelly stake in EUR on /betting and Telegram `/parlays`. Measured on its own log before deciding (`parlay_history.jsonl`: 873 listed top picks, 2026-03-20 to 2026-12-06; 725 have a leg whose match is not in the match record (Premier League, or never played), 2 were listed after their first leg's match day; that leaves 103 distinct parlays whose every leg is a played Serie A match, each taken at its LAST listing before the first leg's match day and graded on `data/parsed/matches.parquet` with Asian-line settlement: push, half win / half loss). Flat one unit each: the hit probability averaged 48.2%, they won 36.9% (11 points overstated); ROI +4.2%, z +0.26, and z +0.17 with the first match day as the unit (29 days): not told apart from zero. By legs: two said 42.8% and won 50.0% (56, ROI +37.9%, z +1.6); three said 54.1% and won 24.4% (41, ROI −26.6%); four said 58.4% and won 0 of 6. "Draw specials" said 63.5% and won 1 of 16 (ROI −79.6%, z −3.9). The stake was Kelly on that probability, so it grew with exactly the legs count where the probability was most wrong. Its tracker (`scripts/betting/parlay_tracker.py`, the settlement job's step 2b) said "37 settled, ROI −2.9%": 836 of 873 rows are "pending" for ever, because a leg on a spread or draw-no-bet was never graded (`_check_leg_result` returned None), a whole Asian line was graded a loss at the push (`total_goals < line`), and a parlay the settling run did not finish was never looked at again. Deleted: both modules, step 25 (the number stays a gap, like 26), step 2b, the `parlays` block of `/api/betting` and the page's section, Telegram `/parlays` (command, button, help line, the prompt's hint), the "leg 2/3" and "parlay busted" lines of the goal and full-time cards (`live_bet_context` read the generator's report to say which listed parlay a bet was a leg of), and `backtest_unified --calibrate` / `--calibrate-only` (a "Beta K" table for the generator's confidence bands; no such file was on disk). The last data files are under `data/betting/archive/parlay_generator_removed_20261205/`. **What stays:** the chat advisor's `build_parlay` (`web/advisor.py::_tool_build_parlay`): a person asks to combine bets of the engine's own slip (`unified_bet_slip.json` `selected_bets`, nothing else) and may ask to place it; the journal row it writes (market `PARLAY`) and its handling in `live_bet_context`; `PARLAY_KELLY_FRACTION`, which that tool alone reads; the prompt's rules against recovery parlays. The engine's own `generate_accumulators` went with it (multiples of its selected REAL bets on typed thresholds: "safe" legs at a model probability of 70%, a comment quoting "+39% ROI in backtest" for a market switched off since June; written to the slip's `accumulators`, which no page, card or journal read), and so did the full run's "step 23": a first run of the whole engine on the default bankroll that printed a count before step 24 ran it again (every engine warning twice in the log). `tests/test_integration.py::test_the_full_run_prices_the_slate_once`. On /betting the "Filtered Out" and "Market Rules" sections hung after the parlay block; they hang after `#slate-end` now. Tests: `tests/test_health_report.py::test_no_parlay_generator_scans_the_slate` (no module under the code folders names the generator, the tracker or their files outside prose; no `parlays` key in the payload with a report still on disk; no command) and `::test_the_advisor_combines_only_bets_of_the_engines_own_slip`. **A product of probabilities multiplies their errors: a number that sizes a stake on a multiple is graded on multiples, by number of legs, before any stake is sized on it.**
- **launchd is the one schedule; the dashboard starts nothing by the clock (2026-12-06).** A second scheduler lived in `web/app.py`, one click on /system away ("Scheduling: Inactive", a toggle, three presets, an "Advanced Configuration" drawer): a thread that ran the full pipeline at 07:00 and 19:00 inside the web process (a KeepAlive process runs the code it was started with), fetched the per-event markets twice a day (the page's own estimate beside the field: ~504 credits a run, on a plan of 500 a month), took an odds snapshot every 15 minutes and settled every 30 through the matchday updater, all beside the launchd jobs that do each of those once. No `data/scheduler_config.json` was on disk: nobody had switched it on since the rebuild. Deleted with `/api/scheduler/toggle`, `/api/scheduler/config` and the page's controls; `/api/scheduler/status` is what the card always showed underneath (the launchd jobs, the automations that ride inside them, the match clock). The buttons for a person stay (`/api/refresh`, `/api/refresh/smart`, `/api/settle`), and so does the market-analysis loop (the books side by side and each price's movement: local arithmetic, keyed on `odds_full.json` being newer than its output). `tests/test_dashboard_ou_signal.py::test_the_web_process_runs_no_schedule_of_its_own`. **A switch that starts a second copy of a scheduled job is not a setting: it is the same job twice, on the day somebody clicks it.** **A third schedule sat in `scripts/pipeline/scheduler.py` itself, gone the same day:** a `daemon` mode on APScheduler (a package the project does not install) and a `cron-setup` printer, both on a typed table of "typical" kickoff times (12:30, 15:00, 18:00, 20:45) with a commit ONE HOUR before each and one settlement at 23:30; started by hand it would have run every job beside launchd's and journaled bets at T-60 of kickoffs nobody had read. `scheduler.MODES` is what `scheduler.py <mode>` accepts, and `tests/test_launchd_plists_vendored.py` holds every job's mode to it (a job asking for a removed mode exits 2 at every run, with its module still on disk) and fails on any import of a clock-driven scheduler. **The weekly CLV alert went with it** (`weekly-monitor`, Monday 06:00: "the last two weeks' mean closing-line value is 1.5 points under the two before"). A bet's CLV has a spread of 10.9 points and a fortnight holds one to four bets: with the journal's own 173 values shuffled over its dates (nothing changing) the rule fires on 31% of consecutive pairs, and 169 of those closing prices name no source. Deleted with `notify_clv_degradation` and the hand-run `scripts/analysis/clv_analysis.py` (a second pass over the journal that wrote "INCREASE STAKE" / "CONSIDER DISABLING" per market from five bets up; its last report, of March, is under `data/betting/archive/clv_trend_alert_removed_20261206/`). The CLV that decides anything is the gate's (`market_promotion`: same-book movement, z ≥ 2.5); the one on a page is the ledger's (`metrics.clv`). **An alert is measured like a model: how often does it fire when nothing happened?**
- **/projections puts what was measured first and shows nothing typed (2026-12-06).** The page laid four things over the score-range markets, none scored on what it showed. (1) Isotonic maps (`scripts/prediction/market_calibration.py`) fitted on the frame's strength-based Poisson and applied to the served 1X2 and to the xG models' Poisson: Milan v Parma read 76 / 19 / 11 (a sum of 106) beside the served 84 / 9 / 7; on the xG models' 1,656 out-of-fold matches the maps made six of eight markets worse (team totals z +5.4). (2) A "best bet" and a "best combo" per match (`best_bets.py`): probability minus a typed base rate from a table of June "trust" verdicts (`config/comparative_markets.json`, tuned on a record that no longer exists), with a HIT / MISS grade and a "missed opportunities" recap. (3) A second odds-comparison engine with its own Kelly (`odds_comparison.py`) for a Betfair snapshot (`betfair_feed.py`, `betfair_to_comparison.py`, T-30 step 5b) that no credentials have written since September; with none on disk the step pushed an urgent "turn the VPN on" card. (4) "Who makes more" rows served by a typed mode per stat. All deleted; the last Betfair snapshots are under `data/betting/archive/betfair_removed_20261206/`. **Who makes more is measured now** (`scripts/prediction/comparative_markets.py`): `price` is the one row builder (a match on the matches dated before its day; the old code priced a played fixture with its own match in each side's last ten), `validate` scores that row walk-forward against the base rate of earlier matches and writes `data/models/comparative/backtest.json`, and `/api/projections` shows a stat only while its gate passes (skill >= 0.02, z >= 2.5, 200 matches; no file, no row). First run, 2,019 matches from 2021-22: shots on target skill 0.083 (z 14.2), corners 0.052 (z 8.0), fouls 0.047 (z 9.7); yellow cards 0.008, not shown. The match's own Skellam alone, which the old page served for fouls as "signal", is not told apart from the base rate there (z 0.6) and is WORSE than it for corners (z -3.9): only the mix at `MODEL_SHARE` 0.3 passes. The total shots-on-target lines lost to the base rate (z +2.2 / +2.0) and the referee-based card and foul totals never had a row (no source names the referee before a match): gone. The weekly job's `who_makes_more` step re-takes the gate. On the page a card says what its number is in one of two ways only: a tier read from an engine's walk-forward file (goal-process, who makes more, each player market in the man's role, through `match_markets._player_tier`), or a named chip (`1X2 model`: the served 1X2 restated; `display`: the Poisson of the two xG numbers as computed). Measured cards are open, the rest is behind one fold. The three combo cards each listed all 21 combos (a third argument the helper ignored), and "win to nil" was computed by two functions. Tests: `tests/test_comparative_markets.py` (the page's whole script run in node on a payload the endpoint's functions built). **A label like "signal" or "validated" is read from a file a walk-forward wrote, at request time, or it is not on the page.**
- **The goal-timing gate scores the row that is served, and a row with no xG models behind it has no expected goals (2026-12-06, `scripts/models/goal_process.py`).** The simulator's tier A (Vince o quasi, first half, first team to score, half-time / full-time) was read from a backtest that simulated the feature frame's strength-based Poisson xG, an input no page serves: a page hands the simulator the goal row of `over_under_model.predict_goals` (the O/U model's total split in the ratio of the xG models' two numbers). `backtest` now rebuilds that row for every played match, with the same function, from the OUT-OF-FOLD numbers of the models in use (`xg_oof.parquet`, and the O/U trainer's `ou_<line>_oof.parquet`, kept beside each model since the same day: `train_over_under.persist_model` / `read_oof`, stamped with the model's `trained_at`) and simulates it on a profile fitted on the seasons before. On the same 1,520 matches (2022-23 to 2025-26) the served row has about twice the skill of the row the old gate scored (home win 0.139 against 0.081, paired z -3.8; every lead market z -3.3 to -5.8), and four markets it passes were shown as unmeasured. A market passes on Brier skill >= 0.02 over the earlier seasons' rate, paired z >= 2.5 with the match as the unit, and 200 matches of each outcome: 15 of 40 at the first run. **The gate file names the models it was taken on** (`inputs`: each model's `trained_at`); `gate_state` answers nothing for a gate of other models, so after a release every simulator row is tier B until the gate is taken again: the matchweek retrain does it after releasing an xG or O/U model (`_gates_follow_the_release`), `rollback` does it, the weekly job's eighth step `goal_timing` (`goal_process.retake`) re-takes the profile (6,215 matches; the file of 2026-12-04 was fitted on 2,280), the red-card multipliers (ten men 0.57, the opponent 1.63, on 1,202 matches; 0.49 / 1.68 on 370 in that file), the rare-event table and the gate, and `health_check.check_goal_timing_gate` WARNs on a gate that is missing, unreadable, unmeasured or of other models. Until this no scheduled job wrote any of the simulator's files. **The two O/U out-of-fold files on disk were taken once by hand** (each model's own feature list and parameters through the trainer's walk-forward on the frame of 2026-12-06: log-loss 0.5816 / 0.6982 against the metadata's 0.5832 / 0.6963, the frame having been rebuilt since each was trained); the next release writes the trainer's own. **Fixed with it:** (1) `served_rows` kept whole rows per input, so a long-lived process (the dashboard) went on serving the tiers of the gate it first read: the simulation is kept, the tier is read at every call; (2) a prediction row the xG regressors gave nothing for had `home_xg` / `away_xg` filled from the 1X2 probabilities by a typed formula: it is absent now (`ensemble_prediction_engine.served_expected_goals`), the pages show a dash (`xgFmt`), `check_served_1x2` names the fixture (`no_xg`), and the goal row, the simulator and the score-range markets show nothing for it; (3) the betting engine's two handicap scans (off) priced a normal curve of typed width (1.3 goals) on the xG difference, read as 1.3 v 1.1 for such a row: deleted with their rules (`tests/test_betting_logic.py::test_no_handicap_is_priced_on_a_typed_curve`), and the double-chance scan (off) is the served 1X2 added up, no longer mixed 40 / 60 with a Poisson on a weight nobody measured. Tests: `tests/test_goal_process.py`, `tests/test_train_over_under_gate.py`, `tests/test_weekly_refresh.py`, `tests/test_weekly_retrain.py`, `tests/test_served_1x2.py`. **A gate is of the inputs it was measured on: name them in the file, and refuse the verdict when they change. A backtest that feeds the engine a different input from the page's measures an engine nobody is served.** **Closed by the review of that change, the same day.** (1) The engine now writes `home_xg` / `away_xg` as None, and the prediction grader compared it with 0 (`feedback_analyzer.compute_xg_accuracy`): the first settled row of that kind would have raised inside the pipeline step's `except`, and `data/feedback/analysis.json` would have stopped being rewritten with no error anywhere; such a row is graded and left out of the xG error (`ARCHIVED_FIELDS` holds None, not 0). (2) `xg_oof.parquet` carried no stamp and was believed whenever the model files existed: a rollback to a hand-named folder (which removes nothing) put older regressors beside the newer ones' out-of-fold numbers, and the gate would have simulated one set of regressors under the other's stamp. `train_xg.release` stamps the file with the release's `trained_at` and `load_incumbent_oof` hands it back only beside the metadata that says the same (no stamp = nobody's; the file on disk was stamped once by hand: it was renamed into place in the same second as the models and their metadata and holds the metadata's 1,656 walk-forward rows). (3) The O/U blend share (`ou_blend_weights.json`, which the component ledger may deploy from a scheduled job) moves the served P(over), the total and the number the simulation is calibrated on: it is one of the gate's `inputs` (`ou_blend`, per line in use, read as `predict_goals` reads it) and the weights file is in `gate_state`'s cache key. The gate taken again on the three inputs passes the same 15 markets of 40; the out-of-fold O/U probability is rounded to four decimals as the engine hands it on (`predict_all_lines`), which the first version left out (no skill moves by more than 0.0004). (4) `build_goal_timeline` wrote the timeline and its universe with two plain `to_parquet` calls; it ran by hand before and runs from three scheduled paths now, beside a settlement job that reads the timeline every five minutes. Both are staged with `unique_tmp_path` and renamed together, the timeline (which holds the watermark) last. (5) A health-report test stubbed a typed list of checks and passed only while the live gate file said OK: it takes every registered check from the report's source (`tests.test_health_report._all_quiet`). **A file read beside a model is that model's only if it says so itself: "the model files exist" is not a stamp. And every input of a served number is an input of its gate, the ones a scheduled job may rewrite first.**
- **No tier A is a constant: the 1X2 row's is read from its release record (2026-12-06, `web/match_markets._one_x_two_tier`).** Every `1x2 finale` row of the match page and of the pick engine was tier A by a literal, the xG models' Poisson standing in for a model that is not on file included, and the players block carried one "A" over lines the floors' backtest had graded B or C. The 1X2 row is A only when the number is the gated model's (`one_x_two_source` "model") AND that model's release record says it beat the base rate on its gate folds: `retrain_no_odds_catboost.evaluate_gate` writes `vs_base_rate` (skill, pooled paired z, `min_skill`, `min_z`) into `release_gate` in every mode, so a model released on "not worse than the one on file" carries the number too (a record written in baseline mode before the key existed is read from its own fields: the model on file, skill 0.083, z 6.4 on 1,140 matches). Anything else is B, source `stand_in` or `1x2_model`. The players heading shows A only when every line under it is A; a line that is not shows its own tier. Tier A says "measured above the base rate", never "beats the price": the 1X2 model trails the price and places no bet. Tests: `tests/test_match_markets.py` (`test_no_tier_a_is_written_as_a_constant` reads the module's source), `tests/test_release_gate_relative.py`.
- **An O/U fold is predicted from inputs its test season had no say in, and the trainer searches nothing on the folds it reports (2026-12-06, `scripts/models/train_over_under.py`).** Found by the review of the goal-timing gate, which reads these out-of-fold numbers. The walk-forward used ONE input list for every fold, chosen on the importance averaged over all the folds' fits, and the fit of the last fold trains on the test seasons of the folds before it (the xG trainer has always chosen on the first fold's training seasons). Measured on the frame, same folds, 1,520 matches: O/U 2.5 log-loss 0.6924 with the one list, 0.6953 with a list per fold (+0.0029, paired z 1.0; in 2022-23, where the two lists share 14 inputs of 48, 0.6902 against 0.6995); O/U 1.5 0.5855 against 0.5853 (z −0.1). Not told apart, but in the direction of a walk-forward that flatters, and these are the numbers `market_benchmark` reads: the benchmark that lets a line stake real money (`price_evidence`). Now `fold_importances` fits once per fold on its training seasons (the same fits as before, no extra one), `selection_by_fold` gives each fold the list chosen from the fits of ITS training seasons and pruned on its training rows, `walk_forward_cv_binary(selected_by_fold=)` fits each fold on its list (`cv_metrics.selection` = `per_fold`, `fold_metrics[].n_features`), and the final model's list is still chosen on every fit. On the frame of that day, per fold: O/U 2.5 0.6953 against the base rate's 0.7014 (z +2.2) and the price's 0.6847 (z −2.88, no edge); O/U 1.5 0.5853 against 0.5831 (z −0.7, behind its base rate); both candidates would have been held by the promotion check (calibration gap against the model on file), so the models and their hand-taken out-of-fold files stand until a release writes the trainer's own. **Deleted with it:** the Optuna search (`--n-tune-trials`, `optuna_tune_binary`; off on the scheduled path): it chose the parameters by the walk-forward's log-loss on the test folds and the trainer then reported that walk-forward, the lowest of thirty tries, to the same benchmark. Its docstring gave the reason: "the fixed-param model gets log-loss 0.692, just barely failing the 0.69 quality gate. Tuning ... can close that 0.2% gap." **Not measured:** the 1X2 trainer reuses a deployed list that was chosen on the whole frame, its gate folds included. Its margin over the base rate is 0.09 log-loss (z 6.4) against a selection effect of at most 0.003 measured here, and it places no bet; the number is still flattered by an unknown amount. Tests: `tests/test_train_over_under_gate.py` (bottom section). **A walk-forward measures a procedure: every choice made with the test season in view (the input list, the parameters, the pruning) is part of what must be redone inside the fold.**
- **The risk gates are applied where a stake is made, through one function (2026-12-06, `risk_controls.money_verdict`).** The gates (`scripts/betting/risk_controls.py`, limits in `config/bankroll.yaml`: drawdown from the peak, a run of bets without a win, the bankroll floor, a per-family market stop) were applied by the morning / evening run alone, which places no bet. (1) A cut: `scheduler.run_pipeline` scaled the `--bankroll` it passed down, and `UnifiedBettingEngine.run` overwrites that with the live bankroll. The log said "Stakes reduced to 50%", /betting said "Stake Level 25%" (gate x0.5 · drawdown x0.5), the stake was the ladder's x0.5 alone. (2) A pause: it returned before the pipeline ran (no data, no predictions that day), pushed "Betting Paused", and the T-30 run, which journals the real bets and never asked the gates, went on at full stake. (3) A second read of the journal inside `run()` switched a stopped family's rules off inside `except Exception: pass`: nothing priced, no near miss, nothing said. (4) The gates' own journal reader answered [] for a journal it could not read: no bets, no drawdown, every gate open. Now `_make_bet` asks `money_verdict(read_gates(), market)` (once per engine instance, `_risk_gates`, also read at the head of every `run()` so `risk_state.json` is that run's verdict): a cut multiplies the stake once the slate is chosen (`apply_risk_cut`, after `select_books`: the stake floor, the 0.3% drop of a penalised bet and the exposure caps are all asked of the uncut stake), so it changes a size and never which bets there are (`stake_scale` on the bet is ladder x cut, `stake_note` names both); real stakes off (a pause, the bet's own family stopped, gates that cannot be read) leaves the selection priced and puts it on PAPER with the reason (`paper_reason`, also in the paper journal's `extra`); a stopped family no longer cuts the other markets' stake. The record is the ledger's (`ledger._settled_chronological`: the drawdown that cuts a stake is the one the pages show) and an unreadable journal raises; `read_gates` turns that into closed gates. The morning run asks the gates nothing; `_post_settlement_risk_check` is the announcement (a card for what CHANGED against the verdict kept in `data/pipeline/risk_check_state.json`: a pause that begins, another stake level, a market family stopped or back), and the T-30 no-bet notice names the paper selections with their reason (`notify_no_action(on_paper=)`: it said "nothing cleared the bar" over a selection kept on paper, which is what a paused book would have read as too). On the day: 18.7% off the peak of EUR 1,253.62 (191 settled real bets, every league and market since the first), so stakes are x0.5 on top of the ladder's x0.5; a sample O/U 2.5 bet went from 0.95% of the bankroll to 0.47%. **A pause does not lift by itself**: it is read from the real journal, which stops moving once real stakes are off (only bets already open can bring the record back); it lifts when a limit in `config/bankroll.yaml` is changed. A family's own stop is the same, and reads the family's WHOLE real record (no window; `market_kill_min_bets` 10, `market_kill_roi_threshold` -20, in the yaml since that day; on the day no family is stopped, 1X2 stands at -19.6% on 24 bets and places none). That file holds the starting balance and the risk limits and nothing else: its `kelly_fraction: 0.10` and five stake / exposure keys under "single source of truth for all staking parameters" were read by nobody (the Kelly in use is `config/settings.py`'s 0.15). The health card's "Pipeline will run predictions but skip betting" was not true either (nothing reads that status before a bet) and says so now. Tests take an empty record by default (`tests/conftest.py::_risk_gates_read_no_live_record`; a stake asserted in a test halved on the day the live bankroll was 15% off its peak) and `ledger_in_tmp` points the gates at its journal through the production reader. Tests: `tests/test_risk_gates_reach_the_stake.py`, `tests/test_post_settlement_risk_check.py`, `tests/test_notify_dedup.py`. **A rule that protects money is applied by the code that stakes it and tested there: a verdict that is logged, shown on a page and pushed to Telegram is not thereby applied.** **Closed by the review of that change, the same day.** (1) The engine was one of THREE writers of real money and the first version gated it alone, with a test that pinned exactly that: the promoted-pick mirror (`market_promotion.journal_promoted`) and the chat's placements (`web/advisor.py`: place, place all, a parlay) read nothing. The chat reads the slip on disk, sized under the gates of the run that wrote it: a settlement since then could pause the book and "place all" journaled the pre-pause stake. All three ask `money_verdict` on the gates as they stand; real stakes off writes nothing (also at a stake the person typed: a pause is not a size), a cut brings the slip's stake to the level of now (`_stake_under_the_gates`), and the prompt tells the model to give the reason and offer no way round. The test lists every caller of the journal's writer; a new one fails there. (2) **A bet on the journal was ticketed, and somebody may have placed it.** One T-30 run journals every selection inside three hours, so the 12:00 run tickets the 15:00 match; a result at 14:25 moves the gates and the 14:30 run halved the row's stake (the P&L of a placed bet computed on half of it) or, on a pause, withdrew it as "no longer selected" (a superseded bet is never settled). A pending row keeps the cut it was ticketed at (`risk_scale` on the row, `bet_journal.ticketed_risk_scale`), and a run's PAPER candidates are `held`: their pending rows stand and the log names them. (3) A stopped family moved no stake level, so nothing announced it: no card, no alert, "Risk: OK" on /betting over the one family that bets going to paper. `stopped_families` is the one reader; the settlement card, the ledger's alert (CRITICAL, with a pause), /system and /betting all name the family. (4) Closed gates never reached `risk_state.json` (the pages went on showing the last good verdict) and the settlement check read the gates with its own call, which raised where the engine pauses: both go through `read_gates` now. (5) The pause card was sent again by every bet that settled during the pause. (6) No test ran the production reader of the settled record (`ledger_in_tmp` handed the gates a copy of its body, so the old `except Exception: return []` could have come back green); it does now, on a journal cut off mid-write. **"One reader applies it" is a claim about every writer: list them from the code (who calls the journal's writer), never from the one you were fixing.** **Closed by the second review, the same day.** (1) **`add_bet` had lost the journal's lock.** `ticketed_risk_scale` was put between `@_with_journal_lock` and `def add_bet`: the decorator went to the new function, and the one writer every real bet goes through read and wrote the journal with nothing held (the settlement job writes it every five minutes: a settled row put back to pending, or a new bet gone while `journal_real_bets` counted it recorded). 256 tests passed. Listing the writers from the code found seven more that never had it: `update_clv` (the closing-price capture, every pre-kickoff cycle), the paper journal's withdrawal, the chat's cancel, update and parlay placement, and two hand-run repairs (`backfill_clv`, `repair_settlements`). All hold it now; a read (`get_pending_bets`, `ticketed_risk_scale`) takes none, the journal being replaced whole by a rename. `test_every_write_of_a_journal_is_made_under_its_lock` walks every `_save_journal` call under `scripts/` and `web/`; `test_a_journal_writer_waits_while_another_holds_the_lock` holds the lock and calls the writers. (2) **The limits are read when the gates are** (`risk_controls._limits`, again whenever `config/bankroll.yaml` changes), not at import: the dashboard and the Telegram bot kept the limits they were started with, refused a placement on a limit already raised and rewrote `risk_state.json` with the old verdict under an engine staking on the new one. A limits file that is on disk and cannot be read closes the gates (`load_bankroll_config(strict=True)`; it was the hardcoded copy, in silence). Tests read the hardcoded copy, never the live file (`conftest._risk_limits_are_not_the_live_files`): the limits are a person's to change. (3) `journal_real_bets` counts a row somebody else wrote as `theirs`, not `recorded`. (4) **A ticket that stands keeps its match's one slot** (`standing_tickets` in `select_books`): the engine's own row of a selection that is paper now (Over 1.5 ticketed, its line back on paper, and the next run would have taken Over 2.5 on the same match as well), and a row a person placed by hand, which the engine never replaces (the portfolio skipped every pending row of a priced match as "will be replaced by the current run"). A promoted pick's mirror and a parlay take no slot: they are other books, and a slot they took would have the engine withdraw its own ticket a cycle later. (5) "Update the stake" in the chat is a writer too: a raise asks the gates (a pause or the market's own stop refuses it; less money or another price is always taken), and a parlay placed again does not write over its settled row. (6) **A journal that cannot be parsed is never written over.** `_load_journal` answered "no bets" for a damaged file, and the next `add_bet` added its one and saved: the file, every settled bet in it, replaced by a journal of one row (a comma left out in a hand edit is enough). A reader is still answered; the dict is marked (`metadata.unreadable`) and `_save_journal` raises on it (`tests/test_bet_journal.py::test_a_journal_that_cannot_be_read_is_never_written_over`). The engine's two reads of the pending exposure follow `bet_journal.JOURNAL_PATH` (they named the file themselves, so a test with its journal in `tmp_path` sized its book on the live one). **A decorator belongs to the `def` under it: a function put between the two takes it, and nothing fails. A lock is guarded by a test that holds it.**
- **An always-on process ends itself when its code changed on disk (2026-12-06, `scripts/utils/service_code.py`).** launchd keeps three processes alive for days (dashboard, live loop, Telegram bot) and each ran the code it had loaded at start until somebody remembered `launchctl kickstart -k`: the live loop asked Sofascore for a day after the fix that stopped it, the dashboard served the gate tiers and the risk limits it had first read. About once a minute each asks `service_code.report(<job>)`: its own loaded modules whose file is newer than the process (start time from the process table; a file dated in the future says nothing until the clock passes it, or the service would restart every minute). With any, and nothing in hand, it ends and launchd (KeepAlive) starts it on the code on disk. "Nothing in hand" is the service's own rule: the live loop is not polling a match (`run_live_loop`; `stopped_at` is read back from the status file at start, it lived in memory and a restart in the tail of a window polled a finished match four more times); the bot is between two polls (`_ends_for_new_code`, also while it waits for its token) and hands the next process its place in Telegram's queue (`data/.telegram_restart_offset.json`, read once, under 300s old; a start with no handover skips the queue as before, so a command that took an action is never run twice); the dashboard has no request, no chat answer still being streamed (`service_code.holding` around the advisor's stream: the request ends long before the answer) and no job on its threads (`web/app.py::code_watch_step`; launchd kills the children of a job that ends, a pipeline run among them). A process started by hand in a terminal is not launchd's (`XPC_SERVICE_NAME`) and only says so. Each keeps what it found in `data/monitoring/service_code/<job>.json`; `health_check.check_services_run_the_code_on_disk` WARNs on a service behind for 3h, behind and started by hand, or silent for 15 min. Proven live: one touched module, both the dashboard and the bot on a new pid within the minute. Tests: `tests/test_service_code.py`, `tests/test_live_loop.py` (bottom). **A change to a file is not deployed until the process that loaded it is gone: the process checks, nobody has to remember.** **Closed by the review of that change, the same day.** (1) Ending at the first idle minute after ANY write started a service on half an edit or on a syntax error, and launchd starts that once a minute until somebody mends the file (before this change a tree that did not import could not touch a running service). A service asks `service_code.ending` before it goes, and stays up for four reasons: `settling` (a changed file is younger than `SETTLE_S`, 90: a formatter pass, a checkout; nothing is said), `uncommitted` (one of the files holds a change git has not been given, `service_code.uncommitted`: work in hand. While these very fixes were being written the bot was started on the first file of an edit of three, ten minutes before the third was saved, and crashed on a name the first no longer had; that tree imported. **The commit is the deploy: a service restarts within two minutes of it**, a change left uncommitted for a day is a WARNING, and a machine where git cannot be asked falls back to the other checks), `broken` (a new interpreter cannot import the repository modules the process has loaded, `import_error`; kept in the state file, tried again when the files change and every 10 minutes, named by the health check at once. A module is asked for by its path, `web/app.py` = `web.app`: the first version asked for the keys of `sys.modules`, the dashboard's hold its own file as `__main__` and `__mp_main__`, and on its first real try it could never end. The check had been tested on stand-in modules only; `test_the_services_own_modules_import_in_a_new_interpreter` runs it on the real ones. The interpreter that tries the code starts no work: `import_check_only`, asked by `web/app.py` before its market-analysis thread) and `not_cured` (the process before this one ended for these very files as they still are: a module whose file never existed, a start time misread; ending again would loop). (2) Every start of the live loop took the last "start" pressed on /live as new (a request is consumed by its timestamp, which lived in memory), armed and polled four times: the request on file at start is the last process's unless it is under 120s old (`_request_of_the_last_process`). (3) The dashboard's job flags were set by the thread's first line, after the request that started the job had been let go: each is set before `Thread.start()` (a second click no longer starts a second job either). A streamed answer is in hand from the moment it is handed to the server (`holding` is a class; a generator began to count at its first piece). The last look and the exit are one step (`close_if_idle`): a request that arrives after it is answered 503 with `Retry-After`, not cut. (4) The bot's handover is tested by driving `run_bot` against a stand-in Telegram (ended for new code, a handler that raises mid-batch, a stop signal); the test before read the function's source. Not done: the health check's "silent for 15 min" is wall-clock time and would name all three right after a wake; this Mac is set never to sleep (`pmset`: sleep 0). **A process that restarts itself needs what a deploy has: is the change finished (committed), does the new code start.**
- **The command line is the rebuilt system's, and nothing names a referee or vetoes a bet on a label (2026-12-06).** `cli.py` still offered the old system: `scrape-fixtures` (FBref), `fetch-referees` (worldfootball), seven `ml` commands for the three-model blend (`train`, `train-rich`, `optimize`, `evaluate`, `importance`, `backtest`, `ablation`: they wrote `<type>_latest` model files with no gate and read the closing prices as inputs by default) and `features --season`, which built ONE season and wrote it over the whole frame. Now: `features` (no season), `fetch-odds`, `fetch-transfers`, `fetch-weather`, `import-historical`, `status` (the record's tables with their size and date) and `ml retrain / retrain-history / rollback` (`weekly_retrain`'s own functions). `ml/training.py` keeps `_strip_meta` and `walk_forward_validate`. `import-historical` was broken on the real files and nobody knew: a cached season file with blank trailing lines came back as rows of NaT (four rows for two matches), and it is tested now on files as the site serves them (`tests/test_historical_import.py`; from an empty folder it rebuilds 8,110 results in 22 seasons). Deleted with the commands: `ml/draw_specialist.py` and its two scripts (a draw model whose inputs included the half-time score and the closing price; nothing read its output), `scraper/referee.py`, and `scripts/prediction/referee_integration.py`: typed lists of "home-favouring" and "strict" referees ("91.5% accuracy") waiting for a `referees.json` somebody was to type by hand, asked by the engine at every run. **Nobody names the referee before a match** (ESPN's officials list is empty until the whistle), so no label, no page line ("TBA: assigned closer to matchday") and no advisor field carries one; the second league's dormant script dealt its fixtures round a typed pool of names "so the detail page shows the referee section", gone too. The referee of a PLAYED match is the record's column; the frame's `ref_*` columns stay and are no trainer's candidate input (`unserved_columns`). The 12 predictions on file are identical to the last digit. **The factor veto went with it** (`_VETO_FACTORS`: a "cold home side" or an "away-favouring referee" refused a result-market bet; evidence a journal bucket of 8 bets; unreachable, the result markets being off) with the `vetoed` pill tier on the dashboard and the prediction page. A prediction row reaches `_make_bet` for its league alone. Six pre-rebuild guides under `docs/` (user guide, development, troubleshooting, architecture, data dictionary, experiment tracking: FBref as the source, a blend with a "deep learning" leg, `log_experiment.py`) are deleted; the README was rewritten against the code. Tests: `tests/test_cli_commands.py`, `tests/test_served_1x2.py::test_no_referee_is_named_before_a_match`, `tests/test_near_miss_logging.py::test_no_situation_label_vetoes_a_bet`. **A command that still runs is a promise: one that writes a served file with the old system's rules is one typo from being kept.**
- **A fixture is scored on the row the feature build made for it, or not at all (2026-12-06, `ensemble_prediction_engine.FixtureRows`).** The engine kept a second feature builder, 1,150 lines: a fixture the pipeline had no row for was put together from each club's last played match (its PRE-match state, one match stale: 8 of 126 model inputs exact when measured in August) and tables of "sensible defaults", and served under the model's name with a warning. A fixture that DID have its row went through the same code and then through `_inject_odds_into_features`, 400 lines that added the day's odds as columns and recomputed the interaction columns over the pipeline's own; and every prediction row carried a `momentum_analysis` block of typed composite scores no page drew. Measured before deleting, on the twelve fixtures on file: all of it together moved no input of any served model (none reads a price), and the predictions file written without it is identical on every key but the two removed (`feature_source`, `momentum_analysis`). The engine is 2,000 lines of 3,600. `FixtureRows.row_for` hands every predictor the fixture's row with its blanks left out (each `_prepare_features` fills a blank as its trainer did); a fixture with no row has no prediction, is named in the file's header (`no_row`) and by `health_check.check_served_1x2`; `EnsemblePredictor.predict` takes no form file. Deleted with it: 600 lines of `features/enhanced_momentum.py` (big-win, comeback, late-goal and pressure "momentum" with typed weights; the build calls `add_momentum_features` alone) and `tests/test_upcoming_feature_parity.py` (the deleted builder's formulas). **The calendar became a source of the rows in the same change** (`features.build.fixtures_without_a_row`, read by `upcoming_rows_stale`): the rows are built for the next ten days as of the build and the horizon moves with the clock, so a fixture comes inside it between two builds; with no stand-in row it would have had no prediction, and a health warning on a normal week, until the rows turned a day old. `fixture_row_key` (home, away, day) is the one key, the engine's and the rule's; `build_upcoming_feature_rows` takes its horizon from `match_timing.UPCOMING_HORIZON_DAYS`, the one the prediction run lists its fixtures by. A fixture the build cannot make a row for is named in the follow's `served.error` and tried again after `FOLLOW_RETRY_MIN`. The real-engine tests (`tests/test_ensemble_predictions.py`) score the fixtures on file: they named a match by hand and got the stand-in row. Tests: `tests/test_served_1x2.py` (`test_a_fixture_with_no_row_has_no_prediction`, `test_no_second_row_builder_is_left_in_the_engine`), `tests/test_upcoming_feature_rows.py` (every number of a served row reaches the models as the pipeline wrote it; the calendar rule). **A fallback that builds a model's input another way is a second model nobody trained: with no row, say so and serve nothing. And when a stand-in is removed, find what it was quietly covering for (here, the gap between two row builds) and close that at the source.** **Closed by the review of that change, the same day.** (1) A fixture with no row was still scored when a leg that needs none answered (the line-up leg, the price): the engine asks for the row first and has no prediction without it, whatever else answered. (2) A model that holds a share and could not score the row was dropped from the mix and the other legs were served under its name; the mix is not served without it (the stand-in answers alone, named, or nothing does). (3) The incremental run counted an engine that wrote nothing as a refresh and made the goals file again from the predictions of the run before (`run_full_pipeline._predict_again`). (4) The follow's record of a step it could not bring up (`data/pipeline/served_follow_state.json`) was the retry clock's alone and a log line: with an engine that writes no file when it can score nothing, the last `predictions.json` stays on disk and every check that reads it finds a healthy file. `health_check.check_served_follow` reads it (WARNING naming the step, why, and when it was last tried), and a mark is forgotten the moment its file is no longer behind, whoever built it, and in a calendar break. (5) **A break in the calendar is an empty run with nothing wrong.** The horizon is ten days and the winter break thirteen: every morning and evening run of it would have logged "No upcoming Serie A matches found!" and "Prediction step wrote nothing" as errors. The engine answers `{"idle": ...}` when the calendar lists no fixture inside the horizon (`match_timing.fixtures_due` == 0; a calendar that cannot be read is None and still an error), and both reporters of an empty run ask `_an_empty_run_is_wrong`. Found while testing it: the console formatter wrote its colour onto the log RECORD, which every other handler then formats, so `logs/pipeline.log` and `logs/errors.log` held `[\x1b[31mERROR\x1b[0m]` and a search of either for `[ERROR]` found none of the 84 there (`logging_config.ColoredFormatter` puts the record back; the console is coloured for a terminal only). **A state file a job keeps for itself is a finding nobody reads: give it a check, and clear it when it is no longer true.**
- **A season is derived, never typed: two more forms of the annual fuse (2026-12-06).** (1) **Who was promoted** was a table typed one line per season (`config.leagues.PROMOTED_TEAMS`, 2017-18 to 2026-27) and the five-substitution flag a set of seasons that ended at 2026-27. A season nobody had typed read as "nobody was promoted" (`home_is_promoted` 0 on every row) and `five_sub_era` went back to 0, served to O/U 1.5 (reads `home_is_promoted`) and O/U 2.5 (`home_previously_in_league`), both trained on the typed seasons. The only guard was a test that fails on the first suite run after 1 August, which no scheduled job runs. `features.creative_factors.new_to_the_league` reads it from the frame: a club that was not in the league the season before; a fixture row is served what its played row is trained on; blank where the frame does not hold the season before (2005-06). The flag is a comparison (`FIVE_SUBS_FROM`). Measured: for each of the ten typed seasons the record names the same three clubs; the rebuilt frame differs in the eight promoted columns only, and only before 2017-18 (0 on every row there; real values now), the fixture rows and the 12 predictions are identical. `*_seasons_since_topflight` for a club the frame has never seen is the number of seasons the frame holds before the row, capped at 10 (it was 10 whatever the frame could know). (2) **The transfer path** defaulted to the literal "2026-2027" in the launchd job (`refresh_transfers --season`; launchd passes none), three dashboard routes and seven functions behind them: no day after 5 February 2027 was inside "the" window, and from the summer of 2027 the job would have re-read last season's squads twice a day, saying nothing was wrong. `config.settings.transfer_season()` is the default (the season being played; from 1 June the one about to start) and a function behind the job takes `season` with no default. The Wikipedia cross-check kept one season's page titles and its clubs in Wikipedia's spellings: `wiki_pages(season)` derives the titles (own summer, own winter from 1 January, then the winter before for loan returns; on the live pages "winter 2025–26" is January 2026, so the typed table would never have read January 2027) and the clubs are the season's own through `normalize_team`. `roster_reconciliation` named two rosters by typed ids beside a derived filename. Guards: `tests/test_creative_factors.py::test_no_feature_is_read_from_a_table_of_seasons` (`features/` and `config/leagues.py`: no dict keyed on a season, no collection of two or more), `tests/test_no_season_literals_in_paths.py::test_no_season_argument_defaults_to_a_typed_season` (a parameter named `season`, `--season`, `.get("season", ...)`). (3) **A promoted club's weather** needed a line in a second table kept by hand (`scraper.weather.TEAM_TO_CITY`), guarded by a test alone; a club missing from it got no weather with one WARNING in the fetch log and no line at all on the fixture path. `scraper.weather.match_places` is the one rule for a played match and a fixture: the town on file, and for a club with no line its ground in `features.venue.SERIE_A_STADIUMS`, the table `check_stadiums_on_file` asks for the day the club has a fixture. A town on file is kept (all 8,118 matches resolve to the place they did before). Found beside it and NOT changed: `matches.parquet.venue` is a third table typed by home club (`scraper/historical.TEAM_VENUES`, today's stadium names; blank for seven clubs), while the ESPN index holds each match's own ground and city from 2010-11 (41 home matches in another city; its 2011-12 season files Fiorentina under Siena's ground of the same name). The weather and the travel distance of those matches are the home town's; joining the real place needs the fixture row to carry it too (DATA_CATALOG, "Who owns which cell"). (4) **The clubs of a season** were three answers. The chat resolved a name against two lists typed per season (`config.team_names.SERIE_A_2026_27`, `PREMIER_LEAGUE_2026_27`: "roll BOTH lists every August"), the injury fetch read the match table alone (no row of a season until its first match: three weeks of every August on the whole id table), and the transfer job's Wikipedia cross-check read nothing on a day Transfermarkt named no clubs. `scripts.utils.match_timing.clubs_of_season(season, league)` is the one answer: the calendar's clubs and the match table's together, EMPTY when neither holds the season (cannot tell, never last season's), kept per pair of files and re-read when either changes. The two lists are deleted. `web/advisor._resolve_team` answers in order: the canonical name, a nickname, the one club that begins with what was typed, the one club that holds it; more than one fit is nobody (the old loop walked a set: "ven" was Venezia or Juventus by the order of a hash). (5) **One Transfermarkt id table.** `scraper/injuries.py` kept a second one (24 clubs); the correction of 2026-12-04 (Cremonese 2239, Pisa 4172, from the league's own pages) landed on `scraper/transfermarkt.py` alone, so either club's injury list would have been asked of somebody else's page the season it came back up. The injury fetch imports the other module's table (`tests/test_injury_club_list.py` fails on a `*_TM` table typed there again). (6) **The fantacalcio season** was the literal "2026-27" in the tracker and the forecast ledger: `live_scores.fanta_season()` reads the calendar at every call. The ledger is keyed by round number, and round 3 comes round every season: a ledger of last season read as this one's had `snapshot` refuse every round it held and `frozen_entry` hand the advisor last year's eleven as the forecast in play. A file that says another season is not read, and `_save` sets it aside under `data/fantacalcio/archive/`. The advisor's round history (`xi_advisor._history`) was read once per process, in a dashboard and a bot that run for days; it is re-read when a round file is added or rewritten. Tests: `tests/test_season_rollover.py` (bottom; no name in `config/team_names.py` may carry a season), `tests/test_fanta_tracker.py` (bottom), `tests/test_no_season_literals_in_paths.py` (the guard now reads `scripts/data/` too: it skipped any path with a folder called `data`, the transfer job it was extended for included, and it follows a module constant into a default). **What a promoted club needs by hand is its ground (`features/venue.py`), its Transfermarkt id (`scraper.transfermarkt.SERIE_A_TEAMS_TM`) and its spellings (`config/team_names.py`). The first two are named by the health report from the day the calendar lists the club, about three weeks before its first match (`check_stadiums_on_file`, `check_transfermarkt_ids_on_file`: both ask `clubs_of_season`; the stadium check read the fixture rows alone, ten days ahead), the third by an ERROR of the record build and a failed step of the weekly job.** **A value typed per season is right until the season nobody typed, and a test that fails after the rollover guards nothing on a machine nobody is watching: read it from the record or the calendar.** **Closed by the review of that change, the same day.** (1) "Cannot tell which clubs play" (an empty `clubs_of_season`: neither file readable, or the first days of August) made every team tool of the chat answer "Team 'Inter' not found", and ten advisor tests passed only while the live tree held the season. `web/advisor._season_clubs` then resolves against every club the name map knows and logs it once; the tests read a `tmp_path` tree. An answer from a file that could not be read is not kept by `clubs_of_season`. (2) The ledger's `_save` set aside whatever season was on disk, in either direction: a process that loaded before the season turned and saved after it moved the NEW season's file into the archive and, one save later, wrote its old rounds over the archive of the season they came from. `_save` writes this season's ledger only, never onto an archive file already there, and keeps a file it cannot parse (`pred_ledger_unreadable.json`; it was read as "no forecast yet" and written over). The digest, /system and the scorer check opened the file themselves: `pred_ledger.season_rounds` is the one reader (`LedgerUnreadable` is not "nothing stored"). (3) The path guard read only `2026_2027`: the fantacalcio spelling (`2025_26`) and a spreadsheet passed, and `web/app.py` was allowed whole for two files it no longer names. It reads all three spellings (a short one is a season when the second year follows the first, which is what tells it from a date), `.xlsx`, and allows per line; a stale allowance fails. The four lines it allows are the 2026 auction's tools. **An allowance is of a line and says why; one that covers a file covers everything typed into it later.**
- **A live card names a bet by its fixture, not by its two clubs (2026-12-06, `live_bet_context.on_this_fixture`).** The goal, score-change and full-time cards and /live "Your Bets" looked the journal up by the club names over every row it has ever held. With no bet placed since the rebuild, the weekend of 5-6 December was told "You have 3 bet(s) on this match" (Lazio v Atalanta), "bets won, +EUR 60.26" (Genoa v Torino) and "bets lost, EUR -9.43" (Milan v Parma): each a bet on last season's meeting, at the priority of a match with money on it (it passes quiet hours). A row is a bet on the match when the clubs AND the day agree (the closing-price capture's rule, `clv_capture.is_the_bets_fixture`, one day of slack; a row with no date is nobody's; a match the backup feed gave no kickoff is one of today's, `live_monitor._fixture_day`). A superseded row is not a bet (withdrawn before kickoff, no stake, never settled: the cards counted it and its stake). `bet_tracking` in the matchday file was append-only: at every poll it is cut to the rows a journal bet of this fixture stands behind, open or settled (`_drop_rows_of_other_fixtures`; a journal that cannot be read drops nothing). The in-play paper grader (`inplay.settle_for_matchday`) had the same lookup: a pick left pending met the same key a season later and would have been graded on that score. **The settlement tick is whole on every day** (`scheduler.run_settle`): it returned before its ingest and the follow on "not a match day and nothing pending", a branch never taken because twelve superseded rows of last spring counted as pending; everything keyed on "the settlement job's next tick" (a released model or a change under `features/` followed within five minutes, a paper pick graded when its stats land) held only while those rows stayed in the journal. Tests: `tests/test_live_bet_context.py` (top section), `tests/test_inplay.py`, `tests/test_post_settlement_risk_check.py`. **The fifth lookup by the clubs alone (the journal's dedup, the projections' "played" flag, the closing prices, the results): a fixture's key is its clubs and its day, everywhere a row of one season can meet a match of another.** **Closed by the review of that change (2026-12-07).** (1) The cut of `bet_tracking` was tested on a stand-in reader that raised; the journal's real reader answers "no bets" for a damaged file and never raises, so the first poll after a cut-off write would have dropped every row on /live with the minute and score each bet was decided at. The cut reads the journal itself, strictly (`live_monitor._journal_bets_of_record`: `get_pending_bets` / `get_settled_bets(strict=True)` raise `bet_journal.JournalUnreadable`), and its test damages a real file. (2) Two more lookups by the clubs alone: the chat's `get_results` attached last season's settled bet to this week's result of the same pair (`result_is_for_bet` now; a result nobody can date is nobody's), and the smart refresh graded each new result against the first archived prediction that named the two clubs, into a field no page read (deleted: the grader is the one grade). **A reader that answers "nothing" for a file it cannot read is safe to show and unsafe to delete by: whoever drops or replaces on its answer asks strictly.** **And its review, the same day.** A journal that parses into the wrong shape (`"bets": []`, a row of `null`) was not marked unreadable: every reader raised AttributeError, the live loop lost each poll to it, and because the cards a poll sends are latched on the matchday in memory and saved at the poll's end, the kickoff, half-time and full-time cards would have gone out again at every poll. `bet_journal._check_journal_shape` marks such a file like a cut-off one (readers are answered, writers refuse), the tracker is `live_monitor._track_bets`, and `poll_once` saves in a `finally` whatever the tracker met (the error still ends the poll and is logged). **A step that records "sent" in memory must reach the disk before anything after it can fail.**
- **The money has one count, and a page's note is counted from its payload (2026-12-06).** (1) `/performance`, `/api/performance` and `scripts/betting/benchmark_tracker.py` showed the journal cut at a typed date (2026-04-10) as "before and after the improvements": a list of April's changes ("1X2 disabled", "Kelly: edge-quality multiplier", most deleted since) beside a second count of the bets; the Telegram /bankroll card carried the same block. Deleted with the nav entry. (2) The chat's `get_betting_performance` made a pass of its own over the journal file: win rates by "confidence" label and edge bucket, a best and a worst "pattern" from three bets up, each settled bet joined back by its two clubs with no date, and the prompt had the model coach on them ("You've been hitting 68% on O/U picks, trust this one"). It is the ledger's payload now (`ledger.get_metrics()`; ROI with its standard error) plus `_bet_markets_verdict` (each bet market: real or paper, the gate's reason, its real record against the bar, from `market_promotion`'s state file); the prompt says a slice of a record inside its own error is no reason to take or skip a bet. The greeting's open-bets reminder reads the journal (`get_pending_bets`; it read `pending_bets.json`, a file nothing writes). (3) /rosters said "~79% of players show a wage" from a July measurement typed into the template while no salary file was on disk (Capology answers 403 from this machine; the weekly step keeps trying) and all 578 rows read "no wage data". `/api/rosters` counts it (`salaries`: `state` ok / no_file / unreadable, `with_wage` of `players`, `as_of` = the file's date) and the note is drawn from that; with no file the page says so once and no row carries a wage line. A player Transfermarkt lists with no value has `val` None, and the season in the title is `transfer_season()`. Tests: `tests/test_advisor_tools.py` (bottom), `tests/test_rosters_page.py`. **A share of anything on a page ("N of M", a percentage) is counted from the rows being shown at that request: a figure typed beside the data is true on the day it was typed.** **Closed by the review (2026-12-07).** `bet_markets[].money`, which the prompt tells the model to quote, read the promotion state alone: with the book paused or the O/U family stopped it would have said "real" over selections all going to paper, with a stake level short of the drawdown cut, and it never listed a promoted pick market. `_bet_markets_verdict` asks `risk_controls.money_verdict` on the gates as they stand, like every writer of real money (`risk_gates` holds their words, `stake_level` is ladder x cut), and lists every market with status `promoted`. A salary file with its wages as text answered 500 for the whole Squads page (`state: unreadable`, "annual_gross_eur is not a number"; a side cell that is not a number is blank).
- **One engine prices a player prop: the pick engine (2026-12-06).** Beside `picks.py` stood a second scanner, `scripts/betting/player_prop_odds.py` + `prop_tracker.py`: its own fetch of the player prices the pick engine already buys (two regions, eight credits a match, a `player_props_T60` stage of the match clock), a name matcher that ended on "same surname" (Lautaro Martínez's model number against Josep Martínez's price), an edge against the raw best price, tiers A / B / C typed from the edge size, a multiplier on the model's number from twenty settled rows, a Kelly fraction, and a ledger of its "value bets" shown on /betting as a Props tab with a hypothetical Kelly P&L. Off on the lean odds profile, so nothing had been written since the rebuild; one plan upgrade from running. Measured on its own ledger before deleting (`prop_ledger.json`, March to September): 88 settled, the model said 35.6%, the price implied 30.8%, 18.2% hit; one unit each, ROI -54.8% (z -4.8). This is the "props -54%" the promotion gate was written against. Deleted with the stage, the full run's step 22, the settle button's prop step, `/api/props/*`, `/api/live/props/<match>`, the Props tab and the chat's `bookmaker_goalscorer_odds` field (read from the scanner's odds file with a club-substring lookup; the prompt says the tool carries no bookmaker price). A player prop is a row of the pick engine: paper at EUR 10 until its market's settled record clears `PROMOTION_BAR`. Same commit, same rule: `auto_settle` appended the journal's totals to `pnl_history.json` at every settling run (a second count; the chat's bankroll tool read it under two keys the rows never had, and quotes the ledger's `periods.last_7_days` now), and `/api/dashboard` carried `alerts` from `data/betting/alerts.json`, a file nothing writes. The data files are under `data/betting/archive/prop_scanner_removed_20261206/` and `second_counts_removed_20261206/`. `tests/test_health_report.py::test_no_second_scanner_prices_player_props`. **A market has one scanner. A second one is found by listing who FETCHES its prices: two fetches of one market are two engines.**
- **A price is shown as it is: no typed signal stands over it (2026-12-07).** A layer of labels was computed from the day's prices at every run: a "steam" flag (the largest change of the three 1X2 prices above 0.15 odds points, a threshold reconstructed from old logs: the same 0.15 is a sixth of the way from 1.90 to 2.80 and a rounding step at 9.00), a "sharp direction" (the sharp books two points above the others), an "actionable" divergence, "cross-market signals" ("offensive dominance": the favourite is short and Over is likely), a 0-1 "market intelligence" score averaged from them, and an entry timer (ENTER NOW / WAIT / AVOID). They refused or scaled a bet with a side (`apply_intelligence_filters`: x1.15 / x1.10 / x0.7 / x0.5), the timer's AVOID took a bet off the slate, the score sat on every prediction row, and five pages drew them as badges (STEAM on the dashboard row, "Sharp Money" and a 0-1 "Confidence" on the match page, "Odds drifting toward" on /betting). Measured before deleting, on every priced match since 2019-20 (football-data.co.uk opening and closing prices): "offensive dominance" fired on 50.0% of 2,788 matches and Over landed 58.8% against the price's 57.8% (z +0.7), "defensive signal" on 39.5% (55.2% against 55.2%); with a price shortened or drifted by two points of probability or more (2,789 matches) the outcome landed 1.5 to 2.8 points from what the price it moved TO said, z between -0.9 and +1.5 in the four cases; Pinnacle and the market average are the same forecast (log-loss 0.9634 against 0.9635, z -0.5 on 2,477 matches; two points apart on 0.2% of them). A label said what the price says. Deleted: `features/market_intelligence.py`, `features/cross_market_analysis.py`, `scripts/betting/entry_timer.py`, steps 7 and 8 of the full run, `apply_intelligence_filters` with its two loaders and `ValueBet.entry_timing`, the labels in `odds_movement.json` (`is_line_move`, `is_steam_move`, `direction`) and in `bookmaker_analysis.json` (`sharp_direction`, `divergence_actionable`, `outliers`), the engine's two market-intelligence blocks (the second called the module with three arguments it never took: a TypeError on every fixture of every run, caught and logged at debug), `/api/odds-timeline`, and `weather_integration.get_weather_impact` (rain +0.20 goals and +3.2% home win, wind -0.22 goals, cold +5% cards, "based on validated analysis", written into `weather.json`; nothing had measured them and no served number read them). **What stays, as numbers:** `odds_movement.json` (each 1X2 price at its first capture inside 48h and now, the difference, the number of captures, the hours between), `bookmaker_analysis.json` (the sharp books', the soft books' and the market's de-vigged 1X2 and the largest gap between them), the match page's "Prices" card, the Markets tab of /betting, and `weather_labels` (rain / wind / cold: a name on a chip, no number). The chat's `get_match_context` looked for the fixture among the TOP-LEVEL keys of `weather.json` and `odds_movement.json` and for the books under a key the odds file does not have: it never returned weather, a movement or a price, and did return `cross_market_signals` whole. It is the weather labels, the two prices with the hours between them, the books side by side and each price with `takeable` / `why_not_takeable` (`price_is_takeable`) now, and the prompt names those fields. The dashboard's local loop (`web/app.py::start_market_maintenance`) rewrites the two files when `odds_full.json` is newer than the older of them: `odds_tracker.market_analysis_lag`, the one rule, which the incremental run asks too (it had a six-hour clock of its own: the same comparison taken again and one more copy of the same prices kept). Both files are written by every run of the chain, also when there is nothing to compare (an empty `matches`): the books comparison used to be left alone by a run with no per-book prices, so the books of an earlier price list stood beside today's odds and the rule answered "behind" at every look; a per-book price file that is on disk and cannot be read is an ERROR and leaves the comparison as it is. The /system "Odds Snapshot" button reported every snapshot, good or bad, as "Failed: unknown" (the status route never returned the result); it does now. The last files are under `data/upcoming/archive/market_signals_removed_20261207/`. Not touched: `steam_move_flag` and `line_vel_*` in the feature frame (`features/odds_features.py`: closing-line columns of played matches, kept out of every model's inputs by `ml/data.py`). Tests: `tests/test_market_prices.py`, `tests/test_advisor_tools.py` (bottom). **A label over a price is a second forecast: measure it against the price it is laid over, on every priced match, or show the price.**
- **Where to open it (2026-12-07):** `https://nicolas-mac-mini.tail305580.ts.net:8444` (`tailscale serve --https=8444` → 127.0.0.1:5001, tailnet only) or `http://nicolas-mac-mini:5001`, from any device on the owner's Tailscale. `web/app.py::client_allowed` answers loopback and Tailscale addresses only (the streaming hub's rule); the home Wi-Fi gets 403. The mini had Tailscale DNS off (`tailscale set --accept-dns=true`, set 2026-12-07); with it off no ts.net name resolves there.
- **Every call to the model passes arguments its SDK takes, and the chat's spend has its own file and a budget (2026-12-07).** The day the API keys came back, three things that had never run since the rebuild met for the first time. (1) The chat's SDK (the `ai` extra, `anthropic`) was not installed on this machine, so neither chat could answer; it is at 2.17.0 now. From 2.0 the SDK speaks API version 2026-10-21, which refuses `temperature` / `top_p` / `top_k` on every model, and its `messages.create` no longer takes them: the web chat's fact-check (`web/advisor.py::_verify_answer_critic`) passed `temperature=0`, raised a TypeError before leaving the machine, and was caught under `except Exception` as "Answer critic failed" at WARNING. An answer with no note under it looked checked. The argument is gone (no setting replaces it); an API that does not answer is a WARNING, anything else an ERROR with its traceback. `tests/test_model_calls.py` reads every `messages.create` / `.stream` call in the tree (four: the chat's stream and fact-check, the bot's free text and photo question) and holds its keywords to the installed SDK's own signature. (2) The chat counted its spend into `data/api_usage.json`, which is the Odds API's credit ledger: two ledgers in one file, each read whole and written back by its own process, and nothing read the chat's count. It is `data/monitoring/chat_usage.json` now, and `web.advisor.chat_budget` reads today's row against `CHAT_DAILY_USD` (default 2): past it `/api/chat` answers 429 and asks no model. The Telegram bot keeps its own cap, in calls a day (`TG_AI_DAILY_CALLS`). (3) **No test sees this machine's credentials** (`tests/conftest.py`, top): with `ODDS_API_KEY` in `.env` two scheduler tests asked the Odds API for its event list and the suite went red, after months of passing on a machine with no key. Every credential name `.env.example` documents or `.env` sets is `""` in the environment before any project module is imported; every loader of `.env` lets a name already in the environment win, and the three readers that open the file themselves (`notify._load_env_key`, `telegram_bot._get_env`, `live_monitor._get_footballdata_key`) now do too (they read the file for an EMPTY name). `tests/test_no_real_network.py` (bottom) names a credential and never shows its value. The two chats name their models apart: web `claude-sonnet-4-6` / `claude-haiku-4-5`, Telegram `claude-sonnet-5` / `claude-haiku-4-5`. Proven the same day with one real question through `/api/chat` on the restarted dashboard ("How is Lautaro Martinez doing this season?"): one tool call (`get_player_stats`), a streamed answer, two phrases flagged by the fact-check ("elite volume", "he'll be ready"), three requests and $0.033 on the usage file. Not run: the Telegram bot's free-text path (its own loop, on `claude-sonnet-5`); the request shape was checked with a free token count only. **A best-effort step still logs its own bugs as errors: "it never breaks the answer" is not "it never says it is broken". And a suite that is green only on a machine with no keys has not been run on the machine that bets.**
- **Setup:** Python 3.13 in `.venv`; `uv pip install --python .venv/bin/python -e ".[dev,ai]"` (`ai` is the chat's SDK: without it the web advisor and Telegram free text cannot answer); torch is optional; libomp notes in `.claude/MAC_MINI_ENV.md`.

## Architecture
- **`cli.py`** — Main CLI entry point for running pipeline steps
- **`config/`** — Configuration files
- **`features/`** — Feature engineering modules
- **`ml/`** — Model training, ensemble logic, prediction generation
- **`models/`** — Model definitions and utilities
- **`scraper/`** — `espn_archive.py` (the match record), Transfermarkt, weather; the Sofascore / FBref / Understat scrapers are refused from this machine
- **`parser/`** — Data parsing utilities
- **`pipeline/`** — Pipeline step orchestration
- **`scripts/`** — Standalone scripts (scraping, data processing)
- **`storage/`** — Data storage abstractions
- **`web/`** — Flask dashboard
- **`tests/`** — Test suite
- **`data/`** — Parquet files, trained models, cache (in .claudeignore — 5GB+)

## Code Navigation — ARCHITECTURE_MAP.md — grep before code-reading

**`ARCHITECTURE_MAP.md` at project root is the per-file navigability map for all CODE** (the data equivalent is DATA_CATALOG.md). Before you Grep/Read your way through the tree to find where something lives, **grep ARCHITECTURE_MAP.md first** — it has one entry per file with: what it does, what it imports / is imported by (which function does the talking), liveness (🟢 live / 🔧 one-shot / 🧪 test), a quality grade, and "to change X, the file is Y".

- **When to consult it:** "where is X handled?", "what calls Y?", "is this file dead?", "what's the entry point for Z?", any orientation or refactor question.
- **Companion `CLEANUP_PLAN.md`** holds the kill-list, keep-list (valid one-shots — do NOT delete), merge surface, and the rule that **zero importers ≠ dead** here (scripts/ are launchd/cron/subprocess-invoked).
- **Entry points** are the 15 launchd plists + `web/app.py` + `cli.py` — listed in ARCHITECTURE_MAP.md's "Entry points" table. That table IS the command/subscription surface.
- The import/liveness facts were derived mechanically (AST + plist scan), not narrated — trust them. If the map contradicts memory, trust the map. If a file moved/was deleted after the map was generated (2026-06-01), regenerate the relevant section.

## Commands
```bash
python3 cli.py                # Main CLI
python3 -m pytest tests/      # Run tests
ruff check .                  # Lint
mypy .                        # Type check
```

## Key Facts
- **Model performance:** see `MODEL_STATUS.md` — read live from `data/models/universal/over_under/ou_*_catboost_metadata.json` (the models that place bets) and `catboost_no_odds_metadata.json` (1X2, display only). NEVER quote a hard-coded accuracy here or anywhere else.
- Serie A only since 2026-12; the per-league machinery (deployment_state gate, paper track) is still there for a second league
- Time-decay weighting, 2017+ training window
- Betting leaks patched (odds NOT used as input features)
- Odds backfill via historical API

## Model performance — ALWAYS read metadata, never quote markdown

**Which model is "the model" (settled 2026-09-04):** the betting layer bets ONLY O/U Over
(lines 1.5 / 2.5; the 1.5 line comes from the alternate-totals feed, merged into the same scan) — see the market config in `scripts/betting/betting_unified.py`.
The 1X2 ensemble feeds the dashboard, Telegram and the fantacalcio fixture card, not a
single enabled bet (1X2 betting off since 2026-04 at −20% ROI, DC dead since 2026-06).
So "how is the model performing right now?" is answered in this order:

1. Run `python3 scripts/diagnostics/print_model_status.py` — it reads the O/U metadata
   (`over_under/ou_{1_5,2_5}_catboost_metadata.json`) AND `catboost_no_odds_metadata.json`.
2. **PRIMARY — the O/U section**: holdout log-loss vs naive, calibration gap, the last
   promotion decision (`promotion.promoted` / `reason`), and realised CLV + ROI on settled
   O/U bets from the journal. An O/U model that fails its gate is the headline, not a footnote.
3. **SECONDARY — 1X2**: `cv_summary.last3_accuracy` (walk-forward, last 3 eval seasons).
   Ceiling 53–55%; anything above ~56% is leakage or fiction. It is proven at ceiling
   (2026-06-04) — do not re-run accuracy hunts.
4. If you see a markdown file claiming a number, the doc is wrong — fix or delete it.

## Dashboard match table — column rules (settled 2026-09-04)

The `/` match table (`web/templates/dashboard.html`, fed by `/api/dashboard`) is a
**betting surface for the market that is actually bet** — O/U Over 1.5 / 2.5. It is NOT a
1X2 display. Until 2026-09-04 every one of its ten columns (PRED, H-D-A, xG, EDGE, CONF,
FLAGS) described the display-only 1X2 ensemble, EDGE was 1X2 model-minus-market on the
pick, and the footer counted "+3% model edge" for a market switched off since April.
Nothing on the row drove a bet.

**The row is five columns, ranked by how often a value in it flips a decision:**

| # | Column | What it is | Source |
|---|---|---|---|
| 1 | **Bet** | The gate's verdict: `selected` > `candidate` > `near_miss` > `none` / `no_edge` / `gated` / `no_odds` / `no_model` | `unified_bet_slip.json` (selected_bets, near_misses) + `betting_candidates.json` — **read, never recomputed** |
| 2 | **KO** | Kickoff. Timing IS the edge (>24h-early bets −5%, <24h +63%). Also disambiguates a blank pill: hours out = not scanned yet, minutes out = rejected | odds `commence_time` |
| 3 | **O/U Over** | `O2.5 63% vs 47% +15.3` — model Over prob at the bettable line vs de-vigged market (Pinnacle, else consensus, ≥3 books), raw gap | `goal_predictions.json` + totals; `web/app.py::_ou_signal` |
| 4 | **XI badge** | Conditional, zero cost when absent (the STEAM badge was deleted 2026-12-07 with the typed market signals) | lineup source |
| 5 | **Match** | Row key, not a signal. Row click opens `/prediction/<slug>` which has everything else | — |

**Rules:**
- **Every column must be justified against the market that is bet.** A 1X2 quantity
  (pick, H-D-A, 1X2 edge, confidence bucket, home/away xG split) never returns to the
  main row. The prediction detail page owns them. Don't add a hidden/expandable 1X2 row
  either — it was tried the same day and cut: the row click already goes there.
- **The Bet column shows the gate's OWN output.** Never recompute an edge in the dashboard
  and label it a verdict — shrinkage and the per-line bands live in
  `betting_unified.py`; a recomputation drifts silently. The O/U column's raw gap is the
  INPUT and is labelled as such; the pill is the DECISION.
- **NEAR means a positive edge under the bar (2026-12-05).** The slip files every post-edge rejection under `near_misses` so that "0 bets" can be audited, and the pill called all of them NEAR: nine rows of nine read "NEAR O2.5" with edges down to −20.9% against a 4.5% bar. A rejection at an edge of zero or less is `no_edge` ("NO EDGE O2.5 −20.9%", quiet row, same tier as no signal; footer "N priced, no edge"). The sign is the gate's own `edge_pct`; nothing is recomputed.
- **A blank pill is not "no edge".** The slip is a T-30 artifact by design (candidate mode
  does not write it), so a match >30 min out legitimately has no verdict. Label it
  "no signal in the latest scan", never "rejected". The footer shows scan age for this
  reason — keep it.
- **Never merge two orthogonal signals into one badge.** CONF (max 1X2 prob, bucketed)
  and EDGE (model − market on the pick) looked like the same thing and were not: Man City
  vs Coventry was VERY HIGH with −10.3% edge. CONF was cut because it restated the H-D-A
  bar, not because it duplicated EDGE.
- **Stale-odds muting targets classes, not column positions** (`.ou-cell`, `.bet-cell`,
  `.dash-row__badges`). `nth-last-child` selectors broke every time a column moved.
- **The table is scanned for the exception, then that row is read alone — design for
  triage, not comparison and not isolated reading.** Within a day group rows sort by
  verdict tier (selected > candidate > near miss > none > no odds/model), then kickoff;
  verdict rows are highlighted, no-signal rows recede at 55% opacity (full on hover),
  gated-league rows collapse behind a one-line "N gated · show" toggle (EPL was 7 of 10
  rows on a Saturday, all saying GATED). The O/U cell is fixed-width right-aligned
  sub-columns so the eye can run down the column. Never re-sort by kickoff alone: the
  row that matters would be buried under seven that don't.
- **Staleness is per row and per artifact, not one global age.** Header dots stay small:
  the loud states are (a) the age ON the Bet pill when the verdict predates the current
  odds fetch by >30 min ("NEAR O2.5 +6.6% · 8h", amber border), (b) the O/U cell going
  amber when kickoff is inside 2h and odds are >30 min old, (c) the 24h DO-NOT-BET banner
  that mutes the numbers. The quick strip reads the SAME ages/thresholds as the header
  dots (60m / 6h) — it used to be a third clock with a 12h bar that said "Data fresh"
  under an amber dot. The footer names BOTH verdict clocks (slip vs candidates) when they
  differ by >30 min, so a pill saying 8h never sits under a footer saying "scan 3h".
- **The page is live, not a screenshot.** Until 2026-09-04 the table rendered once and
  every "Xm ago" was a string frozen at load — a tab left open an hour still said
  "Odds: 7m ago" and the stale banner never fired. Now `renderDashboard(data)` is
  idempotent and re-runs every 30s from the cached payload (ages, pill ages, per-row
  odds check, banner all re-derive); `pollDashboard()` + `loadQuickStats()` re-fetch
  every 60s while visible and on tab focus (local JSON reads — `record_predictions` on
  the endpoint dedups by match+date, so polling is safe); changed cells and stat values
  flash amber 2s; a verdict tier change toasts; a change that would re-sort rows is HELD
  while the cursor is in the table (amber chip in the header, applied on mouse-leave or
  click). Keep it that way: any new number on the page must be re-derived on the tick
  or diffed on the poll — a static string with a timestamp in it is a lie in 30 minutes.
- **Any new column needs a rank in the table above and a reason it beats #5.** If it
  cannot flip a decision, it belongs on the detail page.
- Tests: `tests/test_dashboard_ou_signal.py` (every verdict tier, line choice, thin
  markets, gating, Pinnacle fallback, null lists in the slip).

## In-play paper engine (built 2026-09-05) — measured first, money never

Nicola's ask: "Atalanta went up, put €10 on Roma winning." Measured on the Roma–Atalanta
price path before building: the Odds API in-play feed lags the pitch by minutes (the first
snapshot after a goal already carries the repriced line), Pinnacle does not reprice in-play
through it, the in-play overround is ~7% vs 5% pre-match, and there is no execution API. So
`scripts/betting/inplay.py` is a PAPER engine: `goal_process.simulate_from_state` prices the
match from the score + minute on the board (baseline = the pre-match MARKET via
`market_profile`, deliberately not model xG, so the question is whether the conditioning
beats the books' repricing given the same information), `live_monitor.poll_once` prices
every live snapshot (`snapshot.fair` / `fair_totals` / `best_edge`), takes one paper pick per
selection per match after a score change (1X2 only; edges above the journal's 12% cap are
counted, never journaled) into `data/betting/inplay_journal.json`, and settles at the whistle
with CLV against the NEXT snapshot — the price a human could actually have taken.

- **No hand-set thresholds (2026-09-05).** A pick must clear the snapshot's OWN overround
  (`sum(1/odds) − 1`, the price of betting into that book at that moment; measured median
  6.9%, p10–p90 4.8–8.0% on 1,536 in-play snapshots) plus 1.96 × the Monte Carlo standard
  error of the fair probability (`sqrt(p(1−p)/n_sims)`). That replaces `EDGE_MIN` / `FAIR_MIN`
  / `MAX_MINUTE`: a late state needs no minute cut-off because the fair price goes to 0/1
  and the edge vanishes; a rare outcome needs no probability floor because its interval is
  what it is. `pick.floor` / `pick.margin` on every pick say what it had to beat. The fair
  price is first shrunk toward the market by `shrink.w_latest` in the backtest file — a
  weight fitted WALK-FORWARD (Brier on earlier matchdays only, never the one it is applied
  to, None below 200 rows); `skill_blend_vs_market_walk_forward` next to
  `skill_raw_vs_market_same_rows` says whether shrinking helped (first run: w stayed 1.0
  through the season, the two numbers are equal). The backtest re-runs after every
  settlement (`auto_settle`, next to `settle_picks`), so the live hook always reads the
  latest weight and gate.
- **The stand-in baseline window is measured too.** A match with no pre-match line (122 of
  156 stored entries before the same-day fix) takes its first 0-0 snapshot as the line only
  inside `baseline_fallback.window_min` in the backtest file: `measure_baseline_window`
  tracks mean |in-play − pre-match| by minute at 0-0 on the matches that have both, and
  the window ends the minute before the drift first exceeds the simulator's own Monte
  Carlo noise on a coin-flip (`mc_se(0.5, N_SIMS_LIVE)` = 0.0065). First measurement, 34
  Serie A matches: drift ≤ 0.005 through 10', 0.007 at 11' → window 10 (the old literal,
  now re-derived every backtest; `BASELINE_WINDOW_SEED` is only the no-file fallback).
- **De-vig is the power method, not proportional (2026-09-05).** Proportional de-vig spreads
  the margin evenly, so a 1.01 favourite read as a 92% market probability and the engine
  claimed +7.6% on a 3-0 lead (three such picks in the sample, all "won" for nothing, hit
  rate 0.77 → 0.58 without them; the Monte Carlo floor is zero at p = 0.998 and cannot catch
  it). `devig` now solves p_i = q_i^k with Σp = 1, which loads the margin on the longshots.
  On the same 44 matches the skill leg went 0.018 → 0.024 and the state-change picks went
  17 at +0.4% (next price) → 8 at −42%: the "edge" at extreme prices was the de-vig.
- **Only Serie A is priced (`PROFILE_LEAGUE`).** EPL has no fitted goal-process profile; until
  2026-09-05 live entries carried no `league` and 33 EPL matches were scored with the Serie A
  hazard, red-card multipliers and calibration (skill 0.008 mixed → 0.018 Serie A-only on 44
  matches). The monitor now stamps `league` on every entry (Odds API sport key, else
  `infer_league`); an EPL snapshot gets `inplay_note` and no fair price.

- **Read the verdict from `data/models/inplay/backtest.json`, never from a doc.** The gate is
  skill vs the in-play market's own 1X2 probabilities (≥ 0.02 on ≥ 200 snapshots) AND the
  state-change paper picks at the NEXT snapshot's price meeting `PROMOTION_BAR` (≥ 50
  settled, ROI > 0, z ≥ 2.5) — `gate.skill_leg` / `gate.record_leg` in the file, both required
  (`gate_verdict`). Until 2026-09-05 evening the code checked skill only, and the day the
  de-vig was fixed the skill leg crossed 0.02 while the record was 8 picks at −42% — the
  file would have said "passes". The first two runs of 2026-09-05 FAILED it (skill went
  −0.001 → +0.008 once red cards and the closing-line baseline landed; still short), so
  `inplay_pings` defaults OFF (the /live "In-play" select turns the Telegram ping on) and
  the paper record keeps growing regardless. The Roma case itself was negative value: fair
  P(Roma) from 0-1 at 81' = 3.4% vs market 10.0. The file also carries `model_variant` —
  the same engine on our archived pre-kickoff xG instead of the market split — and on the
  first run it was WORSE than the market baseline on every number; the market baseline
  stays primary until that flips.
- **The gate number carries a confidence interval — read it before arguing with the point
  estimate.** `skill_ci95_by_match_bootstrap` (matches are the clusters; snapshots of one
  match are not independent) spanned roughly −0.05..+0.07 on the first 64 matches: the
  sample cannot tell the simulator from the market in either direction. More matchdays,
  not more modelling, is what narrows it. `skill_pickable_window_le85` is the same number
  on the minutes the engine can act in (the after-85' bucket is where the old wall-clock
  minute was most wrong); the gate stays on the full window.
- **Snapshots carry the ESPN clock and score while the fast tick is fresh** (`score_source:
  espn_fast`, `clock`, `added_time`; `live_monitor.fast_state_for_snapshot`). Before this the
  minute was wall-clock time since the listed kickoff with a fixed 15-min interval, and the
  score lagged the pitch by minutes — a fair price for the wrong state. Stored snapshots
  from before 2026-09-05 still have the estimated minute; the backtest inherits that noise.
- **Red cards ARE modelled, from a measurement, not a guess.** `goal_process
  --measure-red` writes `red_mult` into `profile.json`: goals after the FIRST red of a match
  over what the league's per-side per-bin rate expected in the remaining bins (Serie A
  2017-26, n=606, ten-man side ×0.62, opponent ×1.53, split-half 0.64/1.71 vs 0.67/1.52).
  `simulate_from_state(red=(h, a))` applies it per card; the live engine reads the cards
  off `live_events` (`reds_at`). A refit (`--fit-profile`) keeps the measured `red_mult`.
- **The totals lines in a snapshot are NOT live prices** — they are the pre-match lines the
  feed carries along (the first backtest "found" Over 0.5 @ 2.32 in the 84th minute at 1-0).
  Totals fair prices are computed for the card and never picked.
- Baseline order: `pre_match_odds`, else the last pre-kickoff line in `data/odds_snapshots/`
  (`live_monitor._closing_line_from_snapshots`), else the first ≤10' 0-0 snapshot; a match
  with none of those is skipped and counted (`matches_without_baseline`).
- Re-run after more matchdays: `python3 -m scripts.betting.inplay --backtest`. Promotion to
  real stakes goes through the same bar as every other paper market (`market_promotion.py`),
  never by hand. Tests: `tests/test_inplay.py`.

## Goal-process simulator (settled 2026-09-05) — what it is and is not

`scripts/models/goal_process.py` samples minute-resolved goal paths (92 bins, league hazard,
score-state multipliers) and prices every market that depends on WHEN a goal happens or on a
LEAD existing at any moment: Vince o quasi, 1° tempo, Primo tempo / Finale, Prima squadra a
segnare, Minuti, 2° tempo under/over, Under/over 5.5 / 6.5. Rows reach the page through
`/api/match-markets/<slug>` (`served_rows` → `web/match_markets.py`, where a simulator row
REPLACES the independent-Poisson artifact row for the same bet).

- **The total is NOT the feature-frame xG sum.** Measured on 2023-26 (n=1,135):
  corr(xg_home+xg_away, goals) = 0.06, corr(xg_home−xg_away, goal diff) = 0.37. The
  Poisson xG carries the split between the sides and nothing about the total; fed raw it
  lost to the base rate on every totals market (over 2.5 skill −0.068). The profile
  therefore takes the SPLIT from xG and the TOTAL from a one-slope regression (≈ base rate),
  and in serving the O/U blend's P(over 2.5) rescales the total (`calibration_k`). Don't
  "fix" a totals market here by touching the xG: the O/U CatBoost is the total model.
- **Tiers come from `data/models/goal_process/backtest.json`, read at request time**
  (`gate_state`): tier A where the SERVED row passed its walk-forward, B otherwise. Since
  2026-12-06 the gate scores the row a page is served and is of the models it names (see
  the 2026-12 section, "The goal-timing gate scores the row that is served"); never quote
  a skill number from a doc. The pattern has held at every run: lead-based markets pass
  (home/away win, all four Vince o quasi, first team to score, 1° tempo 1 / 2, H/H, A/A)
  and everything timing-only (goal 0-15', 76-90', stoppage, 1° tempo under/over, both
  halves) sits within ±0.01 of zero: the hazard is league-level, so a timing market has no
  per-match information beyond the total. That is a tier B by measurement, not a bug.
- **First-half Goal and first-half double chance (added 2026-09-05)** are simulator rows
  (`1h_btts`, `ht_dc_1x/x2/12`) priced by the pick engine against the `btts_h1` /
  `double_chance_h1` feed that was fetched and unread until then. Measured on the same
  walk-forward (n=1,140): `ht_dc_x2` passes (skill +0.035, it is the complement of
  `ht_home`), `ht_dc_1x` / `ht_dc_12` sit at +0.009 / +0.001 (tier B), `1h_btts` at
  −0.0003, the timing-only pattern again. Paper only, like every LEAN.
- **1x2 finale and Over 2.5 are never served from the simulator** (`NOT_SERVED`): the
  ensemble owns 1x2 (the simulator's draw FAILS the gate, skill −0.022, the same
  independent-Poisson draw deficit the World Cup Dixon-Coles attempt could not fix) and
  the O/U model owns 2.5.
- The timeline holds BOTH leagues; `load_universe("serie_a")` scopes the fit. The first
  fitted profile was on the mix (caught the same session). EPL has no served profile.
- **`calibration_k` saturation is loud, not silent** (`K_BOUNDS = (0.25, 4.0)`): a served
  P(over 2.5) outside the reachable range pins k to the bound, logs a warning and stamps
  `calibration_saturated: true` on every row and on `/api/projections` `goal_process_meta`.
- **VAR markets are priced from Sofascore `varDecision` rows** (Speciali match, tier C).
  The incidents parser dropped them until 2026-09-05; `python3 -m scraper.sofascore_events
  --var-backfill 4` re-fetches the last four Serie A seasons (resumable: a match gets a
  `var_checked` marker row when it has no VAR incident, so VAR rates divide by CHECKED
  matches only). Semantics, verified on disk: `incident_class` is the ON-FIELD decision
  under review and `confirmed=False` means it was OVERTURNED (goalAwarded+False → 0/18
  had the goal in the goal list; penaltyNotAwarded+False → 10/12 followed by a penalty
  goal). So "Gol annullato" = goalAwarded+False, "Rigore VAR" = penaltyNotAwarded+False.
- **Rare events are tier C because conditioning was MEASURED dead, not because it was
  skipped.** `rare_event_conditioning` (reruns inside every `--rare-events`) walks forward a
  shrunk referee / home / away rate for own goal, red card, first-minute goal, bench goal,
  penalty, and the VAR markets: on Serie A 2023-26 every event, every conditioning scored
  ≤ +0.002 skill (referee on penalties), most negative. More matches tighten the base rate;
  nothing per-match moves it. The rebuild logs a WARNING the day a conditioning passes the
  gate — that is the signal to build a per-match row, not a hunch. Don't re-run the hunt
  by hand; read `rare_events.json["conditioning"]` after the next backfill instead.
- **Predicted starters (2026-09-05, replaced 2026-12-05).** The old `lineup_predictor`'s `start_pct` was
  overconfident in every bucket (3,807 archived predictions: a 'certain' 99.7% started 82%, the predicted XI
  as a whole 92% → 74%) and went through isotonic knots in `start_calibration.json`. Both are gone: the
  predictor is a model on the match record whose own backtest decides whether a start % is written at all
  (see the 2026-12 section), and a man of a predicted squad is priced
  P(starts)·P(market|starts) + (1−P)·P(market|20' sub) on that number directly (`_mix_start_sub`, stamped
  `start_mix`/`start_prob`; the /picks card shows it as `XI prob.`). A confirmed sheet bypasses all of it.
- **Player per-half split (E3, `scripts/betting/player_predictions.py`)**: expected events
  in a half = per-90 rate × minutes on the pitch in that half (starter 45/rest, sub
  late) × the league's timing share. Measured before building: a player's OWN 1st-half
  shot share has std 0.058 across 322 players with ≥80 shots vs 0.056 binomial noise —
  no per-player timing term, it would be fitted noise. Shots / SoT halves are backtested
  (`validate-halves` → `data/models/player_floors/halves_backtest.json`, walk-forward
  2023-26, n=20,964 starter-matches; the served tier reads it). Fouls, tackles, duels,
  passes, interceptions have NO minute stamp in any catalog file: their split uses a
  flat 50/50 timing share, is stamped `timing: "flat"` and served as tier C. Never
  promote a flat split to A/B without a minute-stamped source.

## Pick engine (settled 2026-09-05) — every match gets a line, money only on VALUE

Nicola's decision, after the journal said "most probable" is not "mispriced" (1X2 −79 on 23
bets, BTTS −28 on 5, O/U 1.5 +47 on 47): **"Pick every match, real money only on VALUE."**
`scripts/betting/picks.py` writes `data/upcoming/picks.json` with one line per upcoming
Serie A match; `/picks` on Telegram, the `pick` field of `/api/dashboard` (a dashed LEAN
pill only where the gate said nothing) and the banner + `@odds (edge)` chips on
`/prediction/<slug>` all read it.

- **VALUE** is the engine's own verdict (slip `selected_bets`, or a morning candidate
  that commits at T-30), copied from the slip. **Never recompute it here.**
- **LEAN** is the best positive-edge angle across every row `build_match_markets` serves
  (ensemble 1x2, O/U blend, Poisson artifact, goal-process simulator, player floors incl.
  goalscorer/assists) against a REAL price. Ranking is `in band > tier A/B/C > multi-book
  > edge`; rows with model probability < 20% (a "+9%" on a 3% event is inside the model's
  own error) and edges above the 12% cap (>10% ran 38% WR live) are flagged and sink.
  With 40+ priced rows per match the biggest edge is a max over noise: the headline is
  the most MEASURED angle, not the largest number. Paper-journaled at a flat €10 in
  `data/betting/picks_journal.json` ONLY on the T-30 path (`save_bet_slip` non-dry) and
  only for kickoffs inside 3h. When the LEAN is a bet the real engine priced and
  rejected, the line carries the engine's reason (`engine_note`): its edge (shrunk,
  Pinnacle de-vigged, per-line band) is the one that counts for money.
- **NO EDGE** shows the most probable priced outcome with its price and why it is not a
  bet. A match with no per-event prices yet says so.
- **Insolite (exotic slot)**: per match, up to three positive-edge angles OUTSIDE the
  mainstream markets (1x2 finale, Under/over, Doppia chance, Goal): player props, first
  half, HT/FT, first team to score, exact score. When none beats its price, the most
  probable priced player prop is shown with the price that beats it (`exotic_fallback`).
  The headline LEAN and the best exotic are both paper-journaled. The slate feeds match
  rows AND player rows to the pick: the first live slate priced only `markets` and never
  saw a player prop — the fallback showing a first-half row instead of a player is what
  exposed it (2026-09-05).
- **Prices**: `odds_full.json` (h2h, totals) + `odds_extra_markets.json` (btts, DC, DNB,
  alt totals) + `data/upcoming/pick_markets_raw.json` from
  `odds_fetcher.fetch_pick_markets` (per-event `h2h_h1`, `totals_h1`, `btts_h1`,
  `halftime_fulltime`, `double_chance_h1`, corners/cards totals, `correct_score` and the
  eight `player_*` props; specimen-verified 2026-09-05 on Juventus vs AC Milan, region eu;
  `alternate_team_totals` / `h2h_h2` / `totals_h2` are NOT served and are deliberately
  absent — a 422 on the whole request still costs credits). 10 credits per event (was 16; six unread markets dropped 2026-09-05), gated by
  `check_budget_pacing(PRIORITY_EXTRAS)`, 45-min refresh per event; called at the T-6h /
  T-3h odds stages and at every pre-kickoff cycle (only the first of each window pays).
  `team_totals` / `alternate_team_totals` were probed eu+uk on 2026-09-05: zero books, so
  the 96 "Gol Casa / Gol Ospite" rows stay unpriced. Every key in `PICK_EVENT_MARKETS`
  must have a consumer in `price_key_for_row` (test enforces the set): a market fetched
  for a row nothing maps to is a credit burnt per event per cycle.
  Player names are joined per market with an accent-folded token match that returns None
  on ambiguity (`_match_player`): a wrong player is worse than no price. Card props are
  fetched but never priced or journaled — `player_match_stats.parquet` has no card column,
  so they could not be graded.
- **Grading** (`settle_picks`, called by auto_settle after the paper track): full-time
  markets from the results dict, first-half markets from `goal_timeline.parquet` (canonical
  `{date}_{Home}_{Away}` id, a match present with no 1H goal is 0-0; when the timeline lacks a
  FINISHED match — the Sofascore incidents feed stopped at 2026-08-24 under the API
  challenge — `live_espn.first_half_score` grades it from ESPN's post-match key events,
  once per match per run), player props from
  `player_match_stats.parquet` (date + team + accent-folded name). Anything else stays
  pending and is COUNTED once per run, never warned per bet. `picks_record()` is the
  per-market bar: a market earns real stakes the way O/U 1.5 and the EPL gate do — a
  settled paper record with CLV, not a good week.
- Journal entries carry an `extra` dict (bet_type, player, team, source, tier, side,
  line, **lineup, start_pct** — the XI basis at journal time, so the paper record can be
  split confirmed vs predicted before any market earns real stakes) — `bet_journal.add_bet`
  stores it; real bets have `extra: null`.
- **A player who never entered is VOID, not pending** (books void the prop): once both
  squads' stats are on disk (≥ 22 rows for that date, `MIN_STAT_ROWS_FOR_DNP`) a journaled
  player with no row, or a row with 0 minutes, settles `voided`. Until the stats land the
  pick stays pending — and `health_check.check_player_stats_coverage` goes CRITICAL when a
  Serie A match finished > 14h ago has no player stats on disk (the Sofascore API was
  challenged on 2026-09-05 afternoon after working at 08:00; the evening ingest fails
  silently in that state).
- **Promotion gate (2026-09-05, `scripts/betting/market_promotion.py`) — a paper market earns
  real stakes by its settled record, never by hand.** Nicola wanted the props (shots, SoT,
  goalscorer, first-half angles) bet for real; the measured record said props −54% at real money
  and zero settled paper picks. So the gate decides: ≥ 50 settled paper bets, ROI > 0, z ≥ 2.5 (raised from 1.0 on 2026-09-06: the gate is re-checked after every settlement, so a zero-edge market crossed z ≥ 1 within a season 48% of the time — `market_promotion --null-sim`),
  CLV > 0 once ≥ 20 closing prices exist (`PROMOTION_BAR`). A promoted market's LEAN is mirrored
  into the REAL journal at Kelly × 0.5, cap 1.5% (`journal_promoted`, `pipeline_status:
  pick:promoted`, `extra.picks_ref`) and settled by `settle_picks` with the paper entry
  (`settle_linked`) — `results_fetcher.settle_bets` SKIPS `picks_ref` entries because its
  full-time grader defaults an unknown market to "lost". Demotion: ≥ 30 real bets at ROI < −10%
  or z < −1 → paper, and the paper count restarts (`record_from`). State:
  `data/betting/market_promotion.json`, rewritten after every settle; `/record` on Telegram and
  the Monday 09:00 digest render it. Paper CLV: `journal_lean` no longer writes 1/odds as the
  sharp prob (every paper CLV was a fake 0.0); the grader passes the feed's last price as
  `closing_odds` (`closing_price_for`), so CLV exists only where a closing price does.
  **Do not lower the bar to hit an income target and do not promote a market by editing the
  state file** — the gate is the product.
  **The incumbents are measured on the same metre (2026-09-06).** O/U Over 1.5 / 2.5 bet
  real money without ever passing this bar: they were already live when it was written.
  `INCUMBENT_MARKETS` scores their REAL record against `PROMOTION_BAR` and writes
  `state["incumbents"]` (`bar_passed`, every unmet condition in `distance`, `would_demote`,
  and `real_since_live` = bets since the 2026-08-27 go-live, i.e. on the model actually
  betting). Measured that day: O/U 1.5 Over n=47, ROI +5.3%, z +0.59, CLV +2.4%; O/U 2.5
  Over n=44, ROI −1.8%, z −0.10, CLV +4.7%; since go-live n=0 on both. Neither clears the
  bar the props must clear, and the Kelly 0.15 decision of 2026-09-05 was taken on that
  record. The 🏦 lines on `/record` say so. The gate does NOT switch an incumbent off —
  `betting_unified.py` owns the market config and that stays a decision, not a script.
  **Closed the same day — the stake follows the record, not the constant.** An incumbent
  is staked like a freshly promoted market: Kelly AND cap × `PROMOTED_KELLY_SCALE` (0.5)
  until its since-go-live real record clears **`INCUMBENT_FULL_STAKE_BAR`** — 30 settled
  bets, **ROI > 0 as a floor**, and the **sharp line MOVING our way, significantly**
  (`clv_move_pct` > 0, `clv_move_z` ≥ 2.5, on ≥ 20 bets with a same-book closing price).
  `full_stake_misses()` is that gate; `market_record` carries `clv_move_z` for it. Then
  full 0.15 / 2.5%.
  **The quality leg is not the return (Nicola's call, 2026-09-08), because they are not
  comparable in sample efficiency.** Measured that day on the live journal, same bets:
  O/U 1.5 Over has return z **+0.68** (z ≥ 2.5 would need **~648** settled bets). A return-z
  leg at n=30 required a **+28.1% ROI run over 30 bets**, fired 7.4% of the time in
  simulation on the real odds mix, and got *worse* with volume — the only thing that opens
  it is luck, and volume destroys luck. That is a broken gate, not a strict one.
  Do NOT "reach n=30 faster" by loosening selection: simulated, diluting half the slate with
  break-even bets drops P(unlock) 7.4% → 4.7%, and doubling volume that way drops it to 3.7%
  **while corrupting the record the gate exists to read**.
  **And the quality leg is not beat-the-close either — that was the shipped answer for one
  commit and it was wrong.** `clv_pct` is our best-of-N entry price against ONE sharp book's
  close, so it contains the same-moment spread between those two prices. Decomposed on the
  live journal 2026-09-08 (`pinnacle_odds` at entry is the hinge): of O/U 1.5 Over's +2.61%,
  **+2.07 is spread and −0.04 is the line moving**; O/U 2.5 Over is +2.14 spread and +0.40
  movement. The spread term is **0 of 48 and 0 of 38 negative** — it is the engine's own
  entry edge restated, near-deterministic, so its t-statistic runs away with n (+9.98 at
  n=48, +16.11 at n=39) and a gate on it opens for any market where we shop books. The
  movement term has real negative mass (12/48, 8/38) and z **−0.30** / **+2.96**: it is the
  half that says the market later came to our side, and it orders the two markets
  *opposite* to ROI. Both are on the `/record` card and `/betting`; only movement gates.
  **`clv_move_pct` needs the SAME book at both ends**, so `clv_capture` tags the closing
  price with the book it read (`closing_source`, `"...[Pinnacle]"`) and `closing_book()`
  refuses a market mean, a summary fallback, a soft book, or an untagged legacy row —
  comparing a mean-close to a sharp entry is a change of reference masquerading as
  movement. Every row on disk predates the tag, so `n_clv_move` starts at 0 and both
  incumbents sit on the count leg anyway (1/30 and 0/30 since go-live) — no stake moved.
  ROI > 0 stays a floor because a moving line says the price was good, not that the market
  made money. **The movement legs are REQUIRED here, the inverse of `PROMOTION_BAR`, which
  waives CLV below `min_clv_n`**: this gate reads movement, so no same-book closing prices
  means no evidence, means half stake — fail closed. The ladder was too weak three times
  before this (`should_demote` alone let ROI −9.9% double the stake; ROI > 0 alone let n=30
  ROI +17.5% z +1.82 through; beat-the-close would clear anything) and every one of those
  records is pinned in the tests.
  **The stored "close" was the FIRST price after the bet, not the last one before
  kickoff — measured 2026-09-08, and it is why the movement term collapsed.**
  `capture_clv` skipped any bet that already carried a `clv_pct`, and it runs from the
  T-30 pre-kickoff cycle that journals the bet, off the same odds cache: entry and
  "close" came from ONE snapshot. **58 of 172 real rows have `closing_odds` exactly
  equal to their own `pinnacle_odds`** (median difference 0.0000), and the split is by
  design of the timing — rows captured near kickoff (median 2.1h to settlement) are the
  exact-equal ones, rows placed days early (35.2h) are the ones that moved. So the leg
  had signal only on the >24h-early bets the timing edge exists to avoid. The guard is
  now: **overwrite the stored price on every cycle while `commence_time` is still ahead,
  freeze it once kickoff passes** (`_is_pre_kickoff`, fail-closed on a missing or
  unparseable time so an unknown-vintage quote can never overwrite a close). A bet never
  captured before kickoff still takes a post-match price as a last-resort proxy. The
  three closing fields are also rewritten together in `update_clv` — a later price with
  no book behind it CLEARS `closing_source` and `clv_move_pct`, so a stale sharp tag can
  never vouch for a price it did not come with (`clv_tracker` is that second, untagged
  writer). Historical rows keep their prices; none of them carries a tag, so none feeds
  the movement leg.
  **The other end of the subtraction was never Pinnacle either (fixed 2026-09-08).**
  `closing_book()` guarded the close; nothing guarded the entry. On an O/U
  ALTERNATE line the synthesized totals entry carries a fabricated book
  (`"Alt totals book"`), so `get_pinnacle_odds` finds nothing and `scan_ou_market`
  falls back to `total["over"]` — the market MEAN — which is then stored on the bet
  as `pinnacle_odds`. Measured that day on the lines where per-book prices do exist,
  Pinnacle vs the same-instant mean runs **−0.55pp, 8 of 9 negative** — an order of
  magnitude above the movement it would have been read as (−0.04 / +0.40pp). So the
  bet now carries `entry_sharp_odds` / `entry_sharp_book` from a NAMED sharp book
  (`sharp_entry_price`, fed by the real per-book prices the synth passes along under
  `sharp_bookmakers`), and `movement_pair()` computes `clv_move_pct` only when the
  entry book and `closing_book()` are the SAME book. **These fields are CLV-only and
  must never become a pricing input**: putting the real books into `all_bookmakers`
  would make `get_pinnacle_odds` find Pinnacle, change the de-vig basis and therefore
  change which bets get selected — a separate decision from measuring them, and the
  mean is the conservative reference (it understates our edge, so the engine bets
  less than it could, never more). `tests/test_betting_logic.py::
  test_the_sharp_entry_price_is_recorded_without_moving_the_bet` is the differential:
  same slate with and without the per-book prices, identical edge/stake/selection,
  tag present in one and absent in the other.
  **Both ends pick the sharpest book PRESENT, not the first in list order**
  (`SHARP_BOOK_PREFERENCE` / `preferred_sharp`, one definition in `bet_journal`,
  imported by `clv_capture` and `betting_unified`; the duplicate `SHARP_BOOKMAKERS`
  set is an alias to it). The two prices are read by two different code paths over
  two differently-ordered lists: on the live cache the O/U 2.5 entry tagged
  Matchbook while the close tagged Pinnacle, and `movement_pair()` — working
  exactly as designed — would have returned nothing forever. With the shared order
  the live slate reads Matchbook at both ends, the first end-to-end computable pair.
  **And the money market was never captured at all.** The bulk feed's `totals`
  carries the headline lines only (2.0 / 2.25 / 2.5); **O/U 1.5 lives in
  `alternate_totals`**, which `_match_bet_to_odds` did not read — a live dry run on
  2026-09-08 matched **0 of 14** pending bets. Every O/U closing price in the journal
  came from the OTHER writer, `clv_tracker`, which reads settlement-time snapshots and
  passes no book. So: the matcher falls back to `alternate_totals` when the line is not
  in `totals`, `odds_fetcher` keeps `all_bookmakers` per alternate line (it had the book
  names and threw them away in aggregation), and `update_clv` refuses an untagged
  rewrite of a tagged pre-kickoff close — otherwise `clv_tracker` would wipe the
  movement number on exactly the settled population the ladder scores. A summary
  fallback now reads the market MEAN, never `best_over`: a max across N books is an
  extreme, not a line, and comparing our taken price to the best price available at the
  close made CLV negative by construction (Lazio–Milan read −3.4% that way, +0.7% as a
  mean). Until a fetch writes per-book alternate lines the O/U tag is `(summary)` and
  `closing_book()` correctly refuses it — so `n_clv_move` stays 0 and both incumbents
  stay at half stake on evidence, not on record.
  **One CLV definition, and three fields instead of one.** `clv_pct` is the percent return
  against the close (`odds/closing − 1`) everywhere now — `_compute_clv` was writing a
  *probability difference* into the same field the ratio-form `clv_capture` and
  `clv_tracker` wrote, so the journal held two units under one name. `clv_move_pct` is the
  movement, in percentage points. `entry_edge_vs_sharp_pct` is what used to be written into
  `clv_pct` when there was **no closing line at all** — an entry-time edge against Pinnacle
  with zero information about how the line moved; 3 rows on disk (all EPL, all gated) were
  relocated by `backfill_clv`, which never rewrites a `clv_pct` that already stands.
  **The paper picks' CLV carries the same spread term** (`closing_price_for` is best across
  books): it is only a sign leg in `PROMOTION_BAR`, where return-z ≥ 2.5 is what binds, so
  it was left alone — but do not promote it to a t-statistic leg there without decomposing
  it the same way first.
  Both renderers state the real condition and read the row's own `stake_reason` for WHICH leg
  is short — never let `/betting` or the `/record` card describe the ladder as a bet COUNT alone. `incumbent_records` writes
  `stake_scale` / `stake_reason`, `_make_bet` reads them once per engine run
  (`_incumbent_stake_scale`, fail-closed to 0.5 with no state), `ValueBet.stake_scale` /
  `stake_note` carry it. Dry run on the MW3 slate: EUR 18–22 → EUR 10 a bet (1.5 line at
  the halved 1.25% cap × 0.85; that multiplier was deleted 2026-12-05, see the 2026-12 section). The gate is visible on the web at `/betting` (the "Market
  record" card, `/api/market-record`) — it serves the same state file the Telegram card
  reads, so the two cannot disagree; keep any new gate field in both renderers. The card sits
  LAST on `/betting`: reference, not today's slate. The Open Bets stat card
  opens `/open-bets` (`/api/open-bets`): every pending real-journal entry with the arithmetic
  that put it there (model vs de-vigged, shrinkage, band, price, stake/Kelly), an EARLY flag
  when journaled > 24h before kickoff, and the slip's not-yet-journaled selections as
  candidates. The stats row is five fixed cards (Open Bets, Exposure, Avg Edge, Stake Level =
  gate × drawdown, Season Record = since-go-live real record); no 1X2 accuracy card on the
  money surface. `/value-bets` (a 1X2 page on comparison odds, duplicate "Value Bets" nav
  entry) was deleted 2026-09-06. Kelly 0.15 itself is unchanged and re-arms by itself the
  day 30 real bets on the current model hold up — nobody edits a number to get there.
- **The T-30 run re-reads the code every time — no kickstart needed for `picks.py` /
  `betting_unified.py`.** The pre-kickoff monitor is a launchd `StartInterval 900` job (not
  a long-lived process; `launchctl list` shows PID `-` between cycles) and the T-30 itself is
  a child `run_full_pipeline.py --pre-kickoff` with `capture_output=True`, so its log lines
  live in `logs/pipeline.log`, NOT in `launchd-pre-kickoff-monitor-err.log`. The earlier
  claim that the first T-30 of 2026-09-05 "needed a kickstart" was wrong: measured from
  `pipeline.log`, the Roma–Atalanta T-30 ran at 14:10 EDT and the pick-engine hook was
  committed at 14:35. `health_check.check_picks_journal_activity` (WARNING) now says when a
  Serie A kickoff passed with nothing paper-journaled.
- **Every in-band angle is paper-journaled at T-30, not just the headline** (2026-09-05
  evening): `_journal_candidates` = headline, best exotic, then every alternative / exotic
  with `in_band`; the promotion bar is per MARKET and a market that only ever took the second
  slot could never reach 50 settled. The journal dedup is scoped to the market for picks
  (`add_bet(dedup_by_market=True)`): "1" is both the full-time and first-half home win,
  "Dimarco Over 0.5" is shots and shots on target — the fan-out test caught the full-time 1x2
  being blocked as a duplicate of the first-half one.
- Tests: `tests/test_picks.py` (specimen naming, row→price map, name join incl.
  ambiguity, ranking, VALUE-from-slip, engine note, journal dedup across players, every
  grading family, ungradable stays pending, fetch refresh window — the last one caught a
  real bug: the shared due-selector still read the scorer constant).

## Cleanup discipline — CRITICAL

This project accumulates abandoned experiments (`*_v2.py`, `*_hotfix.py`, `_phase3a_*`, scratch JSONs, stale baselines). The rule:

- **Edit existing files. Don't create new ones.** If a fix needs `predict.py`, edit `predict.py` — don't make `predict_v2.py`.
- **If you must branch (e.g. trying an alternative approach), delete the abandoned branch in the same session.** No leaving `*_v2`, `*_old`, `*_test`, `*_scratch`, `*_draft`, `*_tmp`, `*_hotfix` files in the tree.
- **Files with experimental qualifiers in their names must be either renamed to production names (qualifier removed, code wired up) OR deleted.** No third option.
- **Heuristic:** if a file would not pass code review tomorrow as production code, delete it tonight.
- **One-shot scripts (migrations, backfills, ablations) should be deleted after they run successfully.** The git log preserves them if you ever need to re-derive.

## Conventions
- Strict typing (mypy enforced)
- DuckDB for data processing, Parquet for storage
- Config-driven pipeline steps
- All data transformations in features/ directory
- ruff + black for formatting

## Data Reference — DATA_CATALOG.md — MANDATORY

**`DATA_CATALOG.md` at project root is the AUTHORITATIVE reference for every data file in this repo.** It is the single source of truth — check it before guessing, before reading code, before searching.

### When you MUST consult DATA_CATALOG.md (not optional)

Any question or task involving:
- **A specific file or parquet** (`matches.parquet`, `features_serie_a.parquet`, `player_match_stats.parquet`, `all_shots_with_xg.parquet`, `predictions.json`, `bet_journal.json`, etc.)
- **A specific column** (`poisson_home_xg`, `home_elo`, any `es_*`, `odds_*`, `weather_*`, `ref_*`, etc.)
- **Where data comes from** / which scraper writes it / how it is refreshed
- **How data is joined** (canonical `{date}_{home}_{away}` id → ESPN event id → the record's tables; the shots table types that id as a STRING)
- **The refresh schedule** (which launchd job rewrites which file)
- **What the 38 feature-pipeline steps produce**
- **Fill rates and known gaps** (referee 30%, xG from 2012-13, no 1.5-line price history, cup columns blank before 2010-11)

### How to consult it

1. **Open DATA_CATALOG.md first.** Do not skim — grep for the specific column/file/concept.
2. **Quote the relevant section** in your response so the user can verify.
3. If DATA_CATALOG.md contradicts something you remember, **trust the catalog over memory**: its per-file audit is generated from the files on disk and says when it was taken.
4. If the catalog doesn't answer the question, **say so explicitly** before falling back to code-reading or web search.

### What's in it

- **The system since the 2026-12 rebuild**: the raw ESPN archive, the tables built from it, what each is keyed on
- **Data flow**: sources → the record → the frame → models → predictions → slip → journal
- **1. Ground truth**: `matches.parquet`, who owns which cell
- **2. Features**: `features_serie_a.parquet`, the 38 steps with what each adds (measured on a real build)
- **3. Other sources**: weather, football-data.co.uk season files, Transfermarkt, injuries, prices
- **4. `match_id_mapping.parquet`**: canonical id ↔ ESPN event id
- **5. What refreshes what**: every launchd job and the weekly job's steps
- **6. Column glossary**: the feature families (elo, poisson, rolling, h2h, odds, weather, ref, league position, manager, congestion, `es_*`)
- **7. Join recipes**: six snippets, each run against the files on disk
- **8. Feature provenance**: the clean-up after the steps
- **Per-file audit (GENERATED)**: one entry per data file (152 on 2026-12-06): size, date, shape, the code that names it, a row per column with dtype, filled %, distinct, sample, min, max; folders counted, model files, backups
- **Fantacalcio**: the files under `data/fantacalcio/`

### After making data changes

The per-file audit is written by `python -m scripts.diagnostics.data_catalog_audit` (about 3 s; `--check` exits 1 when a data file is on disk and not in the audit, or the other way round). **Run it after a data change that adds, removes or reshapes a file**, and give a new file its line in that module's `DESCRIPTIONS`. Never edit the text between the two `audit:` markers by hand: it is lost at the next run. The hand-written sections above the audit are changed in the same commit as the code they describe. Until 2026-12-06 the audit was 4,500 lines generated once in April and patched by hand: 51 of its 90 sections described a file no longer on disk, under the rule that every data question is answered from it. Tests: `tests/test_data_catalog_audit.py`.

**If I ask a data question and you don't cite DATA_CATALOG.md in your answer, you're breaking this rule.**

## Operational Bug Catalogue (2026-05-01 deep-fix session)

This section captures every real bug we found, why it existed, and the rule
that prevents it from recurring. **Future Claude: when you see a symptom that
matches one of these, the fix is documented; do not waste time re-diagnosing.**

Organised by *symptom-first* so you can grep for what you're seeing:

### Symptom: "All launchd plists in `~/Library/LaunchAgents/` look stripped (bare arrays, no schedule)"

- **What you'll see**: `cat ~/Library/LaunchAgents/com.seriea-pipeline.X.plist` returns one line `["python3", "...path..."]` — no `<plist>`, no `Label`, no `StartInterval`.
- **Why it happens**: Some macOS tool / linter / plutil-write rewrote them to compact form. Runtime keeps the schedule in launchd memory until reboot, then they're lost.
- **Fix**: regenerate from a healthy XML template, preserving `ProgramArguments`. See `/tmp/regen_plists.py` history (it's been run; pattern is in this CLAUDE.md).
- **Detection**: `for p in ~/Library/LaunchAgents/com.seriea-pipeline.*.plist; do head -c 1 "$p"; echo " $p"; done` — first char `<` = OK, `[` = stripped.
- **Prevention rule**: **never `plutil -convert json` a launchd plist**. Always edit XML form, atomic-write via tmpfile.

### Symptom: "Cron job exit code 1 with NameError"

- **What you'll see**: `launchctl list | grep seriea-pipeline` shows a job with exit 1, log has `NameError: 'today_matches' is not defined` (or `train_results`, etc.).
- **Why**: Variable scope mistake — function references a name that was defined in a sibling function (copy-paste rot).
- **Fix**: rename to the local-scope variable that exists, or guard with `try/except NameError`.
- **Affected this session**: `scheduler.run_pre_kickoff_monitor` (today_matches → horizon_matches), `weekly_retrain.full_retrain` (train_results → fallback to selected_features).
- **Prevention rule**: when copying a function body, run `python3 -c "from X import Y; Y()"` to catch NameErrors before the cron does.

### Symptom: "Telegram bot stopped 8 days ago, won't restart"

- **What you'll see**: `ImportError: cannot import name '_load_json' from 'web.advisor'`.
- **Why**: `advisor.py` was refactored to use `load_json_safe` from `scripts.utils.json_utils`, but `telegram_bot.py` still imported the old `_load_json` name.
- **Fix**: alias the new function as the old name in `telegram_bot.py`:
  ```python
  from scripts.utils.json_utils import load_json_safe as _load_json
  ```
- **Prevention rule**: **when you remove or rename a function exported from a module, grep for its name across the project** before deleting:
  ```
  grep -rln "from web.advisor import.*_load_json" .
  ```

### Symptom: "`/api/data-freshness` says odds_fetch_staleness 179h but odds_full.json was just refreshed"

- **What you'll see**: monitor reports odds stale, but `data/upcoming/odds_full.json` mtime is recent.
- **Why**: `_iso_age_hours()` in `scripts/pipeline/monitor.py` mixed naive/aware datetimes:
  - `datetime.fromisoformat("2026-05-01T04:30+00:00")` → tz-aware
  - `datetime.now()` → tz-naive
  - subtraction raised TypeError, caught, returned -1
- **Fix**: normalize both to UTC-aware:
  ```python
  if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
  return (datetime.now(timezone.utc) - dt).total_seconds() / 3600
  ```
- **Prevention rule**: **all timestamps in this repo must be written as UTC-aware ISO strings**. Any reader that parses them must use `datetime.now(timezone.utc)` not `datetime.now()`.

### Symptom: "`fetch_and_save_odds()` succeeds but health-monitor still reports staleness"

- **Why**: the fetcher writes the cache files but doesn't update `data/pipeline_state.json:last_odds_fetch`. Monitor reads that field.
- **Fix**: after `save_odds()`, write `state["last_odds_fetch"] = datetime.now(timezone.utc).isoformat()`.
- **Prevention rule**: **whenever a write succeeds, bump the state field that tracks freshness**. State files exist precisely to drive monitors; not updating them means silent rot.

### Symptom: "Bankroll says X, journal-derived says Y, drift > 0"

- **What you'll see**: `data/monitoring/health_status.json` reports `ledger_invariants CRITICAL: Ledger drift detected`.
- **Source of truth ranking**: `bet_journal.json` (immutable append-log) > `history.json` (settled-log cache) > `bankroll.json` (live snapshot).
- **Fix**: recompute snapshot from journal:
  ```python
  d = json.load(open('bet_journal.json'))
  settled = [b for b in d['bets'].values() if b['status'] in ('won','lost','push','void')]
  total_profit = sum(float(b.get('profit', 0) or 0) for b in settled)
  current_balance = 1000.0 + total_profit
  ```
  Then update `data/betting/bankroll.json` and (separately) append the new settlements to `data/betting/history.json` if they're missing.
- **Prevention rule**: **never edit `bankroll.json` or `history.json` directly when settling bets**. Only edit `bet_journal.json`; the snapshots derive from it. If a snapshot drifts, recompute, don't patch the snapshot in place. Since 2026-09-06 no web reader opens `history.json` at all — `web/app.py` and `web/advisor.py` call `scripts.betting.ledger.get_history_view()` (journal-derived); the file is a courtesy snapshot written by `ledger.rebuild_caches()`.

### Symptom: "Daily Odds API spend spikes after Mac wake/launchctl reload"

- **What you'll see**: `logs/launchd-morning-err.log` and `logs/launchd-evening-err.log` both show `STARTING SCHEDULED PIPELINE RUN` at the same second, at a non-scheduled time (e.g. 00:24:18 right after a wake event). Each duplicate fires a full `fetch_and_save_odds` for SA + EPL costing ~226 cr — burned for nothing because the data hasn't moved.
- **Why it happens**: Both `morning.plist` and `evening.plist` have `RunAtLoad: true`. When launchd re-loads jobs (Mac wake from sleep, `launchctl reload`, login), every `RunAtLoad` job fires immediately regardless of `StartCalendarInterval`. Two of them = duplicate pipeline run.
- **Fix layered, in priority order**:
  1. **`CACHE_DURATION_MINUTES = 60`** in `scripts/data/odds_fetcher.py` (was 10). Per-event extras and bulk markets don't move enough pre-kickoff to need a 10-min refresh. T-5min closing snapshots bypass the cache because `fetch_tagged_snapshot()` passes `use_cache=False` — the cache is gated on `use_cache`, **not** on `critical`.
  2. **`use_cache=True`** on the non-critical `fetch_and_save_odds` callers in `run_full_pipeline.py` (the parallel path at ~988 and the sequential path at ~1282), and on `fetch_league_odds` at ~1590. The `run_incremental` path at line 616 already gates by `needs_odds_refresh(max_age_hours=4.0)` so leave that `use_cache=False`.
  3. **Optional plist tweak** (only if (1)+(2) prove insufficient): drop `<key>RunAtLoad</key><true/>` from `morning.plist` + `evening.plist`. `StartCalendarInterval` still catches up on next wake if the scheduled time was missed during sleep.
- **Status (verified 2026-08-01):** layer 2 is live (`run_full_pipeline` lines ~992/1286/1594 pass `use_cache=True`); **layer 1 was NOT live** — `CACHE_DURATION_MINUTES` was still `10`, the change having been left in `stash@{1}` and never applied. Now applied. Safe for closing lines: the cache is gated on `use_cache`, not `critical`, and `fetch_tagged_snapshot()` passes `use_cache=False`.
- **Prevention rule**: **all `fetch_and_save_odds` callers default to `use_cache=True` unless they have an upstream freshness check.** Same for `fetch_league_odds`. The cache exists precisely to absorb wake-storm duplicates.

### Symptom: "Auto-poll burning credits with no live matches"

- **What you'll see**: `Auto-poll: no live matches (N/12)` in `launchd-web-dashboard-err.log`, but `is_match_day()` returned True hours before kickoff. Each poll = 2 Odds API credits.
- **Why**: `is_match_day()` is too lax — returns True for the entire calendar day. Page visit triggered `_ensure_auto_poll()`.
- **Fix**: only auto-start when a match is **imminent** (within 30 min of kickoff or already live). Bail out after 4 empty polls, not 12.
- **Prevention rule**: **never auto-poll based on calendar day alone**. Always require a kickoff-time check. Default bail-out for empty polls = 4 (20 min), not 12 (60 min).
- **Arming (2026-09-05, moved 2026-09-06)**: `scripts/data/live_monitor.py::live_window_open`
  is the ONE gate (T-5 to T+150 per fixture, minus fixtures the loop already saw finished via
  its `stopped_at`). Since 2026-09-06 the loop is its OWN launchd process
  (`com.seriea-pipeline.live-loop`, `python3 -m scripts.data.live_monitor --loop`, KeepAlive,
  log `logs/launchd-live-loop.log`): it checks the gate every 60s, polls, runs the ESPN fast
  tick and writes `data/monitoring/live_loop_status.json` (heartbeat every 15s). `web/app.py`
  never polls — `/api/live/auto-poll` and `/api/live/config` write a request / an interval
  into `pipeline_state.json` and every page field comes from the status file
  (`live_loop_alive`). `health_check.check_live_loop` WARNs on a stale heartbeat, CRITICAL
  with a kickoff inside the window. `live_loop_step` is tested at a frozen clock
  (`tests/test_live_loop.py`).
  Before that the loop armed only at boot (`is_match_day()`, calendar day: 4 wasted polls at
  04:00, then nothing) or on a page visit: the Roma–Atalanta pings of 2026-09-05 existed only
  because a /live tab happened to be open. The ESPN fast tick (`refresh_live_fast`, free) runs
  inside the same thread, so goal pings depend on this arming.

### Symptom: "Sofascore API blocks (HTTP 403) but I need fresh data"

- **FIRST: re-measure the ban before believing it.** A recorded ban is a *snapshot*, not a
  standing fact — they lift in hours-to-days. Probe with `curl_cffi` + `impersonate="chrome124"`,
  **not plain `curl`**: plain curl gets 403 from Sofascore *even when nothing is banned*
  (that's their normal always-on TLS-fingerprint protection), so a plain-curl 403 proves
  nothing. Measured 2026-07-16: api + www both **200** with live data via curl_cffi while
  plain curl still 403 — the June ban was gone, and two modules deferred as "403, do not
  build" (`live_sofascore`, `sofascore_watcher`) were buildable all along. One cheap probe.
- **TWO different 403s — tell them apart before doing anything, they have opposite fixes.**
  Measured 2026-08-25 from a university network (egress `131.94.x.x`, an institutional
  NAT): **every** Sofascore path 403'd — `www` HTML, `www` API, `api.sofascore`, and
  also `/robots.txt` and `/favicon.ico`. A static asset 403 cannot be a rate limit you
  earned, so that is the tell. Body is `{"error": {"code": 403, "reason": "Forbidden" }}`
  with **`server: Varnish`** — Sofascore's own edge denying the IP wholesale, NOT the
  Cloudflare fingerprint ban described below.
  - **Blanket-IP deny** (robots.txt 403, `server: Varnish`): the egress IP is denied.
    The HTML fallback DOES NOT help — it 403s too, so the page-tier map below is moot.
    Not a school firewall either: verify by curling any Cloudflare-fronted host, which
    returns 200. **Fix: change network** (hotspot/VPN). Waiting does nothing.
  - **Cloudflare fingerprint ban** (api tier 403, `www` HTML still 200): the documented
    case below — burn the cooldown, scrape the HTML.
  - Detection one-liner:
    `python3 -c "from curl_cffi import requests as r; x=r.get('https://www.sofascore.com/robots.txt',impersonate='chrome124'); print(x.status_code, x.headers.get('server'))"`
    → `403 Varnish` = blanket IP deny; `200` = IP is fine, problem is elsewhere.
  - While blanket-denied, `football-data.co.uk` still serves results (verified 200 the
    same minute) — that is the working third source for scores, not Sofascore HTML.
  - **Third shape, measured 2026-09-05 (Roma–Atalanta, T-39 lineup fetch):** `robots.txt`
    **200** (so not the blanket deny) while BOTH `api.sofascore.com/api/v1/event/<id>/lineups`
    and `www.sofascore.com/api/v1/...` answer `403 {"error":{"code":403,"reason":"challenge"}}`,
    `server: Varnish`. A JS challenge on the API tier only; every impersonation profile gets it.
    The lineup chain then produced nothing — and the first diagnosis of why was WRONG
    (`FOOTBALLDATA_KEY` IS set; the check had grepped other names). The real state: the
    football-data.org **free tier carries no `lineup` field at all**, API-Football's free plan
    refuses the 2026 season, and the scheduler ran the fetcher in a subprocess with
    `capture_output=True`, so none of it was ever logged. Fixed the same day: **ESPN is the
    second link** (`scraper/espn_lineups.py`, key-free, full XI + bench ~T-60, verified live on
    Roma–Atalanta with Pašalić on the bench), `lineup_chain_status.json` names each source's
    outcome every run, the scheduler logs the child's WARNING lines and pushes the reason to
    Telegram once per match. Player rows carry `lineup: confirmed|predicted|recent`; the /picks
    card marks non-confirmed players `XI prob. NN%` and an uncertain predicted starter is priced
    as the start%/bench mixture (`_mix_start_sub`). ESPN quirk: the DEFAULT python-requests
    agent gets 200, a browser UA gets 403 (curl_cffi is the third rung). **Self-checking, not
    "always works":** `health_check.check_lineup_sources` probes ESPN every cycle when a Serie A
    kickoff is inside 30h and goes CRITICAL when a match inside T-45 (or kicked off <3h ago) has
    no sheet, carrying the chain's own reason; the lineup stage retries every cycle down to T-5
    and a sheet that lands AFTER the T-30 run re-fires `prediction_update` so the pricing is
    redone on the XI. If a player line still says `XI prob.` at kickoff, the health JSON and
    `lineup_chain_status.json` say why — read those, don't re-diagnose the sources.
    **Same shape hit the live monitor mid-match (all three of `/incidents`, `/statistics`,
    `/lineups`), from a HOME IP.** Cookies from a prior www page visit, Referer/Origin headers
    and every impersonation profile still 403; rapid retries add `curl (7)` refusals. No
    request-level trick found. **Live stats/events therefore come from ESPN**
    (`scripts/data/live_espn.py`, unauthenticated `site.api.espn.com` scoreboard + summary,
    specimen-verified on the live match: possession, shots, SoT, blocked, corners, fouls,
    saves, tackles, clearances, cards + goals/cards/subs; NO per-player stats).
    `live_sofascore.fetch_live_data_for_matches` trips a 10-min breaker after a cycle where
    every Sofascore endpoint 403'd (one blocked cycle burns ~2 min of backoff, longer than
    the poll interval) and goes straight to ESPN; a match no source answered is OMITTED
    (last good data kept) and stamped `live_fetch_error`; `live_source` names the feed and
    the /live card shows it.
- **Throttling ≠ ban.** Rapid successive requests return `CurlError (7) Failed to connect
  ... port 443` — a *connection* error, not a 403. Back off ~20s; it recovers. Don't read it
  as the ban returning.
- **What you'll see** (a real ban): `api.sofascore.com/api/v1/...` returns 403 across all curl-cffi profiles, all domain variants, all timing.
- **Why**: Cloudflare IP-fingerprint ban, often after heavy scraping. Lasts hours to days.
- **Fix**: `www.sofascore.com/tournament/...` HTML pages return 200. Parse the embedded `<script id="__NEXT_DATA__">...</script>` JSON blob. Standings + match incidents + venue + referee + stoppage time + attendance live directly under `props.pageProps` (since ~2026-06; previously nested in `props.pageProps.initialProps` — the web/app.py parsers support both paths).
- **Match pages DO now carry incidents (re-measured 2026-09-05)**: `__NEXT_DATA__` on
  `/football/match/<slug>/<customId>` holds an `incidents` array (goals/cards/subs/periods
  with `homeScore`/`awayScore`) — the 2026-06-11 "i18n strings only" finding is stale for
  events. It still has NO `statistics`, so the HTML tier cannot feed live team stats.
  `/event/<id>` 302s to the slugged URL. Not wired (ESPN covers events too); if ESPN ever
  goes away, this is the Sofascore path for events, statistics stay ESPN-or-nothing.
- **Page-tier map (measured 2026-06-11, mid-ban)**: NOT all www pages are equal. **Tournament hub pages** are ISR-rendered FRESH (live scores within minutes — use these). **Daily-schedule pages** (`/football/{date}`) are stale prerenders (opener showed `notstarted` 75 min after kickoff) — last resort only. **Match pages** carried i18n strings only in June 2026 (NO event/lineups/statistics payloads); by 2026-09-05 they carry `incidents` but still no statistics/lineups — an HTML fallback for lineups or player stats is still IMPOSSIBLE; during bans, lineups degrade to caps-fallback XIs and the stats parquet catches up on the first healthy API run (`events/last` re-serves history).
- **Sentinels**: SA standings page must contain `Inter`; EPL must contain `Arsenal`. If sentinel missing → schema break, log and trip breaker.
- **Prevention rule**: **HTML scraping with breaker is the canonical fallback for Sofascore**. Never just retry the API in a loop when you get 403 — burn the cooldown, scrape the HTML. And before writing any NEW page parser, fetch one specimen and confirm the data is present AND fresh (see the global "never write a parser against an unverified source" rule — this project paid for it).

### Symptom: "EPL data missing where SA has it"

Common causes and where they live:

1. **Helper reads only the SA file**: e.g. `_load_match_team_stats` opened `match_team_stats.parquet`, missing `match_team_stats_premier_league.parquet`. **Rule**: every loader that takes a `match_id` must try BOTH parquet variants in fallback order.
2. **Helper reads only the SA dir**: e.g. `_load_match_lineup` scanned `data/external/sofascore/matches/` only, missing `matches_premier_league/`. **Rule**: scan both directories.
3. **Scraper iterates only SA match_ids**: `get_match_ids()` in `scraper/sofascore_events.py` was pulling from `player_match_stats.parquet` only. **Rule**: loaders that derive a master ID list must concat both league parquets.
4. **Lookup table is SA-only**: `TEAM_TO_CITY` in `scraper/weather.py` had no EPL teams → 0 EPL weather rows. **Rule**: all team-keyed lookups (cities, venues, normaliser maps) must include both leagues.
5. **Endpoint is single-league hardcoded**: `api_team_match_history` was hardcoded to SA parquet. **Rule**: any handler taking a team name must infer or accept league, then read the right source.

6. **A shared CACHE, not a shared parquet** (found 2026-08-25): `matchday_updater._fixtures_cache_path(season)` took no league, so both leagues read/wrote one `fixtures_{season}.json`. `run_matchday_update` loops serie_a → premier_league, so Serie A refreshed the cache and EPL then found it FRESH (6h window), loaded **Serie A's** fixtures, diffed them against **Serie A's** match ids (`_get_existing_sofascore_match_ids()` was also SA-only) and detected nothing. EPL starved on every run — no error, no warning, just `No new matches detected`, which is also what a healthy run logs. Net effect: `matches.parquet` took **zero** EPL rows after 2026-03-22 while the EPL Sofascore stat parquets stayed fresh, and `features_premier_league.parquet` faithfully mirrored the frozen ground truth. **Rule**: a per-league *cache* or *diff basis* is as load-bearing as a per-league output file — if a function takes `league`, every path it derives must consume it. The working sibling `scripts/data/scrape_sofascore.py` (`_league_suffix()`, `_get_output_paths()`) had it right all along; `matchday_updater` was a second implementation that skipped it. **Diff the sibling before theorising.**
7. **A failed refresh must fall back to the cache, not to `[]`** (same fix): when the Sofascore round endpoint 403s (routine, hours-to-days), `_refresh_fixtures_cache` logs at debug and returns `[]`, and detection returned `[]` — blind for the whole ban despite a usable cache on disk. Already-ingested matches get filtered out anyway, so a stale fixtures list is free. **Rule**: never let a failed refresh return empty when a cache exists.

**Residue RESOLVED (2026-08-27)**: `matchday_updater --backfill` diffs finished fixtures against **matches.parquet** (not the stat parquets) and rebuilds missing rows from the per-match JSONs already on disk — no network, idempotent (dedup keep="first"). The 80-match EPL gap (71 of 2025-26 + 9 of 2026-27) was backfilled with it: EPL now 380/380 + 10/10, score cross-check vs the stat parquets 0 mismatches. Note: backfilled rows carry 100% xG/possession while ALL older EPL rows carry none — EPL ground truth never had team stats before this. `results.json` is still SA-only, so `_fallback_ingest_from_results` still can't cover EPL; --backfill is the EPL recovery path.

**Prevention rule (umbrella)**: **whenever you write `data/external/sofascore/X.parquet`, immediately also handle `X_premier_league.parquet`** — and same for any other ACTIVE_LEAGUES file convention. Use this idiom:
```python
for fname in (f"{base}.parquet", f"{base}_premier_league.parquet"):
    p = DATA_DIR / "external" / "sofascore" / fname
    if p.exists():
        ...
```

### Symptom: "a derived cache under data/parsed/ stopped tracking its source, and nobody noticed for months"

- **What you'll see**: a feature family that is *partially* filled — high for old seasons, ~87% for last season, 0% for this one — with no error anywhere. `data/parsed/<x>.parquet` has an mtime months old while the raw files it derives from are current.
- **Why it happens**: the build-once cache idiom
  ```python
  def _ensure_cache():
      if CACHE_PATH.exists():
          return pd.read_parquet(CACHE_PATH)   # <-- frozen forever
      ...build...
  ```
  Its docstring will often *claim* "cached for incremental updates". There is no incremental update: the first successful build is the last one. Found 2026-08-25 in `features/missing_players.py`, frozen since 2026-04-22 — 3,329 rows against 6,776 match JSONs on disk, and **1,866 of the rows it did hold came from JSONs Sofascore has since rewritten** (a match JSON is rewritten after kickoff as lineups and absences are confirmed, so "cached" ≠ "accurate").
- **Fix**: keep the watermark **in the data**, one `source_mtime` column per row, and re-parse a file when `stat().st_mtime > row.source_mtime`. **Do NOT compare against the cache file's own mtime** — writing the cache stamps it `now`, so every source rewritten between two cache writes becomes invisible permanently.
- **Verify with idempotence, not a diff**: call the refresh twice; the second call must parse **zero** files and return a frame equal to the first. A test that only asserts "the frame didn't change" passes with the file-mtime bug still in place.
- **Same walk, same trap — check league parity too**: these walkers iterate `data/external/sofascore/matches/` and carry a dead `if "premier_league" in season_dir.name: continue` guard. The EPL lives in the **sibling top-level dir** `matches_premier_league/`, never in a subdir, so that guard matched nothing and the EPL was simply never scanned — `features_premier_league.parquet` had *none* of these columns. Sofascore ids are disjoint across the two dirs (verified 3,389 vs 3,387, overlap 0), so one cache keyed on `sofascore_id` covers both.
- **Second instance, fixed 2026-08-25**: `features/first_half_splits.py` had this defect verbatim — cache frozen at 1,465 rows (22% of the 6,775 JSONs carrying a 1ST period), EPL never scanned. Fixed the same way, but note the difference that made it a separate decision: `missing_players` is a match-level signal so a refresh only fills nulls, whereas first-half splits feed `_rolling_per_team`, so refreshing **changes existing non-null rolling values**. Measured on Serie A: 53,661 cells newly filled, **0 lost**, and 2,041 of 47,502 previously-filled cells changed (4.3%; median relative change 12%, p90 50%) — the rolling window now spans the real last-N matches instead of whichever N happened to be cached. **Always measure this delta before refreshing a cache that feeds a rolling window**, and treat it as a training-set change.
- **Prevention rule**: **a cache keyed on "does the file exist" is not a cache, it is a snapshot.** Any derived artifact under `data/parsed/` must record what it derived from (`source_mtime`) and re-derive when the source moves. If you write `_ensure_cache`, write the twice-in-a-row idempotence test in the same commit.

### Symptom: "a whole feature family is 100% NULL for the CURRENT season only, and a fresh rebuild doesn't fix it"

- **What you'll see**: `features_serie_a.parquet` was rebuilt hours ago, yet e.g. `home_squad_size`, `home_avg_player_value`, `home_max_player_value` are 100% NaN for the in-progress season while ~90% filled for the previous one. No error, no warning — the build logs success.
- **Why it happens**: `config/settings.py:SEASONS` is a **hand-maintained literal list** and it lags the calendar. On 2026-08-25 it still ended at `"2025-2026"` while `get_current_season()` returned `"2026-2027"`. Any per-season enrichment written as `seasons = [season] if season else SEASONS` therefore **never iterates the season being played**. Two such loops existed in `features/build.py` (`_add_odds`, `_add_market_data`), costing 10 squad-value columns + 58 odds/disagreement columns (3.4% fill vs 74.5% the season before) — all of them live model features.
- **Fix**: `features/build.py::_seasons_to_enrich(feature_df, season)` — iterate the seasons **actually present in the frame**, not the config list. Each of these loops is already masked per season and no-ops on a season it has no rows for, so the present-seasons list is a free superset that never needs a rollover edit.
- **Do NOT fix it by appending to `SEASONS`.** 23 non-test modules import that constant, including `scripts/analysis/backtest_unified.py` and `data_quality_report.py`. Pushing a 10-match partial season into all of them is a much larger, unaudited blast radius than the enrichment bug it would fix — and it re-arms the same trap next August.
- **Detection**: `python3 -c "import pandas as pd; d=pd.read_parquet('data/features/features_serie_a.parquet'); cur=d[d.season==d.season.max()]; print(sorted(c for c in d.columns if cur[c].isna().all() and d[c].notna().mean()>0.5))"` — any column filled historically but wholly null in the newest season.
- **Measured outcome (2026-08-25)**: after the fix AND a step-cache bust, Serie A 2026-2027
  squad value went 0.0% -> 100.0% and odds 3.4% -> 54.1%. The fix alone was NOT enough:
  `odds` and `market_data` recomputed every run, but a later `[CACHE HIT]` step restored a
  stale frame and discarded them. That step cache was deleted on 2026-09-06 (see the
  RESOLVED section below); every build is fresh now.
- **Prevention rule**: **never gate a per-season loop on `config.SEASONS`.** Derive the season list from the data in hand. A hand-maintained calendar constant is a time bomb with an annual fuse, and it fails *silently* — the skipped season looks exactly like a season with no data.

### Symptom: "I fixed a feature module, the rebuild logs success, and the parquet is byte-identical" (RESOLVED 2026-09-06 — step cache DELETED)

Until 2026-09-06 `features/build.py` cached every step's WHOLE cumulative frame under
`data/cache/features/<league>/` and a cache hit REPLACED the frame, so a step recomputed
at position 46 was discarded by the `[CACHE HIT]` at 47; and the fingerprint hashed the
two-line plugin wrapper, never the `features/*.py` module it delegated to, so editing a
feature module invalidated nothing. Three committed fixes sat inert for a full session
(2026-08-25). The weekly retrain and the matchday rebuild already ran `use_cache=False`;
the daily build was the only reader, and it served a frame the models were not trained on.

**Fix**: the cache is gone. `FeaturePipeline.build(state)` and `build_features(season)`
have no `use_cache` / `write_cache`; every build is a fresh ~23-min run and the served
frame is the trained frame by construction. `data/cache/features/` was deleted (926 MB).

**Prevention rule that survives the fix**: **a cache that stores the whole frame and
replaces it on hit is a checkpoint, not a cache — never reintroduce one.** If build time
ever forces a cache back, it must store only the columns its step ADDS, merge them, and
key on the callee module's source + the real input files. And **never trust
`[computed]` in the log as evidence a value reached the parquet** — diff the parquet.

### Symptom: "the staleness banner is red but the dashboard data is demonstrably correct"

- **What you'll see**: the global banner dumps a raw Python dict across the bottom of every
  page — `Live HTML scrape failing — serving cached parquet data. Parquet ages: {'serie_a':
  {'html_ok': False, ...}}` — while `/api/standings/<league>` serves a complete, correct
  20-row table for both leagues.
- **Why it happened**: `degraded_parquet_only` fired on `not any_html_ok` alone. That asks
  "is the preferred SOURCE reachable?" when the only question a reader cares about is "is the
  DATA I'm being shown behind?" On a denied egress IP those two answers disagree permanently:
  Sofascore 403s every tier while the parquet fallback is complete and current.
- **Fix (2026-08-26)**: `_league_ingest_lag()` in `web/app.py` compares the fixture calendar
  against the standings payload the dashboard actually serves — `missing = played fixtures
  not ingested`, with a 24h grace matching the daily ingest cadence. HTML down **and**
  `missing > 0` → `degraded_parquet_only` (red, `ok: False`). HTML down and everything played
  is ingested → `html_blocked_data_current` (`ok: True`, banner hidden, one-line message).
- **Two traps inside that fix, both paid for**:
  1. **Fail CLOSED on unknown.** `missing is None` (calendar unreadable) counts as behind. The
     opposite already happened here: `_club_leagues_dormant` read fixtures from a results-only
     store, got zero every time, and pinned the banner green over a live Serie A failure.
  2. **A cancelled fixture keeps its original past timestamp for the rest of the season.**
     Counting it as should-have-been-played pins `missing > 0` forever and re-arms the same
     false banner by a new mechanism. Exclude `canceled`/`postponed` — the sibling
     `_next_fixture_for_team` already did, and disagreeing with the sibling is how two readers
     of one file drift apart. Do **not** narrow to `status == "finished"`: a fixture file whose
     statuses haven't flipped yet would undercount and fail OPEN.
- **Prevention rule**: **a health check must assert on the artifact the user is served, not on
  the reachability of the source you would have preferred.** And never interpolate a raw dict
  into a user-facing string — if the detail matters, it belongs in the JSON payload
  (`leagues_health`), not in the banner.

### Symptom: "a season-stamped filename is hardcoded and silently addresses last season"

Third instance of this trap in this file (see also `config/settings.py:SEASONS` above). Found
2026-08-26 in `web/app.py`, **twice in the same module**:

- `_LEAGUE_FIXTURES_FILE` and the `fixtures_paths` dict inside `/api/data-freshness` both named
  `fixtures_2025_2026*.json`. After the 2026-08-01 rollover they addressed a file frozen on
  Jun 1 while the live files (`fixtures_2026_2027*.json`) were hours old.
- **Two silent failures, no error either time**: `_next_fixture_for_team` searched a *finished*
  season for an *upcoming* fixture — 0 of 385 rows qualified, so it returned `None` for every
  team, forever. And `fixtures_age_hours` reported **2067h** instead of ~9h, permanently arming
  the `max_file_hours >= 36` branch — which is why this file's own restart-procedure note used
  to name `fixtures_stale_html_ok` as the healthy signal. **That note was written against a
  false reading.**
- **Fix**: `_league_fixtures_path(league)` delegates to `scripts.utils.match_timing.
  _sofascore_fixture_files()`, which derives the season from `get_current_season()`. One
  definition cannot drift from itself.
- **Detection**: `grep -rn "20[0-9][0-9]_20[0-9][0-9]" --include='*.py' .` — any season literal
  in a path is a time bomb with an annual fuse.
- **Prevention rule**: **never write a season into a filename literal.** Derive it, and derive
  it by calling the one existing helper rather than re-implementing the naming convention —
  the repo had a correct, well-documented deriver the whole time and three call sites ignored it.

### Symptom: "predictions.json contains the OTHER league's matches" / "Data Validation Warning repeats twice a day forever"

- **What you'll see** (found 2026-08-27, the day before SA go-live): `predictions.json` had 32
  rows — 14 Serie A + 18 EPL fixtures, ALL tagged `league: serie_a`. The validator caught it
  within hours as `odds_full.json: missing 18/32 prediction matches` and said so twice a day
  for 3 days; the repetition trained the reader to ignore it.
- **Why — three stacked defects**:
  1. `predict_unified.load_upcoming_matches()` absorbed the Sofascore fixture files (which
     carry BOTH leagues) with a date filter but **no league filter** — a regression from the
     2026-08-24 stale-fixtures fix. Its non-SA sibling `_load_league_matches` filtered; the
     SA branch didn't. **Diff the sibling.**
  2. The engine stamps every prediction with the RUN's league → EPL rows became `serie_a`.
  3. `betting_unified.load_predictions()` gates **per FILE**: predictions.json passes as
     serie_a wholesale, and `load_odds_full()` merges ALL leagues' odds — so gated-league
     EPL matches were priceable and bettable as Serie A, at SA's looser Kelly.
- **Fix**: league guard in `_absorb` (predict_unified), foreign-league drop + warning at the
  engine choke point (`run_ensemble_predictions`), per-league pairs in
  `_check_cross_coverage`. Regression test: `test_epl_fixture_never_enters_the_serie_a_loader`.
- **Second instance (found 2026-08-31, four days after the first)**: the fix above gated
  `predictions*.json` only. `goal_predictions.json` (and btts/cards/corners/margin) are
  merged both-league files with **no league field** (23 rows = 10 SA + 10 EPL + 3 stale),
  and `scan_ou_market` — the ONLY enabled market — priced them against the merged odds
  with no gate. An EPL O/U bet would have been journaled as Serie A the moment its edge
  landed in band. Caught only because near-miss logging (`near_misses` in the slip, top-5
  in the run log) listed Arsenal–Chelsea. Fix: `_gate_aux_predictions` in `run()` +
  `scan_ou_market` skips matches outside `pred_by_match`. **When you audit a gate, enumerate
  every input the priced path iterates, not the one the gate was written for.**
- **Prevention rules**: **a per-file betting gate is only as safe as the file's homogeneity —
  any multi-league source feeding a per-league gate needs a row-level league check at the
  choke point.** And **a validation warning that fires unchanged twice a day is not noise to
  silence, it is a finding to READ** — dedup the alert (now signature-gated in
  run_full_pipeline: notifies only when the critical-issue SET changes, state cleared on
  recovery), never mute the check.

### Symptom: "Telegram is ~11 messages/day of machine status" (fixed 2026-08-27)

- **Measured** (notification_history.jsonl, 18 days): 200 sends — 77 Health (count-churn
  re-alerts: `missing 18/32` → `17/31` minted a fresh issue key every 30-min cycle), 37
  routine "✅ pipeline done" cards, 36 repeated validation warnings, 35 "N parlay picks
  ready" (against the Jun-15 parlay guardrail).
- **Fix**: `_issue_key` now collapses EVERY number (catch-all `\d+` → N); transient window
  45→120 min (monitor cycle is 30); routine-success scheduler cards persist state but don't
  send; dry-day pipeline cards don't send; parlay push removed (user decision; the generator
  and `/parlays` themselves were deleted 2026-12-06); 6 dead notify builders deleted; quiet hours 23:00–07:00 enabled (alert+live
  bypass; overnight routine messages are DROPPED on Telegram not queued — the 09:00 digest
  covers them; macOS unaffected). Tests: `tests/test_notify_dedup.py`.
- **Prevention rule**: **the history file logs the macOS fallback `message`, NOT the
  `tg_html` Telegram actually renders** — judge Telegram content from the builder code, and
  judge VOLUME from the history. And **an alert channel averaging 4+ machine-status pings a
  day is a broken alert channel** — every new notify call site must say what changed and fire
  only on change.

## Telegram surface (audited 2026-09-07) — what sends, what breaks quiet hours

The 2026-08-27 cut above fixed VOLUME. The 2026-09-07 audit read the same layer for
CORRECTNESS and found four defects, all now closed. Read this before adding a card.

- **`priority` is the quiet-hours gate, so every `category="live"` call site must state
  it.** Quiet hours (23:00–07:00) no longer pass `live` wholesale: `alert` always
  bypasses, `live` bypasses only at `PRIORITY_URGENT` — which in practice means *there is
  a bet on this match*. Everything else is held (Telegram DROPS, not queues; macOS is
  unaffected). `_DEFAULT_PRIORITY[("live","info")]` is URGENT, so a site that passes no
  priority bypasses quiet hours **by inheritance** — the three raw sites in
  `live_monitor.py` were correct only by accident. They now say `priority=PRIORITY_URGENT`
  next to their `has_bets` gate, and `test_every_raw_live_notify_states_its_priority`
  fails on any new one that doesn't. `notify_goal` derives it from `has_active_bet`;
  `notify_full_time`'s legacy fallback from `had_bet`; `inplay.py`'s paper ping is
  `PRIORITY_NORMAL` (paper money never wakes anyone).
- **Live pings are league-gated, default `serie_a`.** `live_monitor.GOAL_PING_MODES` =
  `all` / `serie_a` / `bets`, stored in `pipeline_state.json:live_goal_pings`, switchable
  on `/live`. `serie_a` = Serie A always, any other league only with a bet on it — 24 of
  64 live cards in the 09-05..09-07 window were EPL, a league whose betting is gated, so
  they could not flip a decision. The gate **fails OPEN**: an unrecognised league still
  pings, because silencing a real Serie A goal costs more than one card too many.
  `live_pings_allowed` is the ONE gate — the FT card had none at all before this, and a
  suppressed FT card still latches `_ft_notified` so it is not retried every cycle.
- **Two failures that were silent are now cards.** A bankroll load failure aborts betting
  and pushes `CRITICAL: Bankroll Error` (it used to `from notify import send_notification`,
  a name that has never existed there — the ImportError went into a bare `except: pass`,
  so the engine refused to bet in total silence). And the journal refusing a selected bet
  pushes `notify_journal_rejected` — that WARNING was the only trace while the date-blind
  dedup ate every real bet for nine days.
- **The promotion gate announces itself.** `market_promotion.evaluate_promotions` collects
  `promoted` / `demoted` / `stake_up` / `stake_down` transitions and pushes
  `notify_market_promotion` **after** the state write (a failed notification must never
  cost the state change it describes) and only `if transitions`. Comparison is against the
  PERSISTED scale, so a steady state never re-pushes; a market oscillating across the
  demotion boundary DOES get a card per flip, deliberately — each flip halves or doubles
  the money on the next slip.
- **The gate is scored from BOTH settlement paths (2026-09-08).** Until then
  `evaluate_promotions()` had ONE call site: inside `settle_picks()`, the PAPER path, and
  only `if summary["settled"]`. Real O/U bets settle through `settle_bets()` straight off
  the results dict while paper props wait on player stats that land 14h+ later — so a run
  that settled real money and no paper pick left the incumbent ladder un-scored: no
  `stake_up` / `stake_down` card could fire and the next slip staked off a stale
  `stake_scale`. The incumbents' first real transition (30 settled since go-live) is
  exactly that shape. `settle_bets` now calls it too, outside the settle lock, at the
  choke point every real path goes through (auto_settle, run_full_pipeline,
  results_fetcher's own main). Idempotent — transitions diff against the PERSISTED state,
  so both paths firing in one run pushes once. Test:
  `test_a_real_settlement_alone_scores_the_gate_and_pushes_the_stake_card`.
- **Commands come from one registry.** `telegram_bot._COMMANDS` owns `command` / `menu` /
  `help` / `group` / `in_menu`; `_MENU_COMMANDS` (the `setMyCommands` payload) and
  `/help` are both derived from it. `tests/test_telegram_commands.py` parses the router's
  dispatch branches out of the source and asserts set equality both ways, so a command can
  no longer exist in the menu without a handler or vice versa, and every registered
  command appears in `/help`. The World Cup surface (11 legacy commands, the bet tracker,
  the ladder, the pre-match alerts) was deleted on 2026-09-07 — see the removal commit.
- **A card Telegram rejects is not lost — it arrives BROKEN, and almost silently.**
  `_notify_telegram` retries a failed `parse_mode: HTML` send once with `parse_mode`
  removed, so a malformed card is delivered with its tags showing and the only trace is
  `Telegram chunk N sent without HTML (fallback)` at INFO. Never judge card health from
  "the message arrived".
- **A builder must NOT open its body with the card's own title.** `_notify_telegram`
  prepends `"<emoji> <b>{title}</b>"` to every card, so a `tg.title("X")` under
  `notify(..., title="X")` prints the header twice. Three did it — `notify_market_promotion`,
  `notify_no_action`, `notify_scheduler_run` (whose own docstring says "ONE title line
  only") — and nobody saw it, because `notification_history.jsonl` logs the macOS body and
  never the HTML: the duplicate exists only in the bytes POSTed. Found 2026-09-08 by
  capturing them. A body MAY open with its own bold line when it says something DIFFERENT
  (`notify_settlement`'s section heading). `test_no_card_prints_its_own_title_twice` runs
  the whole `_CARD_BUILDERS` list through the real transport and fails on a repeat.
  **The list is the coverage — a manual text comparison of builder-vs-title left three
  cards unresolved and cleared `notify_scheduler_run`, which the test then caught.** So
  the twelve entries take `(monkeypatch, tmp_path)` and set up whatever a card needs
  (`notify_matchweek_summary` reads a journal derived from `notify.__file__`;
  `notify_health_state_change` is silent on a first run and WRITES its dedup state —
  both are redirected, never the live files). **Every card test asserts `payloads` before
  its loop:** `notify_scheduler_run("success")` posts nothing at all (routine success is
  a persist-only card since the 2026-08-27 cut), so without that guard the param went
  green having checked zero bytes. A per-card test with no non-empty precondition is the
  vacuous-pass shape of `verification.md` #5.
- **Validate a card against Telegram's OWN parser for free: POST it with `chat_id: 0`.**
  Measured 2026-09-07: the API parses entities BEFORE it validates the chat, so malformed
  HTML answers `can't parse entities: ...` and well-formed HTML answers `chat not found`.
  Nothing is delivered either way. All 16 production payloads (built through the real
  `_notify_telegram`, urlopen blocked) answered `chat not found`. Bare `&` and `>` are
  accepted; a bare `<` is NOT — which is why the plain-text path escapes with
  `_html_escape(message)`, and why the realistic breaker is an exception repr
  (`<class 'ValueError'>`, `<Response [403]>`) in a failure card, not a team name.
  `test_the_bytes_we_post_are_html_telegram_accepts` is the offline proxy for that probe
  (Telegram's tag whitelist + balance); re-run the live probe after touching the escaping.
- **A test card goes through `notify.send_test`, and "sent" is per channel (2026-12-07).**
  The command line (`python scripts/pipeline/notify.py --test`) and the /system button
  both sent an ordinary `notify()` in the `system` category, which is off on Telegram by
  default: with a working token the test could not reach Telegram, the command line said
  "the message failed to send, check your token", and the button said "Sent!" on the
  endpoint's `ok` whatever came back. `send_test` asks no category and no quiet hours (the
  person is at the screen), keeps the global mute and a switched-off channel, and answers
  per channel `sent` / `why` / `detail`; a refused send carries Telegram's own words
  (`_LAST_TELEGRAM_FAILURE`: 401 Unauthorized = the token, 400 chat not found = the chat
  id; never the request, whose URL is the token). The command line exits 1 when a channel
  that is set up did not take the card. Found the day the credentials came back: `.env`
  did not exist on this machine, and `.env.example` held placeholder words that every
  reader takes for a key (its values are empty now). The quiet hours of 2026-08-27 live in
  `data/notification_preferences.json` (the code's default is off): the file was gone with
  the rebuild and was written again that day, 23:00 to 07:00.
- Tests: `tests/test_notify_gaps.py`, `tests/test_live_ping_gate.py`,
  `tests/test_telegram_commands.py`, plus the existing `tests/test_notify_dedup.py`.

### Symptom: "health-monitor flags 64 sparse columns CRITICAL but they're known-empty by design"

- **Why**: `features_quality` check flags any column >90% NaN unless its prefix is in `SPARSE_PREFIXES`. New feature families (e.g. `home_fh_*` first-half rollups, `home_xg_share_*` zone xG) weren't allowlisted.
- **Fix**: add the prefix to `SPARSE_PREFIXES` in `scripts/pipeline/health_check.py`.
- **Prevention rule**: **when adding a feature family that's known to be partially populated** (recent seasons only, sub-set of leagues), add the prefix to `SPARSE_PREFIXES` in the same commit.

### Symptom: "`/historical/` Odds API returns 422 INVALID_MARKET"

- **What you'll see**: backfill script burns credits but writes 0 rows.
- **Why**: `/historical/sports/<sport>/odds` only supports `h2h`, `totals`, `spreads`. **Not** `btts`, `double_chance`, `team_totals`, `draw_no_bet`, player props.
- **Fix**: never request `btts` etc. on the historical endpoint. Use per-event `/events/{id}/odds/` for those — and only on live future events, never historical.
- **Reference table** (memorise this):
  | Endpoint | Markets allowed |
  |---|---|
  | `/odds/` (bulk) | h2h, totals, spreads |
  | `/historical/sports/<s>/odds/` | h2h, totals, spreads |
  | `/events/{id}/odds/` | btts, double_chance, draw_no_bet, team_totals, alternate_totals, alternate_spreads, all player_* |
- **Prevention rule**: **invalid-market 422s STILL COST CREDITS**. Validate market×endpoint compatibility before sending.

### Symptom: "Groq bill is hundreds of dollars" (FIXED 2026-05-06, feature DELETED 2026-12-05)

- **What it was**: `scripts/prediction/sentiment_analyzer.py` made 5-15 web-search calls per match on every build ($73 a month on Groq's compound-beta alone). Switched off behind `RUN_SENTIMENT` in May, deleted in December with `features/sentiment_analysis.py` (see the 2026-12 section). Nothing in the tree calls Groq or Gemini any more.
- **Prevention rule**: **any external-API caller must declare a $-budget cap in env, default-low.** A per-call counter is not a budget. Models that take a billable action per fixture × per build × per day need their cost computed against the call frequency before shipping.

### Symptom: "Match Intelligence shows corners/cards" (REMOVED 2026-05-06, everything DELETED 2026-12-05)

- **History**: in May 2026 the Match Intelligence card showed `λ ≈ 10.00` corners and `λ ≈ 4.50` cards on every match (a silent fallback to constants after the model files were deleted). The walk-forward corners + cards models were then scored on held-out 2024-25 (380 matches): **all six lines had skill ≤ 0**, AUC 0.51-0.60, cards over-predicting "Over" by 11-14pp after calibration. They were unwired, and the scripts, the artifacts' readers, the card and `/api/match-intel` are deleted since 2026-12-05 (see the 2026-12 section, "A goal row is the O/U models' numbers").
- **Re-enabling such a market requires**: a held-out backtest with skill > 0.02 and ECE < 0.05 on a season the model never saw, real bookmaker prices for the market, and the promotion gate (paper first).
- **Prevention rule**: **a model is not "production" because the trainer ran successfully — it's production after a held-out backtest beats the always-predict-base-rate baseline.** Skill score is the floor: `1 - brier/baseline_brier > 0`. Anything below is not wired into a UI or a bet generator.

### Symptom: "ML classifier probabilities look arbitrary / the ensemble's ML leg disagrees with everything on upcoming matches" (the second builder DELETED 2026-12-06)

The engine's own feature builder described here no longer exists: a fixture is scored on the row
the pipeline built for it or not at all (see the 2026-12 section). What follows is the history.

- **What you'll see** (measured 2026-08-31): on upcoming fixtures the CatBoost 1X2 model saw
  **8 of 126 features reproduced exactly** vs the training rows for the same matches (ML L1
  0.22 vs market), while the same model scores 51% on walk-forward CV. Nothing errored.
- **Why**: `FeatureBuilder` in `ensemble_prediction_engine.py` approximated every upcoming row
  from a **team cache** — each team's most recent played row, whose `home_*`/`away_*` values
  are the PRE-match state of that PREVIOUS game (one match stale), with matchup/derived
  features borrowed from the wrong opponent. The real serving path,
  `features.build.build_upcoming_features` (fixtures through the 58-step pipeline), existed
  but nothing called it — and it was broken: fixture rows had `match_id=NaN`, so downstream
  merges joined NaN to NaN (10 fixtures → 1,008,000 rows, OOM), and it wrote the poisoned
  frames into the PRODUCTION step cache mid-build.
- **Fix (2026-09-01)**: `_fixture_frame()` gives fixtures the canonical
  `"{date}_{home}_{away}"` id, NaN scores and `matchweek = last played + 1`;
  `FeaturePipeline.build(write_cache=False)` for ad-hoc frames; daily
  `build_upcoming_feature_rows()` → `data/features/upcoming_features_{league}.parquet`
  (run_full_pipeline Step 10d + after the incremental feature rebuild, 24h gate, never on the
  T-30 path); `FeatureBuilder._load_prebuilt()` serves that row when (home, away, date)
  matches and the derived/interaction mirrors become fill-only; `ML_CACHE_FALLBACK_SCALE=0.5`
  halves the ML weight on any match still served from the cache (EPL, missing file).
  Blind MW3 rebuild: **94/126 exact**. The remaining 23 inexact features are one cluster
  (attack/defense strength → poisson_*, league/matchweek avg goals, position momentum) whose
  TRAINING values contain same-matchweek lookahead — the serving row is now the honest one;
  making training as-of is open work ("P1b" in `.plans/p1-ml-serving-skew-findings.md`).
- **Same session, same retrain**: the Aug-25 matchweek retrain shipped a **1-tree draw
  detector** (P(draw)=0.26 on every row) because the final fit early-stopped on the 10-match
  current season. Restored from archive; trainer now early-stops on a ≥200-match season and
  refuses to save a <20-tree / flat model (`tests/test_draw_detector_final_fit.py`).
- **Prevention rules**: **a serving feature builder is correct only if it is the training
  pipeline run on the unplayed row — an approximation from cached rows must be measured
  against the training parquet (exact-match rate per feature) before it is trusted, and any
  fallback path must announce itself (`last_feature_source`) and cost the model weight.**
  A fixture row entering the pipeline needs the same identity key as a played row. Ad-hoc
  pipeline runs must never write the production step cache. And a retrain's early-stopping
  set must meet the same n-floor as its gate folds.

### Symptom: "the T-30 log says `Journal: recorded 1 bets` but bet_journal.json has nothing new" (FIXED 2026-09-05)

- **What you'll see**: `Selected: 1 bets`, `Saved bet slip`, `Journal: recorded 1 bets` in
  `logs/pipeline.log`, and one line above them
  `Duplicate blocked: Lazio vs Milan OVER 1.5 already exists as 2026-03-15_Lazio_vs_Milan_OU_1.5_OVER_1.5`.
  The real journal took **zero** bets from go-live (2026-08-27) to 2026-09-05.
- **Why**: `bet_journal.add_bet` has a second dedup after the id check — same match + same
  selection, any market name — meant to catch market-name variants (`O/U 1.5` vs `OU_1.5`)
  on the same fixture. It was **date-blind**. Serie A fixtures repeat every season, the bet
  is always O/U Over on the same pair, so a settled bet from last season swallowed this
  season's and returned the OLD id. The caller then logged `len(slip.bets)` as "recorded".
- **Fix**: the guard requires the same `date`; picks additionally require the same market
  (`dedup_by_market=True`); `save_bet_slip` counts ids that start with the bet's own date and
  logs `Journal: N of M bets NOT recorded: …` at WARNING when any were blocked. Test:
  `test_last_seasons_settled_bet_never_blocks_this_seasons`.
- **Prevention rule**: **a "recorded N" log must count what the store accepted, never what
  the caller offered** — and any dedup key on a recurring event (fixtures, matchweeks,
  rounds) must include the date. The real-journal count since go-live is the check:
  `python3 -c "import json;d=json.load(open('data/betting/bet_journal.json'))['bets'];print(sum(1 for b in d.values() if (b.get('placed_at') or '')>='2026-08-27'))"`.

### Symptom: "every `ref_*` feature is NaN for the current season" / "referee_assignments_<league>.parquet has 0 rows" (FIXED 2026-09-05)

- **What you'll see**: `features_serie_a.parquet` current-season rows with `referee` "filled" but
  every `ref_*` column NaN; `matches.parquet` current-season `referee` = `""` (an empty string
  passes every `notna()` coverage check); the weekly refresh log `Saved 0 referee assignments
  to referee_assignments_serie_a.parquet` and a `✗ referees` step; the 1X2 ensemble (three
  `ref_*` inputs) silently loses the referee. The O/U money models do NOT use `ref_*`.
- **Why, three stacked**: (1) the Sofascore fixture list carries no `referee` (0 of 21
  finished 2026-27 fixtures), and `matchday_updater` wrote `referee_info.get("name", "")` —
  `""`, not None; (2) worldfootball publishes a season weeks late, and on 2026-08-31 the
  scraper wrote the EMPTY frame as the per-league cache, which the `exists()` short-circuit
  then served forever (the master `referee_assignments.parquet`, 3,368 rows, was untouched);
  (3) nothing checked referee coverage.
- **Fix**: ESPN names the referee once a match is `post` (`summary.gameInfo.officials`,
  position "Referee", full names in the same space as nine seasons of history — specimen
  Fiorentina–Torino 2026-09-05 → "Davide Massa"; EMPTY pre-kickoff, so this fills ground
  truth, never the upcoming row). `live_espn.match_referee` → `matchday_updater
  _referee_from_espn` on every new row, `backfill_referees` (`--backfill-referees`) on every
  matchday run for played rows still unnamed, `""` normalised to None (196 rows).
  The worldfootball scraper (`scraper/referee.py`) was deleted on 2026-12-06: refused from this machine, nothing read its file.
  `health_check.check_referee_coverage` (WARNING) reads matches.parquet against the fixture
  calendar. Tests: `test_live_espn.py`, `test_matchday_updater.py`.
- **Prevention rules**: **`""` is not a value — write None for a missing field, or every
  coverage number lies.** **A cache written from a failed fetch is a poisoned cache — guard
  the WRITE (`if df.empty: return`), not only the read.** And when a source publishes late
  (worldfootball, FBref), name the second source in the code, not a comment.

### Symptom: "a finished match has a score but no incidents / no team stats, and nothing retries" (FIXED 2026-09-05)

- **What you'll see**: `match_incidents.parquet` stops days behind the fixtures (nine of 21
  finished 2026-27 Serie A matches had zero rows), `goal_timeline.parquet` stalls with it,
  `matches.parquet` rows carry a score and NaN for possession/shots/corners/fouls/cards/HT
  (six rows, `data_source` None), and every run logs `No new matches detected`.
- **Why**: under the Sofascore API "challenge" the `/statistics` and `/incidents` endpoints
  answer nothing while the match JSON still gets written; `update_matches_parquet` then
  stores a score-only row and the detector diffs fixture ids against `player_match_stats`,
  where the match already is. Nothing was ever retried. The same shape hit the referee
  column a day earlier.
- **Fix**: `matchday_updater.heal_from_espn` (every `run_matchday_update` league pass, and
  `--heal-espn`): per finished fixture in the cached list, a match with no incident rows
  gets goals / cards / substitutions from ESPN's post-match `keyEvents` stamped
  `source="espn"` (own goals credited to the beneficiary, like Sofascore; player ids are
  `espn:<folded name>` so the bench-goal join still works and never joins on ""); a row
  with `home_possession` or `home_yellow_cards` NaN gets the boxscore stats, the
  half-time score from `linescores`, the card counts from the incidents on disk and
  `data_source="espn"`, NaN cells only. xG is not on ESPN and stays NaN. ESPN rows are NOT
  coverage: `scrape_incidents` re-fetches those ids and `_save_incidents` replaces the
  stand-ins the day Sofascore answers. Verified: credited goals == final score on 9/9
  refilled matches, HT == fixture `period1` on 11/11. `check_match_record_completeness`
  (WARNING, >14h after kickoff) names the matches still incomplete.
- **Prevention rule**: **a record that exists is not a record that is complete — the
  detector must diff on content (this column is NaN) as well as on presence (this id is in
  the parquet), or a partial ingest is final forever.** And a stand-in row must say it is
  one (`source`) so the real feed can replace it instead of being told the work is done.

### Symptom: "Sofascore is denied and a finished match has no player stats / team stats / shot map" (CHAIN, 2026-09-06)

- **What you'll see**: `check_player_stats_coverage` CRITICAL naming matches, `ingest_chain_status.json`
  with `still_missing`, `sofascore_cooldown.json` present, `pipeline.log` full of 403s from the ingest.
- **What exists now**: `scripts/data/match_record_chain.py` runs after `heal_from_espn` on every
  matchday pass (and as `matchday_updater --chain` / `python3 -m scripts.data.match_record_chain`).
  Per finished fixture it fills each parquet with no Sofascore-backed rows from **FotMob**
  (`scraper/fotmob.py`: full player stats, 3-period team stats, shot map with xG — verified live
  2026-09-06, no key) then **ESPN** (shots / SoT / goals / assists / fouls / cards / saves +
  minutes, boxscore ALL). Every row carries `source`; a stand-in is NOT coverage — the detector keeps
  the match "new", Sofascore replaces the stand-in rows the day it answers (`_save_merged
  replace_stand_ins`, `rebuild_from_cache`), and `all_shots_with_xg` is rebuilt from the cached
  Sofascore json before any stand-in is written. Raw payloads always saved
  (`data/external/fotmob/match_details/`). Player ids: resolved to Sofascore ids from the parquet's
  own history when unique, else `-fotmob_id`.
- **What it does NOT do**: retry Sofascore. The first denial of a run stops the run's fetches and
  writes a 60-min cooldown (`sofascore_cooldown.json` — since 2026-09-06 owned by
  `scraper/sofascore_client.py`, the ONE Sofascore client: every module goes through
  `get_json`, a 401/403/429 parks the tier on the first hit with no retry, `api` and `www`
  tiers park independently (`sofascore_cooldown_www.json`), the live monitor's private
  10-min breaker in pipeline_state is gone, and `tests/conftest.py` redirects the cooldown
  dir so no test can park the live ingest) — 310 logged 403s in two days is how the IP
  got blanket-denied on 2026-09-06. A blanket deny (robots.txt 403, `server: Varnish`, connect
  refusals) lifts with a different egress IP, not with waiting or retries.
- **Reading the state**: `ingest_chain_status.json` names every match, what filled it and why a
  source declined (team name did not normalise, FotMob lists no such match, breaker parked).
  `check_player_stats_coverage` is per MATCH (was per date) and WARNs on stand-ins by name.
- **Prevention rules**: **every row written by a fallback source carries `source`, and a stand-in
  never counts as coverage** — the real feed must be able to replace it, and the detector must
  diff on the source, not on presence. **A source that answers 403 once is parked for the run** —
  every retry is a vote for a longer ban. And a stat the fallback does not carry is None, never 0.

### Symptom: "I want to make the betting go live" / "flip the dry-run flag"

- **`BETTING_DRY_RUN_FROM_MORNING=true` (morning+evening plists) is NOT paper mode — it is
  candidate-deferral, and it IS the live design.** Morning/evening Step 24 generates
  candidates only (no journal write); the commit happens at T-30 via the pre-kickoff-monitor
  (every 15 min) → `run_pre_kickoff()` → `generate_unified_report` + `save_report` →
  `save_bet_slip` journals the bets (and `_archive_bets` journals with supersede). That
  timing IS the edge: journal analysis 2026-04-25 showed >24h-early bets ran −5% ROI,
  <24h bets +63%.
- **Flipping the flag to false makes bets commit at MORNING against stale odds — the −5% path.
  It is an anti-live switch. Never touch it to "go live".**
- The system is de-facto paper exactly when the Odds API key is dead (engine finds no odds →
  0 bets). With a live key the chain is armed end-to-end and nothing needs flipping.
- **Stake size is Nicola's 2026-09-05 decision: Kelly 0.15 (was 0.05), cap 2.5%.** Since
  2026-09-06 there is ONE definition, `config/settings.py` (`KELLY_FRACTION`, `MAX_STAKE_PCT`,
  `LEAGUE_KELLY_FRACTIONS`, `PARLAY_KELLY_FRACTION`): `BettingConfig`, `_LEAGUE_KELLY_DEFAULTS`,
  `market_rules["O/U_Over"]`, the backtests, `ml/evaluation`
  and the advisor's `build_parlay` tool read it (the parlay generator, the other reader of
  `PARLAY_KELLY_FRACTION`, was deleted 2026-12-06; thirteen files carried their own literal before — production
  was 0.15 while five said 0.10 "synced with production"). `tests/test_staking_config.py`
  fails on any lowercase `kelly_fraction = 0.xx` literal outside the definition. Dry run on the MW3 slate: EUR 5–8 a bet → EUR 18–22 (the 1.5 line sits at the cap ×
  the 0.85 marginal-edge multiplier = 2.1%; the multiplier was deleted 2026-12-05). Same day, the cold_home / away_fav_ref veto was
  scoped to 1X2/DC/DNB: O/U candidates are judged on edge alone, 1 → 3
  selected on the same inputs (the veto itself was deleted 2026-12-06, see the 2026-12 section). Both changes reach the T-30 run at its next cycle (the T-30
  is a child process that re-reads the code; see the pick-engine section).
  **Since 2026-09-06 the O/U stake is HALF of this until the since-go-live record earns
  it** (incumbent ladder in `market_promotion.py`, see the promotion-gate bullet): the
  0.15 / 2.5% figures are the ceiling the record unlocks at 30 held-up real bets, not the
  stake on the slip today.
- **Go-live checklist that actually matters** (all verified 2026-08-27): key alive; ledger
  invariants green (journal-derived == bankroll.json); `pre-kickoff-monitor` + `telegram-bot`
  + `settlement` jobs loaded; `betting_unified --dry-run` produces a sane slate (enabled
  markets: O/U_Over 1.5/2.5 only); per-league gate correct.
- **Per-league gate**: `_league_betting_enabled()` — Serie A always on; any other league needs
  `data/models/<league>/deployment_state.json` with `betting_enabled: true`. EPL was set true
  on 2026-04-29 (predates the June "EPL stays gated" decision) and would have silently taken
  real EPL bets; set false 2026-08-27 with `gated_reason`. Lift only via
  `scripts/models/validate_league_deployment.py` after EPL earns the bar.

### Symptom: "`check_launchd_plists` WARNS `weekly-data-refresh: last exit 1` every Monday" (FIXED 2026-09-07)

- **What you'll see**: `logs/launchd-weekly-data-refresh.log` ends `12/13 steps OK … ✗ fbref_htmls`
  (botasaurus "Page too small"), exit 1, and the health check names the job all week. Every
  other step passed; the ImportError/`ValueError` tracebacks in the `-err.log` are OLD content
  (2026-08-17), not that run — check the timestamp before believing a traceback.
- **Why**: `refresh_weekly_data.py` counted the FBref HTML download in `results` (gating) although
  FBref has been headless-blocked since 2026-07 (documented in AUGUST_RUNBOOK) and every run of
  it fails by construction. A step that cannot succeed was deciding the job's exit code, so the
  exit code said nothing about the twelve steps that can.
- **Fix**: the download is a `watches[...]` entry like `step_watch_fbref_shots` — printed, pushed
  as `FBref: headless-blocked (watch, not gating)` in the notify card, never counted. Differential
  test `test_a_blocked_fbref_download_does_not_change_the_jobs_exit_code`.
- **Prevention rule**: **a job's exit code must be decided only by steps that CAN succeed** — a
  known-blocked source is a watch, not a gate, or the alert channel carries a permanent false
  alarm that trains the reader to ignore the real one.

### Symptom: "Telegram gets the same card 11 times in a row, every few minutes" (FIXED 2026-09-06)

- **What you'll see**: bursts of identical cards ~0.5 s apart in `data/notification_history.jsonl`
  (112 "Matchweek 3: +€4.85" on 2026-09-06, verified against the file), each burst seconds
  after a `pytest tests/` process starts; the job that owns the card (`matchweek-retrain`) has
  not run.
- **Why**: `weekly_retrain.auto_retrain` imports `notify_matchweek_summary` INSIDE the function
  body. `tests/test_weekly_retrain.py` stubbed `weekly_retrain._notify` and believed every side
  effect was covered; the in-function import resolves on `scripts.pipeline.notify`, the stub never
  intercepted it, and `notify()` had no test guard. Eleven tests drive `auto_retrain`, so every
  suite run posted eleven real cards.
- **Fix** (found by a parallel session, applied here): `notify._sending_suppressed()` —
  `PYTEST_CURRENT_TEST` (pytest sets it for every test; children inherit it) or
  `NOTIFY_DISABLED=1` → `notify()` returns before any channel, the critical fallback, the
  emergency log and the history row. `tests/conftest.py` sets `NOTIFY_DISABLED=1` and installs an
  autouse tripwire that fails a test if it reaches a transport. Verified: the three notify/retrain
  test files pass with the history file unchanged (200 rows before and after); the 112 test rows
  were purged.
- **Prevention rule**: **a stub of a module-level name does not cover an import inside a function
  body — grep the function for `from ... import` before trusting the stub.** And **any side effect
  that leaves the machine (Telegram, email, an order) needs a process-level guard in the sender,
  not per-test discipline** — one missed stub is a real send.

---

## Restart procedure (when needed)

```bash
# 1. Snapshot current state
launchctl list | grep "com.seriea-pipeline" | sort -k3
ps aux | grep -E "scheduler.py|live_monitor|telegram_bot|web/app.py" | grep -v grep

# 2. Stop everything
for plist in ~/Library/LaunchAgents/com.seriea-pipeline.*.plist; do
  launchctl unload "$plist"
done

# 3. Verify nothing left
ps aux | grep -E "scheduler.py|live_monitor|telegram_bot|web/app.py" | grep "seriea-pipeline" | grep -v grep

# 4. Reload
for plist in ~/Library/LaunchAgents/com.seriea-pipeline.*.plist; do
  launchctl load "$plist"
done

# 5. Wait + verify health
sleep 8
curl -s http://localhost:5001/api/data-freshness | python3 -m json.tool
launchctl list | grep "com.seriea-pipeline" | awk '$2 != 0 && $2 != "-" {print}'
# the live loop is its own job: a heartbeat under 180s old means it is alive
python3 -c "from scripts.data.live_monitor import read_live_loop_status as r; print(r())"
```

Healthy signal: `ok=True` with `severity` `ok` or `offseason_dormant`. The one failing verdict is `table_behind`: a played match is missing from the table being served (`leagues_health[*].missing > 0`, or `None` when the calendar could not be read: unknown fails closed). Exit codes other than `0` or `-15`/`-9` (running) on any job indicate a real failure to investigate.

