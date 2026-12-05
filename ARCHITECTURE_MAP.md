# ARCHITECTURE_MAP.md — Per-File Navigability Map
> **Purpose:** AI/human navigation map for the seriea-pipeline codebase. For any file: what it does, what it talks to, how good it is, and the one-line 'to change X, go here'.
> **Generated** 2026-06-01 from a 22-agent orchestrated audit. The import/liveness facts are mechanically derived (AST + launchd plist scan), not narrated — zero hallucination in the dependency graph.
> **Scope:** CODE only. For DATA files (parquet, models, cache) see **DATA_CATALOG.md** — it is authoritative and this doc defers to it.
> **Live performance numbers:** never quoted here — run `python3 scripts/diagnostics/print_model_status.py`. See MODEL_STATUS.md.

## At a glance
- **321 code files** audited (~173K LOC). DATA excluded (4.4 GB, see DATA_CATALOG.md).
- **Liveness:** 203 live (reachable from a launchd/cli entry point) · 35 one-shot scripts (kept by rule) · 31 tests · 51 flagged dead → **12 confirmed garbage** (see CLEANUP_PLAN.md).
- **Quality:** A=147 · B=144 · C=6 · D=5 · F=19.
- **Recount 2026-12-05:** 294 code entries and 19 test entries below; every section heading's file count is recomputed from its entries. The liveness and quality tallies above are from the June audit and were not recounted. Entries written in December carry their own liveness emoji and grade. Where an entry says `candidate for deletion`, nothing was deleted: it is a finding, not an action.

## Entry points — what actually runs the system
17 launchd jobs, vendored as templates in `config/launchd/` and installed by
`scripts/utils/install_launchd.py` (re-count with `ls config/launchd/*.plist | wc -l`, never trust this
number) + the Flask web app + cli.py. This is the entire command/subscription surface. Retired, with
the reason beside each name: `install_launchd.RETIRED_JOBS` (the EPL FBref scrape, the EPL Sofascore
table watcher, the Sofascore friendlies ingest, the Understat player refresh).

| Trigger (launchd plist) | Invokes | Module |
|---|---|---|
| morning / evening | `scheduler.py once` | `scripts/pipeline/scheduler.py` |
| pre-kickoff-monitor | `scheduler.py pre-kickoff-monitor` | `scripts/pipeline/scheduler.py` |
| odds-line-movement | `scheduler.py line-movement` | `scripts/pipeline/scheduler.py` |
| settlement | `scheduler.py settle` | `scripts/pipeline/scheduler.py` |
| weekly-monitor | `scheduler.py monitor` | `scripts/pipeline/scheduler.py` |
| daily-digest | `notify --digest` | `scripts/pipeline/notify.py` |
| health-monitor | `monitor --quiet` | `scripts/pipeline/monitor.py` |
| matchweek-retrain | `weekly_retrain` | `scripts/pipeline/weekly_retrain.py` |
| weekly-data-refresh | `refresh_weekly_data` | `scripts/pipeline/refresh_weekly_data.py` |
| telegram-bot | `telegram_bot` | `scripts/pipeline/telegram_bot.py` |
| web-dashboard | `app.py` | `web/app.py` |
| live-loop | `live_monitor.py --loop` | `scripts/data/live_monitor.py` (added 2026-09-06: arming + Odds API polls + ESPN fast tick, out of the web process) |
| odds-edge-scanner | `odds_edge_monitor --daemon` | `scripts/betting/odds_edge_monitor.py` (match-day only, 15-min interval, 12h cap) |
| fanta-tracker | `scripts.fantacalcio.tracker` | `scripts/fantacalcio/tracker.py` |
| transfer-refresh | `refresh_transfers` | `scripts/data/refresh_transfers.py` |
| state-backup | `state_backup` | `scripts/utils/state_backup.py` |

**External subscriptions/APIs:** Odds API (h2h/totals/spreads bulk + per-event markets), Groq (sentiment — default OFF, `RUN_SENTIMENT=1`, `$1/day` cap), Telegram Bot API. Key env vars: `RUN_SENTIMENT`, `GROQ_DAILY_BUDGET_USD`, Odds API key/tier.

---

## Per-file map by module
Legend — Liveness: 🟢 live · 🔧 one-shot · 🧪 test · ⚫ dead. Verdict: keep / **delete** / edit / merge / rename.

> ⚠️ **Known gap, closed 2026-12-05 (last paragraph): `scripts/data/` had no section** (~30 files, incl. every
> Sofascore/odds/backfill module). Noticed 2026-07-16. This is not cosmetic —
> it is plausibly *why* the 15 phantom modules stayed invisible: a launchd job
> invoking `scripts.data.X` had no map entry to contradict, so a file that did
> not exist looked no different from one that did. Treat "not in the map" as
> "unknown", never as "absent" — the map is authoritative only where it has
> coverage. Regenerating this section is worth a session of its own.
>
> It cost again on 2026-07-16. `scripts/data/scrape_fbref_missing.py` (weekly,
> step 2 of `refresh_weekly_data.py`) was the last phantom — and its *input*,
> `scripts/pipeline/_refresh_fbref_fixtures.py`, had been failing silently since
> April behind a `TypeError` that named the write and not Cloudflare. Neither had
> a map entry. The pattern is not "files go missing", it is **a whole directory
> nobody can see, so nothing in it can be missed.** (Both files, the five
> `parse_all_*` FBref parsers, `fallback_sofascore_to_fbref`,
> `rekey_legacy_hash_ids`, `build_match_id_mapping` and
> `refresh_understat_players` were deleted on 2026-12-05 with the weekly
> schedule that called them: every source they read refuses this machine.)
>
> **Coverage completed 2026-12-05.** The `scripts/data/` section below now has an entry for every tracked file of the directory, and so do the other sections: a script checks that every heading names a file that exists, that every tracked non-test `.py` file has a heading, and that no **Talks to** line names a path that does not exist. The rule stands for anything added later: absent from the map means *unknown*, so the entry goes in the commit that adds the file. `scraper/fotmob.py`, which the seeding had filed under `scripts/data/`, now sits in the `scraper/` section.

### `scripts/data/` — 24 files

#### 🟢 `scripts/data/backfill_historical_odds.py` — grade B · keep
- **Does:** Fills 12 closing-price and Asian-handicap `odds_*` columns of `data/parsed/matches.parquet` (Pinnacle and Bet365 closing 1X2, Bet365 closing over/under 2.5, Bet365 AH, AH line and closing line) from football-data.co.uk's free season CSV, for one league since a date. It unions the cached CSV (`scraper.odds.download_odds`, files under `data/external/odds/`) with a fresh download, joins on normalised (home, away, date) and only ever fills NaN cells, never overwrites. `--dry-run` reports without writing.
- **Talks to:** imports `config/settings.py` (`DEFAULT_LEAGUE`, `LEAGUES`), `config/team_names.py` (`normalize_team`), `scraper/odds.py` (`download_odds`); `requests`, `pandas`. imported_by: nobody by import. Run as a subprocess (`python -m scripts.data.backfill_historical_odds --league serie_a --since <date>`) by `scripts/pipeline/run_full_pipeline.py` (`run_pipeline`, step 2.5, Mondays only, 10-day window).
- **Liveness / State:** Live once a week inside the scheduler's full run. It reads football-data.co.uk (free CSV, no key) and needs no Odds API credits; the comment and the print at its call site in `run_full_pipeline.py` that say "Odds API" are wrong. State: rewrites `data/parsed/matches.parquet` in place when it fills anything.
- **To change which columns are backfilled:** edit `CLOSING_AH_MAP` here. The opening and consensus odds columns are mapped by `scripts/import_seriea_odds.py`, not by this file.
- **Quality signals:** no test covers it. It writes the ground-truth table with a plain `DataFrame.to_parquet` after a full read: not atomic, no `unique_tmp_path`, and not under the ESPN record's `refresh_lock`, so a concurrent `build_espn_record` write can be lost or read half-written. The fill-NaN-only rule is what makes repeat runs harmless. The docstring's line number for the call site in the full-run script is out of date.

#### 🔧 `scripts/data/backfill_transfer_windows.py` — grade B · keep
- **Does:** One-shot re-scrape of historical Serie A transfers with the summer/winter window tag (`window="both"`) for the literal season list `BACKTEST_SEASONS` (2017-18 to 2026-27), so the leak-free net-squad-delta filter can drop January moves. Per season it moves `transfers_<season>.parquet` aside to `.parquet.bak`, calls `scrape_transfers`, and restores the backup if the scrape raises or returns a thin result (assumed IP ban; the run stops with exit 1). Run: `python -m scripts.data.backfill_transfer_windows`.
- **Talks to:** imports `scraper/transfermarkt.py` (`TM_DIR`, `current_league_teams`, `scrape_transfers`). imported_by: nothing. No plist, no string reference.
- **Liveness / State:** hand-run tool. A repo-wide grep (excluding `.venv` and `data/`) finds it only in the `pyproject.toml` mypy override list and in DATA_CATALOG.md, which records the run of 2026-07-14. Source is Transfermarkt, which still answers from this machine. Every `transfers_*.parquet` on disk is dated 2026-12-04. Its only state is the temporary `.bak` copy while a season is being re-scraped.
- **Quality signals:** no tests. The move-aside and restore guard protects a good historical file from a failed or banned scrape, but a crash between the rename and the scrape leaves the original under the `.bak` name. `scrape_transfers` now defaults to `window="both"`, so new seasons are tagged without this script; it only matters for a file written before the tag existed. The repo's one-shot rule would delete it, but DATA_CATALOG.md still cites it as how the window tags were made.

#### 🟢 `scripts/data/betfair_feed.py` — grade C · keep
- **Does:** Betfair Exchange (Italy) data layer. It logs in (a stored session token, else a cert login or the interactive login with the password read from the macOS Keychain), then `fetch_match_odds` snapshots the best back and lay price of every Serie A `MATCH_ODDS` market and merges them by market id into `data/betting/betfair_odds.json` (first 20 and last 20 snapshots kept). `probe` is a one-call auth and contract check. No betting; every failure is a clean skip that returns 0.
- **Talks to:** imports `config/settings.py` (`atomic_write_json`); `requests`. imported_by: `scripts/pipeline/run_full_pipeline.py` (`run_pre_kickoff`, step 5b, together with `scripts/betting/betfair_to_comparison.py`); CLI `python -m scripts.data.betfair_feed --probe | --fetch`.
- **Liveness / State:** Reached on every T-30 run, but a no-op without credentials: it reads `config/api_keys.json` (a `betfair` block with `app_key`, `session_token`, optional `username`), which is not on disk now, so `_load_creds` returns None and the fetch returns 0. The snapshot file on disk holds exchange prices from 2026-08-27 to 2026-09-04 and nothing since. State: `data/betting/betfair_odds.json`; a fresh login also rewrites the session token in `config/api_keys.json`.
- **To change the competition, the market types or the snapshot retention:** edit `SERIE_A_COMPETITION_ID` and `fetch_match_odds` here.
- **Quality signals:** `tests/test_pre_kickoff_contracts.py` only stubs `fetch_match_odds` to 0. Pitfalls: the caller treats "returned 0 markets" as "unreachable" and sends an urgent "turn the VPN on" Telegram card once a day (`_nag_vpn_for_betfair` in `run_full_pipeline.py`), which also fires when there are simply no credentials; nothing but `betfair_to_comparison` reads `betfair_odds.json`, so the "CLV close" role in the docstring is not wired anywhere; the write goes through `OUT_PATH.with_suffix(".tmp")` and a rename, a fixed temp name instead of `unique_tmp_path`; the docstring's status line ("never run against the live API") is out of date, the file shows it ran in 2026-08 and 2026-09.

#### 🟢 `scripts/data/build_espn_record.py` — grade A · keep
- **Does:** Builds every match table the pipeline reads from the raw ESPN archive. `build(full=False)` parses only summaries newer than the index row they produced (`source_mtime`), merges the rows per table (`TABLES`: players, team stats, incidents, shots, lineups), stamps the round from the calendar, fills `xg` on the shots with the shot model (`apply_xg`) and rolls it up per side, half and player, then writes the season calendars (`data/external/sofascore/fixtures_{season}.json`), the Sofascore-path tables (`player_match_stats`, `match_team_stats`, `match_incidents`, `all_shots_with_xg`, `shotmap_stats`, all `source="espn"`), `data/external/espn/{lineups,matches,players}.parquet`, `data/parsed/{european_matches,coppa_italia_matches,club_calendars}.json` (`write_cup_matches`: UEFA and Coppa Italia / Supercoppa matches from every club's all-competition calendar, played and still to play, rewritten only on change, and which club-season has one on file; `club_matches(season)` is the same calendars as each club's matches, league included, for the fantacalcio rest flag) and `data/parsed/match_id_mapping.parquet`. `update_matches` fills NaN cells of `data/parsed/matches.parquet` and appends a row for a finished match football-data.co.uk has not published (refusing an unknown club spelling); `match_results` writes the `result` column on every write. `refresh()` is the daily ingest: fetch scoreboards, summaries, club schedules and new athlete profiles, then build; a refused ESPN stops the fetch (`fetch_error`), never the build.
- **Talks to:** imports `config.settings` (`DATA_DIR`, `atomic_write_json`, `atomic_write_parquet`, `season_file_suffix`, `get_current_season`), `config.team_names` (`TEAM_NAME_MAP`, `normalize_team`), `scraper/espn_archive.py` (`ARCHIVE_DIR`, `read_gz`, `summary_path`, `athlete_path`, and `EspnClient` / `archive_*` inside `refresh`), `scripts/data/espn_record.py` (the pure parsers, as `er`), and lazily `scripts/models/shot_xg.py` (`assign`), `scraper/fotmob.py` (`shotmap_stats_rows`) and `scraper/historical.py` (`TEAM_VENUES`). imported_by: `scripts/data/matchday_updater.py` (`refresh`, in `run_matchday_update` for Serie A), `scripts/pipeline/refresh_weekly_data.py` (`step_espn_record`), `scripts/fantacalcio/xi_advisor.py` (`club_matches`). invoked by: `python -m scripts.data.build_espn_record [--refresh | --full]`, and a subprocess from `web/app.py` (`POST /api/match-record/refresh`).
- **Liveness / State:** Live: the settlement job (`scheduler.py settle` > `run_post_matchday_ingest` > `run_matchday_update`), the morning and evening pipeline runs (`run_full_pipeline` calls `run_matchday_update`) and `weekly-data-refresh` all call `refresh`. `refresh_lock` (flock on `data/external/espn/.refresh.lock`) lets one refresh run at a time across processes; a hand-run `build` takes it too. Every write goes through `atomic_write_parquet` / `atomic_write_json`, which use a per-process temp file (`unique_tmp_path`). The index `data/external/espn/matches.parquet` is the incremental watermark.
- **To change:** which `matches.parquet` columns ESPN fills, edit `_BOX_TO_MATCHES` and `_espn_cells`; which table a parsed row lands in or how its id is typed, edit `TABLES` (the shots table types `match_id` as a string, the others as an int). How one summary becomes rows is `scripts/data/espn_record.py`; which ESPN endpoints are fetched is `scraper/espn_archive.py`.
- **Quality signals:** covered by `tests/test_build_espn_record.py`, `tests/test_espn_refresh.py`, `tests/test_concurrent_writers.py`, `tests/test_matches_result_column.py`, `tests/test_matchday_updater.py`, `tests/test_weekly_refresh.py`. Incremental by content (mtime watermark), a summary that cannot be read keeps its earlier rows, `write_match_id_mapping` rewrites only when the result differs. The docstring is current.

#### 🟢 `scripts/data/build_player_metadata.py` — grade A · keep
- **Does:** Rebuilds `data/features/player_metadata.json` — per-player bio (date of birth, height, nationality, market value, position) for both leagues — by walking the Sofascore match JSONs already on disk. No network access. Exists because that file previously had **no writer at all**: a one-shot artifact dated 2026-02-17 that `web/app.py` read and nothing maintained, leaving 1,432 wrong ages, 408 stale market values, and 41 current Serie A players with a blank bio.
- **Talks to:** imported_by: `scripts/data/matchday_updater.run_matchday_update` (Step 6d, gated on `matches_fetched`); imports: pandas, `storage.paths.DATA_DIR`. Reads `data/external/sofascore/matches{,_premier_league}/*/*.json` + the two `player_match_stats*.parquet` (match dates only); writes `data/features/player_metadata.json` atomically.
- **Consumed by:** `web/app.py:api_player_detail` and `api_players` → the bio block on `/player/<team>/<name>`.
- **To change what bio a player page shows, the file is this one.** To change how age is *rendered*, it is `web/app.py:_player_age`.
- **Quality signals:** content-owned key (`sofascore_player_id`, not position/order), atomic tmp+replace write, refuses to overwrite on an empty extraction, deterministic date-ordered walk, 8 tests in `tests/test_player_metadata_build.py` — all exercising state transitions (a correction landing, a thin JSON not erasing, idempotence) and each verified to fail against a mutated implementation.
- ⚠️ **`market_value` is display-only — never a training feature.** Sofascore's `proposedMarketValueRaw` is the valuation served when the JSON was last fetched, not as of that kickoff, so a backfilled 2019 match carries today's number. `market_value_as_of` stamps the source match date.
- ⚠️ **`age` in the file is a convenience copy.** Storing a computed age is what made the old file rot; derive from `date_of_birth`.

#### 🔧 `scripts/data/build_team_rates.py` — grade C · keep
- **Does:** Computes per-club, per-venue scoring rate, clean-sheet rate, expected goals scored and conceded from `data/parsed/matches.parquet` and writes `data/cache/team_rates.json` (`build_team_rates`, `main`). `--rebuild` regenerates; without it the script does nothing when the file already exists. Rows are limited to `ACTIVE_LEAGUES` and to the literal `LOOKBACK_SEASONS` (2023-2024 to 2025-2026), a club needs `MIN_MATCHES` at a venue to get a rate.
- **Talks to:** imports `config.leagues` (`ACTIVE_LEAGUES`), `config.settings` (`DATA_DIR`, `atomic_write_json`), `scripts/utils/match_timing.py` (`now_utc`), pandas. imported_by: none. The only consumer of its output is `scripts/models/btts_corners_model.py` (`_load_team_rates`, reads the file by path, no import).
- **Liveness / State:** Hand-run; nothing scheduled runs it (no plist, no importer, no string reference, not a step of `refresh_weekly_data`). The output file is not on disk on this machine, so `btts_corners_model` (called by step 22 of `run_full_pipeline`) falls back to its own hardcoded per-club dicts. Writes one JSON atomically; no other state.
- **To change:** the seasons the rates average over, edit `LOOKBACK_SEASONS`.
- **Quality signals:** no tests. `LOOKBACK_SEASONS` is a hand-kept season literal that stops before the current season (the trap CLAUDE.md describes for season literals), and the docstring is out of date: it says the cache covers both leagues and feeds `cards_model` (only `btts_corners_model` reads it, and the Premier League is gone).

#### 🟢 `scripts/data/espn_record.py` — grade A · keep
- **Does:** Pure parsers from one ESPN match summary (and scoreboard event) to rows in the vocabularies the pipeline already reads: `match_from_event` / `EspnMatch` (calendar entry, with `is_league_match` dropping a play-off filed under the league slug), `fixture_payload`, `team_stat_rows` (ALL from the boxscore, 1ST / 2ND counted from minute-stamped commentary plays), `shot_rows` (Opta coordinates converted by `shot_xy`, zone, body part, situation, outcome; `xg` is filled later), `squad_rows` and `roster_entries` (one row per athlete, who started, minutes from substitutions), `incident_rows`, `match_facts`. `parse_summary` returns all of them for one match. No disk, no network; every row carries `source="espn"` (`SOURCE`), `match_id` is ESPN's event id and `player_id` ESPN's athlete id.
- **Talks to:** imports `config.team_names` (`normalize_team`) and `scripts/data/live_espn.py` (`boxscore_by_side`, `parse_key_events`, `referee_from_summary` and small helpers, as `le`). imported_by: `scripts/data/build_espn_record.py`, `scripts/data/matchday_updater.py` (`boxscore`), `scripts/pipeline/health_check.py` (`SOURCE`).
- **Liveness / State:** Live through `build_espn_record` (settlement, morning/evening, weekly-data-refresh) and `health_check` (monitor job). Stateless.
- **To change:** how a shot, team stat, line-up or incident row is derived from a summary, edit this file (`shot_rows`, `team_stat_rows`, `squad_rows`, `incident_rows`); which rows are stored where is `scripts/data/build_espn_record.py`.
- **Quality signals:** `tests/test_espn_record.py`, `tests/test_build_espn_record.py`, `tests/test_player_floors.py`. Parsers carry measured fixes in their comments (duplicate athletes, sides over eleven starters, commentary-only seasons below `MIN_TYPED_PLAYS`); the module is the single place the ESPN vocabulary is turned into the Sofascore-era column names.

#### 🟢 `scripts/data/fd_fixture_odds.py` — grade A · keep
- **Does:** The keyless odds source. It reads football-data.co.uk's `fixtures.csv` (the coming round of every league, refreshed Tuesday and Friday) and returns the league's unplayed matches in the Odds API's event shape (`{"h2h": [...], "totals": [...]}`), so `odds_fetcher.process_all_markets` and `save_odds` take it unchanged. 1X2 comes from the named bookmaker columns, totals only from the over/under 2.5 line, and the site's "Avg" column is one `Market average (football-data)` entry that can never be a selection. Kickoffs are read as UK time. `fixture_odds_snapshot` returns `(events, priced_at)` where `priced_at` is the file's `Last-Modified`, never the download time; `source_state` says when the site was last asked.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `LEAGUES`, `atomic_write_json`), `config/team_names.py` (`normalize_team`); `requests`, `pandas`. imported_by: `scripts/data/odds_fetcher.py` (`keyless_fixture_odds`), `scripts/pipeline/monitor.py` (reads `SOURCE` to recognise a keyless run), `scripts/utils/data_validator.py` (`source_state`, to age a keyless odds file by the asking and not by the clock).
- **Liveness / State:** Live: it is the only odds source while there is no Odds API key (the paid plan was cancelled 2026-09-30). `python -m scripts.data.fd_fixture_odds` prints what the file holds for a league. State: `data/cache/odds/fd_fixtures.json` (the raw CSV text plus `fetched_at` and `last_modified`), re-asked after `CACHE_TTL` (3h); a copy older than `CACHE_MAX_AGE` (4 days) is not served when the site is unreachable.
- **To change which bookmakers are read:** edit `BOOKMAKERS` here. Whether a price can be taken for real money is decided in `betting_unified.price_is_takeable`, not here.
- **Quality signals:** `tests/test_keyless_odds.py`, `tests/test_odds_plan.py`, `tests/test_data_validator.py`. Atomic cache write; a match that has kicked off is never returned; a price of 1.0 or less is dropped. The source has no over/under 1.5 line.

#### 🟢 `scripts/data/fetch_upcoming_matches.py` — grade B · keep
- **Does:** Fetches the upcoming fixture list from The Odds API `/sports/<key>/events` (a 0-credit listing) for every active league and writes `data/upcoming/matches.json` (`home_team`, `away_team`, `date`, `time`, `commence_time`, `league`, `event_id`, `source: odds_api`). `get_upcoming_matches(leagues, with_status)` returns the list (and whether any league call succeeded); `save_upcoming_matches` writes the file; `main` refuses to overwrite a good schedule when every league failed and exits 1. The API key is redacted from logged errors.
- **Talks to:** imports `config/leagues.py` (`ACTIVE_LEAGUES`), `config/settings.py` (`DATA_DIR`, `atomic_write_json`), `scripts/data/odds_fetcher.py` (`API_BASE_URL`, `API_KEY`, `_resolve_sport_key`, `check_rate_limit`, `track_api_call`, `normalize_team`); `requests`. imported_by: `scripts/pipeline/scheduler.py` (`run_pipeline`, which refreshes the schedule when `matches.json` is over 24 h old or missing). Readers of the file: `scripts/pipeline/notify.py` (the digest's fallback schedule) and that same scheduler check.
- **Liveness / State:** live path: launchd `morning` / `evening` (`scheduler.py once`) > `run_pipeline` > `get_upcoming_matches` / `save_upcoming_matches`. On this machine no Odds API key is set (`get_odds_api_key()` returns empty, lean profile), so the request is expected to fail and `data/upcoming/matches.json` does not exist; the readers fall back to the prediction and odds files. Not exercised over the network in this check. Keeps no state except the output file.
- **Quality signals:** `tests/test_fetch_upcoming_matches.py` maps a real saved `/events` specimen (`tests/fixtures/odds_api/event_envelope.json`). The all-leagues-failed guard in `main` was added after a dead key once overwrote the schedule with an empty one. Debt: `_fetch_league_events` has no no-key or lean-profile guard, so a keyless run still sends a request every pipeline run; `save_upcoming_matches` writes through a fixed `.json.tmp` name, which is not `unique_tmp_path`.

#### 🟢 `scripts/data/live_espn.py` — grade A · keep
- **Does:** THE live source: match events, team stats, per-player counts, score and clock from ESPN's unauthenticated `site.api.espn.com` (scoreboard per league, cached 60s, then `summary?event=`). `fetch_live_data_for_match` is one fixture; `fetch_live_data_for_matches` is the monitor's slow cycle (a match ESPN did not answer for is omitted, `LAST_ERRORS` says why). A refusal pauses every ESPN call for 60s. Also the post-match reads the record and the graders use (referee, half-time score, incidents).
- **Talks to:** imports `config.team_names.normalize_team`, `curl_cffi`. imported_by: `scripts/data/live_monitor.py` (`poll_once`, `refresh_live_fast`, `backfill_completed_players`), `scripts/data/espn_record.py`, `scripts/data/results_fetcher.py`, `scripts/data/matchday_updater.py`, `scripts/data/match_record_chain.py`, `scripts/betting/picks.py`, `scraper/sofascore_events.py`.
- **History:** built 2026-09-05 as the fallback when every Sofascore endpoint answered `403 challenge` mid-match. Sole source since 2026-12-05: `scripts/data/live_sofascore.py` asked Sofascore with ESPN's match id (every id on file is ESPN's since the rebuild) and is deleted.
- **To change which stats the /live card can show, the file is this one (`_STAT_KEYS`).**
- **Quality signals:** parsers tested against saved real specimens in `tests/fixtures/espn/` (13 tests, `tests/test_live_espn.py`); network isolated behind `_get_json` / `_scoreboard`.
- ⚠️ **Own-goal side and red-card slugs are unverified** (no specimen yet) — see the module docstring.

#### 🟢 `scripts/data/live_monitor.py` — grade B · keep
- **Does:** The live-match monitor and its loop process. `poll_once` builds today's `data/live/<YYYY-MM-DD>.json` (per match: snapshots, status, `live_events`, `live_stats`, `live_player_stats`, `reconciliation`, plus a `bet_tracking` list for pending journal bets): scores come from the Odds API `/scores` on the full profile and from ESPN's free scoreboard on the lean profile, football-data.org is the backup score source, in-play prices come from the Odds API `/odds` (full profile only), and ESPN events, team stats and player stats are merged in for every match on the pitch. It sends goal, red-card and full-time pings through `notify` (gated by `live_pings_allowed` and the `live_goal_pings` mode), feeds the in-play paper engine (`inplay.on_snapshot`, `inplay.settle_for_matchday`) and calls `reconcile_all_matches`. `refresh_live_fast` is the free ESPN tick between two polls. `run_live_loop` is the process: it arms itself while a fixture is inside T-5 to T+150 min (`live_window_open`), polls on the interval saved in `pipeline_state.json`, and writes a heartbeat to `data/monitoring/live_loop_status.json`. CLI flags: `--loop`, `--once`, `--watch`, `--status`, `--history YYYY-MM-DD`.
- **Talks to:** imports `config/api_keys.py` (`get_odds_api_key`), `config/leagues.py` (`ACTIVE_LEAGUES`, `infer_league`), `config/settings.py` (`DATA_DIR`, `atomic_write_json`), `config/team_names.py` (`normalize_team`), `scraper/footballdata_lineups.py` (`_normalize_fd_team`), `scripts/data/odds_fetcher.py` (`MARKETS`, `REGIONS`, `is_lean`, `_track_response`, credit costs), `scripts/data/live_espn.py` (scores, live data, `LAST_ERRORS`), `scripts/data/live_reconciliation.py` (`reconcile_all_matches`), `scripts/betting/inplay.py`, `scripts/betting/bet_journal.py` (`get_pending_bets`), `scripts/betting/live_bet_context.py`, `scripts/pipeline/notify.py` (`notify`, `notify_goal`, `notify_full_time`, `PRIORITY_URGENT`), `scripts/pipeline/pipeline_state.py` (`load_state`, `save_state`), `scripts/pipeline/scheduler.py` (`get_kickoff_times`), `scripts/utils/match_timing.py` (`_sofascore_fixture_files`); `requests`. imported_by: `scripts/betting/inplay.py` (`_closing_line_from_snapshots`), `scripts/pipeline/health_check.py` (`check_live_loop`: `read_live_loop_status`, `live_window_open`, `LIVE_LOOP_STALE_SEC`), `scripts/pipeline/run_full_pipeline.py` (`--live-monitor` / `--live-once` / status: `watch_loop`, `poll_once`, `show_status`), `web/app.py` (`request_live_loop`, interval and ping-mode helpers, `read_live_loop_status`). Invoked by launchd job `com.seriea-pipeline.live-loop` as `python -m scripts.data.live_monitor --loop`.
- **Liveness / State:** live: its own launchd job (`config/launchd/com.seriea-pipeline.live-loop.plist`, KeepAlive, RunAtLoad), so it runs the code it started with and needs `launchctl kickstart -k` after an edit. State: `data/live/<day>.json` and `data/monitoring/live_loop_status.json` (both `atomic_write_json`), and the `pipeline_state.json` keys `live_poll_interval`, `live_fast_interval`, `live_loop_request` (the web app's start/stop lever) and `live_goal_pings`. The fast tick runs on the loop's own thread, so it never races `poll_once` on the matchday file.
- **Dead or dormant here:** this machine has no Odds API key and runs the lean profile (`is_lean()` true), so `fetch_live_scores`, `fetch_live_odds` and the odds parsing in `poll_once` are not exercised, there are no in-play prices and the paper engine says so (`inplay_note`). The football-data backup needs `FOOTBALLDATA_KEY`. `_load_pre_match_odds` still reads an `odds_full_premier_league.json` that nothing writes any more. `_leagues_with_active_matches` and `live_window_open` read `data/external/sofascore/fixtures_<season>.json`: the old path, but the file is now written by `scripts/data/build_espn_record.py` from ESPN, so it is live.
- **To change:** the arming window is `live_window_open` plus the `LIVE_ARM_*` constants; who gets a ping is `live_pings_allowed` and `GOAL_PING_MODES`; which stats the /live card can show is `_STAT_KEYS` in `scripts/data/live_espn.py`.
- **Quality signals:** tests `tests/test_live_loop.py` (the arm / poll / stop machine at a frozen clock via `live_loop_step`), `tests/test_live_fast_tick.py`, `tests/test_live_ping_gate.py`, `tests/test_live_poll_interval.py`, `tests/test_live_pre_match_odds.py`, `tests/test_live_bet_context.py`, `tests/test_live_monitor_season_derivation.py`, `tests/test_odds_plan.py`, `tests/test_live_espn.py`, `tests/test_real_tree_guard.py`. Debt: `poll_once` is a very long function, and the module docstring is out of date (wrong script path, no `--loop`, and it promises `data/live/bet_tracker.json`, which no code writes).

#### 🟢 `scripts/data/live_reconciliation.py` — grade A · keep
- **Does:** Cross-checks a live match's board score (the last snapshot that carries a score, tagged with its `score_source`) against the score implied by the goals in the match's `live_events` (an own goal credits the other side), and flags a `status_mismatch` when events pass 45' while the status is still first half or half time. `reconcile_match` builds one block; `reconcile_all_matches(matchday)` writes it into each match under `reconciliation` and returns the number of discrepancy items. The block names the providers that really delivered the two numbers (ESPN against its own event list is `independent: false` and never called "consensus"). `timing_mismatch` is deliberately not implemented (the module records why).
- **Talks to:** no project imports (stdlib only). imported_by: `scripts/data/live_monitor.py` (`poll_once`, inside a try block, non-blocking).
- **Liveness / State:** live: called on every poll of the live loop (launchd `live-loop` > `scripts/data/live_monitor.py`). Keeps no state of its own; the block is stored in `data/live/<day>.json`.
- **Quality signals:** `tests/test_live_reconciliation.py` (the rules recovered from the lost original are pinned there as plain cases, because the replay data went with the 2026-12 rebuild), also named in `tests/test_odds_plan.py` and `tests/test_live_espn.py`. Pure functions with injected-free inputs, easy to test. Nothing outside `live_monitor` reads the `reconciliation` block (searched `scripts/`, `web/`, `scraper/`); the monitor only logs the count. The labels for `sofascore` and `odds_api` stay only for old snapshots that carry no source tag.

#### 🟢 `scripts/data/match_record_chain.py` — grade A · keep
- **Does:** Finished-match record chain: for every finished fixture of the season (calendar status, or kicked off >3h ago) asks each stat parquet whether it holds Sofascore-backed rows and fills each missing component from FotMob, then ESPN, stamped `source`; rebuilds `all_shots_with_xg` from the cached Sofascore json first when that is what is missing. Writes `data/monitoring/ingest_chain_status.json`.
- **Talks to:** imports `scraper.fotmob` (fetch + parsers), `scripts.data.live_espn` (post-match summary → rows), `scripts.data.matchday_updater` (`_sofascore_parquet`, `_load_fixtures`), `scripts.data.write_shot_level_xg` (`cache_dir`, `rebuild_from_cache`). imported_by: `matchday_updater.run_matchday_update` (after `heal_from_espn`, but only in the pass for a league other than `ESPN_RECORD_LEAGUE`: Serie A takes the ESPN branch and `continue`s before it, so no scheduled run reaches this module today) and its `--chain` flag; `python3 -m scripts.data.match_record_chain`.
- **To change the source order or add a source, the file is this one (`SOURCE_ORDER`, `SOURCES`).** To change what counts as coverage, `sofascore_backed_ids`. Replacement of stand-ins by Sofascore lives in `matchday_updater._save_merged` and `write_shot_level_xg.rebuild_from_cache`.
- **Quality signals:** 11 tests on tmp parquets + fake sources (`tests/test_match_record_chain.py`): missing detection incl. the cached shot map, chain walk, partial fill, idempotent rewrite, stand-in replacement, detector ignores stand-ins, cooldown, rebuild preservation, ESPN rows on a saved specimen.

#### 🟢 `scripts/data/matchday_updater.py` — grade C · keep
- **Does:** The post-matchday ingest orchestrator, `run_matchday_update`, which returns a summary dict. For Serie A, the only active league, it takes one branch: refresh the season's football-data.co.uk file (`scraper.odds.refresh_season_file`), then `scripts.data.build_espn_record.refresh` (the ESPN match record). After the league loop it runs the downstream steps: 6a `generate_current_standings`, 6b `features.build.build_features` only when the run ingested something (`_should_rebuild_features`), 6c `results_fetcher.fetch_and_settle` only when called with `settle_bets=True` (no scheduled caller does), 6d `build_player_metadata.main` when the file is over 3 days old or matches were fetched. CLI flags: `--season`, `--dry-run`, `--features`, `--full`, `--settle`, `--league`, plus the hand-run repair modes `--backfill`, `--backfill-referees`, `--heal-espn`, `--chain`.
- **Dead on this machine:** the rest of the file is the Sofascore-era ingest, reachable only for a league other than `ESPN_RECORD_LEAGUE` ("serie_a"), and `ACTIVE_LEAGUES` is `["serie_a"]`: `detect_new_matches` and `_refresh_fixtures_cache`, `fetch_match_details`, `merge_to_sofascore_parquets`, `fetch_and_merge_incidents`, `update_matches_parquet`, the results.json fallback `_fallback_ingest_from_results`, and the per-league pass that runs `backfill_referees`, `heal_from_espn` and `match_record_chain.heal_missing`. The Sofascore client library `sofascore_wrapper` is not installed in `.venv` (import fails), and Sofascore refuses this machine anyway. The four repair flags run those Sofascore-shaped writers over `data/parsed/matches.parquet`, whose rows are now ESPN's; CLAUDE.md says not to run a Sofascore-era writer over them. Still used by other modules: `_load_fixtures` and `_sofascore_parquet` (imported by `scripts/data/match_record_chain.py`), and `_fixtures_cache_path`, which names the fixtures file that `build_espn_record` now writes. The module docstring and the `--league` help ("serie_a,premier_league") are out of date.
- **Talks to:** top-level imports `config/leagues.py` (`get_league_config`), `config/settings.py` (`DATA_DIR`, `atomic_write_json`, `atomic_write_parquet`, `get_current_season`), `config/team_names.py` (`normalize_team`), `scraper/sofascore_client.py` (cooldown helpers), `scripts/data/scrape_sofascore.py` (`scrape_match_stats`, `extract_*`, `LEAGUE_SEASON_MAPS`). Lazy imports: `scraper/odds.py` (`refresh_season_file`), `scripts/data/build_espn_record.py` (`refresh`), `scripts/prediction/standings_generator.py`, `features/build.py` (`build_features`), `scripts/data/results_fetcher.py` (`fetch_and_settle`), `scripts/data/build_player_metadata.py` (`main`), `scripts/data/live_espn.py` (`match_referee`, `post_match_summary`, `half_time_from_summary`), `scripts/data/espn_record.py` (`boxscore`), `scripts/data/match_record_chain.py` (`heal_missing`), `scraper/sofascore_events.py`. imported_by: `scripts/pipeline/scheduler.py` (`run_post_matchday_ingest`), `scripts/pipeline/run_full_pipeline.py` (incremental path), `web/app.py` (two settle threads), `scripts/data/match_record_chain.py`.
- **Liveness / State:** live: launchd `settlement` (`scheduler.py settle`, every 300 s, on match days or while bets are pending) > `run_settle` > `run_post_matchday_ingest` > `run_matchday_update(rebuild_features=True, regenerate_standings=True)`; also the incremental pipeline path and the web settle threads. It keeps no lock of its own: concurrent runs rely on the refresh lock inside `build_espn_record.refresh`. Writes (live path): the ESPN record tables through `build_espn_record`, standings, the features parquet and `data/features/player_metadata.json`.
- **To change:** what a post-match run does for Serie A is the `ESPN_RECORD_LEAGUE` branch and steps 6a to 6d of `run_matchday_update`; how the ESPN record is fetched and parsed is `scripts/data/build_espn_record.py`, not this file.
- **Quality signals:** tests `tests/test_matchday_updater.py`, `tests/test_matchday_updater_league_isolation.py`, `tests/test_matchday_rebuild_gate.py`, `tests/test_match_record_chain.py`, `tests/test_matches_result_column.py` (several cover the Sofascore-era paths). `backfill_referees` writes `matches.parquet` with a plain `to_parquet` (not atomic, no refresh lock) while the other writers use `atomic_write_parquet`.

#### 🟢 `scripts/data/odds_fetcher.py` — grade B · keep
- **Does:** The one client of The Odds API (`api.the-odds-api.com/v4`) and the writer of the odds files the betting engine, dashboard and picks read. It fetches bulk h2h / totals / spreads, per-event extras (btts, double chance, alternate totals), the pick-engine markets and anytime-scorer props, normalises them (`process_all_markets`, `process_extra_markets`) and writes `data/upcoming/odds*.json`, `odds_full.json` (every match row carries `source` and `priced_at`, the time the SOURCE sampled the price), `odds_bookmakers.json`, `odds_extra_markets.json`, `pick_markets_raw.json` and `data/fantacalcio/scorer_odds_raw.json`; it also tracks credits in `data/api_usage.json` (`track_api_call`, `check_quota_budget`, `check_budget_pacing`, `get_usage_summary`) and keeps a market cache under `data/cache/`. Other functions: `sync_matches_from_odds` (rewrites `data/upcoming/manual_matches.json`), `discover_kickoffs_via_events` and `list_upcoming_events` (the free `/events` listing), a small CLI (`--usage`, `--clear-cache`, `--sports`, `--markets`, `--no-cache`).
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `atomic_write_json`, the plan constants), `config/api_keys.py` (`get_odds_api_key`), `config/leagues.py` (`ACTIVE_LEAGUES`), `config/team_names.py`, `features/venue.py` (`ground_label`), `scripts/utils/match_timing.py` (clock helpers, `filter_prematch_only`, `_load_sofascore_fixtures`), `scripts/data/fd_fixture_odds.py`, `scripts/data/odds_tracker.py` (`save_snapshot` after each capture), `scripts/betting/betting_unified.py` (`_league_betting_enabled`, inside `buys_prices_for`); `requests`. imported_by: `scripts/pipeline/run_full_pipeline.py` (`fetch_commit_odds`, `fetch_and_save_odds`, `fetch_pick_markets`, `sync_matches_from_odds`), `scripts/pipeline/scheduler.py` (`fetch_tagged_snapshot`, `fetch_pick_markets`, `discover_kickoffs_via_events`, `check_budget_pacing`), `scripts/pipeline/monitor.py`, `scripts/data/live_monitor.py`, `scripts/data/fetch_upcoming_matches.py`, `scripts/betting/clv_capture.py`, `scripts/betting/odds_edge_monitor.py`, `scripts/betting/player_prop_odds.py`, `scripts/fantacalcio/lineup_check.py`, `scripts/prediction/ensemble_prediction_engine.py`, `scripts/prediction/predict_league.py`, `web/app.py` (usage and cost reads, a manual extra-markets refresh).
- **Liveness / State:** Live: the scheduler tick, the full run and the T-30 run import it; it is not a launchd job of its own. The plan size is one setting (`ODDS_API_MONTHLY_CREDITS` in `config/settings.py`, free plan by default) and the lean or full stage profile derives from it. The paid plan was cancelled 2026-09-30; with no `ODDS_API_KEY` every paid path returns empty and `fetch_and_save_odds` / `fetch_commit_odds` price the slate from the free football-data.co.uk fixtures file instead (`keyless_fixture_odds`, only when that file is newer than the odds on disk; saved under its own `source` and its own old `priced_at`; paper prices only, see `betting_unified.price_is_takeable`). On the lean profile only three request shapes exist: one dashboard bulk call per local day (`fetch_and_save_odds`, morning run), the T-30 capture (`fetch_commit_odds` -> `capture_slot`: bulk call plus `alternate_totals` for the kickoff slot) and the closing capture (`fetch_tagged_snapshot(critical=True)`). The full-profile paths (`fetch_snapshot`, `fetch_extra_markets_per_event`, `fetch_pick_markets`, `fetch_anytime_scorer_odds`) are switched off by `lean_blocks` and need a paid key anyway. State: `data/api_usage.json`, `data/cache/odds_lean_state.json` (+ `.lock`, flock), the market cache, `data/odds_snapshots/pick_markets_<ts>.json.gz`, `last_odds_fetch` / `last_odds_source` in `data/pipeline_state.json`.
- **To change the plan size or the budget stops:** edit `config/settings.py` (`tests/test_odds_plan.py` fails on a plan literal anywhere else). To change what a capture buys or when, edit `capture_slot`, `fetch_commit_odds` or `_lean_dashboard_odds` here. To change how the free file is read, edit `scripts/data/fd_fixture_odds.py`.
- **Quality signals:** `tests/test_keyless_odds.py`, `tests/test_odds_plan.py`, `tests/test_live_pre_match_odds.py`, `tests/test_money_path_clock.py`, `tests/test_pre_kickoff_contracts.py`, `tests/test_market_promotion.py`, `tests/test_picks.py`, `tests/test_fanta_tracker.py`, `tests/test_atomic_json_writes.py`, `tests/test_secret_redaction.py`, `tests/test_pipeline.py`. Every write goes through `atomic_write_json`, and credits are counted from the API's own `x-requests-*` headers. Debt: 3,000+ lines in one module with a full and a lean profile side by side; `ODDS_API_LEAGUE_KEYS` and the `_<league>` file suffix still carry the removed Premier League and other leagues (only `serie_a` is in `ACTIVE_LEAGUES`); `logging.basicConfig` and `load_dotenv` run at import; the module docstring describes the plan and the multi-market fetch as the default, the lean profile does far less.

#### 🟢 `scripts/data/odds_tracker.py` — grade B · keep
- **Does:** Timestamped odds snapshots and line-movement analysis. `save_snapshot` copies the current `odds_full.json` 1X2 prices, `odds_bookmakers.json` and `odds_extra_markets.json` into `data/odds_snapshots/` as `odds_<ts>.json`, `bookmakers_<ts>.json` and `extra_<ts>.json` (local-naive timestamps, on purpose). `analyze_movements` compares current prices with the oldest snapshot holding each match inside a 48h window and writes `data/upcoming/odds_movement.json` (line move above 0.10, steam move above 0.15 in decimal odds); `run_single_snapshot` does both.
- **Talks to:** imports `config/settings.py` (`atomic_write_json`), `scripts/utils/match_timing.py` (`now_local`). imported_by: `scripts/data/odds_fetcher.py` (`save_snapshot` after every capture), `scripts/betting/betting_unified.py` (`save_snapshot` at the T-30 CLV step), `scripts/pipeline/run_full_pipeline.py` (`analyze_movements`, `save_snapshot`), `web/app.py` (`run_single_snapshot` from the snapshot route and the web scheduler loop).
- **Liveness / State:** Live through the pre-kickoff and full runs and the dashboard; `python -m scripts.data.odds_tracker` runs one snapshot by hand. It only copies what is already on disk: with no Odds API key the snapshots hold the free file's prices, which change twice a week, so successive snapshots are mostly identical. State: `data/odds_snapshots/` (append-only; `scripts/betting/clv_tracker.py` reads the `bookmakers_*` and `extra_*` files as closing prices), `data/upcoming/odds_movement.json` (read by `features/market_intelligence.py`, `scripts/betting/betting_unified.py` and several other readers).
- **To change how a move is classified:** edit `MOVEMENT_WINDOW_HOURS`, `LINE_MOVE_THRESHOLD`, `STEAM_MOVE_THRESHOLD` here. The module was rebuilt in 2026-07 from old logs and only the window was pinned exactly; the two thresholds are round values inside a feasible range (see the module comment).
- **Quality signals:** `tests/test_odds_plan.py` only patches `save_snapshot` out; no test exercises `analyze_movements` or the snapshot files. Atomic writes. `_simple_odds_from_full` still also reads `odds_full_premier_league.json`, which nothing writes in the Serie A-only system (harmless leftover).

#### 🟢 `scripts/data/refresh_transfers.py` — grade B · keep
- **Does:** Twice-daily Transfermarkt refresh for Serie A. Every run it re-reads squad market values (`market_values_<season>.parquet`), last season's squads of newly promoted clubs, and the manager history (`manager_history_serie_a.parquet` plus its `_status.json`), then runs the change detector. Inside the transfer window (1 Jun to 5 Sep of the season's first year, 1 Jan to 5 Feb of its second, or with `--force`) it also scrapes confirmed transfers (`transfers_<season>.parquet`), rumors (display only, folded into the append-only rumor history), Wikipedia transfers plus the cross-source merge, and on Mondays Capology salary estimates. Each step is fail-soft (logged, never fatal) and the exit code is 0. CLI: `python -m scripts.data.refresh_transfers [--season] [--league] [--force]`.
- **Talks to:** imports `scraper/transfermarkt.py` (`current_league_teams`, `scrape_squad_market_values`, `scrape_prior_season_squads`, `scrape_transfers`, `scrape_rumors`, `refresh_manager_history`), `config/managers.py` (`manager_open_ends`), `scripts/data/rumor_history.py` (`record_run`), `scripts/data/transfer_change_detector.py` (`detect_changes`), `scraper/wiki_transfers.py` (`scrape_wiki_transfers`, `enrich_transfers_with_wiki`), `scraper/capology_salaries.py` (`save_salaries`). imported_by: nothing. invoked by launchd job `com.seriea-pipeline.transfer-refresh` (06:00 and 18:00, no RunAtLoad), which runs `python -m scripts.data.refresh_transfers` with no arguments.
- **Liveness / State:** live, it is a launchd root. Source is Transfermarkt, which still answers from this machine: the manager-history status file says `blocked: false`, confirmed on 2026-12-05, and the squad parquets were rewritten on 2026-12-04. As of 2026-12-05 the window is closed, so only the squad, manager and change-detection legs run and no rumor, Wikipedia or Capology file is written. Keeps its outputs under `data/external/transfermarkt/`; `scripts/pipeline/health_check.py` names this job in its manager-history warning. Outputs are read by `/transfers`, `/rosters` and `/api/transfer-changes` in `web/app.py`, and by `config.managers.manager_spell`.
- **To change the window months or which legs run in and out of the window:** edit `_SUMMER` / `_WINTER` and `main` in this file.
- **Quality signals:** `tests/test_transfer_refresh_window.py` (window derived from the season, outside the window the squad and change detection still run, inside it everything runs). Pitfall: `--season` defaults to the literal `2026-2027` and the launchd template passes no argument, so after the August 2027 rollover the job keeps refreshing 2026-27 and its window gate never opens for the next season until the default is edited. The module docstring is out of date ("daily 06:00"; the template fires at 06:00 and 18:00).

#### 🟢 `scripts/data/results_fetcher.py` — grade B · keep
- **Does:** Fetches final scores and settles pending bets. `fetch_scores(days_from=3)` returns completed finals in the old Odds API `/scores` shape, taken from ESPN's scoreboard (`live_espn.scores_events`) and asked only for a league-day that has a pending journaled match (real, paper or picks journal) past kickoff plus 105 minutes and not yet delivered, with a doubling retry kept in `data/cache/espn_results.json`; a pending match older than the window takes its final from `data/parsed/matches.parquet` (`_finals_from_record`), no request. `parse_scores` keys results as "Home vs Away", `save_results` writes `data/upcoming/results.json`. `settle_bets` (under an flock on `data/betting/.settle.lock`) grades the real journal's pending bets (1X2, O/U, BTTS, Asian handicap, double chance, draw no bet, void for postponed or abandoned), updates the journal through `bet_journal.settle_bet`, then has `scripts/betting/ledger.py` rebuild `history.json` and `bankroll.json`, and calls `evaluate_promotions` after a real settlement. Promoted picks (`extra.picks_ref`) are skipped: `picks.settle_picks` grades them. `fetch_and_settle` wraps it all; `get_roi_summary`; CLI `--history`, `--roi`, default fetch and settle. It no longer calls the Odds API (since 2026-12-04).
- **Talks to:** imports `config/leagues.py` (`ACTIVE_LEAGUES`, `infer_league`), `config/settings.py` (`DATA_DIR`, `atomic_write_json`), `config/team_names.py` (`normalize_team`), `scripts/betting/bet_journal.py` (`PAPER_JOURNAL_PATH`, `get_pending_bets`, `result_is_for_bet`, `settle_bet`), `scripts/betting/ledger.py` (`rebuild_caches`, `validate_commence_time`), `scripts/betting/market_promotion.py` (`evaluate_promotions`), `scripts/betting/picks.py` (`PICKS_JOURNAL_PATH`), `scripts/data/live_espn.py` (`scores_events`, `LEAGUE_SLUGS`), `scripts/utils/match_timing.py` (`_load_sofascore_fixtures`, `now_local`, `now_utc`, `to_utc`); `pandas` for the match record. imported_by: `scripts/betting/auto_settle.py` (`fetch_scores`, `parse_scores`, `save_results`, `settle_bets`), `scripts/betting/bet_journal.py` (its `settle` command), `scripts/data/matchday_updater.py` (step 6c), `scripts/pipeline/run_full_pipeline.py`, `web/app.py` (settle routes).
- **Liveness / State:** live: launchd `settlement` (`scheduler.py settle`, every 300 s) > `run_settle` > `scripts/betting/auto_settle.py` `run` > this module's four functions; the web settle routes call `fetch_and_settle` too. State: `data/cache/espn_results.json` (delivered finals and retry clock, 14 days kept), `data/upcoming/results.json`, `data/betting/.settle.lock`, and the journal, history and bankroll files above. The fixture calendar it reads for kickoff times (`data/external/sofascore/fixtures_<season>.json`) is now written from ESPN.
- **To change:** which markets are graded is the per-market branches in `_settle_bets_locked`; when ESPN is asked is `fetch_scores` and the `ESPN_*` / `FINAL_WHISTLE_MIN` constants.
- **Quality signals:** tests `tests/test_espn_results.py`, `tests/test_results_fetcher_reach.py`, `tests/test_market_promotion.py`. The settle lock prevents double-counting profit; the dedup of already-settled bets is keyed on the journal id, which starts with the date, so a repeated pairing across seasons is safe. Debt: `_settle_bets_locked` is a long function with the market grading inline and a hand-written team alias table, and the module docstring still names an old script path (without `data/`).

#### 🟢 `scripts/data/rumor_history.py` — grade A · keep
- **Does:** Append-only transfer-rumor lifecycle store. Folds each daily `scrape_rumors` result into `rumor_history.parquet` (one row per rumor ever, with `first_seen`/`last_seen`/`times_seen`) plus `rumor_scrape_log.parquet` (per-run, per-club coverage). Exists because `rumors_<season>.parquet` is overwritten daily and is therefore survivorship-biased — unusable for any retrospective study.
- **Talks to:** imported_by: `scripts/data/refresh_transfers.py` (step 3, right after `scrape_rumors`); imports: pandas, pathlib. Reads/writes `data/external/transfermarkt/rumor_history.parquet` + `rumor_scrape_log.parquet`.
- **To change how rumor lifetimes are measured, the file is this one.** To change what a rumor *is*, it is `scraper/transfermarkt.py:_parse_rumors_page`.
- **Quality signals:** content-owned key (`source_url` deliberately excluded — it carries a forum `post_id` that would reset lifetimes), atomic tmp+replace writes, injectable clock + `tm_dir` for tests, 19 tests in `tests/test_rumor_history.py` all exercising state *transitions* rather than steady state.
- ⚠️ **Consumers must call `annotate_status()`, not compare `last_seen` directly** — a stale `last_seen` means either "dropped" or "scraper was blind", and only `last_covered_at` separates them.

#### ⚫ `scripts/data/scrape_epl_match_reports.py` — grade D · candidate for deletion
- **Does:** Premier League only, FBref era. Reads the EPL `fixtures.html` files an old FBref scraper left under `data/raw/html/{season}_epl/`, extracts match-report URLs (`extract_match_urls`), downloads each report with botasaurus (`download_match_reports`), parses them into per-player rows with the Serie A HTML parser (`parse_epl_match_html`, `parse_all_epl_seasons`) and saves `data/parsed/player_stats_epl.parquet`. Flags: `--season` (or `current`), `--parse-only`, `--dry-run`, `--headless`. `main()` returns at once while `premier_league` is not in `ACTIVE_LEAGUES`, which has been true since the 2026-12 rebuild.
- **Talks to:** imports `config.leagues` (`is_league_active`), `config.settings` (`DATA_DIR`, `RAW_HTML_DIR`, `get_current_season`), `config.team_names` (`normalize_team`), `parser/html_utils.py` (`_uncomment_tables`, `extract_match_date`, `extract_team_info_from_html`, `get_soup`), `parser/player_stats.py` (`parse_player_stats`), bs4; botasaurus inside the download function. imported_by: none.
- **Liveness / State:** Not reached by anything. No importer, no string reference, no plist: the launchd job that ran it (`scrape-epl-current`) is in `RETIRED_JOBS` of `scripts/utils/install_launchd.py` and has no template under `config/launchd/`. FBref refuses this machine, and the output `data/parsed/player_stats_epl.parquet` is not on disk. `DATA_CATALOG.md` still names this file as that parquet's writer.
- **Verdict reason:** candidate for deletion: EPL removed from the pipeline, its source (FBref) refuses this machine, its launchd job is retired and nothing imports it; only `tests/test_serie_a_only.py` (which pins the no-op while the league is inactive) would need its entry dropped with it, plus its line in the mypy `ignore_errors` module list in `pyproject.toml`.
- **Quality signals:** covered only by that no-op test in `tests/test_serie_a_only.py`. The `--season current` handling and the inactive-league guard are sound; the rest is untestable without FBref.

#### 🟢 `scripts/data/scrape_sofascore.py` — grade C · keep
- **Does:** The Sofascore-era match scraper, DEAD for Serie A. It drives the Playwright-based `sofascore_wrapper` library (an optional `scraping` extra, not installed in `.venv`) to list a season's fixtures (`get_season_fixtures`, `refresh_fixtures_cache`), fetch lineups, team stats and shotmap per match into `data/external/sofascore/matches/{season}/{id}.json` (`scrape_match_stats`), turn them into `player_match_stats`, `match_team_stats` and `shotmap_stats` rows (`extract_player_rows`, `extract_team_stats_rows`, `extract_shotmap_rows`) and merge them into those parquets (`scrape_season`, `async_main`). CLI flags: `--league`, `--season`, `--limit`, `--discover-seasons`. `LEAGUE_SEASON_MAPS` holds Sofascore season ids (Serie A and Premier League). Sofascore refuses this machine, and those three parquets are now the ESPN record's tables.
- **Talks to:** imports `config.leagues` (`LEAGUE_REGISTRY`, `get_league_config`), `config.settings` (`DATA_DIR`, `atomic_write_json`), `config.team_names` (`normalize_team`), `scripts/utils/scraper_state.py` (`load_failed`, `save_failed`); `sofascore_wrapper` inside functions. It does not use `scraper/sofascore_client.py`, so it bypasses the shared cooldown. imported_by: `scripts/data/matchday_updater.py` (module level: `LEAGUE_SEASON_MAPS`, `RATE_LIMIT`, `OUTPUT_DIR`, the three `extract_*` parsers, `scrape_match_stats`), `scripts/data/match_record_chain.py` (`_kickoff_date`, in `fixture_context`).
- **Liveness / State:** Imported, not run. `matchday_updater` imports it at module level, so every scheduled settlement, morning and evening run loads it, but the Sofascore ingest in `run_matchday_update` (`fetch_match_details` > `scrape_match_stats`) sits behind the branch for leagues other than `ESPN_RECORD_LEAGUE`; the scheduled callers pass no league list, the default is `ACTIVE_LEAGUES` (Serie A only; the function's docstring still says both leagues), and Serie A takes the ESPN branch and `continue`s. No plist, scheduler stage, `refresh_weekly_data` step or pipeline step starts it; web/app.py's old "Scrape SofaScore" button and the `run_full_pipeline` stale-table scrape were removed on 2026-12-05. Run by hand it would fail on the missing `sofascore_wrapper` and the 403.
- **History:** the Sofascore live-data module, standings scraper, watcher and line-up fetcher that sat beside it were deleted on 2026-12-05.
- **Quality signals:** `tests/test_scrape_sofascore_dates.py` (UTC date of `startTimestamp`). Risk: its parquet merge uses `to_parquet` directly on `player_match_stats.parquet`, `match_team_stats.parquet` and `shotmap_stats.parquet` (no `unique_tmp_path`), the files `build_espn_record` owns, so running it would overwrite ESPN rows (CLAUDE.md: do not run a Sofascore-era writer over them). The docstring's `python3 -m scripts.scrape_sofascore` command is out of date.

#### 🟢 `scripts/data/substitution_tracker.py` — grade C · keep
- **Does:** `extract_substitutions(date)` reads a finished day's `data/live/<date>.json`, takes each completed match's `substitution` events (and the starters / bench players who played, from `live_player_stats`), and appends one record per match to the ledger `data/lineup_history/substitutions.json` (substitution counts and average minute per side). `get_team_sub_patterns(team, last_n)` summarises a team's recent substitution habits from that ledger.
- **Talks to:** imports `scripts/utils/ledger.py` (`load_json_ledger`, `save_json_ledger`, which writes atomically), `scripts/utils/match_timing.py` (`now_local`, `now_utc`). imported_by: `web/app.py` (`api_settle`, inside the `/api/settle` worker thread).
- **Liveness / State:** reached only from the `POST /api/settle` route of `web/app.py`, which the analytics page fires on its own; no launchd job, scheduler stage or feature step calls it. The ledger `data/lineup_history/substitutions.json` does not exist on this machine today although today's live file holds completed matches with substitution events, so the route has not run it yet. `get_team_sub_patterns` has no caller anywhere; nothing in `features/` reads the ledger.
- **Quality signals:** no test covers it. Bug: the dedup key is `match_key` alone ("Home vs Away"), and the same pairing is played again every season, so once a pairing has a record its next-season match is skipped for good (the date-blind dedup pitfall CLAUDE.md documents for the bet journal). It builds its paths from `Path(__file__)` instead of `DATA_DIR`, so the test-tree write guard does not cover it.

#### 🟢 `scripts/data/transfer_change_detector.py` — grade A · keep
- **Does:** Diffs the freshly scraped squads against the previous snapshot and logs what changed: signing, departure, value change (more than `VALUE_EPS`), contract change. Reads `data/external/transfermarkt/market_values_<season>.parquet`; keeps `squad_snapshot_<season>.json` (previous state) and `transfer_changes_<season>.json` (append-only log, newest first, capped at `MAX_LOG`). `detect_changes(season)` returns the new records. A cold start seeds the snapshot and reports nothing, and a club missing from the previous snapshot is seeded rather than logged as a squad of signings. Rumors are not tracked.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `atomic_write_json`). imported_by: `scripts/data/refresh_transfers.py` (`_run_change_detection`, run on both the in-window and the squad-only path). Also runnable as `python -m scripts.data.transfer_change_detector`, which hard-codes the 2026-27 season.
- **Liveness / State:** live through `refresh_transfers` (launchd `transfer-refresh`). No network: it reads only the local market-values parquet. As of 2026-12-05 the snapshot exists and no changelog file has been written yet. The log is read by `/api/transfer-changes` in `web/app.py` (the `/rosters` "Recent Changes" feed).
- **Quality signals:** `tests/test_transfer_change_detector.py` (cold start, idempotent rerun, each change type, sub-threshold value wobble ignored, newest-first log, per-club seeding). Snapshot and log are written with `atomic_write_json`. A club that vanishes from the current frame emits nothing, because the loop walks current clubs only (noted in the code).

#### 🟢 `scripts/data/write_shot_level_xg.py` — grade C · keep
- **Does:** Re-derives per-shot rows of `all_shots_with_xg` from the per-match Sofascore JSON cache `data/external/sofascore/matches/{season}/{id}.json`, with no network. `shot_rows_from_shotmap` maps a raw Sofascore shotmap to the table's columns (distance, angle, one-hots, `source="sofascore"`); `rebuild_from_cache(season, league)` replaces that season's rows in `data/external/sofascore/all_shots_with_xg.parquet`, keeps rows of other seasons and any stand-in row (`source` not sofascore) unless the cache holds that match. CLI: `--season` (required) and `--league`. Returns 0 and writes nothing when the season's cache folder is absent.
- **Talks to:** imports `config.settings` (`DATA_DIR`, `atomic_write_parquet`). imported_by: `scripts/data/match_record_chain.py` (`out_path`, `cache_dir`, `_shots_from_cache_file`, `rebuild_from_cache`). invoked by: `python -m scripts.data.write_shot_level_xg --season YYYY-YYYY`.
- **Liveness / State:** On the import chain (`matchday_updater` > `match_record_chain` > this file) but never executed for Serie A: a no-op today. Its only input is the Sofascore match JSON cache; since the 2026-12 rebuild nothing writes those JSONs (ESPN is the record, Sofascore refuses this machine) and the folder is not on disk. The shot table it targets is now written by `scripts/data/build_espn_record.py` with ESPN rows. Its only caller, `match_record_chain`, is not run for Serie A by `run_matchday_update` (leagues default to `ACTIVE_LEAGUES`, Serie A only, and its ESPN branch `continue`s before the heal and chain passes; that function's own docstring still says both leagues); it is reached only by `matchday_updater --chain` or `python -m scripts.data.match_record_chain`. No scheduled job or weekly step runs it, although its docstring says it should run weekly after the Sofascore scrape. If the Sofascore shot step of the chain is retired, this file goes with it.
- **Quality signals:** `tests/test_write_shot_level_xg.py` (the pure mapper, checked against the old file's values), `tests/test_match_record_chain.py`. Writes through `atomic_write_parquet`; the stand-in preservation rule is tested. The docstring describes the Sofascore-era weekly job, which no longer exists.

### `cli.py/` — 1 files

#### 🟢 `cli.py` — grade B · keep
- **Does:** Click-based CLI entry point: scraping fixtures/odds/weather/transfers/historical results/referees, building features (`features`), a data `status` report, and the `ml` group (train, train-rich, evaluate, importance, backtest, optimize, retrain, rollback, retrain-history, ablation). The HTML parse and run-all commands are gone (deleted 2026-09-04).
- **Talks to:** Imports from: config/settings.py (SEASONS), ml/config.py (MODEL_TYPES, TuningConfig), storage/paths.py (ensure_dirs, parsed_path, features_path), scraper/fixtures.py (scrape_season_fixtures), scraper/odds.py (download_odds), scraper/weather.py (fetch_weather_for_matches), scraper/transfermarkt.py (scrape_transfers, scrape_prior_season_squads, scrape_squad_market_values), scraper/historical.py (import_all_historical), scraper/referee.py (scrape_all_referee_assignments), features/build.py (build_features), ml/data.py (DataLoader), ml/evaluation.py (compute_metrics, print_report), ml/feature_selection.py (exclude_odds), ml/persistence.py (load_model), ml/training.py (train_universal, train_rich, train_optimized), scripts/pipeline/weekly_retrain.py (auto_retrain, forced_retrain, get_matchweek_status, rollback, METRICS_HISTORY, MATCHES_PER_MATCHWEEK). No importers (entry point).
- **Quality signals:** Well-structured Click CLI with clear command grouping (scraping, parsing, features, pipeline, ML). All imports are lazy-loaded within command functions (good practice). Comprehensive logging configured. Type hints present in function signatures (e.g., `season: str | None`, `model_types: tuple`). No docstrings on individual command functions are minimal (one-liners suffice for CLI). Code is clean: ~535 LOC, no duplication. Minor issue: some commands have duplicate option definitions (e.g., `--season`, `--model` appear multiple times) which could be refactored into shared decorators. Error handling is light (e.g., `fetch_weather` does basic path check but no try-catch). Configuration validation is delegated to imported modules.
- **Improve:** 1) Extract repeated Click options (--season, --model, --limit) into reusable decorator functions to reduce duplication. 2) Add try-catch blocks around command execution to provide better error messages. 3) Add more granular logging (e.g., log when a command starts/ends). 4) Consider a config validation command that checks all data dependencies before running any pipeline step. 5) Document the expected runtime for long-running commands (e.g., optimize takes 2-3 hours).

### `config/` — 8 files

#### ⚫ `config/__init__.py` — grade A · keep
- **Does:** Empty module marker file for Python package recognition.
- **Talks to:** No imports or exports.
- **Quality signals:** Standard empty __init__.py with no code.

#### 🟢 `config/api_keys.py` — grade A · keep
- **Does:** Centralized API key loader from environment variables; single source of truth for all external service credentials.
- **Talks to:** Imported by: scripts/betting/player_prop_odds.py (uses get_odds_api_key, get_telegram_token, get_telegram_chat_id). Loads from: dotenv (load_dotenv), os.environ.
- **Quality signals:** Well-structured getter functions (8 functions total), clear docstrings, type hints, enforces environment-only pattern (no JSON fallback). No dead code. All getters are simple and defensive.

#### 🔧 `config/betting_rules.py` — grade B · keep
- **Does:** Loads and evaluates betting rules from betting_rules.json; encapsulates walk-forward-validated strategy rules including edge thresholds, Kelly staking, odds bands, and paper-trade gates.
- **Talks to:** Imports: json, logging, dataclasses, pathlib, typing. Loads from: config/betting_rules.json file. Used by betting engine to evaluate BetCandidate against rules.
- **Quality signals:** Well-structured with frozen dataclasses (BetCandidate, BetDecision), comprehensive rule evaluation in evaluate() method (Kelly fraction, paper-trade gate, odds bands, edge thresholds). Fact card shows live=false and dead_candidate=true, but code shows it is intentionally a rule loader module. No obvious dead code, but imported_by list is empty despite being a core betting component.

#### 🟢 `config/comparative_markets.py` — grade B · keep
- **Does:** Loader for `config/comparative_markets.json`, the model hyperparameters of the comparative team-stat markets: sections `comparative_stats` (per-stat confidence mode and shrink), `referee_total_markets`, `odds_comparison` (edge thresholds, odds band, Kelly caps), `market_trust` (trust verdict and base rate per market) and `best_bets`. `load()` is cached with `lru_cache`; one accessor per section.
- **Talks to:** no project imports. imported_by: `scripts/betting/odds_comparison.py`, `scripts/prediction/best_bets.py`, `scripts/prediction/comparative_markets.py`.
- **Liveness / State:** live, reached from `web/app.py` through those three modules. Reads the JSON once per process, so a JSON edit needs a dashboard restart. No writes.
- **To change a threshold, trust verdict or shrink coefficient:** edit `config/comparative_markets.json`; this file only loads it.
- **Quality signals:** no tests. The values were tuned on a 2026-06-03 backtest, before the December ESPN rebuild, and nothing re-scores them. The `min_ref_games` and `team_window` keys in `referee_total_markets` are read by no code (the callers use their own default arguments), and `odds_comparison.kelly_fraction` is a separate copy from the central staking constants in `config/settings.py`.

#### 🟢 `config/leagues.py` — grade A · keep
- **Does:** Master registry of multi-league configuration: league metadata (API IDs, timezone, draw rate), derby/rivalry definitions by intensity, promoted team tracking per season, and team-to-league inference.
- **Talks to:** Imported by 24 files across features, scraper, scripts, web, and utils modules (see fact card for full list). Exports: LEAGUE_REGISTRY, ACTIVE_LEAGUES, DERBIES, PROMOTED_TEAMS, backward-compat MATCHWEEKS_PER_SEASON, helper functions (get_league_config, get_derbies, get_promoted_teams, infer_league, get_matchweeks).
- **Quality signals:** Frozen dataclass LeagueConfig with 13 immutable fields per league, 5 leagues registered with complete metadata, comprehensive DERBIES dict with intensity levels (3=city, 2=regional, 1=traditional), PROMOTED_TEAMS per league per season, helper functions with proper error handling (KeyError with message), backward-compatible aliases. Well-commented. No dead code.

#### 🟢 `config/managers.py` — grade A · keep
- **Does:** Who was in charge of a club on a match day, read from the dated staff history `data/external/transfermarkt/manager_history_{league}.parquet`. No data of its own since 2026-12-05 (the 475-tuple typed table is deleted: it was wrong on 639 team-matches and blank on 591).
- **Talks to:** Imports: pandas. Imported by: features/build.py (`backfill_managers` pre-step), features/manager.py (`manager_spell`, `manager_name`), scraper/transfermarkt.py (`manager_name`), scripts/pipeline/health_check.py (`clubs_without_a_manager`, `manager_history_file`). Exports: Spell, manager_name, manager_spell, resolve_manager, clubs_without_a_manager, backfill_managers.
- **To change who is on file:** nothing here. The file is kept by `scraper/transfermarkt.refresh_manager_history` (transfer-refresh job, 06:00 and 18:00). The overlap rules (handover day, stand-in inside a manager's spell) are `_in_charge`. Tests: tests/test_manager_history.py.

#### 🟢 `config/settings.py` — grade A · keep
- **Does:** Global configuration constants for FBref scraping, HTTP client setup, seasons list, league codes, directory paths, and atomic file write utilities.
- **Talks to:** Imported by 119 files (per fact card) across all major subsystems: features, ml, monitoring, scraper, scripts, storage, tests, web. Exports: get_current_season(), FBref/HTTP constants, SEASONS list, LEAGUES dict, path constants (PROJECT_ROOT, DATA_DIR, etc.), atomic_write_json(), atomic_write_parquet().
- **Quality signals:** Clean separation of concerns: HTTP config (delay, timeout, retries, User-Agent), season lists (21 seasons), path utilities with Path object (safe cross-platform), atomic write helpers using temp file pattern (prevents corruption). Type hints on functions, proper error handling in atomic writes. 156 LOC, no dead code, all exports are used.

#### 🟢 `config/team_names.py` — grade A · keep
- **Does:** Canonical team name mapping for all supported leagues (Serie A, Premier League, La Liga, Bundesliga, Ligue 1); normalizes variant names from different data sources to canonical names.
- **Talks to:** Imported by 29 files (per fact card) across features, parser, scraper, scripts, storage, web. Exports: per-league name dicts (SERIE_A_NAMES, PREMIER_LEAGUE_NAMES, etc.), TEAM_NAME_MAP (combined), current-season team lists (SERIE_A_2025_26, PREMIER_LEAGUE_2025_26), normalize_team(), normalize_team_safe(), strip_accents().
- **Quality signals:** Comprehensive mappings: 123 Serie A variants, 81 Premier League, 71 La Liga, 72 Bundesliga, 73 Ligue 1. Case-insensitive fallback with pre-built lowercase dict. Helper functions with NaN safety and accent normalization for fuzzy matching. Actively maintained with 2025-2026 season lists. 563 LOC but highly repetitive (data, not code complexity). No dead code.

### `storage/` — 2 files

#### ⚫ `storage/__init__.py` — grade F · **delete**
- **Does:** Empty module initialization file.
- **Talks to:** None.
- **Quality signals:** Single newline. No code, no docstring, no exports. 1 LOC.
- **Verdict reason:** True garbage with zero value. No code executed, no imports exported. Not a package marker in use (storage.paths, storage.raw, storage.structured are all direct imports). Safe to delete.

#### 🟢 `storage/paths.py` — grade A · keep
- **Does:** Centralized path factory functions for all data artifacts (raw HTML, fixtures, parsed Parquet, ML features, registry). Ensures directory creation on demand.
- **Talks to:** Imports from: config/settings.py (DATA_DIR, FEATURES_DIR, MODELS_DIR, PARSED_DIR, RAW_FIXTURES_DIR, RAW_HTML_DIR, REGISTRY_PATH). Imported by: cli.py, features/base.py, features/build.py, features/formation_analysis.py, features/lineup_stats.py, features/player_xg_model.py, features/referee.py, ml/ensemble.py, ml/training.py, ml/walk_forward.py, scraper/fixtures.py, scraper/historical.py, scraper/upcoming.py, scripts/analysis/backtest_multimarket.py, scripts/analysis/backtest_net_squad_delta.py, scripts/analysis/backtest_unified.py, scripts/analysis/player_data_audit.py, scripts/analysis/validate_player_backfill.py, scripts/data/build_player_metadata.py, scripts/models/comprehensive_markets.py, scripts/models/retrain_draw_detector.py, scripts/models/retrain_no_odds_catboost.py, scripts/models/train_league.py, scripts/models/train_no_odds.py, scripts/models/train_over_under.py, scripts/pipeline/scheduler.py, scripts/pipeline/weekly_retrain.py.
- **Quality signals:** Type-hinted function signatures (return Path, str|None league param). Clear docstrings for all public functions. DRY: centralized logic for mkdir operations prevents scattered mkdir calls. 59 LOC, no dead code or unused imports. Critical infrastructure: used by 45+ files. Predictable naming convention (html_*_path, fixtures_*_path, parsed_path, features_path, registry_path).



### `scraper/` — 24 files

#### ⚫ `scraper/__init__.py` — grade F · **delete**
- **Does:** Empty module initialization file.
- **Talks to:** No imports or exports.
- **Quality signals:** Empty file (1 line), serves no purpose.
- **Verdict reason:** Scraper is a package that works fine without explicit __init__.py; modern Python 3.3+ treats directories as namespace packages.

#### 🟢 `scraper/capology_salaries.py` — grade B · keep
- **Does:** Scrapes Capology's per-club Serie A salary pages and writes `data/external/transfermarkt/salaries_<season>.parquet`: estimated fixed annual gross salary per player, display only, never a model feature. The rows come from the JS array in the static HTML (the visible table is empty), each field from the same object. Each club is checked against Capology's own stated annual-fixed total and a mismatching club is refused. Public: `scrape_club_salaries`, `scrape_all_salaries`, `save_salaries(season, only_teams)`; `CLUB_SLUGS` is a 2026-27 club literal. CLI: `python -m scraper.capology_salaries [--season] [--team]`.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`), `scraper/transfermarkt.py` (`TM_HEADERS`, because Capology returns 403 to a bare client); third party `requests`, `pandas`. imported_by: `scripts/data/refresh_transfers.py` (`save_salaries`, inside the transfer window and only on Mondays or with `--force`).
- **Liveness / State:** live through `refresh_transfers` (launchd `transfer-refresh`), but dormant while the window is closed, and no salaries parquet is on disk as of 2026-12-05. Source is Capology, not Transfermarkt; CLAUDE.md does not list it among the sources this machine is refused, and with no file on disk it is not confirmed that it still answers. Paced at 4 s per club with backoff on 429. Read at request time by `web/app.py` (`/api/rosters`, which shows no salary when the file is absent) and `web/advisor.py`.
- **Quality signals:** `tests/test_capology_salaries.py` runs against a saved specimen (`tests/fixtures/capology_juventus_specimen.html`): checksum, name and salary pairing, sane band, slug map. An empty scrape never overwrites the previous parquet. The parquet is written with a plain `to_parquet`, not atomically, and `season` only names the output file (the slug map is always the 2026-27 clubs).

#### 🟢 `scraper/client.py` — grade A · keep
- **Does:** Rate-limited HTTP client with Cloudflare bypass via curl_cffi Chrome TLS impersonation and exponential backoff retries.
- **Talks to:** imported_by: scraper/fixtures.py; imports: config/settings.py (REQUEST_DELAY_SECONDS, MAX_RETRIES, BACKOFF_FACTOR, HEADERS, REQUEST_TIMEOUT, MAX_BACKOFF)
- **Quality signals:** Well-structured with docstrings, type hints, clean separation of concerns (cffi vs requests fallback). FBrefClient class with _HttpError exception, _wait() rate limiter, exponential backoff logic. Handles transient 429/50x errors gracefully. ~140 LOC.

#### ⚫ `scraper/cloudflare_solver.py` — grade B · keep
- **Does:** Solve Cloudflare interactive challenges via undetected-chromedriver or Selenium to extract cf_clearance cookies for reuse in plain requests.
- **Talks to:** imported_by: none; imports: none (minimal dependencies)
- **Quality signals:** 210 LOC, well-documented, proper Selenium/undetected-chromedriver abstractions, _harden_isolation() prevents DevTools leaks to Arc, _wait_for_challenge() polls for Cloudflare resolution. However, is not imported by any live module.

#### 🟢 `scraper/espn_archive.py` — grade A · keep
- **Does:** Downloads and keeps the raw ESPN record, one gzip JSON per object, under `data/external/espn/`: `scoreboards/{season}/{yyyymmdd}.json.gz`, `summaries/{season}/{event_id}.json.gz`, `schedules/{season}/{team_id}.json.gz` (a club's calendar in every competition), `athletes/{player_id}.json.gz` (profile; a missing player gets a marker so he is not asked for again). It does no parsing. `EspnClient` is one polite session (0.75 s between requests, 5xx and timeouts retried with growing pauses then `EspnUnavailable`, a 403 or 429 raises `EspnRefused` at once, no retry). `archive_season`, `archive` (newest season first), `archive_schedules`, `archive_athletes`, `season_calendar`; a summary fetched within `SETTLE_HOURS` of kickoff is fetched again once, a cached future day or schedule is re-listed after 24 h. Only league `serie_a` (`ita.1`) is mapped in `LEAGUE_SLUGS`.
- **Talks to:** imports `config.settings` (`DATA_DIR`, `get_current_season`, `unique_tmp_path`) and `requests`. imported_by: `scripts/data/build_espn_record.py` (`ARCHIVE_DIR`, `read_gz`, `summary_path`, `athlete_path`, and the client and `archive_*` functions in `refresh`). invoked by: `python -m scraper.espn_archive [--season | --from | --athletes | --schedules | --interval]`.
- **Liveness / State:** Live: `build_espn_record.refresh` calls it from the settlement job, the morning/evening runs and `weekly-data-refresh`. Keeps only the raw files (written by `write_gz`: temp file named with `unique_tmp_path`, then `os.replace`); `read_gz` turns a truncated or damaged gzip into `gzip.BadGzipFile` so callers skip or re-fetch it. Run by hand it exits with code 2 on a refusal and 1 when ESPN is unavailable.
- **To change:** which ESPN endpoints are archived, the pacing, or when a file is fetched again (`SETTLE_HOURS`, `FUTURE_DAY_TTL_H`, `SCHEDULE_TTL_H`, `_summary_needs_fetch`), edit this file.
- **Quality signals:** `tests/test_espn_archive.py`, `tests/test_espn_refresh.py`, `tests/test_concurrent_writers.py`, `tests/test_atomic_json_writes.py`, `tests/test_build_espn_record.py`, `tests/test_espn_record.py`, `tests/test_matchday_updater.py`, `tests/test_player_floors.py`. Atomic per-process temp writes; deliberately dumb download so a parser bug never costs a re-download.

#### ⚫ `scraper/fbref_auto_scraper.py` — grade B · keep
- **Does:** Fully automated FBref scraper using persistent botasaurus browser session with Cloudflare bypass, rate limiting, and per-league support (Serie A, EPL).
- **Talks to:** imported_by: none; imports: botasaurus.browser (optional), logs to stderr
- **Quality signals:** 300 LOC, standalone CLI with argparse, proper League/Season configuration, rate-limit tuning per league (4s Serie A, 8s EPL), comprehensive HTML validation. Sits alongside fbref_fast.py as a fallback option but is not imported (fbref_selenium.py deleted 2026-09-04).

#### ⚫ `scraper/fbref_fast.py` — grade B · keep
- **Does:** Fast FBref scraper with botasaurus browser reuse, parsing full match reports (team stats, player stats, shots) for bulk seasonal data.
- **Talks to:** imported_by: none; imports: config/settings.py (DATA_DIR, REQUEST_DELAY_SECONDS), config/team_names.py (normalize_team), botasaurus.browser (optional)
- **Quality signals:** 609 LOC, large FBrefFastScraper class with comprehensive table parsing, match report scraping, fixtures/player stats methods. 403/429 detection with exponential backoff. Well-structured but not called by live modules.


#### 🟢 `scraper/fixtures.py` — grade A · keep
- **Does:** Scrape Serie A fixture/results page from FBref with date parsing, team normalization, xG extraction, and CSV output for the season.
- **Talks to:** imported_by: cli.py, scraper/upcoming.py; imports: config/settings.py (FBREF_BASE_URL, SERIE_A_COMP_ID), config/team_names.py (normalize_team), parser/html_utils.py (_uncomment_tables), scraper/client.py (FBrefClient), storage/paths.py (fixtures_csv_path)
- **Quality signals:** 100+ LOC (partial read), well-documented, handles multiple leagues (FBREF_COMP_IDS mapping), type hints, helper parsers (_safe_int, _safe_float, _parse_date), proper error logging.

#### 🟢 `scraper/espn_lineups.py` — grade A · keep
- **Does:** Confirmed XIs + bench + formation from ESPN's key-free JSON (`scoreboard?dates=` → `summary?event=`, `rosters[*].roster[*].starter`) for imminent/approaching matches; second link of the lineup chain since 2026-09-05, the only backup that actually carries XIs. Default python-requests agent (a browser UA gets 403 from this network).
- **Talks to:** imported_by: scraper/lineup_fetcher.py; imports: config/team_names.py (normalize_team), scripts/utils/match_timing.py (classify_match_window), requests
- **Quality signals:** ~120 LOC, specimen-verified on Roma–Atalanta 2026-09-05 (event 401874781), parser unit test + chain test in tests/test_lineup_chain.py, deadline-bounded, never raises.

#### 🟢 `scraper/footballdata_lineups.py` — grade B · keep
- **Does:** Fetch confirmed lineups from football-data.org API (THIRD source after Sofascore and ESPN). **The free tier serves match details with no `lineup` field at all** (measured 2026-09-05 on a finished match) — sets `NO_LINEUP_FIELD_SEEN` so the chain report says "piano free senza formazioni" instead of "no lineups yet".
- **Talks to:** imported_by: scraper/lineup_fetcher.py; imports: config/settings.py (DATA_DIR, UPCOMING_DIR), config/team_names.py (normalize_team), requests (optional)
- **Quality signals:** 100+ LOC (partial read), API client with key-based auth, _api_get() helper with rate limiting (429 backoff 60s), team name map (_FD_NAME_MAP), proper error handling (403 check).

#### 🟢 `scraper/historical.py` — grade A · keep
- **Does:** Import historical match data from football-data.co.uk CSVs into matches.parquet schema; supports Series A and other major leagues with venue/city mappings.
- **Talks to:** imported_by: cli.py; imports: config/settings.py (DATA_DIR, DEFAULT_LEAGUE, LEAGUES, SEASONS), config/team_names.py (normalize_team), scraper/odds.py (download_odds), storage/paths.py (parsed_path)
- **Quality signals:** 100+ LOC (partial read), large static mappings (TEAM_CITIES, TEAM_VENUES) for venue/weather features, handles multi-league data with normalized output, imports from scraper/odds.py for odds enrichment.

#### 🟢 `scraper/injuries.py` — grade A · keep
- **Does:** The day's injury list from Transfermarkt (one page per club of this season, ESPN only for a club Transfermarkt gave nothing for), one snapshot a day under `data/external/injuries/injuries_YYYY-MM-DD.parquet`. `get_current_injuries(auto_scrape=True)` takes today's when it is not on file (the first pipeline run of the day; a list that cannot be taken is asked for again after `SCRAPE_RETRY_HOURS`); with `auto_scrape=False` it only reads. Read by the line-up predictor (`listed_out`, at most 2 days old) and the prediction's list of absentees. To change which clubs are asked, edit `SERIE_A_TEAMS_TM` / `teams_to_scrape`.
- **Talks to:** imported_by: scripts/analysis/data_quality_report.py, scripts/pipeline/run_full_pipeline.py, scripts/prediction/ensemble_prediction_engine.py, scripts/prediction/generate_epl_supplementary.py, scripts/prediction/predict_unified.py; imports: config/settings.py (DATA_DIR), scraper/transfermarkt.py (TM_HEADERS)
- **Quality signals:** 100+ LOC, concurrent ThreadPoolExecutor for parallel team scraping (30-60s for 20 teams vs 4-20min sequential), @dataclass for InjuryRecord, comprehensive Transfermarkt team ID mappings (SERIE_A_TEAMS_TM, EPL_TEAMS_TM), ESPN fallback, proper regex parsing of injury text.

#### 🟢 `scraper/lineup_fetcher.py` — grade A · keep
- **Does:** Multi-source confirmed lineup fetcher (chain: ESPN → football-data.org → API-Football, a backup asked only for a match inside the lineup window that still has no sheet) with player name fuzzy matching and 60-90 min pre-kickoff confirmation. Writes `confirmed_lineups.json` (this run's sheets plus the ones on file confirmed in the last 12h: `merge_sheets` / `fresh_sheets`) and `lineup_chain_status.json` (why each source did or did not deliver, every run). To change how long a team sheet counts, the file is this one (`SHEET_KEEP_HOURS`); `health_check.check_lineup_sources` reads the sheets through `fresh_sheets`.
- **Talks to:** imported_by: features/player_xg_model.py, scraper/squad_fetcher.py, scripts/pipeline/health_check.py, scripts/pipeline/run_full_pipeline.py, web/app.py; invoked by the lineup stages of scripts/pipeline/scheduler.py; imports: config/leagues.py (ACTIVE_LEAGUES, infer_league), config/settings.py (DATA_DIR, atomic_write_json, get_current_season), config/team_names.py (normalize_team), features/player_xg_model.py (PlayerXGDatabase), scraper/espn_lineups.py (fetch_lineups_espn), scraper/footballdata_lineups.py (fetch_lineups_footballdata), scripts/utils/match_timing.py (classify_match_window)
- **Quality signals:** 100+ LOC (partial read), LineupFetcher class with API key fallback, player name normalization (unicode handling, accent stripping), fuzzy matching threshold (0.75), @dataclass MatchLineup, comprehensive multi-league support.


#### 🟢 `scraper/odds.py` — grade A · keep
- **Does:** Download historical betting odds from football-data.co.uk (FREE CSVs with 15+ bookmakers, 1993-present).
- **Talks to:** imported_by: cli.py, features/build.py, scraper/historical.py; imports: config/settings.py (DATA_DIR, DEFAULT_LEAGUE, LEAGUES), pandas, requests
- **Quality signals:** 80+ LOC (partial read), static CSV URL mapping per league/season, ODDS_COLUMNS with comprehensive bookmaker coverage (Bet365, Pinnacle, Betfair, etc.), opening/closing odds tracking.

#### 🟢 `scraper/referee.py` — grade B · keep
- **Does:** Scrape referee-per-match data from worldfootball.net for Series A, filling the missing referee column in historical imports.
- **Talks to:** imported_by: cli.py, features/build.py; imports: config/settings.py (DATA_DIR), config/team_names.py (normalize_team), pandas, requests, BeautifulSoup
- **Quality signals:** 80+ LOC (partial read), worldfootball.net scraper with season ID mappings, regex-based referee/team parsing, multi-league support (WF_LEAGUE_SLUGS, WF_COMP_CODES).


🟢 `scraper/sofascore_client.py` — grade A · keep (added 2026-09-06). The ONE Sofascore HTTP client: `get_json(url)` with per-tier (`api` / `www`) file-backed cooldowns, no retry on a denial, backoff on 5xx/transport, `last_failure_status()`. Imported by scraper/sofascore_events.py (thin `_get_json` wrapper that mirrors `_LAST_FAILURE_STATUS`), scripts/data/matchday_updater.py, scripts/fantacalcio/xi_advisor.py. Nothing on a scheduled Serie A path calls it since 2026-12-05. To change how a Sofascore denial is handled, the file is this one. Tests: tests/test_sofascore_client.py.

#### 🟢 `scraper/sofascore_client.py` — grade B · keep
- **Does:** The one Sofascore HTTP client and its cooldown. `get_json(url)` sends one request through a per-tier session (curl_cffi impersonation, reused connection), parks the tier on the first 401, 403 or 429 (or a transport error whose text says so) with no retry, retries 5xx and connection errors with backoff, treats 404 as "not published" and a 200 non-JSON body as a failure. Two tiers (`api.sofascore.com`, `www.sofascore.com`) are parked independently, 60 minutes at first and doubling per denial in a row up to 24 h (`set_cooldown`, `cooldown_remaining`, `cooldown_state`, `clear_cooldown`); a JSON answer clears the count. `last_failure_status()` tells a caller why the last call returned None.
- **Talks to:** imports `config.settings` (`DATA_DIR`, `atomic_write_json`), `curl_cffi`. imported_by: `scraper/sofascore_events.py` (`get_json`), `scripts/data/matchday_updater.py` (aliases `cooldown_path`, `cooldown_remaining`, `set_cooldown`, `looks_denied`, `COOLDOWN_MINUTES` at import). No Serie A path calls `get_json` since 2026-12-05 (the fantacalcio rest flag was the last; it reads the ESPN club calendars now).
- **Liveness / State:** Live but narrow: `scripts/pipeline/telegram_bot.py` > `scripts/fantacalcio/xi_advisor.py` reaches it, and `matchday_updater` imports it on every scheduled ingest. The Serie A match record does not use it (ESPN only). State: `data/monitoring/sofascore_cooldown.json` and `sofascore_cooldown_www.json` (cooldown with `until_ts`, `strikes`, `reason`), shared by every process; written atomically. Sofascore refuses this machine, so a call from `xi_advisor` ends in a parked tier and the stale cached congestion.
- **To change:** the cooldown length, which statuses count as a denial or the retry rules, edit this file; callers keep no breaker of their own.
- **History:** two of the callers its docstring names, the Sofascore live-data module and the standings scraper, were deleted on 2026-12-05.
- **Quality signals:** `tests/test_sofascore_client.py`; `tests/conftest.py` redirects `COOLDOWN_DIR` to a temp folder so no test parks the real ingest. The docstring still describes modules that no longer exist.

#### 🟢 `scraper/sofascore_events.py` — grade A · keep
- **Does:** Scrape match incidents (goals, cards, subs, captain data) from Sofascore API with persistent session, connection reuse, and exponential backoff.
- **Talks to:** imported_by: scripts/data/matchday_updater.py; imports: pandas, curl_cffi (optional), requests (fallback)
- **Quality signals:** 572 LOC, session reuse with impersonation rotation, 8+ consecutive failure detection with 3-min pause + reset, exponential backoff (up to 60s), checkpoint saves every 100 matches, retry logic. Comprehensive incident parsing (_parse_incidents, _parse_captains) with dataclass-like row dicts.

#### 🟢 `scraper/squad_fetcher.py` — grade B · keep
- **Does:** Live squad roster fetcher from API-Football (primary) and Football-Data.org (fallback) with 7-day cache TTL.
- **Talks to:** imported_by: scripts/pipeline/run_full_pipeline.py; imports: config/settings.py (DATA_DIR), config/team_names.py (TEAM_NAME_MAP), scraper/lineup_fetcher.py (normalize_player_name, standardize_api_team_name), requests (optional)
- **Quality signals:** 80+ LOC (partial read), SquadFetcher class, position mapping for API-Football/Football-Data.org, cache freshness check (_is_cache_fresh), 7-day TTL.

#### 🟢 `scraper/transfermarkt.py` — grade A · keep
- **Does:** Scrape player market values and transfer data from Transfermarkt HTML (fallback) after preferred kaggle/transfermarkt-datasets option.
- **Talks to:** imported_by: cli.py, features/build.py, scraper/injuries.py; imports: config/settings.py (DATA_DIR, HEADERS), pandas, requests, BeautifulSoup
- **Quality signals:** 100+ LOC (partial read), comprehensive league/team ID mappings (SERIE_A_TEAMS_TM, EPL_TEAMS_TM), HTML scraping with BeautifulSoup, per-team and per-player value fetching.

#### ⚫ `scraper/upcoming.py` — grade B · keep
- **Does:** Fetch upcoming Serie A fixtures for prediction using football-data.co.uk CSV source.
- **Talks to:** imported_by: none (scraped_by cli.py internally); imports: config/settings.py, config/team_names.py (normalize_team), scraper/fixtures.py (_make_match_id), storage/paths.py (PARSED_DIR), pandas, requests
- **Quality signals:** 80+ LOC (partial read), UpcomingMatch dataclass, fetch_fixtures_from_football_data() function, filters to unplayed matches.

#### 🟢 `scraper/weather.py` — grade A · keep
- **Does:** Fetch historical weather data from Open-Meteo API (free, no key) for match venues using city coords; supports Serie A and EPL.
- **Talks to:** imported_by: cli.py, scripts/pipeline/refresh_weekly_data.py; imports: config/settings.py (DATA_DIR), pandas, requests
- **Quality signals:** 80+ LOC (partial read), static VENUE_COORDS mapping for 30+ cities (Serie A + EPL + historical teams), archive-api.open-meteo.com endpoint, cached at weather.parquet.

#### 🟢 `scraper/wiki_transfers.py` — grade B · keep
- **Does:** Second, independent transfer source. `scrape_wiki_transfers(season)` reads Wikipedia's Italian transfer list pages (`_WIKI_PAGES`: the summer 2026 and winter 2025-26 pages) with requests and BeautifulSoup, keeps rows that touch a Serie A club (`_SERIE_A_WIKI`), derives the window from each row's date and writes `wiki_transfers_<season>.parquet`. `enrich_transfers_with_wiki(season)` joins `transfer_date`, `date_window` and `n_sources` onto `transfers_<season>.parquet` by normalised player name and rewrites that Transfermarkt file in place (loan-return rows get no date). Display and data-quality only.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`). imported_by: `scripts/data/refresh_transfers.py` (inside the transfer window only). The wiki parquet is also read by `scripts/fantacalcio/import_rosters.py` and `scripts/fantacalcio/build_auction_board.py`.
- **Liveness / State:** live through `refresh_transfers` (launchd `transfer-refresh`), but dormant while the window is closed, and no `wiki_transfers_*.parquet` is on disk as of 2026-12-05. Source is Wikipedia; CLAUDE.md does not list it among the refused sources, and it is not confirmed from disk that it still answers. Keeps its output beside the Transfermarkt files in `data/external/transfermarkt/`.
- **Quality signals:** `tests/test_transfer_multisource.py` (rowspan date carry, promoted clubs kept, fee, date and window helpers on a specimen) and `tests/test_transfer_refresh_window.py`. Pitfall: `_WIKI_PAGES` has only the 2026-2027 key, so any other season returns an empty frame with a warning, and `_SERIE_A_WIKI` is a season literal. Both parquet writes are plain `to_parquet`, and the enrichment overwrites the spine file non-atomically.

#### 🟢 `scraper/fotmob.py` — grade A · keep
- **Does:** FotMob adapter: `/api/data/matches?date=` (day listing, leagues 55/47) and `/api/data/matchDetails?matchId=` behind one breaker (403 / 429 / connect → 10 min); raw payload saved; PURE parsers into the `player_match_stats` / `match_team_stats` (3 periods) / `all_shots_with_xg` / `shotmap_stats` vocabularies, absent stat = None, zero shots derived from the player's own (complete) shot map.
- **Talks to:** `config.team_names.normalize_team` + `FOTMOB_TEAM_ALIASES`, `curl_cffi`. imported_by: `scripts/data/match_record_chain.py`.
- **To change a stat mapping, the file is this one (`player_rows`, `team_stats_rows`, `shot_rows`).** Coordinates: metres on 105×68 with the attacked goal at x=105 → Sofascore percent-from-goal-line.
- **Quality signals:** 11 tests on trimmed live specimens (`tests/fixtures/fotmob_*.json`, Fiorentina–Torino and Man City–Coventry 2026-09-05; `tests/test_fotmob.py`).
- ⚠️ Unofficial site API, terms forbid scraping, a signed `x-mas` header was required for a while in 2024 — a rung of the chain, never the spine.

### `parser/` — 8 files

> **2026-09-04:** `match_page.py`, `scorebox.py`, `team_stats.py` and the `storage/raw.py` / `storage/structured.py` spine they fed were deleted (only `cli.py parse`/`run-all` reached them; registry frozen Feb-2026; transport Turnstile-blocked). The remaining leaf parsers are consumed by `scripts/data/parse_all_*.py` (weekly-data-refresh) and `scripts/data/scrape_epl_match_reports.py`, not by anything in `parser/` itself. `monitoring/` and `scripts/pipeline/run_monitoring.py` were deleted the same day: its retrainer trained nothing and its validator scored random predictions.
>
> **2026-12-05:** the `scripts/data/parse_all_*.py` parsers named above were deleted with the weekly FBref schedule (every FBref source refuses this machine). The leaf parsers `events`, `goalkeeper_stats`, `lineups` and `shots` now have no importer at all; `html_utils` is imported by `scraper/fixtures.py`, the three remaining parsers and `scripts/data/scrape_epl_match_reports.py`.

#### ⚫ `parser/__init__.py` — grade A · keep
- **Does:** Package initialization file (empty).
- **Talks to:** Not imported anywhere; does not import anything.
- **Quality signals:** Empty file, valid Python package marker. No code to evaluate.

#### ⚫ `parser/events.py` — grade A · keep
- **Does:** Extracts match events (goals, cards, substitutions, penalties, own goals) from FBref scorebox HTML.
- **Talks to:** Imported by: none. Imports: config/team_names.py (normalize_team), models/schemas.py (MatchEvent).
- **Quality signals:** 154 LOC with full type hints and docstrings. Robust minute parsing with regex fallback for unicode variants (', ', 0027, 2032). Handles multiple event types (goal, penalty, own_goal, yellow_card, red_card, substitution) with icon class inspection. Utility function _minute_sort_key for ordering. No dead branches.

#### ⚫ `parser/goalkeeper_stats.py` — grade A · keep
- **Does:** Extracts goalkeeper statistics per team from FBref keeper_stats_{team_hash} table.
- **Talks to:** Imported by: none. Imports: parser/html_utils.py (find_table, table_to_dataframe).
- **Quality signals:** 50 LOC with clear type hints. Single focused function that filters empty rows, inserts context columns (match_id, team, is_home), and returns records. Handles missing tables gracefully with debug logging.

#### ⚫ `parser/html_parser.py` — grade D · **delete**
- **Does:** Legacy HTML parsing functions for FBref fixtures, player stats, and match reports using pd.read_html and BeautifulSoup.
- **Talks to:** Not imported anywhere (imported_by: []). Imports: argparse, logging, re, pathlib, pandas, bs4.
- **Quality signals:** 406 LOC with type hints and docstrings, but: (1) not imported by any active code; (2) Pyright reports multiple unresolved import errors (pandas, bs4) and attribute access issues on NavigableString (lines 136, 195, 202, 226); (3) duplicates functionality already present in match_page.py, events.py, lineups.py, etc.; (4) has an __main__ CLI entry point (lines 383-405) suggesting standalone operation, but not reachable from cli.py.
- **Verdict reason:** Replaced by modular parsers in match_page.py and specialty modules. Zero importers. Type errors indicate it's not maintained. The __main__ entry suggests it was a one-shot backfill tool; no evidence of ongoing use.

#### 🟢 `parser/html_utils.py` — grade A · keep
- **Does:** Shared BeautifulSoup utility functions for extracting data from FBref HTML tables using data-stat attributes and safe type conversion.
- **Talks to:** Imported by: parser/goalkeeper_stats.py, parser/player_stats.py, parser/shots.py, scraper/fixtures.py, scripts/data/scrape_epl_match_reports.py. Imports: none.
- **Quality signals:** Well-documented functions with type hints. 136 LOC of clear, reusable extraction logic. Handles edge cases (csk sort keys, multi-row headers, empty tables). Properly separates concerns (get_soup, find_table, table_to_dataframe as layered abstractions).

#### ⚫ `parser/lineups.py` — grade B · edit
- **Does:** Extracts team lineups (formation, starters, bench) from FBref div.lineup elements.
- **Talks to:** Imported by: none. Imports: config/team_names.py (normalize_team), models/schemas.py (LineupInfo).
- **Quality signals:** 148 LOC with type hints. Complex formation regex (lines 43-45), player extraction fallbacks for <tr>, <li>, and <a> tags, bench detection with multiple language support (Substitutes, panchina). One minor issue: normalize_team is imported but never used in the module.
- **Verdict reason:** Working, but nothing imports it since 2026-12-05 (the FBref parse step was deleted); remove the unused import of normalize_team from config/team_names.py if it is kept.


#### ⚫ `parser/player_stats.py` — grade B · edit
- **Does:** Extracts and merges all 6 per-player stat tables (summary, passing, passing_types, defense, possession, misc) per team from FBref.
- **Talks to:** Imported by: scripts/data/scrape_epl_match_reports.py. Imports: parser/html_utils.py (find_table, table_to_dataframe).
- **Quality signals:** 101 LOC with type hints, clear TABLE_TYPES constant (lines 24-31). Handles missing summary table gracefully (line 69 warning). Column prefixing for non-summary tables (lines 72-78) avoids clashes. Left merge preserves summary structure. Pyright warns about unresolved pandas import (environment issue, not code issue). One minor: line 73 redundant replace (table_type already replaced in prefix).
- **Verdict reason:** Parser with solid merging logic, but its only importer is the retired EPL report scraper (`scripts/data/scrape_epl_match_reports.py`, itself reached by nothing). Minor: remove redundant .replace('_types', '_types') on line 73; just use table_type directly in prefix.


#### ⚫ `parser/shots.py` — grade A · keep
- **Does:** Extracts shot data (player, xG, outcome, body part, distance) from FBref shots_all table.
- **Talks to:** Imported by: none. Imports: config/team_names.py (normalize_team), parser/html_utils.py (find_table, table_to_dataframe).
- **Quality signals:** 49 LOC with clear type hints. Handles missing table gracefully. Normalizes team names for cross-team identification (line 45). Adds context columns (match_id, is_home_team_shot). Clean lambda expression for normalization.


### `features/` — 39 files

#### 🟢 `features/__init__.py` — grade A · keep
- **Does:** Empty package marker for the features module.
- **Talks to:** None — package initialization file with no imports or exports.
- **Quality signals:** Minimal and correct for its role as a package marker.

#### 🟢 `features/_utils.py` — grade B · keep
- **Does:** Shared utilities for feature modules: team name normalization, safe division, match ID bridging, and team merging logic.
- **Talks to:** Imported by: features/card_timing.py, features/match_patterns.py, features/referee.py, features/shot_level_xg.py, features/situational_xg.py. Provides functions like _safe_div(), norm_team(), build_id_bridge(), merge_side().
- **Quality signals:** Provides core utilities (safe division, team normalization, merge logic) that are used by 7 feature files. Well-named constants like SOFASCORE_TEAM_MAP. No apparent dead code or redundancy.

#### 🟢 `features/bankroll_manager.py` — grade A · keep
- **Does:** Betting system Phase 4.1 & 4.2: bankroll tracking with position sizing, drawdown limits, Kelly criterion stake calculation, and bet logging with P&L tracking.
- **Talks to:** Imports: config/settings.py. Imported by: scripts/analysis/performance_dashboard.py, scripts/prediction/predict_unified.py, scripts/utils/alert_system.py, tests/test_betting_logic.py, tests/test_edge_cases.py. Classes: BankrollManager, BettingTracker. Provides backward-compat functions: calculate_kelly_stake(), calculate_value(), load_history(), get_performance_stats().
- **Quality signals:** Comprehensive implementation: 2 main classes (BankrollManager, BettingTracker) with detailed docstrings, proper state management (JSON persistence), risk controls (drawdown limits, daily loss caps), Kelly fraction alignment (0.10) across tests. ~580 LOC with clear separation of concerns. Used by 5 importers (live and tests).

#### 🟢 `features/base.py` — grade B · keep
- **Does:** Baseline team match log construction from match-level data: pivots matches into team perspective with basic stats (goals, possession, shots).
- **Talks to:** Imports: storage/paths.py. Imported by: features/build.py. Functions: build_team_match_log(), _perspective(), _result().
- **Quality signals:** Foundation for team-level feature engineering; defines STAT_COLUMNS constant. Properly handles perspective transformation (home→team, away→opponent).

#### 🟢 `features/bookmaker_analysis.py` — grade B · keep
- **Does:** Analyzes sharp vs soft bookmaker divergence: compares Pinnacle (sharp) odds with market average to identify where smart money disagrees, Phase 2 market intelligence.
- **Talks to:** Imports: config/settings.py. Imported by: scripts/pipeline/run_full_pipeline.py, scripts/prediction/generate_epl_supplementary.py. Classes: BookmakerAnalyzer. Functions: run_bookmaker_analysis().
- **Quality signals:** Implements divergence analysis between SHARP_BOOKMAKERS (Pinnacle) and SOFT_BOOKMAKERS (market). Vig-free conversion logic. Used in 2 pipeline scripts.

#### 🟢 `features/build.py` — grade A · keep
- **Does:** The feature pipeline: 38 steps, each with a source on this machine, run in dependency order and always from scratch (no step cache); validation and column cleanup at the end. 20 sourceless steps and their 19 modules were deleted 2026-12-05 after a cell-for-cell comparison of the frame (DATA_CATALOG.md section 2 has the measured step table).
- **Talks to:** Imports the feature modules its 38 steps call + config, scraper, storage modules. Imports also: config/leagues.py, config/managers.py, config/settings.py, scraper/odds.py, scraper/transfermarkt.py, storage/paths.py. Imported by: cli.py, ml/data.py, scripts/models/*.py (6 files), scripts/pipeline/*.py (2 files), tests/test_integration.py. Core classes: FeaturePipeline (with 43+ Step* plugin classes), BackfillManagersPlugin, BackfillRefereesPlugin. Functions: build_features(), build_upcoming_features(), get_ml_feature_columns().
- **Quality signals:** ~2300 LOC, 43 feature modules orchestrated into plugin chain. Sophisticated caching with fingerprinting (_cache_path, _source_fingerprint, _is_cache_valid). Proper leakage prevention with validation checks. Used by 11 importers (live and tests). Clear step ordering: base team log → rolling → home_away → strength → ... → final derived features.

#### 🟢 `features/card_timing.py` — grade B · keep
- **Does:** Card accumulation and timing patterns: tracks yellow/red card distributions by match phase to detect refereeing trends and tactical aggression.
- **Talks to:** Imports: config/settings.py, features/_utils.py. Imported by: features/build.py.
- **Quality signals:** Derives card timing and phase-based distribution; uses shared utilities.

#### 🟢 `features/congestion.py` — grade B · keep
- **Does:** Fixture congestion features: identifies midweek matches, short rest periods, and heavy scheduling windows using rolling time-based counts.
- **Talks to:** Imported by: features/build.py. No explicit imports from other features modules.
- **Quality signals:** Well-documented logic: midweek detection (Tue-Thu), rest_days thresholds, 15/30-day rolling match counts. Proper null-safety with pd.notna() checks. ~105 LOC.

#### 🟢 `features/creative_factors.py` — grade B · keep
- **Does:** Creative play indicators: assists, key passes, and creative pressure metrics that capture playmaking beyond shots/xG.
- **Talks to:** Imports: config/leagues.py. Imported by: features/build.py.
- **Quality signals:** League-aware feature engineering; uses config for league-specific parameters.

#### 🟢 `features/cross_market_analysis.py` — grade B · keep
- **Does:** Cross-market correlation detection: identifies signals by correlating h2h, totals, and spreads markets to detect offensive/defensive dominance, BTTS agreement.
- **Talks to:** Imports: config/settings.py. Imported by: scripts/pipeline/run_full_pipeline.py. Classes: CrossMarketAnalyzer. Reads from data/upcoming/odds_full.json, odds_movement.json.
- **Quality signals:** Specialized market analysis; reads live odds data. Implements _get_main_totals() helper. Used in pipeline.

#### 🟢 `features/derived.py` — grade B · keep
- **Does:** Derived team-level features: computes second-order stats from base features (e.g., streaks, win% by scoreline ranges).
- **Talks to:** Imported by: features/build.py. No explicit external imports.
- **Quality signals:** Post-pivot second-order feature engineering.

#### 🟢 `features/draw_detection.py` — grade B · keep
- **Does:** Draw outcome detection: models probability of draw using team balance metrics, historical draw rates, and draw indicators.
- **Talks to:** Imports: config/settings.py. Imported by: features/prediction_calibration.py, scripts/prediction/ensemble_prediction_engine.py. Classes: DrawDetector. Functions: get_draw_detector().
- **Quality signals:** Specialized draw prediction component; constant DRAW_INDICATORS; used in 2 prediction modules.

#### 🟢 `features/enhanced_momentum.py` — grade B · keep
- **Does:** Advanced momentum metrics: big win momentum, comeback patterns, late goal trends, pressure response, scoring patterns with time-decay weighting.
- **Talks to:** Imported by: features/build.py, scripts/prediction/ensemble_prediction_engine.py. Functions: add_momentum_features(), compute_big_win_momentum(), compute_comeback_momentum(), compute_late_goal_trend(), compute_pressure_response(), add_enhanced_momentum_features(), compute_momentum_composite().
- **Quality signals:** Specialized momentum detection; 9 functions cover different momentum aspects (big wins, comebacks, late goals, pressure response). Used in build.py and ensemble prediction.

#### 🟢 `features/espn_features.py` — grade A · keep
- **Does:** The `es_*` feature block, built only from the ESPN match record. `add_espn_features(matches)` returns the frame with three families added (any earlier `es_` columns are dropped first, so a second run replaces rather than stacks): form (`*_es_<stat>_<window>`, mean of the side's last 5 and 15 league matches for what it produced and conceded: xG, shots, clear chances, set-piece xG and the like), ratings (`es_rt_*`, an attack and a defence rating per club in xG updated after each match, with the learning rate and summer carry-over chosen walk-forward by `choose_rating_params`) and squad (`*_es_sq_*`, each player's per-90 output over his last 20 appearances for any club, weighted by minutes in the side's last five matches). Reads `data/external/espn/matches.parquet`, `data/external/sofascore/all_shots_with_xg.parquet`, `data/external/sofascore/player_match_stats.parquet` and `data/external/espn/players.parquet` (birth date); writes nothing. A frame the record cannot describe comes back unchanged with a warning, a row it cannot join gets NaN.
- **Talks to:** imports `config.settings` (`DATA_DIR`), numpy, pandas. imported_by: `features/build.py` (`Step44EspnRecord`, step name `espn_record`, non-critical; imported under a try/except ImportError that skips the step).
- **Liveness / State:** Live: `features/build.py` runs it in every feature build (`python cli.py features`, the morning/evening and matchday rebuilds, `weekly_retrain`). Stateless.
- **To change:** which stats are rolled, edit `_CORE`, `_STYLE_BOTH`, `_STYLE_OWN` and `team_match_stats`; the windows are `WINDOWS`, the rating grid `RATING_K` / `RATING_CARRY`, the squad logic `squad_features`.
- **Quality signals:** `tests/test_espn_features.py`, on a synthetic four-season league written as the three input tables, with leak tests by sabotage (a match's own row must not move when its figures change), same-day, reorder, relegation and new-club cases, and an unplayed fixture getting the row it will have once played. A match is kept out of its own history by ESPN event id, not by date.

#### 🟢 `features/european_congestion.py` — grade B · keep
- **Does:** Fixture congestion outside the league, per side: UEFA and Coppa Italia / Supercoppa matches in the 7 and 14 days before the row (`[date - N, date)`, the match's own day never counted), `days_since_european` (inside the row's season), and league + cup congestion over both windows (14 columns, `COLUMNS` in frame order). A tie still to play counts like a played one, so a fixture row is served as it will be trained. A club whose calendar for the row's season is not on file gets all seven BLANK, never 0 (`load_calendar_coverage`).
- **Talks to:** reads `data/parsed/{european_matches,coppa_italia_matches,club_calendars}.json`, all three written by `scripts/data/build_espn_record.py` from the ESPN club calendars. imported_by: `features/build.py` (step `european_congestion`), `scripts/pipeline/health_check.py` (`load_calendars`, in `check_club_calendars`), `tests/simulator/test_european_congestion.py`.
- **To change:** which competitions count as a cup is `_DOMESTIC_CUPS` and `cup_matches` in `build_espn_record`; the windows are `WINDOWS` here. A new column goes into `COLUMNS` (order matters: the frame's copy-dedup keeps the earlier of two equal columns).
- **Quality signals:** `tests/simulator/test_european_congestion.py` (10 tests). Rewritten 2026-12-05: until then only the current season's calendars had ever been fetched and every earlier row said 0, real when served and zero when trained.

#### 🟢 `features/formation_analysis.py` — grade B · keep
- **Does:** Formation and system analysis: detects team formations, computes formation stability, and formation matchup compatibility.
- **Talks to:** Imports: config/settings.py, storage/paths.py. Imported by: features/build.py, scripts/prediction/ensemble_prediction_engine.py.
- **Quality signals:** Formation-specific analysis; used in 2 contexts.

#### 🟢 `features/goal_features.py` — grade A · keep
- **Does:** Goal volume prediction features: xG totals, attack-defense mismatch, BTTS probability, Poisson analytical priors, scoring variance, and derby suppression.
- **Talks to:** Imported by: features/build.py. Functions: add_goal_features(). ~186 LOC.
- **Quality signals:** Well-documented 20 feature additions: volume predictors (total_xg_expected, combined goals), BTTS predictors (scoring_rate_5, conceding_rate_5, btts_probability_naive), Poisson priors (poisson_over_*, poisson_btts), matchup context (h2h_goals_vs_avg, clean_sheet_matchup, derby_goal_suppression). Proper null-safety with fillna() defaults. Clear logging of feature counts. No dead code.

#### 🟢 `features/h2h.py` — grade A · keep
- **Does:** Head-to-head feature computation: aggregates prior meetings between teams with capping (MAX_H2H_MEETINGS=7), recency weighting, and recent-5 win rates.
- **Talks to:** Imported by: features/build.py. Constants: MAX_H2H_MEETINGS (set to 7 to prevent drift). Functions: add_h2h_features(). ~177 LOC.
- **Quality signals:** Sophisticated H2H feature set: 13 columns (h2h_matches_played, h2h_home_wins, h2h_draws, h2h_goals_avg, h2h_home_win_rate, h2h_last_result, h2h_weighted_home_win_rate, h2h_recent_5_win_rate, h2h_recent_3_total_goals). Exponential recency decay (DECAY_RATE=0.3). Proper reverse-perspective normalization for swapped fixtures. Comment explains capping to prevent CV drift. No dead code.

#### 🟢 `features/home_away.py` — grade B · keep
- **Does:** Home/away split stats: separates performance into home and away contexts with rolling averages for both venues.
- **Talks to:** Imports: config/settings.py. Imported by: features/build.py.
- **Quality signals:** Venue-specific rolling stats; uses config.

#### 🟢 `features/league_position.py` — grade A · keep
- **Does:** League standing and motivation features: computes current standings (position, points, GD) at each match with no leakage, plus motivation indicators (relegation zone, CL zone, title race).
- **Talks to:** Imported by: features/build.py. Functions: add_league_position_features(), _compute_standings(). ~184 LOC.
- **Quality signals:** Comprehensive standings computation: 13+ features per team (position, points, GD, goals_for, wins, draws, losses, motivation zones). Proper cumulative update logic that computes standings BEFORE each match (prevents leakage). League-aware grouping (by season+league). Position momentum (last 5 matches) and position_momentum_diff. No dead code.

#### 🟢 `features/lineup_stats.py` — grade B · keep
- **Does:** Lineup strength assessment from team composition: player quality aggregation, availability status, squad freshness.
- **Talks to:** Imports: config/settings.py, storage/paths.py. Imported by: scripts/models/btts_corners_model.py, scripts/models/cards_model.py.
- **Quality signals:** Used by 2 specialized models; reads from storage paths.

#### 🟢 `features/manager.py` — grade A · keep
- **Does:** The ten manager columns: matches and days in charge, changed / new flags, and the two managers' record against each other, all as of the row's own day (rewritten 2026-12-05: the head-to-head used to be frozen at a pair's first meeting).
- **Talks to:** Imported by: features/build.py (`Step22Manager`). Imports config/managers.py (`manager_spell` for the appointment date). One function, `add_manager_features()`; `MANAGER_COLUMNS` lists what it writes.
- **To change a manager column:** here; definitions in DATA_CATALOG.md 11.17; the trainer's blank rule for them is `ml/data.py::_is_manager_feature`. Tests: tests/test_manager_features.py.

#### 🟢 `features/market_intelligence.py` — grade B · keep
- **Does:** Market intelligence aggregation: unifies signals from bookmaker analysis, odds movement, and cross-market correlations into composite score.
- **Talks to:** Imports: config/settings.py. Imported by: scripts/pipeline/run_full_pipeline.py, scripts/prediction/ensemble_prediction_engine.py. Classes: MarketIntelligence. Reads from data/upcoming/bookmaker_analysis.json, odds_movement.json, cross_market_signals.json.
- **Quality signals:** Aggregates 3 upstream market signals; used in 2 contexts (pipeline and ensemble).

#### 🟢 `features/match_patterns.py` — grade B · keep
- **Does:** Match pattern detection: identifies recurring team patterns (high-scoring, defensive, comeback-prone) using statistical clustering.
- **Talks to:** Imported by: features/build.py.
- **Quality signals:** Pattern detection module; actively imported.

#### 🟢 `features/odds_features.py` — grade A · keep
- **Does:** Odds-derived features: sharp-soft divergence, best-available probabilities, market-implied goal totals, line velocity (opening → closing odds movement), steam move flags.
- **Talks to:** Imported by: features/build.py. Functions: add_odds_derived_features(). ~165 LOC.
- **Quality signals:** Comprehensive odds feature engineering: 14+ features including sharp-soft divergence (Pinnacle - market), best probabilities (Pinnacle coalescing to market), implied goal total, odds consistency (sharp vs soft agreement), line velocity for 1X2 and O/U markets, steam move flags (>3% implied prob shift). Proper NaN-safety. Well-structured with clear feature categories. No dead code.

#### 🟢 `features/player_xg_model.py` — grade A · keep
- **Does:** Player-level xG modeling Phase 2: builds individual player xG/90 profiles, tracks recent form with exponential recency weighting, models key player absence impact.
- **Talks to:** Imports: config/settings.py, config/team_names.py, scraper/lineup_fetcher.py, storage/paths.py. Imported by: scraper/lineup_fetcher.py, scripts/analysis/backtest_multimarket.py, scripts/prediction/ensemble_prediction_engine.py. Classes: PlayerXGProfile (~115 lines with properties xg_per_90, xa_per_90, xg_xa_per_90, recent_form_xg). Functions: _load_player_profiles(), _get_team_profiles(), _infer_position(), get_player_importance(). ~100+ LOC.
- **Quality signals:** Sophisticated player modeling: PlayerXGProfile class with 11+ tracked attributes (player_name, team, position, matches_played, total_xg, total_xa, total_goals, total_assists, recent_matches). xG/90 and xA/90 properties with minute-based normalization. recent_form_xg with exponential decay weights (most recent=weight 5, then 4,3,2,1). Proper handling of edge cases (< 90 min = return career avg; < 3 recent = revert to xg_per_90). Used in 3 importers (lineup_fetcher, backtest, ensemble).

#### 🟢 `features/prediction_calibration.py` — grade A · keep
- **Does:** The last step of the 1X2 blend: the draw detector's adjustment (a model with its own gate), then the pick (highest probability) and its confidence band, plus the named weight profiles (`BETTING_STRATEGIES`). It applies NO other shift: `LiveBiasCorrector` (5 points off every home win, read from the dashboard's fair-odds ledger) and `HomeAdvantageCalibrator` (typed scaling factors) were deleted 2026-12-05. To change what happens to the blended 1X2 before it is served, edit `CalibrationPipeline.calibrate_prediction`.
- **Talks to:** Imports: features/draw_detection.py (lazy). Imported by: scripts/prediction/ensemble_prediction_engine.py. Classes: PredictionCalibrator, CalibrationPipeline. Functions: get_calibration_pipeline(), list_strategies(). Constant: BETTING_STRATEGIES.
- **Quality signals:** `tests/test_prediction_confidence_matches_pick.py` holds the two rules: the confidence is the pick's own probability, and with no draw detector what goes in comes out.

#### 🟢 `features/referee.py` — grade B · keep
- **Does:** Referee performance features: card distributions by referee, home bias indicators, VAR decision impact.
- **Talks to:** Imports: storage/paths.py. Imported by: features/build.py, scripts/prediction/referee_integration.py.
- **Quality signals:** Referee-specific features; used in 2 contexts.

#### 🟢 `features/rest_days.py` — grade A · keep
- **Does:** Rest days computation: calculates days since last match within season, capped at MAX_REST_DAYS=21, with congestion flags.
- **Talks to:** Imported by: features/build.py. Functions: add_rest_days(), pivot_rest_to_match(). Constants: MAX_REST_DAYS=21. ~62 LOC.
- **Quality signals:** Simple but critical feature: rest_days (computed via .diff().dt.days), capped at 21 to exclude summer breaks/COVID gaps, is_congested flag (rest <= 3). Proper season grouping (prevents cross-season rest computation). Comment explains reasoning for MAX_REST_DAYS cap. Two functions: team-level (add_rest_days) and match-level pivot (pivot_rest_to_match).

#### 🟢 `features/rolling.py` — grade A · keep
- **Does:** Rolling average features: computes sliding-window statistics (goals, xG, possession, etc.) over configurable windows with proper leakage prevention via shift(1).
- **Talks to:** Imports: config/settings.py. Imported by: features/build.py. Functions: add_rolling_features(). Constants: ROLLING_STATS (14 stats: goals_scored through red_cards).
- **Quality signals:** Core rolling stats: 14 statistics across configurable windows (from config.settings.ROLLING_WINDOWS). Uses .shift(1).rolling() pattern to prevent data leakage (current match never included in its own features). Season-aware grouping prevents rolling averages bleeding across seasons. ROLLING_STATS constant clearly documents available stats.

#### 🟢 `features/sentiment_analysis.py` — grade B · keep
- **Does:** Pre-match sentiment analysis Phase 4: keyword-based scoring for injury news, team morale, motivation signals, public perception.
- **Talks to:** Imports: config/settings.py. Imported by: scripts/prediction/ensemble_prediction_engine.py. Functions: add_sentiment_features(). Constants: POSITIVE_KEYWORDS, NEGATIVE_KEYWORDS (with tuples of category + impact weight).
- **Quality signals:** Keyword-based sentiment: POSITIVE_KEYWORDS dict with entries like {"strong": ("high confidence", 0.1), "recovered": ("positive injury news", 0.06)}. Covers injury sentiment, morale, motivation, and public perception. ~60+ LOC of keyword definitions.

#### 🟢 `features/shot_level_xg.py` — grade B · keep
- **Does:** Shot-level xG feature extraction: shot location distribution, high-value shots, efficiency metrics per shot type.
- **Talks to:** Imported by: features/build.py, tests/simulator/test_shot_level_xg.py.
- **Quality signals:** Shot-level analysis; has associated test.

#### 🟢 `features/situational_xg.py` — grade B · keep
- **Does:** Situational xG analysis: breaks down xG by game state (score margin, phase of match, pressure level).
- **Talks to:** Imported by: features/build.py, tests/simulator/test_situational_xg.py.
- **Quality signals:** Situation-based xG decomposition; has associated test.

#### 🟢 `features/strength.py` — grade A · keep
- **Does:** Attack/defense strength ratings (Dixon-Coles Poisson) and Elo ratings: attack_strength = team_avg_goals / league_avg_goals, with ELO_K=20, ELO_HOME_ADV=100, season reversion at 75% old + 25% mean.
- **Talks to:** Imported by: features/build.py. Functions: add_strength_ratings(), add_elo_ratings(), _compute_elo_for_group(). Constants: ELO_K=20, ELO_HOME_ADV=100, ELO_INITIAL=1500, ELO_REVERT=0.75, ELO_PROMOTED=1400.
- **Quality signals:** Sophisticated Elo and strength rating: attack_strength (team goals / league goals), defense_strength (team conceded / league conceded), with xG variants. Elo computation with season boundaries (new teams start at ELO_PROMOTED=1400, existing teams revert 25% toward mean). K-value adjusts early in season (K=40 for 0-5 matches, K=30 for 5-15, K=20 after). League-aware when league column present. ~187 LOC with proper edge case handling.

#### 🟢 `features/suspensions.py` — grade B · keep
- **Does:** Player suspensions tracking: identifies banned players and computes aggregated suspension impact.
- **Talks to:** Imports: storage/paths.py. Imported by: features/build.py.
- **Quality signals:** Suspension impact tracking; reads from storage.

#### 🟢 `features/transfer_impact_analysis.py` — grade B · keep
- **Does:** Transfer window impact: tracks squad turnover, new signing integration time, squad stability metrics.
- **Talks to:** Imports: config/settings.py. Imported by: features/build.py.
- **Quality signals:** Transfer-based squad change tracking; uses config.

#### 🟢 `features/value_betting.py` — grade A · keep
- **Does:** Value betting detection: Kelly criterion optimization, EV calculation, value betting pipeline for model outputs.
- **Talks to:** Imports: config/settings.py. Imported by: scripts/prediction/predict_unified.py. Classes: KellyCriterion, ValueBettingDetector, EVCalculator, ValueBettingPipeline. Functions: get_value_pipeline(). ~100+ LOC of implementation.
- **Quality signals:** Value betting infrastructure: 4 classes covering Kelly optimization, EV detection, and pipeline orchestration. Proper betting logic (EV = (prob * odds) - 1). Used in predict_unified.py pipeline.

#### 🟢 `features/venue.py` — grade A · keep
- **Does:** Venue features: stadium-specific effects (travel distance, altitude, capacity) with haversine distance calculation and all-league stadium database.
- **Talks to:** Imported by: features/build.py, scripts/prediction/ensemble_prediction_engine.py. Functions: haversine_distance(), get_travel_distance(), get_altitude_difference(), get_stadium_capacity(), add_venue_features(). Constants: SERIE_A_STADIUMS, EPL_STADIUMS, LA_LIGA_STADIUMS, BUNDESLIGA_STADIUMS, LIGUE_1_STADIUMS, ALL_STADIUMS.
- **Quality signals:** Comprehensive venue data: haversine distance for travel calculations, altitude differences, stadium capacities for 5 leagues. Constants define stadium databases (SERIE_A_STADIUMS, etc.). Used in 2 contexts (build, ensemble). Proper geographic calculations.

#### 🟢 `features/xg_trends.py` — grade B · keep
- **Does:** xG trend analysis: rolling xG momentum, directional trends (increasing/decreasing efficiency), xG regression detection.
- **Talks to:** Imports: config/settings.py. Imported by: features/build.py.
- **Quality signals:** xG trend detection; uses config.

### `ml/` — 17 files

#### 🟢 `ml/__init__.py` — grade A · keep
- **Does:** Empty module initializer (no content, single blank line)
- **Talks to:** None — this is a standalone marker file
- **Quality signals:** Minimal by design; empty __init__.py is standard Python package practice. No bugs possible.

#### 🟢 `ml/calibration.py` — grade A · keep
- **Does:** Probability calibration pipeline: ProbabilityCalibrator (Platt scaling), TemperatureScaler (uniform temperature scaling), PerClassTemperatureScaler (class-specific temperature), and AutoCalibrator (wrapper selecting best method via cross-validation)
- **Talks to:** IMPORTED BY ml/ensemble.py, ml/training.py. IMPORTS ml/config.py, ml/data.py, ml/evaluation.py, ml/tuning.py, config/settings.py. fit_calibrator_from_cv() and class constructors are the main entry points.
- **Quality signals:** 4 well-documented classes with full docstrings; Platt scaling via LogisticRegression, temperature via sklearn.isotonic.IsotonicRegression; fit_calibrator_from_cv uses walk-forward CV to avoid leakage; returns ECE/log_loss metrics; proper handling of edge cases (single class, no NaN). Type hints throughout. ~400 lines.

#### 🟢 `ml/config.py` — grade A · keep
- **Does:** Centralized configuration constants and dataclass definitions for the entire ML pipeline: label mappings, hyperparameters, feature selection thresholds, and model type definitions
- **Talks to:** Imported by: cli.py, ml/calibration.py, ml/data.py, ml/ensemble.py, ml/evaluation.py, ml/feature_selection.py, ml/models.py, ml/persistence.py, ml/training.py, ml/tuning.py, scripts/analysis/backtest_net_squad_delta.py, scripts/analysis/high_confidence_analyzer.py, scripts/models/optimize_unified.py, scripts/models/retrain_no_odds_catboost.py, scripts/models/train_league.py, scripts/models/train_no_odds.py, scripts/models/train_over_under.py, scripts/models/train_unified.py. No imports of other ml/ modules — purely definitional.
- **Quality signals:** Well-organized: LABEL_MAP, RESULT_COL, MODEL_TYPES as module-level constants; ModelConfig/ValidationConfig/etc. as @dataclass with detailed docstrings. drop_meta() utility function. ODDS_COLUMN_PATTERNS list with 16 odds feature categories. Comprehensive comments explaining rationale (e.g., ODDS_META_KEEP section). Type hints on all dataclass fields. ~180 lines, no dead code.

#### 🟢 `ml/correction_layer.py` — grade A · keep
- **Does:** Post-ensemble probability calibration via two mechanisms: StaticCorrector (logistic regression on OOF predictions with context features) and RollingCorrector (EMA of prediction errors bucketed by confidence band). Unified CorrectionLayer orchestrates both.
- **Talks to:** IMPORTED BY ml/training.py, scripts/betting/auto_settle.py, scripts/pipeline/scheduler.py, scripts/prediction/ensemble_prediction_engine.py. IMPORTS config/settings.py. Core classes: StaticCorrector, RollingCorrector, CorrectionLayer. Ledger functions: append_to_ledger(), read_ledger().
- **Quality signals:** Sophisticated dual-mechanism design: StaticCorrector uses sklearn.linear_model.LogisticRegression with inner CV for C selection; RollingCorrector tracks EMA per bucket (predicted_class × confidence_band); CorrectionLayer unifies both with save/load/correct APIs. Extensive docstrings; proper handling of leakage (walk-forward CV), edge cases (missing context, NaN), and graceful fallbacks (passthrough if model fails). ~775 lines with detailed comments on design rationale.

#### 🟢 `ml/data.py` — grade A · keep
- **Does:** Data loading and time-series splitting: DataLoader class encapsulates parquet reading with smart imputation (feature-type-specific strategies), TimeSeriesSplitter provides walk-forward splits with optional purge for lookahead bias
- **Talks to:** Imported by: cli.py, ml/calibration.py, ml/ensemble.py, ml/feature_selection.py, ml/training.py, ml/tuning.py, scripts/models/retrain_no_odds_catboost.py, scripts/models/train_league.py, scripts/models/train_no_odds.py, scripts/models/train_over_under.py, scripts/models/train_unified.py, scripts/pipeline/health_check.py, scripts/pipeline/weekly_retrain.py, scripts/prediction/ensemble_prediction_engine.py. Imports: features/build.py (get_ml_feature_columns), ml/config.py (CLASS_LABELS, FeatureConfig, MATCH_DATE_COL, ODDS_COLUMN_PATTERNS, RESULT_COL, SEASON_COL, ValidationConfig). Classes: DataLoader, TimeSeriesSplitter. Helper functions: _is_rolling_feature(), _is_h2h_feature(), ..., _smart_impute(), _add_availability_flags(), _latest_season().
- **Quality signals:** Well-designed DataLoader with feature-aware imputation strategies (rolling→0, h2h→default, odds→-1, etc.). TimeSeriesSplitter prevents data leakage via _purge_lookahead_matches (removes matches too close to test date). Smart imputation helpers categorize features (rolling, h2h, elo, odds, player aggregates, etc.) with 17 classification functions. Extensive logging. ~500 lines, no dead functions.

#### 🟢 `ml/draw_specialist.py` — grade A · keep
- **Does:** Specialized binary classifier for predicting draws: DrawSpecialist class trains on draw-specific features (elo_factor, strength_factor, h2h_draw_rate, etc.) and provides draw probability adjustment for ensemble, plus feature importance explanation
- **Talks to:** IMPORTED BY scripts/analysis/train_draw_specialist.py, scripts/models/train_draw_specialist_production.py. IMPORTS no ml/ modules. Classes: DrawPrediction (dataclass), DrawSpecialist. Main functions: compute_draw_specific_features(), train_draw_specialist().
- **Quality signals:** Focused design with 12 draw-specific feature computations (elo_factor via exponential decay, strength_factor, form_convergence, etc.). DrawSpecialist.fit() handles class imbalance via scale_pos_weight; supports CatBoost/XGBoost/sklearn fallback. predict_draw_proba() and adjust_ensemble_probs() provide clean APIs. get_draw_factors() explains per-match contributions. Full docstrings, type hints, logging. ~395 lines.

#### 🟢 `ml/ensemble.py` — grade A · keep
- **Does:** Ensemble model orchestration: WeightedAverageEnsemble combines fold models with learned blend weights; build_fold_models() trains component models (xgboost/lightgbm/catboost) per fold; evaluate_ensemble_cv() runs cross-validation with ensemble; _optimize_blend_weights() uses scipy.optimize for weight tuning
- **Talks to:** IMPORTED BY ml/training.py, scripts/analysis/backtest_multimarket.py, scripts/analysis/backtest_unified.py, scripts/models/train_league.py, scripts/pipeline/weekly_retrain.py, scripts/prediction/ensemble_prediction_engine.py. IMPORTS ml/calibration.py, ml/config.py, ml/data.py, ml/evaluation.py, ml/tuning.py, config/settings.py, storage/paths.py. Classes: WeightedAverageEnsemble. Functions: _normalize_probs(), _optimize_blend_weights(), evaluate_ensemble_cv(), build_fold_models(), load_fold_model().
- **Quality signals:** Sophisticated blend-weight optimization via scipy.optimize with constraints (weights sum to 1, bounds [0, 1]). WeightedAverageEnsemble supports soft voting and prediction. evaluate_ensemble_cv() uses walk-forward with proper metric computation (log_loss, ECE, Brier). build_fold_models() persists each fold model independently. Well-documented with extensive logging. ~450 lines.

#### 🟢 `ml/evaluation.py` — grade A · keep
- **Does:** Evaluation metrics computation: ranked_probability_score(), expected_calibration_error(), kelly_profit_simulation(); calibration_curve_data() builds binned calibration curves; compute_metrics_with_ci() wraps all metrics with confidence intervals and baseline comparison
- **Talks to:** IMPORTED BY cli.py, ml/calibration.py, ml/ensemble.py, ml/training.py, ml/walk_forward.py, scripts/analysis/backtest_unified.py, scripts/models/retrain_no_odds_catboost.py, scripts/models/train_league.py, scripts/models/train_no_odds.py. IMPORTS ml/config.py. Functions: ranked_probability_score(), expected_calibration_error(), kelly_profit_simulation(), calibration_curve_data(), compute_metrics_with_ci(), compute_baseline_metrics(), compute_metrics(), _multiclass_brier(), print_report().
- **Quality signals:** Comprehensive metrics suite: RPS (proper scoring rule), ECE (probability calibration), Brier (squared error), log_loss, accuracy, F1 per class. kelly_profit_simulation() computes expected growth via Kelly criterion. calibration_curve_data() bins predictions into 10 bins for confidence-accuracy plot. All functions well-documented with detailed docstrings. ~350 lines.

#### 🟢 `ml/feature_selection.py` — grade A · keep
- **Does:** Feature engineering and selection: identify_odds_columns() detects betting-odds-derived features; exclude_odds() removes them for training no-odds models; importance_based_selection() ranks features by tree model importance; correlation_pruning() removes collinear features; save_importance_history() logs feature importance over time
- **Talks to:** IMPORTED BY cli.py, ml/training.py, scripts/diagnostics (7 diagnostic scripts), scripts/models (9 training scripts). IMPORTS ml/config.py, ml/data.py, ml/tuning.py, config/settings.py. Functions: identify_odds_columns(), exclude_odds(), importance_based_selection(), correlation_pruning(), save_importance_history(), compare_importance().
- **Quality signals:** Well-structured feature engineering pipeline: identify_odds_columns() uses ODDS_COLUMN_PATTERNS from config; exclude_odds() handles both full exclusion and ODDS_META_KEEP subset; importance_based_selection() uses either tree feature_importances_ or permutation importance; correlation_pruning() uses Spearman for feature pairs. Extensive logging with feature counts at each step. ~250 lines.

#### 🟢 `ml/models.py` — grade A · keep
- **Does:** Model wrapper classes for different gradient boosting libraries: ModelWrapper base class, XGBoostModel, LightGBMModel, CatBoostModel each encapsulate library-specific training/prediction logic; get_model() factory returns appropriate wrapper; _chronological_val_split() prevents time-series leakage in validation splits
- **Talks to:** IMPORTED BY ml/persistence.py, ml/training.py, scripts/models/train_league.py, scripts/models/train_no_odds.py. IMPORTS ml/config.py. Classes: ModelWrapper (base), XGBoostModel, LightGBMModel, CatBoostModel. Functions: _chronological_val_split(), get_model(). Constant: _MODEL_REGISTRY.
- **Quality signals:** Clean abstraction over three gradient boosting libraries with unified API (fit, predict, predict_proba, get_feature_importance). Each subclass handles library-specific hyperparameters and early stopping. _chronological_val_split() ensures validation set is strictly after training set (no information leakage). ~250 lines with full docstrings and type hints.

#### 🟢 `ml/persistence.py` — grade A · keep
- **Does:** Model I/O: save_model() serializes trained models to disk with metadata (feature names, hyperparameters, metrics); load_model() deserializes and returns wrapper object; _timestamp() generates ISO timestamps for versioning
- **Talks to:** Imported by: cli.py, ml/training.py, scripts/models/train_league.py, scripts/models/train_no_odds.py. Imports: config/settings.py (MODELS_DIR, atomic_write_json), ml/config.py (MODEL_EXTENSIONS), ml/models.py (get_model). Functions: _timestamp(), save_model(), load_model().
- **Quality signals:** Clean serialization layer: save_model() uses joblib for models + JSON for metadata, preserving feature order and hyperparameters for reproducibility. load_model() handles different model types (xgboost/lightgbm/catboost) via _MODEL_REGISTRY lookup. Graceful error handling. ~100 lines, no dead code.

#### 🟢 `ml/poisson.py` — grade A · keep
- **Does:** Shared Poisson math utilities for match outcome prediction: poisson_1x2() converts xG to 1X2 probabilities via Poisson PMF enumeration; poisson_1x2_vec() batch version; market_implied_probs() extracts implied probabilities from Pinnacle odds; calculate_over_probability() computes P(goals > threshold); poisson_win_prob() wrapper returning dict with H/D/A keys
- **Talks to:** IMPORTED BY 17 files (scripts/analysis/backtest_unified.py, scripts/models (11 model scripts), tests/test_integration.py). IMPORTS scipy.stats.poisson, numpy. Pure utility functions — no ml/ imports. Functions: poisson_probability(), poisson_cumulative(), poisson_1x2(), poisson_1x2_vec(), market_implied_probs(), calculate_over_probability(), poisson_win_prob().
- **Quality signals:** Focused utility module with 7 functions covering Poisson calculations. Each function well-documented with examples; type hints throughout. poisson_1x2() handles edge cases (clamps xG, fallback to [0.4, 0.3, 0.3] if total=0). market_implied_probs() normalizes Pinnacle odds and handles missing values. ~140 lines, no unused functions.

#### 🟢 `ml/statistical_validation.py` — grade A · keep
- **Does:** Rigorous statistical validation of prediction claims: binomial_ci() computes exact Clopper-Pearson confidence intervals; binomial_test() tests vs base rate with significance; lift_with_significance() combines both; benjamini_hochberg() applies FDR correction for multiple comparisons; subgroup_analysis() breaks down accuracy by subgroup with proper statistics
- **Talks to:** IMPORTED BY ml/walk_forward.py, scripts/analysis/feedback_analyzer.py. IMPORTS scipy.stats (beta, binomtest). Functions: binomial_ci(), accuracy_with_ci(), binomial_test(), lift_with_significance(), benjamini_hochberg(), validate_multiple_claims(), subgroup_analysis(), get_reproducibility_metadata(), format_accuracy_claim(). Constants: MIN_SAMPLES_REPORT/RELIABLE/ROBUST, BASE_RATE_* per outcome.
- **Quality signals:** Sophisticated statistical toolkit: binomial_ci() uses beta quantiles (exact, not Normal approximation); binomial_test() proper two-sided test; BH FDR correction prevents false discovery; subgroup_analysis() enforces min_samples threshold (30 default) for reliability. format_accuracy_claim() outputs confidence intervals in readable format. get_reproducibility_metadata() logs git hash + package versions. ~400 lines, no dead functions.

#### 🟢 `ml/training.py` — grade A · keep
- **Does:** Main training orchestration: train_universal() and train_rich() train models on different feature sets; walk_forward_validate() runs cross-validation; train_optimized() applies hyperparameter tuning; _strip_meta() removes metadata columns for feeding to models
- **Talks to:** IMPORTED BY cli.py, scripts/models/retrain_no_odds_catboost.py, scripts/models/train_league.py, scripts/models/train_no_odds.py, scripts/models/train_unified.py, scripts/pipeline/weekly_retrain.py. IMPORTS ml/config.py, ml/correction_layer.py, ml/data.py, ml/ensemble.py, ml/evaluation.py, ml/feature_selection.py, ml/models.py, ml/persistence.py, ml/tuning.py, config/settings.py, storage/paths.py. Functions: _strip_meta(), walk_forward_validate(), train_universal(), train_rich(), train_optimized().
- **Quality signals:** High-level orchestration of entire training pipeline: train_universal()/train_rich() call walk_forward_validate(), ensemble.build_fold_models(), calibration.fit_calibrator(), correction_layer.train_static(), persistence.save_model(). walk_forward_validate() uses DataLoader.TimeSeriesSplitter for proper time-series CV. _strip_meta() removes season/_match_date/_league before feeding to models. Extensive logging. ~300 lines.

#### 🟢 `ml/tuning.py` — grade A · keep
- **Does:** Hyperparameter tuning via Optuna: tune_model() runs Bayesian optimization with walk-forward validation; _xgb_search_space(), _lgb_search_space(), _cb_search_space() define search spaces per library; _fit_with_early_stopping() wraps model training with early stopping; _walk_forward_score() computes validation log-loss
- **Talks to:** Imported by: ml/calibration.py, ml/ensemble.py, ml/feature_selection.py, ml/training.py, scripts/models/optimize_unified.py, scripts/models/retrain_no_odds_catboost.py, scripts/models/train_league.py, scripts/models/train_no_odds.py. Imports: ml/config.py (CLASS_INDICES, LABEL_MAP, ModelConfig, N_CLASSES, RANDOM_SEED, TuningConfig, ValidationConfig, drop_meta), ml/data.py (TimeSeriesSplitter). Functions: _compute_sample_weights(), _suggest_from_space(), _coupled_n_estimators(), _xgb_search_space(), _lgb_search_space(), _cb_search_space(), _build_model(), _fit_with_early_stopping(), _walk_forward_score(), tune_model(). Constant: SEARCH_SPACES.
- **Quality signals:** Sophisticated Optuna-based tuning: _xgb_search_space() defines ~10 xgboost hyperparameters (learning_rate, max_depth, subsample, etc.); similar for lightgbm/catboost. _coupled_n_estimators() scales n_estimators with learning_rate (slower LR = more trees). _compute_sample_weights() applies time decay for recent matches. tune_model() runs walk-forward CV for robust validation. ~350 lines.

#### 🟢 `ml/walk_forward.py` — grade A · keep
- **Does:** Walk-forward backtesting framework: walk_forward_split() partitions data into sequential train/test folds with optional purge for lookahead bias; evaluate_walk_forward() runs full WF evaluation; WalkForwardFold/WalkForwardResult dataclasses structure results; print_walk_forward_summary() formats output
- **Talks to:** IMPORTED BY scripts/analysis/backtest_unified.py. IMPORTS ml/evaluation.py, ml/statistical_validation.py, storage/paths.py. Classes: WalkForwardFold, WalkForwardResult. Functions: walk_forward_split(), walk_forward_matchweek_split(), evaluate_walk_forward(), print_walk_forward_summary(). Constant: DEFAULT_PURGE_MATCHWEEKS.
- **Quality signals:** Well-structured backtesting framework: walk_forward_split() creates sequential folds with optional purge (remove recent matches from training to prevent lookahead); walk_forward_matchweek_split() variant using matchweek boundaries. evaluate_walk_forward() runs full evaluation pipeline with per-fold metrics. WalkForwardResult aggregates metrics across folds. ~250 lines.

#### 🔧 `ml/walkforward_core.py` — grade A · keep
- **Does:** Walk-forward validation core: WalkForwardConfig configuration, FoldResult per-fold metrics, WalkForwardReport aggregation, _fit_one_fold() trains and evaluates a single fold, run_walkforward() orchestrates full walk-forward pipeline with isotonic calibration
- **Talks to:** IMPORTED BY scripts/diagnostics/paper_trade_draw_boost.py, scripts/diagnostics/validate_walkforward_core.py. IMPORTS no ml/ modules (self-contained). Classes: WalkForwardConfig, FoldResult, WalkForwardReport. Functions: detect_leakage(), fit_isotonic_calibrator(), apply_calibrator(), _ece_multiclass(), _brier_multiclass(), _logloss(), _fit_one_fold(), run_walkforward().
- **Quality signals:** Comprehensive walk-forward implementation: WalkForwardConfig captures all hyperparameters (min_train_seasons, min_test_samples, early_stopping_rounds). detect_leakage() flags if test set contains training data. fit_isotonic_calibrator() uses sklearn.isotonic.IsotonicRegression for per-fold calibration. _fit_one_fold() trains model, calibrates, evaluates on fold. run_walkforward() orchestrates full pipeline with proper cross-fold aggregation. ~400 lines.

### `models/` — 20 files

#### ⚫ `models/__init__.py` — grade F · **delete**
- **Does:** Empty package initializer file.
- **Talks to:** No imports or exports.
- **Quality signals:** Empty file (1 line), serves no purpose — package is not imported anywhere.
- **Verdict reason:** Empty __init__.py files with no exports are typically removed in modern Python packaging. Clients import from submodules directly (models.deep_learning, models.schemas, models.simulator.*).

#### 🟢 `models/deep_learning.py` — grade C · edit
- **Does:** Phase 5 neural network models: LSTM form predictor, Transformer attention model, Squad interaction model (GNN-inspired), DeepEnsemble meta-learner, MatchSequenceDataset, DeepModelTrainer, DeepPredictor. Conditional on torch availability.
- **Talks to:** imported by: scripts/analysis/calibration_analysis.py, scripts/models/train_unified.py, scripts/prediction/ensemble_prediction_engine.py. imports: config/settings.py.
- **Quality signals:** 1021 LOC, three neural network classes + trainer + predictor. Uses __future__ annotations, proper type hints (Dict, List, Optional, Tuple). 15+ errors from Pyright: missing torch/numpy imports (env issue), conditional nn/torch/F reference errors due to try-except TORCH_AVAILABLE guard (defensive but creates static analysis noise). One type error: MatchSequenceDataset.__init__ line 380 assigns None to List[str] parameter. DeepModelTrainer.__init__ line 526-527 assigns None to Path/str parameters. Core logic appears sound but type safety degraded by TORCH_AVAILABLE guard and optional parameter defaults.
- **Verdict reason:** Add type guards or use TYPE_CHECKING to suppress false Pyright errors from conditional torch imports. Fix type errors: pass non-None values to Path/str parameters in DeepModelTrainer.__init__ and MatchSequenceDataset.__init__. Consider __all__ export list.

#### 🟢 `models/schemas.py` — grade A · keep
- **Does:** Dataclass definitions for HTML-parsed match data: MatchMetadata, TeamStats, LineupInfo, MatchEvent, MatchData. Used by parser layer to hand off structured data.
- **Talks to:** imported by: parser/events.py, parser/lineups.py. No internal imports.
- **Quality signals:** Well-documented dataclasses (docstrings on each), uses __future__ annotations, from __future__ import, proper type hints (Optional, list[dict]). ~75 LOC, concise schema definition. No dead code or import errors. Stable and reusable across parser/storage.

#### ⚫ `models/simulator/__init__.py` — grade D · **delete**
- **Does:** Package initializer documenting the unified match simulator plan (references unified-simulator-plan-v3.md).
- **Talks to:** No imports or exports.
- **Quality signals:** 5 LOC docstring only. Documents intent but is not imported anywhere.
- **Verdict reason:** Empty package initializer. Documentation should live in a README or the referenced plan file, not in __init__.py.

#### ⚫ `models/simulator/backtests/__init__.py` — grade D · **delete**
- **Does:** Package initializer describing backtest harness interface: walk-forward by season, resolve odds, apply stake policies, emit per-market/threshold/source/policy reports with bootstrap CIs.
- **Talks to:** No imports or exports.
- **Quality signals:** 17 LOC docstring only. Helpful documentation of the backtest architecture but not imported anywhere.
- **Verdict reason:** Empty package initializer. The documented interface is defined in harness.py, not here. Move docstring to harness.py module docstring or a README.

#### 🧪 `models/simulator/backtests/harness.py` — grade B · keep
- **Does:** BacktestHarness orchestrates historical P&L backtests: walk-forwards by season, applies predictor, resolves odds via fallback chain, applies stake policies, returns BacktestReport with per-market/threshold/source ROI stats and bootstrap CIs.
- **Talks to:** imported by: tests/simulator/test_backtest_harness.py. imports: (none detected in fact card, but reads .report and .roi_bootstrap). Defines: BinaryMarket, MulticlassMarket, Predictor protocol, BacktestHarness class with run() method.
- **Quality signals:** 422 LOC, well-structured. Uses __future__ annotations, type hints (pd.DataFrame, np.ndarray). Two Pyright errors: missing numpy/pandas imports (env issue, not code quality). Docstrings on major methods. Orchestrates BinaryMarket, MulticlassMarket, odds resolution, stake policies. Test-only usage suggests live functionality is tested but not yet called from scripts/.

#### 🧪 `models/simulator/backtests/odds_fallback.py` — grade A · keep
- **Does:** Odds resolution fallback chain: tries Pinnacle closing -> market avg -> B365 -> opening. Tags each bet with source label for per-source ROI slicing to detect selection bias. Raises NoOddsAvailable if all sources missing.
- **Talks to:** imported by: tests/simulator/test_backtest_harness.py. Defines: NoOddsAvailable exception, BinaryOdds, MulticlassOdds dataclasses, resolve_odds_binary(), resolve_odds_multiclass(), deoverround_binary(), deoverround_multiclass().
- **Quality signals:** 94 LOC, well-documented (clear fallback strategy in docstring). Frozen dataclasses, proper type hints. Clean separation of concerns: BinaryOdds vs MulticlassOdds, source labeling. No import errors. Test coverage present.

#### 🧪 `models/simulator/backtests/report.py` — grade A · keep
- **Does:** BacktestReport and BacktestRunMetadata dataclasses: canonical nested JSON-serializable schema for all backtest runs. Structure: report.markets[market][threshold][stake_policy][odds_source] -> ROIStats. Methods: to_json_dict(), write(path), summary_rows().
- **Talks to:** imported by: models/simulator/backtests/harness.py (in BacktestHarness.run()). imports: roi_bootstrap.ROIStats. Defines: BacktestRunMetadata, BacktestReport.
- **Quality signals:** 84 LOC. Well-documented nested schema. Proper type hints (dict[str, dict[...]]). Dataclasses with @dataclass decorator. Methods have type hints. No import errors. Stable, JSON-serializable design allows comparison across predictors/models.

#### 🧪 `models/simulator/backtests/roi_bootstrap.py` — grade B · keep
- **Does:** ROIStats class and compute_roi_stats() function: calculates ROI, Sharpe ratio, max drawdown, bootstrap confidence intervals, and longest losing streak from a sequence of bet records.
- **Talks to:** imported by: models/simulator/backtests/report.py (ROIStats field type), tests/simulator/test_backtest_harness.py. Defines: ROIStats class, compute_roi_stats() function.
- **Quality signals:** 111 LOC. Proper type hints. Computes multiple risk metrics (Sharpe, max DD, losing streak). Bootstrap CI logic appears robust. Test coverage present. No import errors detected.

#### 🧪 `models/simulator/backtests/stake_policies.py` — grade B · keep
- **Does:** Betting stake policy models: BetInput, StakePolicy protocol, FlatStake, KellyStake, NoStake implementations. Defines stake allocation for different risk strategies.
- **Talks to:** imported by: tests/simulator/test_backtest_harness.py. Defines: BetInput, StakePolicy, FlatStake, KellyStake, NoStake, DEFAULT_POLICIES constant.
- **Quality signals:** 86 LOC. Well-structured policy pattern. Type hints present. Dataclass-based. No import errors.

#### ⚫ `models/simulator/base_rates/__init__.py` — grade D · **delete**
- **Does:** Package initializer documenting rate estimator interface: fit() and predict() methods consumed by engine/simulator.py.
- **Talks to:** No imports or exports.
- **Quality signals:** 12 LOC docstring only. Documents estimator protocol but not imported anywhere.
- **Verdict reason:** Empty package initializer. Documentation belongs in README or estimator class docstrings, not here.

#### 🟢 `models/simulator/base_rates/card_rates.py` — grade B · keep
- **Does:** CardRateEstimator: fits Poisson regression model on features_serie_a.parquet to predict per-team yellow/red card rates. Used by simulator to populate card event counts.
- **Talks to:** imported by: scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase2_rates.py. Defines: CardRateEstimator class, DEFAULT_CARD_FEATURES, REF_STRICTNESS_SCALE constants.
- **Quality signals:** 120 LOC. Proper type hints. Logging present. No import errors. Implements fit() and predict() estimator interface.

#### 🟢 `models/simulator/base_rates/corner_rates.py` — grade B · keep
- **Does:** CornerRateEstimator: fits Poisson regression model on features_serie_a.parquet to predict per-team corner rates. Used by simulator to populate corner event counts.
- **Talks to:** imported by: scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase2_rates.py. Defines: CornerRateEstimator class, DEFAULT_CORNER_FEATURES.
- **Quality signals:** 96 LOC. Type hints present. Logging. Implements fit() and predict() estimator interface. No import errors.

#### 🟢 `models/simulator/base_rates/lineup_allocator.py` — grade B · keep
- **Does:** Allocates simulated shots to individual players based on historical lineup and role profiles. Functions: allocate_team_shots_to_players(), resolve_lineup_from_history(), _top11_from_profiles(). Reads from LINEUPS_PATH parquet file.
- **Talks to:** imported by: scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase5_player_props.py. imports: models/simulator/base_rates/player_profiles.py. Defines: allocate_team_shots_to_players(), resolve_lineup_from_history(), _top11_from_profiles().
- **Quality signals:** 126 LOC. Type hints present. Imports player_profiles module. Logging. Reads PROJECT_ROOT/LINEUPS_PATH. No import errors.

#### 🟢 `models/simulator/base_rates/player_profiles.py` — grade B · keep
- **Does:** PlayerProfile and PlayerProfileStore classes: loads player match stats from parquet, maintains positional priors (for imputation), handles per-player statistics (shots, tackles, passes, etc). Functions: load_player_match_stats(), _positional_prior().
- **Talks to:** imported by: models/simulator/base_rates/lineup_allocator.py, scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase5_player_props.py. Defines: PlayerProfile, PlayerProfileStore, load_player_match_stats(), _positional_prior(), POSITIONAL_PRIORS constant.
- **Quality signals:** 212 LOC. Type hints present. Two classes for storing player stats and profiles. Logging. Reads PLAYER_STATS_PATH. No import errors.

#### 🟢 `models/simulator/base_rates/shot_generator.py` — grade B · keep
- **Does:** ShotRateEstimator: fits Poisson regression on features_serie_a.parquet to predict per-team shot and shot-on-target rates.
- **Talks to:** imported by: scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase2_rates.py. Defines: ShotRateEstimator class, DEFAULT_SHOT_FEATURES.
- **Quality signals:** 98 LOC. Type hints. Implements fit() and predict() estimator interface. No import errors.

#### ⚫ `models/simulator/engine/__init__.py` — grade D · **delete**
- **Does:** Package initializer documenting the simulator core engine (Phase 1): MatchSimulation data structure and simulate_match() public entry point, with Dixon-Coles τ correction in dixon_coles.py.
- **Talks to:** No imports or exports.
- **Quality signals:** 6 LOC docstring only. Not imported anywhere.
- **Verdict reason:** Empty package initializer. Documentation should be in simulator.py module docstring.

#### 🟢 `models/simulator/engine/dixon_coles.py` — grade B · keep
- **Does:** Dixon-Coles goal model implementation: dc_correction(), dc_joint_pmf(), sample_dc_goals(), fit_tau_mle(). Implements τ parameter correction for Poisson goal sampling to account for low-scoring match bias.
- **Talks to:** imported by: scripts/prediction/simulate_upcoming.py, tests/simulator/test_simulator_engine.py. Defines: dc_correction(), dc_joint_pmf(), sample_dc_goals(), fit_tau_mle().
- **Quality signals:** 175 LOC. Type hints. Well-documented functions with docstrings. Implements statistical correction model. No import errors.

#### 🟢 `models/simulator/engine/simulator.py` — grade A · keep
- **Does:** MatchSimulation core data structure and simulate_match() entry point. Simulates one match: samples home/away goals via Poisson/Dixon-Coles, generates shots/cards/corners/own goals from rate estimates, returns structured MatchSimulation with play-by-play events.
- **Talks to:** imported by: models/simulator/markets.py, scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase2_rates.py, test_phase5_player_props.py, test_simulator_engine.py. Defines: MatchSimulation class, _match_seed(), simulate_match().
- **Quality signals:** 359 LOC. Well-structured MatchSimulation dataclass. Type hints throughout. Proper docstrings. Core entry point simulate_match() is reused across tests and scripts. No import errors.

#### 🟢 `models/simulator/markets.py` — grade B · keep
- **Does:** Market probability aggregation: all_player_market_probs(), all_phase2_market_probs(), all_goal_market_probs(). Converts MatchSimulation output into market-ready probability estimates (H/D/A, over/under goals, player props).
- **Talks to:** imported by: scripts/prediction/simulate_upcoming.py, tests/simulator/test_phase2_rates.py, test_phase5_player_props.py. imports: models/simulator/engine/simulator.py. Defines: all_player_market_probs(), all_phase2_market_probs(), all_goal_market_probs().
- **Quality signals:** 93 LOC. Type hints. Imports simulator.MatchSimulation. Clean separation of simulation output from market pricing. No import errors.


### `web/` — 4 files

#### ⚫ `web/__init__.py` — grade A · keep
- **Does:** Package marker for the web module with minimal content.
- **Talks to:** None — no imports or exports.
- **Quality signals:** Single-line module docstring. Empty init file appropriate for package structure.

#### 🟢 `web/advisor.py` — grade B · keep
- **Does:** Flask blueprint implementing Claude-powered conversational betting advisor with 8 data tools, SSE streaming, prompt caching, and cost tracking.
- **Talks to:** config/settings.py (imports DATA_DIR, UPCOMING_DIR, BETTING_DIR, BANKROLL_DIR, LIVE_DIR); config/team_names.py (normalize_team, team constants); scripts/betting/bet_journal.py (betting data); scripts/utils/json_utils.py (load_json_safe). Imported by: scripts/pipeline/telegram_bot.py and web/app.py.
- **Quality signals:** 3551 lines, 27 functions with return type hints, 23 docstrings. Tool handlers well-documented. System prompt generation and Claude API integration with token tracking. Minor: some functions lack docstrings.

#### 🟢 `web/app.py` — grade A · keep
- **Does:** Main Flask web application serving a multi-league betting dashboard with live matches, predictions, standings, analytics, team/player details, and automatic pipeline orchestration.
- **Talks to:** imports (project modules, lazy imports inside route functions included): config/leagues.py, config/settings.py, config/team_names.py, features/transfer_impact_analysis.py, scraper/lineup_fetcher.py, scripts/analysis/feedback_analyzer.py, scripts/analysis/player_history.py, scripts/betting/bankroll_loader.py, scripts/betting/benchmark_tracker.py, scripts/betting/bet_journal.py, scripts/betting/betting_unified.py, scripts/betting/entry_timer.py, scripts/betting/extended_markets.py, scripts/betting/inplay.py, scripts/betting/ledger.py, scripts/betting/market_promotion.py, scripts/betting/odds_comparison.py, scripts/betting/odds_edge_monitor.py, scripts/betting/picks.py, scripts/betting/player_predictions.py, scripts/betting/prop_tracker.py, scripts/data/live_monitor.py, scripts/data/matchday_updater.py, scripts/data/odds_fetcher.py, scripts/data/odds_tracker.py, scripts/data/results_fetcher.py, scripts/data/substitution_tracker.py, scripts/fantacalcio/news.py, scripts/fantacalcio/pred_ledger.py, scripts/fantacalcio/team_pulse.py, scripts/fantacalcio/tracker.py, scripts/fantacalcio/xi_advisor.py, scripts/models/goal_process.py, scripts/pipeline/notify.py, scripts/pipeline/pipeline_state.py, scripts/pipeline/run_full_pipeline.py, scripts/prediction/best_bets.py, scripts/prediction/comparative_markets.py, scripts/prediction/lineup_predictor.py, scripts/prediction/market_calibration.py, scripts/utils/match_timing.py, scripts/utils/parsing.py, web/advisor.py, web/match_markets.py. Imported by: tests only (tests/test_pipeline.py); run by the web-dashboard launchd job (`web/app.py`, KeepAlive).
- **Quality signals:** 8968 lines, 46 functions with return type hints, 136 docstrings. Comprehensive multi-league support. Heavy caching (JSON, Parquet, HTML). Thread-safe background tasks. Well-documented helpers and API endpoints. Strict typing throughout.

#### 🟢 `web/match_markets.py` — grade B · keep
- **Does:** Assembles every market the system can price for ONE match, each row carrying its engine (`source`) and a tier A / B / C. `build_match_markets` reads already-loaded artifacts (ensemble 1X2, O/U blend, Poisson `extended_markets.json`, BTTS, player floors, goal-process rows) into `markets` and `players` lists, and a simulator row replaces its Poisson twin. `assemble_market_inputs` loads those artifacts for one match from `data/upcoming/` and `data/models/player_floors/`. Nothing here computes a probability.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `UPCOMING_DIR`), `scripts/betting/player_predictions.py` (`match_player_floors`), `scripts/models/goal_process.py` (`served_rows`, `rare_event_rows`). imported_by: `web/app.py` (`/api/match-markets/<slug>`), `scripts/betting/picks.py` (the pick engine prices the same rows the prediction page shows).
- **Liveness / State:** live, imported by `web/app.py` (the web-dashboard job) and by the pick engine. No state of its own.
- **To change a market's label or group, the file is this one (`_PLAYER_MARKET_IT` for player markets; a test keeps it equal to the floor engine's `TARGETS`).** A player row's tier is `_player_tier`, read from `backtest.json` at request time.
- **Quality signals:** `tests/test_match_markets.py`, `tests/test_picks.py`, `tests/test_player_floors.py`. The 1X2 ensemble row is tier A by a constant in this file, not read from a gate file like the player and simulator tiers.

### `scripts/pipeline/` — 12 files

#### ⚫ `scripts/pipeline/__init__.py` — grade C · keep
- **Does:** Package marker with module documentation defining the pipeline orchestration, scheduling, state management, and monitoring scope.
- **Talks to:** No imports or exporters.
- **Quality signals:** Empty module package — only docstring present. Serves as documentation of module scope but no code.

#### 🟢 `scripts/pipeline/health_check.py` — grade A · keep
- **Does:** Production health check system that validates system-wide integrity in seconds: data freshness, model staleness, betting performance, and missing dependencies.
- **Talks to:** Imported by: monitor.py (run_health_check), scheduler.py (indirectly via monitor). Imports: config/settings.py. Internal checks reference: DATA_DIR, MODELS_DIR paths and betting health from auto_settle data.
- **To add a check:** write `check_<name>() -> {"status": ..., "detail": ...}`, register it in the dict at the top of `run_health_check`, and add its line to the issue wiring below that dict. `tests/test_health_report.py` reads the registered checks from the source and fails for any whose WARNING / ERROR / UNKNOWN leaves the report HEALTHY (three checks were registered and never read; sub-checks go through `_sub_check_issues`). `check_predictions_graded` asks whether an archived prediction whose match should have been played has a grade (CRITICAL when the grader cannot use the match table). Predictions against prices is NOT asked here: `scripts/utils/data_validator._check_cross_coverage` owns it.
- **Quality signals:** Well-structured with 13+ validation functions, clear exit codes (0/1/2), supports --json CLI output, designed for CI integration. Has docstring and helpful file-age formatting. Thresholds are configurable constants (MAX_FEATURES_AGE_DAYS, etc). No external API calls—fast by design.

#### 🟢 `scripts/pipeline/learning_loop.py` — grade B · keep
- **Does:** Post-matchday parallel analysis orchestrator: runs 3 concurrent agents (Prediction Auditor, Drift Detector, ROI Analyzer) that audit predictions, detect feature drift, and compute betting ROI.
- **Talks to:** Imported by: run_full_pipeline.py. Imports: config/settings.py, scripts/analysis/feedback_analyzer.py, scripts/pipeline/lesson_writer.py. Writes to data/feedback/ (JSON feedback files).
- **Quality signals:** Uses ThreadPoolExecutor for parallel analysis; handles numpy serialization with custom JSONEncoder. Has _NumpySafeEncoder class, logging, file-based agent communication pattern. ~100+ LOC with 4 public functions. Lacks type hints in function signatures.

#### 🟢 `scripts/pipeline/lesson_writer.py` — grade B · keep
- **Does:** Converts post-match analysis feedback (from learning_loop.py) into persistent lesson records: xG bias corrections, confidence recalibration, market penalties with auto-expiry and effectiveness tracking.
- **Talks to:** Imported by: learning_loop.py. Imports: config/settings.py. Reads/writes data/feedback/lessons.json.
- **Quality signals:** Well-scoped with 8 functions defining lesson generation and effectiveness tracking. Clear safety constants (MAX_XG_ADJUST, MAX_CONFIDENCE_SHIFT, DEFAULT_EXPIRY). Has basic logging. ~250 LOC. Lacks type hints. Good separation of concerns with _load_lessons, _save_lessons helpers.

#### 🟢 `scripts/pipeline/monitor.py` — grade A · keep
- **Does:** Automated health monitor runs every 30 min via launchd: extends health_check with API key validation, pipeline staleness, pending bet detection, and writes status to disk + macOS notifications.
- **Talks to:** Not imported by others (runs as daemon); imports: config/settings.py, scripts/pipeline/health_check.py (run_health_check), scripts/utils/json_utils.py. Calls health_check and validates API keys (Odds, Gemini, Groq, Perplexity).
- **Quality signals:** ~350 LOC with 12+ validation functions. Configurable thresholds (MAX_PIPELINE_RUN_AGE_HOURS, etc). Proper logging to monitor.log, JSON status output. Has API key health checks with environ/dotenv loading. Exit codes (0/1/2). Designed for launchd integration (daemon entry point).

#### 🟢 `scripts/pipeline/notify.py` — grade A · keep
- **Does:** Unified notification system (macOS + Telegram) with category routing, priority tiers, quiet hours, and batching. Provides 40+ specific notification functions (notify_value_bets, notify_settlement, notify_goal, etc).
- **Talks to:** Imported by: 11 files across betting, pipeline, and web modules (highest connectivity). Imports: config/leagues.py, config/team_names.py, scripts/betting/__init__.py. Core infrastructure for all user notifications.
- **Quality signals:** Massive module (~1400 LOC) with deep feature set: Telegram rate limiting, notification batching, history tracking, quiet hours, priority tiers (URGENT/NORMAL/LOW), league-aware formatting with emojis/badges. Custom TgMsg class and _NotificationBatcher. Well-documented API. Central hub for all system messaging.

#### 🟢 `scripts/pipeline/pipeline_state.py` — grade B · keep
- **Does:** Persistent state tracker for incremental pipeline runs: stores predicted_matches, settled_matches, last_run timestamps to avoid reprocessing and enable efficient resumption.
- **Talks to:** Imported by: health_check.py, run_full_pipeline.py, web/app.py. Imports: config/settings.py. Reads/writes data/pipeline_state.json (state file).
- **Quality signals:** ~130 LOC with 9 functions managing state lifecycle (load, save, mark_predicted, mark_settled, get_new_results, etc). Clean API with safe defaults. Uses typing hints for return types. Good docstring. No external API calls.

#### 🟢 `scripts/pipeline/refresh_weekly_data.py` — grade A · keep
- **Does:** The weekly job (launchd `weekly-data-refresh`, Monday 05:00), rewritten 2026-12-05 for the rebuilt sources. Five in-process steps, each of which can succeed from this machine: `espn_record` (`build_espn_record.refresh`), `football_data` (`scraper.odds.refresh_season_file`, asked whatever the file's age), `weather` (the measured-weather archive for played matches; this job is its only writer), `id_mapping` (`health_check._mapping_coverage`), `player_floors` (`player_predictions.validate` + `validate_halves`: the two files a player row's tier is read from; this job is their only scheduled writer). Exit 1 when any step failed; one failing never stops the others.
- **Talks to:** Not imported (scheduled). Imports inside each step: `scripts/data/build_espn_record.py`, `scraper/odds.py`, `scraper/weather.py`, `scripts/pipeline/health_check.py`, `scripts/pipeline/notify.py` (the run card).
- **To add a weekly step, the file is this one — and the step must be able to succeed from this machine.** The pre-rebuild schedule (FBref download + five parsers, Sofascore scrape, Understat, worldfootball referees) could only exit 1 and is deleted with its scripts; a Sofascore scrape that answered would have written over the ESPN record.
- **Quality signals:** `STEPS` tuple is the whole schedule; `tests/test_weekly_refresh.py` holds the list, the exit code per failing step (differential), the card, and that no step imports a refused source.

#### 🟢 `scripts/pipeline/run_full_pipeline.py` — grade A · keep
- **Does:** Complete 32-step betting intelligence pipeline: orchestrates odds fetching, squad/lineup updates, ensemble predictions, model ensembles (over/under, handicap, cards, BTTS), betting engine, parlay generation, and result settlement.
- **Talks to:** Imported by: scheduler.py, web/app.py. Imports: ~40 modules across config, scraper, features, scripts/models, scripts/analysis, scripts/prediction, scripts/betting. Core hub importing nearly all pipeline components.
- **Quality signals:** ~1500 LOC orchestrating massive pipeline. Has nested functions (_run_parallel_data_collection with 5 parallel groups), step timing tracking, file locking, incremental mode (--quick, --bankroll, --snapshot-only, --pre-kickoff, --live-*), CLI argument parsing. Well-documented 32-step process. Good error handling patterns.


#### 🟢 `scripts/pipeline/scheduler.py` — grade A · keep
- **Does:** Automated betting pipeline scheduler with match-day detection, adaptive scheduling, and retry logic. Runs pipeline at fixed times daily + match-day-adaptive times with APScheduler or simple cron.
- **Talks to:** Imported by: scripts/betting/odds_edge_monitor.py, scripts/data/live_monitor.py (and tests); run by launchd as `scheduler.py <stage>`. Imports: config/leagues.py (ACTIVE_LEAGUES), config/settings.py (DAILY_RUN_HOURS, DATA_DIR, PROJECT_ROOT, atomic_write_json, ...), config/team_names.py (normalize_team), ml/correction_layer.py (CorrectionLayer, read_ledger), scripts/analysis/clv_analysis.py (analyze_trends), scripts/betting/auto_settle.py (run), scripts/betting/bankroll_loader.py (get_effective_bankroll), scripts/betting/bet_journal.py (get_journal_stats, get_pending_bets, sweep_unverified_fills), scripts/betting/clv_capture.py (capture_clv), scripts/betting/player_prop_odds.py (fetch_player_prop_odds), scripts/betting/prop_tracker.py (settle_props), scripts/betting/risk_controls.py (check_risk_gates), scripts/data/fetch_upcoming_matches.py (get_upcoming_matches, save_upcoming_matches), scripts/data/matchday_updater.py (run_matchday_update), scripts/data/odds_fetcher.py (buys_prices_for, check_budget_pacing, discover_kickoffs_via_events, fetch_pick_markets, ...), scripts/fantacalcio/lineup_check.py (run_official_lineup_check, run_scorer_props_check, run_screenshot_reminder), scripts/models/train_over_under.py (train_over_under), scripts/pipeline/health_check.py (print_health_check, run_health_check), scripts/pipeline/notify.py (notify, notify_clv_degradation, notify_day_wrap, notify_fill_nudge, ...), scripts/pipeline/run_full_pipeline.py (_t30_state, run_incremental), scripts/prediction/component_ledger.py, scripts/utils/match_timing.py (_entry_kickoff, _load_sofascore_fixtures, now_local, now_utc, ...), storage/paths.py (features_path). Central orchestrator.
- **Quality signals:** ~800 LOC with sophisticated scheduling: SCHEDULE_CONFIG dict (daily + match-day runs), get_upcoming_matches, match-day detection, pre-kickoff state tracking, log rotation, retry logic (MAX_RETRIES), launchd integration (rotate_launchd_logs). run_daemon function supports --once and daemon modes. Well-designed state management (PRE_KICKOFF_STATE_FILE).

#### 🟢 `scripts/pipeline/telegram_bot.py` — grade A · keep
- **Does:** Two-way Telegram chat bot: uses Claude API with tool-use to provide interactive betting coach with commands (/bets, /bankroll, /live, /parlays, /help) and photo-based player analysis.
- **Talks to:** Not imported by modules (runs as daemon); imports: config/leagues.py, config/settings.py, scripts/analysis/player_history.py, scripts/betting/{benchmark_tracker,bet_journal}.py, scripts/pipeline/notify.py, scripts/utils/json_utils.py, web/advisor.py. Standalone Telegram interface.
- **Quality signals:** Large, feature-rich module (~1000 LOC) with: rate limiting (_RateLimiter), conversation persistence (ConversationManager), typing indicators (_TypingKeepAlive), photo analysis, Claude API integration with tool-use, command routing (_handle_*), keyboard/inline buttons, HTML markdown conversion. Comprehensive error handling and signal handling.

#### 🟢 `scripts/pipeline/weekly_retrain.py` — grade A · keep
- **Does:** Automated model retraining triggered by matchweek completion: auto-detects quick vs full Optuna retrain mode, archives old models, compares performance, and promotes new models on validation. The ensemble decision gates ONLY the ensemble: the auxiliary models (`catboost_no_odds`, xG, draw detector, and the O/U classifiers behind the only enabled betting markets) each carry their own gate and retrain on every run via `_retrain_auxiliary_models`; `_refresh_after_retrain` then re-runs predictions once, after every step, if anything was promoted — predictions.json via the engine, then goal_predictions.json via `over_under_model.refresh_from_predictions` (the file the O/U scanner prices, otherwise written only by pipeline Step 19) (since 2026-09-05 — before that the O/U retrain and the refresh sat inside the ensemble's promote branch).
- **Talks to:** Imported by: cli.py. Imports: config/leagues.py, config/settings.py, features/build.py, ml/{data,ensemble,training}.py, scripts/models/train_over_under.py, scripts/pipeline/notify.py, storage/paths.py. Entry point for model lifecycle management.
- **Quality signals:** ~400 LOC with sophisticated retraining workflow: matchweek detection (MATCHES_PER_MATCHWEEK=10), quick (~15-20 min) vs full (~2-3 hours) modes, walk-forward CV validation, model archiving, performance comparison, dry-run support, metrics history tracking (METRICS_HISTORY JSONL), safety checks. Good documentation of modes and safety.

### `scripts/models/` — 24 files

#### 🟢 `scripts/models/__init__.py` — grade A · keep
- **Does:** Module initialization that provides a shared load_predictions() helper to load match predictions from JSON files in data/upcoming.
- **Talks to:** Imported by: btts_corners_model, cards_model, handicap_model, over_under_model (all live models). Imports: config/settings (DATA_DIR).
- **Quality signals:** Minimal but correct: 29 lines, well-documented, no type hints but clear intent. Single reusable function that all prediction models depend on.

#### 🟢 `scripts/models/btts_corners_model.py` — grade A · keep
- **Does:** Predicts Both Teams To Score (BTTS) and corner totals for upcoming matches using team scoring rates, clean sheet rates, and historical corner data with Poisson distribution over/under calculations.
- **Talks to:** Imported by: run_full_pipeline.py (live). Imports: config.settings, ml.poisson, scripts.models (load_predictions), config.leagues, features.lineup_stats.
- **Quality signals:** 1017 lines, comprehensive implementation with 6 dataclasses, extensive factor analysis (13+ betting factors), lineup awareness via features.lineup_stats integration, team-specific historical rates for BTTS/corners, real odds sanity checks (1.10-8.0/1.10-10.0 ranges), module-level caching for team_rates.json, logging throughout, generates 3 output JSON files (btts_predictions.json, corners_predictions.json, btts_corners_bets.json).

#### 🟢 `scripts/models/cards_model.py` — grade A · keep
- **Does:** Predicts card totals and booking points for matches using referee strictness ratings, team discipline factors, derby detection, and weather/intensity factors with Poisson-based over/under probabilities.
- **Talks to:** Imported by: run_full_pipeline.py (live). Imports: config.settings, ml.poisson, scripts.models (load_predictions), config.leagues, features.lineup_stats.
- **Quality signals:** 712 lines, 2 dataclasses, 13 referee strictness ratings (validated), team discipline multipliers, derby/rivalry detection, lineup-aware card rates via features.lineup_stats, foul-rate adjustments, Poisson distribution for card lines (2.5-6.5), saves predictions + bets to cards_predictions.json and cards_bets.json, includes --validate CLI flag with test cases.

#### 🔧 `scripts/models/comprehensive_markets.py` — grade B · keep
- **Does:** Trains unified ML models for 15 betting markets (1X2, O/U, BTTS, half-time, corners, cards, exact score, etc.) using all available data sources (features, football-data CSVs, player stats, match incidents, referee assignments).
- **Talks to:** Imported by: scripts/models/ml_market_predictions.py, scripts/models/optimize_unified.py. Imports: config/settings.py (DATA_DIR, MODELS_DIR, atomic_write_json), features/build.py (get_ml_feature_columns), ml/feature_selection.py (correlation_pruning), scripts/utils/match_timing.py (now_utc), storage/paths.py (features_path). Not reached by any launchd job.
- **Quality signals:** 150+ lines shown. Comprehensive data loading (features.parquet, football-data CSVs, referee_assignments, player_match_stats). Multi-market training with 15 distinct target definitions. Handles missing data merging on date+team pairs. Missing: implementation of actual training loops and model saving, only shows data loading scaffolding.

#### ⚫ `scripts/models/generate_match_reasoning.py` — grade F · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Generate match-level reasoning/explanations for predictions.
- **Talks to:** Imported by: (none). Imports: config.settings.
- **Quality signals:** Zero importers, minimal imports, marked dead_candidate.
- **Verdict reason:** Unused stub.

#### 🟢 `scripts/models/goal_process.py` — grade B · keep
- **Does:** Goal-process simulator: minute-resolved goal paths (league hazard, score-state and red-card multipliers) for markets that depend on when a goal happens or on a lead. `served_rows` returns the labelled rows for `web/match_markets.py` with a tier from `data/models/goal_process/backtest.json` (A if the gate passed, else B); `rare_event_rows` serves tier C base rates from `rare_events.json`; `simulate_from_state` prices a live match. The fitters write `data/parsed/goal_timeline.parquet`, `profile.json`, `backtest.json` and `rare_events.json`.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `atomic_write_json`); numpy, pandas. imported_by: `web/match_markets.py` (`served_rows`, `rare_event_rows`), `web/app.py` (`/api/projections`), `scripts/betting/inplay.py` (`simulate`, `simulate_from_state`, `market_profile`, `market_probs`, `load_profile`, `SKILL_GATE`, `N_GATE`). Reads `data/external/sofascore/match_incidents.parquet` and `all_shots_with_xg.parquet` (ESPN rows since the rebuild), `data/parsed/match_id_mapping.parquet`, `matches.parquet` and `data/features/features_serie_a.parquet`.
- **Liveness / State:** the serving functions are live through `web/app.py` and through the in-play paper engine (the live-loop job, `live_monitor --loop`, calls `inplay.on_snapshot`). The writers are hand-run flags (`--build-timeline`, `--fit-profile`, `--measure-red`, `--backtest`, `--rare-events`, `--simulate`): no launchd job or scheduler stage calls them, so without `backtest.json` every row is tier B and without `rare_events.json` there are no Speciali rows (on 2026-12-05 the model folder held only `profile.json`).
- **To change which markets the simulator serves, edit `MARKET_LABELS` / `NOT_SERVED` here.** The tier gate is `SKILL_GATE` / `N_GATE`, also read by `scripts/betting/inplay.py`.
- **Quality signals:** `tests/test_goal_process.py`, `tests/test_inplay.py`. The module docstring is out of date: it describes Sofascore incidents (the parquet now holds ESPN rows) and says there is no red-card effect, which the profile has since gained. Serie A only: another league gets no rows.

#### 🟢 `scripts/models/handicap_model.py` — grade A · keep
- **Does:** Predicts match margin (home-away goals) and Asian handicap probabilities using team strength ratings, form adjustments, and contextual factors, with value betting calculations against bookmaker spreads.
- **Talks to:** Imported by: run_full_pipeline.py (live). Imports: config.settings, scripts.models (load_predictions), scripts.betting.italian_market_standards (normalize_line_to_italian).
- **Quality signals:** 737 lines, 2 dataclasses, 20 team strength ratings (Elo-based), normal distribution CDF for handicap probabilities, handles xG blending when available, detects xG placeholders to avoid drowning strength estimates, Italian market line normalization, generates margin_predictions.json and handicap_bets.json with value calculations.

#### 🔧 `scripts/models/ml_market_predictions.py` — grade B · keep
- **Does:** Generates ML-quality predictions for all 26 market categories using trained CatBoost models and ensemble feature builder, updating cards/corners/BTTS predictions with ML instead of Poisson approximations.
- **Talks to:** Imported by: (none currently). Imports: config.settings, config.leagues, scripts.prediction.ensemble_prediction_engine, scripts.models.comprehensive_markets, features.build.
- **Quality signals:** 100 lines shown. Integrates EnsemblePredictor + FeatureBuilder, injects real odds and referee features, loops over ACTIVE_LEAGUES and upcoming matches. Missing: complete market_all_markets() call and output generation.

#### 🟢 `scripts/models/model_challenger.py` — grade B · keep
- **Does:** Periodically retrains and validates candidate models against production via walk-forward CV, performing atomic swap with backup only if challenger beats current metrics by >= 0.5pp on multiple gates.
- **Talks to:** Imported by: run_full_pipeline.py (live). Imports: config.settings, scripts.prediction.ensemble_prediction_engine, scripts.models.train_unified.
- **Quality signals:** 100 lines shown (file truncated). Implements model validation gates (xG-Poisson HC accuracy +0.5pp, classifier HC accuracy +0.5pp, no NaN checks), atomic swap with backup, smoke test integration, challenger_log.json tracking (last 50 entries). Missing: complete implementation not shown.

#### 🔧 `scripts/models/optimize_unified.py` — grade B · keep
- **Does:** Consolidated optimization harness for ensemble weights, model hyperparameters (Optuna), betting parameters, features, and all-markets models with options for quick/full runs.
- **Talks to:** Imported by: tests/test_integration.py (one_shot_script). Imports: config.settings, ml.poisson, ml modules.
- **Quality signals:** 100 lines shown. OptimizeConfig dataclass with 10+ parameters, target options (ensemble-weights, model-hyperparams, betting-params, features, all-markets, all), quick/full modes, multiple metric choices (log_loss, accuracy, rps, brier). Missing: actual optimization implementations.

#### 🟢 `scripts/models/over_under_model.py` — grade A · keep
- **Does:** Predicts goal totals using team attack/defense strength modifiers and Poisson distribution, with optional blending from ML over/under classifier and lineup xG adjustments.
- **Talks to:** Imported by: run_full_pipeline.py (live). Imports: config.settings, ml.poisson, scripts.models (load_predictions).
- **Quality signals:** 845 lines, 2 dataclasses, 23 team strength entries with attack/defense mods, blending logic for ML O/U classifier (65% ML, 35% Poisson), lineup-aware xG blending (40% confirmed, 15% predicted), factor-based adjustments for 16 different contexts, handles non-standard goal lines via interpolation, generates goal_predictions.json and over_under_bets.json.

#### ⚫ `scripts/models/predict_walkforward_markets.py` — grade F · **delete**
- **Does:** Walk-forward market predictions.
- **Talks to:** Imported by: (none). Imports: config.leagues, config.settings, features.build.
- **Quality signals:** Zero importers, dead_candidate.
- **Verdict reason:** Abandoned experiment.

#### ⚫ `scripts/models/retrain_draw_detector.py` — grade F · **delete**
- **Does:** Retrain a dedicated draw/push detector model.
- **Talks to:** Imported by: (none). Imports: config.settings, features.build, storage.paths.
- **Quality signals:** Zero importers, dead_candidate.
- **Verdict reason:** Abandoned retraining script.

#### 🔧 `scripts/models/retrain_no_odds_catboost.py` — grade A · keep
- **Does:** Retrains the catboost_no_odds model with exact 35-feature set from deployment metadata, validates against rejection gates, supports walk-forward variants, seed-based robustness, and isotonic calibration.
- **Talks to:** Imported by: (none). Imports: config.settings, ml.config, ml.data, ml.evaluation, ml.training, ml.tuning, storage.paths.
- **Quality signals:** 80 lines shown. Loads exact feature set from metadata, implements rejection gates (accuracy_min 0.50, log_loss_max 1.0, brier_max 0.205, betting_yield_min 0.025), walk-forward final fold option, seed-based robustness (median CV selection), isotonic calibration, variant suffix support for A/B testing.

#### 🟢 `scripts/models/shot_xg.py` — grade A · keep
- **Does:** Our own expected-goals model for every shot in the ESPN shot table: a logistic regression on distance, goal-mouth angle, body part and build-up, with penalties at the penalty conversion rate. A shot of season S is scored by the fit that left S out, a shot of the season in progress by the fit on completed seasons. `assign(shots)` returns the xG series and refits first when the stored model is stale (`_stale`); `--fit` forces a refit. Writes `data/models/shot_xg/model.json`.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `atomic_write_json`); numpy, pandas, scikit-learn (lazy). imported_by: `scripts/data/build_espn_record.py` (`apply_xg`, on the ESPN-sourced shot rows). Reads `data/external/sofascore/all_shots_with_xg.parquet` only for `--fit`. `python -m scripts.models.shot_xg` prints the stored metrics.
- **Liveness / State:** live. `apply_xg` runs on every `build_espn_record` build: the weekly-data-refresh job (`refresh_weekly_data`), the morning / evening runs and the post-matchday ingest (`run_matchday_update`), which hold the record's `refresh_lock` while it runs. State: `data/models/shot_xg/model.json`, written atomically.
- **To change the shot features or the minimum data needed to fit, edit `FEATURES` / `design` / `MIN_SHOTS` here.** The shot rows themselves come from `scripts/data/espn_record.py`.
- **Quality signals:** `tests/test_shot_xg.py`, `tests/test_build_espn_record.py`. The module docstring says a refit happens only when the set of completed seasons changes, which is out of date: `_stale` also refits on a changed feature list or re-parsed training shots.

#### ⚫ `scripts/models/train_draw_specialist_production.py` — grade F · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Train a production draw-specialist model.
- **Talks to:** Imported by: (none). Imports: ml.draw_specialist.
- **Quality signals:** Zero importers, dead_candidate, imports non-existent or abandoned ml.draw_specialist.
- **Verdict reason:** Abandoned specialist training script.

#### 🔧 `scripts/models/train_epl.py` — grade C · keep
- **Does:** Train models for English Premier League using train_league.py scaffolding.
- **Talks to:** Imported by: (none). Imports: scripts.models.train_league.
- **Quality signals:** Thin wrapper importing train_league, designed for historical/ablation work on EPL data.

#### 🔧 `scripts/models/train_league.py` — grade A · keep
- **Does:** Train ensemble models per-league (e.g., Serie A) with feature selection, ensemble blending, evaluation, and persistence to league-specific artifact directories.
- **Talks to:** Imported by: train_epl (one_shot_script). Imports: config.settings, features.build, ml modules (config, data, ensemble, evaluation, feature_selection, models, persistence, training, tuning), storage.paths.
- **Quality signals:** 80 lines shown. Comprehensive ML pipeline: data loading, feature selection (importance + correlation pruning), multiple model types (ML models), ensemble blending, walk-forward CV, evaluation metrics (accuracy, log-loss, Brier, calibration), persistence. Used by train_epl (itself one_shot).

#### 🔧 `scripts/models/train_no_odds.py` — grade B · keep
- **Does:** Train 1X2 classifier without betting odds features for interpretability and market-independent predictions.
- **Talks to:** Imported by: (none). Imports: config.settings, ml.config, ml.data, ml.evaluation, ml.feature_selection, ml.models, ml.persistence, ml.training, ml.tuning, storage.paths.
- **Quality signals:** Not read but comprehensive feature set suggests full training pipeline for no-odds variant. Imports all major ML modules.

#### 🟢 `scripts/models/train_over_under.py` — grade A · keep
- **Does:** Trains binary CatBoost classifiers for goal lines (1.5, 2.5, 3.5, 4.5) using walk-forward CV, Optuna hyperparameter tuning, and binary-specific feature importance selection.
- **Talks to:** Imported by: scripts/pipeline/scheduler.py, scripts/pipeline/weekly_retrain.py (live). Imports: config.settings, ml.config, ml.data, ml.feature_selection, storage.paths.
- **Quality signals:** 80 lines shown. Implements binary-specific feature importance (XGBClassifier-based, avoids LABEL_MAP issue), walk-forward validation with TimeSeriesSplitter, Optuna tuning integration, binary target building from total_goals thresholds.

#### 🟢 `scripts/models/train_unified.py` — grade A · keep
- **Does:** Unified training framework supporting 7 modes (hybrid, classifier_only, xg_only, fast, with_odds, deep, optimized) with dynamic feature discovery, walk-forward CV, and Optuna hyperparameter tuning.
- **Talks to:** Imported by: model_challenger (live), tests/test_integration.py. Imports: config.settings, features.build, ml.config, ml.data, ml.feature_selection, ml.poisson, models.deep_learning.
- **Quality signals:** 100 lines shown (file much larger). TrainConfig dataclass with 30+ parameters, supports 7 distinct training modes, integration with deep learning models, CatBoost-specific tuning parameters (iterations 1500-2000, learning rates 0.02-0.03, L2 regularization), feature selection with NaN thresholding, correlation pruning. Used by model_challenger for validation logic.

#### 🔧 `scripts/models/train_walkforward.py` — grade A · keep
- **Does:** Core walk-forward training for diagnostic models, ensuring NO information from eval season leaks into training data; used by 7 diagnostic/ablation scripts.
- **Talks to:** Imported by: 7 scripts/diagnostics/* files (one_shot_script). Imports: ml.feature_selection.
- **Quality signals:** 80 lines shown. Strict time-series separation: models trained on seasons < eval_season only, excludes raw odds (independence from market), per-(league, market, eval_season) artifacts, honest evaluation (never mixed with training data). Used heavily by diagnostic suites.

#### ⚫ `scripts/models/validate_league_deployment.py` — grade F · **delete**
- **Does:** Validate deployed models across leagues.
- **Talks to:** Imported by: (none). Imports: config.settings.
- **Quality signals:** Zero importers, dead_candidate, minimal imports.
- **Verdict reason:** Abandoned validation stub.

#### 🟢 `scripts/models/weight_optimizer.py` — grade A · keep
- **Does:** Optimizes ensemble weights dynamically via inverse-Brier weighting, factor lift decay/boost multipliers, and calibration curves using feedback analysis with graduated activation (cold_start < 20 settled, advisory 20-29, active 30+).
- **Talks to:** Imported by: run_full_pipeline.py (live). Imports: config.settings, scripts.utils.json_utils, scripts.prediction.ensemble_prediction_engine (ENSEMBLE_WEIGHTS_WITH_DEEP for ground truth).
- **Quality signals:** 80+ lines shown. Implements feedback-driven optimization with safety rails (max 5pp shift, min 2% weight floor, 70% data-driven blending), keeps 50-entry history, JSON-safe NumPy encoder for serialization. Outputs: optimized_weights.json, factor_adjustments.json, calibration_curve.json.

### `scripts/prediction/` — 23 files

#### ⚫ `scripts/prediction/__init__.py` — grade A · keep
- **Does:** Module docstring documenting the prediction engines package.
- **Talks to:** No imports or importers; purely documentation.
- **Quality signals:** Well-written docstring (1 line); correct purpose statement. Standard __init__.py.

#### 🟢 `scripts/prediction/ai_reasoning.py` — grade B · keep
- **Does:** Generates AI-powered bet reasoning using OpenAI GPT-4o-mini with caching and fallback logic.
- **Talks to:** imports: config/settings.py (DATA_DIR). Imported by: scripts/pipeline/run_full_pipeline.py
- **Quality signals:** 150 lines of well-structured code with OpenAI client initialization, caching system (cache_key, load_cached_reasoning, save_cached_reasoning). Type hints present. Graceful fallback when OpenAI unavailable. Missing: comprehensive error handling and edge case testing indicated by multiple try-except blocks without detailed logging.

#### 🟢 `scripts/prediction/best_bets.py` — grade B · keep
- **Does:** Per-match best-bets ranker over one `/api/projections` entry. `rank_bets(proj, comparative, total_cards, total_fouls)` flattens 1X2, Over 2.5 (from the multigol "3+" range), BTTS, the referee total cards and fouls lines and the who-makes-more markets into candidates, looks each up in the config `market_trust` table (trust verdict and base rate), computes lift over the base rate, and recommends only trusted markets with probability and lift above the config minimums. Returns `best_single`, `best_combo` (up to the configured number of legs from distinct market families, joint probability above a floor), `all_ranked` and `n_recommended`. No I/O.
- **Talks to:** imports `config/comparative_markets.py`. imported_by: `web/app.py` (`/api/projections` attaches `best_bets`; the same function later grades the starred single against the result with `_grade_pick`).
- **Liveness / State:** live through `/api/projections`. No state and no price input: the picks are probabilities and nothing here stakes money.
- **Quality signals:** no tests. The trust verdicts and base rates are static values from the 2026-06-03 backtest in the config and are not recomputed after the rebuild. The combo's joint probability is a plain product, so legs are treated as independent; the market family is the first token of the key.

#### 🟢 `scripts/prediction/comparative_markets.py` — grade B · keep
- **Does:** "Who makes more corners / fouls / cards / shots" and referee-aware total markets, computed from a match-history frame the caller passes in. `compute_base_rates` gives live who-makes-more base rates (needs a minimum history); `compute_expected_counts` gives opponent-adjusted expected counts from each team's last ten matches; `comparative_market` turns them into home more / tie / away more by the per-stat mode in the config (`signal`: Skellam on two Poissons, `shrunk`: blended toward the base rate, `low_diff`: the base rate); `all_comparative_markets`; `shot_markets`; `total_cards_over_under` and `total_fouls_over_under` (Poisson on the referee's average mixed with team rates). No file I/O.
- **Talks to:** imports `config/comparative_markets.py`; third party `numpy`, `scipy.stats` (`poisson`, `skellam`). imported_by: `web/app.py` (`/api/projections` attaches `comparative`, `total_cards`, `total_fouls` and `shots` to each projection; `_comparative_base_rates`).
- **Liveness / State:** live through `/api/projections`. The frame is a cached read of `data/parsed/matches.parquet` (`_comparative_matches_df`, keyed on the file's mtime): the corner, foul, yellow card and shots-on-target columns come from the ESPN-built table and are populated. The `referee` column is only partly filled for the current season, so a referee-aware total appears only for a match whose referee is known. This is the Poisson/Skellam model, not the walk-forward corners/cards CatBoost models that CLAUDE.md records as removed on 2026-05-06.
- **Quality signals:** no tests. The matches table has no `home_shots_total` column, so `shot_markets` serves shots on target only and the total-shots market and its base rate drop out silently (a missing column is skipped). `ref_card_avg` and `team_card_rate` duplicate the generic `ref_stat_avg` and `team_stat_rate`. The mode per stat comes from the 2026-06-03 backtest in the config; the module itself says the shot markets are display only.

#### 🟢 `scripts/prediction/component_ledger.py` — grade A · keep
- **Does:** Per-component prediction ledger. `snapshot` upserts the per-component 1X2 probabilities (ml, market, xg, player_xg, factor) from `predictions.json` and the O/U 1.5 / 2.5 legs (ML, Poisson, served) from `goal_predictions.json` until each kickoff, then freezes the row; `settle` grades them against `matches.parquet`; `rot_alarm` / `drift_alarm` notify; `refit_weights` and `refit_ou_blend` write `data/models/ensemble_weights.json` and `ou_blend_weights.json` only when a refit beats the weights in use on a time-ordered holdout by a paired z of `REFIT_Z`. `run()` does all of it.
- **Talks to:** imports `config/settings.py` (`atomic_write_json`), `config/team_names.py` (`normalize_team`), `scripts/pipeline/notify.py` (`notify`, lazy), `scripts/utils/match_timing.py` (`_sofascore_fixture_files`, for kickoff times). imported_by: `scripts/pipeline/scheduler.py` (`snapshot` in `run_pre_kickoff_monitor`, `run` in `run_settle` and `run_once`). The override files are read by `scripts/prediction/ensemble_prediction_engine.py` and `scripts/models/over_under_model.py`.
- **Liveness / State:** live via the pre-kickoff-monitor, settlement and morning / evening jobs (all `scheduler.py`), each call fail-soft. `python -m scripts.prediction.component_ledger` prints `run()` and `summary()`. State: `data/predictions/component_ledger.json` (atomic write) and the two override files.
- **To change which components are graded, edit `CORE` and `OU_LINES` here.** When a refit deploys is `REFIT_N` / `REFIT_Z`; the ML share default is held equal to `DEFAULT_ML_BLEND_WEIGHT` in `scripts/models/over_under_model.py` by a test.
- **Quality signals:** `tests/test_component_ledger.py`, `tests/test_post_settlement_risk_check.py`, `tests/test_atomic_json_writes.py`. `refit_weights` counts only settled rows that hold every `CORE` component, including `market`, so a row snapshotted with no market price never counts toward `REFIT_N`.

#### 🔧 `scripts/prediction/compute_shadow_roi.py` — grade B · keep
- **Does:** Joins shadow predictions, manual odds, and settled outcomes to compute per-market ROI with bootstrap CI.
- **Talks to:** imports: models/simulator/backtests/roi_bootstrap.py. No recorded importers; one-shot diagnostic script.
- **Quality signals:** 100+ lines of focused logic for bet settlement: _total_goals, _resolve_1x2, _settle_binary, _settle_multiclass functions. Handles binary/multiclass markets with Brier scoring. Edge-threshold parameterization. Type hints present. README docstring with usage examples. Missing: test coverage for complex market logic.

#### 🟢 `scripts/prediction/current_form_calculator.py` — grade B · keep
- **Does:** Calculates real-time team form metrics (W/D/L, pts, goals, form_status) from recent matches, fed by 5 other modules.
- **Talks to:** imports: config/settings.py, config/team_names.py. Imported by: ensemble_prediction_engine.py, generate_epl_supplementary.py, predict_unified.py, tests/test_edge_cases.py, tests/test_feature_impact.py
- **Quality signals:** 80+ lines of public functions (load_recent_matches, calculate_team_form, calculate_head_to_head, get_elo_ratings, calculate_all_forms). Type hints on function signatures. Pandas operations with safe null handling. Constants for derbies and big stadiums defined. Missing: detailed docstrings on private helpers, edge case handling for degenerate seasons.

#### 🟢 `scripts/prediction/ensemble_prediction_engine.py` — grade A · keep
- **Does:** Combines three prediction methods (factor-based 40%, xG-based 40%, ML classifier 20%) to generate ensemble predictions with calibration pipeline.
- **Talks to:** imports: config/leagues.py, config/settings.py, feature modules (draw_detection, enhanced_momentum, formation_analysis, market_intelligence, player_xg_model, prediction_calibration, sentiment_analysis, venue), ml/correction_layer.py, ml/ensemble.py, models/deep_learning.py, scraper/injuries.py, scripts/prediction/current_form_calculator.py, predict_unified.py, referee_integration.py, weather_integration.py. Imported by: 9 modules including calibration_analysis.py, ml_market_predictions.py, model_challenger.py, weight_optimizer.py, run_full_pipeline.py, weekly_retrain.py, predict_league.py, predict_unified.py, test_ensemble_predictions.py
- **Quality signals:** 100+ lines with 8 major classes: DrawDetector, XGPredictor, MLClassifier, PlayerXGPredictor, FeatureBuilder, OverUnderPredictor, EnsemblePredictor, _NumpySafeEncoder. Type hints throughout. Graceful degradation with try-except blocks for optional features (FORMATION_AVAILABLE, DEEP_LEARNING_AVAILABLE, CALIBRATION_AVAILABLE). Ensemble weights tuned and configurable. This is the core ensemble engine.

#### 🟢 `scripts/prediction/generate_epl_supplementary.py` — grade B · keep
- **Does:** Generates EPL supplementary JSON files (bookmaker analysis, cross-market signals, market intelligence, sentiment, weather, referees) merged with existing Serie A files.
- **Talks to:** imports: config/settings.py, features/bookmaker_analysis.py, scraper/injuries.py, scripts/prediction/current_form_calculator.py, h2h_generator.py, lineup_predictor.py, weather_integration.py, scripts/utils/json_utils.py. Imported by: scripts/pipeline/run_full_pipeline.py
- **Quality signals:** 80+ lines with EPL-specific logic: FULL_TO_SHORT team name mapping, EPL_RIVALRIES constant, 18 functions including generate_epl_bookmaker_analysis, generate_epl_sentiment, generate_epl_weather. Merges output into shared files for multi-league support. Missing: comprehensive EPL odds provider support (currently imports from single source), error handling for partial data.

#### 🟢 `scripts/prediction/generate_unified_report.py` — grade A · keep
- **Does:** Consolidates ~19 separate JSON files (predictions, bets, form, lineups, weather, etc.) into a single unified_report.json for dashboard/API consumption.
- **Talks to:** imports: scripts/utils/json_utils.py. Imported by: scripts/pipeline/run_full_pipeline.py
- **Quality signals:** 435 lines of robust data aggregation: _normalize_match_key, _build_match_index_from_list/dict, _extract_matches, _extract_bets_for_match, generate_unified_report. Handles 19 input files with graceful degradation (missing data skipped). Normalizes match keys for fuzzy matching. Type hints throughout. Output includes _data_sources and _sections_available metadata. Comprehensive docstring with input file listing.

#### 🟢 `scripts/prediction/h2h_generator.py` — grade B · keep
- **Does:** Computes head-to-head records for upcoming matches (total meetings, wins per side, draws, last result, avg goals).
- **Talks to:** imports: config/settings.py. Imported by: scripts/pipeline/run_full_pipeline.py, scripts/prediction/generate_epl_supplementary.py
- **Quality signals:** 165 lines with single public function generate_h2h_for_upcoming. Reads matches.parquet, computes head-to-head aggregates (total meetings, home/away wins, draws, avg goals). Supports per-league filtering. Merges results into shared file for multi-league support. Missing: validation against duplicates, edge case handling for matches with mismatched team name normalization.

#### 🟢 `scripts/prediction/lineup_predictor.py` — grade A · keep (rewritten 2026-12-05)
- **Does:** A start probability for every squad member, from the match record alone, and from it each club's predicted eleven, bench, shape and who is banned or listed injured. Writes `data/upcoming/lineup_predictions.json` (+ one copy a day under `data/lineup_history/`) and, with `--validate`, the gate file `data/models/lineup/backtest.json`. Replaces the 2,600-line Sofascore-era predictor (one JSON per match, friendlies, typed scoring constants), which had written nothing since the 2026-12 rebuild.
- **Talks to:** imports config/settings.py, scripts/utils/match_timing.py. Imported by: scripts/pipeline/run_full_pipeline.py (`_refresh_lineup_predictions`, step 5c), scripts/pipeline/refresh_weekly_data.py (`step_lineup_gate`), scripts/pipeline/health_check.py (`check_lineup_predictions`), web/app.py (`assess_lineup_impact`, `/api/lineup-accuracy`), scripts/prediction/generate_epl_supplementary.py.
- **Shape:** `load_squads` → `ClubHistory` (one club's sheets as matrices) → `ClubHistory.rows` (THE row builder, for a played match and for a fixture alike) → `fit_start_model` (HistGradientBoosting, fitted at run time, no model file) → `choose_eleven` (fills the shape's places, one keeper in goal) → `predict_club` → `generate_lineup_predictions`. `validate` scores it walk-forward against "the last eleven start again"; `read_gate` is what decides whether a start % is written.
- **To change X:** what the model reads → `ClubHistory.rows` + `FEATURES` (then re-run `--validate`; the weekly job does). The gate → `SKILL_GATE` / `Z_GATE` / `MIN_GATE_MATCHES`. When the file is rewritten → `is_stale`. Who is left out → `listed_out` (injury list) and the ban features (`YELLOW_BAN_COUNTS` / `is_ban_count`: the cautions that carry a ban, counted without the two of a second-yellow sending-off). The pitch place a man is drawn at → `_SLOT_LABEL` / `_label` (display only).
- ⚠️ A club's SECOND unplayed fixture has its own model (`AFTER`: no ban inputs) and is `provisional`; a third says nothing. A new input must be served exactly as trained: `tests/test_lineup_predictor.py::test_a_fixture_is_served_on_the_row_it_is_trained_on_once_played`.

#### 🔧 `scripts/prediction/make_manual_odds_template.py` — grade A · keep
- **Does:** Generates blank JSON template for user to manually enter bookmaker odds for shadow predictions (Track 2 workflow).
- **Talks to:** No imports or importers recorded; one-shot standalone utility.
- **Quality signals:** 215 lines of focused UI/data generation. Reads simulator_shadow_log.json, writes template with blank odds fields + predicted probs for reference. MARKETS_TO_REQUEST constant: 70+ market labels (1X2, O/U, BTTS, cards, corners, AH, shots, SOT). Functions: build_template_for_fixture, run, main. Preserve-existing flag to keep already-filled odds. Clear usage instructions embedded. All necessary type hints.

#### 🟢 `scripts/prediction/market_calibration.py` — grade C · keep
- **Does:** Live per-market isotonic calibration. `_build_maps` fits one map per market (1x2 legs, O/U 1.5 / 2.5 / 3.5, BTTS, double chance, team totals, multigol, European handicap +1 / +2) on 2017+ history, taking the Poisson probability from `poisson_home_xg` / `poisson_away_xg` as the input and the real outcome as the target. `calibrate(market_key, raw_prob, matches_path)` maps a probability through it (raw back when no map exists); the maps are cached in memory and rebuilt when the file's mtime changes. Writes nothing.
- **Talks to:** imports `ml/poisson.py` (`poisson_1x2`), `scripts/betting/extended_markets.py` (`compute_european_handicap`, lazy); scipy, scikit-learn, numpy, pandas. imported_by: `web/app.py` (`/api/projections`, which passes `data/features/features_serie_a.parquet` as `matches_path`).
- **Liveness / State:** live through the web-dashboard job (`/api/projections`, also hit by the cache warm-up at server start). State: in-process `_CACHE` only; the first call per process fits every map from the full features parquet.
- **To change which markets are calibrated, add a key to `series` in `_build_maps` and the matching `calibrate` call in `web/app.py`.**
- **Quality signals:** no test imports it. The maps are fitted on Poisson-derived probabilities, but `/api/projections` also applies the 1x2 maps to the ensemble's `probabilities` from `predictions.json`, a different quantity (display only; nothing bets on it).

#### 🟢 `scripts/prediction/match_stats_predictor.py` — grade B · keep
- **Does:** Predicts match statistics (shots, corners, cards, possession, fouls) from rolling team averages via SofaScore and FBref data.
- **Talks to:** imports: config/team_names.py. Imported by: scripts/pipeline/run_full_pipeline.py
- **Quality signals:** 120+ lines with 2 public functions: _build_team_rolling_stats, predict_match_stats, add_match_stats_predictions. Aggregates SofaScore (shots, shots on target, fouls, touches, passes) and FBref (cards) separately then merges. Rolling average computation. Missing: validation against actual stats, edge case handling for incomplete data.

#### 🟢 `scripts/prediction/predict_league.py` — grade B · keep
- **Does:** Multi-league prediction router that runs ensemble predictions parameterized by league (Serie A, Premier League, etc.).
- **Talks to:** imports: config/settings.py (DATA_DIR, MODELS_DIR, LEAGUES, DEFAULT_LEAGUE). Imported by: scripts/pipeline/run_full_pipeline.py
- **Quality signals:** 80+ lines with league routing logic. Functions: _league_model_dir, _league_predictions_path, _league_odds_path, has_league_model, fetch_league_odds, run_predictions_for_league, run_predictions_multi, load_all_predictions. Handles backward-compat for Serie A models at root. Type hints present. League display names mapping. Missing: comprehensive error handling for missing league directories, multi-league parallel execution.

#### 🟢 `scripts/prediction/predict_unified.py` — grade A · keep
- **Does:** Single entry point for all Serie A prediction modes (ensemble, factor, xG, ML, market) with betting strategy support and bankroll management.
- **Talks to:** imports: config/settings.py, features/bankroll_manager.py, features/value_betting.py, scraper/injuries.py, scripts/prediction/current_form_calculator.py, ensemble_prediction_engine.py, referee_integration.py, weather_integration.py. Imported by: scripts/pipeline/run_full_pipeline.py, scripts/prediction/ensemble_prediction_engine.py, tests/test_integration.py, tests/test_pipeline.py
- **Quality signals:** 100+ lines with PredictionConfig dataclass, _NumpySafeEncoder JSON handler, and 12+ public functions. Supports 5 prediction modes (ensemble, factor, xg, ml, market) and 5 betting strategies. Handles single match filtering (--match), matchday filtering (--matchday), output formats (text/json), feature toggles (weather, referee, formation, injuries, value betting, bankroll). Type hints throughout. Comprehensive CLI argument parsing. Test coverage via, test_integration.py, test_pipeline.py.

#### 🟢 `scripts/prediction/referee_integration.py` — grade A · keep
- **Does:** Integrates referee assignments with validated referee bias data (home-favoring, away-favoring, strict, lenient) to adjust predictions.
- **Talks to:** imports: config/settings.py, features/referee.py. Imported by: scripts/models/ml_market_predictions.py, scripts/pipeline/run_full_pipeline.py, scripts/prediction/ensemble_prediction_engine.py, scripts/prediction/predict_unified.py, tests/test_feature_impact.py
- **Quality signals:** 100+ lines with hardcoded referee classifications: HOME_FAVORING_REFS (6 refs, 0.52-0.58 home win rate, +10-16pp lift), AWAY_FAVORING_REFS (5 refs, 0.29-0.38 home win rate, -5 to -13pp lift), STRICT_REFS (5 refs, high card rates), LENIENT_REFS (3 refs, low card rates). Functions: classify_referee, get_referee_factors, load_referee_assignments, predict_referee_from_history, analyze_referee_impact, create_referee_template. Type hints throughout. 8 seasons of validation data.

#### 🟢 `scripts/prediction/sentiment_analyzer.py` — grade B · keep
- **Does:** Analyzes match sentiment via web search (Google Gemini or Groq) with fan confidence, media hype, injury impact, transfer buzz, and contrarian opportunity detection.
- **Talks to:** imports: config/leagues.py, config/settings.py. Imported by: scripts/pipeline/monitor.py, scripts/pipeline/run_full_pipeline.py, tests/test_feature_impact.py
- **Quality signals:** 100+ lines with API client classes (APIUsageTracker, GeminiClient, GroqClient, DataDrivenSentiment, SentimentAnalyzer, SentimentScore, MatchSentiment). Supports two web search backends (Gemini primary, Groq fallback) with cost controls (GROQ_DAILY_BUDGET_USD, usage tracking). Italian-specific rivalries defined. Cache system with 6-hour duration. Missing: comprehensive rate limit handling, fallback logic when both APIs unavailable.

#### 🧪 `scripts/prediction/settle_shadow_log.py` — grade B · keep
- **Does:** Settles shadow predictions against actual match outcomes; computes Brier scores, accuracy, log-loss per market; appends to growing ledger.
- **Talks to:** No recorded importers; imported by: tests/simulator/test_shadow_pipeline.py
- **Quality signals:** 336 lines of comprehensive settlement logic. Functions: _load_actuals_for_fixtures, _settle_binary, _settle_multiclass, settle_fixture, run, main. Loads matches.parquet + Sofascore + events to construct actuals. Scores 1X2, double chance, O/U, BTTS, AH, corners/cards/shots, top scorers. Per-market aggregation with Brier/accuracy/log-loss. Type hints throughout. Used by test_shadow_pipeline.py; not imported by production.

#### 🔧 `scripts/prediction/simulate_upcoming.py` — grade B · keep
- **Does:** Runs full simulator (Poisson/Dixon-Coles + Phase 2 corners/cards/shots + Phase 5 player profiles) on upcoming fixtures; outputs shadow predictions to simulator_shadow_log.json.
- **Talks to:** imports: models/simulator/base_rates/card_rates.py, corner_rates.py, lineup_allocator.py, player_profiles.py, shot_generator.py, models/simulator/engine/dixon_coles.py, simulator.py, models/simulator/markets.py. No recorded importers; one-shot runner.
- **Quality signals:** 80+ lines with 3 key functions: _fit_all_models, _predict_lambdas, _find_feature_row, run, main. Imports 6 simulator modules for complete match simulation. Loads features.parquet, fits Poisson/Dixon-Coles per league, runs N_TRIALS simulations per fixture. Deterministic per (match_key, seed) for shadow integrity. Missing: input validation, error handling for missing features.

#### 🟢 `scripts/prediction/standings_generator.py` — grade A · keep
- **Does:** Generates current Serie A standings from matches.parquet; computes position, points, W/D/L, GF/GA/GD, and last-5 form string.
- **Talks to:** imports: config/settings.py. Imported by: scripts/pipeline/run_full_pipeline.py
- **Quality signals:** 164 lines with single public function generate_current_standings. Handles multi-league matches with league filtering (serie_a/Serie A/I1). Deduplicates across data sources (keeps first occurrence). Computes home/away splits (played, W/D/L, GF/GA, PPG). Last-5 form string. Type hints throughout. Atomic write via atomic_write_json. Clear docstring with season parameter.

#### 🟢 `scripts/prediction/weather_integration.py` — grade B · keep
- **Does:** Fetches weather forecasts for match venues via Open-Meteo API (free, no key) with fallback to manual patterns; quantifies impact on goals, home win, cards.
- **Talks to:** imports: config/settings.py. Imported by: scripts/prediction/ensemble_prediction_engine.py, scripts/prediction/generate_epl_supplementary.py, scripts/prediction/predict_unified.py, tests/test_edge_cases.py, tests/test_feature_impact.py
- **Quality signals:** 100+ lines with STADIUM_COORDS hardcoded for 50+ teams (Serie A + EPL). 4 public functions: get_weather_forecast, classify_weather, get_weather_impact, fetch_all_match_weather. Open-Meteo API call with fallback to historical patterns. Weather impact quantified (rain +0.20 goals, wind -0.22 goals, rain +3.2% home win, cold +5% cards). Type hints present. Missing: validation of Open-Meteo API reliability, caching strategy.

### `scripts/betting/` — 28 files

#### 🟢 `scripts/betting/__init__.py` — grade A · keep
- **Does:** Package marker with module docstring documenting betting systems, staking, market analysis, and bet journals.
- **Talks to:** Imported by bankroll_loader.py, verify_invariants.py, monitor.py, notify.py, run_full_pipeline.py
- **Quality signals:** Clean module docstring (2 lines); no implementation; serves as package marker; used as a dependency in multiple pipeline files

#### 🟢 `scripts/betting/auto_settle.py` — grade B · keep
- **Does:** Automatic settlement orchestrator that parses odds from external APIs, matches to pending bets, computes CLV, and settles bets with profit/loss calculation.
- **Talks to:** Imports: config/settings.py (DATA_DIR, atomic_write_json), scripts/betting/bankroll_loader.py (compute_current_bankroll, update_bankroll_json), scripts/betting/bet_journal.py (get_journal_stats, get_pending_bets, get_settled_bets, settle_paper_bets), scripts/betting/inplay.py (backtest), scripts/betting/market_promotion.py (INCUMBENT_LIVE_FROM, evaluate_promotions), scripts/betting/parlay_tracker.py (settle_parlays), scripts/betting/picks.py (settle_picks), scripts/data/results_fetcher.py (fetch_scores, parse_scores, save_results, settle_bets), scripts/utils/match_timing.py (now_local, now_utc, to_utc); Imported by: scripts/pipeline/scheduler.py.
- **Quality signals:** 674 LOC; type-hinted functions; comprehensive settlement logic with multi-source odds handling; no tests but heavily used in scheduler; validates commence_time staleness to prevent prior-season bug

#### 🟢 `scripts/betting/bankroll_loader.py` — grade A · keep
- **Does:** Loads initial bankroll from config and computes current balance by aggregating settled bets from the journal.
- **Talks to:** Imports: config/settings.py, scripts/betting/__init__.py, scripts/pipeline/notify.py; Imported by: auto_settle.py, betting_unified.py, risk_controls.py, run_full_pipeline.py, scheduler.py
- **Quality signals:** ~50 LOC; single-purpose pure functions; clear interface (load_bankroll_config, compute_current_bankroll, get_effective_bankroll); well-documented; no type stubs but straightforward logic

#### 🔧 `scripts/betting/bankroll_simulator.py` — grade B · keep
- **Does:** Monte Carlo ruin simulator that tests thousands of season paths across Kelly fractions to find optimal stake sizing while constraining bankruptcy risk.
- **Talks to:** Imports: config/settings.py; Imported by: tests/test_monte_carlo.py
- **Quality signals:** 402 LOC; type-hinted dataclasses (RuinSimConfig, BetOpportunity); uses numpy/pandas for simulation; intentionally invoked only by test suite for monte carlo validation; not part of live betting loop

#### 🟢 `scripts/betting/benchmark_tracker.py` — grade B · keep
- **Does:** Computes benchmark statistics on betting performance (ROI, win rate, streaks, CLV analysis) from settled bets and generates reports.
- **Talks to:** Imports: config/settings.py, scripts/betting/bet_journal.py; Imported by: scripts/pipeline/telegram_bot.py, web/app.py
- **Quality signals:** 416 LOC; well-organized analysis functions (streak detection, weekly trends, best/worst periods); uses betting journal as single source; no model versioning coupling; outputs comprehensive performance reports

#### 🟢 `scripts/betting/bet_journal.py` — grade A · keep
- **Does:** Canonical bet ledger and single source of truth: records all bets, stores CLV, settles outcomes, and manages model versioning snapshots; exports JSON cache for fast reads.
- **Talks to:** Imports: config/settings.py; Imported by: auto_settle, benchmark_tracker, betting_unified, clv_capture, clv_tracker, ledger, live_bet_context, parlay_generator, health_check, run_full_pipeline, scheduler, telegram_bot, tests/test_bet_journal, web/{advisor, app}
- **Quality signals:** 1341 LOC; no external imports needed (self-contained); comprehensive atomic I/O with fcntl locking; model versioning via git SHA snapshots; settlement validation to prevent stale commence_time bug (documented in code); used by 15+ importers; production-grade locking

#### 🟢 `scripts/betting/betfair_to_comparison.py` — grade B · keep
- **Does:** Adapter from `data/betting/betfair_odds.json` to `data/upcoming/comparison_odds.json`. It takes the latest snapshot per market, maps runners to home / draw / away by normalised team name (not by order), requires the full 1X2 triple and writes `{"book": "Betfair", "odds": {"Home vs Away": {"1x2": {...}}}}`, logging every skipped or unclassified market. Value discovery only: it is deliberately not wired into the betting engine.
- **Talks to:** imports `config/settings.py` (`atomic_write_json`), `config/team_names.py` (`normalize_team`). imported_by: `scripts/pipeline/run_full_pipeline.py` (`run_pre_kickoff`, step 5b: `main`, run only when `fetch_match_odds` returned markets). Its output is read by `web/app.py` (`_load_comparison_odds`, the `/api/projections` price comparison, which refuses a file with no `book` or a sample-book marker).
- **Liveness / State:** Reached from the T-30 run, but it only runs after a fetch that returned markets, so with no Betfair credentials it does not run and `data/upcoming/comparison_odds.json` is not written (the file is absent now). `python -m scripts.betting.betfair_to_comparison` runs it by hand on the existing `betfair_odds.json`.
- **Quality signals:** `tests/test_betfair_to_comparison.py` (event split, runner classification, incomplete markets, duplicate keys). Atomic write; a market it cannot read is skipped with a warning, never written half. The team-name join against real Betfair strings is its stated risk (the docstring says unverified until `--probe` passes); the feed has run live since, but no `comparison_odds.json` is on disk to show the join held.

#### 🟢 `scripts/betting/market_promotion.py` — grade A · keep (added 2026-09-05)
- **What:** the gate by which a PAPER market (player props, first-half angles, exact score…) earns REAL stakes: `evaluate_promotions()` rewrites `data/betting/market_promotion.json` after every `settle_picks` (bar: ≥50 settled, ROI>0, z≥1, CLV>0 when ≥20 closing prices; demotion at 30 real bets < −10%); `journal_promoted()` mirrors a promoted LEAN into the real `bet_journal` (Kelly×0.5, cap 1.5%, `pipeline_status: pick:promoted`, `extra.picks_ref`); `settle_linked()` settles it with the paper entry; `record_card()` renders `/record` and the Monday digest section.
- **Talks to:** Imports: bet_journal.py, betting_unified.py (Kelly), bankroll_loader.py, picks.py (journal path); Imported by: picks.py (`_mirror_if_promoted`, `settle_picks`), telegram_bot.py (`/record`), notify.py (digest). `results_fetcher.settle_bets` skips `picks_ref` entries so its full-time grader never sees a prop.
- **To change the bar:** `PROMOTION_BAR` / `DEMOTION_BAR` here, nowhere else. Never hand-edit the state file.

#### 🟢 `scripts/betting/inplay.py` — grade A · keep (added 2026-09-05)
- **What:** the in-play PAPER engine. Fair 1X2 (and totals, display only) for every live Odds API snapshot from `goal_process.simulate_from_state` (score + minute + red cards on the board — `red_mult` in profile.json is MEASURED by `goal_process --measure-red` — pre-match-market baseline via `market_profile`, closing-snapshot and archived-xG fallbacks), edge vs the de-vigged in-play average, one paper pick per selection per match after a score change (`EDGE_MIN` 5%, `FAIR_MIN` 10%, `MAX_MINUTE` 85, 1X2 only — the totals lines in a snapshot are pre-match lines carried along), flat-stake journal `data/betting/inplay_journal.json`, settle at the whistle with CLV vs the NEXT snapshot, `--backtest` over `data/live/*.json` → `data/models/inplay/backtest.json`. Money never moves here.
- **Talks to:** Imports: goal_process.py (`simulate_from_state`, `market_profile`, `market_probs`), bet_journal.py (`add_bet`, `settle_bet`), betting_unified.py (`PAPER_STAKE`), notify.py (ping, `inplay_pings` state key, default off); Imported by: live_monitor.py (`poll_once` → `on_snapshot` per live snapshot, `settle_for_matchday` before save), web/app.py (`api_live` exposes `inplay_pings` + the backtest verdict; `api_live_config` sets the mode).
- **To change the rule:** the constants at the top; re-run `python3 -m scripts.betting.inplay --backtest` and read the gate before touching pings.

#### 🟢 `scripts/betting/betting_unified.py` — grade A · keep
- **Does:** Main unified betting engine: generates bets by blending multiple prediction sources (models, market wisdom), sizes stakes via Kelly fraction, applies bankroll/risk controls, and outputs bet slips.
- **Talks to:** Imports: config/{leagues, settings}, scripts/betting/{bankroll_loader, bet_journal, clv_tracker, entry_timer, risk_controls}, scripts/pipeline/notify; Imported by: backtest_multimarket, odds_edge_monitor, parlay_generator, run_full_pipeline, tests/test_integration
- **Quality signals:** 3553 LOC; comprehensive classes (BettingConfig, ValueBet, BetSlip, AccumulatorBet, UnifiedBettingEngine); type-hinted throughout; extensive value calculation logic; Kelly sizing; confidence-based filtering; integrates both draw-based and multi-market strategies

#### 🟢 `scripts/betting/clv_capture.py` — grade B · keep
- **Does:** Post-placement CLV capture: reads cached odds snapshots after bets are placed, matches bets to closing odds, computes CLV (closing odds vs placement odds), and records to history.
- **Talks to:** Imports: config/settings.py, scripts/betting/bet_journal.py; Imported by: scripts/pipeline/scheduler.py
- **Quality signals:** 455 LOC; parses bookmaker snapshots; handles multiple bookmakers (Pinnacle, Betfair, etc.); match fuzzy matching for odd naming; CLI interface with argparse; well-structured capture and append logic

#### 🟢 `scripts/betting/clv_tracker.py` — grade B · keep
- **Does:** CLV (Closing Line Value) tracking system: aggregates historical CLV per market, computes statistics (mean, std, N), and identifies sharp edges for market-by-market performance analysis.
- **Talks to:** Imports: config/{leagues, settings}, scripts/betting/bet_journal.py; Imported by: betting_unified.py, run_full_pipeline.py, tests/test_bet_journal
- **Quality signals:** 758 LOC; comprehensive CLV computation with outlier handling; per-market statistics; used by betting_unified for edge weighting; no major issues but moderate complexity

#### ❓ `scripts/betting/entry_timer.py` — grade B · keep
- **Does:** Bet entry timing optimizer: analyzes historical odds snapshots to recommend WHEN to place bets (NOW vs WAIT vs AVOID) based on sharp money velocity and divergence patterns.
- **Talks to:** Imports: none; Imported by: none (standalone analysis module)
- **Quality signals:** 512 LOC; well-structured OddsTimeline and EntryTimingAnalyzer classes; type-hinted; comprehensive odds velocity calculations and recommendation logic; has main block but no importers (analysis tool, not integrated into live betting)

#### 🟢 `scripts/betting/extended_markets.py` — grade A · keep
- **Does:** Extended market generation: derives 24+ non-standard markets (double chance, team totals, HTFT, win-to-nil, corners, etc.) from 1x2 and goal predictions using Poisson/bivariate copula models.
- **Talks to:** Imports: config/{leagues, settings}; Imported by: parlay_generator.py, run_full_pipeline.py, tests/test_monte_carlo
- **Quality signals:** 963 LOC; extensive market generation logic; Poisson+copula joint distributions; 24+ market types; type-hinted; comprehensive market coverage (corners, cards, penalties, handicaps, exact scores); used by parlay generator for expanded combinatorics

#### 🟢 `scripts/betting/italian_market_standards.py` — grade B · keep
- **Does:** Market standardization for Italian bookmakers: filters non-standard Asian/European lines, converts odds to Italian popular formats (O/U 2.5, 1-0 handicaps), ensures only bookmaker-native lines are used.
- **Talks to:** Imports: config/settings.py; Imported by: handicap_model.py, run_full_pipeline.py, tests/{test_betting_logic, test_pipeline}
- **Quality signals:** 472 LOC; defines ItalianBet dataclass; comprehensive line filtering (removes Asian halves, European +1/-1 handicaps); market name normalization; applied to output bets; domain-specific (Italian market knowledge)

#### 🔧 `scripts/betting/ledger.py` — grade B · keep
- **Does:** Financial ledger with atomic caches: provides read API for balance/ROI/settlement stats derived from bet_journal, and rebuild logic to regenerate bankroll.json and history.json caches.
- **Talks to:** Imports: scripts/betting/bet_journal.py; Imported by: none
- **Quality signals:** 598 LOC; comprehensive invariant verification (ledger ↔ bankroll ↔ history); atomic write patterns; settles via bet_journal; detect duplicate keys and stale commence_time bugs; production-grade validation but marked one_shot due to zero importers

#### 🟢 `scripts/betting/live_bet_context.py` — grade B · keep
- **Does:** Live bet context builder: loads pending bets, parlay map, and match metadata; generates narrative commentary on active bets and their parlay membership.
- **Talks to:** Imports: config/team_names.py, scripts/betting/bet_journal.py, scripts/utils/parsing.py; Imported by: scripts/pipeline/scheduler.py
- **Quality signals:** 362 LOC; contextual bet commentary generation; parlay map cross-reference; fuzzy match handling; used by scheduler for live updates; moderate complexity, well-structured

#### 🟢 `scripts/betting/odds_comparison.py` — grade B · keep
- **Does:** Pure, source-agnostic edge engine for the dashboard's odds comparison. `compare_one` scores one model probability against one book price (de-vigged edge, EV, value percent, trust flag and minimum edge per market, odds band, fractional-Kelly stake through `kelly_stake_pct`). `compare_match` maps a `/api/projections` entry to model probabilities for 1X2, BTTS, double chance, multigol, exact score, HT/FT, over/under (derived from the multigol ranges) and the generic markets, and compares each priced outcome. `remove_vig` and `devig_market` de-vig proportionally per complementary group; `best_value_bets` keeps the value ones. No file reads, writes or network.
- **Talks to:** imports `config/comparative_markets.py` (the `odds_comparison` section), `scripts/betting/betting_unified.py` (`calculate_kelly`, lazily). imported_by: `web/app.py` (`/api/projections`: `compare_match`, `best_value_bets`). The odds it is fed come from `scripts/betting/betfair_to_comparison.py`.
- **Liveness / State:** live code path, but the odds leg is dormant here. `web/app.py` calls it only when `data/upcoming/comparison_odds.json` holds odds from a real book (`_load_comparison_odds` refuses fabricated names). That file is written by the Betfair bridge in the pre-kickoff pipeline; none is on disk as of 2026-12-05 and the last Betfair snapshot in `data/betting/betfair_odds.json` is from September. Display only: `betting_unified.py` does not import it, so no bet comes from it.
- **Quality signals:** no tests. De-vig is proportional (the in-play engine moved to the power method on 2026-09-05 because proportional de-vig misreads extreme prices), and the stake suggestion uses its own Kelly settings from the JSON rather than the central ones. The `compare_match` docstring points to a module called `odds_keys`, which does not exist in the repo.

#### 🟢 `scripts/betting/odds_edge_monitor.py` — grade B · keep
- **Does:** Live odds edge scanner: continuously monitors odds for edges (sharp-vs-soft divergence, arbitrage, consensus scoring), triggers alerts, and feeds web dashboard.
- **Talks to:** Imports: config/{leagues, settings}, scripts/betting/betting_unified.py, scripts/pipeline/notify; Imported by: web/app.py
- **Quality signals:** 843 LOC; comprehensive edge detection (divergence, arb, sharp consensus); state machine (scan vs daemon); integration with web app and notifications; well-scoped but moderate complexity

#### 🟢 `scripts/betting/parlay_generator.py` — grade A · keep
- **Does:** Parlay (accumulator) generator: builds multi-leg combinations from value legs using SGP/copula joint probabilities, Monte Carlo simulation, Kelly sizing, and quality filtering.
- **Talks to:** Imports: config/settings.py, scripts/betting/{bet_journal, betting_unified, extended_markets, parlay_tracker}, scripts/utils/{json_utils, parsing}; Imported by: backtest_unified.py, run_full_pipeline.py, tests/test_monte_carlo
- **Quality signals:** 3069 LOC; extensive accumulator logic: SGP models, copula correlations, Monte Carlo simulation, Kelly sizing, quality scoring; comprehensive calibration system (beta_k); market conflict detection; highly sophisticated with strong type hints; load-bearing for parlay betting

#### 🟢 `scripts/betting/parlay_tracker.py` — grade B · keep
- **Does:** Parlay settlement and statistics: records placed parlays, settles outcomes when legs resolve, and computes per-category parlay performance metrics.
- **Talks to:** Imports: config/settings.py; Imported by: auto_settle.py, parlay_generator.py
- **Quality signals:** ~60 LOC; clean settlement API with leg result checking; per-category statistics; simple but essential for parlay tracking

#### 🟢 `scripts/betting/picks.py` — grade B · keep
- **Does:** The pick engine. `build_picks` writes `data/upcoming/picks.json` with one line per upcoming Serie A match: VALUE (the betting engine's own verdict, read from `unified_bet_slip.json` / `betting_candidates.json`, never recomputed), LEAN (best positive-edge row inside the edge band) or NO_EDGE. It prices the model rows of `web/match_markets.py` against a price book from `odds_full.json`, `odds_extra_markets.json` and `pick_markets_raw.json`, and on the T-30 path (`journal=True`) paper-journals LEAN and in-band angles to `data/betting/picks_journal.json` (`journal_lean`). Also `attach_prices` (live pick line and shortlist for the prediction page), `settle_picks` (grades the paper journal) and `picks_record`.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `UPCOMING_DIR`, `atomic_write_json`), `web/match_markets.py` (`assemble_market_inputs`, `build_match_markets`), `scripts/betting/betting_unified.py` (`BettingConfig`, `PAPER_STAKE`, `_league_betting_enabled`, `price_is_takeable`), `scripts/betting/bet_journal.py`, `scripts/betting/market_promotion.py` (`load_state`, `is_promoted`, `journal_promoted`, `settle_linked`, `evaluate_promotions`), `scripts/betting/bankroll_loader.py`, `scripts/data/live_espn.py` (`first_half_score`), `scripts/utils/match_timing.py` (`to_utc`). imported_by: `scripts/betting/betting_unified.py` (`build_picks`: `journal=False` on the morning dry run, `journal=True` on the T-30 save), `scripts/betting/auto_settle.py` (`settle_picks`), `web/app.py` (`attach_prices`, `_match_player`), `scripts/pipeline/telegram_bot.py` (`picks_record`), `scripts/pipeline/notify.py` (`_journal_candidates`), `scripts/betting/market_promotion.py` and `scripts/data/results_fetcher.py` (`PICKS_JOURNAL_PATH`), `scripts/analysis/player_history.py` (name-token helpers). `python -m scripts.betting.picks` takes `--journal`, `--settle`, `--record`, `--league`.
- **Liveness / State:** live. Reached from the pre-kickoff-monitor job (the T-30 `betting_unified` run), the morning / evening runs, the settlement job (`auto_settle`) and `web/app.py`. `picks.json` (atomic write) is read by `web/app.py` (the dashboard `pick` field), the Telegram `/picks` card and `notify`; the other state file is `data/betting/picks_journal.json`.
- **To change which markets are priced, the file is this one (`price_key_for_row`).** How a LEAN is ranked is `rank_candidates`, how a pick is graded `_grade`, what is journaled at T-30 `_journal_candidates`; the edge band comes from `BettingConfig`.
- **Quality signals:** `tests/test_picks.py` (price book, ranking, journal dedup, every grading family), `tests/test_market_promotion.py`, `tests/test_notify_gaps.py`, `tests/test_espn_results.py`, `tests/test_results_fetcher_reach.py`. A slate priced from the free fixtures file (no Odds API key) is shown and journaled, but `price_is_takeable` only accepts the Odds API as a live source, so it does not count as evidence for promotion.

#### 🟢 `scripts/betting/player_predictions.py` — grade A · keep (rewritten on the match record 2026-12-05)
- **Does:** Player floor engine, ten markets, each counted from a column of the ESPN record's player table: anytime goalscorer, anytime assist, shots O0.5/1.5/2.5, shots on target O0.5/1.5, fouls committed O0.5/1.5, fouls drawn O0.5. **A market with no column in the record is not in `TARGETS`** (tackles, passes, duels and interceptions were ten more; the first missing column raised `KeyError` and no player row was served from the rebuild on). A player is priced GIVEN his role: a starter at his prior mean minutes when starting, a substitute at `SUB_MINUTES`; Poisson tail on his own per-90 rate over prior 60+ minute matches (`next_match_priors` for an unplayed match, the `*_p90_prior` columns for a played row); one isotonic map per market PER ROLE, fitted on that role's rows built the way they are served; a player with fewer than ten such matches gets his position's base rate in that role. `validate()` (walk-forward, per role, against the position's rate, match-clustered z) writes `data/models/player_floors/backtest.json`; `validate_halves()` writes `halves_backtest.json`. `match_player_floors` picks the eleven (official sheet, else predicted, else the last one started).
- **Talks to:** Imports: sklearn (isotonic), pandas; reads `player_match_stats.parquet` and `all_shots_with_xg.parquet` (half shares, half truth). Imported by: `web/app.py` (`_player_engine` → /api/projections `player_floors`), `web/match_markets.py` (`match_player_floors`), `scripts/betting/picks.py` through match_markets, `player_prop_odds.py`, `scripts/pipeline/refresh_weekly_data.py` (`step_player_floors`). CLI: `python3 -m scripts.betting.player_predictions validate|validate-halves|calibrate-start`.
- **To add a market, the file is this one, and its column must be one `espn_record.squad_rows` writes** (`tests/test_player_floors.py::test_every_market_is_counted_from_a_column_the_record_writes`); `web/match_markets._PLAYER_MARKET_IT`, `web/app.py::_FLOOR_DISPLAY_MARKETS` and the projections template's `MK_ORDER` are held to the same key set.
- **Quality signals:** Typed; tests cover leak-freedom, next-match priors against the played row, blank counts, roles, per-role calibration, the walk-forward (nothing fitted on the scored season), the projections page's played/upcoming split. Tier of a row is read from the backtest file, never declared.

#### 🟢 `scripts/betting/player_prop_odds.py` — grade B · keep
- **Does:** Player prop odds fetcher: queries Odds API for player prop markets (anytime goal, shots, cards, etc.), matches model predictions to odds, identifies value, and saves bet candidates.
- **Talks to:** Imports: config/{api_keys, settings, team_names}, scripts/betting/{player_predictions, prop_tracker}; Imported by: run_full_pipeline.py, scheduler.py
- **Quality signals:** 707 LOC; API integration (Odds API); player fuzzy matching; model prediction alignment; value identification; proper error handling for API failures; live fetch capability

#### 🟢 `scripts/betting/player_props.py` — grade B · keep
- **Does:** Player props calculator: computes Poisson-based player prop probabilities (anytime scorer, shots O/U, fouls, tackles, etc.) from Sofascore rolling stats.
- **Talks to:** Imports: config/settings.py; Imported by: run_full_pipeline.py
- **Quality signals:** ~200 LOC; Poisson-based probability models; uses Sofascore rolling stats; lightweight alternative to ML models; integrated into pipeline for quick prop calculation

#### 🟢 `scripts/betting/prop_tracker.py` — grade B · keep
- **Does:** Player prop settlement and calibration: settles individual player prop outcomes, computes performance metrics per player/market, and generates calibration adjustments for probability rescaling.
- **Talks to:** Imports: config/{settings, team_names}, scripts/utils/{ledger, parsing}; Imported by: player_prop_odds.py, web/app.py
- **Quality signals:** 632 LOC; outcome evaluation logic; per-player calibration statistics; hypothetical Kelly PnL analysis; used by web app for prop performance reporting

#### 🟢 `scripts/betting/risk_controls.py` — grade B · keep
- **Does:** Risk gates system: checks bankroll drawdown limits, consecutive loss streaks, bankroll floor breaches, and market health conditions to gate new bets.
- **Talks to:** Imports: config/settings.py, scripts/betting/bankroll_loader.py; Imported by: betting_unified.py, scheduler.py
- **Quality signals:** 452 LOC; RiskConfig dataclass with YAML defaults; four gate functions (drawdown, consecutive losses, floor, market health); produces risk_state.json; integrated into betting_unified for pre-bet gating

#### 🔧 `scripts/betting/verify_invariants.py` — grade A · keep
- **Does:** Invariant verification CLI: checks ledger↔bankroll↔history agreement, detects cache drift, validates bet status values, and reports violations with repair instructions.
- **Talks to:** Imports: scripts/betting/__init__.py (via ledger); Imported by: none
- **Quality signals:** 50 LOC; clean CLI interface with --quiet/--json flags; runs ledger.verify_invariants() and formats output; intentionally not imported (run as: python -m scripts.betting.verify_invariants); production utility for ledger repair

### `scripts/analysis/` — 17 files

#### 🟢 `scripts/analysis/__init__.py` — grade A · keep
- **Does:** Module marker with module-level documentation string for analysis package.
- **Talks to:** none
- **Quality signals:** Simple init file with docstring; zero complexity; serves as documentation for package purpose (backtesting, diagnostics, performance reporting, data audits)

#### ⚫ `scripts/analysis/backtest_multimarket.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Backtests 3 betting markets (1X2, O/U 2.5, Asian Handicap) against Pinnacle sharp odds with lineup-adjusted xG comparison.
- **Talks to:** imports: config/settings.py (DATA_DIR, KELLY_FRACTION, atomic_write_json), features/player_xg_model.py (LineupXGPredictor, PlayerXGDatabase), ml/ensemble.py (build_fold_models), scripts/analysis/backtest_unified.py (enable_walk_forward_backtest, predict_ensemble), scripts/betting/betting_unified.py (calculate_kelly, remove_overround), scripts/utils/match_timing.py (now_utc), storage/paths.py (features_path); imported_by: none (hand-run)
- **Quality signals:** Well-structured with edge threshold sweeps, Poisson matrix calculations, situational context tagging. Imports player_xg_model but code snippet shows no usage of it. Has CLI entry point (argparse). Fact card says dead_candidate=true, no importers. Based on code it appears to be an older backtest variant (suggests lineup-adjusted xG comparison) superseded by backtest_unified.py
- **Improve:** If genuinely unused, remove it. If it provides a specific multi-market capability not in backtest_unified, refactor it as a callable mode within backtest_unified rather than a standalone script
- **⚠️ Missing connection:** Imports features/player_xg_model.py without using it; likely superseded by backtest_unified.py which consolidates all backtest modes
- **Verdict reason:** Dead candidate with zero importers (fact card contradiction on imported_by; the fact card is source of truth). Appears superseded by backtest_unified.py. Remove to reduce maintenance burden

#### 🔧 `scripts/analysis/backtest_net_squad_delta.py` — grade B · keep
- **Does:** A/B walk-forward backtest of whether `net_squad_delta_diff` helps the 1X2 CatBoost model. It runs the production `walk_forward_validate` twice on the same folds, params and seeds, once on the locked feature list without the column and once with it, computing the delta fresh with `compute_net_squad_delta` for 2020-21 to 2025-26 (zeros for earlier seasons). Prints last-three-fold accuracy, log-loss, Brier and draw F1, and writes `data/models/universal/net_squad_delta_backtest.json` with a PASS/FAIL verdict. Reads the features frame through `storage.paths.features_path`. Run: `python -m scripts.analysis.backtest_net_squad_delta`.
- **Talks to:** imports `config/settings.py` (`MODELS_DIR`, `atomic_write_json`), `features/transfer_impact_analysis.py` (`compute_net_squad_delta`), `ml/config.py` (`LABEL_MAP`, `ValidationConfig`), `scripts/models/retrain_no_odds_catboost.py` (`load_current_feature_set`, `walk_forward_validate`), `storage/paths.py` (`features_path`). imported_by: nothing. No plist, no string reference.
- **Liveness / State:** hand-run tool; nothing scheduled or imported reaches it (repo-wide grep finds only its own docstring and DATA_CATALOG.md). It is the harness for the gate in `features/build.py`, where `net_squad_delta_diff` and its two side columns are still excluded from the ML feature list. No result file is on disk. Local data only, no network (its inputs are the Transfermarkt transfer and market-value parquets).
- **Quality signals:** no tests. The verdict is the sign of the log-loss change over the last three folds, with no paired test, so it is not the 1X2 release gate (`evaluate_gate` in `scripts/models/retrain_no_odds_catboost.py`) and a PASS here would not by itself clear that gate. `DELTA_SEASONS` is a literal list.

#### 🟢 `scripts/analysis/backtest_unified.py` — grade A · keep
- **Does:** Unified backtesting framework consolidating all backtesting capabilities: walk-forward ensemble accuracy, full betting P&L simulation, real-odds value betting, ML cross-validation, with modes for accuracy/betting/value/ml-walkforward/all.
- **Talks to:** imports: config/settings.py (DATA_DIR, KELLY_FRACTION, MODELS_DIR, atomic_write_json), ml/ensemble.py (WeightedAverageEnsemble, load_fold_model), ml/evaluation.py (_multiclass_brier, expected_calibration_error, ranked_probability_score), ml/poisson.py (poisson_win_prob), ml/walk_forward.py (walk_forward_split), scripts/betting/parlay_generator.py (calibrate_beta_k), scripts/utils/match_timing.py (now_utc), storage/paths.py (features_path); imported_by: scripts/analysis/backtest_multimarket.py, scripts/models/optimize_unified.py and tests
- **Quality signals:** Large, well-structured consolidation of multiple backtest modes. Lazy-loads ML classifier, walk-forward fold models, and isotonic calibrator. Implements multiple backtest modes (accuracy, betting, value, ml-walkforward, all) with clear command-line interface. Data leakage prevention (USE_ISOTONIC_CALIBRATION=False by default). Walk-forward mode support. Used by optimize scripts and integration tests. ~150 lines read shows solid architecture with proper abstraction

#### ⚫ `scripts/analysis/calibration_analysis.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Analyzes and fixes model calibration using temperature scaling and Platt scaling across XG, ML, player XG, and deep learning predictors.
- **Talks to:** imports: config/settings.py, models/deep_learning.py, scripts/prediction/ensemble_prediction_engine.py (EnsemblePredictor, XGPredictor, MLClassifier, PlayerXGPredictor); imported_by: none
- **Quality signals:** Implements CalibrationAnalyzer class with load_data, get_model_predictions, temperature scaling, Platt scaling. Has --fix option for applying fixes. Imports multiple predictor classes. Fact card: dead_candidate=true, zero importers. Code snippet shows it loads predictors but the test set code is incomplete (line 100 cuts off). Suggests this is exploratory Phase 1.2 work that was not integrated into production
- **Improve:** Either integrate calibration fixes into the ensemble pipeline automatically or delete. If calibration remains important, codify the fixes directly into ensemble/walk_forward rather than leaving as standalone analysis
- **⚠️ Missing connection:** Imports ensemble_prediction_engine but no downstream integration; likely abandoned calibration experiment from Phase 1
- **Verdict reason:** Dead candidate with zero importers. Exploratory Phase 1 work that was not integrated. Likely superseded by production calibration in backtest_unified. Remove

#### 🟢 `scripts/analysis/clv_analysis.py` — grade A · keep
- **Does:** Analyzes Closing Line Value (CLV) to determine which bet types beat the closing line, linking CLV data with actual P&L to identify sustained edges vs luck/unluck.
- **Talks to:** imported_by: scripts/pipeline/scheduler.py; imports: none (uses DATA_DIR/BETTING_DIR constants defined inline)
- **Quality signals:** Well-designed analysis: load_clv_with_pnl merges clv_history.json with bet_journal.json, analyze_by_market computes per-market CLV + P&L, analyze_trends detects time-based patterns, analyze_by_edge_bucket and analyze_by_selection provide segmented views. Comprehensive output with generate_full_report and print_report. Used by scheduler. Pure function structure, no external dependencies beyond json/logging

#### ⚫ `scripts/analysis/data_quality_report.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Comprehensive data quality audit: checks parquet row counts, season coverage, null percentages, team name consistency, xG cross-reference (FBref vs Understat), data freshness, and feature performance monitoring.
- **Talks to:** imports: config/settings.py (DATA_DIR, SEASONS), config/team_names.py (TEAM_NAME_MAP), scraper/injuries.py; imported_by: none
- **Quality signals:** Thorough audit with 7 check categories (parquet files, season coverage, null %, team names, xG cross-ref, data freshness, features). Builds TEAM_NAME_VARIANTS from TEAM_NAME_MAP. Code snippet shows check_parquet_files and check_season_coverage functions with proper error handling. Fact card: dead_candidate=true, zero importers. Suggests this is a one-off diagnostic run, not integrated into pipeline
- **Improve:** If data quality monitoring is important, either integrate checks into the pipeline as pre-flight validation or run periodically via scheduler. As-is it's a standalone audit tool that rots. Consider converting to a health_check module if periodic validation is needed
- **⚠️ Missing connection:** Imports feature/understat_features and scraper/injuries but uses them only for checks, not feedback
- **Verdict reason:** Dead candidate with zero importers. One-off diagnostic tool that doesn't integrate into pipeline. If data quality checks are needed, codify them into pipeline health checks or converter. Remove to reduce clutter

#### ⚫ `scripts/analysis/feature_importance_analysis.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Analyzes feature importance using SHAP and CatBoost, identifying noisy features and ranking feature contributions to predictions.
- **Talks to:** imports: config/settings.py (DATA_DIR, MODELS_DIR); imports optional: shap, catboost; imported_by: none
- **Quality signals:** Implements FeatureImportanceAnalyzer with load_data and load_model. Optional SHAP/CatBoost imports with fallback warnings. Loads features.parquet and universal/classifier_extended.cbm. Code snippet shows initialization and basic loading logic. Fact card: dead_candidate=true, zero importers. Phase 1.3 exploration, not integrated
- **Verdict reason:** Dead candidate with zero importers. Exploratory Phase 1.3 work. Feature importance insights are valuable but should be codified into feature selection/engineering rather than left as a standalone analysis tool. Remove

#### 🟢 `scripts/analysis/feedback_analyzer.py` — grade B · keep
- **Does:** The prediction grader. `match_predictions_to_results(league="serie_a")` joins every entry of `data/upcoming/predictions_archive.json` (first-write-wins pre-kickoff snapshots) to the played rows of `data/parsed/matches.parquet` on date plus normalised team names, with a plus or minus three day fallback for moved kickoffs, and grades HOME/DRAW/AWAY from the score. `read_grading_table` reads only the date, team, score and league columns (never `result`) and raises `GradingUnavailable` when the table is missing, unreadable or lacks one of them, so "cannot grade" is never reported as "nothing played". Also `brier_score`, `compute_overall_metrics`, `compute_method_brier_scores`, `compute_factor_effectiveness`, `compute_xg_accuracy`, `compute_factor_count_accuracy`, and `run_feedback_analysis`, which writes `data/feedback/analysis.json`.
- **Talks to:** imports `config/settings.py` (`DATA_DIR`, `atomic_write_json`), `config/team_names.py` (`normalize_team`), `ml/statistical_validation.py` (accuracy and significance helpers, imported lazily), `scripts/utils/json_utils.py` (`load_json_safe`), `scripts/utils/match_timing.py` (`now_utc`). imported_by: `web/app.py` (`_build_track_record`, `api_track_record`, `api_system`), `scripts/pipeline/health_check.py` (`check_predictions_graded`), `scripts/pipeline/learning_loop.py` (`_run_prediction_audit`), `scripts/pipeline/run_full_pipeline.py` (step 29, `run_feedback_analysis`).
- **Liveness / State:** live (web/app.py, the full pipeline and the health check import it). It reads only our own archive and the ESPN-built match table, so no dead source is involved. Its only write is `data/feedback/analysis.json` (atomic). No lock and no cache of its own.
- **To change how a prediction finds its result or what the match table must contain:** edit `match_predictions_to_results` or `GRADER_COLUMNS` in this file.
- **Quality signals:** `tests/test_track_record_grader.py`, `tests/test_feedback_loop.py`, `tests/test_matches_result_column.py`, `tests/test_health_report.py`, `tests/test_build_espn_record.py`. Only `health_check` catches `GradingUnavailable` by name; `web/app.py` and `run_full_pipeline` handle it inside a broad `except Exception` and print the message. Debt: the module docstring names the wrong module path (`scripts.feedback_analyzer`), and it calls `logging.basicConfig` and edits `sys.path` at import time, even when `web/app.py` imports it.

#### ⚫ `scripts/analysis/high_confidence_analyzer.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Analyzes high-confidence predictions strategy: evaluates accuracy ONLY on high-confidence (>65%/70%/75%) predictions to model professional betting approach of quality over quantity.
- **Talks to:** imports: config/settings.py, ml/config.py (LABEL_MAP), scripts/models/train_unified.py (time_series_split); imported_by: none
- **Quality signals:** Implements time-series split validation, trains binary classifiers (CatBoostClassifier) for multiple markets (result, home_clean_sheet, away_clean_sheet, home_scores, away_scores, btts, over_2_5, over_1_5). Has BASE_FEATURES list with ~25 features. Code snippet shows train_binary_model and BASE_FEATURES. Fact card: dead_candidate=true, zero importers. Exploratory analysis of high-confidence strategy
- **Verdict reason:** Dead candidate with zero importers. Exploratory work on high-confidence strategy that was not integrated. Insight (focus on high-confidence predictions) is valuable but should be codified into betting rules or confidence-based filtering in the main pipeline, not left as standalone analysis

#### 🟢 `scripts/analysis/performance_dashboard.py` — grade A · keep
- **Does:** Generates automated performance tracking dashboard: archives predictions, verifies accuracy by confidence level, tracks betting P&L/ROI, detects feature drift, monitors xG correlation and model calibration.
- **Talks to:** imported_by: scripts/pipeline/run_full_pipeline.py; imports: config/settings.py, features/bankroll_manager.py, scripts/utils/json_utils.py (load_json_safe)
- **Quality signals:** Comprehensive dashboard with 8+ check functions: archive_predictions, check_prediction_accuracy, check_betting_performance, check_data_freshness, check_feature_drift, check_confidence_calibration, check_settled_bet_feedback, check_bankroll_health. Loads and merges multiple data sources (predictions.json, archive, results.json, betting history, bankroll). Used by main pipeline. Output to performance_dashboard.json

#### ⚫ `scripts/analysis/performance_tracker.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Analytics and optimization for betting performance: tracks win rate by confidence level, ROI by factor combination, factor performance analysis, backtesting validation, and optimization recommendations.
- **Talks to:** imports: config/settings.py (DATA_DIR), optional pandas; imported_by: none
- **Quality signals:** Implements analysis by confidence (analyze_by_confidence), loads bet history and validation data. Builds defaultdict for confidence metrics. Code snippet shows load_bet_history and load_validation_data functions with pandas optional dependency. Fact card: dead_candidate=true, zero importers. Likely superseded by performance_dashboard.py which provides similar tracking in an integrated way
- **Verdict reason:** Dead candidate with zero importers. Likely superseded by performance_dashboard.py which provides comprehensive tracking integrated into the main pipeline. Duplicate functionality, remove

#### ⚫ `scripts/analysis/player_data_audit.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Audits player data coverage across all seasons: reports per-season row counts in player_stats.parquet and understat_players.parquet, raw HTML file counts, registry coverage, and identifies seasons needing scraping.
- **Talks to:** imports: config/settings.py (DATA_DIR, RAW_HTML_DIR, SEASONS), storage/paths.py (parsed_path); imported_by: none
- **Quality signals:** Implements audit_player_stats_parquet and audit_understat_players functions checking row counts, unique players, season coverage. Defines PLAYER_STATS_SEASONS constraint (seasons >= 2017). Code snippet shows proper data validation with .nunique() counts and missing column handling. Fact card: dead_candidate=true, zero importers. One-shot diagnostic, not integrated
- **Verdict reason:** Dead candidate with zero importers. One-time diagnostic audit. Insights about data coverage should be integrated into data pipeline health checks if ongoing validation is needed. Remove

#### 🟢 `scripts/analysis/player_history.py` — grade A · keep
- **Does:** Player careers from the match record (a man is his `player_id`: fourteen names are carried by two or three players) and what Transfermarkt's dated squad / transfer pages say about him (value by season, contract, arrival fee). Feeds the player page, the Telegram `/player` card and the "facing his former club" context.
- **Talks to:** imported_by: scripts/pipeline/telegram_bot.py, web/app.py (`squad_listing_for`, `career_from_rows`, `detect_career_gaps`, `squad_page_rows`, `arrival_at`); imports: config/team_names.py, scripts/betting/picks.py (`_match_player`, `_tokens`).
- **Quality signals:** No season literal: seasons come from the record (`record_seasons`) and from the files on disk (`transfermarkt_files`). A Transfermarkt row is a player's only on an unambiguous name (`squad_listing_for` on his club's page, `_same_name` elsewhere); a wrong man's number is worse than none. To change how a player is matched to a Transfermarkt page, the file is this one. Tests: `tests/test_player_page.py`, `tests/test_players_page.py`.

#### 🔧 `scripts/analysis/roster_reconciliation.py` — grade B · keep
- **Does:** Hand audit of our scraped 2026-27 transfers against Transfermarkt's own rosters. For each club in `current_league_teams` it fetches the `kader` squad page for `saison_id` 2025 and 2026 (2 s apart), set-diffs the two by player id to get real arrivals and departures, and compares them with the IN and OUT rows of `transfers_<season>.parquet`. Flags: `missing_signing`, `phantom_exit` (headline), `in_not_in_squad` and `missing_departure_youth_churn` (informational). An empty parse is treated as an IP ban and stops the sweep. Writes `data/analysis/roster_reconciliation_<season>.json` (a path relative to the working directory). Run: `python -m scripts.analysis.roster_reconciliation`.
- **Talks to:** imports `config/settings.py` (`atomic_write_json`, `season_file_suffix`), `features/transfer_impact_analysis.py` (`_normalize_name`), `scraper/transfermarkt.py` (`SERIE_A_TEAMS_TM`, `TM_BASE`, `TM_DIR`, `TM_HEADERS`, `current_league_teams`); third party `requests`. imported_by: nothing. No plist, no string reference.
- **Liveness / State:** hand-run tool. A repo-wide grep (excluding `.venv` and `data/`) finds only the `pyproject.toml` mypy override list and DATA_CATALOG.md, which records a run on 2026-07-14. `data/analysis/` does not exist on this machine, so there is no output on disk. Source is Transfermarkt, which still answers from here.
- **Quality signals:** no tests. By its own docstring it checks that our scrape mirrors Transfermarkt, not that Transfermarkt is right, and a window that is open makes both pages moving targets. Pitfall: `PREV_SEASON_ID` and `CURR_SEASON_ID` and the season passed to `current_league_teams` are literals for 2026-27 (only the transfers file name is derived), and the output path depends on the working directory.

#### ⚫ `scripts/analysis/train_draw_specialist.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Trains and validates DrawSpecialist binary classifier for draws using walk-forward cross-validation across seasons 2005-2025, evaluates calibration vs ensemble, backtests on 2023-2025 Pinnacle odds, and tests blended approaches.
- **Talks to:** imports: ml/draw_specialist.py (DrawSpecialist, compute_draw_specific_features); imported_by: none; uses: sklearn.metrics (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss)
- **Quality signals:** Implements complete walk-forward training and evaluation: load_data (features.parquet with result column creation), get_feature_columns (numeric only, excludes match metadata). Computes precision, recall, F1, AUC-ROC, Brier score per fold. Backtests on 2023-2025. Code snippet shows load_data and get_feature_columns with proper filtering. Fact card: dead_candidate=true, zero importers. Suggests this is a specialized model variant that was not integrated
- **Verdict reason:** Dead candidate with zero importers. Specialized model for draw prediction that was not integrated into the ensemble. If draw prediction is important, integrate DrawSpecialist into backtest_unified and ensemble rather than keeping as standalone. Remove

#### ⚫ `scripts/analysis/validate_player_backfill.py` — grade B · keep (CLEANUP_PLAN keep-list, 2026-06-01: valid standalone; reconciled 2026-09-06)
- **Does:** Validates backfilled player_stats.parquet data quality: checks record counts (~12,000+/season), season coverage (2017-2025), key player presence, no duplicates, stat sanity (minutes <=95, xG >=0), 20 teams/season, cross-reference with matches.parquet.
- **Talks to:** imports: storage/paths.py (parsed_path); imported_by: none
- **Quality signals:** Implements 7 validation checks: check_record_counts (warns <10k rows), check_season_coverage (expects 2017-2025 + 2025-2026), check_key_players (spot-check known stars per era with STAR_PLAYERS dict), plus stat sanity and team coverage. Code snippet shows check_record_counts and check_season_coverage with per-season analysis. Fact card: dead_candidate=true, zero importers. One-time backfill validation
- **Verdict reason:** Dead candidate with zero importers. One-time validation of a historical backfill (player_stats.parquet 2017-2025). Unlikely to be reused unless data is re-backfilled. Remove

### `scripts/diagnostics/` — 11 files

#### 🟢 `scripts/diagnostics/__init__.py` — grade A · keep
- **Does:** Package marker documenting that scripts/diagnostics contains diagnostic and backtest scripts producing JSON artifacts for the simulator plan.
- **Talks to:** None — docstring only.
- **Quality signals:** Minimal but correct: docstring explains the module's purpose and artifact destination (data/diagnostics/).

#### 🔧 `scripts/diagnostics/deep_backtest_1x2.py` — grade A · keep
- **Does:** Comprehensive 1X2 backtest harness scoring walkforward models against 5 odds sources (B365 open/close, Pinnacle open/close, Market Max) with per-threshold metrics, bootstrap CIs, Kelly staking, and CLV analysis.
- **Talks to:** Imports: none. Loads CatBoost models and calibrators directly from data/models/walkforward/; reads features_serie_a and features_premier_league parquets. Entry point: main() executed at module level.
- **Quality signals:** 900 LOC, well-structured main flow with clear sections (load_walkforward_proba, deoverround, kelly_stake_fraction, bootstrap_ci, run_league). Type hints present. Proper error handling for missing models/calibrators. Uses environment variables for test variants (WALKFORWARD_SUFFIX, USE_RAW_PROBA). Outputs JSON diagnostics.

#### 🔧 `scripts/diagnostics/deep_backtest_1x2_subset.py` — grade B · keep
- **Does:** Subset breakdown of 1X2 backtest into bet-class (H/D/A), odds-band (favorites/mid/longshots), and model-probability-band slices; computes ROI per slice at edge≥7%.
- **Talks to:** Imports: none. Directly loads CatBoost models and calibrators. Reads features parquets. Module-level execution.
- **Quality signals:** 280 LOC, functional but dense — loads proba inline with minimal helper abstraction. Type hints absent. Replicates load_proba / bootstrap logic from other files (duplication risk). No docstrings for functions. Module-level for-loop processes both leagues inline without function wrapper.

#### 🔧 `scripts/diagnostics/epl_loss_pattern.py` — grade B · keep
- **Does:** Diagnostic to slice EPL 2025-26 season bets by dimensions (matchweek, prob-band, odds-band, calibration-drift) to identify which subsets drive ROI losses at -22%.
- **Talks to:** Imports: ml/feature_selection.py (exclude_odds function), scripts/models/train_walkforward.py (LEAKY_COLUMNS, META_COLUMNS). Loads CatBoost models and matches/features parquets.
- **Quality signals:** 207 LOC, focused script with clear slicing logic. Type hints for main() only. Duplicates kelly-stake and bet-settlement logic. Hardcodes 5% edge threshold. Reads matches.parquet and features_premier_league.parquet; loads fresh_2025_seed42 model variant.

#### 🔧 `scripts/diagnostics/epl_rich_features_test.py` — grade B · keep
- **Does:** Validation gate (M2) for EPL rich-features retrain: cache-busts feature caches, rebuilds features, trains fresh walkforward fold, computes holdout ROI on 2025-26, compares to -22.6% baseline to gate M3/M4 pipeline steps.
- **Talks to:** Imports: ml/feature_selection.py (exclude_odds), scripts/models/train_walkforward.py (LEAKY_COLUMNS, META_COLUMNS). Runs subprocess calls to cli.py and train_walkforward. Reads matches, features, loads CatBoost models.
- **Quality signals:** 313 LOC, structured 5-step validation harness with logging. Type hints for step functions. Subprocess execution adds operational robustness. Duplicates kelly-stake and probability-mapping logic from epl_loss_pattern. Returns gate decision code (0=pass, 2=fail).

#### 🔧 `scripts/diagnostics/epl_targeted_filter.py` — grade B · keep
- **Does:** Filter design and validation for EPL betting: scores all 4 seasons with appropriate fold models, splits discovery/validation/holdout, applies 6 candidate filters, reports ROI per filter per split.
- **Talks to:** Imports: ml/feature_selection.py (exclude_odds), scripts/models/train_walkforward.py (LEAKY_COLUMNS, META_COLUMNS). Loads CatBoost models from walkforward dirs. Reads matches_premiere_league and features_premier_league.
- **Quality signals:** 221 LOC, clear filter-design workflow with apply_filter and report helpers. Type hints absent. Duplicates kelly-stake logic. Handles missing models gracefully. Compares filter variants (v1_drop_home, v2/v3/v4/v5 variants) on holdout set.

#### 🔧 `scripts/diagnostics/paper_trade_draw_boost.py` — grade A · keep
- **Does:** Paper-trade harness for H4 draw-boost fix: compares predictions with and without post-calibration draw boost=0.30 on latest 150 SA matches using walkforward_core; reports side-by-side ROI, win rate, per-bet logs.
- **Talks to:** Imports: ml/walkforward_core (WalkForwardConfig, run_walkforward, apply_calibrator), ml/feature_selection (exclude_odds), scripts/models/train_walkforward (LEAKY_COLUMNS, META_COLUMNS). Loads matches, features_serie_a; executes walkforward pipeline.
- **Quality signals:** 389 LOC, clean harness using walkforward_core as intended design. Type hints present. Helper functions: build_1x2_target, select_features, kelly_stake, implied_prob, select_bet, settle_bet. Well-documented methodology for draw-boost comparison. Reports to data/diagnostics/ CSVs.

#### 🔧 `scripts/diagnostics/print_model_status.py` — grade A · keep
- **Does:** Single-source-of-truth CLI reporting for production model metadata: reads data/models/universal/catboost_no_odds_metadata.json and displays CV metrics, calibration, Kelly ROI, with sanity-check against 55% academic ceiling.
- **Talks to:** Reads: data/models/universal/catboost_no_odds_metadata.json. No imports. Simple standalone utility.
- **Quality signals:** 86 LOC, minimal and focused. No dependencies. Clear documentation of metrics. Graceful error handling (metadata missing). Enforces contract that metadata is source of truth vs. markdown docs.

#### 🔧 `scripts/diagnostics/subset_alpha_fresh.py` — grade B · keep
- **Does:** Deep subset analysis for Series A 1X2: discovery-validation-holdout split-test across 12 binary dimensions, 3 outcome classes, 7 continuous bins, finds effects consistent across splits, outputs data/diagnostics/subset_alpha_findings.json.
- **Talks to:** Imports: ml/feature_selection (exclude_odds), scripts/models/train_walkforward (LEAKY_COLUMNS, META_COLUMNS). Loads matches_serie_a, features_serie_a; loads walkforward fold models from data/models/walkforward/serie_a/1x2__5season_seed42.
- **Quality signals:** 452 LOC, comprehensive subset-analysis harness. Type hints for main() only. Helper functions: kelly_stake, implied_prob, select_bet_from_probs, get_actual_outcome, make_bets_df, slice_stats. Clear discovery/validation/holdout logic with verdict classification (STRONG+, weak+, STRONG-, weak-, —). Duplicates kelly-stake logic.

#### 🔧 `scripts/diagnostics/subset_alpha_search.py` — grade C · **delete**
- **Does:** Deep subset analysis for Series A 1X2: discovery-validation-holdout split-test (identical to subset_alpha_fresh but targeted at Serie A with different model directory).
- **Talks to:** Imports: ml/feature_selection (exclude_odds), scripts/models/train_walkforward (LEAKY_COLUMNS, META_COLUMNS). Loads matches_serie_a, features_serie_a; loads walkforward fold models from data/models/walkforward/serie_a/1x2__5season_seed42.
- **Quality signals:** 456 LOC, near-identical to subset_alpha_fresh and subset_alpha_fresh_epl. No type hints except main(). High code duplication (440+ LOC identical logic). Split-test logic is sound (discovery n≥30, validation/holdout n≥5-10). Clear verdict classification.
- **⚠️ Missing connection:** Exact duplicate of subset_alpha_fresh — no functional difference.
- **Verdict reason:** Redundant duplicate of subset_alpha_fresh. Both target Serie A 1X2 with identical split-test methodology. No distinguishing features. Keeping subset_alpha_fresh; delete subset_alpha_search to eliminate dead duplication.

#### 🔧 `scripts/diagnostics/validate_walkforward_core.py` — grade A · keep
- **Does:** Validation test for walkforward_core migration: runs new ml/walkforward_core.run_walkforward on Series A 1X2 against baseline, gates H3 refactoring by accuracy within 0.5pp.
- **Talks to:** Imports: ml/walkforward_core (WalkForwardConfig, run_walkforward), ml/feature_selection (exclude_odds), scripts/models/train_walkforward (LEAKY_COLUMNS, META_COLUMNS). Reads features_serie_a; compares against data/models/walkforward/run_summary_5season_seed43.json.
- **Quality signals:** 124 LOC, focused validation script. Type hints present. Clear helpers: build_1x2_target, select_features. Single-fold fast validation (2024-2025 only). Hardcoded baseline path and acceptance threshold (0.5pp). Proper logging. Exit codes: 0=pass, 1=error.

### `scripts/utils/` — 13 files

#### ⚫ `scripts/utils/__init__.py` — grade A · keep
- **Does:** Empty package marker for the scripts.utils module.
- **Talks to:** No imports or exports.
- **Quality signals:** File is intentionally empty (one line docstring); no code to grade. This is standard Python package initialization.

#### 🔧 `scripts/utils/alert_system.py` — grade B · keep
- **Does:** Sends email/console/file alerts for high-value betting opportunities and weekly performance summaries via SMTP.
- **Talks to:** Imports config/settings.py (DATA_DIR), features/bankroll_manager.py (get_performance_stats, load_history). No importers recorded.
- **Quality signals:** 436 lines, 12 functions, good docstrings and type hints. Proper email/SMTP logic, deduplication tracking, HTML formatting. No syntax errors visible. Minor: hardcoded SMTP defaults; min_value/confidence thresholds could be config-driven. No unit tests.

#### 🟢 `scripts/utils/data_validator.py` — grade A · keep
- **Does:** Post-pipeline data integrity checker that validates predictions, odds, probability sums, field completeness, staleness, cross-file coverage, and league consistency across JSON outputs.
- **Talks to:** Imports config/leagues.py, config/team_names.py, scripts/utils/json_utils.py. Imported by scripts/pipeline/run_full_pipeline.py.
- **Quality signals:** 331 lines, 10+ functions with clear separation of concerns (_check_* patterns). Strong docstrings on public API (validate_pipeline_output). Type hints throughout (dict[str, list], set[str]). Handles multiple JSON schemas robustly; uses safe loader. No dead code or duplicates visible.

#### 🧪 `scripts/utils/error_handling.py` — grade B · edit
- **Does:** Production error management providing data validators, API retry logic with exponential backoff, graceful degradation fallbacks, feature availability tracking, and system health checks.
- **Talks to:** Imports config/settings.py (DATA_DIR). Imported by tests/test_pipeline.py and tests/test_edge_cases.py.
- **Quality signals:** 559 lines, 25+ functions/classes. Good type hints, docstrings, and error hierarchy (DataValidationError, APIError, FeatureUnavailableError). Implements retry decorator, cache-or-fetch pattern, feature status tracking. Minor: hardcodes VALID_SERIE_A_TEAMS instead of importing from config/team_names.py; FeatureStatus class lacks unit tests.
- **Verdict reason:** Solid error management library currently isolated to test usage. Should be activated in main pipeline for production robustness. Hardcoded team list should source from config/team_names.py.

#### 🟢 `scripts/utils/install_launchd.py` — grade A · keep
- **Does:** Installs the pipeline's launchd jobs on this machine. The files `config/launchd/com.seriea-pipeline.<job>.plist` are templates (`__PYTHON__`, `__REPO__`, job-specific keys only); `render` fills them and adds what every job shares (environment, `WorkingDirectory`, `logs/launchd-<job>.log`), as sorted XML. `install` lints with `plutil`, boots the old job out, writes `~/Library/LaunchAgents/<label>.plist` atomically, bootstraps `gui/$UID` and checks it loaded; jobs in `RETIRED_JOBS` are booted out and removed.
- **Talks to:** no project imports (`launchctl` and `plutil` through an injectable runner). imported_by: `scripts/pipeline/health_check.py` (`check_launchd_plists`: `job_status`, `template_paths`, `launchctl_listing`, `RETIRED_JOBS`, `Machine.installed`). Run by hand as `.venv/bin/python scripts/utils/install_launchd.py` with `--dry-run`, `--status`, `--uninstall`, `--only`, `--skip`, `--python`, `--force`, `--allow-worktree`.
- **Liveness / State:** live through the health-monitor job (`monitor.py` to `health_check.py`), which renders each template and compares it with the installed copy; the installer itself is a hand-run tool. State: the interpreter of the last install in `data/monitoring/launchd_install.json` (it sticks for later runs) and the plists in `~/Library/LaunchAgents/`.
- **To change what a job runs or when, edit its template under `config/launchd/`, not this file.** Which jobs are retired is `RETIRED_JOBS`; what every job gets is `render_job` / `common_environment`.
- **Quality signals:** `tests/test_install_launchd.py`, `tests/test_launchd_plists_vendored.py` (holds the RunAtLoad rule), `tests/test_serie_a_only.py`. Idempotent: a loaded job whose file equals the render is left alone, and a running non-KeepAlive job is deferred unless `--force`.

#### 🟢 `scripts/utils/json_utils.py` — grade A · keep
- **Does:** Lightweight JSON I/O utility providing a safe loader that returns empty dict on missing/corrupt files.
- **Talks to:** No imports. Imported by 10 modules: feedback_analyzer.py, performance_dashboard.py, parlay_generator.py, weight_optimizer.py, monitor.py, telegram_bot.py, generate_epl_supplementary.py, generate_unified_report.py, data_validator.py, web/advisor.py.
- **Quality signals:** 20 lines, single function load_json_safe(). Excellent design: handles FileNotFoundError, JSONDecodeError, OSError; supports default override via sentinel _MISSING; type hints with Any. Used widely across high-level modules (10 importers). No dead code.

#### 🟢 `scripts/utils/ledger.py` — grade A · keep
- **Does:** Persistent JSON ledger helpers for reading/writing arrays, used by betting and substitution tracking modules to maintain append-only logs.
- **Talks to:** Imports config/settings.py (atomic_write_json). Imported by scripts/betting/prop_tracker.py, scripts/data/substitution_tracker.py.
- **Quality signals:** 37 lines, 2 functions. Type hints (List[dict]), docstrings. Safe fallback on missing/corrupt JSON. Handles directory creation. No dead code. Used by 3 betting/feature modules.

#### 🟢 `scripts/utils/logging_config.py` — grade A · keep
- **Does:** Centralized logging configuration with colored console output, rotating file handlers, JSON structured logging, and specialized loggers for API calls, performance metrics, and betting operations.
- **Talks to:** No imports. Imported by scripts/pipeline/run_full_pipeline.py.
- **Quality signals:** 354 lines, 6 classes plus 6 functions. Full type hints, excellent docstrings (ColoredFormatter, JSONFormatter, APICallLogger, PerformanceLogger, PipelineLogger). Creates rotating file handlers with size limits; ANSI color codes for console; structured JSON logging. Has __main__ test block. No dead code.

#### 🟢 `scripts/utils/match_timing.py` — grade A · keep
- **Does:** Match timing classification and filtering that categorizes matches into windows (far/approaching/imminent/live/completed) based on kickoff time and filters out live/completed matches from pre-match processing.
- **Talks to:** No imports. Imported by scraper/footballdata_lineups.py, scraper/lineup_fetcher.py, scraper/espn_lineups.py, scripts/pipeline/run_full_pipeline.py.
- **Quality signals:** 111 lines, 3 functions. Type hints (Optional[datetime], Tuple[Dict, int]). Good docstrings with threshold documentation. Handles ISO 8601 parsing safely with fallback. Uses timezone-aware datetime. No dead code or edge case gaps.

#### 🟢 `scripts/utils/parsing.py` — grade A · keep
- **Does:** Lightweight parsing utilities: extracts numeric lines from market strings (e.g., Over 2.5 becomes 2.5) and generates MD5-hashed cache file paths.
- **Talks to:** No imports. Imported by scripts/betting/live_bet_context.py, scripts/betting/parlay_generator.py, scripts/betting/prop_tracker.py, web/app.py.
- **Quality signals:** 36 lines, 2 functions. Type hints (Optional[float]), clear docstrings with examples. Regex-based line extraction handles +/- prefixes and decimal points. MD5 cache path is deterministic and safe. No dead code.

#### 🟢 `scripts/utils/scraper_state.py` — grade A · keep
- **Does:** Failed download tracking helper for scraper retry logic; stores and loads persistent JSON dict of failed URLs for subsequent retry attempts.
- **Talks to:** Imports config/settings.py (atomic_write_json). Imported by scripts/data/scrape_sofascore.py.
- **Quality signals:** 26 lines, 2 functions. Type hints (dict), docstrings. Safe JSON fallback on corrupt/missing files. Handles directory creation. No dead code. Directly used by 3 data scrapers for fault tolerance.

#### 🔧 `scripts/utils/squad_maintenance.py` — grade B · keep
- **Does:** Squad data quality utilities for checking freshness, validating against Understat xG data, identifying missing/stale teams, and printing injury summaries.
- **Talks to:** Imports config/settings.py (DATA_DIR), config/team_names.py (SERIE_A_2025_26, normalize_team). No importers recorded.
- **Quality signals:** 196 lines, 4 functions. Good docstrings, minimal type hints (should add List[Dict], Dict, etc). Uses pandas for Understat data. Includes emoji console output for visual feedback. Minor: hardcoded UNDERSTAT_TEAM_MAP should be in config; error handling is basic (print statements instead of logging).

#### 🟢 `scripts/utils/state_backup.py` — grade A · keep
- **Does:** Daily off-disk snapshot of the small state that cannot be re-derived. `run()` tars `data/betting`, `data/fantacalcio`, `data/monitoring` and `data/pipeline_state.json` into `state_<UTC stamp>.tar.gz` under the iCloud Drive folder `seriea-backups` (override with `SERIEA_BACKUP_DEST` or the `dest` argument), writing a `.part` file and renaming it, then keeps the newest `KEEP` archives and writes the heartbeat `data/monitoring/state_backup.json` (`ran_at`, `dest`, `bytes`, `kept`). It exits loudly when the destination's parent (iCloud Drive) is missing. `python -m scripts.utils.state_backup` prints the archive path.
- **Talks to:** imports `config/settings.py` (`atomic_write_json`). imported_by: nothing. invoked by launchd job `com.seriea-pipeline.state-backup` (daily 04:45, `python -m scripts.utils.state_backup`).
- **Liveness / State:** live, it is a launchd root. Its heartbeat is read by `check_state_backup` in `scripts/pipeline/monitor.py` (WARNING when no backup has run or the last one is over 50 hours old). Keeps the archives and the heartbeat; no lock.
- **Quality signals:** `tests/test_ops_guards.py` (archive created, rotation and heartbeat, loud failure when the destination parent is missing). Observation: `TARGETS` does not include `data/predictions/` (the prediction and component ledgers), `data/upcoming/predictions_archive.json` or `data/feedback/`, although the module docstring lists the prediction ledgers among what is covered; the archive is written first-write-wins, so it cannot be rebuilt.

### `scripts/fantacalcio/` — 17 files

> Fantacalcio (fantasy football) toolset for Serie A, separate from the betting pipeline. The `fanta-tracker` launchd job runs `scripts.fantacalcio.tracker`; the other modules are its helpers, the auction tools and hand-run checks.

#### 🔧 `scripts/fantacalcio/backtest.py` — grade D · candidate for deletion
- **Does:** Walk-forward backtest of the auction projection against the fantacalcio.it fantavoto: for each auction from 2018 to 2025 it truncates the Understat history below that year, runs `build_auction_board.outfield_projection`, links the pool to the official voti totals by name (`namematch`) and scores Spearman and top-K realised bonus against a previous-season baseline. Modes: no flag writes `data/fantacalcio/backtest_folds.csv`, `--compare` compares candidate models and writes `backtest_candidates.csv`, `--simulate` replays eight auctions of board against room prices on the 2026-27 listone price ladder and writes `backtest_auctions.csv`.
- **Talks to:** imports `scripts/fantacalcio/build_auction_board.py` (as `B`: `outfield_projection`, `load_listone`, `DECAY`, `NT`), `scripts/fantacalcio/namematch.py`, `scripts/fantacalcio/voti.py` (`fetch`, cached parquet or fantacalcio.it). imported_by: nothing. The string `scripts/fantacalcio/backtest.py` in `scripts/fantacalcio/build_auction_board.py` is a label stamped into the payload, not a call. No plist, scheduler stage, route or subprocess runs it.
- **Liveness / State:** hand-run tool, broken today: every mode goes through `fold()`, which reads `data/parsed/understat_players.parquet`, a file nothing writes any more (Understat is behind a data-less page, its job is retired in `scripts/utils/install_launchd.py`). The three CSV outputs on disk date from 2026-08-26 and are read only by `build_auction_board._backtest_summary`.
- **Verdict reason:** candidate for deletion: unreached, its only input for the projection (Understat) is gone, and its only consumer is `build_auction_board.py`, itself unreached.
- **Quality signals:** no tests. It deliberately leaves the target season out of each fold (the history is cut before `ty`); the docstring says the live board has more information than any fold, so its numbers are a floor.

#### 🔧 `scripts/fantacalcio/build_auction_board.py` — grade D · candidate for deletion
- **Does:** Builds the 2026-27 auction board `data/fantacalcio/auction_board.json`: reads the fantacalcio.it listone xlsx (`data/fantacalcio/listone_2026_2027.xlsx`), projects bonus points per player from multi-season Understat player-seasons (outfield) and FBref goalkeeper match stats, blends Transfermarkt market values, the wiki transfers parquet, the newest Transfermarkt injury snapshot and the fantacalcio.it media voto (`voti.load`), then prices credits, finds the optimal 25 and walk-away prices, with a threshold model for the modificatore di difesa. CLI: `--budget`, `--teams`, `--mod-difesa`, `--clean-sheet-bonus`, `--listone`, `--out`. Its payload quotes the backtest CSVs through `_backtest_summary`.
- **Talks to:** imports `config.settings` (`atomic_write_json`, `season_file_suffix`), `config.team_names.normalize_team`, `scripts/fantacalcio/namematch.py` (`build_index`, `match_one`, `norm`, `parse_listone`), `scripts/fantacalcio/voti.py`. imported_by: `scripts/fantacalcio/backtest.py` only. No launchd job, scheduler stage, `web/app.py` route, bot command or subprocess runs it (checked with `/usr/bin/grep -rn` over the repo, `web/app.py`, `scripts/pipeline/telegram_bot.py` and `scripts/fantacalcio/tracker.py`; the `/fantacalcio` route only says in a docstring that the script survives).
- **Liveness / State:** hand-run tool for a finished event (the auction was 2026-09-02) and it cannot run today: `outfield_projection` reads `data/parsed/understat_players.parquet` and `gk_projection` reads `data/parsed/goalkeeper_stats.parquet`, and neither file exists. Understat serves a data-less page (its `refresh-understat` job is in `RETIRED_JOBS` of `scripts/utils/install_launchd.py`), the goalkeeper file came from the FBref match-report parser and FBref refuses this machine, and `wiki_transfers_2026_2027.parquet` is also absent from `data/external/transfermarkt/`. The Transfermarkt market-value and injury snapshots and the cached voti parquets it reads are present. The live `auction_board.json` is now only annotated in place by `import_rosters.sync_mercato` and read by the tracker, the advisor and the news module; rerunning this builder would overwrite those annotations (placeholder pids, club moves, `mercato_synced_at`).
- **Verdict reason:** candidate for deletion: unreached by any job or page, its projection inputs (Understat, FBref goalkeeper stats, wiki transfers) no longer exist on disk and nothing writes them, and the auction it priced is over; the live board file is maintained by `import_rosters` and is in the state backup, and git keeps the code. A next-summer auction would need the projection rebuilt on the ESPN record first.
- **Quality signals:** no tests. Hard-coded 2026 content: `TARGET_YEAR = 2026`, the `ALIAS_U` / `BLOCK_U` name patches and the 2026-27 listone path. Several parameters are documented as measured on past seasons; do not quote them from here, the backtest CSVs are the source.

#### 🔧 `scripts/fantacalcio/build_auction_page.py` — grade D · candidate for deletion
- **Does:** Renders `data/fantacalcio/auction_board.json` into a self-contained phone page `data/fantacalcio/asta_2026.html` (optional `--fragment` body-only copy) from `scripts/fantacalcio/auction_page_template.html`: per-player room, model price, walk-away, last-season voti line, three-season history, round consistency from the 2025-26 round parquets, foreign-league line from Understat, and a hand-typed `OVERRIDES` table of caps and notes for the players one August 2026 report discussed. Auction state lived in the browser's localStorage.
- **Talks to:** no project imports (pandas, json, argparse only). imported_by: nothing. Nothing launches it: no plist, scheduler stage, `web/app.py` route, bot command or subprocess names it (repo-wide `/usr/bin/grep -rn`, `web/app.py`, `scripts/pipeline/telegram_bot.py`, `scripts/fantacalcio/tracker.py`). The `/asta`, `/fanta` and `/fantacalcio` routes now render the `fantacalcio.html` template, not this page.
- **Liveness / State:** hand-run one-shot for the finished 2026-09-02 auction, and it fails today: `build()` reads `data/parsed/understat_players.parquet` unconditionally, that file does not exist (Understat refuses this machine, its refresh job is retired). The last output `data/fantacalcio/asta_2026.html` dates from 2026-09-01 and nothing reads it. It also reads `data/fantacalcio/voti/stats_*.parquet` (fantacalcio.it cache, present).
- **Verdict reason:** candidate for deletion: unreached, crashes on the missing Understat file, and its content is a one-off page (typed notes on named players) for an auction that is over.
- **Quality signals:** no tests. The `OVERRIDES` notes are prose with 2026 figures typed in, so they cannot be refreshed by a rebuild.

#### 🟢 `scripts/fantacalcio/import_rosters.py` — grade B · keep
- **Does:** Loads the league's hand-dropped Leghe exports and keeps the board in step with the live listone. `import_rosters()` reads the "Rose" xlsx (`data/fantacalcio/league_rosters_source.xlsx`, one 3-column block per team) and matches every name to a board id (an unmatched or ambiguous name is reported, never dropped), writing `data/fantacalcio/league_rosters.json` (all squads) and `my_team.json` (my squad in the shape the tracker and advisor read). `sync_mercato()` (weekly TTL, `MERCATO_TTL_H`) fetches the fantacalcio.it quotazioni page with `curl_cffi`, parses it (`parse_quotazioni`, sentinel checks, None on a break) and annotates `auction_board.json` in place: arrivals, club moves, placeholder-pid adoption, then DEPARTED marks from the wiki-transfers parquet (`_mark_departures`). `import_calendars()` parses the two league calendar xlsx files into `league_schedule.json`. CLI: no flag imports rosters, `--sync-mercato`, `--calendars`.
- **Talks to:** imports `config.settings` (`atomic_write_json`, `season_file_suffix`), `scripts/fantacalcio/namematch.py` (`norm`). imported_by: `scripts/fantacalcio/tracker.py` (`sync_mercato`, then `import_rosters` when the board changed, at the top of every `_push_xi_advice`). Reads `data/external/transfermarkt/wiki_transfers_<season>.parquet` and `data/fantacalcio/probabili.json` for the departure pass.
- **Liveness / State:** live through `fanta-tracker` (`scripts/fantacalcio/tracker.py`, four runs a day, the TTL makes the fetch weekly); the xlsx imports are manual and the league page 404s anonymously, so the only refresh path for rosters and calendars is dropping a fresh export. Writes `league_rosters.json`, `my_team.json`, `league_schedule.json` and the board, all with `atomic_write_json`. Today `wiki_transfers_2026_2027.parquet` is absent from `data/external/transfermarkt/`, so the departure pass is skipped with a printed line while arrivals and club moves still sync.
- **To change X:** to change which team is "mine" or the budget, edit `MY_TEAM` and `BUDGET`; to change the quotazioni parse, `_QROW` / `parse_quotazioni`; to change the calendar layout it expects, `parse_calendar_xlsx`.
- **Quality signals:** `tests/test_fanta_tracker.py` covers `parse_quotazioni`, `_apply_live`, `_mark_departures` and the calendar parser; `sync_mercato` itself and the roster xlsx import path have no test. `sync_mercato` never destroys (a failed fetch changes nothing; rows are annotated, auction prices stay frozen on purpose). Debt: `MY_TEAM = "Whisky Palermo"` is a literal, and `import_rosters` raises `SystemExit` if it is not in the export.

#### 🟢 `scripts/fantacalcio/lineup_check.py` — grade B · keep
- **Does:** Fantacalcio consumer of the betting pipeline's confirmed line-ups, plus two other T-60 helpers. `run_official_lineup_check()` reads `data/upcoming/confirmed_lineups.json` (refused when older than `MAX_FEED_AGE_H`), maps the feed's full names onto board players by an accent-folded, token-suffix, club-scoped match that must be unique on both sides, turns them into p_play overrides (`official_xi` 0.97, `official_bench` 0.15, `official_out` 0.03, the last only when the club matched well enough), rebuilds the advice with `build_advice(official=...)` before the league deadline (the round's first kickoff), refreshes `xi_advice.json`, `rivals.json` and the ledger, and pushes a diff when the XI or a P(win) moved by `P_WIN_ALERT_DELTA`. `run_scorer_props_check()` fetches anytime-scorer odds near kickoff and rebuilds `scorer_edges.json`. `run_screenshot_reminder()` nudges once per round to send the opponent's formation photo before the lock.
- **Talks to:** imports `config.settings.atomic_write_json`, `config.team_names.normalize_team`, `scripts/data/odds_fetcher.py` (`SCORER_ODDS_FILE`, `fetch_anytime_scorer_odds`), `scripts/fantacalcio/pred_ledger.py` (`snapshot`), `scripts/fantacalcio/probabili.py` (`feed_age_h`), `scripts/fantacalcio/tracker.py` (`_advice_diff`, `_vs_block`, `_feed_age_line`, `_stamp_and_write_rivals`, `_SCHIERA_BTN`), `scripts/fantacalcio/xi_advisor.py` (`build_advice`, `build_rivals`, `build_scorer_edges`, `SCORER_EDGES`, `_deaccent`), `scripts/pipeline/notify.py` (`notify`). imported_by: `scripts/pipeline/scheduler.py` (the lineup-fetch stage, after a sheet is confirmed, inside a try that must never touch betting), `scripts/fantacalcio/xi_advisor.py` (`_match_one`, `_tokens`).
- **Liveness / State:** live through the scheduler's lineup stage (`scripts/pipeline/scheduler.py`, pre-kickoff monitor). It reads the lineup file the betting pipeline writes, whose chain is ESPN, then football-data.org, then API-Football since 2026-12-05 (the module docstring still says sofascore-sourced: out of date). `run_scorer_props_check` returns early with no Odds API key (`fetch_anytime_scorer_odds` gives `{}`), and `data/fantacalcio/scorer_odds_raw.json` and `scorer_edges.json` were last written in September, before the paid plan ended on 2026-09-30. A rebuild of the edges would also fail today: `xi_advisor.build_scorer_edges` reads `data/parsed/understat_players.parquet`, which does not exist (the scheduler's guard logs the failure). Keeps latches in `data/fantacalcio/xi_notify_state.json` (`official_sig`, `p_win`, `shot_reminder`) and reads `rival_modules.json`.
- **Quality signals:** `tests/test_fanta_tracker.py` (override tiers and matching, reminder window, P(win) move helper; `run_official_lineup_check` itself is not tested). Atomic state writes; every entry point returns a status line for the scheduler log and swallows its own failures; a name ambiguity fails open. The tracker owns the first push: this module stays silent until the baseline push for the round exists.

#### 🟢 `scripts/fantacalcio/live_scores.py` — grade B · keep
- **Does:** Despite the name this is the per-round published voti and fantavoti parser, not a live-score feed. `fetch_round(season, rnd)` downloads `fantacalcio.it/voti-fantacalcio-serie-a/<season>/<rnd>` (curl_cffi, Chrome impersonation), parses every player row (voto with the `sv` sentinel rejected outside 0-10, cards, bonus points, published fantavoto) and caches `data/fantacalcio/voti/round_<season>_<rr>.parquet`; `played_rounds(season)` walks rounds until the first unplayed one.
- **Talks to:** No project imports; imported_by scripts/fantacalcio/tracker.py (fetch_round, played_rounds). scripts/fantacalcio/xi_advisor.py reads the same parquets directly without importing it.
- **Liveness / State:** Live: the fanta-tracker launchd job calls it on every run. A cache younger than `FINALIZE_H` is re-fetched and rewritten only when the content changed, so it converges on the final voti; an unplayed round and a broken selector both return too few rows and are treated as not played. fantacalcio.it answers on this machine (the current season's round files are rewritten by the tracker job).
- **Quality signals:** Covered by tests/test_fanta_tracker.py. Retries transient network errors three times and falls back to the cache. The parquet write is not atomic (readers in xi_advisor skip an unreadable file). The scoring table was reconciled against published fantavoti, as the docstring says.

#### 🟢 `scripts/fantacalcio/namematch.py` — grade B · keep
- **Does:** Player-name matching helpers for the Fantacalcio listone: `norm` (ASCII-folds, drops apostrophes, lower-cases), `parse_listone` ("Martinez L." to surname plus initials), `build_index` and `match_one` (scores candidates by surname block, initials and club, returns the best row or None). Pure functions, no file or network access.
- **Talks to:** No project imports; imported_by scripts/fantacalcio/backtest.py, scripts/fantacalcio/build_auction_board.py, scripts/fantacalcio/import_rosters.py, scripts/fantacalcio/trades.py.
- **Liveness / State:** Live through the fanta-tracker job: scripts/fantacalcio/tracker.py calls `import_rosters` and `build_trades` inside its run, and both import `norm`. Stateless.
- **To change how a listone name is folded or matched to a full name:** edit this file; the matchers in scripts/fantacalcio/xi_advisor.py and scripts/fantacalcio/lineup_check.py are separate implementations.
- **Quality signals:** No test names it directly (trades uses `norm`, so tests/test_fanta_tracker.py touches it only that way). Bug: the whitespace collapse in `norm` is a no-op (the raw string `r"\\s+"` matches a literal backslash), so a name with punctuation beside a space keeps a double space; token matching uses `split()` and is unaffected, exact-string comparisons such as `trades._resolve` are not. Dense style with almost no docstrings.

#### 🟢 `scripts/fantacalcio/news.py` — grade B · keep
- **Does:** Player news for my saved squad: fetches the Gazzetta, Corriere dello Sport and Tuttosport football RSS feeds (curl_cffi, no key), keeps items whose title or description names a rostered player by surname with word boundaries, merges them into a 14-day accumulator `data/fantacalcio/news.json` (deduped by link, newest first), and classifies roster risks (`classify_risk`, `risk_hits`: injury, transfer out, suspension; the surname must be in the title). `roster_for_news` joins `my_team.json` to `auction_board.json`. CLI: `python -m scripts.fantacalcio.news`.
- **Talks to:** config/settings.py (atomic_write_json); imported_by scripts/fantacalcio/team_pulse.py (FEEDS, _parse_feed), scripts/fantacalcio/tracker.py (fetch_news, roster_for_news, risk_hits), scripts/fantacalcio/xi_advisor.py (_surname, risk_hits via `_news_caps`), web/app.py (`/api/fantacalcio/news`).
- **Liveness / State:** Live: the fanta-tracker job refreshes it every run and pushes risk alerts, and `web/app.py` can refresh it on request. State is `news.json`. A failing feed is skipped and the cache keeps accumulating. The feeds are public newspaper RSS, not one of the sources CLAUDE.md lists as refusing this machine.
- **To change which feeds are read or which words raise a roster risk:** edit `FEEDS` and `_RISK` in this file.
- **Quality signals:** Covered by tests/test_fanta_tracker.py. The module docstring is out of date: it says nothing downstream computes on the news, but `_news_caps` in scripts/fantacalcio/xi_advisor.py reads `news.json` and caps a named player's p_play (`P_NEWS_CAP`) for an injury or suspension headline, so the news moves the advice. Only items that match a rostered player are stored, so the cache is not a general news archive (team_pulse fetches the same feeds itself).

#### 🟢 `scripts/fantacalcio/player_rates.py` — grade B · keep
- **Does:** Per-player goal and assist rate priors (xG and assists per 90, minutes per appearance, shrunk toward the league mean, with a moment-matched multiplier for P(goal) and P(assist)) used by the XI advisor to tilt expected fantavoto. `load_rates(refresh)` returns the payload and rebuilds when the source parquet's mtime moves; `p_from_lam` is the Poisson at-least-one. Reads `data/external/sofascore/player_match_stats.parquet`; writes the cache `data/fantacalcio/player_rates.json`. CLI: `python -m scripts.fantacalcio.player_rates`.
- **Talks to:** config/settings.py (atomic_write_json); imported_by scripts/fantacalcio/xi_advisor.py.
- **Liveness / State:** Live: xi_advisor is on the tracker, web and Telegram paths. The cache stores `source_mtime`, so it is a watermark cache, not a build-once snapshot. Source state: the parquet keeps its old Sofascore path but every row is now written by `build_espn_record` (`source="espn"`, xG from our own shot model), so the input still exists and is current.
- **Quality signals:** Covered by tests/test_fanta_tracker.py. The docstring is out of date: it says the table is Sofascore data with xG only from 2022-23 and that a blank xG means no shots; those facts were measured on Sofascore rows and were not re-measured on the ESPN-built rows, and `ERA_START` (2022-07-01) is still applied to them.

#### 🟢 `scripts/fantacalcio/pred_ledger.py` — grade A · keep
- **Does:** Prediction ledger for the fantacalcio advisor: freezes each giornata's forecast, then grades it against the published voti. `snapshot(adv, riv)` stores every roster player's predicted p_play (with its source), conditional fantavoto and slot, overwrites freely while the round's original first kickoff is ahead and refuses afterwards (a round never snapshotted pre-kickoff stays a hole, never a backfill). `reconcile()` joins frozen rounds with `data/fantacalcio/voti/round_<season>_NN.parquet` after `RECONCILE_GRACE_DAYS`. `reconcile_h2h()` grades the head-to-head P(win) forecasts from the played score cells of `league_schedule.json`. `verify_goal_ladder()` solves the league's goal ladder from those cells and alerts only when the verdict changes. `summary()` and `exp_bias()` give the per-source calibration and the per-role bias correction the advisor applies. Stored in `data/fantacalcio/pred_ledger.json`.
- **Talks to:** imports `config.settings.atomic_write_json`; `scripts/fantacalcio/xi_advisor.py` (`GOAL_BASE`, `GOAL_STEP`, lazily inside `verify_goal_ladder`, because `scripts/fantacalcio/xi_advisor.py` imports `exp_bias` and `frozen_entry` from here at module level). imported_by: `scripts/fantacalcio/tracker.py` (snapshot, reconcile, H2H, ladder, summary), `scripts/fantacalcio/lineup_check.py` (`snapshot`), `scripts/fantacalcio/xi_advisor.py`, `web/app.py` (`summary` in `/api/fantacalcio/pred-ledger`; the ops page also reads the file).
- **Liveness / State:** live: the tracker job writes it four times a day, `web/app.py` reads it. Keeps `pred_ledger.json` (atomic) in the backed-up `data/fantacalcio`; a snapshot taken after a round's lock is the bug the 2026-09-04 restore from backup came from, which is why the lock is the stored entry's own first kickoff. `python -m scripts.fantacalcio.pred_ledger` takes a snapshot of `xi_advice.json`, reconciles and prints the summary.
- **Quality signals:** `tests/test_fanta_tracker.py` (freeze rules, reconcile, H2H grading, ladder). Ex-ante by construction; an OUT player is scored as p_play 0 so a miss is recorded. `SEASON = "2026-27"` is a hand-set literal naming the round parquets (needs a rollover edit).

#### 🟢 `scripts/fantacalcio/probabili.py` — grade A · keep
- **Does:** Scrapers and parsers for the availability feeds of the fantasy advisor, all with one cached-fetch contract (`_cached_feed`: 6h TTL, last good cache served on any failure, `fetched_at` stamped). Feeds: fantacalcio.it probable line-ups with ballottaggio percentages and per-player titolarita bars (`fetch_probabili`, `probabili.json`), the injured and suspended list (`fetch_indisponibili`, `indisponibili.json`), the penalty takers (`fetch_rigoristi`, `rigoristi.json`) and SosFanta's probable line-ups (`fetch_sosfanta`, `sosfanta.json`). `status_by_pid` and `p_play_override` turn a listing into a p_play and a source label (`ballottaggio`, `titolarita`, `probabili`, `model`) that `pred_ledger` later calibrates; `feed_age_h` says how old a fetch is.
- **Talks to:** imports `config.settings.atomic_write_json`; `curl_cffi` (chrome124 impersonation) inside `_cached_feed`. imported_by: `scripts/fantacalcio/xi_advisor.py`, `scripts/fantacalcio/trades.py`, `scripts/fantacalcio/lineup_check.py` (`feed_age_h`).
- **Liveness / State:** live through the tracker job: `xi_advisor.build_advice` calls it and `scripts/fantacalcio/tracker.py` prints the feed ages in every push. The four cache files in `data/fantacalcio/` were refreshed on 2026-12-05, so both sites answer on this machine. Stale-forever by design on a failure (no log line for a failed fetch): `feed_age_h` and the push's "Dati: ... h fa" line are the only signal, and `scripts/pipeline/monitor.py` checks the probabili and indisponibili age.
- **To change X:** to change a page's parse, edit `parse`, `parse_indisponibili`, `parse_rigoristi` or `parse_sosfanta`; the p_play per status are the `P_*` constants, flagged in the file as heuristics refitted from the ledger.
- **Quality signals:** `tests/test_fanta_tracker.py` (parse of teams, pids and ballots, schema break returns None not empty, override tiers, sosfanta, rigoristi). Parsers carry sentinels (`MIN_TEAMS`, `MIN_STARTERS`) so a layout change gives None instead of an empty feed, and join on the site's pid, never on a name where a pid exists.

#### 🔧 `scripts/fantacalcio/scorer_check.py` — grade B · keep
- **Does:** Post-round check that the anytime-scorer chain ran: scorer odds fetched inside T-90 min of kickoff, `scorer_edges.json` built after that fetch, ledger rows carrying `scorer_edge`, and a "Fanta scorer props" line in the scheduler log. Sends the verdict through `notify` (Telegram and macOS) and prints it; `--once` also deletes the one-shot launchd plist `com.seriea-pipeline.scorer-check-once` and removes the job. Reads `data/fantacalcio/scorer_odds_raw.json`, `scorer_edges.json`, `pred_ledger.json` and `logs/launchd-pre-kickoff-monitor-err.log`; writes nothing. Run as `python -m scripts.fantacalcio.scorer_check [--once]`.
- **Talks to:** scripts/pipeline/notify.py (notify, lazy); imported_by nothing.
- **Liveness / State:** Hand-run. Nothing scheduled reaches it: no importer, no `python -m` or path reference in web/app.py, the Telegram bot, scripts/fantacalcio/tracker.py or any launchd template under `config/launchd` (the only repo mention is the mypy strict list in pyproject.toml), and the `scorer-check-once` plist is not installed. Sources are our own files, no site.
- **Quality signals:** No tests. Its messages are Italian and its times local. The chain it verifies is currently broken at the edges step (`build_scorer_edges` in scripts/fantacalcio/xi_advisor.py needs the missing `understat_players.parquet`, and the scheduler stage logs "no scorer odds fetched yet"), so a run today would report FAIL.

#### 🟢 `scripts/fantacalcio/team_pulse.py` — grade B · keep
- **Does:** Display-only "what the papers think of each club": scores every headline that names a club with a small Italian lexicon, keeps an exponentially decayed pulse per club, and learns: each headline is parked as pending on the club's next round and, once that round's result is in the fixtures file, trains a naive Bayes (win vs loss) whose weight grows with the labelled volume. `refresh(next_round)` re-fetches the same RSS feeds as scripts/fantacalcio/news.py and calls `update`; `summary()` is what the dashboard reads. State in `data/fantacalcio/team_pulse.json`; results from `data/external/sofascore/fixtures_<season>.json`. CLI: `python -m scripts.fantacalcio.team_pulse`.
- **Talks to:** config/settings.py (atomic_write_json), config/team_names.py (normalize_team), scripts/fantacalcio/news.py (FEEDS, _parse_feed), scripts/utils/match_timing.py (_sofascore_fixture_files); imported_by scripts/fantacalcio/tracker.py (refresh), web/app.py (`/api/fantacalcio/team_pulse`).
- **Liveness / State:** Live: the tracker job refreshes it every run and `web/app.py` serves `summary()`. The fixtures file it labels from is the ESPN-built calendar in the old Sofascore shape; the feeds are public newspaper RSS.
- **Quality signals:** Covered by tests/test_fanta_tracker.py. State is written with `atomic_write_json` and bounded (`MAX_PENDING`, last `seen` links only). `TEAM_TOKENS` is a hand-kept club list for one season, so a club missing from it gets no pulse.

#### 🟢 `scripts/fantacalcio/tracker.py` — grade B · keep
- **Does:** Season tracker and push job of the fantacalcio toolset (a fantasy league, separate from the betting pipeline). `build()` scores my roster round by round against the voti published on fantacalcio.it: `settable` (module and XI chosen from the projection before kickoff, up to three same-role bench subs in bench order, modificatore di difesa on the raw voto, porta inviolata bonus) against `hindsight` (the best eleven knowing every result, a ceiling only), plus a shrunk per-player level (`LEVEL_K`). `main()` writes `data/fantacalcio/tracker.json` (`--refresh` forces the round re-fetch), then `_push_xi_advice()` runs the weekly chain, each step best-effort so advice is never blocked: mercato sync, news refresh, `xi_advisor.build_advice` to `xi_advice.json`, round context, rival matrix `rivals.json`, prediction-ledger snapshot / reconcile / H2H grading / goal-ladder check, team pulse, free-agent radar `svincolati.json`, league tables from the calendar score cells `league_standings.json`, trade scan, roster risk alerts, post-round digest, and the Telegram XI push (first push inside 48h of the round's first kickoff, one last-hours diff push inside `FINAL_WINDOW_H`, silent when nothing changed). Also holds the shared renderers `render_xi` and `_vs_block`, the card ledger `discipline_status`, and the heartbeat.
- **Talks to:** imports `config.settings.atomic_write_json`, `scripts/fantacalcio/live_scores.py` (`fetch_round`, `played_rounds`), `scripts/fantacalcio/import_rosters.py` (`import_rosters`, `sync_mercato`), `scripts/fantacalcio/news.py` (`fetch_news`, `risk_hits`, `roster_for_news`), `scripts/fantacalcio/pred_ledger.py` (`snapshot`, `reconcile`, `reconcile_h2h`, `verify_goal_ladder`, `summary`), `scripts/fantacalcio/team_pulse.py` (`refresh`), `scripts/fantacalcio/trades.py` (`build_trades`), `scripts/fantacalcio/xi_advisor.py` (`build_advice`, `build_rivals`, `build_round_context`, `build_svincolati`), `scripts/pipeline/notify.py` (`notify`); most are imported inside `_push_xi_advice`. imported_by: `scripts/fantacalcio/xi_advisor.py` and `scripts/fantacalcio/trades.py` (module-level, `MODULES` and the discipline helpers; the reverse imports are lazy, so there is no cycle), `scripts/fantacalcio/lineup_check.py` (`_advice_diff`, `_vs_block`, `_stamp_and_write_rivals`, `_feed_age_line`, `_SCHIERA_BTN`), `scripts/pipeline/telegram_bot.py` (`render_xi`, `_vs_block` for `/xi`), `web/app.py` (`build`, to rebuild `tracker.json` when stale in `/api/fantacalcio/tracker`). Invoked by launchd as `python -m scripts.fantacalcio.tracker`.
- **Liveness / State:** live: launchd job `fanta-tracker` (template `config/launchd/com.seriea-pipeline.fanta-tracker.plist`, 09:15, 12:45, 18:30, 21:15). Its own code reads only the fantacalcio.it round pages (via `live_scores`) and the voti parquets, never Sofascore, ESPN or Understat; the callees read fantacalcio.it, sosfanta.com and Italian press RSS feeds, and `xi_advisor.build_scorer_edges` reads an Understat player parquet that no longer exists on disk (see the `xi_advisor` entry). Keeps `data/fantacalcio/tracker_heartbeat.json` (written on every run, read by `scripts/pipeline/monitor.py` and the ops page in `web/app.py`) and the notify latch `data/fantacalcio/xi_notify_state.json` (round, advice, `final_checked`, `digest_round`, `risk_alerts`). `data/fantacalcio` is covered by the off-disk backup in `scripts/utils/state_backup.py`.
- **To change X:** to change when or what is pushed, edit `_push_phase` / `_push_xi_advice`; to change the scoring rules (modules, modifier table, porta inviolata, level shrinkage) edit `MODULES`, `_modifier`, `_pick`, `LEVEL_K`. The XI choice itself lives in `scripts/fantacalcio/xi_advisor.py`.
- **Quality signals:** `tests/test_fanta_tracker.py` (`_pick`, modifier, `_push_phase`, `_advice_diff`, discipline, `render_xi`). `_first_push_state` mutates the state in place on purpose (rebuilding it re-armed the digest and risk latches on 2026-09-02). Debt: `xi_advice.json`, `rivals.json`, `svincolati.json` and `league_standings.json` are written with plain `write_text`, the other artifacts with `atomic_write_json`; `SEASON = "2026-27"` is a hand-set literal that names the round parquets and needs a rollover edit; `BAN_STEPS = {5, 10, 15}` (and `diffidato` as `yellows % 5 == 4`) differs from the ladder the line-up predictor was corrected to on 2026-12-05 (`YELLOW_BAN_COUNTS` in `scripts/prediction/lineup_predictor.py`: 5, 10, 14, 17, 19), so the diffidato and banned flags can be wrong after the 10th yellow.

#### 🟢 `scripts/fantacalcio/trades.py` — grade B · keep
- **Does:** Trade scanner and offer evaluator for the Fantacalcio league. `scan_windows` finds, per rival, swaps where both sides improve their best XI (currency `p_play x level`), `evaluate_offer(give, get, my_rows)` scores an incoming offer (ACCETTA / TRATTA / RIFIUTA, or ROSA ILLEGALE when the 3P/8D/8C/6A shape breaks), `build_trades` writes `data/fantacalcio/trades.json`. Reads `league_rosters.json`, the auction board and the probabili cache. CLI: `python -m scripts.fantacalcio.trades [--offer --give "A" --get "B, C"]`.
- **Talks to:** config/settings.py (atomic_write_json), scripts/fantacalcio/namematch.py (norm), scripts/fantacalcio/probabili.py (fetch_probabili, status_by_pid, lazy), scripts/fantacalcio/tracker.py (MODULES), scripts/fantacalcio/xi_advisor.py (BOARD, _history, _rival_roster, lazy); imported_by scripts/fantacalcio/tracker.py (build_trades).
- **Liveness / State:** Live: the fanta-tracker job calls `build_trades` every run, inside a try/except so a failure never blocks the advice. State is `trades.json`.
- **Quality signals:** Covered by tests/test_fanta_tracker.py. The scoring core is pure and testable; the IO wrapper borrows private helpers (`_history`, `_rival_roster`) from xi_advisor, and the import cycle with scripts/fantacalcio/tracker.py and scripts/fantacalcio/xi_advisor.py is kept safe by lazy imports.

#### 🔧 `scripts/fantacalcio/voti.py` — grade B · keep
- **Does:** Season-aggregate Italian media voto per player from the fantacalcio.it statistics page (`statistiche-serie-a/<season>/riepilogo/1`, curl_cffi with Chrome impersonation, BeautifulSoup), cached as `data/fantacalcio/voti/stats_<season>.parquet`. Also the auction-board maths: `project` (decay-weighted media voto keyed on name only), `shrink` (empirical Bayes toward the role mean), `role_means`, `role_sds`. Functions `fetch(season, refresh)` and `load(seasons)`.
- **Talks to:** No project imports; imported_by scripts/fantacalcio/backtest.py, scripts/fantacalcio/build_auction_board.py.
- **Liveness / State:** Hand-run. Its only importers are scripts/fantacalcio/build_auction_board.py and scripts/fantacalcio/backtest.py, which are hand-run tools: a search of the whole repo (excluding `.venv`), web/app.py, the Telegram bot and scripts/fantacalcio/tracker.py for subprocess, `python -m` and path references finds none (only the mypy list in pyproject.toml and DATA_CATALOG.md mention it). The cache is an exists-keyed parquet per season; seasons up to 2025-26 are on disk, so a hand run needs the network only for a season not cached. Source: fantacalcio.it, which answers on this machine (the tracker fetches other pages of that host daily); this statistics page is not exercised by anything scheduled.
- **To change the decay or shrinkage of the voto projection:** edit `DECAY` and `SHRINK_K` here; which seasons feed the board is `VOTI_SEASONS` in scripts/fantacalcio/build_auction_board.py.
- **Quality signals:** No tests. `CACHE` is a relative path (`Path("data/fantacalcio/voti")`), so it works only when run from the repo root, unlike its siblings that use `ROOT`; the parquet write is not atomic. It guards against a broken parse (raises on an empty or mv-less frame) before caching.

#### 🟢 `scripts/fantacalcio/xi_advisor.py` — grade B · keep
- **Does:** The Fantacalcio weekly engine: expected fantavoto per player (live level from the tracker, home and Elo fixture terms, probabili titolarita, discipline, penalty-taker and anytime-scorer tilts, rate priors, ledger bias), then a search over the legal modules for the best XI and the 9-slot ordered bench, with the formation pinned for the round once the pin window opens. Public functions: `build_advice(fresh, official, repin)` (the artifact), `advise` (pure core), `build_round_context` (hub 1X2 card per fixture to `round_context.json`), `build_rivals` (every league team's expected score and my win probability, Monte Carlo in `h2h_mc`), `build_svincolati` (unowned players worth a pickup), `build_scorer_edges` (anytime-scorer prices to `scorer_edges.json`), `score_observed_xi` and `record_fielded` (a rival's XI read from a Leghe screenshot). CLI: `python -m scripts.fantacalcio.xi_advisor [--repin]` and `--fielded "Team=3-5-2,..." [--round N]`.
- **Talks to:** config/settings.py (atomic_write_json), config/team_names.py (normalize_team), scripts/fantacalcio/probabili.py (the probabili, indisponibili, SosFanta and rigoristi fetchers and the p_play constants), scripts/fantacalcio/player_rates.py (load_rates, p_from_lam), scripts/fantacalcio/pred_ledger.py (exp_bias, frozen_entry), scripts/fantacalcio/tracker.py (LEVEL_K, MODULES, PORTA_INVIOLATA, SEASON, _modifier, discipline_status), scripts/fantacalcio/news.py (_surname, risk_hits), scripts/fantacalcio/lineup_check.py (_match_one, _tokens, lazy), scripts/utils/match_timing.py (_sofascore_fixture_files, lazy), scripts/data/build_espn_record.py (club_matches, lazy, in `_club_congestion` only); imported_by scripts/fantacalcio/lineup_check.py, scripts/fantacalcio/pred_ledger.py, scripts/fantacalcio/tracker.py, scripts/fantacalcio/trades.py, scripts/pipeline/telegram_bot.py, web/app.py. Reads `data/fantacalcio/auction_board.json`, `voti/round_*.parquet`, `tracker.json`, `league_rosters.json`, `league_schedule.json`, `news.json`, `data/features/features_serie_a.parquet` (home_elo, away_elo), `data/external/sofascore/fixtures_<season>.json`, `data/upcoming/odds_full.json` (market Elo blend) and `data/upcoming/predictions.json`. Writes `xi_pin.json`, `round_context.json`, `scorer_edges.json`, `rival_modules.json`; `xi_advice.json` only from the CLI `--repin` (the tracker job writes it on every run).
- **Liveness / State:** Live. The `fanta-tracker` launchd job (`python -m scripts.fantacalcio.tracker`) calls build_advice, build_round_context, build_rivals and build_svincolati; `web/app.py` calls build_advice (on a stale, `?refresh=1` or `?repin=1` request to `/api/fantacalcio/xi-advisor`) while its rivals and svincolati routes only read the JSON the tracker wrote; the Telegram bot calls score_observed_xi, record_fielded and build_rivals; the scheduler's lineup check calls build_advice and build_scorer_edges through scripts/fantacalcio/lineup_check.py. State is the JSON files above plus process-level caches (`_HISTORY`, `_RATES_CTX`); no lock. The calendar leg reads `data/external/sofascore/fixtures_<season>.json`, written by `build_espn_record` from ESPN in the old Sofascore shape. `_club_congestion` (the 😴 rest flag, context only, never a coefficient) reads the ESPN club calendars on file through `build_espn_record.club_matches` (played and still to play) and makes no request; a club whose calendar was not listed in the last `CALENDAR_MAX_AGE_H` (48h) gets no flag. `build_scorer_edges` takes each priced player's own scoring record (matches played and goals for the club, this season and the last) from the match record's player table (`_scoring_record`; it read Understat's season table, a file gone since the rebuild, and raised on every build), and `_scorer_by_pid` hands the advice only the edges of matches still to be played (`SCORER_MATCH_H`): the file is kept until the next price is fetched, and read whole it put a September price on December's rows. With no Odds API key no scorer price is fetched and no edge is applied.
- **To change the fixture and Elo terms, the p_play model, the module search or the pin rules:** edit this file (constants `HOME_ADJ`, `ELO_SLOPE`, `APP_MIN`, `PIN_WINDOW_H`, `STICKY_MODULE_MARGIN`); level and modifier maths live in scripts/fantacalcio/tracker.py, the probabili feeds in scripts/fantacalcio/probabili.py.
- **Quality signals:** Covered by tests/test_fanta_tracker.py. Its own writes use `atomic_write_json`. Pitfalls: `_apply_scorer` applies whatever `scorer_edges.json` holds with no age check (`feed_ages.scorer_h` only reports it), so September edges still tilt December advice; one very large module with measured constants pinned in the docstring ("do not tune by hand").

### `scripts/` — 2 files

#### 🟢 `scripts/__init__.py` — grade A · keep
- **Does:** Module marker and docstring for the scripts package.
- **Talks to:** Imported by scripts/pipeline/run_full_pipeline.py (no specific symbol usage, just package import).
- **Quality signals:** Minimal, appropriate package marker file: single-line docstring, no code. Zero lines of logic means no bugs possible.

#### 🟢 `scripts/import_seriea_odds.py` — grade B · keep
- **Does:** Merge Serie A betting odds from external CSV files (I1_*.csv from football-data.co.uk) into the matches.parquet file by matching on (home_team, away_team, match_date). Handles CSV column name normalization for old vs new formats, normalizes team names using config.team_names.normalize_team, and reports coverage per season.
- **Talks to:** Imports from config/team_names (normalize_team function). Imported at runtime by scripts/pipeline/run_full_pipeline.py inside the main pipeline's step 2.5 (refreshing historical odds), specifically calling update_parquet_with_odds() and reading TOTAL_SA_ROWS module-level state.
- **Quality signals:** Well-documented module docstring and function docstrings. Comprehensive CSV→parquet merge logic with old-to-new column mapping (lines 50-61), robust CSV reading with error handling (lines 74-78), team name normalization (lines 98-99), date parsing with mixed format support (lines 102-105), and deduplication logic (lines 186-188). Type hints absent (no from __future__ import annotations used, though line 7 does import it—inconsistently applied). Global mutable state (TOTAL_SA_ROWS, lines 128, 231) exposed for caller convenience, which is acceptable for a pipeline utility. Some code repetition in the date normalization (line 103-105 vs 162-164) but minor. Logging is clear and informative throughout.


### `tests/` — 19 files

#### 🧪 `tests/__init__.py` — grade A · keep
- **Does:** Empty package marker for the tests module.
- **Talks to:** none
- **Quality signals:** Package marker; no code to evaluate. Correctly empty.

#### 🧪 `tests/conftest.py` — grade A · keep
- **Does:** Pytest configuration and shared test fixtures (features_df, sample_matches_df, sample_prediction, sample_odds) with automatic data skipping when not available.
- **Talks to:** imports config.settings.DATA_DIR; used implicitly by all test modules via pytest fixture discovery
- **Quality signals:** 142 lines, well-documented fixtures with docstrings, proper pytest.fixture decorators with scope annotations, sensible defaults for synthetic data generation, uses numpy.random.seed for reproducibility, graceful skip on missing data files.

#### 🧪 `tests/simulator/__init__.py` — grade A · keep
- **Does:** Empty package marker for the simulator test submodule.
- **Talks to:** none
- **Quality signals:** Package marker; no code to evaluate. Correctly empty.

#### 🧪 `tests/simulator/test_backtest_harness.py` — grade A · keep
- **Does:** Tests Phase 3b backtest harness: determinism, odds fallback logic, walk-forward integrity, bootstrap CI convergence, and edge threshold monotonicity using synthetic deterministic predictors.
- **Talks to:** imports models.simulator.backtests.harness, models.simulator.backtests.odds_fallback, models.simulator.backtests.roi_bootstrap, models.simulator.backtests.stake_policies; defines _OmniscientBinaryPredictor, _RandomBinaryPredictor test helpers
- **Quality signals:** 312 lines, 15 distinct test functions with clear names, uses pytest-style assertions, includes helper predictor classes for synthetic testing, covers edge cases (determinism, fallback logic, walk-forward leakage, CI convergence), well-documented module docstring explaining scope.

#### 🧪 `tests/simulator/test_european_congestion.py` — grade A · keep
- **Does:** Tests the cup-congestion columns on files written into `tmp_path`: a cup match counts in the days before a league match and never on its own day, a club with a calendar and no cup match reads 0, a season with no calendar on file reads blank, no calendar list means no cup columns, a club of the newest season with no calendar is named in a WARNING, an unplayed fixture counts as a league match of the week; plus `check_club_calendars` (missing, old, training season without) and one test of the archive on this machine (skips when absent).
- **Talks to:** imports `features.european_congestion`, `scripts.pipeline.health_check`.
- **Quality signals:** 8 tests, exact-value asserts, no network, no write to the real tree.

#### 🧪 `tests/simulator/test_phase2_rates.py` — grade A · keep
- **Does:** Tests Phase 2 event-rate estimators (corners, cards, shots): fitting, prediction, ref scaling, and market probability generation (O/U corners, correct score, etc.).
- **Talks to:** imports models.simulator.base_rates.card_rates, models.simulator.base_rates.corner_rates, models.simulator.base_rates.shot_generator, models.simulator.engine.simulator, models.simulator.markets; defines _fake_train helper
- **Quality signals:** 252 lines, 17 test functions, tests estimator fit/predict behavior, ref scaling amplification, fallback behavior, Poisson reasonableness, binomial shot-to-shot-on-target conversion, market probability validity (sums to 1 where populated).

#### 🧪 `tests/simulator/test_phase5_player_props.py` — grade A · keep
- **Does:** Tests Phase 5 player-level propositions: positional priors, player profile fitting, position-aware allocation, and player market probability generation (anytime scorer, top scorers, player shots over).
- **Talks to:** imports models.simulator.base_rates.lineup_allocator, models.simulator.base_rates.player_profiles, models.simulator.engine.simulator, models.simulator.markets; defines _fake_player_match_stats helper
- **Quality signals:** 240 lines, 16 test functions, tests positional prior distributions, profile fitting with as_of_date constraints, allocation sum-to-team-rate invariant, lineup handling (empty, zero rate), player market key correctness.

#### 🧪 `tests/simulator/test_shadow_pipeline.py` — grade A · keep
- **Does:** Tests settle_shadow_log.py: binary/multiclass outcome settlement, extreme probability handling, Brier score on missed predictions, and fixture settlement with optional data.
- **Talks to:** imports scripts.prediction.settle_shadow_log
- **Quality signals:** 156 lines, 8 test functions, covers settlement logic (correct/wrong predictions), extreme probabilities (0.0, 1.0), Brier score computation, optional field handling.

#### 🧪 `tests/simulator/test_shot_level_xg.py` — grade A · keep
- **Does:** Tests Phase 0b.1 shot-level xG aggregation: per-match team aggregation with rate calculations (big chance, close, counter, penalty, set piece) and rolling team statistics with no-leakage and team-boundary isolation.
- **Talks to:** imports features.shot_level_xg._aggregate_per_match_team, features.shot_level_xg._rolling_per_team; uses pandas test data
- **Quality signals:** 94 lines, 3 focused test functions, validates aggregation sums (shot counts, xG totals, rate calculations), verifies rolling mean excludes current match (shift(1)), ensures team boundary isolation (cross-team values don't bleed), floating-point assertions tight (1e-9).

#### 🧪 `tests/simulator/test_simulator_engine.py` — grade A · keep
- **Does:** Tests Dixon-Coles Poisson model: tau correction (zero identity, positive boost), joint PMF normalization, sampling behavior with seed control, market probability consistency (1x2, O/U, BTTS, clean sheet, exact score, handicap, double chance), and tau fitting on synthetic data.
- **Talks to:** imports models.simulator.engine.dixon_coles, models.simulator.engine.simulator; uses numpy random/scipy distributions
- **Quality signals:** 187 lines, 19 test functions, validates statistical properties (PDF sums to 1, probabilities sum to 1, expected values match lambda), tests seed determinism and match_id salting, verifies market complementarities (1x2 sums, O/U complement, clean sheet = P(0 goals)), tests tau recovery on synthetic data.

#### 🧪 `tests/simulator/test_situational_xg.py` — grade A · keep
- **Does:** Tests Phase 0b.2 situational xG shares: per-situation xG aggregation and rolling share computation with NaN handling for zero-xG windows.
- **Talks to:** imports features.situational_xg; uses pandas aggregation/groupby patterns
- **Quality signals:** 97 lines, 3 test functions, validates aggregation sums, share sums to 1, NaN returned when total xG is zero, rolling window logic.

#### 🧪 `tests/test_bet_journal.py` — grade A · keep
- **Does:** Tests unified bet journal system: bet ID generation, market normalization, adding/retrieving bets, settlement, CLV tracking, statistics, reporting, and journal I/O.
- **Talks to:** imports scripts.betting.bet_journal functions; uses pytest fixtures for temp journal isolation
- **Quality signals:** 407 lines, 11 test classes covering BetIdGeneration, MarketNormalization, AddBet, GetPendingBets, SettleBet, UpdateCLV, GetSettledBets, JournalStats, Report, JournalIO, CLVComputation. Uses proper pytest fixtures (clean_journal, sample_bet, populated_journal), temp paths for isolation.

#### 🧪 `tests/test_betting_logic.py` — grade B · keep
- **Does:** Betting arithmetic: Kelly stake and its cap, value detection, Italian line conversions (handicap, O/U), odds to implied probability, the scan's enabled-market flags, the CLV-only sharp entry price, no bet on a Poisson-only total. One check reads the pipeline's own recommendation files and skips on a checkout without them.
- **Talks to:** imports features.bankroll_manager, scripts.betting.italian_market_standards, scripts.betting.betting_unified
- **Quality signals:** older checks go through a `Results` helper, newer ones are plain asserts. A failed check fails the test (`Results.add_fail` is `pytest.fail`; until 2026-12-05 it was printed and the test passed).

#### 🧪 `tests/test_edge_cases.py` — grade B · keep
- **Does:** Input validation and degenerate inputs: match / probability / odds / prediction-list validators, the health and feature-availability helpers, safe loaders, extreme Elo gaps, missing weather, Kelly at p = 0, p = 1 and odds 1.0.
- **Talks to:** imports features.bankroll_manager, scripts.prediction.current_form_calculator, scripts.prediction.weather_integration, scripts.utils.error_handling
- **Quality signals:** 11 tests through a `Results` helper. A failed check fails the test (`Results.add_fail` is `pytest.fail`; until 2026-12-05 it was printed and the test passed).

#### 🧪 `tests/test_ensemble_predictions.py` — grade B · keep
- **Does:** The real prediction engine over the models and feature frame on disk: xG models load and give goals in a believable range, the Poisson conversion, the 1X2 classifier loads, the feature builder builds a row, the ensemble's probabilities sum to 1 and differ from the factor leg alone. Skips on a checkout with no frame or models.
- **Talks to:** imports config.settings, scripts.prediction.ensemble_prediction_engine; `engine_artifacts_in_tmp` moves the engine's writes
- **Quality signals:** 7 tests through a `Results` helper. A failed check fails the test (`Results.add_fail` is `pytest.fail`; until 2026-12-05 it was printed and the test passed).

#### 🧪 `tests/test_feature_impact.py` — grade B · keep
- **Does:** The typed factor layer: rain and wind move the goals adjustment, form / stadium / Elo gap produce their factors, a referee is classified from his record and from the typed lists only without one.
- **Talks to:** imports scripts.prediction.current_form_calculator, scripts.prediction.referee_integration, scripts.prediction.weather_integration
- **Quality signals:** 5 tests; four through a `Results` helper, the referee one plain asserts. A failed check fails the test (`Results.add_fail` is `pytest.fail`; until 2026-12-05 it was printed and the test passed).

#### 🧪 `tests/test_integration.py` — grade A · keep
- **Does:** Comprehensive integration tests: unified module imports, feature pipeline, training, prediction, betting, backtest, end-to-end flow, cross-module consistency, and mathematical correctness of Poisson/xG/Kelly calculations.
- **Talks to:** imports config.settings, features.build, ml.config, ml.poisson, scripts.analysis.backtest_unified, scripts.betting.betting_unified, scripts.models.optimize_unified, scripts.models.train_unified, scripts.prediction.predict_unified, storage.paths; defines 10+ TestClass objects
- **Quality signals:** 1484 lines (largest test file), 10 test class suites (TestUnifiedImports, TestFeaturePipeline, TestTrainingPipeline, TestPredictionPipeline, TestBettingPipeline, TestBacktestPipeline, TestEndToEnd, TestOptimizePipeline, TestCrossModuleConsistency, TestMathematicalCorrectness). Uses pytest-style assertions, tests module imports, feature build, training pipeline integrity, prediction format, betting logic, backtest harness, end-to-end flow from features to bets.

#### 🧪 `tests/test_monte_carlo.py` — grade A · keep
- **Does:** Tests Monte Carlo improvements: bivariate Poisson (lambda_3, independence components, clamping), score matrix generation, sampling with seed control, adaptive simulation counts, market outcome derivation, leg-to-outcome key mapping, SGP/cross-match logic, and ruin simulation with optimal fraction finding.
- **Talks to:** imports scripts.betting.extended_markets (BivariatePoissonParams, sampling, calibration), scripts.betting.parlay_generator (adaptive_sim_count, monte carlo bands, leg-to-outcome), scripts.betting.bankroll_simulator (BetOpportunity, RuinSimConfig); uses scipy.stats.poisson
- **Quality signals:** 556 lines, 14 test classes with 30+ methods. Tests BivariatePoissonParams (lambda_3 computation/clamping, independence components), score matrix generation, Poisson correctness, sampling with multiple seeds, cross-match survival, bankroll ruin simulation with optimal Kelly fraction. Uses pytest.approx for floating-point comparisons, clear test class organization.

#### 🧪 `tests/test_pipeline.py` — grade A · keep
- **Does:** Smoke depth, end to end: every module the pipeline runs imports, every dashboard page answers 200 (and the page list is exactly what the app serves), `/api/health` states a status, and a real prediction run gives one well-formed line per fixture (probabilities in range and summing to 1, no fixture twice).
- **Talks to:** imports web.app, scripts.prediction.predict_unified; the forecast request is stubbed, the engine's writes are moved by `engine_artifacts_in_tmp`
- **Quality signals:** plain asserts, parametrized; rewritten 2026-12-05 from a record-and-print script whose 6 tests could not fail.
