#!/usr/bin/env python3
"""The per-file audit of DATA_CATALOG.md, taken from the files on disk.

    python -m scripts.diagnostics.data_catalog_audit            # rewrite the audit block
    python -m scripts.diagnostics.data_catalog_audit --check    # exit 1 when the block and the disk disagree

Until 2026-12-06 the audit was 4,500 lines generated once, on 2026-04-21, and
patched by hand: 51 of its 90 file sections described a file that was no
longer on disk (FBref season tables, Understat, the EPL frame), and the ones
that were still there carried April's rows, columns and fill rates under a
document every data question is to be answered from. Nothing in the tree could
make it again.

What it writes, between the two markers in the catalogue:

* one entry per data file: size, date, shape, the code that names it, and a
  row per column (parquet: dtype, filled %, distinct values, a sample, min and
  max) or per key (JSON);
* a dated or per-season family of files (``market_values_{season}.parquet``,
  ``injuries_{date}.parquet``) as ONE entry, audited on its newest member;
* the bulk folders (the raw ESPN archive, daily reports, archives) as a count;
* backups a repair left beside a file, by name.

A number here is a measurement of the day it was taken (the block says which).
What a file is FOR is the one hand-written part: ``DESCRIPTIONS`` below. A file
with no line there is still audited, and says so.

"Named in code by" is a text search of the production tree for the file's
name: the modules to open first, not a proof of who writes it. A file no code
names is said to be that; it is the first thing to ask about before deleting.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:  # run as a script: make `config.*` importable
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
CATALOG = PROJECT_ROOT / "DATA_CATALOG.md"
CODE_ROOTS = ("cli.py", "config", "features", "ml", "scraper", "scripts", "storage", "web")

BEGIN = "<!-- audit:begin (python -m scripts.diagnostics.data_catalog_audit rewrites everything down to audit:end) -->"
END = "<!-- audit:end -->"

# Folders summarised as a count, not walked file by file (relative to data/).
COLLAPSED: dict[str, str] = {
    "external/espn/scoreboards": "the raw archive: one gzip per match day (fixtures, scores, status); `scraper/espn_archive.py`",
    "external/espn/summaries": "the raw archive: one gzip per match (boxscore, rosters, key events, shots, officials)",
    "external/espn/schedules": "the raw archive: each club's calendar across all competitions, per season",
    "external/espn/athletes": "the raw archive: one profile per player of the record",
    "external/espn/cups": "the raw archive: one gzip per match of a Serie A club OUTSIDE the league (Coppa Italia, UEFA cups, Supercoppa, friendlies), per season; `scraper/espn_archive.py --cups`",
    "external/gazzetta/snapshots": "La Gazzetta's probable line-ups page as captured, one gzip per capture named by its UTC stamp: the live page (asked by the pipeline's line-up step, at most every 2h) and the Internet Archive's copies of earlier rounds; `scraper/gazzetta_probabili.py`",
    "external/desks/fantacalcio": "fantacalcio.it's probable line-ups, one gzip per reading named by the UTC time it was read (the parser's own output: a card per club with its eleven, the bench and a start % per man); kept from 2026-12-07 for the line-up predictor's measurement; `scripts/fantacalcio/probabili.py::keep_reading`",
    "external/lega/lineups": "Lega Serie A's line-up of a match, cut to what the goal card's picture needs (per side: each player's id, shirt number, name and picture addresses), one file per match named by the league's match id, asked once per match at its first sight by the live loop; `scraper/lega_seriea.py`",
    "external/lega/player_images": "the league's transparent cut-out of a player in his club's shirt (WebP, 1024 x 1024, `<playerId>_<pose>.webp`: the celebration pose, else a plainer one), downloaded once when he scores and drawn on the live goal card; `scraper/lega_seriea.py`",
    "external/espn/crests": "each club's crest as ESPN serves it (`<espnTeamId>.png`, 500 x 500), fetched once by the live cards and drawn on every picture card; `scripts/data/live_cards.py::crest_bytes`",
    "external/desks/sosfanta": "SosFanta's probable line-ups, one gzip per reading (matches, each club's eleven under `starters`, a start % per name, who is out or doubtful); same writer and reader as the folder beside it",
    "fantacalcio/voti": "published fantavoti, one file per round",
    "models/player_floors/fits": "the player model's fits, one folder per fit (a LightGBM model as text per count and role, and `meta.json`); `model.json` beside it names the one in use and the one before, older ones are removed (`scripts/betting/player_model.py::save_models`)",
    "models/universal/archive": "the served models as they stood before each retrain (`weekly_retrain`; what `--rollback` restores), and the last files of deleted models",
    "monitoring/reports": "one health report per run of the monitor",
    "monitoring/live_engine": "the in-play engine's state per fixture (`<day>_<home>_<away>.json`): the fused score / clock / reds with each feed's time, our exact fair 1X2 / totals / next goal, Polymarket's and Kalshi's bid / ask / size; rewritten many times a second while a match is on and streamed to the match page; `scripts/data/live_engine.py`",
    "live/engine": "the in-play engine's history, one JSON line per state change and at least every 5 s, per fixture per day: score and clock per feed, the fair price, both exchanges' prices and the jump that holds the fair price (the record an in-play gate on exchange prices will be measured on); `scripts/data/live_engine.py`",
    "odds_snapshots": "tagged odds captures (opening, T-6h, T-3h, closing), one file per capture",
}
# ... and any folder with one of these names, wherever it is.
COLLAPSED_NAMES = ("archive", "legacy", "__pycache__")

# What a repair or a writer leaves beside a file: listed by name, never audited.
BACKUP = re.compile(r"\.(pre-[\w-]+|bak|pre-append|pre-reconcile|pre-settle)$")
IGNORED_SUFFIXES = (".lock", ".pid", ".log", ".tmp", ".DS_Store")
MODEL_SUFFIXES = (".cbm", ".pkl")

# One entry for a family of dated or per-season files.
_FAMILY = (
    (re.compile(r"\d{4}_\d{4}"), "{season}"),
    (re.compile(r"\d{4}-\d{2}-\d{2}"), "{date}"),
    (re.compile(r"(?<![\dT])\d{8}(?!\d)"), "{yyyymmdd}"),
    (re.compile(r"(?<=I1_)\d{4}"), "{yyzz}"),
    # the Odds API response cache: the name ends on a hash of the league, the markets and the regions
    (re.compile(r"(?<=_)[0-9a-f]{12}(?=\.json$)"), "{key}"),
)

# Audited first in their folder: the table a later one with the same columns
# is compared against.
PRIMARY = ("parsed/matches.parquet", "features/features_serie_a.parquet")
WIDE = 200  # columns from which a table with the same columns as an earlier one is compared, not repeated

TOP_ORDER = (
    "parsed",
    "external",
    "features",
    "upcoming",
    "predictions",
    "betting",
    "models",
    "pipeline",
    "monitoring",
    "live",
    "lineup_history",
    "feedback",
    "fantacalcio",
    "cache",
    "optimization",
    ".",
)

# What each file is for. Keyed by its entry (a path under data/, a family with
# its placeholder). The one hand-written part of the audit.
DESCRIPTIONS: dict[str, str] = {
    # --- the match record (ESPN, parsed by scripts/data/build_espn_record.py)
    "parsed/matches.parquet": '**The match table.** One row per Serie A match since 2005-06 (results from football-data.co.uk\'s spine, stats from ESPN 2010-11 on, xG from our shot model). Every row is `source="espn"`; `result` says who won. An unplayed fixture is not in it.',
    "external/espn/matches.parquet": "The ESPN record's own match rows as parsed from the raw archive, before they are laid over the spine into `parsed/matches.parquet`.",
    "external/espn/lineups.parquet": "Who started and who sat on the bench, one row per athlete per match (`espn_record.roster_entries`: one row per athlete, a side over eleven settled on the summary's own evidence).",
    "external/espn/players.parquet": "The player directory of the record: one row per ESPN athlete id (name, position, date of birth, height, nationality where ESPN holds them).",
    "external/espn/cup_lineups.parquet": "Who started and who was on the bench in a Serie A club's matches OUTSIDE the league, one row per athlete per match with his minutes (`build_espn_record.write_cup_lineups`, from `external/espn/cups/`; a match with no usable sheet is one marker row with no player). The line-up predictor reads it: who was rested in a tie since the last league match, who started the pre-season. Sheets from 2010-11.",
    "external/sofascore/player_match_stats.parquet": "**The player table** (old path, ESPN rows): one row per player per match with what ESPN counts (minutes, goals, assists, shots, shots on target, fouls, cards, saves; `second_yellow`). No passes, tackles, duels or ratings: ESPN has none.",
    "external/sofascore/match_team_stats.parquet": "Per-team per-match stats (old path, ESPN rows): possession, shots, corners, fouls, cards, offsides, saves.",
    "external/sofascore/match_incidents.parquet": "The event timeline (old path, ESPN rows): goals, cards, substitutions with their minute; `card_type: yellowRed` for a second yellow.",
    "external/sofascore/all_shots_with_xg.parquet": "One row per shot with its coordinates (2012-13 on) and our shot model's xG (`data/models/shot_xg/`). `match_id` is a STRING here and an int in the other tables.",
    "external/sofascore/shotmap_stats.parquet": "Per-team per-match shot aggregates built from the shot rows (counts, xG, situations).",
    "external/sofascore/fixtures_{season}.json": "The season calendar as ESPN lists it (old path), one file per season: every fixture with its kickoff, status and `roundInfo.round`. The prediction run and the fixture rows list their fixtures from the current one.",
    "parsed/goal_timeline.parquet": "One row per goal with its minute bin, built from the incidents (`goal_process.build_goal_timeline`): the goal-timing simulator's input.",
    "parsed/goal_timeline_universe.parquet": "The matches the goal timeline covers (a match with no goal is a row here and none there).",
    "parsed/match_id_mapping.parquet": "Canonical `{date}_{home}_{away}` id against the source's numeric id.",
    "parsed/european_matches.json": "Every UEFA match of a Serie A club from the clubs' ESPN calendars, played and still to play (`build_espn_record.write_cup_matches`): the cup-congestion columns read it.",
    "parsed/coppa_italia_matches.json": "Every Coppa Italia tie from the same calendars.",
    "parsed/club_calendars.json": "Which club-season has a calendar on file: a club-season not in it gets blank cup columns, never 0.",
    # --- other sources
    "external/odds/I1_{yyzz}.csv": "football-data.co.uk's season file: results and closing prices from several books. The results spine of the match table and the price history the market benchmark reads.",
    "external/gazzetta/probabili.parquet": "The press's probable line-ups as parsed from the captures: one row per man per club per match per capture (role: starter, bench, out, banned, other; the shirt number; the share of a contested place). Names as the paper writes them, no ids (`scraper.gazzetta_probabili.build_table`, incremental: a capture is parsed once).",
    "external/gazzetta/press_lineups.parquet": "The same rows joined to the record: the fixture each capture was written for (`match_id`, `kickoff_utc`, `lead_h` = hours before kickoff) and each name's `player_id` (surname and shirt number against the club's squads; blank when the record cannot say who he is). `scripts/data/press_lineups.py`. The line-up predictor's press inputs.",
    "external/gazzetta/wayback_index.json": "The Internet Archive's list of captures of the page (stamp, status, digest): what the backfill still has to ask for.",
    "external/gazzetta/live_state.json": "When the live page was last asked and what came back (new, unchanged, refused, unreachable, no_lineups), and when it last answered: the 2h gap between requests and the health check read it.",
    "external/weather.parquet": "Measured weather per played match (Open-Meteo archive).",
    "external/weather_forecast.parquet": "Forecast weather for the fixtures still to play.",
    "external/injuries/injuries_{date}.parquet": "The day's Transfermarkt injury list, one file per day since 2026-12-04 (`scraper.injuries.get_current_injuries`). Not a feature source; the line-up predictor leaves a listed man out.",
    "external/transfermarkt/manager_history_serie_a.parquet": "Dated manager tenures per club (`scraper.transfermarkt.refresh_manager_history`); `config.managers.manager_spell` is the one reader.",
    "external/transfermarkt/manager_history_serie_a_status.json": "When the manager history was last confirmed against the league page, and what it left open.",
    "external/transfermarkt/market_values_{season}.parquet": "Squad listing with market values, one file per season.",
    "external/transfermarkt/transfers_{season}.parquet": "Arrivals and departures with fees, one file per season.",
    "external/transfermarkt/prior_season_squads_{season}.parquet": "Each club's squad of the season before, for the squad-turnover columns.",
    # --- features
    "features/features_serie_a.parquet": "**The training frame.** One row per played match, every column a value known before kickoff (`python cli.py features`, 38 steps). Signed with the feature code that built it.",
    "features/features.parquet": "The same frame under its all-leagues name (Serie A is the one league).",
    "features/upcoming_features_serie_a.parquet": "**The fixture rows.** The same pipeline run on the unplayed fixtures of the next ten days: the row each model is fed. A fixture with no row here has no prediction.",
    "features/served_rows_serie_a.parquet": "The last row each fixture was served, kept 45 days: `check_served_vs_trained` compares it with the training row once the match is played.",
    "features/player_metadata.json": "Per-player bio from the record's player directory (see the notes above the audit).",
    "features/player_xg_profiles.json": "Per-player xG per 90 from the record, written by the line-up xG leg (`features/player_xg_model.py`).",
    # --- served files
    "upcoming/predictions.json": "**The served 1X2 and xG**, one row per fixture; the engine is its one writer. Header: what stands behind each 1X2, fixtures with no row.",
    "upcoming/predictions_archive.json": "The forecast each match was served with at kickoff: what the grader reads.",
    "upcoming/goal_predictions.json": "**The served goal row**: the O/U models' Over 1.5 / 2.5 and the Poisson ladder built on them. The file the betting engine prices.",
    "upcoming/odds_full.json": "The prices on file (1X2, totals) with `source` and `priced_at` per row.",
    "upcoming/unified_bet_slip.json": "The engine's slip at the last T-30 run: selected bets, near misses, what was filtered and why.",
    "upcoming/betting_candidates.json": "The morning / evening run's candidates (no journal write).",
    "upcoming/picks.json": "The pick engine's line per match (VALUE copied from the slip, LEAN, NO EDGE).",
    "upcoming/lineup_predictions.json": "The predicted elevens (see the notes above the audit).",
    "upcoming/confirmed_lineups.json": "Team sheets fetched before kickoff, each with `confirmed_at`; a sheet is its match's for 12h (`lineup_fetcher.fresh_sheets`, `official_side`: the club page's official eleven).",
    "predictions/component_ledger.json": "Every leg's own number per match, graded: the record a leg must earn a share on.",
    # --- bets
    "betting/bet_journal.json": "**The one record of a real bet**: price, stake, status, profit, closing price. Everything else about bets is derived from it.",
    "betting/paper_journal.json": "The engine's paper bets (a market on paper, a price nobody can take, real stakes off).",
    "betting/picks_journal.json": "The pick engine's paper record, per market: what the promotion gate scores.",
    "betting/priced_rows.parquet": "Every row the pick engine priced at T-30 (model number, best price, edge), graded by the pick journal's grader. Not a record of bets; `scripts/betting/priced_rows.py`.",
    "betting/priced_rows_report.json": "The priced rows' report as last written after a settlement: per market, hit rate against the model, the three policies' return with the fixture as the unit. Derived from the table.",
    "betting/inplay_journal.json": "The in-play paper engine's picks.",
    "betting/market_promotion.json": "The promotion gate's state: per market, paper or real and at what stake, with the reason.",
    "betting/risk_state.json": "The risk gates' last verdict (drawdown, losing run, floor, stopped families).",
    "betting/bankroll.json": "Snapshot of the balance, rebuilt from the journal (`ledger.rebuild_caches`).",
    "betting/history.json": "Snapshot of the settled bets, rebuilt from the journal. No reader opens it; kept as a courtesy copy.",
    # --- models
    "models/universal/catboost_no_odds_metadata.json": "The served 1X2 model's record: features, walk-forward, release gate, the class bias it is served through.",
    "models/universal/xg_metadata.json": "The xG regressors' record: features, walk-forward, gate, the goal shift measured.",
    "models/universal/xg_oof.parquet": "The xG regressors' out-of-fold predictions, stamped with the release they belong to.",
    "models/universal/over_under/ou_1_5_catboost_metadata.json": "The O/U 1.5 model's record: features, walk-forward, market benchmark, promotion decision.",
    "models/universal/over_under/ou_2_5_catboost_metadata.json": "The O/U 2.5 model's record.",
    "models/universal/over_under/ou_1_5_oof.parquet": "O/U 1.5 out-of-fold probabilities (the goal-timing gate reads them).",
    "models/universal/over_under/ou_2_5_oof.parquet": "O/U 2.5 out-of-fold probabilities.",
    "models/retrain_history.jsonl": "One line per trainer per retrain, with its verdict.",
    "models/retrain_state.json": "Which matchweek was last retrained.",
    "models/goal_process/backtest.json": "The goal-timing simulator's gate, of the models it names.",
    "models/goal_process/profile.json": "The league's goal hazard by minute and score state, and the red-card multipliers.",
    "models/player_floors/backtest.json": "The player model's gate per market and role (`gate`), and apart for men with a thin history (`gate_thin`): walk-forward against the base rate of the man's position. `model` names the fit it was measured with; a page reads it only while that fit is the one in use (`player_predictions.floors_gates`).",
    "models/player_floors/model.json": "Which fit of the player model is in use (`current`) and which was before it (`previous`): each with its folder under `fits/`, `trained_at`, `trained_through` (the last match day it was fitted on), `feature_version`, the inputs and the rows per count and role. Written by `player_model.save_models`, last, so a reader never sees a fit half on disk.",
    "models/player_floors/oof.parquet": "The player model's out-of-fold expected counts (`lam_<count>`) beside what happened, one row per scored appearance of the walk-forward's test seasons (`fold`), stamped with the fit (`trained_at`). What the learning loop reads to ask why a forecast missed.",
    "external/desks/fantacalcio_asked.json": "When fantacalcio.it's probable line-ups page was last asked and how it went (`asked_at`, `outcome`, `refused`), written at every request (`scripts/fantacalcio/probabili.py::_asked`); the press step waits 2h after a failure and 6h after a refusal (`press_lineups.read_desks`).",
    "external/desks/sosfanta_asked.json": "The same for SosFanta's page.",
    "models/lineup/backtest.json": "The line-up predictor's gate: the record model per horizon, `press` (the model that reads the press, by distance from the kickoff, and the out rule), `desks` (two other desks' own elevens against the sheets: numbers to watch), `inputs.press_played_readings` (what `gate_behind_the_press` holds the press table to).",
    "models/comparative/backtest.json": "The who-makes-more rows' gate.",
    "models/count_totals/backtest.json": "The corners and yellow-cards lines' gate (count_totals.validate, the weekly job's step 9).",
    "models/inplay/backtest.json": "The in-play paper engine's verdict against the in-play market.",
    "models/shot_xg/model.json": "Our shot xG model.",
    # --- state
    "api_usage.json": "The Odds API's credit ledger: real credits by day and month (from the response headers), the last calls, what is left on the plan (`scripts/data/odds_fetcher.track_api_call`). The plan's stops read it; nothing else writes it.",
    "pipeline_state.json": "The pipeline's running state: what was predicted and settled, last fetches, the live loop's requests.",
    "pipeline/served_follow_state.json": "A step the follow could not bring up to its sources (`health_check.check_served_follow`). On disk only while something is behind.",
    "pipeline/live_cards_sent.json": "What the live loop sent to Telegram, per match and day (`<home> vs <away>|<day>`): each goal, red card and notice by the feed's own id with whether it was sent, its Telegram message id and transport (a goal the VAR rules out is corrected on that message, once), and the half-time / full-time latches. Written right after every send; a loop that starts again mid-match reads it and sends nothing twice. Matches older than four days are dropped. `scripts/data/live_cards.py`",
    "external/lega/source.json": "The picture source's own state: the season read from the league's page, the fixture list (asked at most once a day), `parked_until` after a refusal, and the last twenty attempts with their outcome (`scraper/lega_seriea.py`).",
    "external/lega/player_images.json": "The index of the player pictures on file: per league player id the file, its pose, the names it was matched under and when it was fetched; `missing` for a man the league has no picture of (not asked again).",
    "pipeline/risk_check_state.json": "The newest settlement the risk announcement has seen, and the verdict it announced.",
    "monitoring/remote_control.json": "What the Remote Control keeper found at its last look (`state` up / started / failing / no_tmux / off / error, `detail`, `checked_at`, the last starts): `scripts.pipeline.remote_control` writes it every five minutes, `health_check.check_remote_control` reads it.",
    "pipeline/code_sync_state.json": "What the last code-sync cycle found (`scripts/pipeline/code_sync.py`, every 5 min): `verdict` and `reason`, the checkout's `branch` / `head` and `origin` (origin/main), since when a push is held, the fetch fails or main has diverged, `failed` (the commit that did not pass its tests here: its failing tests and the end of the run), `live` (the last fast-forward: old and new commit, subjects, how long the tests took and the suite's own last line), `in_progress` while a cycle has a candidate in hand (its `step`: testing, installing packages in production), `unfinished` from a cycle's first change to production until its verdict (the next cycle settles one that was left), `packages_left` when production's packages are a commit's that was not merged. Read by `health_check.check_code_sync`.",
    "monitoring/health_status.json": "The last health report.",
    "monitoring/engine_row_parity.json": "Whether each predictor was fed its trainer's row on the served fixtures.",
    "monitoring/served_replay.json": "A played day rebuilt as fixtures and compared with its training rows: the columns a fixture is served differently.",
    "monitoring/served_vs_trained.json": "When a kept served row was last compared with its training row.",
    "monitoring/live_loop_status.json": "The live loop's heartbeat.",
    "monitoring/service_code/web-dashboard.json": "Whether the dashboard runs the code on disk (`scripts/utils/service_code.py`).",
    "notification_history.jsonl": "Every notification sent (the macOS body, not the Telegram HTML).",
    "notification_preferences.json": "The notification settings a person chose on /system (channels, categories, quiet hours, mute); the code's defaults when absent.",
    "feedback/analysis.json": "The grader's report: served predictions against results.",
    "live/{date}.json": "The live monitor's day: scores, events and stats per match as ESPN reported them.",
    "lineup_history/predictions_{yyyymmdd}.json": "The day's last predicted elevens, kept so what was said before a match stays on file.",
    # --- upcoming: what the runs leave for the pages and the engine
    "upcoming/odds.json": "The 1X2 prices per match in the old flat shape (`odds_full.json` is the file with `source` and `priced_at`).",
    "upcoming/odds_extra_markets.json": "The per-event markets the Odds API sells one match at a time (alternate totals, where the 1.5 line lives; both teams to score, double chance, draw no bet), with `fetched_at` and a per-match `captured` stamp. Written only by a run with a key (`odds_fetcher`); the pick engine's price book and the O/U 1.5 scan read it.",
    "upcoming/odds_totals.json": "The totals lines per match in the old flat shape.",
    "upcoming/odds_bookmakers.json": "Per-book 1X2 prices, the input of the bookmaker comparison.",
    "upcoming/odds_movement.json": "Each 1X2 price at its first capture and now (`scripts/data/odds_tracker.py`): prices, no label.",
    "upcoming/bookmaker_analysis.json": "Per-match comparison of the books (the sharp books' de-vigged 1X2 beside the recreational books', and their largest gap): display.",
    "upcoming/current_form.json": "Each club's current form as the prediction run computed it, for the pages.",
    "upcoming/extended_markets.json": "Display rows for markets no model was scored on (both teams to score and the like), graded against the base rate.",
    "upcoming/h2h_upcoming.json": "Head-to-head history of each upcoming pair, for the pages.",
    "upcoming/standings.json": "The league table computed from the match record.",
    "upcoming/results.json": "The latest results fetch (settlement reads it).",
    "upcoming/weather.json": "The forecast per fixture as the prediction run fetched it.",
    "upcoming/manual_matches.json": "Fixtures typed in by hand; empty in normal running.",
    "upcoming/lineup_chain_status.json": "What each team-sheet source answered at the last fetch (ESPN, football-data.org, API-Football).",
    "external/injuries/.last_attempt.json": "When the day's injury list was last asked for (a list that cannot be taken is asked again after `SCRAPE_RETRY_HOURS`).",
    "external/transfermarkt/squad_snapshot_{season}.json": "The squads as last seen, the basis `transfer_change_detector` diffs a new listing against.",
    # --- betting: derived or operational
    "betting/drift_alerts.json": "Calibration-drift alerts `auto_settle` writes and the health check reads.",
    # --- models: the rest
    "models/deployment_state.json": "Which leagues may bet (`_league_betting_enabled`); Serie A is always on.",
    "models/goal_process/rare_events.json": "Base rates of rare events (own goal, red card, penalty, VAR) and the measured-dead conditioning.",
    "models/player_floors/halves_backtest.json": "The per-half player markets' gate (starters; shots and shots on target), measured on the same out-of-fold numbers as `backtest.json` and stamped with the same fit.",
    "models/universal/feature_quantiles.json": "Quantiles of the served rows' inputs, rewritten by every prediction run (not a model file: a release is not read from it).",
    "models/universal/over_under/training_report.json": "The last O/U training run's report (both lines).",
    "models/universal/over_under/candidate/ou_1_5_catboost_candidate_metadata.json": "The last O/U 1.5 candidate's record, released or held. No loader reads `candidate/`.",
    "models/universal/over_under/candidate/ou_2_5_catboost_candidate_metadata.json": "The last O/U 2.5 candidate's record, released or held.",
    "models/universal/over_under/candidate/ou_1_5_oof.parquet": "The last O/U 1.5 candidate's out-of-fold probabilities.",
    "models/universal/over_under/candidate/ou_2_5_oof.parquet": "The last O/U 2.5 candidate's out-of-fold probabilities.",
    "models/universal/over_under/prev/ou_1_5_catboost_prev_metadata.json": "The O/U 1.5 model the one in use replaced.",
    "models/universal/over_under/prev/ou_2_5_catboost_prev_metadata.json": "The O/U 2.5 model the one in use replaced.",
    # --- state: the rest
    "pipeline/day_wrap_state.json": "Which day's wrap-up card was last sent.",
    "pipeline/pre_kickoff_state.json": "Which pre-kickoff stages ran for which match (the 15-minute monitor's memory).",
    "pipeline/proof_of_edge_state.json": "The last proof-of-edge card sent.",
    "pipeline/t30_ticket_state.json": "Which T-30 tickets were sent.",
    "monitoring/health_state.json": "The health card's dedup state: which issues were already announced.",
    "monitoring/scheduler_state.json": "Each scheduled job's last run and outcome, as the cards read it.",
    "monitoring/launchd_install.json": "What the launchd installer last installed and retired.",
    "monitoring/state_backup.json": "Heartbeat of the daily off-disk backup (`scripts/utils/state_backup.py`).",
    "monitoring/alerts/alerts.json": "The monitor's alert log.",
    "monitoring/ingest_chain_status.json": "The old fallback ingest chain's last status (FotMob / ESPN stand-ins); not written since the rebuild.",
    "monitoring/sofascore_cooldown.json": "The Sofascore client's parked-until stamp (API tier). Only the unused second-league path can ask.",
    "monitoring/sofascore_cooldown_www.json": "The same for the www tier.",
    "monitoring/tg_ai_usage.json": "The Telegram bot's model usage today: questions asked and USD spent (`_ai_day`; limits TG_AI_DAILY_CALLS and TG_AI_DAILY_USD).",
    "monitoring/chat_usage.json": "The web chat's spend, one row a day (requests, tokens, estimated USD); `web.advisor.chat_budget` reads today's row against CHAT_DAILY_USD.",
    "monitoring/service_code/live-loop.json": "Whether the live loop runs the code on disk.",
    "monitoring/service_code/telegram-bot.json": "Whether the Telegram bot runs the code on disk.",
    "cache/espn_results.json": "The results fetcher's cache of ESPN's scoreboard.",
    "cache/odds/fd_fixtures.json": "football-data.co.uk's free fixtures file as last downloaded, with its `Last-Modified`.",
    "cache/odds_h2h+totals_{key}.json": "The Odds API's last answer for the bulk markets (1X2, totals), kept `CACHE_DURATION_MINUTES` so a second run inside the hour spends no credit (`odds_fetcher._get_cache_path`; one file per league and market list).",
    "cache/odds_lean_state.json": "What the lean odds profile has already spent on today: the day of the one bulk call and the captures taken per kickoff slot (`odds_fetcher.LEAN_STATE_FILE`).",
    ".pipeline_recovery_dedup.json": "The monitor's memory of recoveries already announced.",
    ".telegram_conversation.json": "The Telegram chat's last twenty entries (questions, tool calls and results, answers), kept so a restart does not lose the thread; /clear empties it.",
    ".telegram_keyboard.json": "Which keyboard layout the Telegram chat was last sent: the keyboard goes out once per layout, and again on /start or /help.",
    # --- fantacalcio
    "fantacalcio/my_team.json": "The owner's fantacalcio squad.",
    "fantacalcio/league_rosters.json": "Every squad of the fantacalcio league (`import_rosters.py`).",
    "fantacalcio/league_schedule.json": "The fantacalcio league's own calendar.",
    "fantacalcio/league_standings.json": "The fantacalcio league table.",
    "fantacalcio/auction_board.json": "The auction board's player values.",
    "fantacalcio/backtest_auctions.csv": "Auction backtest: one row per simulated auction.",
    "fantacalcio/backtest_candidates.csv": "Auction backtest: the candidate valuations compared.",
    "fantacalcio/backtest_folds.csv": "Auction backtest: per-fold results.",
    "fantacalcio/xi_advice.json": "The XI advisor's line-up for the next round, with its reasons.",
    "fantacalcio/xi_pin.json": "A line-up choice pinned by hand over the advisor's.",
    "fantacalcio/xi_notify_state.json": "Which line-up cards were already sent.",
    "fantacalcio/round_context.json": "The next round's context for the advisor (fixtures, rest, who is doubtful).",
    "fantacalcio/probabili.json": "Probable line-ups scraped for the round (`probabili.py`).",
    "fantacalcio/indisponibili.json": "Players listed as unavailable for the round.",
    "fantacalcio/rigoristi.json": "Each club's penalty takers.",
    "fantacalcio/sosfanta.json": "The SOS Fanta source's listing for the round.",
    "fantacalcio/news.json": "News items attached to the squad's players.",
    "fantacalcio/player_rates.json": "Per-player scoring and bonus rates from the match record.",
    "fantacalcio/team_pulse.json": "Per-club form summary for the advisor.",
    "fantacalcio/pred_ledger.json": "The advisor's predicted votes against the published ones.",
    "fantacalcio/tracker.json": "The season tracker: round by round, settable against hindsight.",
    "fantacalcio/tracker_heartbeat.json": "The fanta-tracker job's heartbeat.",
    "fantacalcio/rivals.json": "The league's other squads as the tracker scores them.",
    "fantacalcio/rival_modules.json": "The formations rivals fielded.",
    "fantacalcio/trades.json": "Trade ideas (`trades.py`).",
    "fantacalcio/svincolati.json": "Free agents worth a look.",
    "fantacalcio/scorer_edges.json": "Anytime-scorer edges of ONE priced match; applied only while that match is still to play.",
    "fantacalcio/scorer_odds_raw.json": "The anytime-scorer prices as fetched.",
}


# ---------------------------------------------------------------------------
# what is on disk
# ---------------------------------------------------------------------------


@dataclass
class Entry:
    key: str  # a path under data/, or a family with its placeholder
    files: list[Path] = field(default_factory=list)

    @property
    def newest(self) -> Path:
        return sorted(self.files, key=lambda p: p.name)[-1]

    @property
    def family(self) -> bool:
        return len(self.files) > 1


def family_key(rel: str) -> str:
    """``external/injuries/injuries_2026-12-06.parquet`` -> ``.../injuries_{date}.parquet``."""
    head, _, name = rel.rpartition("/")
    for pattern, placeholder in _FAMILY:
        name = pattern.sub(placeholder, name)
    return f"{head}/{name}" if head else name


def _collapsed_root(rel_parts: tuple[str, ...]) -> str | None:
    """The collapsed folder a file is under, if any."""
    for depth in range(1, len(rel_parts)):
        folder = "/".join(rel_parts[:depth])
        if folder in COLLAPSED or rel_parts[depth - 1] in COLLAPSED_NAMES:
            return folder
    return None


@dataclass
class Disk:
    entries: list[Entry]
    collapsed: dict[str, list[Path]]
    backups: list[Path]
    models: list[Path]
    other: Counter


def scan(data_dir: Path) -> Disk:
    groups: dict[str, Entry] = {}
    collapsed: dict[str, list[Path]] = defaultdict(list)
    backups: list[Path] = []
    models: list[Path] = []
    other: Counter = Counter()
    for path in sorted(p for p in data_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(data_dir)
        folder = _collapsed_root(rel.parts)
        if folder is not None:
            collapsed[folder].append(path)
            continue
        name = path.name
        if BACKUP.search(name):
            backups.append(path)
        elif name.endswith(IGNORED_SUFFIXES):
            other[path.suffix or name] += 1
        elif name.endswith(MODEL_SUFFIXES):
            models.append(path)
        elif path.suffix in (".parquet", ".json", ".jsonl", ".csv"):
            key = family_key(rel.as_posix())
            groups.setdefault(key, Entry(key)).files.append(path)
        else:
            other[path.suffix or name] += 1
    entries = list(groups.values())
    for entry in entries:
        if not entry.family:  # a family of one is the file itself
            entry.key = entry.files[0].relative_to(data_dir).as_posix()
    entries.sort(key=lambda e: (_top_rank(e.key), e.key.rsplit("/", 1)[0], e.key not in PRIMARY, e.key))
    return Disk(entries, dict(collapsed), backups, models, other)


def _top_rank(key: str) -> int:
    top = key.split("/", 1)[0] if "/" in key else "."
    return TOP_ORDER.index(top) if top in TOP_ORDER else len(TOP_ORDER)


# ---------------------------------------------------------------------------
# who names a file
# ---------------------------------------------------------------------------


def read_code(project_root: Path, roots: Iterable[str] = CODE_ROOTS) -> dict[str, str]:
    """Every production source file's text, by its repo-relative path."""
    out: dict[str, str] = {}
    for root in roots:
        base = project_root / root
        files = (
            [base]
            if base.is_file()
            else sorted(p for p in base.rglob("*") if p.suffix in (".py", ".html", ".yaml", ".plist"))
            if base.is_dir()
            else []
        )
        for path in files:
            # this module names every file it describes: it is not a reader of any
            if "__pycache__" in path.parts or path.resolve() == Path(__file__).resolve():
                continue
            try:
                out[path.relative_to(project_root).as_posix()] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return out


def needles(key: str) -> list[str]:
    """The texts a module would hold if it named this file."""
    head, _, name = key.rpartition("/")
    found = [name]
    if "{" in name:
        prefix = name.split("{", 1)[0]
        # a family: the constant part of its name, or (when that is too short
        # to mean anything) its folder as a path component
        found = [prefix] if len(prefix) >= 6 else [f'"{head.rsplit("/", 1)[-1]}"']
    if "serie_a" in name:  # f"features_{league}.parquet"
        found.append(name.replace("serie_a", "{league}"))
    # f"ou_{line}_catboost_metadata.json": the longest stretch with no digit in it
    chunks = [c for c in re.split(r"\d+", name.split("{", 1)[0] if "{" in name else name) if len(c) >= 12]
    if chunks and re.search(r"\d", name):
        found.append(max(chunks, key=len))
    return found


def named_by(key: str, code: dict[str, str]) -> list[str]:
    wanted = needles(key)
    return sorted(path for path, text in code.items() if any(n in text for n in wanted))


def namesakes(keys: Iterable[str]) -> dict[str, list[str]]:
    """Each entry whose file name another entry has too -> those other entries."""
    by_name: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        by_name[key.rpartition("/")[2]].append(key)
    return {key: [o for o in same if o != key] for same in by_name.values() if len(same) > 1 for key in same}


def own_folder(key: str, others: list[str]) -> str | None:
    """The nearest folder of ``key`` that none of its namesakes is under."""
    head, _, name = key.rpartition("/")
    theirs = {part for other in others for part in other.split("/")[:-1]}
    for part in reversed(head.split("/")):
        if part and part not in theirs and part not in name:
            return part
    return None


def told_apart(key: str, others: list[str], namers: list[str], code: dict[str, str]) -> tuple[list[str], str]:
    """The modules that name a shared file name AND this file's own folder, and what the entry says of it.

    A search for `backtest.json` finds every module that names any of the five
    gate files of that name: each entry listed all nine. The folder is looked
    for whatever its case (`PARSED_DIR / "matches.parquet"` names `parsed`).
    Where no folder is the file's own, or no module names it, the whole list
    stays and the entry says the search could not tell the files apart.
    """
    folder = own_folder(key, others)
    if folder:
        kept = [m for m in namers if folder.lower() in code[m].lower()]
        if kept:
            share = "1 other file has" if len(others) == 1 else f"{len(others)} other files have"
            return kept, (
                f" ({share} this name: of the {len(namers)} modules that name it, those that also name `{folder}`)"
            )
    listed = ", ".join(f"`data/{o}`" for o in others)
    return (
        namers,
        f" ({listed} {'has' if len(others) == 1 else 'have'} the same name: the search cannot tell them apart)",
    )


# ---------------------------------------------------------------------------
# one file
# ---------------------------------------------------------------------------


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _cell(value: Any, width: int = 30) -> str:
    text = repr(value) if isinstance(value, str) else str(value)
    text = " ".join(text.split())
    if len(text) > width:
        text = text[: width - 1] + "…"
    return text.replace("|", "\\|").replace("`", "'")


def _num(x: Any) -> str:
    try:
        return f"{float(x):.4g}"
    except (TypeError, ValueError):
        return "—"


def parquet_lines(path: Path, wide: dict[str, dict[str, float]] | None = None, key: str = "") -> list[str]:
    """The audit of one table. ``wide`` remembers the fill rate of every
    column of the wide tables already audited: a later table with (nearly) the
    same columns is set against the first instead of being printed again."""
    import pandas as pd

    df = pd.read_parquet(path)
    out = [f"- **Rows:** {len(df):,} · **Columns:** {df.shape[1]:,}"]
    for col in ("match_date", "date", "commence_time", "scraped_at"):
        if col in df.columns:
            when = pd.to_datetime(df[col], errors="coerce", utc=True).dropna()
            if len(when):
                out.append(f"- **`{col}`:** {when.min():%Y-%m-%d} → {when.max():%Y-%m-%d}")
                break
    if "season" in df.columns and df["season"].notna().any():
        seasons = sorted(str(s) for s in df["season"].dropna().unique())
        out.append(f"- **Seasons:** {len(seasons)} ({seasons[0]} → {seasons[-1]})")
    if "source" in df.columns and df["source"].notna().any():
        counts = df["source"].astype(str).value_counts().head(4)
        out.append("- **`source`:** " + ", ".join(f"{name} {n:,}" for name, n in counts.items()))
    if wide is not None and df.shape[1] >= WIDE:
        fill = {str(c): _filled(df[c]) for c in df.columns}
        for earlier, known in wide.items():
            shared = set(fill) & set(known)
            if len(shared) >= 0.9 * max(len(fill), len(known)):
                return out + _against(fill, known, earlier, len(df))
        wide[key] = fill
    out += [
        "",
        "| # | Column | Dtype | Filled % | Distinct | Sample | Min | Max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, col in enumerate(df.columns, 1):
        out.append(_column_row(i, str(col), df[col]))
    return out


def _filled(s: Any) -> float:
    """Share of a column that holds a value: not null, and not an empty string."""
    from pandas.api import types as pt

    if not len(s):
        return float("nan")
    filled = s.notna()
    if pt.is_object_dtype(s) or pt.is_string_dtype(s):
        filled = filled & (s.astype(str).str.len() > 0)
    return float(filled.mean())


def _names(cols: list[str], limit: int = 40) -> str:
    shown = ", ".join(f"`{c}`" for c in cols[:limit])
    return shown + (f" (+{len(cols) - limit} more)" if len(cols) > limit else "")


def _against(fill: dict[str, float], known: dict[str, float], earlier: str, rows: int) -> list[str]:
    """A wide table set against the one already audited with its columns."""
    only_here = [c for c in fill if c not in known]
    not_here = [c for c in known if c not in fill]
    shared = [c for c in fill if c in known]
    out = [
        f"- **Columns:** the {len(shared):,} of `data/{earlier}`"
        + (f", {len(only_here)} of its own" if only_here else "")
        + (f", {len(not_here)} of that table missing here" if not_here else "")
        + ". The table is not repeated; what differs:"
    ]
    if only_here:
        out.append(f"- **Only here:** {_names(only_here)}")
    if not_here:
        out.append(f"- **Not here:** {_names(not_here)}")
    if rows:
        blank = [c for c in shared if fill[c] == 0 and known[c] > 0]
        partly = sorted(
            (c for c in shared if 0 < fill[c] < 1 and abs(fill[c] - known[c]) >= 0.05), key=lambda c: fill[c]
        )
        out.append(
            f"- **Blank on every row here, filled there ({len(blank)}):** {_names(blank, 80) if blank else 'none'}"
        )
        if partly:
            out.append(
                f"- **Filled at least 5 points differently ({len(partly)}):** "
                + ", ".join(f"`{c}` {100 * fill[c]:.0f}% (there {100 * known[c]:.0f}%)" for c in partly[:60])
                + (f" (+{len(partly) - 60} more)" if len(partly) > 60 else "")
            )
    return out


def _column_row(i: int, name: str, s: Any) -> str:
    import pandas as pd
    from pandas.api import types as pt

    n = len(s)
    filled = s.notna()
    if pt.is_object_dtype(s) or pt.is_string_dtype(s):
        # "" is not a value: an empty string counts as blank
        filled = filled & (s.astype(str).str.len() > 0)
    pct = f"{100 * filled.mean():.1f}%" if n else "—"
    present = s[filled]
    try:
        distinct = f"{present.nunique():,}"
    except TypeError:  # lists, dicts
        distinct = "—"
    sample = low = high = "—"
    if len(present):
        if pt.is_bool_dtype(s):
            sample = f"true {100 * present.astype(bool).mean():.0f}%"
        elif pt.is_numeric_dtype(s):
            sample = f"median {_num(present.median())}"
            low, high = _num(present.min()), _num(present.max())
        elif pt.is_datetime64_any_dtype(s):
            low, high = f"{present.min():%Y-%m-%d}", f"{present.max():%Y-%m-%d}"
        else:
            sample = _cell(present.iloc[0])
    dtype = str(s.dtype).replace("|", "/")
    if isinstance(s.dtype, pd.CategoricalDtype):
        dtype = "category"
    return f"| {i} | `{name}` | {dtype} | {pct} | {distinct} | {sample} | {low} | {high} |"


def _kind(value: Any) -> str:
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    if isinstance(value, list):
        return f"list[{len(value)}]"
    return type(value).__name__ if value is not None else "null"


def _fields(record: Any, limit: int = 40) -> str:
    if not isinstance(record, dict):
        return _kind(record)
    names = [f"`{k}`" for k in list(record)[:limit]]
    more = f" (+{len(record) - limit} more)" if len(record) > limit else ""
    return ", ".join(names) + more


def _records_of(value: Any) -> Any | None:
    """The first record when ``value`` is a list or a map of records."""
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return value[0]
    if isinstance(value, dict) and len(value) >= 3 and all(isinstance(v, dict) for v in value.values()):
        return next(iter(value.values()))
    return None


def json_lines(path: Path, max_keys: int = 40) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"- **Could not be read as JSON:** {type(e).__name__}"]
    record = _records_of(payload)
    if isinstance(payload, list):
        out = [f"- **Top level:** a list of {len(payload):,}"]
        if record is not None:
            out.append(f"- **A record's fields:** {_fields(record)}")
        return out
    if not isinstance(payload, dict):
        return [f"- **Top level:** {_kind(payload)} `{_cell(payload, 60)}`"]
    if record is not None and len(payload) >= 8:
        some = ", ".join(f"`{_cell(k, 44)}`" for k in list(payload)[:3])
        return [
            f"- **Top level:** a map of {len(payload):,} records (e.g. {some})",
            f"- **A record's fields:** {_fields(record)}",
        ]
    out = [f"- **Top level:** a dict of {len(payload):,} keys", "", "| Key | Holds | Detail |", "|---|---|---|"]
    for key in list(payload)[:max_keys]:
        value = payload[key]
        inner = _records_of(value)
        if inner is not None:
            detail = "records with " + _fields(inner, 14)
        elif isinstance(value, dict):
            detail = (
                "keys " + ", ".join(f"`{_cell(k, 30)}`" for k in list(value)[:8]) + (" …" if len(value) > 8 else "")
            )
        elif isinstance(value, list):
            detail = _cell(value[:4], 70) if value else "empty"
        else:
            detail = f"`{_cell(value, 70)}`"
        out.append(f"| `{_cell(key, 50)}` | {_kind(value)} | {detail} |")
    if len(payload) > max_keys:
        out.append(f"| … | | {len(payload) - max_keys:,} more keys |")
    return out


def jsonl_lines(path: Path) -> list[str]:
    try:
        rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as e:
        return [f"- **Could not be read:** {type(e).__name__}"]
    out = [f"- **Lines:** {len(rows):,}"]
    for line in reversed(rows):
        try:
            out.append(f"- **The last line's fields:** {_fields(json.loads(line))}")
            break
        except ValueError:
            continue
    return out


def csv_lines(path: Path) -> list[str]:
    import pandas as pd

    try:
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    except (OSError, ValueError) as e:
        return [f"- **Could not be read as CSV:** {type(e).__name__}"]
    names = ", ".join(f"`{c}`" for c in list(df.columns)[:60])
    more = f" (+{df.shape[1] - 60} more)" if df.shape[1] > 60 else ""
    return [f"- **Rows:** {len(df):,} · **Columns:** {df.shape[1]:,}", f"- **Columns:** {names}{more}"]


def _file_lines(path: Path, wide: dict[str, dict[str, float]], key: str) -> list[str]:
    if path.suffix == ".parquet":
        return parquet_lines(path, wide, key)
    if path.suffix == ".json":
        return json_lines(path)
    if path.suffix == ".jsonl":
        return jsonl_lines(path)
    return csv_lines(path)


def _when(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).astimezone().strftime("%Y-%m-%d %H:%M")


def entry_lines(
    entry: Entry,
    data_dir: Path,
    code: dict[str, str],
    wide: dict[str, dict[str, float]],
    same_name: list[str] | None = None,
) -> list[str]:
    newest = entry.newest
    out = [f"### `data/{entry.key}`", ""]
    # a family of one is listed under its own name and described under the family's
    said = DESCRIPTIONS.get(entry.key) or DESCRIPTIONS.get(family_key(entry.key))
    out.append(said if said else "_No line in `DESCRIPTIONS` says what this file is for._")
    out.append("")
    if entry.family:
        names = sorted(p.name for p in entry.files)
        total = sum(p.stat().st_size for p in entry.files)
        out.append(
            f"- **Family:** {len(names)} files, `{names[0]}` → `{names[-1]}` ({_size(total)} in all); audited: `{newest.name}`"
        )
    out.append(f"- **Size:** {_size(newest.stat().st_size)} · **Written:** {_when(newest)}")
    namers = named_by(entry.key, code)
    shared = ""
    if namers and same_name:
        namers, shared = told_apart(entry.key, same_name, namers, code)
    if namers:
        shown = ", ".join(f"`{n}`" for n in namers[:8])
        more = f" (+{len(namers) - 8} more)" if len(namers) > 8 else ""
        out.append(f"- **Named in code by:** {shown}{more}{shared}")
    else:
        out.append(
            "- **Named in code by:** nothing by this name (a name put together at run time is not found by a"
            " text search; ask before deleting)"
        )
    try:
        body = _file_lines(newest, wide, entry.key)
    except Exception as e:  # noqa: BLE001 - a file the audit cannot open is said, the rest is still written
        body = [f"- **Could not be audited:** {type(e).__name__}: {_cell(e, 120)}"]
    return out + body + [""]


# ---------------------------------------------------------------------------
# the block
# ---------------------------------------------------------------------------


def render(data_dir: Path = DATA_DIR, project_root: Path = PROJECT_ROOT, now: datetime | None = None) -> str:
    disk = scan(data_dir)
    code = read_code(project_root)
    taken = (now or datetime.now(UTC).astimezone()).strftime("%Y-%m-%d %H:%M")
    n_files = sum(len(e.files) for e in disk.entries)
    out = [
        BEGIN,
        "",
        f"*Taken {taken} from the files on disk: {n_files:,} files in {len(disk.entries):,} entries. Generated: change"
        " the data or `DESCRIPTIONS` in `scripts/diagnostics/data_catalog_audit.py` and run it again; an edit here is"
        " lost at the next run.*",
        "",
        "*Filled % = not null and not an empty string. Distinct counts the filled values. A family of dated or"
        ' per-season files is one entry, audited on its newest member. "Named in code by" is a text search for the'
        " file's name: where to look first, not a proof of who writes it. A name several files share is narrowed to"
        " the modules that also name the file's own folder.*",
        "",
    ]
    wide: dict[str, dict[str, float]] = {}
    same_name = namesakes(e.key for e in disk.entries)
    top = None
    for entry in disk.entries:
        this_top = entry.key.split("/", 1)[0] if "/" in entry.key else "(data root)"
        if this_top != top:
            top = this_top
            out += [
                f"## Audit: `data/{top}/`" if top != "(data root)" else "## Audit: files at the root of `data/`",
                "",
            ]
        out += entry_lines(entry, data_dir, code, wide, same_name.get(entry.key))
    out += _collapsed_lines(disk, data_dir) + _model_lines(disk, data_dir) + _backup_lines(disk, data_dir)
    out.append(END)
    return "\n".join(out) + "\n"


def _collapsed_lines(disk: Disk, data_dir: Path) -> list[str]:
    if not disk.collapsed:
        return []
    out = [
        "## Audit: folders counted, not walked",
        "",
        "| Folder | Files | Size | Newest | What |",
        "|---|---|---|---|---|",
    ]
    for folder in sorted(disk.collapsed):
        files = disk.collapsed[folder]
        newest = max(files, key=lambda p: p.stat().st_mtime)
        what = COLLAPSED.get(folder) or "kept copies of what a deleted or replaced writer left"
        out.append(
            f"| `data/{folder}/` | {len(files):,} | {_size(sum(p.stat().st_size for p in files))} |"
            f" `{newest.name}` ({_when(newest)[:10]}) | {what} |"
        )
    return out + [""]


def _model_lines(disk: Disk, data_dir: Path) -> list[str]:
    if not disk.models:
        return []
    out = ["## Audit: model files", "", "| File | Size | Written |", "|---|---|---|"]
    for path in disk.models:
        out.append(f"| `data/{path.relative_to(data_dir).as_posix()}` | {_size(path.stat().st_size)} | {_when(path)} |")
    return out + [""]


def _backup_lines(disk: Disk, data_dir: Path) -> list[str]:
    out: list[str] = []
    if disk.backups:
        out += ["## Audit: backups a repair left beside a file", "", "| File | Size | Written |", "|---|---|---|"]
        for path in disk.backups:
            out.append(
                f"| `data/{path.relative_to(data_dir).as_posix()}` | {_size(path.stat().st_size)} | {_when(path)} |"
            )
        out.append("")
    if disk.other:
        kinds = ", ".join(f"{n} `{kind}`" for kind, n in sorted(disk.other.items()))
        out += [f"*Not audited (locks, logs, spreadsheets and the like): {kinds}.*", ""]
    return out


def audited_keys(block: str) -> set[str]:
    return set(re.findall(r"^### `data/([^`]+)`$", block, flags=re.M))


def split_catalog(text: str) -> tuple[str, str, str]:
    """(before the block, the block, after it). Raises when the markers are not
    both there exactly once: a catalogue this cannot place its block in is not
    rewritten."""
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
        raise ValueError(f"{CATALOG.name} must hold the two audit markers once each, in order")
    head, rest = text.split(BEGIN, 1)
    block, tail = rest.split(END, 1)
    return head, BEGIN + block + END, tail


def check(data_dir: Path = DATA_DIR, catalog: Path = CATALOG) -> list[str]:
    """What the block and the disk disagree on (entries, not numbers)."""
    _, block, _ = split_catalog(catalog.read_text(encoding="utf-8"))
    in_doc = audited_keys(block)
    on_disk = {e.key for e in scan(data_dir).entries}
    problems = [f"on disk and not in the audit: data/{k}" for k in sorted(on_disk - in_doc)]
    problems += [f"in the audit and no longer on disk: data/{k}" for k in sorted(in_doc - on_disk)]
    return problems


def write(data_dir: Path = DATA_DIR, catalog: Path = CATALOG, project_root: Path = PROJECT_ROOT) -> int:
    head, _, tail = split_catalog(catalog.read_text(encoding="utf-8"))
    block = render(data_dir, project_root)
    catalog.write_text(head + block.rstrip("\n") + tail, encoding="utf-8")
    return len(audited_keys(block))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="say what the audit and the disk disagree on; write nothing"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check()
        for line in problems:
            print(line)
        print(
            f"{len(problems)} difference(s) between the audit and the disk"
            if problems
            else "the audit names every data file on disk"
        )
        return 1 if problems else 0
    print(f"audit rewritten: {write()} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
