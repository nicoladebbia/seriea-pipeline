# CLEANUP_PLAN.md — Kill-list, Keep-list & Architecture Gaps
> Generated 2026-06-01 from the 22-agent audit. Every deletion was re-verified mechanically: zero Python importers, zero string-invocations, zero launchd-plist references. Companion to ARCHITECTURE_MAP.md.

## 1. Confirmed deletions (true garbage — safe to remove)
All verified `py_refs=0 plist_refs=0`. These are abandoned experiments, not one-shots. Git history preserves them.

| File | Confidence | Reason |
|---|---|---|
| `scripts/models/breakthrough.py` | high | Abandoned model-training experiment. Zero importers, not in any live entry point or plist. Writes only MODELS_DIR/markets/breakthrough_results.json (the ripped-out corners/cards area, dead per CLAUDE.md 2026-05-06). Hangs off the experimental comprehensive_markets.py island. No artifact consumed by live code. |
| `scripts/models/calibrated_ensemble.py` | high | Abandoned experiment off the comprehensive_markets.py dead cluster. Zero importers, not invoked by any plist or live entry point, produces no artifact consumed by the pipeline. |
| `scripts/models/draw_aware_ensemble.py` | high | Abandoned experiment off the comprehensive_markets.py dead cluster. Zero importers, not invoked anywhere. The draw model of the day was draw_detector.cbm (trained by retrain_draw_detector.py), not this; both were deleted 2026-12-05. |
| `scripts/models/draw_oracle.py` | high | Abandoned experiment off the comprehensive_markets.py dead cluster. Zero importers, not invoked. Superseded by the draw_detector path (deleted 2026-12-05). |
| `scripts/models/optimize_ensemble_calibration.py` | high | Abandoned optimization experiment. Zero importers, not invoked by any plist or live code. Live calibration lives in ml/calibration.py and the walkforward pipeline. |
| `scripts/models/optimize_weights.py` | high | Superseded duplicate of scripts/models/weight_optimizer.py, which was itself deleted on 2026-12-05 with the typed 1X2 blend it tuned (the served 1X2 is the model alone; the component ledger's refit is the only writer of a weight). |
| `scripts/models/push_accuracy.py` | high | Abandoned accuracy-push experiment. The single reference (ensemble_prediction_engine.py:449) is a code comment about feature parity, not an import or invocation. Zero real importers, not in any plist. |
| `scripts/models/stacking_meta.py` | high | Abandoned experiment off the comprehensive_markets.py dead cluster. Zero importers, not invoked. |
| `scripts/models/tune_fast.py` | high | Abandoned tuning experiment off the comprehensive_markets.py dead cluster. Zero importers, not invoked. |
| `scripts/models/unified_model.py` | high | Abandoned experiment off the comprehensive_markets.py dead cluster. Zero importers, not invoked. Live unified training is scripts/models/train_unified.py (in reachable_from_live). |
| `scripts/models/predict_scorer_suitability.py` | medium | Abandoned player-prediction experiment. Zero importers, not invoked by any plist or live entry point. |
| `web/predictor.py` | high | Dead. Zero importers across the repo; web/app.py never imports MatchPredictor and serves predictions from pre-built predictions.json files instead. No runtime wiring exists. Confirmed by grep for MatchPredictor/web.predictor. |

**Total: 12 files.** The `scripts/models/` cluster (10 of them) all hang off the abandoned `comprehensive_markets.py` island — the corners/cards/BTTS work ripped out 2026-05-06.

## 2. Keep-list — one-shot scripts (do NOT delete)
Zero importers, but valid standalone backfills/diagnostics/scrapers. Project rule keeps these; git preserves re-derivation.

- `scraper/cloudflare_solver.py`
- `scraper/fbref_auto_scraper.py`
- `scraper/fbref_fast.py`
- `scraper/upcoming.py`
- `scripts/models/validate_league_deployment.py`
- `scripts/analysis/backtest_multimarket.py`
- `scripts/analysis/calibration_analysis.py`
- `scripts/analysis/data_quality_report.py`
- `scripts/analysis/feature_importance_analysis.py`
- `scripts/analysis/high_confidence_analyzer.py`
- `scripts/analysis/player_data_audit.py`
- `scripts/analysis/validate_player_backfill.py`
- `scripts/diagnostics/subset_alpha_search.py`
- `parser/html_parser.py`

## 3. Architecture gaps — should-be-connected-but-isn't
Validated all 7 narrator-flagged files against .plans/repo-audit/import_graph.json plus precise import-grep cross-checks. Core finding: ZERO of the 7 are genuine "missing wires" — the narrators' should-be-connected premise is wrong for this file class. They split into three real actions. (1) DEDUPE: subset_alpha_fresh.py and subset_alpha_fresh_epl.py differ by exactly 6 lines (all league-param swaps) — collapse to one league-parametrized file. The narrator's separate "subset_alpha_search is an exact duplicate" claim is FALSE; search.py has genuinely different model-selection logic and stays. (2) DELETE dead twins where a live replacement already exists: formation_analyzer.py (live = features/formation_analysis.py; scripts/prediction/formation_predictor.py was deleted 2026-12-05); plus three orphans the narrators MISSED — ml/ou_model.py (live = scripts/models/over_under_model.py), ml/meta_learner.py (was the inline MetaLearnerCombiner in ensemble_prediction_engine.py, deleted 2026-12-05), and ml/prediction.py + ml/comparison.py (zero importers, no successor). Wiring any of these in would be wrong — they're superseded. (3) FALSE ALARMS, working as designed: backtest_multimarket.py (narrator's "imports player_xg_model without using it" is false — it instantiates LineupXGPredictor at lines 469-476; and it imports backtest_unified rather than being superseded by it), backtest_player_props.py, calibration_analysis.py, data_quality_report.py — all are __main__ diagnostics/backtests; imported_by=[] is the intended architecture, and the live data-quality wire already exists via health_check.py. Ranked dedupe + dead-twin deletes above false alarms. Key caveat: import_graph.json's imported_by is accurate for module imports but cannot see reimplementations (meta_learner) — I verified the four dead modules with direct grep, not graph alone.

| File | Should connect to | Why | Impact |
|---|---|---|---|
| `scripts/diagnostics/subset_alpha_fresh.py + scripts/diagnostics/subset_alpha_fresh_epl.py` | Merge into one league-parametrized scripts/diagnostics/subset_alpha_fresh.py with a --league arg | REAL duplication, confirmed by diff: the two files differ by exactly 6 lines, all of which are league-param swaps (matches["league"]=="serie_a" vs "premier_league", features_serie_a.parquet vs features_premier_league.parquet, models/walkforward/serie_a vs /premier_league). The other ~446 lines are byte-identical. This is the only flagged item that is a genuine maintenance gap. Collapse to one file taking league as a parameter (the codebase already uses ACTIVE_LEAGUES conventions elsewhere). NOTE: the narrator's separate claim that subset_alpha_search.py is an 'exact duplicate' is FALSE — search.py differs from fresh.py in real model-selection logic (fresh maps 2025-26 to a separately-trained 1x2__fresh_2025_seed42 model; search uses the latest-available fold season_2024-2025.cbm). Keep search.py separate. | medium |
| `scripts/analysis/formation_analyzer.py` | DELETE — superseded by the live formation path: features/formation_analysis.py (imported by features/build.py + ensemble_prediction_engine.py) and scripts/prediction/formation_predictor.py (since deleted, 2026-12-05) | Narrator is RIGHT that it has no consumers (imported_by=[], only referenced by a smoke-import in tests/test_pipeline.py line 62), but WRONG to frame it as a missing wire. Wiring it in would be a mistake: a fully-live formation subsystem already exists and is consumed by both the feature build and the prediction engine. This standalone CLI (--match/--all/--tier2-update) is the older, superseded twin. Action is delete, not connect. | medium |
| `ml/ou_model.py` | DELETE — superseded by the live OU path: scripts/models/over_under_model.py (imported by run_full_pipeline.py) | GAP THE NARRATORS MISSED. Dead module sitting in the live ml/ directory. imported_by=[] in the graph and zero real importers confirmed by grep (the only 'ou_model' hits are self-references and the unrelated scripts/models/over_under_model.py). It defines train_goals_model/predict_ou/predict_btts — an entire parallel OU+BTTS implementation that nothing calls. The production OU market is served by scripts/models/over_under_model.py, which IS wired into run_full_pipeline. Delete the orphan. | medium |
| `ml/meta_learner.py` | DELETE — superseded by the inline MetaLearnerCombiner class in scripts/prediction/ensemble_prediction_engine.py (deleted 2026-12-05) | GAP THE NARRATORS MISSED, and a trap I almost fell into. A noisy substring grep suggested the ensemble engine references meta_learner, but the engine actually defines its OWN MetaLearnerCombiner class internally (loads data/models/universal/meta_learner.pkl) and never imports ml/meta_learner.py. Confirmed: zero real importers (grep for 'from ml.meta_learner import' returns nothing). The live meta-learner was reimplemented inside the engine; this module is dead. Delete. | medium |
| `ml/prediction.py + ml/comparison.py` | DELETE — orphans in the live ml/ directory; no live successor needed, no importers | GAP THE NARRATORS MISSED. Both have imported_by=[] in the graph and zero real importers confirmed by precise grep ('from ml.prediction import' / 'from ml.comparison import' both return nothing — earlier apparent hits were substring noise like 'prediction' inside 'predictions'). They sit in ml/ alongside live model code, which makes them look load-bearing during code-reading. Dead weight; delete to stop future readers treating them as part of the model stack. | low |
| `scripts/analysis/backtest_multimarket.py` | No wire needed — FALSE ALARM. Standalone backtest by design. | Both narrator sub-claims are WRONG, verified in the file body. (1) 'imports player_xg_model without using it' is false: lines 469-476 actively instantiate PlayerXGDatabase and LineupXGPredictor and use them for lineup-xG scoring (lines 314-350). (2) 'superseded by backtest_unified' is backwards: backtest_multimarket IMPORTS backtest_unified (it sits on top of unified, not under it). It is a __main__ analysis tool with imported_by=[] — that is the intended architecture for a backtest, not a missing connection. | low |
| `scripts/analysis/backtest_player_props.py, scripts/analysis/calibration_analysis.py, scripts/analysis/data_quality_report.py` | No wire needed — FALSE ALARMS. Standalone diagnostics/backtests by design. | All three are __main__-entrypoint analysis tools with imported_by=[]; not being in the live pipeline is the architecture, not a gap. backtest_player_props correctly sits on scripts/betting/player_predictions.py (which IS live, imported by run_full_pipeline). calibration_analysis correctly imports the live ensemble_prediction_engine to analyze its calibration offline. data_quality_report's checks are duplicated by the LIVE health path (scripts/pipeline/health_check.py:check_data_quality, run by monitor.py + scheduler.py) — so the live data-quality wire already exists; the analysis-tier report is a deeper offline diagnostic, not a missing feedback loop. | low |

## 4. Live/active files graded D or F (0) — edit candidates
These run in production or are kept one-shots but scored low on observable quality. Worth a cleanup pass.

| File | Grade | Signal | Improve |
|---|---|---|---|

## 5. Reconciliation — gap-analyst overrides (verified)

The architecture-gap agent caught 4 dead orphans the file-narrators and the cleanup-adjudicator missed (adjudicator wrongly filed them as one-shots). Re-verified `refs=0` + live successor exists → **added to the delete set**:

| File | Verified | Live successor |
|---|---|---|
| `ml/ou_model.py` | refs=0 | `scripts/models/over_under_model.py` (live, run_full_pipeline) |
| `ml/meta_learner.py` | refs=0 | inline `MetaLearnerCombiner` in `scripts/prediction/ensemble_prediction_engine.py` (deleted 2026-12-05) |
| `ml/prediction.py` | refs=0 | orphan, no successor needed |
| `ml/comparison.py` | refs=0 | orphan, no successor needed |

**Final safe-delete count: 16** (12 confirmed + these 4).

### Flagged for review (NOT auto-deleted)
- `scripts/diagnostics/subset_alpha_fresh.py` + `subset_alpha_fresh_epl.py` — differ by exactly 6 lines (league params). **Merge** into one `--league`-parametrized file. Left for you (it's an edit, not a delete).
- `scripts/analysis/formation_analyzer.py` — superseded by `features/formation_analysis.py`, but `tests/test_pipeline.py` smoke-imports it. Deleting breaks the test. Decide: drop the test stanza + delete, or keep both.

## 6. Merge surface (dedicated pass)

Probed structurally (AST symbol-overlap within each module) + by name pattern, beyond what the audit agents returned (they proposed zero merges).

| Candidate | Verdict | Evidence |
|---|---|---|
| `scripts/diagnostics/subset_alpha_fresh.py` + `subset_alpha_fresh_epl.py` | **MERGE** | Differ by exactly 6 lines, all league params. Collapse into one file with a `--league` arg. |
| `models/simulator/base_rates/{card_rates,corner_rates,shot_generator}.py` | **DO NOT MERGE** | 57–80% method-name overlap is a shared `fit/is_fit/predict` *interface*, not duplicated logic — bodies differ. If anything, extract a `BaseRateEstimator` ABC to make the contract explicit. A refactor, not a merge. |
| All other live files | No merge | No structural (≥50% symbol overlap) or name-pattern near-duplicates found. The 2026-04-27 cleanup that removed the `_v2`/`_hotfix` sprawl also eliminated the duplicate surface. |

**Net: exactly 1 real merge** (`subset_alpha_fresh` pair). The repo is genuinely close to duplicate-free.

## 7. Resolution log (2026-06-01)

All actionable items closed:
- **§1 + §5 deletions (16 files):** done.
- **§6 merge (`subset_alpha_fresh`):** done — `--league` flag, `_epl` deleted, output-overwrite bug fixed.
- **§6 simulator base_rates:** left untouched (interface, not duplicate) — correct.
- **§4 D/F live files:** none existed (all F-grades were on the now-deleted dead files).
- **`formation_analyzer.py`:** DELETED. Superseded by `features/formation_analysis.py` + `scripts/prediction/formation_predictor.py` (deleted 2026-12-05). Removed its line from `tests/test_pipeline.py::test_imports`.

**Bonus finding (smoke-test rot):** while removing the formation line, found `tests/test_pipeline.py::test_imports` was silently "failing" 4 imports for modules that no longer exist (`scripts.realtime_prediction_engine`, `scripts.betting_engine`, `scripts.advanced_betting_engine`, `scripts.live_betting` — all deleted in past cleanups, test never updated). The test swallows ImportError into `add_fail`, so these never surfaced. Removed all 4 dead entries. `test_imports` now passes green (13/13 modules import).

**Open for owner (judgment, not cleanup):** none. CLEANUP_PLAN fully actioned.

## 8. Resolution log (2026-12 rebuild)

The match record moved to ESPN and everything that could only read a source this machine is refused by was deleted rather than left scheduled: the FBref / Sofascore / Understat parser chain and its tests, the Sofascore standings scraper and the EPL table watcher (`scraper/sofascore_standings.py`, `scripts/data/sofascore_watcher.py`), the dashboard's Sofascore page scrapes, `features/injury_impact.py`, `features/enhanced_weather.py`. Keep-list entries whose file no longer exists were removed from §2 (`scripts/analysis/backtest_player_props.py`, `scripts/analysis/formation_analyzer.py`, `ml/comparison.py`, `ml/ou_model.py`, `ml/prediction.py`). `install_launchd.RETIRED_JOBS` names the four retired launchd jobs and why. Not deleted, on purpose: the Sofascore client (`scraper/sofascore_client.py` parks on the first refusal, with a cooldown that doubles up to a day; its live and line-up callers are deleted) and the per-league machinery a second league would need.

**2026-12-05, the feature build.** 20 of the 58 pipeline steps had no source left (FBref `player_stats` / `goalkeeper_stats` / `shots`, Understat players and PPDA, worldfootball referee assignments, Sofascore's player vocabulary, captains and per-match JSON, a substitution ledger only a dashboard button wrote). Measured by wrapping every step of a real build: none added a column that reached the frame, and together they wrote 23 warnings into every build log. Deleted with their 19 modules (`features/{player_impact,team_aggregates,gk_quality,shot_quality,advanced_player,advanced_shots,advanced_player_sofascore,understat_features,sofascore_features,sofascore_indices,player_depth,lineup_xg,xi_quality,captain_features,fbref_features,pressing,substitution_features,missing_players,first_half_splits}.py`), their tests, `scraper/understat_scraper.py`, `scripts/data/scrape_understat_matches.py`, `scraper.referee.merge_referee_with_matches` and the `parsed_input_keying` health check (it guarded two FBref files that no longer exist). The frame rebuilt without them is identical cell for cell (8,112 x 960).

**2026-12-05, the post-calibration shifts.** `scripts/prediction/intelligence_integrator.py` (278 lines) and `scripts/analysis/player_analyzer.py` (1,509) are deleted with pipeline steps 17 and 18: a typed "squad strength" score, web sentiment and the market's direction moved the calibrated 1X2 by up to 15 points, unmeasured, and on the full run only. `data/upcoming/player_analysis.json` is no longer written or read.

**2026-12-05, one formation rule.** Three rules predicted a club's shape: the engine's (the shape of its last match, which is the model's feature and stays), `scripts/prediction/formation_predictor.py` (most common of five, part from matches.parquet, part inferred from position counts; its output lived in memory on the full run only) and the line-up file's (most used of the last five, the latest on a tie). They disagreed on 8 of 34 sides of one slate. Measured on 7,057 club-matches: last used 63.3%, most used of five 64.0%, of ten 61.4%. `formation_predictor.py` and step 11b are deleted; the pages show the line-up file's shape.

**2026-12-05, the second prediction grader.** `scripts/betting/prediction_tracker.py` (512 lines) is deleted with step 2c of `auto_settle`. It scored the 1X2 pick against `results.json`, which since the ESPN results fetcher holds only the finals of days with a journaled bet (2 of the week's 4 matches on the day it was found), wrote `data/betting/prediction_tracker.json`, which nothing read, and logged "accuracy 0.0%" on two matches at every settlement tick. Its O/U columns (`model_over_2_5`, `over_2_5_hit`) were null: the O/U legs are graded by `component_ledger` and the trainer's market benchmark. The grader is `feedback_analyzer`, on the whole match table. The data file is left on disk (110 rows, March to December 2026); no code reads it. `tests/test_espn_results.py::test_predictions_have_one_grader`.

**2026-12-05, the live bias correction.** `features/prediction_calibration.py` (deleted whole the same night, with the typed 1X2 blend) lost `LiveBiasCorrector` (applied: −5.0pp on every home win, from 126 rows of which 60 were Premier League) and `HomeAdvantageCalibrator` (typed scaling factors, already off). `scripts/betting/fair_odds_tracker.py` (463 lines), its test file, `/api/fair-odds/summary` and the betting page's fetch of it (stored in a variable nothing read) are deleted: the ledger existed to feed the corrector. `data/betting/fair_odds_ledger.json` and `fair_odds_summary.json` are left on disk with no reader.

**2026-12-05, the dashboard's settlement loop.** `web/app.py` lost `_auto_settle_loop`, `start_auto_settle` / `stop_auto_settle`, `_has_unsettled_past_bets`, `/api/settle/scheduler` and the `auto_settle` block of the analytics payload (no page read it): a second unattended settler beside the launchd job. `POST /api/settle` is kept.

**2026-12-05, the manager table.** `config/managers.py` held 475 hand-typed tenures (Serie A and the removed EPL) and was the only source of who managed a club. Against Transfermarkt's dated staff history it named the wrong man on 639 of the 7,970 team-matches from 2016-17 on and nobody on 591, and on no played match did it hold an answer the history lacks. Deleted with `features/manager.get_manager_h2h` (the head-to-head it fed was frozen at each pair's first meeting) and the `manager_h2h_confidence` column (a bucket of the count). One source now: `manager_history_serie_a.parquet`, kept by the transfer-refresh job. A served-row A/B of the step pruning above (old 58-step tree vs the 38-step tree on the same 18 fixtures, same data) was run the same day: 960 columns, 0 differ in value, only the `odds_*` columns move (the sort fix).

**2026-12-06, three trainers nothing runs.** `scripts/models/train_no_odds.py` (a three-model no-odds blend saved under `universal/no_odds/`, which nothing has loaded since the served 1X2 became the gated CatBoost model alone), `scripts/models/optimize_unified.py` (Optuna and grid searches of the typed ensemble weights that no longer exist, and of Kelly / edge thresholds on a backtest) and `scripts/models/comprehensive_markets.py` (the corners / cards / BTTS trainer of the island §1 names; imported only by the optimizer) are deleted, 3,388 lines, with the four tests that imported the optimizer's config. No plist, CLI command or module called any of them.

**2026-12-06, the command line and what it reached.** `cli.py` still offered the pre-rebuild system: `scrape-fixtures` (FBref), `fetch-referees` (worldfootball), `features --season` (which wrote one season over the whole frame) and seven `ml` commands for the three-model blend (`train`, `train-rich`, `optimize`, `evaluate`, `importance`, `backtest`, `ablation`). Deleted with what only they reached: `scraper/referee.py`, `ml/training.py`'s three trainers (`_strip_meta` and `walk_forward_validate` stay), `ml/draw_specialist.py` and its two scripts (they read the half-time score and the closing price as inputs), `scripts/prediction/referee_integration.py` (typed lists of "home-favouring" referees for a referee nobody names before a match), the factor veto in the betting engine, and six guides under `docs/` that described the old system (the README, `AGENTS.md`, `DATA_CATALOG.md` and this file's sibling map are the references).

**Still flagged, not deleted:** `scripts/data/substitution_tracker.py` is called by the dashboard's settle button and writes a ledger nothing reads; `scripts/analysis/*` and `scripts/fantacalcio/*` still try `understat_players.parquet` and step aside when it is missing.
