# Roadmap

## Completed Phases

### Phase 1: Extended Feature Integration
- Expanded from 37 to 139 features
- Integrated advanced player and shot features into ensemble
- xG-Poisson CV accuracy: 50% -> 53.1%

### Phase 2: Market Intelligence
- Sharp/soft bookmaker classification (kept as numbers: the books side by side; the "sharp direction" label was deleted 2026-12-07)
- Cross-market correlation analysis (deleted 2026-12-07: its signals said what the price says)
- Odds movement tracking and steam detection (the two prices are kept; the steam label and the entry timer were deleted 2026-12-07)

### Phase 4: Enhanced Momentum & Weather
- Big win momentum, comeback tracking, late goal trends
- Enhanced weather features (precipitation, wind, temperature) (the typed weather adjustments to goals, home win and cards were deleted 2026-12-07; the page shows the forecast and its labels)
- 8 new interaction features

### Phase 5: Deep Learning
- Neural network classifier added to ensemble
- TensorFlow-based deep predictor
- Ensemble weight: 0.07 (currently 0.00 — absorbed by ML)

### Phase 6: Calibration & Strategy
- Draw detection module (deleted 2026-12-05: it added nothing to the served 1X2)
- Prediction calibration pipeline
- Strategy-based betting system (conservative, balanced, aggressive)

### ML Engineering Overhaul (Feb 16-17 2026)
- No-odds CatBoost model (35 features) replacing odds-dominated ML
- Ensemble weight re-optimization with market cap ≤15% (deleted 2026-12-05 with the typed blend)
- Draw boost recalibration (1.321 → 1.28) (deleted 2026-12-05)
- ECE validation (0.031 — well-calibrated)
- Multi-market backtest: 1X2 Draw +24% ROI, O/U Over +25.2% with lineup xG
- O/U Under DISABLED (-1% to -14% ROI), AH DISABLED (-20% to -42% ROI)

### Situational Edge Exploitation (Feb 20 2026)
- 9 situational adjustments fully activated in betting engine (deleted 2026-12-05)
- Rest advantage/disadvantage, post-international break, derby, manager change tags
- Lineup fetcher verified end-to-end (Sofascore → fd.org → API-Football cascade)

### O/U Multi-Line ML Models (Feb 21 2026)
- CatBoost classifiers for lines 1.5, 2.5, 3.5 (was 2.5 only)
- Optuna-tuned hyperparameters, 65% ML + 35% Poisson blend (both gone: the blend on 2026-12-04, the search on 2026-12-06)
- Features rebuild: 7829 × 970

### Betting System Hardening (Feb 22 2026)
- 1X2 DISABLED (live: 5W/13L -17.6% ROI, 20% CLV beat rate)
- O/U expanded to lines 0.5-4.5 via alternate totals merge
- 3-bookmaker minimum for all O/U bets (prevents phantom edges)
- Duplicate scanner removed, staking mode switched to Kelly 10%
- Journal naming consistency fixes

### Negative Results (documented, don't retry)
- Meta-learner stacking: 53.3% vs 53.8% fixed weights — NOT deployed
- Substitution features: 0/6 survived feature importance pruning (41.4% NaN)
- XGBoost/LightGBM for 1X2: 40-43% accuracy — dead ends
- Post-hoc calibration (Platt, isotonic, temperature): overfits with 380 samples/fold

## Current State

The phases above are the history of the system as it was before the 2026-12 rebuild; the numbers in them were
measured on models and data that no longer exist. For what is true today:

- **Performance**: `python3 scripts/diagnostics/print_model_status.py` (reads the models' own metadata). No number is
  kept in a document.
- **What the system is**: `CLAUDE.md`, section "2026-12 rebuild". Serie A only; the match record is ESPN; the served
  1X2 is the gated no-odds CatBoost alone; O/U Over 1.5 / 2.5 are the only lines the engine bets, on fixed parameters
  (the Optuna search was deleted on 2026-12-06), and they stake paper until their record or the trainer's price
  benchmark earns real money.
- **Staking and markets**: `config/settings.py` (`KELLY_FRACTION`, `MAX_STAKE_PCT`) and the `/betting` page's market
  table, which reads the engine's own rules.
- **Record**: the `/betting` "Market record" card and Telegram `/record` (the journal).

## Planned Improvements

The plan that stood here was written in March 2026 for the old system (specialist models for derbies and promoted
clubs, odds-velocity inputs, four more leagues, "scale the bankroll" on a record of 64 bets). Most of it was measured
since and did not hold, or was decided against: the situational rules were scored on every priced match and deleted
(2026-12-05), the project is Serie A only, and a stake rises only through the promotion gate
(`scripts/betting/market_promotion.py`), never from a plan.

What is open is kept where it is checked: the health report (`scripts/pipeline/health_check.py`), the gates' own files
under `data/models/`, and the "2026-12 rebuild" section of `CLAUDE.md`, whose bullets end with what was not measured.

## Historical Documentation

The dated notes in `docs/` (`2026-04-24_*`, `2026-04-28_*`) are the experiment write-ups of the old system; the git log holds the rest.
