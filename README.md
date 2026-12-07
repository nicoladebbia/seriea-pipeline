# Football Match-Prediction Pipeline

**A leakage-aware, walk-forward ML system for Serie A. It predicts match outcomes (1X2), expected goals and over/under totals from ~900 engineered features with CatBoost models, releases a retrained model only when it clears its own walk-forward gate, and scores the 1X2 and over/under models against the bookmaker's de-vigged price instead of only the base rate. So far none of them has been shown to beat that price, and this README does not claim they do: real stakes wait for a benchmark or a settled record that says otherwise.**

The hard part of this domain is not training a classifier. It is **not lying to yourself**. Serie A outcomes since 2017-18 run roughly 41% home / 26% draw / 33% away, the realistic accuracy ceiling on 1X2 is ~53–55% (Pinnacle's closing line, academic state-space SOTA), and almost every naive pipeline beats that number — by leaking future information, miscalibrating, or quietly feeding the market odds back in as a feature. This project is built end-to-end to make that impossible, and to report numbers that survive contact with reality.

> **Live performance is read from model metadata, never from this file.**
> Markdown goes stale within hours of a retrain; JSON written by the trainer does not.
> ```bash
> python3 scripts/diagnostics/print_model_status.py
> ```
> That command prints two sections straight from the trainers' metadata — see [`MODEL_STATUS.md`](MODEL_STATUS.md) for how to read them. **First the O/U classifiers** (holdout log-loss vs naive, calibration gap, the last promotion decision against the incumbent, the score against the de-vigged price, whether the line stakes real money or paper, realised CLV on settled bets): they price the only enabled betting markets, so they are the headline. **Then the 1X2 model** (walk-forward accuracy and log-loss, its release gate, its score against the 1X2 price, and whether it is served raw or through the class bias): it feeds the dashboard, Telegram and the fantacalcio hub, not a bet. The honest ceiling on 1X2 is ~53–55%; anything claiming >56% is leakage or fiction, and the repo treats it as a bug.

---

## The problem, precisely

Three failure modes destroy a sports-prediction model and none of them show up in a standard train/test split:

1. **Temporal leakage.** Rolling form, Elo, and head-to-head features computed on a randomly shuffled split let the model see the future. Even an honest season split leaks when an input is built from something rewritten after the match, such as a league table that counts same-day results or a match's own attendance.
2. **The draw trap.** Draws are ~26% of outcomes but the hardest class to predict. A log-loss-greedy optimizer learns to *never predict a draw* (it's "safer"), tanking real-world usefulness while looking fine on aggregate loss.
3. **Calibration collapse.** Gradient-boosted trees produce well-*ranked* but over-confident probabilities. If you bet (or just report confidence) off uncalibrated output, you're systematically wrong at the tails. Weighting the classes so that draws get predicted at all pushes the other way: the raw model over-predicts them, and a correction fitted and scored on the same matches would hide it.

Each of these is handled explicitly in code, not hand-waved.

---

## Architecture

```
sources (ESPN public JSON, football-data.co.uk, Open-Meteo, Transfermarkt)
        │   one raw file per match kept on disk; the tables are re-parsed from it
        ▼
scripts/data/build_espn_record   raw JSON ──► canonical Parquet (results, line-ups, stats, shots; own shot-xG model)
        ▼
features/  (FeaturePlugin steps, ABC registry)  ──►  features.parquet  (~900 columns, 8k matches)
        │   form · xG trends · Elo · H2H · referee · weather · squad value · market microstructure
        ▼
ml/
  data.py           DataLoader: category-aware imputation, expanding-window season splits
  feature_selection recency-weighted walk-forward importance (odds and unserved inputs excluded)
  calibration.py    class bias fitted on earlier folds only, served only while it clears its gate
        ▼
scripts/models/     three trainers, each with its own release gate (scripts/pipeline/weekly_retrain.py runs them)
  retrain_no_odds_catboost.py   1X2, CatBoost without odds inputs
  train_xg.py                   home / away expected goals
  train_over_under.py           O/U 1.5 / 2.5 classifiers, scored against the de-vigged price
        ▼
scripts/prediction/ensemble_prediction_engine.py   the served 1X2 is the gated model alone (weights {"ml": 1.0})
        ▼
scripts/betting (engine, promotion gate) · web/ (Flask dashboard) · Telegram   paper until a record clears the bar
        ▼
```

**Data flow is one-directional and idempotent per stage:** each layer writes Parquet keyed by a deterministic `match_id`, so any stage can be recomputed without re-fetching. Coverage: Serie A results from 2005-06, line-ups and match stats from 2010-11, shot coordinates from 2012-13.

---

## Key engineering decisions & tradeoffs

**1. Walk-forward CV by whole season: chosen over k-fold, accepting smaller training folds.**
All three trainers test each season on a fit of the seasons before it (expanding window, the test season never in training): `ml/data.py:TimeSeriesSplitter` for the 1X2 and O/U models, the same rule written out in `scripts/models/train_xg.py`. Whatever is chosen with a test season in view is redone without it: the xG trainer selects inputs on its first fold's training seasons only, and the O/U trainer gives each fold its own input list (`selection_by_fold` in `scripts/models/train_over_under.py`), because one list chosen on every fold flatters the benchmark that decides real stakes. The 1X2 trainer still reuses an input list chosen on the whole frame, so its walk-forward number is flattered by an unmeasured amount; that model places no bet.

**2. Every model has a release gate, and a trainer has one job.**
`evaluate_gate` in `scripts/models/retrain_no_odds_catboost.py` releases a 1X2 candidate only if it is not worse than the model on file on the same matches (with none on file, it must beat the base rate by a paired test), and it has catastrophic floors. `scripts/models/train_xg.py` has its own `evaluate_gate`, and `decide_promotion` in `scripts/models/train_over_under.py` judges the O/U lines against their incumbents. The gate is relative on purpose: a fixed bar once rejected a retrain on seed noise. The 1X2 trainer, the one run as a subprocess, says which happened in its exit code (0 released, 3 held by the gate, anything else a crash), so `scripts/pipeline/weekly_retrain.py` can tell a verdict from a failure. Modes that wrote a served model's file with no gate were deleted.

**3. The number a gate scores is the number that is served.**
The class weights that make the 1X2 model predict draws at all (`ml/tuning.py:_compute_sample_weights`: inverse frequency, a draw correction, time decay) also make it over-predict them, so the served probabilities are corrected. The correction is held to the model's own standard: fitted on earlier folds only, scored on the model's out-of-fold predictions at every retrain, and served only while it beats the raw model (see the class-bias bullet below). Nothing is laid over the number after that: the typed draw adjustments, the "live bias" corrector and the table of factor lifts that earlier versions applied were measured on the walk-forward, none cleared the bar, and all were deleted. The served 1X2 is the gated model alone (`ENSEMBLE_WEIGHTS` in `scripts/prediction/ensemble_prediction_engine.py`).

**4. Odds are excluded from the feature set on purpose.**
`feature_selection.exclude_odds` strips every market-derived column (and any other input a fixture cannot carry when it is served) before the 1X2 and O/U trainers choose their inputs, and `train_xg.py` drops them the same way. Market odds are a near-perfect predictor of the outcome — including them produces a model that *looks* brilliant in backtest and adds **zero independent edge** in production, because at bet time you'd just be predicting the market with the market. The model has to earn its signal from football, not from the bookmaker. Odds re-enter only downstream, as the value-comparison baseline.

**5. The bar is the price, not the base rate.**
`market_benchmark` in `scripts/models/train_over_under.py` (and its 1X2 counterpart in `retrain_no_odds_catboost.py`) scores a model's out-of-fold probabilities against the de-vigged pre-match price, because clearing the base rate is not an edge: a model can do that and still lose to the market. So an O/U line stakes real money only when the trainer's benchmark says it beats the market, or its paper record since go-live clears the promotion bar (`price_evidence` and `PROMOTION_BAR` in `scripts/betting/market_promotion.py`). A price nobody could take, such as a day-old quote or a sample from a free file, never counts toward that record.

---

## Notable implementation details

- **Domain-aware imputation, one meaning for a blank in training and in serving** (`ml/data.py:_smart_impute`, `blank_fill_values`). NaNs are filled by *feature category*, not a global mean: H2H gets uninformative priors (`1/3` win rate, `0` counts), Elo forward-fills then falls back to the 1500 league mean, rolling stats get `0.0` (season start = no history), referee features get the column median, and player, shot and market aggregates get per-season medians. A model never sees a blank in training, so serving must not invent a rule of its own: `blank_fill_values` runs the trainer's own imputer over the frame plus one blank row, and a blank in a served fixture is filled with the number the trainer wrote into one (`impute_by_name` for the xG regressors).

- **Class bias, measured walk-forward** (`ml/calibration.py`). The 1X2 model is served through one constant each on the draw's and the away win's log-probability, fitted on earlier folds only. The trainer re-measures it at every retrain, and the engine serves the raw model when the correction does not clear its gate.

- **One source per fact, kept raw.** The match record is ESPN's public JSON, archived one file per match (`scraper/espn_archive.py`) and parsed into the tables everything reads (`scripts/data/build_espn_record.py`). A source that refuses this machine is not scheduled: a job's exit code is decided only by steps that can succeed. Every row carries its `source`, a missing value is blank rather than 0, and a served fixture row is diffed against the row the model is later trained on (`health_check.check_served_vs_trained`).

- **Plugin feature pipeline.** `features/build.py` orchestrates the feature-engineering steps as `FeaturePlugin` (ABC) subclasses over a shared `FeatureState`. Upcoming fixtures go through the same pipeline as played matches, so the row a model is served is the row it was trained on. Two more standing checks guard that: `check_served_replay` rebuilds a played matchday as fixtures and diffs every model input against the training rows, and `check_engine_row_parity` checks what the engine does to the row on the way to the models. Column provenance is in `DATA_CATALOG.md`.

---

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.12+, 3.13 in use (`mypy` strict on a named set of modules, `ruff` with bandit/bugbear rules) |
| Data | pandas, pyarrow (Parquet), numpy, scipy |
| ML | CatBoost (every served model), scikit-learn; XGBoost for the input-importance fits that choose the 1X2 and O/U inputs; lightgbm and optuna back the second-league ensemble and its tuning |
| Gates / correction | walk-forward scoring with paired z tests, class-bias fit with `scipy.optimize` (BFGS) |
| Sources | requests, curl_cffi; ESPN public JSON, football-data.co.uk CSV, Open-Meteo, Transfermarkt |
| Serving | Flask dashboard; Click CLI |
| Tests | pytest — 3,400+ tests across ~150 files; a test may not write the repo's `data/` or `logs/` |

---

## Running it

```bash
brew install libomp              # OpenMP runtime the xgboost / lightgbm wheels load
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev,ai]"   # core + dashboard + pytest, ruff, mypy; "ai" = the chat's SDK
cp .env.example .env             # only the keys for features you use; with no Odds API key,
                                 # prices come from football-data.co.uk's free file and every bet is paper

# Daily ingest of the match record (ESPN), then the feature frame (`seriea` is entry point cli:main)
python -m scripts.data.build_espn_record --refresh
seriea features

# Matchweek retrain: the three trainers, each through its own gate
seriea ml retrain --check        # is one due?
seriea ml retrain                # also: seriea ml rollback, seriea ml retrain-history

# Scheduled run (odds, predictions, goal rows, betting engine, settlement)
python3 scripts/pipeline/run_full_pipeline.py
python3 scripts/pipeline/run_full_pipeline.py --quick   # cached data, no API calls

# Honest model status (reads JSON metadata, not docs)
python3 scripts/diagnostics/print_model_status.py

# Web dashboard, and the 15 launchd jobs that run everything on a schedule
python3 web/app.py               # http://localhost:5001
python scripts/utils/install_launchd.py   # --dry-run previews, --status reports

# Quality gates
python3 -m pytest tests/
ruff check . && mypy .
```

---

## Status

Active personal project, Serie A only, run live on a schedule (15 launchd jobs, among them the Flask dashboard and a Telegram bot). **Honest about its ceiling, and about the price.** A model's bar here is the de-vigged pre-match market, not the base rate: the 1X2 and O/U trainers score every out-of-fold probability against the price of the day and the status print says the result in words. Markets bet real stakes only after their settled record clears a fixed promotion bar (≥ 50 settled, ROI > 0, z ≥ 2.5), and an O/U line can also earn them when the trainer's benchmark says the model beats the price; until then every pick is paper, and so is every pick on a price nobody could take (with no Odds API key the slate is priced from a free file). The O/U Over 1.5 / 2.5 classifiers are the only models wired to the betting engine; the 1X2 model feeds the dashboard and places no bet. Corners/cards and other markets that showed no skill over the base rate were **removed from every consumer** rather than left in to inflate the feature list. Read the current verdicts with `python3 scripts/diagnostics/print_model_status.py`.

Two further references:
- [`ARCHITECTURE_MAP.md`](ARCHITECTURE_MAP.md) — per-file map (purpose, imports, liveness, quality grade) for the whole codebase.
- [`DATA_CATALOG.md`](DATA_CATALOG.md) — per-file / per-column data reference; its per-file audit is generated from the files on disk.

Built and maintained by [Nicola Debbia](https://github.com/nicoladebbia).
