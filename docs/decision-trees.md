# Decision Trees

Read this before modifying code in the pipeline.

## "Should I modify this code?"
```
Is it in scripts/prediction/ensemble_prediction_engine.py?
  → YES: High risk. What is served is scored by the trainers' gates (`print_model_status.py`) and checked row for row by `health_check.check_engine_row_parity`: run both before and after.
  → NO: Is it in features/*.py?
    → YES: Verify shift(1) for leakage. Rebuild features.parquet. Check coverage > 80%.
    → NO: Is it in scripts/betting/betting_unified.py?
      → YES: Verify the per-market edge bands (`BettingConfig.band_of`) and run `python3 -m scripts.betting.betting_unified --dry-run`. A rule on which bets are taken is measured on every priced match first.
      → NO: Standard change. Run pytest after.
```

## Anti-Patterns (NEVER DO THESE)
- **DO NOT** use future data in features — always `shift(1)`
- **DO NOT** ship model changes without backtest confirmation
- **DO NOT** trust edges > 8% — model overconfidence (adverse selection)
- **DO NOT** modify `.env` or `config/api_keys.json` programmatically
- **DO NOT** run `pip install` — use existing virtualenv
- **DO NOT** add Cards/Corners bets — heuristic Poisson, no real odds, zero provable edge
- **DO NOT** inflate DC fallback odds — was Bug B2, must stay at `* 1.00`
- **DO NOT** type a weight into `ENSEMBLE_WEIGHTS`: the served 1X2 is the gate's model alone, and a leg gets a share only from the component ledger's refit (paired z >= 2.5)
