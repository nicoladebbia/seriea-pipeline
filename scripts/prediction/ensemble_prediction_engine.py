#!/usr/bin/env python3
"""The prediction engine: one row per upcoming fixture.

The served 1X2 is the no-odds CatBoost the release gate scores, through the
class bias its walk-forward measured (see ENSEMBLE_WEIGHTS below for what stood
here before and how it scored). Beside it, on the same row and graded ex ante
by scripts.prediction.component_ledger:

- the xG models (expected goals per side, and their Poisson 1X2);
- the line-up xG leg (the eleven expected to start, or the confirmed sheet);
- the bookmakers' de-vigged price, when one is on file;
- the O/U models' P(over) per line, which is what the betting layer prices.

Never quote an accuracy from here: scripts/diagnostics/print_model_status.py.
"""

import json
import logging
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class _NumpySafeEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj):
        if isinstance(obj, (np.bool_, np.generic)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import DATA_DIR, MODELS_DIR, atomic_write_json
from ml.calibration import apply_goal_shift
from ml.poisson import poisson_win_prob
from scripts.utils.match_timing import fixture_display_fields, now_local, now_utc

# Import formation analysis
try:
    from features.formation_analysis import FormationDatabase

    FORMATION_AVAILABLE = True
except ImportError:
    FORMATION_AVAILABLE = False

# Market intelligence (display block of the prediction row)
try:
    from features.market_intelligence import MarketIntelligence

    MARKET_INTELLIGENCE_AVAILABLE = True
except ImportError:
    MARKET_INTELLIGENCE_AVAILABLE = False

# Fixture-source primitives. Imported from match_timing (not re-exported via
# predict_unified) so this stays available even if the try/except import block
# below falls through to its fallback branch.
from scripts.utils.match_timing import _is_future, _load_sofascore_fixtures

# Import existing components
from scripts.prediction.current_form_calculator import calculate_all_forms
from scripts.prediction.predict_unified import identify_all_factors, load_upcoming_matches
from scripts.prediction.weather_integration import fetch_all_match_weather

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# =============================================================================
# WHAT THE SERVED 1X2 IS
# =============================================================================

# The served 1X2 is the model the release gate scores (the no-odds CatBoost,
# through the class bias its walk-forward measured), alone. Until 2026-12-05 it
# was a blend on typed weights: 60.5% that model, 20.5% the bookmakers' price,
# 12.4% the xG models' Poisson, 3.5% a table of typed "factor lifts" (big
# stadium +15, home favourite +12, a stacking bonus ...) and 3.2% line-up xG;
# and with no price on file a second typed table, in which the factor lifts
# carried 35-40% and the gate's model 20%. Scored on the 1X2 model's own 1,274
# walk-forward matches (log-loss):
#   model alone 0.9797 | xG leg 0.9822 | factor leg 1.0235 (z +4.9 against the
#   model: it said home 35% where home won 24%) | the no-price blend 0.9832
#   (z +0.7: no better than the model it diluted to a fifth);
#   with a price: blend 0.9666, model 0.9765, the price itself 0.9569. The
#   blend beat the model by the price inside it (z -5.0) and still lost to the
#   price (z +2.7): neither the model's view nor the best forecast.
# So: the model's number is the model's, and the price is shown beside it
# (``market_implied``), never mixed into it. The price is the bar here as it is
# for the O/U lines.
#
# Every leg is still computed, written to ``component_predictions`` and graded
# ex ante by scripts.prediction.component_ledger. A leg other than the model
# gets a share only from that ledger's refit (paired z >= REFIT_Z on a
# time-ordered holdout, data/models/ensemble_weights.json). The price is not a
# candidate. The xG leg at the old 17% of the model's share measured -0.0029
# (z -2.6) on the walk-forward; a share fitted on earlier folds only measured
# z -1.1, so it starts at nothing and has to earn it there.
MIX_LEGS = ("ml", "xg", "player_xg")
ENSEMBLE_WEIGHTS = {"ml": 1.0, "xg": 0.0, "player_xg": 0.0}

# With no 1X2 model on file the xG models' Poisson stands in (0.9822 against
# the model's 0.9797 on the same matches, z +0.4) and the row says so
# (``one_x_two_source``). With neither there is no 1X2 for the match: nothing
# typed is served under the model's name.
STAND_IN_LEG = "xg"


def pick_of(probs: Dict[str, float]) -> tuple[str, float]:
    """The pick and its confidence: the most probable outcome and ITS probability.

    A tie goes home before away before draw. The confidence is read off the
    picked outcome, never taken as the largest of the three: with a rule that
    picked anything but the leader the two differ (an archived Bologna v
    Udinese said DRAW at 0.4016, the home win's number). There is no such rule;
    a "draw candidate" override that flipped the pick within 3 points of the
    leader was deleted on 2026-09-07 (5 flips in four seasons, 2 right, where
    the leader was also right on 2). Do not add a pick-level rule without a
    pick-level measurement.
    """
    prob_H, prob_D, prob_A = probs["prob_H"], probs["prob_D"], probs["prob_A"]
    if prob_H >= prob_D and prob_H >= prob_A:
        predicted = "HOME"
    elif prob_A >= prob_D:
        predicted = "AWAY"
    else:
        predicted = "DRAW"
    return predicted, {"HOME": prob_H, "DRAW": prob_D, "AWAY": prob_A}[predicted]


def confidence_level(pick_probability: float) -> str:
    """The pick's probability as a class, for sorting and for the page."""
    if pick_probability >= 0.58:
        return "VERY HIGH"
    if pick_probability >= 0.48:
        return "HIGH"
    if pick_probability >= 0.40:
        return "MEDIUM-HIGH"
    if pick_probability >= 0.33:
        return "MEDIUM"
    return "LOW"


def _has_nan(probs: Dict) -> bool:
    """A leg's 1X2 with a blank in it (a model that could not score the row)."""
    return any(probs.get(k) is None or np.isnan(probs[k]) for k in ("prob_H", "prob_D", "prob_A"))


def trained_blank_fills(feature_names, impute=None) -> Dict[str, float]:
    """What each of a model's inputs is served as when the row holds it blank.

    ``ml.data.blank_fill_values`` on the training frame: the number the model's
    own trainer wrote into a blank. Empty when the frame cannot be read (the
    caller then keeps blanks blank and says so in the log).
    """
    try:
        import pyarrow.parquet as pq

        from ml.data import blank_fill_values

        path = DATA_DIR / "features" / "features.parquet"
        if not path.exists():
            return {}
        present = set(pq.read_schema(path).names)
        cols = [c for c in dict.fromkeys(feature_names) if c in present]
        frame = pd.read_parquet(path, columns=cols + (["season"] if "season" in present else []))
        return blank_fill_values(frame, cols, impute=impute)
    except Exception as e:  # noqa: BLE001 - a model without fills still predicts; it must say so
        log.warning("Could not read the trained blank fills: %s", e)
        return {}


def fill_blanks_as_trained(features: pd.DataFrame, feature_names, fills: Dict[str, float]) -> pd.DataFrame:
    """The model's inputs in training order, each blank filled the way its trainer filled one.

    A blank is an input the row lacks or holds as NaN: the two are the same
    thing to a model. An input with no fill stays NaN (the trainer left it
    blank too: a price) and CatBoost reads it natively.
    """
    X = features.reindex(columns=list(feature_names)).apply(pd.to_numeric, errors="coerce").astype("float64")
    return X.fillna(value={c: v for c, v in fills.items() if c in X.columns})


# =============================================================================
# XG MODEL - Poisson-based predictions
# =============================================================================


class XGPredictor:
    """Predicts win probabilities using xG regression + Poisson distribution."""

    def __init__(self):
        self.home_model = None
        self.away_model = None
        self.feature_names = []
        self.loaded = False
        self._goal_shift: tuple[float, float] = (0.0, 0.0)

    def load_models(self) -> bool:
        """Load the two regressors ``train_xg`` released, and the goal shift its
        walk-forward measured (applied only while it ships: ml.calibration)."""
        home_path = MODELS_DIR / "universal" / "xg_home.cbm"
        away_path = MODELS_DIR / "universal" / "xg_away.cbm"
        if not (home_path.exists() and away_path.exists()):
            log.warning("No xG regressors on file (%s): train them with scripts.models.train_xg", home_path.name)
            return False
        try:
            from catboost import CatBoostRegressor

            self.home_model = CatBoostRegressor()
            self.home_model.load_model(str(home_path))
            self.away_model = CatBoostRegressor()
            self.away_model.load_model(str(away_path))
            # The model is the source of truth for its own inputs.
            self.feature_names = list(self.home_model.feature_names_)
        except Exception as e:  # noqa: BLE001 - whatever stops the load, the regressors are not served
            log.error("The xG regressors on file could not be loaded (%s: %s)", type(e).__name__, e, exc_info=True)
            return False

        from ml.calibration import served_goal_shift

        meta: dict = {}
        meta_path = MODELS_DIR / "universal" / "xg_metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except (OSError, ValueError) as meta_e:
                log.warning("xG metadata unreadable (%s): the regressors are served as they are", meta_e)
        self._goal_shift = served_goal_shift(meta if isinstance(meta, dict) else None)
        self.loaded = True
        log.info(
            "Loaded the xG regressors (%d features, %s)",
            len(self.feature_names),
            f"goal shift {self._goal_shift}" if any(self._goal_shift) else "served as they are",
        )
        return True

    def predict(self, features: pd.DataFrame) -> Dict[str, float]:
        """Predict win probabilities from features using Poisson distribution."""
        if not self.loaded:
            if not self.load_models():
                return None

        try:
            # Ensure we have the right features
            X = self._prepare_features(features)

            # Predict xG
            home_xg = float(self.home_model.predict(X)[0])
            away_xg = float(self.away_model.predict(X)[0])

            # Clipped to a football range, less the shift the trainer's
            # walk-forward measured (nothing unless it ships). Two typed
            # constants stood here (0.09 home, 0.04 away, fitted in 2025 on
            # regressors that read the odds) and a typed table then inflated
            # the draw by up to 1.55: on the present regressors' 1,654
            # out-of-fold matches the table is level with the plain Poisson
            # (z +0.1) and says draw 30.6% where 26.8% were drawn.
            home_xg = float(apply_goal_shift(home_xg, self._goal_shift[0]))
            away_xg = float(apply_goal_shift(away_xg, self._goal_shift[1]))

            probs = poisson_win_prob(home_xg, away_xg)

            return {
                "home_xg": home_xg,
                "away_xg": away_xg,
                "prob_H": probs["H"],
                "prob_D": probs["D"],
                "prob_A": probs["A"],
            }

        except Exception as e:
            log.error(f"xG prediction failed: {e}")
            return None

    def _prepare_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """The regressors' inputs in training order, blanks filled as ``train_xg`` filled them.

        Until 2026-12-04 an input the row lacked took a "sensible default"
        (form points 5.0, stadium capacity 30,000, rest days 7, league position
        10) where the trainer had written 0.0 into the same blank: Frosinone,
        with no stadium on file, was trained at capacity 0 and served at 30,000.
        """
        if not hasattr(self, "_blank_fills"):
            from ml.data import impute_by_name

            self._blank_fills = trained_blank_fills(self.feature_names, impute=impute_by_name)
        X = fill_blanks_as_trained(features, self.feature_names, self._blank_fills)
        return X.fillna(0)  # the trainer's own last step


# =============================================================================
# ML CLASSIFIER
# =============================================================================


class MLClassifier:
    """The 1X2 model: for Serie A the no-odds CatBoost the release gate scores,
    or nothing (the engine then serves its stand-in and says so on the row)."""

    def __init__(self, league: str = "serie_a"):
        self.model = None
        self.ensemble = None
        self.use_ensemble = False
        self.feature_names = None
        self.loaded = False
        self.league = league
        # What the trainer measured the model is best served through: a constant
        # per class on the log-probability, or None = the raw model (ml.calibration).
        self._class_bias: list[float] | None = None
        # Last prepared feature vector + its drift report, for explain_last()
        # and the serving-skew tripwire (P1: skewed features served for months
        # with no instrument to notice).
        self._last_X = None
        self.last_drift = None

    def _league_model_dir(self) -> Path:
        """Return the model directory for the configured league."""
        if self.league == "serie_a":
            return MODELS_DIR
        return MODELS_DIR / self.league

    def load_model(self) -> bool:
        """Load the 1X2 model.

        Serie A: the no-odds CatBoost the release gate scored
        (retrain_no_odds_catboost), with the class bias its walk-forward
        measured, or nothing. Two older models used to be tried after it (a
        three-model blend, then ``catboost_upcoming.cbm``, which was trained
        with the odds): no gate had scored either, and whichever loaded was
        served under the gated model's name. A model file that is there and
        cannot be read is an ERROR: the run serves the stand-in for every
        fixture until it is fixed.

        Another league: its own directory (``_load_league_model``).
        """
        if self.league != "serie_a":
            return self._load_league_model()

        no_odds_path = MODELS_DIR / "universal" / "catboost_no_odds.cbm"
        no_odds_meta = MODELS_DIR / "universal" / "catboost_no_odds_metadata.json"
        if not no_odds_path.exists():
            log.warning("No 1X2 model on file (%s): train one with retrain_no_odds_catboost", no_odds_path.name)
            return False
        try:
            from catboost import CatBoostClassifier

            model = CatBoostClassifier()
            model.load_model(str(no_odds_path))
            feature_names = list(model.feature_names_)
        except Exception as e:  # noqa: BLE001 - whatever stops the load, the model is not served
            log.error("The 1X2 model on file could not be loaded (%s: %s): no fixture is served by it", type(e).__name__, e)
            return False
        meta: dict = {}
        if no_odds_meta.exists():
            try:
                with open(no_odds_meta) as f:
                    meta = json.load(f)
            except (OSError, ValueError) as meta_e:
                log.warning(
                    "1X2 model metadata unreadable (%s): the model is served raw, with no class-bias correction",
                    meta_e,
                )
        if not isinstance(meta, dict):
            meta = {}
        from ml.calibration import served_class_bias

        self.model = model
        self.feature_names = feature_names or meta.get("feature_names", [])
        self._class_bias = served_class_bias(meta)
        self.loaded = True
        log.info(
            "Loaded the 1X2 model (%d features, %s)",
            len(self.feature_names),
            f"class bias {self._class_bias}" if self._class_bias else "served raw",
        )
        return True

    def _load_league_model(self) -> bool:
        """Load models from a league-specific directory (non-Serie A).

        Priority: multi-model ensemble > single CatBoost (catboost_latest.cbm)
        """
        model_dir = self._league_model_dir()
        if not model_dir.exists():
            log.warning("Model directory not found for %s: %s", self.league, model_dir)
            return False

        # Priority 1: Multi-model ensemble
        try:
            from ml.ensemble import WeightedAverageEnsemble

            ens = WeightedAverageEnsemble.load(self.league)
            ens.blend_calibrator = None
            self.ensemble = ens
            self.use_ensemble = True
            self.feature_names = ens.feature_names
            self.loaded = True
            log.info("Loaded %s multi-model ensemble (%d features)", self.league, len(self.feature_names))
            return True
        except Exception as e:
            log.info("%s ensemble not available (%s), trying CatBoost", self.league, e)

        # Priority 2: CatBoost (catboost_latest.cbm or any .cbm in the dir)
        try:
            from catboost import CatBoostClassifier

            latest_path = model_dir / "catboost_latest.cbm"
            meta_path = model_dir / "catboost_metadata.json"

            if not latest_path.exists():
                # Find any .cbm file
                cbm_files = sorted(model_dir.glob("catboost_*.cbm"), reverse=True)
                if not cbm_files:
                    log.warning("No CatBoost model found in %s", model_dir)
                    return False
                latest_path = cbm_files[0]
                meta_path = latest_path.with_name(latest_path.name.replace(".cbm", "_metadata.json"))

            self.model = CatBoostClassifier()
            self.model.load_model(str(latest_path))
            self.feature_names = list(self.model.feature_names_)

            if not self.feature_names and meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
                    self.feature_names = meta.get("feature_names", [])

            self.loaded = True
            log.info("Loaded %s CatBoost from %s (%d features)", self.league, latest_path.name, len(self.feature_names))
            return True

        except Exception as e:
            log.error("Failed to load %s ML classifier: %s", self.league, e)
            return False

    def predict(self, features: pd.DataFrame) -> Dict[str, float]:
        """Predict win probabilities."""
        if not self.loaded:
            if not self.load_model():
                return None

        try:
            X = self._prepare_features(features)
            self._last_X = X
            try:
                self.last_drift = self._check_drift(X)
            except Exception as drift_e:
                log.debug("Drift check failed: %s", drift_e)
                self.last_drift = None

            if self.use_ensemble:
                # Ensemble blends all 3 models (calibrator already disabled)
                proba = self.ensemble.predict_proba(X)[0]
            else:
                proba = self.model.predict_proba(X)[0]

            # The trainer weights the classes to find draws, so the raw model
            # over-states them. The correction is the one its walk-forward
            # measured and shipped (metadata "calibration"); with none, raw.
            if self._class_bias is not None:
                from ml.calibration import apply_class_bias

                proba = apply_class_bias(proba, self._class_bias)

            return {
                "prob_H": float(proba[0]),
                "prob_D": float(proba[1]),
                "prob_A": float(proba[2]),
            }

        except Exception as e:
            log.error(f"ML prediction failed: {e}")
            return None

    def _prepare_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML model."""
        features = features.copy()

        # Inject _has_* metadata indicators (must match ml/data.py training behavior).
        # During training, these are set to 1 if ANY column in the group has data.
        # Without this, the model sees 0.0 at prediction time and thinks "no data".
        gk_cols = [c for c in features.columns if "_gk_" in c or "psxg" in c.lower()]
        shot_cols = [
            c for c in features.columns if ("_shot_" in c and "quality" not in c.lower()) or "_avg_xg_per_shot" in c
        ]
        odds_cols = [
            c
            for c in features.columns
            if any(
                c.startswith(p) or c.endswith(p.rstrip("_"))
                for p in ["B365", "BW", "IW", "PS", "WH", "VC", "odds_", "implied_prob_", "overround"]
            )
        ]

        features["_has_gk_data"] = int(bool(gk_cols) and not features[gk_cols].isna().all(axis=1).all())
        features["_has_shot_data"] = int(bool(shot_cols) and not features[shot_cols].isna().all(axis=1).all())
        features["_has_odds"] = int(bool(odds_cols) and not features[odds_cols].isna().all(axis=1).all())

        # A blank (an input the row lacks, or holds as NaN) is served as the
        # number the trainer wrote into one. Until 2026-12-04 it was the
        # frame's median, whatever the trainer had done: a rolling stat with no
        # history was 0.0 in training and the league median here.
        if not hasattr(self, "_blank_fills"):
            self._blank_fills = trained_blank_fills(self.feature_names)
        blank = [f for f in self.feature_names if f not in features.columns or features[f].isna().any()]
        if blank:
            log.info(
                "ML classifier: %d/%d inputs blank on the row, filled as trained: %s",
                len(blank),
                len(self.feature_names),
                blank[:10] if len(blank) <= 10 else f"{blank[:5]}... ({len(blank)} total)",
            )
        X = fill_blanks_as_trained(features, self.feature_names, self._blank_fills)
        # an input the frame does not hold either (an engine-made flag): nothing was trained on its blank
        return X.fillna(0.0)

    def _get_train_quantiles(self) -> dict:
        """Per-feature [q0.005, q0.995] training bands, persisted next to the
        model and rebuilt when features.parquet moves (source_mtime, not the
        cache's own mtime — the data/parsed lesson)."""
        if hasattr(self, "_train_quantiles_cache"):
            return self._train_quantiles_cache
        self._train_quantiles_cache = {}
        try:
            features_path = Path(__file__).parent.parent.parent / "data" / "features" / "features.parquet"
            qpath = MODELS_DIR / "universal" / "feature_quantiles.json"
            if not features_path.exists() or not self.feature_names:
                return self._train_quantiles_cache
            src_mtime = features_path.stat().st_mtime
            if qpath.exists():
                try:
                    data = json.loads(qpath.read_text())
                    if data.get("source_mtime") == src_mtime and set(self.feature_names) <= set(
                        data.get("quantiles", {})
                    ):
                        self._train_quantiles_cache = data["quantiles"]
                        return self._train_quantiles_cache
                except (OSError, ValueError):
                    pass
            import pandas as _pd
            import pyarrow.parquet as _pq

            schema = _pq.read_schema(features_path)
            available = set(schema.names)
            cols = [c for c in self.feature_names if c in available]
            read_cols = cols + (["season"] if "season" in available else [])
            df = _pd.read_parquet(features_path, columns=list(set(read_cols)))
            if "season" in df.columns:
                seasons = sorted(df["season"].dropna().unique())
                if len(seasons) > 1:
                    df = df[df["season"] != seasons[-1]]
            quantiles = {}
            for col in cols:
                s = _pd.to_numeric(df[col], errors="coerce").dropna()
                if len(s) >= 100:
                    quantiles[col] = [float(s.quantile(0.005)), float(s.quantile(0.995))]
            atomic_write_json(
                qpath,
                {
                    "source_mtime": src_mtime,
                    "built_at": datetime.now(timezone.utc).isoformat(),
                    "n_features": len(quantiles),
                    "quantiles": quantiles,
                },
                indent=None,
            )
            self._train_quantiles_cache = quantiles
            log.info("ML classifier: built %d training quantile bands", len(quantiles))
        except Exception as e:
            log.warning("Failed to build training quantiles: %s", e)
        return self._train_quantiles_cache

    def _check_drift(self, X: pd.DataFrame) -> Optional[Dict]:
        """Count serving features outside their training [q0.005, q0.995] band."""
        q = self._get_train_quantiles()
        if not q or X is None or len(X) == 0:
            return None
        row = X.iloc[0]
        out = []
        checked = 0
        for col in X.columns:
            band = q.get(col)
            if not band:
                continue
            checked += 1
            lo, hi = band
            eps = 1e-9 + 0.001 * max(abs(lo), abs(hi))
            v = float(row[col])
            if v < lo - eps or v > hi + eps:
                out.append(col)
        return {"n_out": len(out), "n_checked": checked, "out": out[:8]}

    def explain_last(self) -> Optional[Dict]:
        """Top-5 SHAP drivers of the last prediction (single-CatBoost only).

        Uses CatBoost's native ShapValues on the exact served vector; explains
        the RAW model's argmax class (before the class-bias correction, which
        adds one constant per class to every match alike: what moves THIS match
        is the same either way, even when the served pick differs)."""
        if self.use_ensemble or self.model is None or self._last_X is None:
            return None
        try:
            from catboost import Pool

            arr = np.asarray(self.model.get_feature_importance(type="ShapValues", data=Pool(self._last_X)))
            if arr.ndim == 3:
                cls = int(np.argmax(self.model.predict_proba(self._last_X)[0]))
                row = arr[0, cls, :-1]
                cls_label = ["H", "D", "A"][cls]
            else:
                row, cls_label = arr[0, :-1], None
            names = list(self._last_X.columns)
            top = np.argsort(-np.abs(row))[:5]
            return {
                "class": cls_label,
                "drivers": [
                    {
                        "feature": names[i],
                        "value": round(float(self._last_X.iloc[0, i]), 4),
                        "shap": round(float(row[i]), 4),
                    }
                    for i in top
                    if abs(row[i]) > 1e-9
                ],
            }
        except Exception as e:
            log.debug("SHAP explain failed: %s", e)
            return None


# =============================================================================
# PLAYER XG PREDICTOR - Lineup-based predictions
# =============================================================================


class PlayerXGPredictor:
    """Predicts match outcomes using player-level xG data."""

    def __init__(self):
        self.player_db = None
        self.lineup_predictor = None
        self.loaded = False

    def load(self) -> bool:
        """Load player xG database from SofaScore (primary) or FBref (fallback).

        Previously loaded BOTH sources, double-counting every match and inflating
        player stats (e.g. Dennis Man: 1678 matches instead of ~47).
        Now uses SofaScore as primary source (better xG/xA data for recent seasons)
        and only falls back to FBref if SofaScore is unavailable.
        """
        try:
            from features.player_xg_model import LineupXGPredictor, PlayerXGDatabase

            self.player_db = PlayerXGDatabase()

            # Use SofaScore as primary source (better xG coverage, recent seasons)
            if not self.player_db.build_from_sofascore():
                # Fallback: try FBref match data
                if not self.player_db.load():
                    self.player_db.build_from_match_data()

            self.player_db.save()

            self.lineup_predictor = LineupXGPredictor(self.player_db)
            self.loaded = True
            log.info(f"Loaded player xG database with {len(self.player_db.profiles)} players")
            return True

        except Exception as e:
            log.warning(f"Failed to load player xG predictor: {e}")
            return False

    def predict(self, home_team: str, away_team: str, confirmed_lineups: Dict = None) -> Optional[Dict[str, float]]:
        """Predict match probabilities using player-level xG.

        Args:
            home_team: Home team name
            away_team: Away team name
            confirmed_lineups: Optional dict from confirmed_lineups.json with
                               match_key -> {home_lineup: [...], away_lineup: [...]}
        """
        if not self.loaded:
            if not self.load():
                return None

        try:
            # Check for confirmed lineups
            home_lineup = None
            away_lineup = None
            lineup_source = "predicted"

            if confirmed_lineups:
                match_key = f"{home_team} vs {away_team}"
                match_data = confirmed_lineups.get(match_key)
                if match_data and match_data.get("home_lineup") and match_data.get("away_lineup"):
                    home_lineup = match_data["home_lineup"]
                    away_lineup = match_data["away_lineup"]
                    lineup_source = "confirmed"
                    log.info(f"Using CONFIRMED lineups for {match_key}")

            # Get lineup-based predictions (with opponent strength adjustment)
            home_pred = self.lineup_predictor.predict_team_xg(
                home_team, lineup=home_lineup, use_form=True, opponent=away_team, is_home=True
            )
            away_pred = self.lineup_predictor.predict_team_xg(
                away_team, lineup=away_lineup, use_form=True, opponent=home_team, is_home=False
            )

            home_xg = home_pred["predicted_xg"]
            away_xg = away_pred["predicted_xg"]

            # The plain Poisson of the two numbers (clipped to 0.3-4.0), as
            # for the regressors' leg: no typed draw table.
            probs = poisson_win_prob(home_xg, away_xg)

            return {
                "prob_H": probs["H"],
                "prob_D": probs["D"],
                "prob_A": probs["A"],
                "home_lineup_xg": home_xg,
                "away_lineup_xg": away_xg,
                "home_confidence": home_pred["confidence"],
                "away_confidence": away_pred["confidence"],
                "lineup_source": lineup_source,
            }

        except Exception as e:
            log.error(f"Player xG prediction failed: {e}")
            return None


# =============================================================================
# THE FIXTURE ROWS: the one row a model is fed
# =============================================================================


class FixtureRows:
    """The rows the feature pipeline built for the fixtures still to play.

    A fixture is scored on the row ``features.build.build_upcoming_feature_rows``
    made for it: the training pipeline run on the unplayed match, which is the
    row its models are trained on once it is played (health_check holds the two
    together: check_served_vs_trained, check_engine_row_parity). There is no
    other row.

    Until 2026-12-06 a second feature builder stood here, 1,150 lines. A
    fixture the pipeline had no row for was put together from each club's last
    played match (its PRE-match state, one match stale: 8 of 126 model inputs
    exact when it was measured on 2026-08-31) and tables of "sensible
    defaults", and was served under the model's name with a warning. A fixture
    that did have its row was passed through the same code, and then through a
    400-line step that added the day's odds as columns and recomputed the
    interaction columns over the pipeline's own. Measured on the twelve
    fixtures on file that day: all of it together moved no input of any served
    model (none reads a price), and the predictions without it are identical
    to the last digit. So a fixture with no row has no prediction, the
    predictions file names it (``no_row``) and health_check.check_served_1x2
    says so.
    """

    # identity, target and bookkeeping columns of a feature row: never inputs
    _NOT_INPUTS = frozenset(
        {
            "match_id",
            "home_team",
            "away_team",
            "match_date",
            "season",
            "league",
            "league_name",
            "home_score",
            "away_score",
            "result",
            "built_at",
            "built_by",
            "sofascore_id",
            "fbref_id",
            "understat_id",
            "referee",
            "venue",
        }
    )

    def __init__(self, league: str = "serie_a"):
        self.league = league
        self._rows: Dict[tuple, pd.Series] = {}

    @property
    def path(self) -> Path:
        from features.build import upcoming_features_path

        return upcoming_features_path(self.league or "serie_a")

    def load(self) -> bool:
        """Read the rows on file. False when there is no file or it cannot be read."""
        self._rows = {}
        path = self.path
        if not path.exists():
            return False
        try:
            rows = pd.read_parquet(path)
        except (OSError, ValueError) as e:  # a damaged parquet is an ArrowInvalid, which is a ValueError
            log.error("The fixture rows could not be read (%s): %s: %s", path.name, type(e).__name__, e)
            return False
        for _, r in rows.iterrows():
            key = self._key(r["home_team"], r["away_team"], r["match_date"])
            if key is not None:
                self._rows[key] = r
        log.info(
            "Loaded %d fixture rows (%s, built %s)",
            len(self._rows),
            path.name,
            pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M"),
        )
        return True

    @staticmethod
    def _key(home_team, away_team, match_date) -> Optional[tuple]:
        """(home, away, day): the build's own key, so "the rows hold this
        fixture" means one thing here and in the rule that rebuilds them."""
        from features.build import fixture_row_key

        return fixture_row_key(home_team, away_team, match_date)

    def holds(self, home_team: str, away_team: str, match_date) -> bool:
        """Is there a row for this fixture?"""
        return self._key(home_team, away_team, match_date) in self._rows

    def row_for(self, home_team: str, away_team: str, match_date) -> Optional[pd.DataFrame]:
        """The fixture's row as a one-row frame of its numbers, or None.

        A column the pipeline holds BLANK for this match ("not known": no
        earlier meeting, a club with no stadium on file, a manager not yet
        identified) is left out, and each predictor's ``_prepare_features``
        writes into it what its own trainer wrote into a blank
        (``fill_blanks_as_trained``).
        """
        row = self._rows.get(self._key(home_team, away_team, match_date))
        if row is None:
            return None
        numbers: Dict[str, float] = {}
        for name, value in row.items():
            if name in self._NOT_INPUTS:
                continue
            if isinstance(value, (bool, np.bool_)):
                value = float(value)
            if not isinstance(value, (int, float, np.integer, np.floating)) or pd.isna(value):
                continue
            numbers[name] = float(value)
        return pd.DataFrame([numbers])


# =============================================================================
# OVER/UNDER ML PREDICTOR
# =============================================================================


class OverUnderPredictor:
    """Loads and runs dedicated O/U CatBoost binary classifiers.

    Produces P(over line) for each goal line (2.5 by default).
    Trained by scripts/models/train_over_under.py.
    """

    def __init__(self):
        self.models: Dict[float, Any] = {}  # line -> CatBoostClassifier
        self.feature_names: Dict[float, list] = {}  # line -> feature list
        self._blank_fills: Dict[float, Dict[str, float]] = {}  # line -> what a blank input is served as
        self.loaded = False

    def load_models(self) -> bool:
        """Load O/U models from data/models/universal/over_under/."""
        try:
            from catboost import CatBoostClassifier

            ou_dir = MODELS_DIR / "universal" / "over_under"
            if not ou_dir.exists():
                log.info("O/U model directory not found: %s", ou_dir)
                return False

            for meta_path in sorted(ou_dir.glob("ou_*_catboost_metadata.json")):
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    line = float(meta["line"])
                    line_str = str(line).replace(".", "_")
                    model_path = ou_dir / f"ou_{line_str}_catboost_latest.cbm"
                    if not model_path.exists():
                        log.warning("O/U model file missing: %s", model_path)
                        continue

                    model = CatBoostClassifier()
                    model.load_model(str(model_path))
                    self.models[line] = model
                    self.feature_names[line] = meta.get("feature_names", [])
                    log.info(
                        "Loaded O/U %.1f model (%d features, CV ll=%.4f)",
                        line,
                        len(self.feature_names[line]),
                        meta.get("cv_metrics", {}).get("overall_log_loss", 0),
                    )
                except Exception as e:
                    log.warning("Failed to load O/U model %s: %s", meta_path.name, e)

            self.loaded = len(self.models) > 0
            return self.loaded

        except ImportError:
            log.warning("CatBoost not installed — O/U ML predictor unavailable")
            return False

    def _prepare_features(self, features: pd.DataFrame, line: float) -> pd.DataFrame:
        """The line's inputs in training order, blanks filled the way its trainer filled them.

        A blank is served as ``DataLoader``'s own fill (0.0 for a rolling stat,
        a season's median for a squad value); it used to be 0.0 when the row
        lacked the input and the bare NaN when it held it blank.
        """
        feat_names = self.feature_names[line]
        if line not in self._blank_fills:
            self._blank_fills[line] = trained_blank_fills(feat_names)
        X = fill_blanks_as_trained(features, feat_names, self._blank_fills[line])
        unknown = [f for f in feat_names if f not in features.columns and f not in self._blank_fills[line]]
        if unknown:
            X[unknown] = X[unknown].fillna(0.0)  # an input neither the row nor the frame holds
        return X

    def predict(self, features: pd.DataFrame, line: float = 2.5) -> Optional[float]:
        """Return P(over line) or None if model unavailable."""
        if not self.loaded or line not in self.models:
            return None

        try:
            proba = self.models[line].predict_proba(self._prepare_features(features, line))
            return float(proba[0][1])  # P(over)

        except Exception as e:
            log.error("O/U prediction failed for line %.1f: %s", line, e)
            return None

    def predict_all_lines(self, features: pd.DataFrame) -> Dict[float, float]:
        """Return {line: P(over)} for all loaded models."""
        results = {}
        for line in self.models:
            p = self.predict(features, line)
            if p is not None:
                results[line] = round(p, 4)
        return results


# =============================================================================
# ENSEMBLE PREDICTOR
# =============================================================================


class EnsemblePredictor:
    """One prediction per fixture: the served 1X2 and every leg beside it."""

    def __init__(
        self,
        weights: Dict[str, float] = None,
        league: str = "serie_a",
    ):
        self.league = league

        # The model alone, unless the component ledger's refit has deployed a
        # share for another leg (holdout-gated, see ENSEMBLE_WEIGHTS above).
        if weights is not None:
            other = sorted(set(weights) - set(MIX_LEGS))
            if other:
                raise ValueError(f"no share of the served 1X2 for {other}: the legs that may hold one are {MIX_LEGS}")
            self.weights = dict(weights)
        else:
            self.weights = self._load_ledger_weights() or dict(ENSEMBLE_WEIGHTS)

        self.xg_predictor = XGPredictor()
        self.ml_classifier = MLClassifier(league=league)
        self.player_xg_predictor = PlayerXGPredictor()
        self.fixture_rows = FixtureRows(league=league)
        self.formation_db = None

        # Phase 4: Market Intelligence
        self.market_intel = None

        # O/U ML predictor (binary CatBoost for over/under markets)
        self.ou_predictor = OverUnderPredictor()

        # Market odds (implied probabilities from bookmakers)
        self.market_odds = {}

        # Track which methods are available
        self.available_methods = []
        self.phase4_features = []  # Track Phase 4 feature availability

    @staticmethod
    def _load_ledger_weights() -> Optional[Dict[str, float]]:
        """Load component-ledger refit weights if a gated refit has deployed.

        Written only by scripts.prediction.component_ledger.refit_weights when
        a refit beats the weights in use on its time-ordered holdout by a
        paired z of REFIT_Z (>=100 ex-ante graded matches, fit shrunk 0.5
        toward current). Every graded row was frozen before kickoff and settled
        against the match record. A file with other legs than MIX_LEGS (one
        written before 2026-12-05 holds the price and the factor leg) is
        ignored.
        """
        path = DATA_DIR / "models" / "ensemble_weights.json"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            w = data.get("weights", {})
            if set(w) != set(ENSEMBLE_WEIGHTS):
                log.warning("Ledger weights keys %s != expected %s, ignoring", sorted(w), sorted(ENSEMBLE_WEIGHTS))
                return None
            vals = list(w.values())
            if not all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in vals):
                log.warning("Ledger weights out of [0, 1], ignoring: %s", w)
                return None
            if abs(sum(vals) - 1.0) > 0.01:
                log.warning("Ledger weights sum to %.3f, ignoring", sum(vals))
                return None
            log.info(
                "Loaded ledger-refit ensemble weights (n=%s, fitted %s): %s",
                data.get("n_settled", "?"),
                data.get("fitted_at", "?"),
                w,
            )
            return dict(w)
        except Exception as e:
            log.debug("Could not load ledger weights: %s", e)
            return None

    def initialize(self) -> bool:
        """Initialize all prediction components."""
        success = True

        # Try to load xG models
        if self.xg_predictor.load_models():
            self.available_methods.append("xg")
        else:
            log.warning("xG models not available: no expected goals, and nothing to stand in for the 1X2 model")

        # The 1X2 model: the served number is this one (ENSEMBLE_WEIGHTS)
        if self.ml_classifier.load_model():
            self.available_methods.append("ml")
        elif "xg" in self.available_methods:
            log.warning("1X2 model not available: the xG models' Poisson stands in and every row says so")
        else:
            log.error("Neither the 1X2 model nor the xG models could be loaded: no 1X2 can be served")

        # Try to load player xG predictor
        if self.player_xg_predictor.load():
            self.available_methods.append("player_xg")
        else:
            log.warning("Player xG predictor not available")

        # Try to load market odds for implied probabilities
        self.market_odds = self._load_market_odds()
        if self.market_odds:
            self.available_methods.append("market")
            log.info(f"Loaded market odds for {len(self.market_odds)} matches")
        else:
            log.info("No 1X2 price on file: predictions carry no market_implied")

        # Try to load formation database
        if FORMATION_AVAILABLE:
            try:
                # Built from the match record on every init (under a second):
                # the saved copy this used to load only had to exist to count,
                # and it was an empty file.
                self.formation_db = FormationDatabase()
                if not self.formation_db.build_from_data():
                    self.formation_db = None
            except Exception as e:
                log.warning(f"Formation database not available: {e}")
                self.formation_db = None

        # The rows the feature pipeline built for the fixtures: the only row a model is fed
        if not self.fixture_rows.load():
            log.warning(
                "No fixture rows on file (%s): no fixture is scored until the feature build writes them",
                self.fixture_rows.path.name,
            )

        # Phase 4: Load market intelligence
        if MARKET_INTELLIGENCE_AVAILABLE:
            try:
                self.market_intel = MarketIntelligence()
                self.market_intel.load()
                self.phase4_features.append("market_intel")
                log.info("Market intelligence loaded")
            except Exception as e:
                log.warning(f"Market intelligence not available: {e}")

        # O/U ML predictor (binary classifier for over/under markets)
        if self.ou_predictor.load_models():
            log.info("O/U ML predictor loaded (%d lines)", len(self.ou_predictor.models))
        else:
            log.info("O/U ML predictor not available — will use Poisson-only for O/U")

        log.info(f"Ensemble initialized with methods: {self.available_methods}")
        log.info(f"Phase 4 features: {self.phase4_features}")
        return self.can_serve_1x2()

    def can_serve_1x2(self) -> bool:
        """A leg that may carry the served 1X2 is loaded: the model when it
        has a share (else any leg with one), or the stand-in (``_mix_weights``)."""
        with_a_share = {m for m in MIX_LEGS if self.weights.get(m, 0) > 0}
        carriers = ({"ml"} if "ml" in with_a_share else with_a_share) | {STAND_IN_LEG}
        return bool(carriers & set(self.available_methods))

    def predict(
        self,
        match: Dict,
        include_components: bool = True,
        confirmed_lineups: Dict = None,
    ) -> Optional[Dict]:
        """The 1X2 for a match, with every leg that answered beside it.

        None when no leg that may carry the served number answered (see
        ``_mix_weights``): the caller skips the match. A fixture the feature
        build made no row for is one of those (``FixtureRows``).
        """
        # Auto-initialize if not already done
        if not self.available_methods:
            self.initialize()

        home = match["home_team"]
        away = match["away_team"]

        predictions = {}
        component_probs = {}

        # 1. THE PRICE: recorded beside the legs and graded with them, never
        # mixed into the served number (it has no share in ENSEMBLE_WEIGHTS)
        if "market" in self.available_methods:
            market_probs = self._get_market_probs(home, away)
            if market_probs:
                predictions["market"] = market_probs
                component_probs["market"] = market_probs

        # The row every model is fed: the one the feature pipeline built for
        # this fixture (see FixtureRows). Without it there is no prediction,
        # whatever else could answer: the line-up leg needs no row, and with a
        # share from a ledger refit it would have served such a fixture alone.
        match_features = self.fixture_rows.row_for(home, away, match.get("date"))
        if match_features is None:
            log.warning(
                "No fixture row for %s vs %s on %s (%s does not hold it): no prediction",
                home,
                away,
                match.get("date"),
                self.fixture_rows.path.name,
            )
            return None

        # 2. XG-BASED PREDICTION
        if "xg" in self.available_methods:
            xg_result = self.xg_predictor.predict(match_features)
            if xg_result:
                predictions["xg"] = {
                    "prob_H": xg_result["prob_H"],
                    "prob_D": xg_result["prob_D"],
                    "prob_A": xg_result["prob_A"],
                }
                component_probs["xg"] = predictions["xg"]
                component_probs["xg_details"] = {
                    "home_xg": xg_result["home_xg"],
                    "away_xg": xg_result["away_xg"],
                }

        # 3. ML CLASSIFIER PREDICTION
        ml_explain = ml_drift = None
        if "ml" in self.available_methods:
            ml_result = self.ml_classifier.predict(match_features)
            if ml_result:
                predictions["ml"] = ml_result
                component_probs["ml"] = ml_result
                ml_explain = self.ml_classifier.explain_last()
                ml_drift = self.ml_classifier.last_drift

        # 4. PLAYER XG PREDICTION
        if "player_xg" in self.available_methods:
            player_result = self.player_xg_predictor.predict(home, away, confirmed_lineups=confirmed_lineups)
            if player_result:
                predictions["player_xg"] = {
                    "prob_H": player_result["prob_H"],
                    "prob_D": player_result["prob_D"],
                    "prob_A": player_result["prob_A"],
                }
                component_probs["player_xg"] = predictions["player_xg"]
                component_probs["player_xg_details"] = {
                    "home_lineup_xg": player_result["home_lineup_xg"],
                    "away_lineup_xg": player_result["away_lineup_xg"],
                }
                component_probs["lineup_source"] = player_result.get("lineup_source", "predicted")

        # 6. O/U ML PREDICTION (binary CatBoost for over/under markets)
        if self.ou_predictor.loaded:
            ou_ml_probs = self.ou_predictor.predict_all_lines(match_features)
            if ou_ml_probs:
                component_probs["over_under_ml"] = ou_ml_probs

        # THE SERVED NUMBER
        lineup_source = component_probs.get("lineup_source", "predicted")
        weights_applied = self._mix_weights(predictions)
        if not weights_applied:
            log.warning("No 1X2 for %s vs %s: neither the model nor its stand-in answered", home, away)
            return None
        ensemble_probs = self._combine_predictions(predictions)

        # Nothing is laid over the blend. Until 2026-12-05 two draw adjustments
        # were: a binary draw model mixed in at 0.32 (its trainer wrote a verdict,
        # blend_enabled, that nothing read) and a typed score of "draw indicators"
        # that added up to 15 points. Scored on the 1X2 model's own 1,274
        # walk-forward matches, served as it is served: the model mix +0.0004
        # log-loss (z +0.2; its draw probability alone lost to the base rate),
        # the typed score -0.0019 (z -1.8, on thresholds chosen on half of those
        # seasons). A signal goes into the model's frame and through its gate.

        # The pick. Nothing between the model and here moves a probability:
        # a "calibration pipeline" stood here until 2026-12-05 with a table of
        # typed home/away scaling factors, a "live bias" from the dashboard's
        # fair-odds ledger (5 points off every home win, fitted on 126 rows of
        # other models and another league) and a typed score of "draw
        # indicators" worth up to 15 points; what was left of it by then was
        # this pick, a table of typed "strategy" weights nothing read and a
        # "strong bet, 2 units" label on a market that places no bet.
        predicted, max_prob = pick_of(ensemble_probs)

        # Validate probability integrity before output
        _p_sum = ensemble_probs["prob_H"] + ensemble_probs["prob_D"] + ensemble_probs["prob_A"]
        if abs(_p_sum - 1.0) > 0.01:
            log.warning("Probability sum %.4f != 1.0 for %s vs %s — renormalizing", _p_sum, home, away)
            ensemble_probs["prob_H"] /= _p_sum
            ensemble_probs["prob_D"] /= _p_sum
            ensemble_probs["prob_A"] /= _p_sum
        for _pk in ("prob_H", "prob_D", "prob_A"):
            if ensemble_probs[_pk] < 0 or ensemble_probs[_pk] > 1:
                log.error("Invalid probability %s=%.4f for %s vs %s", _pk, ensemble_probs[_pk], home, away)
                return None

        result = {
            "match": f"{home} vs {away}",
            "home_team": home,
            "away_team": away,
            "predicted_outcome": predicted,
            "probabilities": {
                "home": round(ensemble_probs["prob_H"], 3),
                "draw": round(ensemble_probs["prob_D"], 3),
                "away": round(ensemble_probs["prob_A"], 3),
            },
            # The same numbers, to four places: nothing is laid over the served
            # 1X2 any more, and the readers of this key (betting layer, grader,
            # component ledger) predate that.
            "betting_probabilities": {
                "home": round(ensemble_probs.get("raw_prob_H", ensemble_probs["prob_H"]), 4),
                "draw": round(ensemble_probs.get("raw_prob_D", ensemble_probs["prob_D"]), 4),
                "away": round(ensemble_probs.get("raw_prob_A", ensemble_probs["prob_A"]), 4),
            },
            "confidence": max_prob,
            # the legs the served number is made of, and their shares; every
            # leg that answered is in component_predictions whether or not it
            # has one
            "methods_used": list(weights_applied),
            "weights_applied": weights_applied,
            "one_x_two_source": "model" if "ml" in weights_applied else "stand_in",
            "lineup_source": lineup_source,
        }
        # ML explainability + serving-skew tripwire
        if ml_explain:
            result["ml_reasons"] = ml_explain
        if ml_drift:
            result["ml_drift"] = ml_drift

        if include_components:
            result["component_predictions"] = component_probs

        # Add market-implied probabilities for downstream value detection
        market_match_probs = self.market_odds.get(f"{home} vs {away}")
        if market_match_probs:
            result["market_implied"] = {
                "home": round(market_match_probs["prob_H"], 3),
                "draw": round(market_match_probs["prob_D"], 3),
                "away": round(market_match_probs["prob_A"], 3),
                "overround": market_match_probs.get("overround", 0),
                "source": market_match_probs.get("source", "odds_average"),
            }
            # Edge = our probability minus market probability for predicted outcome
            our_prob = result["probabilities"].get(
                {"HOME": "home", "DRAW": "draw", "AWAY": "away"}.get(result["predicted_outcome"], "home"), 0
            )
            market_prob = result["market_implied"].get(
                {"HOME": "home", "DRAW": "draw", "AWAY": "away"}.get(result["predicted_outcome"], "home"), 0
            )
            result["market_edge"] = round(our_prob - market_prob, 3)

        # Detect market anomalies (cup matches, corrupted data)
        try:
            from scripts.data.odds_fetcher import detect_market_anomaly

            if self.league == "serie_a":
                odds_path = DATA_DIR / "upcoming" / "odds_full.json"
            else:
                odds_path = DATA_DIR / "upcoming" / f"odds_full_{self.league}.json"
            if odds_path.exists():
                with open(odds_path) as f:
                    odds_full = json.load(f)
                match_odds = odds_full.get("matches", {}).get(f"{home} vs {away}", {})
                if match_odds:
                    anomaly = detect_market_anomaly(match_odds)
                    if anomaly["is_anomalous"]:
                        result["market_anomaly"] = anomaly
                        if anomaly["severity"] >= 2:
                            log.warning(f"ANOMALY: {home} vs {away}: {anomaly['reasons']}")
        except Exception as e:
            log.warning(f"Failed to detect market anomaly for {home} vs {away}: {e}")

        # Add market intelligence from aggregated signals
        try:
            from features.market_intelligence import get_match_intelligence

            intel = get_match_intelligence(f"{home} vs {away}")
            if intel and intel.get("signals_available", 0) > 0:
                result["market_intelligence"] = {
                    "sharp_direction": intel.get("sharp_direction", "neutral"),
                    "divergence": intel.get("divergence", 0),
                    "steam_detected": intel.get("steam_detected", False),
                    "offensive_dominance": intel.get("offensive_dominance"),
                    "market_confidence": intel.get("market_confidence", 0.5),
                    "composite_score": intel.get("composite_score", 0),
                }
        except Exception as e:
            log.debug(f"Market intelligence not available for {home} vs {away}: {e}")

        # Add formation analysis if available
        if self.formation_db:
            try:
                formation_data = self.formation_db.get_matchup_advantage(home, away)
                result["formation_analysis"] = {
                    "home_formation": formation_data["home_formation"],
                    "away_formation": formation_data["away_formation"],
                    "matchup_advantage": formation_data["total_advantage"],
                    "confidence": formation_data["confidence"],
                }
            except Exception as e:
                log.debug(f"Failed to add formation analysis for {home} vs {away}: {e}")

        # Phase 4: Add market intelligence
        if self.market_intel and "market_intel" in self.phase4_features:
            try:
                model_probs = {
                    "home": ensemble_probs["prob_H"],
                    "draw": ensemble_probs["prob_D"],
                    "away": ensemble_probs["prob_A"],
                }
                market_data = self.market_intel.analyze_match(home, away, model_probs)
                if market_data.get("market_available"):
                    result["market_intelligence"] = {
                        "sharp_score": round(market_data.get("sharp_score", 0), 3),
                        "movement_magnitude": round(market_data.get("movement_magnitude", 0), 2),
                        "market_confidence": round(market_data.get("market_confidence", 0.5), 3),
                        "has_value": market_data.get("has_value", 0),
                        "best_bet": market_data.get("best_bet", "none"),
                        "home_edge": round(market_data.get("home_edge", 0), 3),
                        "away_edge": round(market_data.get("away_edge", 0), 3),
                    }
            except Exception as e:
                log.debug(f"Market intelligence failed: {e}")

        # A "sentiment_analysis" block stood here until 2026-12-05: motivation
        # and pressure "factors" from typed tables over the league position
        # and cached headlines nobody fetched. Every row on file carried the
        # same 0.5 / 0.5 / 0.5 / 0.5 / 0.0 and no page drew it.
        return result

    def _load_market_odds(self) -> Dict[str, Dict]:
        """Load bookmaker odds and convert to vig-free implied probabilities.

        For Serie A: prefers sharp consensus from bookmaker_analysis.json,
        falls back to odds.json averages.
        For other leagues: reads odds_full_{league}.json.

        Returns dict mapping "Home vs Away" to {prob_H, prob_D, prob_A}.
        """
        market_probs = {}

        # --- Non-Serie A: read from odds_full_{league}.json ---
        if self.league != "serie_a":
            return self._load_league_market_odds()

        # --- Serie A path (unchanged) ---
        # First try sharp consensus from bookmaker analysis
        ba_path = DATA_DIR / "upcoming" / "bookmaker_analysis.json"
        sharp_loaded = 0
        if ba_path.exists():
            try:
                with open(ba_path) as f:
                    ba_data = json.load(f)
                for match_key, analysis in ba_data.get("matches", {}).items():
                    sharp = analysis.get("sharp_consensus")
                    if sharp and sharp.get("prob_H", 0) > 0:
                        market_probs[match_key] = {
                            "prob_H": sharp["prob_H"],
                            "prob_D": sharp["prob_D"],
                            "prob_A": sharp["prob_A"],
                            "overround": 2.0,  # sharp books ~2%
                            "source": "sharp_consensus",
                        }
                        sharp_loaded += 1
                if sharp_loaded:
                    log.info(f"Loaded sharp consensus for {sharp_loaded} matches")
            except Exception as e:
                log.debug(f"Could not load bookmaker analysis: {e}")

        # Fall back to odds.json for matches without sharp consensus
        odds_path = DATA_DIR / "upcoming" / "odds.json"
        if not odds_path.exists():
            return market_probs

        try:
            with open(odds_path) as f:
                raw_odds = json.load(f)
        except Exception as e:
            log.warning(f"Could not load odds.json: {e}")
            return market_probs

        fallback_count = 0
        for match_key, odds in raw_odds.items():
            if match_key in market_probs:
                continue  # Already have sharp consensus

            home_odds = odds.get("home", 0)
            draw_odds = odds.get("draw", 0)
            away_odds = odds.get("away", 0)

            if home_odds <= 1.0 or draw_odds <= 1.0 or away_odds <= 1.0:
                continue

            raw_h = 1.0 / home_odds
            raw_d = 1.0 / draw_odds
            raw_a = 1.0 / away_odds
            total = raw_h + raw_d + raw_a

            if total <= 0:
                continue

            market_probs[match_key] = {
                "prob_H": raw_h / total,
                "prob_D": raw_d / total,
                "prob_A": raw_a / total,
                "overround": round((total - 1.0) * 100, 1),
                "source": "odds_average",
            }
            fallback_count += 1

        if fallback_count:
            log.info(f"Loaded average odds fallback for {fallback_count} matches")

        return market_probs

    def _load_league_market_odds(self) -> Dict[str, Dict]:
        """Load market odds from odds_full_{league}.json for non-Serie A leagues.

        The file format is: {matches: {match_key: {h2h: {best_home, best_draw, best_away, ...}}}}
        """
        market_probs = {}
        odds_path = DATA_DIR / "upcoming" / f"odds_full_{self.league}.json"
        if not odds_path.exists():
            log.warning("No odds file for %s at %s", self.league, odds_path)
            return market_probs

        try:
            with open(odds_path) as f:
                odds_data = json.load(f)
        except Exception as e:
            log.warning("Could not load %s odds: %s", self.league, e)
            return market_probs

        matches = odds_data.get("matches", odds_data)
        if isinstance(matches, list):
            matches = {m.get("match", f"{m.get('home_team', '?')} vs {m.get('away_team', '?')}"): m for m in matches}

        for match_key, match_data in matches.items():
            h2h = match_data.get("h2h", {})
            if isinstance(h2h, dict):
                best_h = h2h.get("best_home", h2h.get("home", 0))
                best_d = h2h.get("best_draw", h2h.get("draw", 0))
                best_a = h2h.get("best_away", h2h.get("away", 0))
            elif isinstance(h2h, list):
                best_h = max((bm.get("home", 0) for bm in h2h), default=0)
                best_d = max((bm.get("draw", 0) for bm in h2h), default=0)
                best_a = max((bm.get("away", 0) for bm in h2h), default=0)
            else:
                continue

            if best_h <= 1.0 or best_d <= 1.0 or best_a <= 1.0:
                continue

            raw_h = 1.0 / best_h
            raw_d = 1.0 / best_d
            raw_a = 1.0 / best_a
            total = raw_h + raw_d + raw_a
            if total <= 0:
                continue

            market_probs[match_key] = {
                "prob_H": raw_h / total,
                "prob_D": raw_d / total,
                "prob_A": raw_a / total,
                "overround": round((total - 1.0) * 100, 1),
                "source": "odds_full_best",
                "best_odds": {"home": best_h, "draw": best_d, "away": best_a},
            }

        if market_probs:
            log.info("Loaded market odds for %d %s matches", len(market_probs), self.league)
        return market_probs

    def _get_market_probs(self, home: str, away: str) -> Optional[Dict]:
        """Get market-implied probabilities for a specific match."""
        match_key = f"{home} vs {away}"
        probs = self.market_odds.get(match_key)
        if probs:
            return {
                "prob_H": probs["prob_H"],
                "prob_D": probs["prob_D"],
                "prob_A": probs["prob_A"],
            }
        return None

    def _mix_weights(self, predictions: Dict) -> Dict[str, float]:
        """The share of each leg in the served 1X2, over the legs that answered.

        The weights in use (the model alone unless a ledger refit deployed
        more), kept to the legs with a share that answered for this match and
        summing to one. A leg beside the model has its share of a number the
        model is in: a refit measures the mix, never one of its legs alone.
        So when the model has a share and did not answer, the mix is not
        served; the stand-in leg answers alone, and with no answer from that
        either there is no 1X2 (empty).
        """
        shares = {
            m: float(self.weights[m])
            for m in MIX_LEGS
            if self.weights.get(m, 0) > 0 and m in predictions and not _has_nan(predictions[m])
        }
        total = sum(shares.values())
        if total > 0 and ("ml" in shares or not self.weights.get("ml", 0) > 0):
            return {m: w / total for m, w in shares.items()}
        if STAND_IN_LEG in predictions and not _has_nan(predictions[STAND_IN_LEG]):
            return {STAND_IN_LEG: 1.0}
        return {}

    def _combine_predictions(self, predictions: Dict) -> Dict:
        """The served 1X2: the legs' probabilities at ``_mix_weights`` shares.

        With the weights in ENSEMBLE_WEIGHTS that is the 1X2 model's own
        number. The shares are never a caller's: a boost for a confirmed team
        sheet (line-up leg to 12%) and a penalty for a leg whose output looked
        "near uniform" stood here until 2026-12-05, both typed in.
        """
        weights = self._mix_weights(predictions)
        prob_H = sum(w * predictions[m]["prob_H"] for m, w in weights.items())
        prob_D = sum(w * predictions[m]["prob_D"] for m, w in weights.items())
        prob_A = sum(w * predictions[m]["prob_A"] for m, w in weights.items())
        total = prob_H + prob_D + prob_A
        if not weights or total <= 0:
            raise ValueError("no leg to serve a 1X2 from")
        prob_H, prob_D, prob_A = prob_H / total, prob_D / total, prob_A / total
        return {
            "prob_H": prob_H,
            "prob_D": prob_D,
            "prob_A": prob_A,
            # the same numbers: the betting layer reads raw_prob_* and nothing
            # is laid over the model between here and the page
            "raw_prob_H": prob_H,
            "raw_prob_D": prob_D,
            "raw_prob_A": prob_A,
        }


# =============================================================================
# MAIN PREDICTION PIPELINE
# =============================================================================


# What a prediction run answers in a break of the calendar (see
# run_ensemble_predictions): the reason, for the caller's own log line.
IDLE_NO_FIXTURE = "no fixture inside the serving horizon"


def _load_league_matches(league: str) -> List[Dict]:
    """Load UPCOMING matches for a given league, freshest source first.

    Serie A: delegates to load_upcoming_matches(), which already leads with the
    Sofascore fixture files and date-filters every source.

    Other leagues used to read odds_full_{league}.json and nothing else, with
    NO date filter. Both halves of that were wrong once the Odds API key
    lapsed: the file is Odds-API-derived so it stopped advancing, and with no
    date filter it served the previous season's final matchweek forever —
    measured 2026-08-25, every EPL prediction on the dashboard was dated
    2026-05-24, three months stale, and the run still exited 0.

    So: Sofascore leads here too (refreshed independently of the Odds API), and
    the odds file survives only as a date-filtered fallback. A stale source now
    degrades to EMPTY, which fails loudly, rather than to wrong-but-plausible.
    """
    if league == "serie_a":
        return load_upcoming_matches()

    now = datetime.now(timezone.utc)
    fresh = [m for m in _load_sofascore_fixtures(now) if m.get("league") == league]
    if fresh:
        log.info("Loaded %d upcoming %s fixtures from Sofascore", len(fresh), league)
        return fresh

    odds_path = DATA_DIR / "upcoming" / f"odds_full_{league}.json"
    if not odds_path.exists():
        log.warning("No match data for %s at %s", league, odds_path)
        return []

    try:
        with open(odds_path) as f:
            odds_data = json.load(f)
    except Exception as e:
        log.error("Failed to load %s matches: %s", league, e)
        return []

    raw = odds_data.get("matches", odds_data)
    if isinstance(raw, list):
        items = [(m.get("match", f"{m.get('home_team', '?')} vs {m.get('away_team', '?')}"), m) for m in raw]
    else:
        items = list(raw.items())

    matches = []
    for match_key, match_data in items:
        home = match_data.get("home_team", match_key.split(" vs ")[0] if " vs " in match_key else "?")
        away = match_data.get("away_team", match_key.split(" vs ")[1] if " vs " in match_key else "?")
        ct = match_data.get("commence_time", "")
        date_str = ct[:10] if ct else ""
        time_str = ct[11:16] if len(ct) >= 16 else ""

        matches.append(
            {
                "match": f"{home} vs {away}",
                "home_team": home,
                "away_team": away,
                "date": date_str,
                "time": time_str,
                "commence_time": ct,
                "league": league,
            }
        )

    kept = [m for m in matches if _is_future(m, now)]
    if len(kept) != len(matches):
        log.warning(
            "%s odds fallback: %d/%d fixtures are in the past and were dropped (the Odds API file is not advancing)",
            league,
            len(matches) - len(kept),
            len(matches),
        )
    return kept


def served_expected_goals(component_predictions: Optional[Dict]) -> Dict[str, Optional[float]]:
    """``home_xg`` / ``away_xg`` / ``expected_goals`` of a prediction row: the xG
    models' two numbers and their sum, or None for all three.

    Until 2026-12-06 a row the xG models gave nothing for still carried the
    three fields: the line-up leg's numbers under the regressors' name, or,
    with no line-up leg either, ``-ln(P(draw)) * 1.95`` split in the ratio of
    the served 1X2 ("scale factor calibrated so that P(draw) 0.25 yields ~2.7
    goals"): a typed formula nobody had scored. The goal row's split, the
    goal-timing simulator, the score-range markets and every page's "xG" read
    the field by its name. Neither fallback fired on a file on disk that day
    (all thirteen rows had the regressors' numbers); with no number the fields
    are None and each of those readers shows nothing.
    """
    xg = (component_predictions or {}).get("xg_details") or {}
    home, away = xg.get("home_xg"), xg.get("away_xg")
    if home is None or away is None:
        return {"home_xg": None, "away_xg": None, "expected_goals": None}
    return {"home_xg": round(float(home), 2), "away_xg": round(float(away), 2),
            "expected_goals": round(float(home) + float(away), 2)}


def run_ensemble_predictions(league: str = "serie_a") -> Dict:
    """Predict every upcoming fixture of a league and write its predictions file.

    Returns {} and writes nothing when no model that may carry the 1X2 could
    be loaded. A "factor-only" prediction (base rates plus typed lifts) stood
    in for the models until 2026-12-05, under the same file name and the same
    keys, whenever the engine failed to start.

    Returns {"idle": ...} and writes nothing in a break of the calendar (no
    fixture inside the serving horizon): nothing is wrong, and a caller that
    reports an empty run asks for ``idle`` first.
    """
    from config.leagues import LEAGUE_REGISTRY

    league_display = LEAGUE_REGISTRY[league].name if league in LEAGUE_REGISTRY else league
    log.info("=" * 70)
    log.info("ENSEMBLE PREDICTION ENGINE — %s", league_display)
    log.info("=" * 70)

    # Initialize ensemble with league context
    ensemble = EnsemblePredictor(league=league)
    if not ensemble.initialize():
        log.error(
            "No %s prediction written: no model that can serve a 1X2 is loaded (methods: %s)",
            league_display,
            ensemble.available_methods,
        )
        return {}

    # Step 1: Load upcoming matches
    log.info("\n[1/4] Loading upcoming %s matches...", league_display)
    matches = _load_league_matches(league)
    # Choke-point guard: a match whose own league tag disagrees with this run's
    # league must never be predicted here — its prediction would be written to
    # THIS league's file and ride this league's betting gate downstream.
    foreign = [m for m in matches if m.get("league", league) != league]
    if foreign:
        log.warning(
            "Dropping %d fixture(s) tagged for a different league than %s: %s",
            len(foreign),
            league,
            sorted({m.get("league", "?") for m in foreign}),
        )
        matches = [m for m in matches if m.get("league", league) == league]
    if not matches:
        from scripts.utils.match_timing import fixtures_due

        if fixtures_due(league) == 0:
            # A break in the calendar longer than the horizon (20 December to
            # 2 January, the March internationals, the summer): no prediction
            # is owed, and the run says so without an error. A calendar that
            # cannot be read (None) is not a break.
            log.info("No %s fixture inside the serving horizon: nothing to predict", league_display)
            return {"idle": IDLE_NO_FIXTURE}
        log.error("No upcoming %s matches found, and the calendar does not say it is a break", league_display)
        return {}
    log.info(f"Found {len(matches)} upcoming {league_display} matches")

    # Step 2: Calculate current form (graceful for non-Serie A)
    log.info("\n[2/4] Calculating current team form...")
    try:
        form_data = calculate_all_forms(league=league)
    except Exception as e:
        log.warning("Form calculation failed for %s: %s — using empty form data", league_display, e)
        form_data = {}

    # Step 3: Fetch weather (graceful for non-Serie A)
    log.info("\n[3/4] Fetching weather forecasts...")
    try:
        weather_data = fetch_all_match_weather()
    except Exception as e:
        log.warning("Weather fetch failed for %s: %s", league_display, e)
        weather_data = {}

    # Load confirmed lineups if available
    confirmed_lineups = None
    try:
        lineup_path = DATA_DIR / "upcoming" / "confirmed_lineups.json"
        if lineup_path.exists():
            with open(lineup_path) as f:
                lineup_data = json.load(f)
            confirmed_lineups = lineup_data.get("matches", {})
            if confirmed_lineups:
                log.info(f"Loaded confirmed lineups for {len(confirmed_lineups)} match(es)")
    except Exception as e:
        log.debug(f"No confirmed lineups available: {e}")

    # Who is out, per club (shown on the match page; adjusts nothing)
    injury_map: Dict[str, list] = {}
    try:
        from scraper.injuries import get_current_injuries

        injuries_df = get_current_injuries()
        if not injuries_df.empty and "team" in injuries_df.columns:
            for _, row in injuries_df.iterrows():
                team = row.get("team", "")
                player = row.get("player_name", "")
                if team and player:
                    injury_map.setdefault(team, []).append(player)
            log.info(f"Loaded injuries for {len(injury_map)} teams ({sum(len(v) for v in injury_map.values())} total)")
    except Exception as e:
        log.debug(f"No injury data available: {e}")

    # Generate predictions
    log.info("\n[4/4] Generating ensemble predictions...")
    predictions = []
    no_row: List[str] = []   # fixtures the feature build made no row for: not scored, named in the file

    for match in matches:
        match_name = match.get("match", f"{match.get('home_team', '?')} vs {match.get('away_team', '?')}")

        # Situation labels (derby, weather, form): shown on the page
        # and read by the secondary market models. They move no 1X2 number.
        try:
            factors = identify_all_factors(match, form_data, weather_data)
        except Exception as e:
            log.warning("Factor labels failed for %s: %s — none attached", match_name, e)
            factors = {
                "n_home_factors": 0,
                "n_away_factors": 0,
                "home_factors": [],
                "away_factors": [],
                "neutral_factors": [],
            }

        # A match the engine cannot score is skipped, not the batch
        try:
            pred = ensemble.predict(match, confirmed_lineups=confirmed_lineups)
        except Exception as e:
            log.error("Ensemble prediction FAILED for %s: %s — skipping match", match_name, e)
            continue

        if pred is None:
            if not ensemble.fixture_rows.holds(match.get("home_team"), match.get("away_team"), match.get("date")):
                no_row.append(match_name)
            log.warning("No prediction for %s — skipping", match_name)
            continue

        # Merge with standard format
        pred.update(fixture_display_fields(match))

        # The confidence class is the pick's probability in bands, and
        # nothing else (two points per "factor" above three were added
        # to it before the bands until 2026-12-05)
        pred["confidence_level"] = confidence_level(pred["confidence"])
        n_factors = factors["n_home_factors"] + factors["n_away_factors"]

        # Add factors
        pred["home_factors"] = factors["home_factors"]
        pred["away_factors"] = factors["away_factors"]
        pred["neutral_factors"] = factors["neutral_factors"]
        pred["n_factors"] = n_factors

        # Home/away form
        key = f"{match['home_team']} vs {match['away_team']}"
        matchup = form_data.get("matchups", {}).get(key, {})
        pred["home_form"] = matchup.get("home_form", {})
        pred["away_form"] = matchup.get("away_form", {})

        # Expected goals: the xG models' two numbers, or nothing.
        pred.update(served_expected_goals(pred.get("component_predictions")))

        # Who is out, for the match page. It moves no number: the line-up
        # leg already prices the eleven expected to start, and the shift
        # that used to be applied here on top of it (a key attacker out =
        # minus half his xG/90, a goalkeeper out = +0.15 to the opponent,
        # two defenders out = +0.10) was typed in, never measured.
        home_team = match["home_team"]
        away_team = match["away_team"]
        home_injured = injury_map.get(home_team, [])
        away_injured = injury_map.get(away_team, [])
        if home_injured or away_injured:
            pred["injury_adjustments"] = {
                "home_injured": home_injured,
                "away_injured": away_injured,
            }

        # No Over 2.5 verdict on this row: "the two xG numbers add up to more
        # than 2.5" stood here as a boolean until 2026-12-05, was shown as YES /
        # NO on the team page and was read as a PROBABILITY (True = 1.0) by a
        # second edge scanner. The O/U models' numbers are the goal row's.
        # No "betting recommendation" on a 1X2 prediction. Until 2026-12-05
        # every row carried one ("STRONG BET: Home Win" above 60%, "STRONG
        # DRAW EDGE" when the model's draw sat 5 points over the market's)
        # from thresholds typed in for the old models. This model loses to
        # the de-vigged 1X2 price out of fold (print_model_status), so its
        # distance from the market is its own error, and it places no bet:
        # a verdict is the betting gate's (unified_bet_slip.json), a pick
        # is predicted_outcome with its probabilities.

        predictions.append(pred)

    if not predictions:
        # Nothing to serve is not a file: an empty predictions.json would
        # replace the last real one and read as "no fixtures" downstream.
        log.error(
            "No %s prediction written: none of the %d fixtures could be scored%s",
            league_display,
            len(matches),
            f" ({len(no_row)} have no row in {ensemble.fixture_rows.path.name})" if no_row else "",
        )
        return {}

    # Sort by confidence
    confidence_order = {"VERY HIGH": 0, "HIGH": 1, "MEDIUM-HIGH": 2, "MEDIUM": 3, "LOW": 4}
    predictions.sort(
        key=lambda x: (
            confidence_order.get(x.get("confidence_level", x.get("confidence", "MEDIUM")), 5),
            -x["probabilities"]["home"],
        )
    )

    # Tag each prediction with its league for downstream filtering
    for pred in predictions:
        pred.setdefault("league", league)

    # Save predictions
    output = {
        "generated_at": now_utc().isoformat(),
        "league": league,
        "model_version": "v5.0-gated-model",
        # what stands behind the 1X2 of each row: {"model": n} on a normal run,
        # "stand_in" for rows the xG models' Poisson answered for
        "one_x_two_sources": dict(Counter(str(p.get("one_x_two_source")) for p in predictions)),
        "methods_available": ensemble.available_methods,
        "weights": dict(ensemble.weights),
        "phase4_features": ensemble.phase4_features,
        # fixtures listed for this run that the feature build made no row for:
        # they have no prediction (health_check.check_served_1x2 names them).
        # A fixture that has its row and that no leg could answer for is not
        # one of these: it is in the log.
        "no_row": no_row,
        "predictions": predictions,
        "summary": {
            "total_matches": len(predictions),
            "high_confidence": len([p for p in predictions if p.get("confidence_level") in ["VERY HIGH", "HIGH"]]),
            "medium_confidence": len([p for p in predictions if p.get("confidence_level") == "MEDIUM-HIGH"]),
        },
    }

    # League-aware output path: Serie A -> predictions.json, others -> predictions_{league}.json
    if league == "serie_a":
        output_path = DATA_DIR / "upcoming" / "predictions.json"
    else:
        output_path = DATA_DIR / "upcoming" / f"predictions_{league}.json"

    # Atomic write: temp file + rename to prevent corruption on crash
    atomic_write_json(output_path, output, indent=2, cls=_NumpySafeEncoder)

    log.info(f"\nSaved {league_display} ensemble predictions to {output_path}")
    if league == "serie_a":
        _archive_for_the_grader(output)
    return output


def _archive_for_the_grader(output: Dict) -> None:
    """Hand the file just written to the prediction archive (the grader's copy
    of what each match was served with at kickoff).

    Here, at the one place every writer of predictions.json goes through. The
    archive was called by three of the pipeline's runs BEFORE they wrote, and
    by neither the T-30 run nor the weekly retrain's refresh: the forecast on
    the confirmed line-ups, the last one before kickoff, was never kept. A
    failure costs the grader a row, never the predictions."""
    try:
        from scripts.analysis.feedback_analyzer import archive_predictions

        # what a reader of the file gets: plain JSON types, no numpy
        archive_predictions(served=json.loads(json.dumps(output, cls=_NumpySafeEncoder)))
    except Exception as e:  # noqa: BLE001 - the file is written; say the archive is not
        log.warning("predictions.json written but not archived for the grader: %s", e)


def print_ensemble_predictions(output: Dict):
    """Print ensemble predictions in a readable format."""
    league = output.get("league", "serie_a")
    from config.leagues import LEAGUE_REGISTRY

    league_display = LEAGUE_REGISTRY[league].name if league in LEAGUE_REGISTRY else league.upper()
    print("\n" + "=" * 80)
    print(f"{league_display} PREDICTIONS - ENSEMBLE MODEL")
    print("=" * 80)
    print(f"Generated: {output.get('generated_at', 'Unknown')}")
    print(f"Model: {output.get('model_version', 'Unknown')}")
    print(f"Methods: {', '.join(output.get('methods_available', []))}")
    if output.get("phase4_features"):
        print(f"Phase 4: {', '.join(output.get('phase4_features', []))}")

    predictions = output.get("predictions", [])

    for pred in predictions:
        print(f"\n{'─' * 60}")
        print(f"{pred['match']}")
        print(f"  {pred.get('date', 'TBD')} {pred.get('time', '')} | {pred.get('venue', '')}")

        probs = pred["probabilities"]
        print(f"\n  PREDICTION: {pred['predicted_outcome']} ({pred.get('confidence_level', 'MEDIUM')})")
        print(f"  Probabilities: H {probs['home']:.1%} | D {probs['draw']:.1%} | A {probs['away']:.1%}")

        # Component predictions
        components = pred.get("component_predictions", {})
        if components:
            print("\n  Component Predictions:")
            for method, comp_probs in components.items():
                if method == "xg_details":
                    print(f"    xG: Home {comp_probs['home_xg']:.2f} - Away {comp_probs['away_xg']:.2f}")
                elif isinstance(comp_probs, dict) and "prob_H" in comp_probs:
                    print(
                        f"    {method.upper()}: H {comp_probs['prob_H']:.1%} D {comp_probs['prob_D']:.1%} A {comp_probs['prob_A']:.1%}"
                    )

        # Factors
        if pred.get("home_factors"):
            print(f"\n  Home factors: {', '.join(pred['home_factors'])}")
        if pred.get("away_factors"):
            print(f"  Away factors: {', '.join(pred['away_factors'])}")

        # Phase 4: Market Intelligence
        market = pred.get("market_intelligence", {})
        if market:
            print(f"\n  Market Intelligence:")
            print(
                f"    Sharp score: {market.get('sharp_score', 0):+.3f} | "
                f"Movement: {market.get('movement_magnitude', 0):.1f}%"
            )
            if market.get("has_value"):
                best = market.get("best_bet", "home")
                edge = market.get(f"{best}_edge", 0)
                print(f"    VALUE DETECTED: {best.upper()} (edge: {edge:+.1%})")

    # Summary
    summary = output.get("summary", {})
    print("\n" + "=" * 80)
    print("SUMMARY")
    print(f"Total matches: {summary.get('total_matches', 0)}")
    print(f"High confidence: {summary.get('high_confidence', 0)}")
    print(f"Medium confidence: {summary.get('medium_confidence', 0)}")


if __name__ == "__main__":
    output = run_ensemble_predictions()
    if output.get("predictions"):
        print_ensemble_predictions(output)
