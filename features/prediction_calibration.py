#!/usr/bin/env python3
"""Prediction Calibration Module - Phase 2.2 & 2.3

Implements:
- Confidence filtering (reject low-quality predictions)
- Betting strategy profiles (selectable weight configurations)
- The draw detector's adjustment (no other shift: see CalibrationPipeline)
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# =============================================================================
# BETTING STRATEGY PROFILES (Phase 2.3)
# =============================================================================

BETTING_STRATEGIES = {
    "default": {
        "name": "Default",
        "description": "Balanced approach - current production weights",
        "weights": {
            "factor": 0.27,
            "xg": 0.30,
            "ml": 0.14,
            "player_xg": 0.05,
            "deep": 0.02,
            "market": 0.22,
        },
        "min_confidence": 0.45,
        "high_conf_threshold": 0.55,
    },
    "volume": {
        "name": "Volume",
        "description": "Lower confidence threshold, more bets",
        "weights": {
            "factor": 0.22,
            "xg": 0.25,
            "ml": 0.15,
            "player_xg": 0.08,
            "deep": 0.02,
            "market": 0.28,
        },
        "min_confidence": 0.42,
        "high_conf_threshold": 0.50,
    },
    "selective": {
        "name": "Selective (conservative)",
        "description": "Higher precision on fewer bets - strong factor/xG emphasis",
        "weights": {
            "factor": 0.32,
            "xg": 0.30,
            "ml": 0.12,
            "player_xg": 0.06,
            "deep": 0.02,
            "market": 0.18,
        },
        "min_confidence": 0.50,
        "high_conf_threshold": 0.58,
    },
    "ml_heavy": {
        "name": "ML Heavy",
        "description": "Emphasizes ML classifier - good on recent form",
        "weights": {
            "factor": 0.20,
            "xg": 0.22,
            "ml": 0.25,
            "player_xg": 0.08,
            "deep": 0.02,
            "market": 0.23,
        },
        "min_confidence": 0.45,
        "high_conf_threshold": 0.55,
    },
    "xg_dominant": {
        "name": "xG Dominant",
        "description": "Emphasizes xG predictions - bookmaker style",
        "weights": {
            "factor": 0.18,
            "xg": 0.35,
            "ml": 0.12,
            "player_xg": 0.08,
            "deep": 0.02,
            "market": 0.25,
        },
        "min_confidence": 0.45,
        "high_conf_threshold": 0.53,
    },
}


class PredictionCalibrator:
    """Calibrates and filters predictions based on strategy and confidence."""

    def __init__(self, strategy: str = "default"):
        self.strategy = strategy
        self.config = BETTING_STRATEGIES.get(strategy, BETTING_STRATEGIES["default"])

    def get_weights(self) -> Dict[str, float]:
        """Get ensemble weights for current strategy."""
        return self.config["weights"].copy()

    def get_min_confidence(self) -> float:
        """Get minimum confidence threshold."""
        return self.config["min_confidence"]

    def get_high_conf_threshold(self) -> float:
        """Get high confidence threshold."""
        return self.config["high_conf_threshold"]

    def should_bet(self, confidence: float) -> bool:
        """Check if prediction meets minimum confidence for betting."""
        return confidence >= self.config["min_confidence"]

    def is_high_confidence(self, confidence: float) -> bool:
        """Check if prediction is high confidence."""
        return confidence >= self.config["high_conf_threshold"]

    def filter_predictions(
        self,
        predictions: List[Dict],
        min_confidence: float = None
    ) -> Tuple[List[Dict], List[Dict]]:
        """Filter predictions by confidence threshold.

        Returns (accepted, rejected) tuple.
        """
        threshold = min_confidence or self.config["min_confidence"]

        accepted = []
        rejected = []

        for pred in predictions:
            conf = pred.get("confidence", 0)
            if conf >= threshold:
                accepted.append(pred)
            else:
                pred["rejection_reason"] = f"Confidence {conf:.1%} below threshold {threshold:.1%}"
                rejected.append(pred)

        return accepted, rejected

    def classify_prediction(self, prediction: Dict) -> Dict:
        """Classify prediction by confidence level and add recommendation."""
        conf = prediction.get("confidence", 0)

        if conf < self.config["min_confidence"]:
            confidence_class = "SKIP"
            recommendation = "No bet - confidence too low"
            bet_size = 0.0
        elif conf >= self.config["high_conf_threshold"]:
            confidence_class = "HIGH"
            recommendation = "Strong bet opportunity"
            bet_size = 2.0  # 2 units
        elif conf >= self.config["min_confidence"] + 0.05:
            confidence_class = "MEDIUM"
            recommendation = "Standard bet"
            bet_size = 1.0  # 1 unit
        else:
            confidence_class = "LOW"
            recommendation = "Small bet or skip"
            bet_size = 0.5  # 0.5 units

        return {
            **prediction,
            "confidence_class": confidence_class,
            "recommendation": recommendation,
            "suggested_bet_size": bet_size,
        }


# =============================================================================
# UNIFIED CALIBRATION PIPELINE
# =============================================================================

class CalibrationPipeline:
    """Unified pipeline for all calibration steps."""

    def __init__(self, strategy: str = "default"):
        self.predictor_calibrator = PredictionCalibrator(strategy)

        # Lazy import draw detector to avoid circular imports
        self._draw_detector = None

    @property
    def draw_detector(self):
        if self._draw_detector is None:
            try:
                from features.draw_detection import get_draw_detector
                self._draw_detector = get_draw_detector()
            except ImportError:
                log.warning("Draw detector not available")
        return self._draw_detector

    def calibrate_prediction(
        self,
        home_team: str,
        away_team: str,
        raw_probs: Dict[str, float],
        features: Dict = None,
    ) -> Dict:
        """Apply full calibration pipeline to a prediction.

        Pipeline:
        1. Draw detection adjustment (the draw detector, a model with its own gate)
        2. Confidence classification
        """
        # No bias correction here. Until 2026-12-05 two sat in this place: a
        # table of typed home/away scaling factors (already off), and a "live
        # bias" read from the dashboard's fair-odds ledger that took 5 points off
        # every home win: 126 settled rows, 60 of them Premier League, the whole
        # home bias from May (-17pp on 40 rows; Serie A rows -0.7pp), fitted on
        # the models replaced that day. Walk-forward on its own ledger it made
        # the log-loss worse (+0.0054, z +0.2). A bias is the trainer's to fix,
        # in the model and through its gate.
        calibrated = raw_probs.copy()

        # Draw detection adjustment
        draw_analysis = None
        if self.draw_detector:
            calibrated, draw_analysis = self.draw_detector.adjust_ensemble_probs(
                home_team, away_team, calibrated, features
            )

        prob_H = calibrated["prob_H"]
        prob_D = calibrated["prob_D"]
        prob_A = calibrated["prob_A"]

        # Determine prediction by highest probability (no threshold overrides).
        # The old logic had an asymmetric elif chain that systematically
        # suppressed DRAW predictions: AWAY only needed >=, DRAW needed strict >,
        # and HOME needed to beat a dynamic threshold. Now all outcomes compete
        # equally on pure probability.
        if prob_H >= prob_D and prob_H >= prob_A:
            predicted = "HOME"
        elif prob_A >= prob_D:
            predicted = "AWAY"
        else:
            predicted = "DRAW"

        # The draw-candidate PICK override was deleted 2026-09-07, after being
        # measured for the first time. It flipped the pick to DRAW whenever the
        # detector fired and draw sat within 3pp of the leader. No pick-level
        # measurement ever backed it: the cross-validation cited in
        # draw_detection.py (avg LL 0.9471->0.9452) scores adjust_ensemble_probs
        # by LOG-LOSS, which is blind to a pick flip.
        #
        # Replay on 1,520 held-out walk-forward rows (data/models/serie_a/
        # cv_predictions.parquet, 2022-23..2025-26): the detector fires on 56,
        # but the probability boost in Step 3 ALREADY makes DRAW the argmax on
        # 51 of them. The override changed the pick on 5 matches in four seasons
        # and went 2/5, where plain argmax also went 2/5 — net zero, and overall
        # accuracy identical at 56.513% either way. It also reintroduced exactly
        # the asymmetry the comment above records removing, and it is what made
        # archived rows self-contradictory (fixed in c900a7b).
        #
        # The VALIDATED half — the prob_D boost in adjust_ensemble_probs — is
        # untouched and still does all the work. Do not re-add a pick-level
        # override without a pick-level measurement.

        # The confidence IS the picked outcome's probability, never the
        # leader's. With the override gone these are the same number on every
        # row, and the indexed form is kept deliberately: it is the invariant,
        # so any future rule that picks something other than the argmax cannot
        # silently reintroduce the contradiction it fixed (archived Bologna v
        # Udinese 2026-02-23: pick DRAW, confidence 0.4016 = home).
        # classify_prediction() reads this number to set confidence_class /
        # recommendation / suggested_bet_size, so the wrong one sizes a bet.
        max_prob = {"HOME": prob_H, "DRAW": prob_D, "AWAY": prob_A}[predicted]

        result = {
            "predicted_outcome": predicted,
            "probabilities": {
                "home": round(prob_H, 3),
                "draw": round(prob_D, 3),
                "away": round(prob_A, 3),
            },
            "confidence": max_prob,
            "calibration_applied": True,
        }

        # Add classification
        classified = self.predictor_calibrator.classify_prediction(result)
        result.update({
            "confidence_class": classified["confidence_class"],
            "recommendation": classified["recommendation"],
            "suggested_bet_size": classified["suggested_bet_size"],
        })

        if draw_analysis:
            result["draw_analysis"] = draw_analysis

        return result


def get_calibration_pipeline(strategy: str = "default") -> CalibrationPipeline:
    """Factory function for calibration pipeline."""
    return CalibrationPipeline(strategy)


def list_strategies() -> Dict[str, Dict]:
    """List available betting strategies."""
    return {
        name: {
            "name": config["name"],
            "description": config["description"],
            "min_confidence": config["min_confidence"],
            "high_conf_threshold": config["high_conf_threshold"],
        }
        for name, config in BETTING_STRATEGIES.items()
    }


if __name__ == "__main__":
    # Test calibration
    print("Available betting strategies:")
    print("-" * 60)
    for name, info in list_strategies().items():
        print(f"\n{name}: {info['name']}")
        print(f"  {info['description']}")
        print(f"  Min confidence: {info['min_confidence']:.1%}")
        print(f"  High-conf threshold: {info['high_conf_threshold']:.1%}")

    print("\n" + "=" * 60)
    print("Testing calibration pipeline...")

    pipeline = get_calibration_pipeline("selective")

    # Test case: Home-biased prediction
    raw_probs = {"prob_H": 0.52, "prob_D": 0.25, "prob_A": 0.23}
    features = {"home_elo": 1520, "away_elo": 1500, "elo_diff": 20}

    result = pipeline.calibrate_prediction(
        "Roma", "Lazio",  # Derby
        raw_probs,
        features
    )

    print(f"\nRoma vs Lazio (Derby)")
    print(f"Raw probs: H={raw_probs['prob_H']:.1%} D={raw_probs['prob_D']:.1%} A={raw_probs['prob_A']:.1%}")
    print(f"Calibrated: H={result['probabilities']['home']:.1%} D={result['probabilities']['draw']:.1%} A={result['probabilities']['away']:.1%}")
    print(f"Prediction: {result['predicted_outcome']}")
    print(f"Confidence: {result['confidence']:.1%} ({result['confidence_class']})")
    print(f"Recommendation: {result['recommendation']}")
    if result.get("draw_analysis"):
        print(f"Draw score: {result['draw_analysis']['draw_score']:.2f}")
