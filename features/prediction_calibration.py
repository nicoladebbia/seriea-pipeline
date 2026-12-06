#!/usr/bin/env python3
"""Prediction Calibration Module - Phase 2.2 & 2.3

Implements:
- Confidence filtering (reject low-quality predictions)
- Betting strategy profiles (selectable weight configurations)
- The pick and its confidence class (no shift of any kind: see CalibrationPipeline)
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

    def calibrate_prediction(
        self,
        home_team: str,
        away_team: str,
        raw_probs: Dict[str, float],
        features: Dict = None,
    ) -> Dict:
        """The pick and its confidence class. The probabilities come back as given.

        ``home_team`` / ``away_team`` / ``features`` are kept for the callers;
        nothing here reads them any more.
        """
        # Nothing is moved here. Until 2026-12-05 three things were:
        # (1) a table of typed home/away scaling factors (already off);
        # (2) a "live bias" read from the dashboard's fair-odds ledger that took
        #     5 points off every home win: 126 settled rows, 60 of them Premier
        #     League, the whole home bias from May, fitted on models since
        #     replaced; walk-forward on its own ledger it made the log-loss
        #     worse (+0.0054, z +0.2);
        # (3) a typed score of "draw indicators" (derby 0.15, tight Elo 0.15,
        #     head-to-head draws 0.20 ...) that added up to 15 points to the
        #     draw when it crossed 0.35 on four indicators. Its thresholds were
        #     chosen on the two seasons they were then scored on and its team
        #     draw rates were taken over all history, later matches included.
        #     Even so, on the 1X2 model's own 1,274 walk-forward matches it was
        #     -0.0019 log-loss, z -1.8: short of the 2.5 everything else that
        #     moves a served number must clear.
        # A bias or a draw signal is the trainer's: in the model's frame and
        # through its gate.
        prob_H = raw_probs["prob_H"]
        prob_D = raw_probs["prob_D"]
        prob_A = raw_probs["prob_A"]

        # Determine prediction by highest probability (no threshold overrides).
        # The old logic had an asymmetric elif chain that systematically
        # suppressed DRAW predictions: AWAY only needed >=, DRAW needed strict >,
        # and HOME needed to beat a dynamic threshold. Now all outcomes compete
        # equally on pure probability. (A draw-candidate PICK override that
        # flipped the pick to DRAW within 3pp of the leader was deleted
        # 2026-09-07: 5 flips in four seasons, 2 right, where the argmax was
        # also right on 2. Do not add a pick-level rule without a pick-level
        # measurement.)
        if prob_H >= prob_D and prob_H >= prob_A:
            predicted = "HOME"
        elif prob_A >= prob_D:
            predicted = "AWAY"
        else:
            predicted = "DRAW"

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
