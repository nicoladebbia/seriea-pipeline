"""Probability calibration: isotonic regression + temperature scaling.

Raw GBM probabilities are often overconfident. This module provides:
  - Isotonic regression (per-class, non-parametric)
  - Temperature scaling (single parameter, more robust with small samples)
  - Auto-selection: pick whichever method produces lower ECE on validation
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from config.settings import MODELS_DIR
from ml.config import (
    LABEL_MAP,
    N_CLASSES,
    CalibrationConfig,
    ValidationConfig,
    drop_meta,
)

log = logging.getLogger(__name__)


class ProbabilityCalibrator:
    """Per-class isotonic regression calibrator.

    Trains N_CLASSES isotonic regressors (one per class) mapping raw P(class)
    to calibrated P(class), then renormalizes so they sum to 1.
    """

    def __init__(self, config: CalibrationConfig | None = None):
        self.config = config or CalibrationConfig()
        self.calibrators: list[IsotonicRegression] = []
        self.fitted = False

    # Minimum samples required for calibration to be reliable
    MIN_CALIBRATION_SAMPLES = 200

    def fit(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray,
        validate: bool = True,
        validation_fraction: float = 0.3,
    ) -> "ProbabilityCalibrator":
        """Fit isotonic regressors on validation predictions.

        y_true: Series with values 'H', 'D', 'A'
        y_proba: (n, N_CLASSES) array of raw probabilities
        validate: if True, use a held-out split to check that calibration
                  actually improves ECE; fall back to identity if it worsens.
        validation_fraction: fraction of data held out for validation (only
                  used when validate=True).
        """
        n_samples = len(y_true)

        # Minimum sample guard
        if n_samples < self.MIN_CALIBRATION_SAMPLES:
            log.warning(
                "Only %d OOF samples (<%d minimum) — skipping calibration (identity passthrough)",
                n_samples, self.MIN_CALIBRATION_SAMPLES,
            )
            self.calibrators = []
            self.fitted = False
            return self

        y_int = y_true.map(LABEL_MAP).values
        n_classes = y_proba.shape[1]

        if validate:
            # Chronological split: fit on first portion, validate on last portion.
            # This avoids the in-sample bias of validating on the same data we
            # fit isotonic regression on.
            split_idx = int(n_samples * (1.0 - validation_fraction))
            # Need enough in each split
            if split_idx < 50 or (n_samples - split_idx) < 50:
                validate = False  # too small to split, skip validation
            else:
                cal_y_int = y_int[:split_idx]
                cal_proba = y_proba[:split_idx]
                val_y_int = y_int[split_idx:]
                val_proba = y_proba[split_idx:]

        if validate:
            # Fit on calibration split
            self.calibrators = []
            for cls_idx in range(n_classes):
                binary_true = (cal_y_int == cls_idx).astype(float)
                raw_prob = cal_proba[:, cls_idx]
                ir = IsotonicRegression(
                    y_min=self.config.y_min,
                    y_max=self.config.y_max,
                    out_of_bounds="clip",
                )
                ir.fit(raw_prob, binary_true)
                self.calibrators.append(ir)
            self.fitted = True

            # Validate on held-out split
            from ml.evaluation import expected_calibration_error
            ece_before = expected_calibration_error(val_y_int, val_proba)
            calibrated_val = self.calibrate(val_proba)
            ece_after = expected_calibration_error(val_y_int, calibrated_val)

            if ece_after > ece_before * 1.05:  # 5% tolerance
                log.warning(
                    "Calibration worsened ECE on held-out data (%.4f -> %.4f) — using identity passthrough",
                    ece_before, ece_after,
                )
                self.calibrators = []
                self.fitted = False
                return self

            log.info(
                "Calibration validated on held-out data: ECE %.4f -> %.4f (%.1f%% reduction)",
                ece_before, ece_after,
                100 * (1 - ece_after / ece_before) if ece_before > 0 else 0,
            )
            # Validation passed — refit on ALL OOF data for better isotonic fit.
            # This is valid: OOF predictions are out-of-fold by construction,
            # so refitting isotonic on all of them doesn't leak information.
            # The validation check above confirmed calibration helps.
            self.calibrators = []
            for cls_idx in range(n_classes):
                binary_true = (y_int == cls_idx).astype(float)
                raw_prob = y_proba[:, cls_idx]
                ir = IsotonicRegression(
                    y_min=self.config.y_min,
                    y_max=self.config.y_max,
                    out_of_bounds="clip",
                )
                ir.fit(raw_prob, binary_true)
                self.calibrators.append(ir)
            self.fitted = True
        else:
            # No validation — just fit directly
            self.calibrators = []
            for cls_idx in range(n_classes):
                binary_true = (y_int == cls_idx).astype(float)
                raw_prob = y_proba[:, cls_idx]
                ir = IsotonicRegression(
                    y_min=self.config.y_min,
                    y_max=self.config.y_max,
                    out_of_bounds="clip",
                )
                ir.fit(raw_prob, binary_true)
                self.calibrators.append(ir)
            self.fitted = True

        log.info("Calibrator fitted on %d samples", n_samples)
        return self

    def calibrate(self, y_proba: np.ndarray) -> np.ndarray:
        """Apply calibration to raw probabilities.

        Returns (n, N_CLASSES) array of calibrated probabilities that sum to 1.
        If calibration was skipped or worsened metrics, returns input unchanged.
        """
        if not self.fitted or not self.calibrators:
            return y_proba

        calibrated = np.zeros_like(y_proba)
        for cls_idx, ir in enumerate(self.calibrators):
            calibrated[:, cls_idx] = ir.predict(y_proba[:, cls_idx])

        # Renormalize rows to sum to 1
        row_sums = calibrated.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, self.config.min_row_sum)
        calibrated = calibrated / row_sums

        return calibrated

    def save(self, variant: str, model_type: str) -> Path:
        """Save calibrator to disk."""
        save_dir = MODELS_DIR / variant
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / f"{model_type}_calibrator.pkl"
        with open(path, "wb") as f:
            pickle.dump(self.calibrators, f)
        log.info("Saved calibrator to %s", path)
        return path

    def load(self, variant: str, model_type: str) -> "ProbabilityCalibrator":
        """Load calibrator from disk."""
        path = MODELS_DIR / variant / f"{model_type}_calibrator.pkl"
        if not path.exists():
            raise FileNotFoundError(f"No calibrator at {path}")
        with open(path, "rb") as f:
            self.calibrators = pickle.load(f)
        self.fitted = True
        log.info("Loaded calibrator from %s", path)
        return self


class TemperatureScaler:
    """Single-parameter temperature scaling for multiclass calibration.

    Divides logits by temperature T before softmax. T < 1.0 sharpens
    predictions (increases confidence), T > 1.0 smooths them.

    More robust than isotonic with small calibration sets (~380 per class)
    because it has only 1 parameter vs isotonic's non-parametric fit.
    """

    def __init__(self, config: CalibrationConfig | None = None):
        self.config = config or CalibrationConfig()
        self.temperature: float = self.config.temperature
        self.fitted = False

    def fit(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray,
    ) -> "TemperatureScaler":
        """Optimize temperature on validation data to minimize log loss.

        y_true: Series with values 'H', 'D', 'A'
        y_proba: (n, N_CLASSES) array of raw probabilities
        """
        y_int = y_true.map(LABEL_MAP).values
        n_samples = len(y_int)

        if n_samples < 50:
            log.warning("Too few samples (%d) for temperature scaling", n_samples)
            self.temperature = 1.0
            self.fitted = False
            return self

        def neg_log_loss(T: float) -> float:
            scaled = self._apply_temperature(y_proba, T)
            # Clip for numerical stability
            scaled = np.clip(scaled, 1e-7, 1 - 1e-7)
            # Compute log loss
            log_probs = np.log(scaled[np.arange(n_samples), y_int])
            return -np.mean(log_probs)

        result = minimize_scalar(neg_log_loss, bounds=(0.3, 3.0), method="bounded")
        self.temperature = round(float(result.x), 4)
        self.fitted = True

        log.info(
            "Temperature scaling: optimal T=%.4f (log_loss %.4f -> %.4f)",
            self.temperature, neg_log_loss(1.0), result.fun,
        )
        return self

    def calibrate(self, y_proba: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to raw probabilities."""
        if not self.fitted:
            return y_proba
        return self._apply_temperature(y_proba, self.temperature)

    def _apply_temperature(self, y_proba: np.ndarray, T: float) -> np.ndarray:
        """Scale logits by temperature and apply softmax."""
        # Convert probabilities to logits
        proba_clipped = np.clip(y_proba, 1e-7, 1 - 1e-7)
        logits = np.log(proba_clipped)

        # Scale by temperature
        scaled_logits = logits / T

        # Softmax
        exp_logits = np.exp(scaled_logits - scaled_logits.max(axis=1, keepdims=True))
        calibrated = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        return calibrated


class PerClassTemperatureScaler:
    """Per-class temperature scaling to fix class-specific miscalibration.

    Different classes can have different calibration issues:
    - Draws are systematically overestimated (+4-8pp)
    - Home predictions are underconfident at high probabilities

    Per-class T allows fixing each independently.
    """

    def __init__(self, config: CalibrationConfig | None = None):
        self.config = config or CalibrationConfig()
        self.temperatures: list[float] = [1.0] * N_CLASSES  # H, D, A
        self.fitted = False

    def fit(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray,
    ) -> "PerClassTemperatureScaler":
        """Optimize per-class temperatures to minimize log loss."""
        from scipy.optimize import minimize

        y_int = y_true.map(LABEL_MAP).values
        n = len(y_int)

        if n < 100:
            self.fitted = False
            return self

        def neg_log_loss(temps: np.ndarray) -> float:
            scaled = self._apply(y_proba, temps)
            scaled = np.clip(scaled, 1e-7, 1 - 1e-7)
            log_probs = np.log(scaled[np.arange(n), y_int])
            return -np.mean(log_probs)

        result = minimize(neg_log_loss, x0=[1.0, 1.0, 1.0],
                          bounds=[(0.3, 3.0)] * N_CLASSES, method="L-BFGS-B")
        self.temperatures = [round(float(t), 4) for t in result.x]
        self.fitted = True

        log.info(
            "Per-class temperature scaling: T_H=%.3f, T_D=%.3f, T_A=%.3f (loss %.4f -> %.4f)",
            *self.temperatures, neg_log_loss([1.0, 1.0, 1.0]), result.fun,
        )
        return self

    def calibrate(self, y_proba: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return y_proba
        return self._apply(y_proba, self.temperatures)

    def _apply(self, y_proba: np.ndarray, temps: list | np.ndarray) -> np.ndarray:
        proba_clipped = np.clip(y_proba, 1e-7, 1 - 1e-7)
        logits = np.log(proba_clipped)
        # Scale each class by its own temperature
        for i in range(N_CLASSES):
            logits[:, i] /= temps[i]
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)


class AutoCalibrator:
    """Auto-select the best calibration method on validation data.

    Compares isotonic, temperature scaling, and per-class temperature scaling.
    Picks whichever produces lowest ECE on a held-out chronological split.
    """

    def __init__(self, config: CalibrationConfig | None = None):
        self.config = config or CalibrationConfig()
        self._isotonic = ProbabilityCalibrator(self.config)
        self._temperature = TemperatureScaler(self.config)
        self._per_class_temp = PerClassTemperatureScaler(self.config)
        self._chosen = None
        self.method_used: str = "none"
        self.fitted = False

    def fit(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray,
        validation_fraction: float = 0.3,
    ) -> "AutoCalibrator":
        """Fit all methods and pick the best one based on validation ECE."""
        from ml.evaluation import expected_calibration_error

        n = len(y_true)
        split_idx = int(n * (1.0 - validation_fraction))

        if split_idx < 100 or (n - split_idx) < 50:
            self._temperature.fit(y_true, y_proba)
            self._chosen = self._temperature
            self.method_used = "temperature"
            self.fitted = True
            return self

        y_true_cal, y_true_val = y_true.iloc[:split_idx], y_true.iloc[split_idx:]
        y_proba_cal, y_proba_val = y_proba[:split_idx], y_proba[split_idx:]
        y_val_int = y_true_val.map(LABEL_MAP).values

        ece_raw = expected_calibration_error(y_val_int, y_proba_val)

        # Fit all candidates on calibration split
        candidates = {}

        # 1. Isotonic
        iso = ProbabilityCalibrator(self.config)
        iso.fit(y_true_cal, y_proba_cal, validate=False)
        candidates["isotonic"] = (iso, expected_calibration_error(y_val_int, iso.calibrate(y_proba_val)))

        # 2. Temperature scaling
        temp = TemperatureScaler(self.config)
        temp.fit(y_true_cal, y_proba_cal)
        candidates["temperature"] = (temp, expected_calibration_error(y_val_int, temp.calibrate(y_proba_val)))

        # 3. Per-class temperature scaling (fixes draw overestimation)
        pct = PerClassTemperatureScaler(self.config)
        pct.fit(y_true_cal, y_proba_cal)
        if pct.fitted:
            candidates["per_class_temp"] = (pct, expected_calibration_error(y_val_int, pct.calibrate(y_proba_val)))

        # Log comparison
        log.info("Calibration comparison — ECE: raw=%.4f %s",
                 ece_raw,
                 " | ".join(f"{name}={ece:.4f}" for name, (_, ece) in candidates.items()))

        # Pick best method that improves over raw
        best_name, (best_cal, best_ece) = min(candidates.items(), key=lambda x: x[1][1])

        if best_ece < ece_raw * 1.05:
            # Winner — refit on ALL data
            if best_name == "isotonic":
                self._isotonic.fit(y_true, y_proba, validate=False)
                self._chosen = self._isotonic
            elif best_name == "temperature":
                self._temperature.fit(y_true, y_proba)
                self._chosen = self._temperature
            elif best_name == "per_class_temp":
                self._per_class_temp.fit(y_true, y_proba)
                self._chosen = self._per_class_temp
            self.method_used = best_name
            self.fitted = True
            log.info("Auto-calibration selected: %s (ECE %.4f → %.4f)", best_name, ece_raw, best_ece)
        else:
            log.warning("All calibration methods worsened ECE — identity passthrough")
            self._chosen = None
            self.method_used = "none"
            self.fitted = False

        return self

    def calibrate(self, y_proba: np.ndarray) -> np.ndarray:
        """Apply the chosen calibration method."""
        if self._chosen is None:
            return y_proba
        return self._chosen.calibrate(y_proba)

    @property
    def calibrators(self) -> list:
        """Compatibility: return isotonic calibrators if that's the chosen method."""
        if isinstance(self._chosen, ProbabilityCalibrator):
            return self._chosen.calibrators
        return []

    def save(self, variant: str, model_type: str) -> Path:
        """Save the chosen calibrator to disk."""
        save_dir = MODELS_DIR / variant
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / f"{model_type}_calibrator.pkl"
        with open(path, "wb") as f:
            pickle.dump({
                "method": self.method_used,
                "isotonic": self._isotonic.calibrators if self._isotonic.fitted else [],
                "temperature": self._temperature.temperature if self._temperature.fitted else 1.0,
                "per_class_temps": self._per_class_temp.temperatures if self._per_class_temp.fitted else [1.0] * N_CLASSES,
                "config": self.config,
            }, f)
        log.info("Saved auto-calibrator (%s) to %s", self.method_used, path)
        return path

    def load(self, variant: str, model_type: str) -> "AutoCalibrator":
        """Load calibrator from disk."""
        path = MODELS_DIR / variant / f"{model_type}_calibrator.pkl"
        if not path.exists():
            raise FileNotFoundError(f"No calibrator at {path}")
        with open(path, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, list):
            # Legacy format: list of isotonic regressors
            self._isotonic.calibrators = data
            self._isotonic.fitted = True
            self._chosen = self._isotonic
            self.method_used = "isotonic"
        elif isinstance(data, dict):
            method = data.get("method", "isotonic")
            if method == "isotonic":
                self._isotonic.calibrators = data.get("isotonic", [])
                self._isotonic.fitted = bool(self._isotonic.calibrators)
                self._chosen = self._isotonic
            elif method == "temperature":
                self._temperature.temperature = data.get("temperature", 1.0)
                self._temperature.fitted = True
                self._chosen = self._temperature
            elif method == "per_class_temp":
                temps = data.get("per_class_temps", [1.0] * N_CLASSES)
                self._per_class_temp.temperatures = temps
                self._per_class_temp.fitted = True
                self._chosen = self._per_class_temp
            self.method_used = method

        self.fitted = self._chosen is not None
        log.info("Loaded auto-calibrator (%s) from %s", self.method_used, path)
        return self


# ---------------------------------------------------------------------------
# Class-bias correction: what the 1X2 model is served through
# ---------------------------------------------------------------------------
# The 1X2 trainer weights the classes so that draws are found (draw recall), and
# the raw model's probabilities carry that weighting: measured walk-forward on
# 2026-12-05 over 1,274 matches it said home 32.3% / draw 35.1% / away 32.5%
# where the matches went 41.0 / 26.9 / 32.1. Until that day the engine served it
# through three isotonic curves fitted on ONE season (380 matches), a step
# function with a bottom step of exactly 0: an away win at 0.000 in three of that
# week's sixteen fixtures, a 0 on some outcome in 96 of the 1,274 walk-forward
# matches (the outcome happened in 16), log-loss 1.386 against 1.001 raw (z +3.8).
# The release gate scored the raw model, so neither number was what was served.
#
# The correction here is two numbers: a constant added to the draw's and the
# away win's log-probability (the home win is the reference), fitted on earlier
# folds only. Same matches: log-loss 0.980 (z -3.4 against raw), better in every
# fold, accuracy 51.3% -> 53.5%, and a probability can never become 0 or 1.
# The trainer measures it again at every retrain and ships it only while it
# beats the raw model by CLASS_BIAS_Z on the walk-forward.
CLASS_BIAS_Z = 2.5
CLASS_BIAS_MIN_FIT = 200  # matches behind a fitted bias, and behind the verdict on it (one gate fold)


def apply_class_bias(proba, bias) -> np.ndarray:
    """softmax(log p + bias). ``proba`` is one row or many, classes H, D, A."""
    p = np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0)
    z = np.log(p) + np.asarray(bias, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _match_log_loss(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(proba, dtype=float), 1e-15, 1.0)
    return -np.log(p[np.arange(len(y)), np.asarray(y, dtype=int)])


def fit_class_bias(y, proba) -> list[float]:
    """[0, b_draw, b_away] minimising the multinomial log-loss of
    ``apply_class_bias(proba, bias)`` against ``y`` (0 = H, 1 = D, 2 = A)."""
    from scipy.optimize import minimize

    y = np.asarray(y, dtype=int)
    proba = np.asarray(proba, dtype=float)
    hit = np.eye(N_CLASSES)[y]

    def loss(theta):
        q = apply_class_bias(proba, [0.0, theta[0], theta[1]])
        return float(_match_log_loss(y, q).mean()), (q - hit)[:, 1:].mean(axis=0)

    fitted = minimize(loss, x0=np.zeros(2), jac=True, method="BFGS")
    return [0.0, round(float(fitted.x[0]), 4), round(float(fitted.x[1]), 4)]


def _paired(diff: np.ndarray) -> tuple[float, float | None]:
    """(mean, z) of per-match differences; no z on fewer than two or on no spread."""
    spread = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return float(diff.mean()), (float(diff.mean() / (spread / np.sqrt(len(diff)))) if spread > 0 else None)


def class_bias_walk_forward(folds: list[dict]) -> dict:
    """Score the class-bias correction walk-forward and say whether it ships.

    ``folds``: the trainer's out-of-fold predictions in time order, each
    ``{"y": ints, "proba": raw model, "market": de-vigged price or None}``.
    A fold is corrected with the bias fitted on the folds BEFORE it (at least
    CLASS_BIAS_MIN_FIT matches), and the corrected and raw log-loss are compared
    match by match on those same rows. The bias that ships is fitted on every
    fold. ``ships`` is False (the engine serves the raw model) unless the
    correction is better by CLASS_BIAS_Z on at least CLASS_BIAS_MIN_FIT scored
    matches: the ten matches of a season that has just started decide nothing.
    """
    raw, served, labels, prices = [], [], [], []
    for k in range(1, len(folds)):
        y_fit = np.concatenate([np.asarray(f["y"], dtype=int) for f in folds[:k]])
        if len(y_fit) < CLASS_BIAS_MIN_FIT:
            continue
        bias = fit_class_bias(y_fit, np.vstack([f["proba"] for f in folds[:k]]))
        fold = folds[k]
        proba = np.asarray(fold["proba"], dtype=float)
        raw.append(proba)
        served.append(apply_class_bias(proba, bias))
        labels.append(np.asarray(fold["y"], dtype=int))
        market = fold.get("market")
        prices.append(np.full(proba.shape, np.nan) if market is None else np.asarray(market, dtype=float))

    out: dict = {"method": "class_bias", "bias": None, "ships": False, "bar_z": CLASS_BIAS_Z}
    if not labels:
        out["reason"] = f"no fold has {CLASS_BIAS_MIN_FIT} out-of-fold matches before it: nothing to measure a correction on"
        return out

    y = np.concatenate(labels)
    raw_ll, served_ll = _match_log_loss(y, np.vstack(raw)), _match_log_loss(y, np.vstack(served))
    diff, z = _paired(served_ll - raw_ll)
    out["walk_forward"] = {
        "n": int(len(y)),
        "folds": len(labels),
        "log_loss_raw": round(float(raw_ll.mean()), 4),
        "log_loss_served": round(float(served_ll.mean()), 4),
        "served_vs_raw": round(diff, 4),
        "served_vs_raw_z": None if z is None else round(z, 2),
        "accuracy_raw": round(float((np.vstack(raw).argmax(axis=1) == y).mean()), 4),
        "accuracy_served": round(float((np.vstack(served).argmax(axis=1) == y).mean()), 4),
    }
    price = np.vstack(prices)
    priced = np.isfinite(price).all(axis=1)
    if priced.sum() >= CLASS_BIAS_MIN_FIT:
        market_ll = _match_log_loss(y[priced], price[priced])
        gap, gap_z = _paired(served_ll[priced] - market_ll)
        out["walk_forward"]["vs_market"] = {
            "n": int(priced.sum()),
            "log_loss_served": round(float(served_ll[priced].mean()), 4),
            "log_loss_market": round(float(market_ll.mean()), 4),
            "served_vs_market": round(gap, 4),
            "served_vs_market_z": None if gap_z is None else round(gap_z, 2),
        }

    all_y = np.concatenate([np.asarray(f["y"], dtype=int) for f in folds])
    out["bias"] = fit_class_bias(all_y, np.vstack([f["proba"] for f in folds]))
    out["n_fit"] = int(len(all_y))
    if len(y) < CLASS_BIAS_MIN_FIT:
        out["reason"] = (
            f"scored on {len(y)} walk-forward matches, under the {CLASS_BIAS_MIN_FIT} a verdict needs: "
            "the raw model is served"
        )
        return out
    out["ships"] = bool(z is not None and z <= -CLASS_BIAS_Z)
    out["reason"] = (
        f"better than the raw model on {len(y)} walk-forward matches (z {z:+.2f})"
        if out["ships"]
        else f"not better than the raw model by z {CLASS_BIAS_Z} on {len(y)} walk-forward matches "
        f"(z {'n/a' if z is None else format(z, '+.2f')}): the raw model is served"
    )
    return out


def served_class_bias(metadata: dict | None) -> list[float] | None:
    """The bias the engine applies: the metadata's, and only while it ships."""
    block = (metadata or {}).get("calibration") or {}
    bias = block.get("bias")
    if block.get("method") == "class_bias" and block.get("ships") and isinstance(bias, list) and len(bias) == N_CLASSES:
        return [float(b) for b in bias]
    return None


# ---------------------------------------------------------------------------
# The xG regressors' goal shift
# ---------------------------------------------------------------------------
# The engine took 0.09 off every home xG and 0.04 off every away xG, constants
# "cross-validated on 2022-2025" on regressors that read the bookmaker's prices
# and have since been replaced. Measured 2026-12-05 on the present regressors'
# own 1,654 walk-forward matches: they do run high (home +0.145, away +0.063
# goals), and a shift fitted on EARLIER folds only improves the Poisson deviance
# by 0.018 a match, z -2.38 on 1,274 matches: short of the bar every other
# correction here must clear, and worse in the season being played (3.08 goals
# a match after 2.43). So the shift is measured by the trainer at every retrain,
# written beside the models, and applied only while it ships; the constants are
# gone. A lasting bias belongs in the regressors' frame, through their gate.
GOAL_SHIFT_Z = 2.5
GOAL_SHIFT_MIN_FIT = 200  # matches behind a fitted shift, and behind the verdict on it
XG_FLOOR = 0.3            # the engine's own clip: an expected-goals number is never below it
XG_CEIL = 4.0


def poisson_deviance(goals, expected) -> np.ndarray:
    """Per-row Poisson deviance of ``goals`` under the mean ``expected``."""
    y = np.asarray(goals, dtype=float)
    mu = np.clip(np.asarray(expected, dtype=float), 1e-6, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2.0 * (term - (y - mu))


def apply_goal_shift(expected, shift: float) -> np.ndarray:
    """The engine's arithmetic: clip to [XG_FLOOR, XG_CEIL], take the shift off, floor again."""
    clipped = np.clip(np.asarray(expected, dtype=float), XG_FLOOR, XG_CEIL)
    return np.maximum(XG_FLOOR, clipped - float(shift))


def goal_shift_walk_forward(folds: list[dict]) -> dict:
    """Score a constant shift of the regressors' output walk-forward; say whether it ships.

    ``folds``: out-of-fold predictions in time order, each ``{"pred_home",
    "pred_away", "home_goals", "away_goals"}`` (arrays). A fold is shifted by
    the mean error (predicted minus scored) of the folds BEFORE it, at least
    GOAL_SHIFT_MIN_FIT matches, and the shifted and raw deviance are compared
    match by match. ``shift`` is fitted on every fold; ``ships`` is False (the
    engine serves the regressors as they are) unless the shift is better by
    GOAL_SHIFT_Z on at least GOAL_SHIFT_MIN_FIT scored matches.
    """
    out: dict = {"method": "goal_shift", "shift": None, "ships": False, "bar_z": GOAL_SHIFT_Z}
    if not folds:
        out["reason"] = "no out-of-fold predictions: nothing to measure a shift on"
        return out

    def col(parts: list[dict], key: str) -> np.ndarray:
        return np.concatenate([np.asarray(f[key], dtype=float) for f in parts])

    raw, served = [], []
    for k in range(1, len(folds)):
        before = folds[:k]
        if len(col(before, "home_goals")) < GOAL_SHIFT_MIN_FIT:
            continue
        shift_home = float((col(before, "pred_home") - col(before, "home_goals")).mean())
        shift_away = float((col(before, "pred_away") - col(before, "away_goals")).mean())
        fold = folds[k]
        raw.append(
            poisson_deviance(fold["home_goals"], apply_goal_shift(fold["pred_home"], 0.0))
            + poisson_deviance(fold["away_goals"], apply_goal_shift(fold["pred_away"], 0.0))
        )
        served.append(
            poisson_deviance(fold["home_goals"], apply_goal_shift(fold["pred_home"], shift_home))
            + poisson_deviance(fold["away_goals"], apply_goal_shift(fold["pred_away"], shift_away))
        )

    out["shift"] = [
        round(float((col(folds, "pred_home") - col(folds, "home_goals")).mean()), 4),
        round(float((col(folds, "pred_away") - col(folds, "away_goals")).mean()), 4),
    ]
    out["n_fit"] = int(len(col(folds, "home_goals")))
    if not raw:
        out["reason"] = f"no fold has {GOAL_SHIFT_MIN_FIT} out-of-fold matches before it: the regressors are served as they are"
        return out

    raw_dev, served_dev = np.concatenate(raw), np.concatenate(served)
    diff, z = _paired(served_dev - raw_dev)
    out["walk_forward"] = {
        "n": int(len(raw_dev)),
        "folds": len(raw),
        "deviance_raw": round(float(raw_dev.mean()), 4),
        "deviance_served": round(float(served_dev.mean()), 4),
        "served_vs_raw": round(diff, 4),
        "served_vs_raw_z": None if z is None else round(z, 2),
    }
    if len(raw_dev) < GOAL_SHIFT_MIN_FIT:
        out["reason"] = (
            f"scored on {len(raw_dev)} walk-forward matches, under the {GOAL_SHIFT_MIN_FIT} a verdict needs: "
            "the regressors are served as they are"
        )
        return out
    out["ships"] = bool(z is not None and z <= -GOAL_SHIFT_Z)
    out["reason"] = (
        f"better than the regressors as they are on {len(raw_dev)} walk-forward matches (z {z:+.2f})"
        if out["ships"]
        else f"not better than the regressors as they are by z {GOAL_SHIFT_Z} on {len(raw_dev)} walk-forward matches "
        f"(z {'n/a' if z is None else format(z, '+.2f')}): they are served as they are"
    )
    return out


def served_goal_shift(metadata: dict | None) -> tuple[float, float]:
    """(home, away) goals the engine takes off the regressors' output: the
    metadata's shift, and only while it ships; otherwise nothing."""
    block = (metadata or {}).get("calibration") or {}
    shift = block.get("shift")
    if block.get("method") == "goal_shift" and block.get("ships") and isinstance(shift, list) and len(shift) == 2:
        return float(shift[0]), float(shift[1])
    return 0.0, 0.0


def fit_calibrator_from_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str,
    params: dict | None = None,
    use_sample_weights: bool = True,
) -> Tuple[ProbabilityCalibrator, Dict[str, float]]:
    """Fit a calibrator using the last walk-forward fold as calibration data.

    This avoids data leakage: we train on folds 0..N-1, predict on fold N,
    and use those predictions to fit the calibrator.

    Returns (calibrator, metrics_before_calibration).
    """
    from ml.evaluation import compute_metrics
    from ml.tuning import _build_model, _compute_sample_weights, _fit_with_early_stopping

    config = ValidationConfig()
    from ml.data import TimeSeriesSplitter
    splitter = TimeSeriesSplitter(config)
    splits = splitter.generate_splits(X["_season"])

    # Use the last fold for calibration
    train_seasons, test_seasons = splits[-1]
    train_mask = X["_season"].isin(train_seasons)
    test_mask = X["_season"].isin(test_seasons)

    X_tr = drop_meta(X[train_mask])
    y_tr = y[train_mask].map(LABEL_MAP)
    X_te = drop_meta(X[test_mask])
    y_te = y[test_mask]

    if params is None:
        from ml.config import ModelConfig
        cfg = ModelConfig()
        params = cfg.xgb_params if model_type == "xgboost" else cfg.lgb_params

    model = _build_model(model_type, params)
    cal_seasons = X[train_mask]["_season"] if "_season" in X.columns else None
    sw = _compute_sample_weights(y[train_mask], seasons=cal_seasons) if use_sample_weights else None
    _fit_with_early_stopping(model, X_tr, y_tr, model_type, sample_weight=sw)
    y_proba_raw = model.predict_proba(X_te)

    raw_metrics = compute_metrics(y_te, y_proba_raw)

    calibrator = ProbabilityCalibrator()
    calibrator.fit(y_te, y_proba_raw)

    # Show improvement
    y_proba_cal = calibrator.calibrate(y_proba_raw)
    cal_metrics = compute_metrics(y_te, y_proba_cal)

    log.info(
        "Calibration effect on last fold: log_loss %.4f -> %.4f, brier %.4f -> %.4f",
        raw_metrics["log_loss"], cal_metrics["log_loss"],
        raw_metrics["brier_score"], cal_metrics["brier_score"],
    )

    return calibrator, raw_metrics
