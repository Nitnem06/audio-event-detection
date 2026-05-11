"""
Two-Stage Cascade Detector.

Stage 1: Energy Gate   — rule-based, eliminates ~70% of windows instantly
Stage 2: SVM Classifier — trained on MFCC features, < 1MB model

Why SVM over a neural net?
  - RBF-SVM generalizes well from small sample sizes (Vapnik's maximal margin)
  - No GPU required, <1ms inference per window
  - Model file < 500KB (fits comfortably under 10MB limit)
  - Probability outputs via Platt scaling for threshold tuning
"""

import numpy as np
import joblib
from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils.class_weight import compute_class_weight
from typing import List, Tuple, Optional
from src.utils import get_logger

logger = get_logger(__name__)

MODEL_PATH = "models/detector.joblib"


class CascadeDetector:
    """
    Production-grade two-stage event detector.
    Designed for edge deployment: fast, tiny, interpretable.
    """

    def __init__(self, config: dict):
        self.config = config
        self.energy_threshold = None        # Set after fitting
        self.pipeline: Optional[Pipeline] = None
        self.classifier_threshold: float = config["detection"]["classifier_threshold"]
        self.is_fitted = False

    # ──────────────────────────────────────────
    # STAGE 1: Energy Gate
    # ──────────────────────────────────────────
    def fit_energy_gate(self, rms_envelope: np.ndarray) -> None:
        """Set energy threshold from global signal statistics."""
        percentile = self.config["detection"]["energy_threshold_percentile"]
        self.energy_threshold = np.percentile(rms_envelope, percentile)
        logger.info(f"Energy gate threshold: {self.energy_threshold:.6f} "
                    f"(p{percentile})")

    def energy_gate(self, rms_values: np.ndarray) -> np.ndarray:
        """Return boolean mask: True = window passes gate."""
        if self.energy_threshold is None:
            raise RuntimeError("Call fit_energy_gate first.")
        return rms_values > self.energy_threshold

    # ──────────────────────────────────────────
    # STAGE 2: SVM Classifier
    # ──────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Train SVM classifier.
        X: [n_samples, n_features]
        y: [n_samples] — binary (1=event, 0=background)
        Returns: cross-validation metrics dict
        """
        logger.info(f"Training on {y.sum()} positives / {(1-y).sum()} negatives")

        # Class weights handle imbalance — no oversampling artifacts
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1]),
            y=y
        )
        weight_dict = {0: class_weights[0], 1: class_weights[1]}

        svm = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight=weight_dict,
            probability=False,      # CalibratedClassifierCV handles this
            random_state=42,
        )

        # Platt scaling for calibrated probabilities
        calibrated_svm = CalibratedClassifierCV(svm, cv=3, method="sigmoid")

        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),       # Zero-mean, unit variance
            ("classifier", calibrated_svm),
        ])

        # Cross-validation with F1 (correct metric for imbalanced data)
        cv = StratifiedKFold(
            n_splits=self.config["training"]["cv_folds"],
            shuffle=True,
            random_state=42
        )
        cv_f1 = cross_val_score(self.pipeline, X, y, cv=cv,
                                 scoring="f1", n_jobs=-1)
        cv_auc = cross_val_score(self.pipeline, X, y, cv=cv,
                                  scoring="roc_auc", n_jobs=-1)

        metrics = {
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "cv_auc_mean": float(cv_auc.mean()),
            "cv_auc_std": float(cv_auc.std()),
        }
        logger.info(f"CV F1: {cv_f1.mean():.3f} ± {cv_f1.std():.3f} | "
                    f"AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")

        self.pipeline.fit(X, y)
        self.is_fitted = True
        return metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of event class."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        return self.pipeline.predict_proba(X)[:, 1]

    def optimize_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Find optimal classification threshold via F1 sweep."""
        from sklearn.metrics import f1_score
        probs = self.predict_proba(X_val)
        best_f1, best_thresh = 0, 0.5
        for thresh in np.arange(0.1, 0.95, 0.05):
            preds = (probs >= thresh).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_thresh = f1, thresh
        self.classifier_threshold = best_thresh
        logger.info(f"Optimal threshold: {best_thresh:.2f} → F1={best_f1:.3f}")
        return best_thresh

    # ──────────────────────────────────────────
    # FULL CASCADE INFERENCE
    # ──────────────────────────────────────────
    def detect(self, features: np.ndarray, timestamps: np.ndarray,
                rms_per_window: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run full cascade detection.
        Returns: (detected_timestamps, confidence_scores)
        """
        # Stage 1: Energy gate (skip if no RMS provided)
        if rms_per_window is not None and self.energy_threshold is not None:
            gate_mask = self.energy_gate(rms_per_window)
            candidate_idx = np.where(gate_mask)[0]
            logger.info(f"Energy gate: {gate_mask.sum()}/{len(gate_mask)} "
                        f"windows pass ({100*gate_mask.mean():.1f}%)")
        else:
            candidate_idx = np.arange(len(features))

        if len(candidate_idx) == 0:
            return np.array([]), np.array([])

        # Stage 2: SVM on candidates
        X_candidates = features[candidate_idx]
        probs = self.predict_proba(X_candidates)
        event_mask = probs >= self.classifier_threshold

        detected_timestamps = timestamps[candidate_idx[event_mask]]
        confidence_scores = probs[event_mask]

        logger.info(f"SVM: {event_mask.sum()} events detected from "
                    f"{len(candidate_idx)} candidates")
        return detected_timestamps, confidence_scores

    # ──────────────────────────────────────────
    # SAVE / LOAD (edge deployment)
    # ──────────────────────────────────────────
    def save(self, path: str = MODEL_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "pipeline": self.pipeline,
            "energy_threshold": self.energy_threshold,
            "classifier_threshold": self.classifier_threshold,
            "config": self.config,
        }
        joblib.dump(state, path, compress=3)
        size_mb = Path(path).stat().st_size / 1e6
        logger.info(f"Model saved → {path} | Size: {size_mb:.3f} MB")
        assert size_mb < 10.0, f"Model too large: {size_mb:.2f} MB"

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "CascadeDetector":
        state = joblib.load(path)
        obj = cls(state["config"])
        obj.pipeline = state["pipeline"]
        obj.energy_threshold = state["energy_threshold"]
        obj.classifier_threshold = state["classifier_threshold"]
        obj.is_fitted = True
        logger.info(f"Model loaded from {path}")
        return obj