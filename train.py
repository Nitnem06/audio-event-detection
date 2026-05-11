"""
Training script.

Workflow:
  1. Load audio → preprocess
  2. Extract sliding-window features
  3. Label windows using ground_truth.json (positive/negative)
  4. Oversample positives via context expansion
  5. Train cascade detector
  6. Optimize decision threshold
  7. Evaluate and save model
"""

import numpy as np
from pathlib import Path
from src.utils import load_config, load_json, save_json, get_logger
from src.preprocessing import preprocess
from src.features import sliding_window_features, compute_energy_envelope
from src.detector import CascadeDetector
from src.evaluate import event_level_metrics, frame_level_metrics, benchmark_latency
from src.postprocessing import postprocess

logger = get_logger("train")


def label_windows(timestamps: np.ndarray, gt_events: list,
                  positive_context_sec: float = 0.25) -> np.ndarray:
    """
    Assign binary labels to each window.
    A window is POSITIVE if it overlaps with any GT event (± context).
    """
    labels = np.zeros(len(timestamps), dtype=int)
    for event in gt_events:
        gt_start = event["start"] - positive_context_sec
        gt_end = event["end"] + positive_context_sec
        for i, (start, end) in enumerate(timestamps):
            # Overlap check
            if start <= gt_end and end >= gt_start:
                labels[i] = 1
    logger.info(f"Labels: {labels.sum()} positive / {(1-labels).sum()} negative")
    return labels


def sample_negatives(X: np.ndarray, y: np.ndarray, ratio: int = 5,
                     random_state: int = 42) -> tuple:
    """
    Undersample negatives to ratio × n_positives.
    Preserves all positives — we have very few.
    """
    rng = np.random.RandomState(random_state)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    n_neg_keep = min(len(neg_idx), ratio * len(pos_idx))
    kept_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False)

    all_idx = np.concatenate([pos_idx, kept_neg])
    rng.shuffle(all_idx)
    return X[all_idx], y[all_idx]


def main():
    config = load_config()
    gt = load_json("ground_truth.json")
    gt_events = gt["events"]

    audio_path = "data/raw/ml_project.m4a"
    if not Path(audio_path).exists():
        raise FileNotFoundError(
            f"Audio not found at {audio_path}. "
            "Please place ml_project.m4a in data/raw/"
        )

    # ── Preprocessing ──────────────────────────────
    logger.info("=== PREPROCESSING ===")
    y_clean, sr = preprocess(audio_path, config)

    # ── Feature Extraction ─────────────────────────
    logger.info("=== FEATURE EXTRACTION ===")
    features, timestamps = sliding_window_features(y_clean, sr, config)
    rms, rms_times = compute_energy_envelope(y_clean, sr)

    # Align RMS to windows (take RMS at window center)
    hop_size = int(config["features"]["hop_size_sec"] * sr)
    win_size = int(config["features"]["window_size_sec"] * sr)
    rms_per_window = np.array([
        rms[min(int((i * hop_size + win_size // 2) /
                    (config["audio"]["hop_length"])), len(rms) - 1)]
        for i in range(len(timestamps))
    ])

    # ── Labeling ───────────────────────────────────
    logger.info("=== LABELING ===")
    labels = label_windows(
        timestamps, gt_events,
        positive_context_sec=config["training"]["positive_context_sec"]
    )

    if labels.sum() == 0:
        raise ValueError(
            "No positive samples found! Check your ground_truth.json timestamps "
            "match the audio duration."
        )

    # ── Balance Dataset ────────────────────────────
    X_bal, y_bal = sample_negatives(
        features, labels,
        ratio=config["training"]["negative_sample_ratio"],
        random_state=config["training"]["random_state"],
    )

    # Train/val split (stratified)
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_bal, y_bal,
        test_size=config["training"]["test_size"],
        stratify=y_bal,
        random_state=config["training"]["random_state"],
    )

    # ── Train ──────────────────────────────────────
    logger.info("=== TRAINING ===")
    detector = CascadeDetector(config)
    detector.fit_energy_gate(rms)
    cv_metrics = detector.fit(X_train, y_train)

    # ── Threshold Optimization ─────────────────────
    logger.info("=== THRESHOLD OPTIMIZATION ===")
    detector.optimize_threshold(X_val, y_val)

    # ── Evaluate ───────────────────────────────────
    logger.info("=== EVALUATION ===")
    probs_val = detector.predict_proba(X_val)
    preds_val = (probs_val >= detector.classifier_threshold).astype(int)
    frame_metrics = frame_level_metrics(y_val, preds_val, probs_val)
    logger.info(f"Frame-level: {frame_metrics}")

    # Run full inference for event-level metrics
    det_ts, det_scores = detector.detect(features, timestamps, rms_per_window)
    predicted_events = postprocess(det_ts, det_scores, config)
    event_metrics = event_level_metrics(predicted_events, gt_events)

    # Latency benchmark
    latency = benchmark_latency(detector, features)

    # ── Save Everything ────────────────────────────
    detector.save()

    results = {
        "cv_metrics": cv_metrics,
        "frame_metrics": frame_metrics,
        "event_metrics": event_metrics,
        "latency_ms": latency,
        "classifier_threshold": detector.classifier_threshold,
        "predicted_events": predicted_events,
    }
    save_json(results, "models/training_results.json")
    logger.info(f"\n{'='*50}")
    logger.info(f"EVENT-LEVEL F1: {event_metrics['f1']:.4f}")
    logger.info(f"AVG LATENCY:    {latency['mean_ms']:.3f} ms")
    logger.info(f"{'='*50}")


if __name__ == "__main__":
    main()