"""
Inference script — production entry point.

Usage:
  python inference.py --audio path/to/audio.m4a --output results.json

Outputs a JSON file:
  [{"start": 5.2, "end": 6.1, "confidence": 0.94}, ...]
"""

import argparse
import json
import time
from pathlib import Path
from src.utils import load_config, save_json, get_logger
from src.preprocessing import preprocess
from src.features import sliding_window_features, compute_energy_envelope
from src.detector import CascadeDetector
from src.postprocessing import postprocess
import numpy as np

logger = get_logger("inference")


def run_inference(audio_path: str, output_path: str = "detections.json",
                  model_path: str = "models/detector.joblib") -> list:
    t_start = time.perf_counter()

    config = load_config()
    detector = CascadeDetector.load(model_path)

    # Preprocessing
    logger.info(f"Processing: {audio_path}")
    y_clean, sr = preprocess(audio_path, config)

    # Features
    features, timestamps = sliding_window_features(y_clean, sr, config)

    # Energy envelope for gate
    rms, _ = compute_energy_envelope(y_clean, sr)
    hop_length = config["audio"]["hop_length"]
    win_size = int(config["features"]["window_size_sec"] * sr)
    hop_size = int(config["features"]["hop_size_sec"] * sr)
    rms_per_window = np.array([
        rms[min(int((i * hop_size + win_size // 2) / hop_length), len(rms) - 1)]
        for i in range(len(timestamps))
    ])

    # Detection
    det_ts, det_scores = detector.detect(features, timestamps, rms_per_window)

    # Post-processing
    events = postprocess(det_ts, det_scores, config)

    total_ms = (time.perf_counter() - t_start) * 1000
    logger.info(f"Total inference time: {total_ms:.1f}ms for "
                f"{len(y_clean)/sr:.1f}s audio")

    # Clean output (no internal fields)
    output = [{"start": e["start"], "end": e["end"],
                "confidence": e["confidence"]} for e in events]

    save_json(output, output_path)
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio Event Detector")
    parser.add_argument("--audio", required=True, help="Path to audio file")
    parser.add_argument("--output", default="detections.json",
                        help="Output JSON path")
    parser.add_argument("--model", default="models/detector.joblib",
                        help="Model path")
    args = parser.parse_args()
    run_inference(args.audio, args.output, args.model)