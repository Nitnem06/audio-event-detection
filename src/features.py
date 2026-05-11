"""
Feature extraction with a sliding window.

Feature vector per window (dimension = 60):
  - 20 MFCCs (mean)
  - 20 Delta-MFCCs (mean)          ← temporal dynamics
  - 20 Delta²-MFCCs (mean)         ← temporal acceleration
  + scalar features:
  - RMS energy
  - Zero Crossing Rate
  - Spectral Centroid
  - Spectral Bandwidth
  - Spectral Rolloff (85%)
  - Spectral Contrast (7 bands) mean

Total: 60 + 6 = 66 dimensions. Compact. Powerful.
"""

import numpy as np
import librosa
from typing import List, Tuple
from src.utils import get_logger

logger = get_logger(__name__)


def extract_window_features(y_window: np.ndarray, sr: int,
                             n_mfcc: int = 20, n_fft: int = 1024,
                             hop_length: int = 256) -> np.ndarray:
    """Extract a feature vector from a single audio window."""
    if len(y_window) < n_fft:
        y_window = np.pad(y_window, (0, n_fft - len(y_window)))

    # MFCCs
    mfcc = librosa.feature.mfcc(y=y_window, sr=sr, n_mfcc=n_mfcc,
                                  n_fft=n_fft, hop_length=hop_length)
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    mfcc_feats = np.concatenate([
        mfcc.mean(axis=1),
        delta_mfcc.mean(axis=1),
        delta2_mfcc.mean(axis=1),
    ])

    # Spectral features
    rms = librosa.feature.rms(y=y_window, frame_length=n_fft,
                               hop_length=hop_length).mean()
    zcr = librosa.feature.zero_crossing_rate(y_window,
                                              frame_length=n_fft,
                                              hop_length=hop_length).mean()
    centroid = librosa.feature.spectral_centroid(y=y_window, sr=sr,
                                                  n_fft=n_fft,
                                                  hop_length=hop_length).mean()
    bandwidth = librosa.feature.spectral_bandwidth(y=y_window, sr=sr,
                                                    n_fft=n_fft,
                                                    hop_length=hop_length).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y_window, sr=sr,
                                                n_fft=n_fft,
                                                hop_length=hop_length,
                                                roll_percent=0.85).mean()
    contrast = librosa.feature.spectral_contrast(y=y_window, sr=sr,
                                                  n_fft=n_fft,
                                                  hop_length=hop_length).mean(axis=1)

    spectral_feats = np.array([rms, zcr, centroid, bandwidth, rolloff])
    feature_vec = np.concatenate([mfcc_feats, spectral_feats, contrast])
    return feature_vec.astype(np.float32)


def sliding_window_features(y: np.ndarray, sr: int, config: dict
                             ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply sliding window over entire signal.
    Returns: features [n_windows, n_features], timestamps [n_windows, 2]
    """
    win_size = int(config["features"]["window_size_sec"] * sr)
    hop_size = int(config["features"]["hop_size_sec"] * sr)
    n_mfcc = config["features"]["n_mfcc"]
    n_fft = config["audio"]["n_fft"]
    hop_length = config["audio"]["hop_length"]

    features = []
    timestamps = []

    n_windows = max(1, (len(y) - win_size) // hop_size + 1)
    logger.info(f"Extracting features from {n_windows} windows...")

    for i in range(0, len(y) - win_size + 1, hop_size):
        window = y[i: i + win_size]
        feat = extract_window_features(window, sr, n_mfcc=n_mfcc,
                                        n_fft=n_fft, hop_length=hop_length)
        features.append(feat)
        start_sec = i / sr
        end_sec = (i + win_size) / sr
        timestamps.append([start_sec, end_sec])

    return np.array(features), np.array(timestamps)


def compute_energy_envelope(y: np.ndarray, sr: int,
                              hop_size_sec: float = 0.05,
                              n_fft: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Fast RMS energy envelope for Stage 1 gating."""
    hop_length = int(hop_size_sec * sr)
    rms = librosa.feature.rms(y=y, frame_length=n_fft,
                               hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr,
                                    hop_length=hop_length)
    return rms, times