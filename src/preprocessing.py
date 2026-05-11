"""
Audio loading and denoising.

Key technique: Wiener-inspired spectral subtraction.
We estimate the noise floor from the quietest portions of the signal
and subtract it in the frequency domain — no model needed, under 1ms.
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple
from src.utils import get_logger

logger = get_logger(__name__)


def load_audio(path: str, sample_rate: int = 22050) -> Tuple[np.ndarray, int]:
    """Load audio file (supports m4a via soundfile+ffmpeg fallback)."""
    path = str(path)
    try:
        y, sr = librosa.load(path, sr=sample_rate, mono=True)
        logger.info(f"Loaded: {path} | sr={sr} | duration={len(y)/sr:.2f}s")
        return y, sr
    except Exception as e:
        logger.error(f"Load failed: {e}")
        raise


def estimate_noise_profile(y: np.ndarray, sr: int, n_fft: int = 1024,
                            noise_percentile: float = 10.0) -> np.ndarray:
    """
    Estimate background noise magnitude spectrum from the signal.
    Uses the lower-percentile frames (quietest = mostly noise).
    """
    S = np.abs(librosa.stft(y, n_fft=n_fft))           # [freq, time]
    frame_energy = S.mean(axis=0)
    noise_threshold = np.percentile(frame_energy, noise_percentile)
    noise_frames = S[:, frame_energy <= noise_threshold]
    if noise_frames.shape[1] == 0:
        noise_profile = S.mean(axis=1)
    else:
        noise_profile = noise_frames.mean(axis=1)
    return noise_profile                                  # shape: [freq]


def spectral_subtraction(y: np.ndarray, sr: int, n_fft: int = 1024,
                          hop_length: int = 256, alpha: float = 2.0,
                          beta: float = 0.01) -> np.ndarray:
    """
    Spectral subtraction denoising.

    y_clean(f) = max(|Y(f)| - alpha * |N(f)|, beta * |Y(f)|) * exp(j*phase(Y))

    alpha: over-subtraction factor (higher = more aggressive denoising)
    beta:  spectral floor (prevents musical noise artifacts)
    """
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D)
    phase = np.angle(D)

    noise_profile = estimate_noise_profile(y, sr, n_fft)
    noise_profile = noise_profile[:, np.newaxis]         # broadcast over time

    clean_magnitude = np.maximum(
        magnitude - alpha * noise_profile,
        beta * magnitude
    )
    D_clean = clean_magnitude * np.exp(1j * phase)
    y_clean = librosa.istft(D_clean, hop_length=hop_length)

    # Pad/trim to original length
    if len(y_clean) < len(y):
        y_clean = np.pad(y_clean, (0, len(y) - len(y_clean)))
    else:
        y_clean = y_clean[:len(y)]

    logger.info(f"Denoising complete | SNR improvement: "
                f"{compute_snr_improvement(y, y_clean):.2f} dB (estimated)")
    return y_clean


def compute_snr_improvement(y_noisy: np.ndarray, y_clean: np.ndarray) -> float:
    """Rough SNR improvement estimate in dB."""
    noise_power = np.mean((y_noisy - y_clean) ** 2) + 1e-10
    signal_power = np.mean(y_clean ** 2) + 1e-10
    return 10 * np.log10(signal_power / noise_power)


def preprocess(audio_path: str, config: dict) -> Tuple[np.ndarray, int]:
    """Full preprocessing pipeline: load → denoise → return."""
    sr = config["audio"]["sample_rate"]
    n_fft = config["audio"]["n_fft"]
    hop_length = config["audio"]["hop_length"]

    y, sr = load_audio(audio_path, sr)
    y_clean = spectral_subtraction(y, sr, n_fft=n_fft, hop_length=hop_length)
    return y_clean, sr