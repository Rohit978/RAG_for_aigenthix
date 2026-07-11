"""
noise_cancellation.py — Spectral-gating noise cancellation (open-source, no paid API).

Library: noisereduce  (pip install noisereduce)
         Implements the Audacity-style stationary-noise-reduction algorithm:
         1. Estimate a noise profile from the first N ms of audio (assumed silent).
         2. Apply a frequency-domain spectral gate to suppress bins below the
            noise floor by a configurable threshold.

This module is a thin, stateless wrapper that can be dropped into any audio
pipeline as a pre-processing step before ASR transcription.
"""

import logging
import numpy as np

logger = logging.getLogger("receptionist.noise_cancel")

# ── Tunable constants ──────────────────────────────────────────────────────────
NOISE_SAMPLE_MS   = 500          # first N ms used to estimate the noise profile
DEFAULT_PROP_DECREASE = 1.0      # 1.0 = full suppression of noise frequencies
DEFAULT_N_STD_THRESH_STATIONARY = 1.5  # standard deviations above noise floor


def cancel_noise(
    audio_np: np.ndarray,
    sample_rate: int = 16000,
    prop_decrease: float = DEFAULT_PROP_DECREASE,
    n_std_thresh: float = DEFAULT_N_STD_THRESH_STATIONARY,
    stationary: bool = True,
) -> np.ndarray:
    """
    Apply spectral-gating noise reduction to a float32 waveform.

    Parameters
    ----------
    audio_np : np.ndarray, dtype=float32, shape (N,)
        Input waveform normalised to [-1, 1].
    sample_rate : int
        Sample rate of the audio (must match ASR engine's rate).
    prop_decrease : float
        Fraction by which to reduce the noise signal (0–1).
        1.0 = maximum suppression.
    n_std_thresh : float
        Number of standard deviations above the noise mean to set the gate.
        Higher → more aggressive; lower → gentler / less artefact.
    stationary : bool
        True  → stationary noise model (HVAC, fan hum, constant background).
        False → non-stationary model (variable background; slower).

    Returns
    -------
    np.ndarray, dtype=float32
        Noise-reduced waveform, same shape as input.
    """
    if audio_np.size == 0:
        return audio_np

    # Estimate noise profile from the first NOISE_SAMPLE_MS milliseconds.
    noise_sample_frames = int(sample_rate * NOISE_SAMPLE_MS / 1000)
    noise_clip = audio_np[:noise_sample_frames]

    logger.debug(
        f"[NOISE] Applying spectral gate: stationary={stationary}, "
        f"prop_decrease={prop_decrease}, n_std_thresh={n_std_thresh}"
    )

    try:
        import noisereduce as nr
        denoised = nr.reduce_noise(
            y=audio_np,
            sr=sample_rate,
            y_noise=noise_clip,
            prop_decrease=prop_decrease,
            n_std_thresh_stationary=n_std_thresh,
            stationary=stationary,
        )
        return denoised.astype(np.float32)
    except Exception as exc:
        logger.warning(f"[NOISE] Denoising failed ({exc}); returning original audio.")
        return audio_np


def cancel_noise_from_pcm(
    raw_pcm: bytes,
    sample_rate: int = 16000,
    **kwargs,
) -> np.ndarray:
    """
    Convenience wrapper: accepts raw int16 PCM bytes, returns float32 array.

    Parameters
    ----------
    raw_pcm : bytes
        Raw PCM bytes from PyAudio (int16, mono).
    sample_rate : int
        Sample rate (default 16000 to match Whisper).

    Returns
    -------
    np.ndarray, dtype=float32, shape (N,)
        Noise-cancelled, normalised waveform.
    """
    audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return cancel_noise(audio_np, sample_rate=sample_rate, **kwargs)
