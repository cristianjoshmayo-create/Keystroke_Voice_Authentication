"""
Lightweight presentation-attack-detection (PAD) features.

Computes two spectral signals that empirically separate genuine direct-mic
speech from speaker-replay / TTS-clone audio in this system's pipeline:

  hf4_ratio   energy >= 4 kHz / total energy. Replay/clone audio recaptured
              through a phone speaker carries broadband re-radiation that
              raises this ratio relative to direct-mic speech.

  spec_flat   mean spectral flatness. Replay/clone capture picks up
              speaker-driver electronic noise + room ambience, raising the
              flatness toward white-noise-like values; direct-mic speech is
              far more tonal.

Same math as ml/benchmark_antispoof.py — single source of truth here so
the auth path and offline benchmark stay aligned.
"""
from __future__ import annotations

import io
from typing import Optional

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000
N_FFT = 2048
HOP = 512
HF_CUTOFF = 4000


def compute_pad_features(wav_bytes: bytes) -> Optional[dict]:
    """Return {hf4, flat, duration_s} or None if audio is unusable."""
    try:
        y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except Exception:
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0:
        return None
    if sr != TARGET_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    y_trim, _ = librosa.effects.trim(y, top_db=30)
    if y_trim.size < TARGET_SR // 4:
        y_trim = y

    S = np.abs(librosa.stft(y_trim, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=TARGET_SR, n_fft=N_FFT)

    total = float(S.sum())
    if total <= 0:
        return None

    hf4 = float(S[freqs >= HF_CUTOFF].sum() / total)
    flat = float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean())

    return {
        "hf4": round(hf4, 6),
        "flat": round(flat, 6),
        "duration_s": round(float(len(y_trim) / TARGET_SR), 3),
    }


# Observe-only thresholds derived from the 60-sample calibration set
# (genuine: hf4_max ~0.066 outlier else <0.027; flat_max <0.16 outlier else <0.09).
# We DO NOT enforce these — only flag for telemetry until per-user calibration
# is built. Generous to avoid false positives during observation.
OBSERVE_HF4_THRESH = 0.05
OBSERVE_FLAT_THRESH = 0.10


def observe_verdict(features: dict) -> dict:
    """Apply observe-only thresholds; never used to gate auth."""
    suspect = (features["hf4"] > OBSERVE_HF4_THRESH
               or features["flat"] > OBSERVE_FLAT_THRESH)
    return {
        "would_flag": bool(suspect),
        "hf4_thresh": OBSERVE_HF4_THRESH,
        "flat_thresh": OBSERVE_FLAT_THRESH,
    }
