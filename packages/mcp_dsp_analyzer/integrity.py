"""Deterministic Anti-Static & Audio Musicality Integrity Gate.

Pure NumPy/SciPy/SoundFile audio verifier that catches broadband white/pink static,
ultrasonic noise blowups (>18 kHz), NaN/Inf corruption, DC flatlines, silence, and
severe mid-track section collapse with zero ML dependencies and zero false positives
on clean club music or synthetic harmonic test fixtures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from scipy import signal  # type: ignore[import-untyped]


@dataclass(frozen=True)
class AudioIntegrityReport:
    """Result of deterministic anti-static and audio integrity verification."""

    passed: bool
    is_static_or_noise: bool
    is_silent_or_collapsed: bool
    has_non_finite: bool
    failure_reasons: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "is_static_or_noise": bool(self.is_static_or_noise),
            "is_silent_or_collapsed": bool(self.is_silent_or_collapsed),
            "has_non_finite": bool(self.has_non_finite),
            "failure_reasons": list(self.failure_reasons),
            "metrics": {k: round(float(v), 6) for k, v in self.metrics.items()},
        }


def _empty_metrics(duration_sec: float = 0.0, sample_rate: float = 0.0) -> dict[str, float]:
    return {
        "duration_sec": float(duration_sec),
        "sample_rate": float(sample_rate),
        "ac_rms_db": -120.0,
        "ac_peak": 0.0,
        "zcr": 0.0,
        "ultrasonic_18k_ratio": 0.0,
        "median_band_flatness": 0.0,
        "p75_band_flatness": 0.0,
        "tonal_peak_to_median_db": 0.0,
        "rms_mod_std_db": 0.0,
        "section_collapse_ratio": 0.0,
    }


def audit_audio_integrity(audio_path: Path) -> AudioIntegrityReport:
    """Audit an audio file for static/noise, non-finite samples, silence, or collapse."""
    path = Path(audio_path)
    if not path.is_file() or path.stat().st_size == 0:
        return AudioIntegrityReport(
            passed=False,
            is_static_or_noise=False,
            is_silent_or_collapsed=True,
            has_non_finite=False,
            failure_reasons=("unreadable_or_empty_audio",),
            metrics=_empty_metrics(),
        )

    try:
        arr, sr_raw = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception:
        return AudioIntegrityReport(
            passed=False,
            is_static_or_noise=False,
            is_silent_or_collapsed=True,
            has_non_finite=False,
            failure_reasons=("unreadable_or_empty_audio",),
            metrics=_empty_metrics(),
        )

    sr = int(sr_raw)
    if arr.size == 0 or sr <= 0:
        return AudioIntegrityReport(
            passed=False,
            is_static_or_noise=False,
            is_silent_or_collapsed=True,
            has_non_finite=False,
            failure_reasons=("unreadable_or_empty_audio",),
            metrics=_empty_metrics(sample_rate=float(sr)),
        )

    duration_sec = float(arr.shape[0]) / float(sr)
    has_non_finite = False
    is_static_or_noise = False
    is_silent_or_collapsed = False
    failure_reasons: list[str] = []

    if not bool(np.all(np.isfinite(arr))):
        has_non_finite = True
        failure_reasons.append("non_finite_samples")
        return AudioIntegrityReport(
            passed=False,
            is_static_or_noise=False,
            is_silent_or_collapsed=False,
            has_non_finite=True,
            failure_reasons=tuple(failure_reasons),
            metrics=_empty_metrics(duration_sec=duration_sec, sample_rate=float(sr)),
        )

    mono = np.mean(arr, axis=1, dtype=np.float64)
    ac = mono - float(np.mean(mono))
    ac_rms = float(math.sqrt(float(np.mean(np.square(ac))) + 1e-18))
    ac_rms_db = float(20.0 * math.log10(max(ac_rms, 1e-12)))
    ac_peak = float(np.max(np.abs(ac))) if ac.size else 0.0

    zcr = float(np.mean(np.abs(np.diff(np.signbit(ac).astype(np.int8))))) if ac.size > 1 else 0.0

    if ac_rms_db < -42.0 or ac_peak < 1e-4:
        is_silent_or_collapsed = True
        failure_reasons.append("silent_or_dc_flatline")

    # STFT spectral audit (Wiener flatness across 100 Hz - 15 kHz, ultrasonic >18 kHz, tonal p2m)
    nperseg = max(16, min(2048, int(ac.size)))
    noverlap = nperseg // 2
    freqs, _times, zxx = signal.stft(ac, fs=sr, nperseg=nperseg, noverlap=noverlap)
    power = np.square(np.abs(zxx)) + 1e-18
    total_energy = float(np.sum(power))

    if sr >= 40000 and total_energy > 0.0:
        ultra_mask = freqs >= 18000.0
        ultrasonic_18k_ratio = (
            float(np.sum(power[ultra_mask, :]) / total_energy) if np.any(ultra_mask) else 0.0
        )
    else:
        ultrasonic_18k_ratio = 0.0

    band_mask = (freqs >= 100.0) & (freqs <= min(15000.0, float(sr) * 0.45))
    if np.any(band_mask):
        p_band = power[band_mask, :]
        frame_flat = np.exp(np.mean(np.log(p_band), axis=0)) / np.mean(p_band, axis=0)
        median_band_flatness = float(np.median(frame_flat))
        p75_band_flatness = float(np.percentile(frame_flat, 75))
    else:
        median_band_flatness = 0.0
        p75_band_flatness = 0.0

    tonal_mask = (freqs >= 60.0) & (freqs <= min(4000.0, float(sr) * 0.45))
    if np.any(tonal_mask):
        p_tonal = power[tonal_mask, :]
        frame_p2m = np.max(p_tonal, axis=0) / (np.median(p_tonal, axis=0) + 1e-18)
        tonal_peak_to_median_db = float(10.0 * math.log10(float(np.median(frame_p2m)) + 1e-12))
    else:
        tonal_peak_to_median_db = 0.0

    # Temporal modulation std dev across active 100 ms frames
    hop = max(1, int(sr * 0.1))
    n_hops = int(ac.size) // hop
    if n_hops >= 4:
        frames = ac[: n_hops * hop].reshape(n_hops, hop)
        frame_rms_db = 20.0 * np.log10(np.sqrt(np.mean(np.square(frames), axis=1)) + 1e-12)
        active = frame_rms_db[frame_rms_db > (ac_rms_db - 24.0)]
        rms_mod_std_db = float(np.std(active)) if active.size >= 3 else 0.0
    else:
        rms_mod_std_db = 0.0

    # Broadband static / noise detection
    if not is_silent_or_collapsed and ac.size >= int(sr * 0.25):
        if sr >= 40000 and ultrasonic_18k_ratio >= 0.12:
            is_static_or_noise = True
            failure_reasons.append("ultrasonic_static_blowup")
        if tonal_peak_to_median_db < 18.0 and (median_band_flatness >= 0.15 or zcr >= 0.14):
            is_static_or_noise = True
            failure_reasons.append("broadband_static_no_tonal_peaks")
        if median_band_flatness >= 0.28 and rms_mod_std_db < 1.8:
            is_static_or_noise = True
            failure_reasons.append("sustained_flat_noise_floor")

    # Severe interior section collapse (tracks >= 24 s)
    section_collapse_ratio = 0.0
    if not is_silent_or_collapsed and duration_sec >= 24.0:
        win = int(sr * 8.0)
        n_windows = int(ac.size) // win if win > 0 else 0
        if n_windows >= 4:
            win_rms_db = [
                float(
                    20.0
                    * math.log10(
                        math.sqrt(float(np.mean(np.square(ac[i * win : (i + 1) * win]))) + 1e-18)
                    )
                )
                for i in range(n_windows)
            ]
            peak_w_rms_db = max(win_rms_db)
            interior = win_rms_db[1:-1]
            collapsed_count = sum(1 for w in interior if (w < peak_w_rms_db - 22.0 or w < -38.0))
            section_collapse_ratio = float(collapsed_count) / float(max(1, len(interior)))
            if section_collapse_ratio > 0.40:
                is_silent_or_collapsed = True
                failure_reasons.append("severe_section_collapse")

    passed = not (has_non_finite or is_static_or_noise or is_silent_or_collapsed)
    metrics = {
        "duration_sec": round(duration_sec, 4),
        "sample_rate": float(sr),
        "ac_rms_db": round(ac_rms_db, 3),
        "ac_peak": round(ac_peak, 6),
        "zcr": round(zcr, 5),
        "ultrasonic_18k_ratio": round(ultrasonic_18k_ratio, 5),
        "median_band_flatness": round(median_band_flatness, 5),
        "p75_band_flatness": round(p75_band_flatness, 5),
        "tonal_peak_to_median_db": round(tonal_peak_to_median_db, 3),
        "rms_mod_std_db": round(rms_mod_std_db, 3),
        "section_collapse_ratio": round(section_collapse_ratio, 4),
    }
    return AudioIntegrityReport(
        passed=passed,
        is_static_or_noise=is_static_or_noise,
        is_silent_or_collapsed=is_silent_or_collapsed,
        has_non_finite=has_non_finite,
        failure_reasons=tuple(dict.fromkeys(failure_reasons)),
        metrics=metrics,
    )
