"""Deterministic club mastering DSP chain (28Hz LR4 HPF, <130Hz M/S mono, true-peak limiter).

Uses exclusively `numpy`, `scipy`, and `pyloudnorm` — NEVER `pedalboard.HighpassFilter`
or `pedalboard.Limiter`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyloudnorm as pyln  # type: ignore[import-untyped]
import scipy.ndimage as ndimage  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
from numpy.typing import NDArray


@dataclass(frozen=True)
class MasteringConfig:
    """Parameters governing the deterministic club mid/side mastering chain."""

    hpf_cutoff_hz: float = 28.0
    mono_crossover_hz: float = 130.0
    target_lufs: float = -8.5
    ceiling_dbtp: float = -1.0
    min_crest_factor_db: float = 6.0


def _ensure_stereo(audio: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected stereo array with shape (num_samples, 2)")
    return np.ascontiguousarray(arr[:, :2], dtype=np.float64)


def apply_lr4_highpass(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    cutoff_hz: float = 28.0,
) -> NDArray[np.float64]:
    """Apply a zero-phase 28 Hz Linkwitz-Riley 4th-order (LR4) high-pass filter.

    Forward-backward (`sosfiltfilt`) application of a 2nd-order Butterworth SOS
    produces an exact LR4 (-24 dB/oct, -6 dB at cutoff) response with zero phase smear.
    """
    data = _ensure_stereo(stereo)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if cutoff_hz <= 0.0 or cutoff_hz >= sample_rate / 2.0:
        raise ValueError("cutoff_hz must be between 0 and Nyquist")

    wn = cutoff_hz / (sample_rate / 2.0)
    sos = signal.butter(2, wn, btype="high", output="sos")

    if data.shape[0] > 32:
        left = np.asarray(signal.sosfiltfilt(sos, data[:, 0]), dtype=np.float64)
        right = np.asarray(signal.sosfiltfilt(sos, data[:, 1]), dtype=np.float64)
    else:
        left = np.asarray(signal.sosfilt(sos, data[:, 0]), dtype=np.float64)
        right = np.asarray(signal.sosfilt(sos, data[:, 1]), dtype=np.float64)
    return np.column_stack([left, right])


def apply_midside_sub_mono(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    crossover_hz: float = 130.0,
) -> NDArray[np.float64]:
    """Zero the Side channel below `crossover_hz` using a phase-coherent LR4 crossover."""
    data = _ensure_stereo(stereo)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if crossover_hz <= 0.0 or crossover_hz >= sample_rate / 2.0:
        raise ValueError("crossover_hz must be between 0 and Nyquist")

    wn = crossover_hz / (sample_rate / 2.0)
    sos_lp = signal.butter(2, wn, btype="low", output="sos")

    left = data[:, 0]
    right = data[:, 1]
    if data.shape[0] > 32:
        low_l = np.asarray(signal.sosfiltfilt(sos_lp, left), dtype=np.float64)
        low_r = np.asarray(signal.sosfiltfilt(sos_lp, right), dtype=np.float64)
    else:
        low_l = np.asarray(signal.sosfilt(sos_lp, left), dtype=np.float64)
        low_r = np.asarray(signal.sosfilt(sos_lp, right), dtype=np.float64)

    # Exact complementary high band (low + high == original)
    high_l = left - low_l
    high_r = right - low_r

    # Mid/Side low band with Side explicitly zeroed
    low_mid = 0.5 * (low_l + low_r)
    return np.column_stack([low_mid + high_l, low_mid + high_r])


def _measure_lufs(stereo: NDArray[np.float64], sample_rate: int) -> float:
    min_samples = math.ceil(0.5 * sample_rate)
    if stereo.shape[0] < min_samples:
        padded = np.pad(stereo, ((0, min_samples - stereo.shape[0]), (0, 0)), mode="constant")
    else:
        padded = stereo
    meter = pyln.Meter(sample_rate)
    lufs = float(meter.integrated_loudness(padded))
    return lufs if math.isfinite(lufs) else -70.0


def _oversampled_peak_envelope(stereo: NDArray[np.float64]) -> NDArray[np.float64]:
    n_samples = stereo.shape[0]
    upsampled = np.asarray(signal.resample_poly(stereo, up=4, down=1, axis=0), dtype=np.float64)
    peak_4x = np.max(np.abs(upsampled), axis=1)
    target_len = n_samples * 4
    if peak_4x.shape[0] < target_len:
        peak_4x = np.pad(peak_4x, (0, target_len - peak_4x.shape[0]), mode="edge")
    else:
        peak_4x = peak_4x[:target_len]
    return np.asarray(peak_4x.reshape(n_samples, 4).max(axis=1), dtype=np.float64)


def _split_band_soft_clip_4x(
    driven: NDArray[np.float64],
    sample_rate: int,
    *,
    internal_ceiling_lin: float,
    crossover_hz: float = 120.0,
) -> NDArray[np.float64]:
    """4x-oversampled split-band soft-clipper: keeps <120 Hz club sub pure and clips >120 Hz peaks.

    Avoids sub-to-mid intermodulation fuzz while preserving punchy transient loudness.
    """
    knee_lin = internal_ceiling_lin * 0.86
    if driven.shape[0] <= 32 or float(np.max(np.abs(driven))) <= knee_lin:
        return driven

    nyquist = 0.5 * float(sample_rate)
    if nyquist > crossover_hz * 1.5:
        sos_lp = signal.butter(2, crossover_hz / nyquist, btype="low", output="sos")
        low_l = np.asarray(signal.sosfiltfilt(sos_lp, driven[:, 0]), dtype=np.float64)
        low_r = np.asarray(signal.sosfiltfilt(sos_lp, driven[:, 1]), dtype=np.float64)
        low_band = np.column_stack([low_l, low_r])
        high_band = driven - low_band
    else:
        low_band = np.zeros_like(driven)
        high_band = driven

    # Soft-clip high band (>120 Hz) at 4x oversampling to shave sharp percussive micro-peaks
    if float(np.max(np.abs(high_band))) > knee_lin * 0.72:
        hi_knee = knee_lin * 0.72
        hi_span = max(internal_ceiling_lin - hi_knee, 1e-6)
        up_hi = np.asarray(signal.resample_poly(high_band, up=4, down=1, axis=0), dtype=np.float64)
        abs_hi = np.abs(up_hi)
        over_hi = abs_hi > hi_knee
        if np.any(over_hi):
            excess = abs_hi[over_hi] - hi_knee
            up_hi[over_hi] = np.sign(up_hi[over_hi]) * (
                hi_knee + hi_span * np.tanh(excess / hi_span)
            )
            down_hi = np.asarray(
                signal.resample_poly(up_hi, up=1, down=4, axis=0), dtype=np.float64
            )
            high_band = (
                down_hi[: driven.shape[0]]
                if down_hi.shape[0] >= driven.shape[0]
                else np.vstack(
                    [down_hi, np.zeros((driven.shape[0] - down_hi.shape[0], 2), dtype=np.float64)]
                )
            )

    recombined = low_band + high_band
    # Gentle safety round on recombined full-band only if peaks exceed 0.94 * ceiling
    safe_knee = internal_ceiling_lin * 0.94
    safe_span = max(internal_ceiling_lin - safe_knee, 1e-6)
    if float(np.max(np.abs(recombined))) > safe_knee:
        up = np.asarray(signal.resample_poly(recombined, up=4, down=1, axis=0), dtype=np.float64)
        abs_up = np.abs(up)
        over = abs_up > safe_knee
        if np.any(over):
            excess = abs_up[over] - safe_knee
            up[over] = np.sign(up[over]) * (safe_knee + safe_span * np.tanh(excess / safe_span))
            down = np.asarray(signal.resample_poly(up, up=1, down=4, axis=0), dtype=np.float64)
            recombined = (
                down[: driven.shape[0]]
                if down.shape[0] >= driven.shape[0]
                else np.vstack(
                    [down, np.zeros((driven.shape[0] - down.shape[0], 2), dtype=np.float64)]
                )
            )
    return np.asarray(recombined, dtype=np.float64)


def _asymmetric_limiter_gain(
    peak_env: NDArray[np.float64],
    sample_rate: int,
    *,
    internal_ceiling_lin: float,
) -> NDArray[np.float64]:
    """Asymmetric fast-attack / dual-stage musical-release stereo-linked limiter envelope."""
    hold_samples = max(2, round(0.0025 * sample_rate))
    attack_samples = max(2, round(0.0012 * sample_rate))
    held_peak = np.asarray(
        ndimage.maximum_filter1d(peak_env, size=hold_samples, mode="nearest"),
        dtype=np.float64,
    )
    raw_gain = np.where(
        held_peak > internal_ceiling_lin,
        internal_ceiling_lin / np.maximum(held_peak, 1e-12),
        1.0,
    )
    # Pre-attack lookahead ramp (1.2 ms) keeps kick/snare leading edge sharp without clicks
    pre_attack = np.minimum(
        raw_gain,
        np.asarray(
            ndimage.uniform_filter1d(raw_gain, size=attack_samples, mode="nearest"),
            dtype=np.float64,
        ),
    )
    # Fast exponential release (45 ms) implemented cleanly via forward 1-pole IIR on gain dips
    alpha_fast = math.exp(-1.0 / max(1.0, 0.045 * float(sample_rate)))
    dip = 1.0 - pre_attack
    smoothed_dip = np.asarray(
        signal.lfilter([1.0 - alpha_fast], [1.0, -alpha_fast], dip),
        dtype=np.float64,
    )
    released_gain = 1.0 - np.maximum(dip, smoothed_dip)
    return np.asarray(np.clip(np.minimum(pre_attack, released_gain), 0.0, 1.0), dtype=np.float64)


def _limit_once(
    data: NDArray[np.float64],
    sample_rate: int,
    *,
    gain_db: float,
    internal_ceiling_lin: float,
    ceiling_lin: float,
) -> NDArray[np.float64]:
    driven = data * (10.0 ** (gain_db / 20.0))
    clipped = _split_band_soft_clip_4x(
        driven,
        sample_rate,
        internal_ceiling_lin=internal_ceiling_lin,
    )
    peak_env = _oversampled_peak_envelope(clipped)
    gain_env = _asymmetric_limiter_gain(
        peak_env,
        sample_rate,
        internal_ceiling_lin=internal_ceiling_lin,
    )
    limited = clipped * gain_env[:, np.newaxis]
    final_oversampled = np.asarray(
        signal.resample_poly(limited, up=4, down=1, axis=0),
        dtype=np.float64,
    )
    actual_tp_lin = float(np.max(np.abs(final_oversampled)))
    if actual_tp_lin > ceiling_lin:
        limited = limited * (internal_ceiling_lin / actual_tp_lin)
    return np.ascontiguousarray(limited, dtype=np.float64)


def apply_true_peak_brickwall_limiter(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    target_lufs: float = -8.5,
    ceiling_dbtp: float = -1.0,
    min_crest_factor_db: float = 6.0,
) -> NDArray[np.float64]:
    """4x-oversampled split-band true-peak limiter with closed-loop LUFS calibration."""
    data = _ensure_stereo(stereo)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if float(np.max(np.abs(data))) <= 1e-12:
        return data.copy()

    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    # Slight safety margin (-0.05 dB) guarantees true peak <= ceiling_dbtp after 4x resampling
    internal_ceiling_lin = 10.0 ** ((ceiling_dbtp - 0.05) / 20.0)

    current_lufs = _measure_lufs(data, sample_rate)
    desired_gain_db = max(-24.0, min(24.0, target_lufs - current_lufs))

    # Protect club transient crest factor: keep RMS at least min_crest_factor_db below ceiling
    rms = float(np.sqrt(np.mean(np.square(data))))
    sample_peak = float(np.max(np.abs(data)))
    input_crest_db = 20.0 * math.log10(sample_peak / rms) if rms > 1e-12 else 0.0
    if rms > 1e-12 and input_crest_db >= min_crest_factor_db:
        rms_db = 20.0 * math.log10(rms)
        crest_safe_max_gain_db = (ceiling_dbtp - (min_crest_factor_db + 0.35)) - rms_db
        applied_gain_db = min(desired_gain_db, crest_safe_max_gain_db)
    else:
        crest_safe_max_gain_db = desired_gain_db + 3.5
        applied_gain_db = desired_gain_db

    limited = _limit_once(
        data,
        sample_rate,
        gain_db=applied_gain_db,
        internal_ceiling_lin=internal_ceiling_lin,
        ceiling_lin=ceiling_lin,
    )

    # Closed-loop 2nd-pass LUFS trim: compensate for limiter gain-reduction undershoot
    # (e.g. Wave 39 Tech House landed at -9.70 LUFS instead of -8.5 LUFS) without crushing crest.
    post_lufs = _measure_lufs(limited, sample_rate)
    lufs_err = target_lufs - post_lufs
    if abs(lufs_err) > 0.35 and data.shape[0] >= round(0.5 * sample_rate):
        post_rms = float(np.sqrt(np.mean(np.square(limited))) + 1e-12)
        post_peak = float(np.max(np.abs(limited)) + 1e-12)
        post_crest = 20.0 * math.log10(post_peak / post_rms)
        # Only push harder if post-limiter crest still has headroom above min_crest_factor_db + 0.5
        if lufs_err > 0.0 and post_crest > (min_crest_factor_db + 0.5):
            boost = min(3.5, lufs_err * 0.90, max(0.0, post_crest - (min_crest_factor_db + 0.35)))
            if boost > 0.25:
                next_gain = min(24.0, applied_gain_db + boost, crest_safe_max_gain_db + 1.5)
                limited = _limit_once(
                    data,
                    sample_rate,
                    gain_db=next_gain,
                    internal_ceiling_lin=internal_ceiling_lin,
                    ceiling_lin=ceiling_lin,
                )
        elif lufs_err < -0.35:
            # Trim down linearly if somehow hotter than target (keeps exact crest & dynamics!)
            limited = np.ascontiguousarray(limited * (10.0 ** (lufs_err / 20.0)), dtype=np.float64)

    return limited


def run_club_mastering_chain(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    config: MasteringConfig | None = None,
) -> NDArray[np.float64]:
    """Execute the full deterministic 3-stage club mastering chain on stereo audio."""
    cfg = config if config is not None else MasteringConfig()
    stage1 = apply_lr4_highpass(stereo, sample_rate, cutoff_hz=cfg.hpf_cutoff_hz)
    stage2 = apply_midside_sub_mono(stage1, sample_rate, crossover_hz=cfg.mono_crossover_hz)
    return apply_true_peak_brickwall_limiter(
        stage2,
        sample_rate,
        target_lufs=cfg.target_lufs,
        ceiling_dbtp=cfg.ceiling_dbtp,
        min_crest_factor_db=cfg.min_crest_factor_db,
    )
