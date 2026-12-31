"""Pure-Python/NumPy/SciPy ($0 CPU) hybrid drum & phase-locked sub-bass resynthesis (Layer 2).

Operates strictly at 48000 Hz / 24-bit WAV output with zero GPU dependencies.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndimage  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

DEFAULT_SAMPLE_RATE = 48000


@dataclass(frozen=True)
class SubResynthResult:
    """Output paths and DSP telemetry from `resynthesize_phase_locked_sub`."""

    sub_bass_path: Path
    mid_bass_path: Path
    sample_rate: int
    crossover_hz: float
    harmonic_drive: float
    sub_mono_correlation: float
    median_f0_hz: float
    f0_min_tracked_hz: float
    f0_max_tracked_hz: float
    voiced_ratio: float
    max_phase_step_rad: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_bass_path": str(self.sub_bass_path),
            "mid_bass_path": str(self.mid_bass_path),
            "sample_rate": int(self.sample_rate),
            "crossover_hz": round(float(self.crossover_hz), 2),
            "harmonic_drive": round(float(self.harmonic_drive), 4),
            "sub_mono_correlation": round(float(self.sub_mono_correlation), 6),
            "median_f0_hz": round(float(self.median_f0_hz), 3),
            "f0_min_tracked_hz": round(float(self.f0_min_tracked_hz), 3),
            "f0_max_tracked_hz": round(float(self.f0_max_tracked_hz), 3),
            "voiced_ratio": round(float(self.voiced_ratio), 4),
            "max_phase_step_rad": round(float(self.max_phase_step_rad), 6),
        }


@dataclass(frozen=True)
class DrumResynthResult:
    """Output paths, detected onset timings, and telemetry from `resynthesize_drum_transients`."""

    kick_path: Path
    snare_path: Path
    drums_top_path: Path
    onsets_json_path: Path
    sample_rate: int
    kick_times_sec: tuple[float, ...]
    snare_times_sec: tuple[float, ...]
    kick_velocities: tuple[float, ...]
    snare_velocities: tuple[float, ...]
    custom_oneshots_used: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kick_path": str(self.kick_path),
            "snare_path": str(self.snare_path),
            "drums_top_path": str(self.drums_top_path),
            "onsets_json_path": str(self.onsets_json_path),
            "sample_rate": int(self.sample_rate),
            "kick_count": len(self.kick_times_sec),
            "snare_count": len(self.snare_times_sec),
            "kick_times_sec": [round(t, 6) for t in self.kick_times_sec],
            "snare_times_sec": [round(t, 6) for t in self.snare_times_sec],
            "velocities": {
                "kick": [round(v, 4) for v in self.kick_velocities],
                "snare": [round(v, 4) for v in self.snare_velocities],
            },
            "custom_oneshots_used": bool(self.custom_oneshots_used),
        }


def load_stereo_resampled(
    wav_path: Path | str, *, target_sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[NDArray[np.float64], int]:
    """Load an audio file as contiguous float64 stereo `(N, 2)` at `target_sample_rate`."""
    data, sr = sf.read(str(wav_path), dtype="float64", always_2d=True)
    arr = np.asarray(data, dtype=np.float64)
    if arr.shape[1] == 1:
        stereo = np.column_stack([arr[:, 0], arr[:, 0]])
    else:
        stereo = np.ascontiguousarray(arr[:, :2], dtype=np.float64)

    if int(sr) != int(target_sample_rate) and stereo.shape[0] > 0:
        g = math.gcd(int(sr), int(target_sample_rate))
        up = int(target_sample_rate) // g
        down = int(sr) // g
        stereo = np.asarray(
            signal.resample_poly(stereo, up=up, down=down, axis=0), dtype=np.float64
        )
    return np.ascontiguousarray(stereo, dtype=np.float64), int(target_sample_rate)


def _zero_phase_filter(data: NDArray[np.float64], sos: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply zero-phase SOS filtering on 1D or 2D `(N, C)` audio arrays."""
    min_len = 3 * (2 * sos.shape[0] + 1) + 1
    if data.ndim == 1:
        if data.shape[0] > min_len:
            return np.asarray(signal.sosfiltfilt(sos, data), dtype=np.float64)
        return np.asarray(signal.sosfilt(sos, data), dtype=np.float64)

    out = np.empty_like(data, dtype=np.float64)
    for ch in range(data.shape[1]):
        if data.shape[0] > min_len:
            out[:, ch] = signal.sosfiltfilt(sos, data[:, ch])
        else:
            out[:, ch] = signal.sosfilt(sos, data[:, ch])
    return out


def _lr4_lowpass(
    stereo: NDArray[np.float64], sample_rate: int, cutoff_hz: float
) -> NDArray[np.float64]:
    nyq = 0.5 * float(sample_rate)
    wn = min(0.99, max(1e-4, cutoff_hz / nyq))
    sos = np.asarray(signal.butter(2, wn, btype="low", output="sos"), dtype=np.float64)
    return _zero_phase_filter(stereo, sos)


def _lr4_highpass(
    audio: NDArray[np.float64], sample_rate: int, cutoff_hz: float
) -> NDArray[np.float64]:
    nyq = 0.5 * float(sample_rate)
    wn = min(0.99, max(1e-4, cutoff_hz / nyq))
    sos = np.asarray(signal.butter(2, wn, btype="high", output="sos"), dtype=np.float64)
    return _zero_phase_filter(audio, sos)


def _bandpass_mono(
    mono: NDArray[np.float64], sample_rate: int, low_hz: float, high_hz: float
) -> NDArray[np.float64]:
    nyq = 0.5 * float(sample_rate)
    lo = min(0.95, max(1e-4, low_hz / nyq))
    hi = min(0.98, max(lo + 1e-4, high_hz / nyq))
    sos = np.asarray(signal.butter(2, [lo, hi], btype="bandpass", output="sos"), dtype=np.float64)
    return _zero_phase_filter(mono, sos)


def _parabolic_vertex(y_prev: float, y_curr: float, y_next: float) -> float:
    """Return fractional offset in `[-0.5, 0.5]` of parabola extremum around `y_curr`."""
    denom = y_prev - 2.0 * y_curr + y_next
    if abs(denom) < 1e-18:
        return 0.0
    delta = 0.5 * (y_prev - y_next) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _yin_frame_f0(
    frame: NDArray[np.float64],
    sample_rate: int,
    *,
    f0_min_hz: float,
    f0_max_hz: float,
    cmndf_threshold: float = 0.25,
) -> tuple[float, float]:
    """Estimate fundamental frequency `(f0_hz, cmndf_min)` for one frame using FFT-YIN."""
    n = frame.shape[0]
    min_lag = max(2, math.floor(sample_rate / f0_max_hz))
    max_lag = min(n // 2 - 1, math.ceil(sample_rate / f0_min_hz))
    if max_lag <= min_lag + 2:
        return 0.0, 1.0

    # Compute YIN difference function d(tau) = sum_{j=0}^{W-1} (x[j] - x[j + tau])^2
    # where W = n - max_lag, using FFT cross-correlation for O(n log n) speed.
    w = n - max_lag
    x_win = frame[:w]
    fft_len = 1 << math.ceil(math.log2(n + w))
    fx = np.fft.rfft(frame, n=fft_len)
    fw = np.fft.rfft(x_win, n=fft_len)
    acf = np.fft.irfft(fx * np.conj(fw), n=fft_len)[: max_lag + 1]

    sq = frame * frame
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    energy_0 = csum[w]
    energy_tau = csum[w : w + max_lag + 1] - csum[: max_lag + 1]
    diff = np.maximum(0.0, energy_0 + energy_tau - 2.0 * acf)

    # Cumulative Mean Normalized Difference Function (CMNDF)
    cmndf = np.ones(max_lag + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    valid = running > 1e-18
    cmndf[1:][valid] = diff[1:][valid] * lags[valid] / running[valid]

    search = cmndf[min_lag : max_lag + 1]
    # Classic YIN: pick first local minimum below threshold, else global minimum
    best_rel = -1
    for i in range(1, search.shape[0] - 1):
        if (
            search[i] < cmndf_threshold
            and search[i] <= search[i - 1]
            and search[i] <= search[i + 1]
        ):
            best_rel = i
            break
    if best_rel < 0:
        best_rel = int(np.argmin(search))

    tau = min_lag + best_rel
    best_val = float(cmndf[tau])

    if 1 <= tau < max_lag:
        frac = _parabolic_vertex(float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1]))
        refined_tau = float(tau) + frac
    else:
        refined_tau = float(tau)

    if refined_tau <= 0.0:
        return 0.0, 1.0
    f0 = float(sample_rate) / refined_tau
    return float(np.clip(f0, f0_min_hz, f0_max_hz)), best_val


def _track_sub_f0_and_envelope(
    analysis_mono: NDArray[np.float64],
    low_mono: NDArray[np.float64],
    sample_rate: int,
    *,
    f0_min_hz: float = 28.0,
    f0_max_hz: float = 110.0,
    hop_ms: float = 10.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Track sample-aligned continuous `F0(t)`, RMS `env(t)`, and voiced ratio."""
    n_samples = analysis_mono.shape[0]
    if n_samples == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0

    hop = max(64, round((hop_ms / 1000.0) * sample_rate))
    # Window >= 2.2 periods of f0_min_hz for accurate low-bass YIN
    win = max(2048, math.ceil(2.3 * sample_rate / max(15.0, f0_min_hz)))
    if win % 2 == 1:
        win += 1
    half_win = win // 2

    centers = np.arange(0, n_samples, hop, dtype=np.int64)
    if centers.size == 0 or centers[-1] != n_samples - 1:
        centers = np.append(centers, n_samples - 1)
    n_frames = centers.shape[0]

    padded_analysis = np.pad(analysis_mono, (half_win, half_win), mode="reflect")
    env_win = max(128, round(0.020 * sample_rate))
    half_env = env_win // 2
    padded_low = np.pad(low_mono, (half_env, half_env), mode="constant")

    frame_f0 = np.full(n_frames, np.nan, dtype=np.float64)
    frame_env = np.zeros(n_frames, dtype=np.float64)
    frame_analysis_rms = np.zeros(n_frames, dtype=np.float64)

    for idx, c in enumerate(centers):
        seg_env = padded_low[c : c + env_win]
        frame_env[idx] = float(np.sqrt(np.mean(seg_env * seg_env)))
        seg_an = padded_analysis[c : c + win]
        frame_analysis_rms[idx] = float(np.sqrt(np.mean(seg_an * seg_an)))

    peak_rms = float(np.max(frame_analysis_rms)) if n_frames > 0 else 0.0
    silence_floor = max(1e-4, peak_rms * 0.015)

    voiced_mask = np.zeros(n_frames, dtype=bool)
    for idx, c in enumerate(centers):
        if frame_analysis_rms[idx] < silence_floor:
            frame_env[idx] = 0.0
            continue
        seg = padded_analysis[c : c + win]
        f0, cmndf_min = _yin_frame_f0(seg, sample_rate, f0_min_hz=f0_min_hz, f0_max_hz=f0_max_hz)
        if f0 > 0.0 and cmndf_min < 0.55:
            frame_f0[idx] = f0
            voiced_mask[idx] = True

    active_frames = int(np.sum(frame_analysis_rms >= silence_floor))
    voiced_count = int(np.sum(voiced_mask))
    voiced_ratio = float(voiced_count / max(1, active_frames)) if active_frames > 0 else 0.0

    # Median-smooth voiced F0 values to remove single-frame glitches while preserving glides
    voiced_indices = np.flatnonzero(voiced_mask)
    if voiced_indices.size == 0:
        default_f0 = 55.0
        f0_samples = np.full(n_samples, default_f0, dtype=np.float64)
        env_samples = np.zeros(n_samples, dtype=np.float64)
        return f0_samples, env_samples, 0.0

    voiced_vals = frame_f0[voiced_indices]
    if voiced_vals.size >= 3:
        voiced_vals = np.asarray(ndimage.median_filter(voiced_vals, size=3), dtype=np.float64)
    voiced_vals = np.clip(voiced_vals, f0_min_hz, f0_max_hz)

    # Interpolate F0 continuously across all frames and then all samples
    all_sample_pos = np.arange(n_samples, dtype=np.float64)
    f0_samples = np.interp(all_sample_pos, centers[voiced_indices].astype(np.float64), voiced_vals)
    f0_samples = np.clip(f0_samples, f0_min_hz, f0_max_hz)

    # Smooth RMS envelope and interpolate to sample rate (zero clicks on note starts/stops)
    env_samples = np.interp(all_sample_pos, centers.astype(np.float64), frame_env)
    smooth_len = max(3, round(0.006 * sample_rate))
    if smooth_len > 1 and n_samples > smooth_len:
        kernel = np.hanning(smooth_len)
        kernel /= np.sum(kernel)
        env_samples = np.convolve(env_samples, kernel, mode="same")
    env_samples = np.maximum(0.0, env_samples)
    return f0_samples, env_samples, voiced_ratio


def _compute_stereo_correlation(stereo: NDArray[np.float64]) -> float:
    left = stereo[:, 0]
    right = stereo[:, 1]
    norm_l = float(np.sqrt(np.sum(left * left)))
    norm_r = float(np.sqrt(np.sum(right * right)))
    if norm_l < 1e-12 or norm_r < 1e-12:
        return 1.0
    corr = float(np.sum(left * right) / (norm_l * norm_r))
    return float(np.clip(corr, -1.0, 1.0))


def resynthesize_phase_locked_sub(
    bass_wav_path: Path | str,
    output_dir: Path | str,
    *,
    crossover_hz: float = 90.0,
    harmonic_drive: float = 0.08,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    f0_min_hz: float = 28.0,
    f0_max_hz: float = 110.0,
    hop_ms: float = 10.0,
) -> SubResynthResult:
    """Replace sub-bass `<crossover_hz` with a continuous-phase dead-mono sine/triangle sub.

    Preserves `>crossover_hz` stereo mid-bass / Reese grit intact and writes separate
    48 kHz / 24-bit `sub_bass_mono.wav` and `mid_bass_grit.wav` stems.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stereo, sr = load_stereo_resampled(bass_wav_path, target_sample_rate=target_sample_rate)

    # Zero-phase LR4 crossover: low + mid == exact original stereo bass stem
    low_stereo = _lr4_lowpass(stereo, sr, crossover_hz)
    mid_stereo = stereo - low_stereo

    # Analysis band (<120 Hz mono) for F0 & envelope tracking
    mono_full = 0.5 * (stereo[:, 0] + stereo[:, 1])
    analysis_mono = _bandpass_mono(mono_full, sr, max(20.0, f0_min_hz - 4.0), 120.0)
    low_mono = 0.5 * (low_stereo[:, 0] + low_stereo[:, 1])

    f0_samples, env_samples, voiced_ratio = _track_sub_f0_and_envelope(
        analysis_mono,
        low_mono,
        sr,
        f0_min_hz=f0_min_hz,
        f0_max_hz=f0_max_hz,
        hop_ms=hop_ms,
    )

    # Continuous-phase accumulator (np.cumsum guarantees zero phase discontinuity)
    phase_inc = (2.0 * math.pi * f0_samples) / float(sr)
    phase = np.cumsum(phase_inc, dtype=np.float64)
    max_phase_step = float(np.max(np.abs(np.diff(phase)))) if phase.shape[0] > 1 else 0.0

    drive = float(np.clip(harmonic_drive, 0.0, 0.5))
    sine_osc = np.sin(phase)
    tri_osc = (2.0 / math.pi) * np.arcsin(np.sin(phase))
    h2_osc = np.sin(2.0 * phase)
    osc = (1.0 - drive) * sine_osc + drive * (0.65 * tri_osc + 0.35 * h2_osc)

    # Normalize oscillator RMS to match a unit sine (1/sqrt(2)) so env_samples maps cleanly to RMS
    osc_rms = float(np.sqrt(np.mean(osc * osc))) if osc.size > 0 else 1.0
    if osc_rms > 1e-12:
        osc = osc * ((1.0 / math.sqrt(2.0)) / osc_rms)

    sub_mono = osc * (math.sqrt(2.0) * env_samples)
    if sub_mono.shape[0] > 64:
        sub_mono = _lr4_highpass(sub_mono, sr, 24.0)

    # Dead-mono stereo stem (identical L and R -> correlation == 1.0)
    sub_stereo = np.column_stack([sub_mono, sub_mono])

    # Safety peak clip to prevent 24-bit integer overflow without altering phase coherence
    sub_peak = float(np.max(np.abs(sub_stereo))) if sub_stereo.size > 0 else 0.0
    if sub_peak > 0.99:
        sub_stereo = sub_stereo * (0.99 / sub_peak)
    mid_peak = float(np.max(np.abs(mid_stereo))) if mid_stereo.size > 0 else 0.0
    if mid_peak > 0.99:
        mid_stereo = mid_stereo * (0.99 / mid_peak)

    sub_path = out_dir / "sub_bass_mono.wav"
    mid_path = out_dir / "mid_bass_grit.wav"
    sf.write(str(sub_path), sub_stereo, sr, subtype="PCM_24")
    sf.write(str(mid_path), mid_stereo, sr, subtype="PCM_24")

    active_env_mask = env_samples > (float(np.max(env_samples)) * 0.05 + 1e-9)
    tracked_f0 = f0_samples[active_env_mask] if np.any(active_env_mask) else f0_samples
    median_f0 = float(np.median(tracked_f0)) if tracked_f0.size > 0 else 0.0
    min_f0 = float(np.min(tracked_f0)) if tracked_f0.size > 0 else 0.0
    max_f0 = float(np.max(tracked_f0)) if tracked_f0.size > 0 else 0.0

    return SubResynthResult(
        sub_bass_path=sub_path,
        mid_bass_path=mid_path,
        sample_rate=sr,
        crossover_hz=float(crossover_hz),
        harmonic_drive=drive,
        sub_mono_correlation=_compute_stereo_correlation(sub_stereo),
        median_f0_hz=median_f0,
        f0_min_tracked_hz=min_f0,
        f0_max_tracked_hz=max_f0,
        voiced_ratio=voiced_ratio,
        max_phase_step_rad=max_phase_step,
    )


# ---------------------------------------------------------------------------
# Procedural 24-bit UKG / TR-909 fallback one-shots (deterministic, zero files)
# ---------------------------------------------------------------------------


def synth_ukg_kick_oneshot(sample_rate: int = DEFAULT_SAMPLE_RATE) -> NDArray[np.float64]:
    """Synthesize a crisp, punchy dead-mono UKG/909 kick one-shot `(N, 2)`."""
    n = max(64, round(0.155 * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    freq = 50.0 + (178.0 - 50.0) * np.exp(-t / 0.019)
    phase = 2.0 * math.pi * np.cumsum(freq) / float(sample_rate)
    amp = np.exp(-t / 0.048)
    att = max(2, round(0.0004 * sample_rate))
    amp[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float64)
    fade = min(n // 3, round(0.014 * sample_rate))
    if fade > 2:
        amp[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))

    body = np.sin(phase) * amp
    click = (
        0.32 * np.sin(2.0 * math.pi * 2750.0 * t) + 0.18 * np.sin(2.0 * math.pi * 1100.0 * t)
    ) * np.exp(-t / 0.0015)

    mono = np.tanh((body + click) * 1.18)
    if sample_rate > 200 and n > 64:
        mono = _lr4_highpass(mono, sample_rate, 28.0)
    peak = float(np.max(np.abs(mono))) + 1e-12
    mono = (mono / peak) * 0.94
    return np.column_stack([mono, mono])


def synth_ukg_snare_oneshot(
    sample_rate: int = DEFAULT_SAMPLE_RATE, *, seed: int = 9091
) -> NDArray[np.float64]:
    """Synthesize a crisp, tight UKG/909 rim-snare one-shot `(N, 2)`."""
    rng = np.random.default_rng(seed)
    n = max(64, round(0.145 * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Tonal shell snap (~215 Hz -> 175 Hz)
    shell_freq = 175.0 + 48.0 * np.exp(-t / 0.010)
    shell_phase = 2.0 * math.pi * np.cumsum(shell_freq) / float(sample_rate)
    shell = np.sin(shell_phase) * np.exp(-t / 0.024) * 0.65

    # Crisp wire burst in 900-7500 Hz
    noise_l = rng.standard_normal(n)
    noise_r = 0.85 * noise_l + 0.52 * rng.standard_normal(n)
    wire_env = np.exp(-t / 0.036)
    att = max(2, round(0.0005 * sample_rate))
    wire_env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float64)

    wire_l = _bandpass_mono(noise_l * wire_env, sample_rate, 900.0, 7500.0)
    wire_r = _bandpass_mono(noise_r * wire_env, sample_rate, 900.0, 7500.0)

    stereo = np.column_stack([shell + wire_l * 0.85, shell + wire_r * 0.85])
    fade = min(n // 3, round(0.015 * sample_rate))
    if fade > 2:
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))
        stereo[-fade:, 0] *= taper
        stereo[-fade:, 1] *= taper

    peak = float(np.max(np.abs(stereo))) + 1e-12
    return np.asarray((stereo / peak) * 0.90, dtype=np.float64)


def synth_ukg_clap_oneshot(
    sample_rate: int = DEFAULT_SAMPLE_RATE, *, seed: int = 9092
) -> NDArray[np.float64]:
    """Synthesize a bone-dry TR-909 multi-burst handclap one-shot `(N, 2)`."""
    rng = np.random.default_rng(seed)
    n = max(64, round(0.135 * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    env = np.zeros(n, dtype=np.float64)
    for offset_ms, weight, decay_ms in ((0.0, 0.72, 4.0), (9.0, 0.85, 4.5), (18.5, 1.0, 26.0)):
        idx = round((offset_ms / 1000.0) * sample_rate)
        if idx < n:
            env[idx:] += weight * np.exp(-t[: n - idx] / (decay_ms / 1000.0))

    noise_l = rng.standard_normal(n)
    noise_r = 0.82 * noise_l + 0.57 * rng.standard_normal(n)
    stereo = np.column_stack(
        [
            _bandpass_mono(noise_l * env, sample_rate, 1050.0, 5200.0),
            _bandpass_mono(noise_r * env, sample_rate, 1050.0, 5200.0),
        ]
    )
    peak = float(np.max(np.abs(stereo))) + 1e-12
    return np.asarray((stereo / peak) * 0.88, dtype=np.float64)


def synth_ukg_hat_closed_oneshot(
    sample_rate: int = DEFAULT_SAMPLE_RATE, *, seed: int = 9093
) -> NDArray[np.float64]:
    """Synthesize a crisp metallic TR-909 closed hi-hat one-shot `(N, 2)`."""
    rng = np.random.default_rng(seed)
    n = max(64, round(0.055 * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    env = np.exp(-t / 0.011)
    att = max(2, round(0.0003 * sample_rate))
    env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float64)

    metallic = (
        sum(
            np.sign(np.sin(2.0 * math.pi * f * t))
            for f in (312.0, 447.0, 619.0, 811.0, 1093.0, 1489.0)
        )
        / 6.0
    )
    noise = rng.standard_normal(n)
    raw = (0.55 * noise + 0.45 * metallic) * env
    hp = _lr4_highpass(raw, sample_rate, 6200.0)
    peak = float(np.max(np.abs(hp))) + 1e-12
    mono = (hp / peak) * 0.78
    return np.column_stack([mono, mono])


def _load_oneshot_or_fallback(
    oneshots_dir: Path | None,
    filename: str,
    fallback_fn: Any,
    sample_rate: int,
) -> tuple[NDArray[np.float64], bool]:
    if oneshots_dir is not None:
        candidate = oneshots_dir / filename
        if candidate.is_file():
            loaded, _ = load_stereo_resampled(candidate, target_sample_rate=sample_rate)
            peak = float(np.max(np.abs(loaded)))
            if peak > 1e-9:
                loaded = loaded * (0.92 / peak)
            return loaded, True
    return np.asarray(fallback_fn(sample_rate), dtype=np.float64), False


def _detect_band_onsets(
    band_mono: NDArray[np.float64],
    sample_rate: int,
    *,
    window_ms: float,
    hop_ms: float = 1.0,
    threshold_ratio: float = 0.25,
    min_inter_onset_ms: float = 75.0,
) -> tuple[list[float], list[float]]:
    """Detect onset times (s) and amplitudes via before/after RMS flux + parabolic peak."""
    n = band_mono.shape[0]
    if n == 0:
        return [], []

    hop = max(8, round((hop_ms / 1000.0) * sample_rate))
    win = max(hop * 2, round((window_ms / 1000.0) * sample_rate))

    sq = band_mono * band_mono
    csum = np.concatenate(([0.0], np.cumsum(sq)))

    # Evaluate causal-vs-anticausal RMS step at every hop frame
    positions = np.arange(0, n, hop, dtype=np.int64)
    before_start = np.maximum(0, positions - win)
    before_len = np.maximum(1, positions - before_start).astype(np.float64)
    after_end = np.minimum(n, positions + win)
    after_len = np.maximum(1, after_end - positions).astype(np.float64)

    rms_before = np.sqrt(np.maximum(0.0, (csum[positions] - csum[before_start]) / before_len))
    rms_after = np.sqrt(np.maximum(0.0, (csum[after_end] - csum[positions]) / after_len))
    flux = np.maximum(0.0, rms_after - rms_before)

    max_flux = float(np.max(flux)) if flux.size > 0 else 0.0
    if max_flux < 1e-5:
        return [], []

    threshold = max(1e-4, max_flux * threshold_ratio)
    min_dist_frames = max(1, round(min_inter_onset_ms / hop_ms))

    peaks, _ = signal.find_peaks(flux, height=threshold, distance=min_dist_frames)
    # Also handle an onset right at t == 0 (index 0 is skipped by find_peaks)
    if (
        flux.size > 1
        and flux[0] >= threshold
        and flux[0] >= flux[1]
        and (peaks.size == 0 or int(peaks[0]) >= min_dist_frames)
    ):
        peaks = np.concatenate(([0], peaks))

    times_sec: list[float] = []
    raw_amps: list[float] = []
    post_win = max(16, round(0.035 * sample_rate))
    for p_idx in peaks:
        idx = int(p_idx)
        if 0 < idx < flux.shape[0] - 1:
            frac = _parabolic_vertex(float(flux[idx - 1]), float(flux[idx]), float(flux[idx + 1]))
            refined_sample = (float(idx) + frac) * float(hop)
        else:
            refined_sample = float(idx * hop)
        refined_sample = max(0.0, min(float(n - 1), refined_sample))
        t_sec = refined_sample / float(sample_rate)

        s0 = round(refined_sample)
        s1 = min(n, s0 + post_win)
        local_rms = float(np.sqrt(np.mean(sq[s0:s1]))) if s1 > s0 else 0.0
        times_sec.append(t_sec)
        raw_amps.append(local_rms)

    return times_sec, raw_amps


def _place_oneshot_fractional(
    buffer: NDArray[np.float64],
    oneshot: NDArray[np.float64],
    onset_sec: float,
    gain: float,
    sample_rate: int,
) -> None:
    """Add `oneshot * gain` into `buffer` at fractional sample position `onset_sec * sr`."""
    pos = onset_sec * float(sample_rate)
    idx0 = math.floor(pos)
    frac = pos - float(idx0)
    if idx0 >= buffer.shape[0] or idx0 + oneshot.shape[0] <= 0:
        return

    if frac > 1e-6 and oneshot.shape[0] > 1:
        shifted = np.empty_like(oneshot)
        shifted[0] = (1.0 - frac) * oneshot[0]
        shifted[1:] = (1.0 - frac) * oneshot[1:] + frac * oneshot[:-1]
    else:
        shifted = oneshot

    src_start = max(0, -idx0)
    dst_start = max(0, idx0)
    copy_len = min(shifted.shape[0] - src_start, buffer.shape[0] - dst_start)
    if copy_len > 0:
        buffer[dst_start : dst_start + copy_len] += shifted[src_start : src_start + copy_len] * gain


def resynthesize_drum_transients(
    drums_wav_path: Path | str,
    output_dir: Path | str,
    *,
    oneshots_dir: Path | str | None = None,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    kick_threshold_ratio: float = 0.25,
    snare_threshold_ratio: float = 0.22,
    min_inter_onset_ms: float = 75.0,
    top_hpf_hz: float = 2800.0,
) -> DrumResynthResult:
    """Detect kick/snare transients with sub-ms refinement and render 24-bit resynthesized stems.

    Writes `kick_resynth.wav`, `snare_resynth.wav`, `drums_top_pocket.wav`, and `drum_onsets.json`.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os_dir = Path(oneshots_dir) if oneshots_dir is not None else None

    stereo, sr = load_stereo_resampled(drums_wav_path, target_sample_rate=target_sample_rate)
    n_samples = stereo.shape[0]
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])

    # Band-split zero-phase filtering (zero group delay -> preserves transient timing)
    low_band = _bandpass_mono(mono, sr, 30.0, 140.0)
    mid_high_band = _bandpass_mono(mono, sr, 180.0, 4500.0)

    kick_times, kick_raw_amps = _detect_band_onsets(
        low_band,
        sr,
        window_ms=10.0,
        hop_ms=1.0,
        threshold_ratio=kick_threshold_ratio,
        min_inter_onset_ms=min_inter_onset_ms,
    )
    cand_snare_times, cand_snare_amps = _detect_band_onsets(
        mid_high_band,
        sr,
        window_ms=6.0,
        hop_ms=1.0,
        threshold_ratio=snare_threshold_ratio,
        min_inter_onset_ms=min_inter_onset_ms,
    )

    # Filter out false snare triggers caused solely by a kick's brief high-frequency beater click
    snare_times: list[float] = []
    snare_raw_amps: list[float] = []
    eval_win = max(16, round(0.030 * sr))
    for st, s_amp in zip(cand_snare_times, cand_snare_amps, strict=True):
        coincides_kick = any(abs(st - kt) <= 0.014 for kt in kick_times)
        if coincides_kick:
            s0 = round(st * sr)
            s1 = min(n_samples, s0 + eval_win)
            low_rms = float(np.sqrt(np.mean(low_band[s0:s1] ** 2))) if s1 > s0 else 0.0
            mid_rms = float(np.sqrt(np.mean(mid_high_band[s0:s1] ** 2))) if s1 > s0 else 0.0
            # Keep genuine simultaneous kick+snare hits; reject weak kick-click bleed
            if low_rms > 1e-6 and (mid_rms / low_rms) < 0.42:
                continue
        snare_times.append(st)
        snare_raw_amps.append(s_amp)

    # Normalize per-hit velocities while preserving dynamic contrast
    def _normalize_velocities(raw: list[float]) -> list[float]:
        if not raw:
            return []
        max_a = max(raw) + 1e-12
        return [float(np.clip(a / max_a, 0.15, 1.0)) for a in raw]

    kick_vels = _normalize_velocities(kick_raw_amps)
    snare_vels = _normalize_velocities(snare_raw_amps)

    kick_os, used_k = _load_oneshot_or_fallback(os_dir, "kick.wav", synth_ukg_kick_oneshot, sr)
    snare_os, used_s = _load_oneshot_or_fallback(os_dir, "snare.wav", synth_ukg_snare_oneshot, sr)
    clap_os, used_c = _load_oneshot_or_fallback(os_dir, "clap.wav", synth_ukg_clap_oneshot, sr)
    # Subtle 18% clap layer on snare hits gives crisp club transient snap when clap is present
    if used_c:
        max_len = max(snare_os.shape[0], clap_os.shape[0])
        layered = np.zeros((max_len, 2), dtype=np.float64)
        layered[: snare_os.shape[0]] += snare_os
        layered[: clap_os.shape[0]] += clap_os * 0.25
        pk = float(np.max(np.abs(layered))) + 1e-12
        snare_os = (layered / pk) * 0.90

    kick_buf = np.zeros((n_samples, 2), dtype=np.float64)
    for kt, kv in zip(kick_times, kick_vels, strict=True):
        _place_oneshot_fractional(kick_buf, kick_os, kt, kv * 0.90, sr)

    snare_buf = np.zeros((n_samples, 2), dtype=np.float64)
    for st, sv in zip(snare_times, snare_vels, strict=True):
        _place_oneshot_fractional(snare_buf, snare_os, st, sv * 0.85, sr)

    # Preserve original cymbals/shakers/air pocket cleanly above top_hpf_hz
    drums_top = _lr4_highpass(stereo, sr, top_hpf_hz)

    for buf in (kick_buf, snare_buf, drums_top):
        pk = float(np.max(np.abs(buf))) if buf.size > 0 else 0.0
        if pk > 0.99:
            buf *= 0.99 / pk

    kick_path = out_dir / "kick_resynth.wav"
    snare_path = out_dir / "snare_resynth.wav"
    top_path = out_dir / "drums_top_pocket.wav"
    onsets_path = out_dir / "drum_onsets.json"

    sf.write(str(kick_path), kick_buf, sr, subtype="PCM_24")
    sf.write(str(snare_path), snare_buf, sr, subtype="PCM_24")
    sf.write(str(top_path), drums_top, sr, subtype="PCM_24")

    result = DrumResynthResult(
        kick_path=kick_path,
        snare_path=snare_path,
        drums_top_path=top_path,
        onsets_json_path=onsets_path,
        sample_rate=sr,
        kick_times_sec=tuple(kick_times),
        snare_times_sec=tuple(snare_times),
        kick_velocities=tuple(kick_vels),
        snare_velocities=tuple(snare_vels),
        custom_oneshots_used=bool(used_k or used_s or used_c),
    )
    onsets_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
