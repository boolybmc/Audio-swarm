"""Deterministic CPU DSP physics, rhythm, key, loudness, and structure extraction.

Uses exclusively NumPy, SciPy, librosa, soundfile, and pyloudnorm (zero torch,
madmom, tensorflow, crepe, or paddlepaddle dependencies).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyloudnorm as pyln  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.contracts import SegmentLabel, SegmentMarker

# Krumhansl-Schmuckler tonal key profiles (C=0 .. B=11)
_KS_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Pitch class index (0=C .. 11=B) -> (Camelot code, musical key name)
_MAJOR_CAMELOT: tuple[tuple[str, str], ...] = (
    ("8B", "C major"),
    ("3B", "Db major"),
    ("10B", "D major"),
    ("5B", "Eb major"),
    ("12B", "E major"),
    ("7B", "F major"),
    ("2B", "F# major"),
    ("9B", "G major"),
    ("4B", "Ab major"),
    ("11B", "A major"),
    ("6B", "Bb major"),
    ("1B", "B major"),
)
_MINOR_CAMELOT: tuple[tuple[str, str], ...] = (
    ("5A", "C minor"),
    ("12A", "C# minor"),
    ("7A", "D minor"),
    ("2A", "Eb minor"),
    ("9A", "E minor"),
    ("4A", "F minor"),
    ("11A", "F# minor"),
    ("6A", "G minor"),
    ("1A", "Ab minor"),
    ("8A", "A minor"),
    ("3A", "Bb minor"),
    ("10A", "B minor"),
)


@dataclass(frozen=True)
class LoudnessMetrics:
    """Loudness and dynamics physics for an audio signal."""

    integrated_lufs: float
    true_peak_dbtp: float
    crest_factor_db: float


@dataclass(frozen=True)
class RhythmMetrics:
    """Tempo, beat grid, downbeat, and swing estimates."""

    bpm: float
    bpm_confidence: float
    downbeat_sec: float
    beat_grid_sec: list[float]
    swing_ratio_pct: float


def load_stereo_audio(audio_path: Path) -> tuple[NDArray[np.float64], int]:
    """Load an audio file as a float64 stereo array of shape `(num_samples, 2)`."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    raw_audio, sample_rate = sf.read(str(audio_path), dtype="float64", always_2d=True)
    audio = np.asarray(raw_audio, dtype=np.float64)
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sr}")
    if audio.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    stereo = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
    return np.ascontiguousarray(stereo, dtype=np.float64), sr


def to_mono(stereo: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum a stereo `(N, 2)` array to mono `(N,)`."""
    if stereo.ndim == 1:
        return np.asarray(stereo, dtype=np.float64)
    return np.asarray(np.mean(stereo[:, :2], axis=1), dtype=np.float64)


def compute_sub_mono_correlation(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    cutoff_hz: float = 120.0,
) -> float:
    """Compute stereo phase correlation of sub-bass content below `cutoff_hz` in [-1.0, 1.0]."""
    if stereo.ndim != 2 or stereo.shape[1] < 2:
        raise ValueError("Expected stereo array with shape (num_samples, 2)")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    nyquist = sample_rate / 2.0
    normalized_cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
    sos = signal.butter(4, normalized_cutoff, btype="low", output="sos")

    left = stereo[:, 0]
    right = stereo[:, 1]
    if stereo.shape[0] > 32:
        left_sub = np.asarray(signal.sosfiltfilt(sos, left), dtype=np.float64)
        right_sub = np.asarray(signal.sosfiltfilt(sos, right), dtype=np.float64)
    else:
        left_sub = np.asarray(signal.sosfilt(sos, left), dtype=np.float64)
        right_sub = np.asarray(signal.sosfilt(sos, right), dtype=np.float64)

    denom = float(np.linalg.norm(left_sub) * np.linalg.norm(right_sub))
    if denom <= 1e-12:
        return 1.0

    corr = float(np.dot(left_sub, right_sub) / denom)
    return max(-1.0, min(1.0, corr))


def compute_loudness_metrics(
    stereo: NDArray[np.float64],
    sample_rate: int,
) -> LoudnessMetrics:
    """Compute ITU-R BS.1770 integrated LUFS, 4x-oversampled true peak dBTP, and crest factor dB."""
    if stereo.ndim != 2 or stereo.shape[1] < 2:
        raise ValueError("Expected stereo array with shape (num_samples, 2)")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    min_samples_for_lufs = math.ceil(0.5 * sample_rate)
    if stereo.shape[0] < min_samples_for_lufs:
        pad_len = min_samples_for_lufs - stereo.shape[0]
        lufs_input = np.pad(stereo, ((0, pad_len), (0, 0)), mode="constant")
    else:
        lufs_input = stereo

    meter = pyln.Meter(sample_rate)
    raw_lufs = float(meter.integrated_loudness(lufs_input))
    integrated_lufs = raw_lufs if math.isfinite(raw_lufs) else -70.0

    oversampled = np.asarray(
        signal.resample_poly(stereo, up=4, down=1, axis=0),
        dtype=np.float64,
    )
    peak_oversampled = float(np.max(np.abs(oversampled)))
    true_peak_dbtp = 20.0 * math.log10(peak_oversampled) if peak_oversampled > 1e-12 else -120.0

    sample_peak = float(np.max(np.abs(stereo)))
    rms = float(np.sqrt(np.mean(np.square(stereo))))
    crest_factor_db = (
        20.0 * math.log10(sample_peak / rms) if rms > 1e-12 and sample_peak > 1e-12 else 0.0
    )

    return LoudnessMetrics(
        integrated_lufs=round(integrated_lufs, 3),
        true_peak_dbtp=round(true_peak_dbtp, 3),
        crest_factor_db=round(max(0.0, crest_factor_db), 3),
    )


def _extract_scalar_tempo(tempo: Any) -> float:
    if isinstance(tempo, np.ndarray):
        if tempo.size == 0:
            return 0.0
        return float(tempo.reshape(-1)[0])
    return float(tempo)


def _refine_bpm_subframe_parabolic(
    mono: NDArray[np.float64],
    sample_rate: int,
    coarse_bpm: float,
) -> float:
    """Refine coarse librosa hop=512 BPM to <=0.1 BPM using parabolic autocorrelation at hop=128.

    At 48 kHz and hop_length=512, integer frame lags quantize BPM in ~2.8-3.3 BPM steps
    (e.g., 125.0, 127.84, 130.81, 133.93, 137.20), causing false micro-snap stretches on
    already-locked 126/130/136 BPM club tracks. Refining the onset-envelope autocorrelation
    peak around ``coarse_bpm`` at hop=128 eliminates bin quantization deterministically.
    """
    if not math.isfinite(coarse_bpm) or not (55.0 <= coarse_bpm <= 220.0):
        return coarse_bpm
    hop_fine = 128
    if sample_rate <= 0 or mono.shape[0] < hop_fine * 64:
        return coarse_bpm
    try:
        onset_fine = np.asarray(
            librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop_fine),
            dtype=np.float64,
        )
        if onset_fine.size < 64 or float(np.max(onset_fine)) <= 1e-8:
            return coarse_bpm
        fps = float(sample_rate) / float(hop_fine)
        expected_lag = (60.0 * fps) / float(coarse_bpm)
        search_lo = max(2, math.floor(expected_lag * 0.93))
        search_hi = math.ceil(expected_lag * 1.07)
        max_size = min(onset_fine.size, search_hi + 4)
        if max_size <= search_hi + 1 or search_hi <= search_lo:
            return coarse_bpm
        ac = np.asarray(
            librosa.autocorrelate(onset_fine, max_size=max_size),
            dtype=np.float64,
        )
        if ac.size <= search_hi + 1 or float(ac[0]) <= 1e-12:
            return coarse_bpm
        window = ac[search_lo : search_hi + 1]
        if window.size < 3:
            return coarse_bpm
        local_idx = int(np.argmax(window))
        peak_lag = search_lo + local_idx
        if peak_lag <= 1 or peak_lag >= ac.size - 1:
            return coarse_bpm
        y0 = float(ac[peak_lag - 1])
        y1 = float(ac[peak_lag])
        y2 = float(ac[peak_lag + 1])
        # Require a true local maximum with meaningful autocorrelation prominence
        if y1 < y0 or y1 < y2 or (y1 / float(ac[0])) < 0.03:
            return coarse_bpm
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        refined_lag = float(peak_lag) + delta
        if refined_lag <= 0.0:
            return coarse_bpm
        refined_bpm = (60.0 * fps) / refined_lag
        if math.isfinite(refined_bpm) and abs(refined_bpm - coarse_bpm) <= coarse_bpm * 0.075:
            return round(refined_bpm, 2)
    except Exception:
        return coarse_bpm
    return coarse_bpm


def estimate_rhythm_and_grid(
    mono: NDArray[np.float64],
    sample_rate: int,
) -> RhythmMetrics:
    """Estimate BPM, confidence, downbeat, beat grid, and 16th/8th swing ratio percentage."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    duration_sec = float(mono.shape[0]) / float(sample_rate)
    hop_length = 512

    if float(np.max(np.abs(mono))) <= 1e-9:
        fallback_bpm = 128.0
        step = 60.0 / fallback_bpm
        fallback_grid = [round(i * step, 4) for i in range(max(1, int(duration_sec / step)))]
        return RhythmMetrics(
            bpm=fallback_bpm,
            bpm_confidence=0.0,
            downbeat_sec=0.0,
            beat_grid_sec=fallback_grid,
            swing_ratio_pct=50.0,
        )

    onset_env = np.asarray(
        librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop_length),
        dtype=np.float64,
    )
    tempo_raw, beat_times_raw = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sample_rate,
        hop_length=hop_length,
        units="time",
    )

    bpm = _extract_scalar_tempo(tempo_raw)
    if not math.isfinite(bpm) or bpm <= 0.0:
        bpm = 128.0
    else:
        bpm = _refine_bpm_subframe_parabolic(mono, sample_rate, bpm)

    beat_times = [
        round(float(t), 4) for t in np.asarray(beat_times_raw, dtype=np.float64) if t >= 0
    ]
    if not beat_times:
        step = 60.0 / bpm
        beat_times = [round(i * step, 4) for i in range(max(1, int(duration_sec / step)))]

    downbeat_sec = max(0.0, beat_times[0])

    # Confidence from beat interval regularity and onset prominence
    if len(beat_times) >= 3:
        intervals = np.diff(np.asarray(beat_times, dtype=np.float64))
        mean_interval = float(np.mean(intervals))
        std_interval = float(np.std(intervals))
        cv = std_interval / mean_interval if mean_interval > 1e-6 else 1.0
        regularity = 1.0 / (1.0 + 4.0 * cv)
    elif len(beat_times) == 2:
        regularity = 0.6
    else:
        regularity = 0.25

    env_mean = float(np.mean(onset_env))
    env_max = float(np.max(onset_env))
    onset_prominence = min(1.0, (env_max / (env_mean + 1e-9)) / 6.0) if env_max > 1e-9 else 0.0
    bpm_confidence = max(0.0, min(1.0, round(0.7 * regularity + 0.3 * onset_prominence, 4)))

    # 1. Primary: 16th-note UKG hi-hat swing detector on >2200 Hz HPF onset envelope
    hihat_swing_ratios: list[float] = []
    nyquist = 0.5 * float(sample_rate)
    if len(beat_times) >= 2 and mono.shape[0] > 256 and nyquist > 2600.0:
        hp_hop = 128
        sos_hp = np.asarray(
            signal.butter(2, min(0.92, 2200.0 / nyquist), btype="highpass", output="sos"),
            dtype=np.float64,
        )
        hp_mono = np.asarray(signal.sosfiltfilt(sos_hp, mono), dtype=np.float64)
        if float(np.max(np.abs(hp_mono))) > 1e-7:
            hihat_env = np.asarray(
                librosa.onset.onset_strength(y=hp_mono, sr=sample_rate, hop_length=hp_hop),
                dtype=np.float64,
            )
            if hihat_env.size > 0 and float(np.max(hihat_env)) > 1e-7:
                hihat_times = np.asarray(
                    librosa.frames_to_time(
                        np.arange(hihat_env.shape[0]), sr=sample_rate, hop_length=hp_hop
                    ),
                    dtype=np.float64,
                )
                hihat_thresh = max(1e-6, float(np.percentile(hihat_env, 65)))
                for start_t, end_t in itertools.pairwise(beat_times):
                    span = end_t - start_t
                    if span <= 0.25:
                        continue
                    for win_lo, win_hi, base_frac in (
                        (0.18, 0.40, 0.0),
                        (0.68, 0.90, 0.5),
                    ):
                        mask = (hihat_times >= start_t + win_lo * span) & (
                            hihat_times <= start_t + win_hi * span
                        )
                        if not np.any(mask):
                            continue
                        vals = hihat_env[mask]
                        p_idx = int(np.argmax(vals))
                        if float(vals[p_idx]) > hihat_thresh:
                            p_time = float(hihat_times[mask][p_idx])
                            frac = (p_time - start_t) / span
                            ratio_pct = ((frac - base_frac) / 0.5) * 100.0
                            hihat_swing_ratios.append(ratio_pct)

    if len(hihat_swing_ratios) >= 8:
        raw_swing = float(np.median(hihat_swing_ratios))
        swing_ratio_pct = round(max(48.0, min(72.0, raw_swing)), 2)
    else:
        # 2. Fallback: full-band 8th-note offbeat midpoint estimator in [0.45, 0.75]
        frame_times = np.asarray(
            librosa.frames_to_time(
                np.arange(onset_env.shape[0]), sr=sample_rate, hop_length=hop_length
            ),
            dtype=np.float64,
        )
        swing_ratios: list[float] = []
        if len(beat_times) >= 2 and onset_env.size > 0:
            threshold = float(np.percentile(onset_env, 60))
            for start_t, end_t in itertools.pairwise(beat_times):
                span = end_t - start_t
                if span <= 0.15:
                    continue
                window_start = start_t + 0.45 * span
                window_end = start_t + 0.75 * span
                mask = (frame_times >= window_start) & (frame_times <= window_end)
                if not np.any(mask):
                    continue
                window_vals = onset_env[mask]
                peak_idx = int(np.argmax(window_vals))
                if float(window_vals[peak_idx]) > threshold:
                    peak_time = float(frame_times[mask][peak_idx])
                    swing_ratios.append(((peak_time - start_t) / span) * 100.0)

        raw_swing = float(np.median(swing_ratios)) if swing_ratios else 50.0
        swing_ratio_pct = round(max(45.0, min(75.0, raw_swing)), 2)

    return RhythmMetrics(
        bpm=round(bpm, 2),
        bpm_confidence=bpm_confidence,
        downbeat_sec=round(downbeat_sec, 4),
        beat_grid_sec=beat_times,
        swing_ratio_pct=swing_ratio_pct,
    )


def estimate_key_camelot(
    mono: NDArray[np.float64],
    sample_rate: int,
) -> tuple[str, str]:
    """Estimate musical key and Camelot notation (`1A`-`12B`) via chroma correlation."""
    if float(np.max(np.abs(mono))) <= 1e-9:
        return "8A", "A minor"

    n_fft = 8192 if mono.shape[0] >= 8192 else max(512, 1 << (mono.shape[0].bit_length() - 1))
    chroma = np.asarray(
        librosa.feature.chroma_stft(y=mono, sr=sample_rate, n_fft=n_fft),
        dtype=np.float64,
    )
    chroma_mean = np.mean(chroma, axis=1)
    if float(np.linalg.norm(chroma_mean)) <= 1e-12:
        return "8A", "A minor"

    chroma_centered = chroma_mean - float(np.mean(chroma_mean))
    chroma_norm = float(np.linalg.norm(chroma_centered))
    if chroma_norm <= 1e-12:
        return "8A", "A minor"

    best_score = -2.0
    best_pair: tuple[str, str] = ("8A", "A minor")

    for tonic in range(12):
        for profile, mapping in (
            (_KS_MAJOR_PROFILE, _MAJOR_CAMELOT),
            (_KS_MINOR_PROFILE, _MINOR_CAMELOT),
        ):
            rotated = np.roll(profile, tonic)
            prof_centered = rotated - float(np.mean(rotated))
            prof_norm = float(np.linalg.norm(prof_centered))
            score = float(np.dot(chroma_centered, prof_centered) / (chroma_norm * prof_norm))
            if score > best_score:
                best_score = score
                best_pair = mapping[tonic]

    return best_pair


def estimate_structural_segments(
    mono: NDArray[np.float64],
    sample_rate: int,
    *,
    bpm: float,
    downbeat_sec: float = 0.0,
) -> list[SegmentMarker]:
    """Partition an audio track into bar-aligned structural `SegmentMarker`s."""
    duration_sec = float(mono.shape[0]) / float(sample_rate)
    if duration_sec <= 0.0 or bpm <= 0.0:
        return []

    bar_sec = 4.0 * (60.0 / bpm)
    usable_duration = max(duration_sec - downbeat_sec, 0.05)
    total_bars = max(1, round(usable_duration / bar_sec))

    if total_bars < 4:
        return [
            SegmentMarker(
                label="drop",
                start_sec=0.0,
                end_sec=round(duration_sec, 4),
                start_bar=0,
                end_bar=total_bars,
            )
        ]

    # Compute RMS energy per bar
    bar_energies: list[float] = []
    for bar_idx in range(total_bars):
        start_sample = min(mono.shape[0] - 1, int((downbeat_sec + bar_idx * bar_sec) * sample_rate))
        end_sample = min(
            mono.shape[0],
            max(start_sample + 1, int((downbeat_sec + (bar_idx + 1) * bar_sec) * sample_rate)),
        )
        segment = mono[start_sample:end_sample]
        bar_energies.append(float(np.sqrt(np.mean(np.square(segment)))))

    max_energy = max(bar_energies) if bar_energies else 1.0
    if max_energy <= 1e-12:
        return [
            SegmentMarker(
                label="intro",
                start_sec=0.0,
                end_sec=round(duration_sec, 4),
                start_bar=0,
                end_bar=total_bars,
            )
        ]

    # Divide into 4 energy-informed structural sections (intro, build, drop, outro)
    intro_end = max(1, total_bars // 4)
    build_end = max(intro_end + 1, total_bars // 2)
    drop_end = max(build_end + 1, (3 * total_bars) // 4)
    if drop_end >= total_bars:
        drop_end = total_bars - 1

    boundaries: list[tuple[SegmentLabel, int, int]] = [
        ("intro", 0, intro_end),
        ("build", intro_end, build_end),
        ("drop", build_end, drop_end),
        ("outro", drop_end, total_bars),
    ]

    # Relabel highest-energy middle section as drop and lowest-energy middle section as break
    section_means = [
        float(np.mean(bar_energies[start_b:end_b])) for _, start_b, end_b in boundaries
    ]
    peak_idx = int(np.argmax(section_means))
    markers: list[SegmentMarker] = []
    for idx, (default_label, start_bar, end_bar) in enumerate(boundaries):
        if end_bar <= start_bar:
            continue
        start_sec = 0.0 if start_bar == 0 else min(duration_sec, downbeat_sec + start_bar * bar_sec)
        end_sec = (
            duration_sec
            if end_bar == total_bars
            else min(duration_sec, downbeat_sec + end_bar * bar_sec)
        )
        if end_sec <= start_sec:
            continue
        label: SegmentLabel = "drop" if idx == peak_idx else default_label
        markers.append(
            SegmentMarker(
                label=label,
                start_sec=round(start_sec, 4),
                end_sec=round(end_sec, 4),
                start_bar=start_bar,
                end_bar=end_bar,
            )
        )

    return markers
