"""Hybrid Stem-Level Club Humanizer & De-AI Finisher (pure NumPy/SciPy, $0 extra GPU).

Addresses the primary acoustic tells that expose AI-generated club tracks on real PA systems:
1. Dynamic transient-preserving attenuation of sustained 6-14 kHz diffusion/RVQ shimmer.
2. Dynamic 210-420 Hz low-mid mud carving (only applied when congestion exceeds clean baseline).
3. Dual-envelope drum transient shaping (punchy attack restoration + smeared-tail tightening).
4. Authentic 35-130 Hz kick-envelope-triggered sidechain ducking on bass & synth stems.
5. Subtle asymmetric even-order analog console/tape warmth above 130 Hz + M/S width >250 Hz.
6. Isolated vocal stem de-essing, 95 Hz HPF, and studio presence polish.

Uses exclusively `numpy`, `scipy`, and `soundfile` — NEVER `pedalboard`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndimage  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.mcp_dsp_analyzer import load_stereo_audio


@dataclass(frozen=True)
class ClubHumanizerConfig:
    """Parameters governing deterministic 2-bus and 4-stem club humanization."""

    shimmer_strength: float = 0.55
    mud_cut_db: float = 1.8
    drum_transient_attack: float = 0.32
    drum_sustain_tighten: float = 0.14
    kick_sidechain_bass_db: float = 3.4
    kick_sidechain_other_db: float = 1.6
    sidechain_release_ms: float = 110.0
    analog_drive: float = 0.20
    stereo_width_above_250hz: float = 1.16
    headroom_dbfs: float = -1.5
    bass_harmonic_drive: float = 0.32
    bass_sub_projection: float = 0.24


@dataclass(frozen=True)
class LongHorizonDriftReport:
    """Measures late-song (>55%) HF air dulling and stereo narrowing vs early body (15-50%)."""

    duration_sec: float = 0.0
    hf_air_drift_db: float = 0.0
    stereo_width_drift_pct: float = 0.0
    needs_compensation: bool = False
    air_boost_applied_db: float = 0.0
    width_boost_applied: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": round(self.duration_sec, 2),
            "hf_air_drift_db": round(self.hf_air_drift_db, 3),
            "stereo_width_drift_pct": round(self.stereo_width_drift_pct, 2),
            "needs_compensation": bool(self.needs_compensation),
            "air_boost_applied_db": round(self.air_boost_applied_db, 3),
            "width_boost_applied": round(self.width_boost_applied, 3),
        }


@dataclass(frozen=True)
class EarPleasureReport:
    """Psychoacoustic ear-pleasure & arrangement-evolution metrics (Fletcher-Munson grounded)."""

    ear_harshness_2p5_5khz: float = 0.0
    chest_warmth_100_220hz: float = 0.0
    loop_monotony_index: float = 0.0
    drop_breath_contrast_db: float = 0.0
    ear_pleasure_score: float = 7.0
    mono_sub_correlation: float = 1.0
    small_speaker_bass_translation: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return {
            "ear_harshness_2p5_5khz": round(self.ear_harshness_2p5_5khz, 4),
            "chest_warmth_100_220hz": round(self.chest_warmth_100_220hz, 4),
            "loop_monotony_index": round(self.loop_monotony_index, 4),
            "drop_breath_contrast_db": round(self.drop_breath_contrast_db, 2),
            "ear_pleasure_score": round(self.ear_pleasure_score, 2),
            "mono_sub_correlation": round(self.mono_sub_correlation, 4),
            "small_speaker_bass_translation": round(self.small_speaker_bass_translation, 4),
        }


@dataclass(frozen=True)
class ClubHumanizerResult:
    """Telemetry and output path from `humanize_club_mix_2bus` or `humanize_club_stems_mixdown`."""

    output_path: Path
    mode: str
    sample_rate: int
    shimmer_index_before: float
    shimmer_index_after: float
    mud_ratio_before: float
    mud_ratio_after: float
    crest_before_db: float
    crest_after_db: float
    sidechain_duck_db: float
    stems_processed: tuple[str, ...]
    vocal_demask_db: float = 0.0
    dub_bleed_suppression_db: float = 0.0
    crate_eq_applied: bool = False
    long_horizon_hf_drift_db: float = 0.0
    long_horizon_width_drift_pct: float = 0.0
    long_horizon_compensated: bool = False
    bass_harmonic_projected: bool = False
    console_bus_glue_gr_db: float = 0.0
    ear_harshness_tamed_db: float = 0.0
    ear_pleasure_score_after: float = 0.0
    stem_rebalance_drums_db: float = 0.0
    stem_rebalance_other_db: float = 0.0
    dub_space_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "mode": self.mode,
            "sample_rate": int(self.sample_rate),
            "shimmer_index_before": round(self.shimmer_index_before, 4),
            "shimmer_index_after": round(self.shimmer_index_after, 4),
            "mud_ratio_before": round(self.mud_ratio_before, 4),
            "mud_ratio_after": round(self.mud_ratio_after, 4),
            "crest_before_db": round(self.crest_before_db, 2),
            "crest_after_db": round(self.crest_after_db, 2),
            "sidechain_duck_db": round(self.sidechain_duck_db, 2),
            "stems_processed": list(self.stems_processed),
            "vocal_demask_db": round(self.vocal_demask_db, 2),
            "dub_bleed_suppression_db": round(self.dub_bleed_suppression_db, 2),
            "crate_eq_applied": bool(self.crate_eq_applied),
            "long_horizon_hf_drift_db": round(self.long_horizon_hf_drift_db, 3),
            "long_horizon_width_drift_pct": round(self.long_horizon_width_drift_pct, 2),
            "long_horizon_compensated": bool(self.long_horizon_compensated),
            "bass_harmonic_projected": bool(self.bass_harmonic_projected),
            "console_bus_glue_gr_db": round(self.console_bus_glue_gr_db, 3),
            "ear_harshness_tamed_db": round(self.ear_harshness_tamed_db, 3),
            "ear_pleasure_score_after": round(self.ear_pleasure_score_after, 2),
            "stem_rebalance_drums_db": round(self.stem_rebalance_drums_db, 2),
            "stem_rebalance_other_db": round(self.stem_rebalance_other_db, 2),
            "dub_space_applied": bool(self.dub_space_applied),
        }


def _ensure_stereo(audio: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(audio, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected stereo array with shape (num_samples, 2)")
    return np.ascontiguousarray(arr[:, :2], dtype=np.float64)


def _safe_sos_apply(
    sos: NDArray[np.float64],
    stereo: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply SOS filter zero-phase when length permits, else forward-only safely."""
    n_samples = stereo.shape[0]
    padlen_needed = 3 * (2 * sos.shape[0] + 1)
    if n_samples > max(64, padlen_needed + 4):
        left = np.asarray(signal.sosfiltfilt(sos, stereo[:, 0]), dtype=np.float64)
        right = np.asarray(signal.sosfiltfilt(sos, stereo[:, 1]), dtype=np.float64)
    else:
        left = np.asarray(signal.sosfilt(sos, stereo[:, 0]), dtype=np.float64)
        right = np.asarray(signal.sosfilt(sos, stereo[:, 1]), dtype=np.float64)
    return np.column_stack([left, right])


def _compute_crest_db(stereo: NDArray[np.float64]) -> float:
    data = _ensure_stereo(stereo)
    if data.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(data))))
    peak = float(np.max(np.abs(data)))
    if rms <= 1e-12 or peak <= 1e-12:
        return 0.0
    return round(20.0 * math.log10(peak / rms), 2)


def _safe_headroom_normalize(
    stereo: NDArray[np.float64],
    *,
    headroom_dbfs: float = -1.5,
) -> NDArray[np.float64]:
    data = _ensure_stereo(stereo)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    ceiling = 10.0 ** (float(headroom_dbfs) / 20.0)
    if peak > ceiling and peak > 1e-12:
        data = data * (ceiling / peak)
    return np.ascontiguousarray(np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0))


def measure_hf_shimmer_and_mud(
    stereo: NDArray[np.float64],
    sample_rate: int,
) -> tuple[float, float]:
    """Measure 6-14 kHz diffusion shimmer index and 200-450 Hz low-mid mud ratio (both 0.0-1.0)."""
    data = _ensure_stereo(stereo)
    if sample_rate <= 0 or data.shape[0] < 64:
        return 0.0, 0.0
    mono = 0.5 * (data[:, 0] + data[:, 1])
    if float(np.max(np.abs(mono))) <= 1e-12:
        return 0.0, 0.0

    max_fft = min(mono.size, int(sample_rate) * 12)
    start = max(0, (mono.size - max_fft) // 2)
    seg = mono[start : start + max_fft]
    win = np.hanning(seg.size)
    psd = np.square(np.abs(np.fft.rfft(seg * win)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sample_rate))

    total_e = float(np.sum(psd)) + 1e-18
    hf_high = min(14000.0, 0.48 * float(sample_rate))
    hf_mask = (freqs >= 6000.0) & (freqs <= hf_high)
    if np.any(hf_mask):
        hf_psd = psd[hf_mask]
        hf_mean = float(np.mean(hf_psd))
        hf_energy_share = float(np.sum(hf_psd) / total_e)
        if hf_mean > 1e-18:
            geo_mean = float(np.exp(np.mean(np.log(hf_psd + 1e-18))))
            flatness = max(0.0, min(1.0, geo_mean / (hf_mean + 1e-18)))
        else:
            flatness = 0.0
        # Strictly monotonic energy-weighted flatness catches noisy 6-14 kHz AI fizz
        energy_weight = hf_energy_share / (hf_energy_share + 0.08)
        shimmer_index = max(0.0, min(1.0, flatness * energy_weight))
    else:
        shimmer_index = 0.0

    mud_mask = (freqs >= 200.0) & (freqs <= 450.0)
    ref_mask = (freqs >= 60.0) & (freqs <= min(4000.0, 0.48 * float(sample_rate)))
    if np.any(mud_mask) and np.any(ref_mask):
        mud_e = float(np.sum(psd[mud_mask]))
        ref_e = float(np.sum(psd[ref_mask])) + 1e-18
        mud_ratio = max(0.0, min(1.0, mud_e / ref_e))
    else:
        mud_ratio = 0.0

    return round(shimmer_index, 4), round(mud_ratio, 4)


def attenuate_diffusion_shimmer(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    strength: float = 0.55,
) -> NDArray[np.float64]:
    """Adaptively attenuate sustained 6-14 kHz AI fizz while preserving clean hi-hats & attacks."""
    data = _ensure_stereo(stereo)
    clamped_strength = max(0.0, min(1.0, float(strength)))
    nyquist = 0.5 * float(sample_rate)
    if (
        clamped_strength <= 0.0
        or sample_rate <= 0
        or data.shape[0] <= 64
        or nyquist <= 6500.0
        or float(np.max(np.abs(data))) <= 1e-12
    ):
        return data.copy()

    shimmer_idx, _ = measure_hf_shimmer_and_mud(data, sample_rate)
    if shimmer_idx <= 0.015:
        adaptive_scale = 0.25 * (shimmer_idx / 0.015)
    elif shimmer_idx <= 0.025:
        adaptive_scale = 0.25 + 0.75 * ((shimmer_idx - 0.015) / 0.010)
    else:
        adaptive_scale = 1.0
    effective_strength = clamped_strength * adaptive_scale
    if effective_strength <= 1e-4:
        return data.copy()

    low_norm = min(0.92, 6000.0 / nyquist)
    high_norm = min(0.96, min(14000.0, 0.46 * float(sample_rate)) / nyquist)
    if high_norm <= low_norm + 0.01:
        return data.copy()

    sos_hf = np.asarray(
        signal.butter(2, [low_norm, high_norm], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    hf_band = _safe_sos_apply(sos_hf, data)
    hf_mono = 0.5 * (np.abs(hf_band[:, 0]) + np.abs(hf_band[:, 1]))

    fast_win = max(3, round(0.003 * float(sample_rate)))
    slow_win = max(fast_win + 2, round(0.035 * float(sample_rate)))
    fast_env = np.asarray(
        ndimage.uniform_filter1d(hf_mono, size=fast_win, mode="nearest"), dtype=np.float64
    )
    slow_env = np.asarray(
        ndimage.uniform_filter1d(hf_mono, size=slow_win, mode="nearest"), dtype=np.float64
    )

    transient_mask = np.clip((fast_env - slow_env) / (slow_env + 1e-7), 0.0, 1.0)
    sustained_mask = 1.0 - transient_mask
    gain_db = -4.5 * effective_strength * sustained_mask
    hf_gain = np.power(10.0, gain_db / 20.0)
    return np.ascontiguousarray((data - hf_band) + hf_band * hf_gain[:, np.newaxis])


def carve_low_mid_mud(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    cut_db: float = 1.8,
) -> NDArray[np.float64]:
    """Dynamically carve 210-420 Hz low-mid congestion scaled to measured mud excess."""
    data = _ensure_stereo(stereo)
    target_cut = max(0.0, min(6.0, float(cut_db)))
    nyquist = 0.5 * float(sample_rate)
    if (
        target_cut <= 0.0
        or sample_rate <= 0
        or data.shape[0] <= 64
        or nyquist <= 600.0
        or float(np.max(np.abs(data))) <= 1e-12
    ):
        return data.copy()

    _, mud_ratio = measure_hf_shimmer_and_mud(data, sample_rate)
    if mud_ratio <= 0.16:
        return data.copy()
    scale = min(1.0, (mud_ratio - 0.16) / 0.24)
    effective_cut_db = target_cut * scale

    low_norm = max(0.002, min(0.90, 210.0 / nyquist))
    high_norm = max(low_norm + 0.01, min(0.94, 420.0 / nyquist))
    sos_mud = np.asarray(
        signal.butter(2, [low_norm, high_norm], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    mud_band = _safe_sos_apply(sos_mud, data)
    mud_gain = 10.0 ** (-effective_cut_db / 20.0)
    return np.ascontiguousarray((data - mud_band) + mud_band * mud_gain)


def shape_drum_transients(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    attack_boost: float = 0.32,
    sustain_tighten: float = 0.14,
    top_sustain_tighten: float | None = None,
) -> NDArray[np.float64]:
    """2-band split drum transient shaper: punchy <180 Hz kick + crisp >1400 Hz hats/shakers."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or data.shape[0] <= 64 or float(np.max(np.abs(data))) <= 1e-12:
        return data.copy()

    def _shape_band(
        band: NDArray[np.float64],
        *,
        fast_ms: float,
        slow_ms: float,
        att: float,
        sus: float,
    ) -> NDArray[np.float64]:
        mono_abs = 0.5 * (np.abs(band[:, 0]) + np.abs(band[:, 1]))
        fast_win = max(3, round(fast_ms * 1e-3 * float(sample_rate)))
        slow_win = max(fast_win + 4, round(slow_ms * 1e-3 * float(sample_rate)))
        fast_env = np.asarray(
            ndimage.uniform_filter1d(mono_abs, size=fast_win, mode="nearest"), dtype=np.float64
        )
        slow_env = np.asarray(
            ndimage.uniform_filter1d(mono_abs, size=slow_win, mode="nearest"), dtype=np.float64
        )
        floor = max(float(np.median(slow_env)) * 0.15, 1e-6)
        attack_delta = np.clip(np.maximum(0.0, fast_env - slow_env) / (slow_env + floor), 0.0, 1.5)
        sustain_delta = np.clip(np.maximum(0.0, slow_env - fast_env) / (slow_env + floor), 0.0, 1.0)
        raw_gain = np.clip(
            1.0 + max(0.0, float(att)) * attack_delta - max(0.0, float(sus)) * sustain_delta,
            0.76,
            1.45,
        )
        smooth_win = max(3, round(0.0015 * float(sample_rate)))
        gain = np.asarray(
            ndimage.uniform_filter1d(raw_gain, size=smooth_win, mode="nearest"), dtype=np.float64
        )
        return np.ascontiguousarray(band * gain[:, np.newaxis])

    if nyquist <= 2200.0 or data.shape[0] <= 128:
        return _shape_band(data, fast_ms=3.0, slow_ms=45.0, att=attack_boost, sus=sustain_tighten)

    # Split low kick (<180 Hz) and upper hats/snare/clap (>180 Hz) so 4x4 kicks never modulate hats
    split_lo = max(0.002, min(0.85, 180.0 / nyquist))
    sos_lo = np.asarray(signal.butter(2, split_lo, btype="lowpass", output="sos"), dtype=np.float64)
    low_kick = _safe_sos_apply(sos_lo, data)
    above_180 = data - low_kick

    split_hi = max(split_lo + 0.02, min(0.90, 1400.0 / nyquist))
    sos_mid = np.asarray(
        signal.butter(2, split_hi, btype="lowpass", output="sos"), dtype=np.float64
    )
    mid_snare = _safe_sos_apply(sos_mid, above_180)
    tops_hats = above_180 - mid_snare

    eff_top_sus = (
        float(top_sustain_tighten)
        if top_sustain_tighten is not None
        else min(0.28, max(0.18, float(sustain_tighten) * 1.4))
    )
    shaped_kick = _shape_band(
        low_kick,
        fast_ms=3.5,
        slow_ms=52.0,
        att=attack_boost * 0.90,
        sus=sustain_tighten * 0.95,
    )
    shaped_mid = _shape_band(
        mid_snare,
        fast_ms=3.0,
        slow_ms=42.0,
        att=attack_boost,
        sus=sustain_tighten,
    )
    shaped_tops = _shape_band(
        tops_hats,
        fast_ms=2.0,
        slow_ms=28.0,
        att=min(0.45, attack_boost * 1.12),
        sus=eff_top_sus,
    )
    return np.ascontiguousarray(shaped_kick + shaped_mid + shaped_tops)


def align_bass_kick_sub_polarity(
    drums_stereo: NDArray[np.float64],
    bass_stereo: NDArray[np.float64],
    sample_rate: int,
) -> tuple[NDArray[np.float64], bool]:
    """Invert <115 Hz bass polarity when out of phase (corr < -0.18) with 40-100 Hz kick tail."""
    drums = _ensure_stereo(drums_stereo)
    bass = _ensure_stereo(bass_stereo)
    n_samples = min(drums.shape[0], bass.shape[0])
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or n_samples <= 256 or nyquist <= 220.0:
        return bass.copy(), False
    if (
        float(np.max(np.abs(drums[:n_samples]))) <= 1e-12
        or float(np.max(np.abs(bass[:n_samples]))) <= 1e-12
    ):
        return bass.copy(), False

    lo_n = max(0.001, min(0.80, 40.0 / nyquist))
    hi_n = max(lo_n + 0.004, min(0.88, 100.0 / nyquist))
    sos_sub = np.asarray(
        signal.butter(2, [lo_n, hi_n], btype="bandpass", output="sos"), dtype=np.float64
    )
    d_sub_st = _safe_sos_apply(sos_sub, drums[:n_samples])
    b_sub_st = _safe_sos_apply(sos_sub, bass[:n_samples])
    d_sub = 0.5 * (d_sub_st[:, 0] + d_sub_st[:, 1])
    b_sub = 0.5 * (b_sub_st[:, 0] + b_sub_st[:, 1])

    d_env = np.asarray(
        ndimage.uniform_filter1d(
            np.abs(d_sub), size=max(5, round(0.015 * float(sample_rate))), mode="nearest"
        ),
        dtype=np.float64,
    )
    mask = d_env > float(np.percentile(d_env, 80.0))
    if int(np.sum(mask)) < 64:
        return bass.copy(), False

    denom = float(np.linalg.norm(d_sub[mask]) * np.linalg.norm(b_sub[mask])) + 1e-12
    corr = float(np.dot(d_sub[mask], b_sub[mask]) / denom)
    if corr >= -0.18:
        return bass.copy(), False

    lp_cut = max(0.002, min(0.88, 115.0 / nyquist))
    sos_lp = np.asarray(signal.butter(2, lp_cut, btype="lowpass", output="sos"), dtype=np.float64)
    b_low = _safe_sos_apply(sos_lp, bass)
    b_flipped = (bass - b_low) - b_low
    return np.ascontiguousarray(b_flipped), True


def apply_kick_sidechain_ducking(
    target_stereo: NDArray[np.float64],
    drums_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    depth_db: float = 4.5,
    release_ms: float = 105.0,
    attack_ms: float = 1.5,
    lookahead_ms: float = 3.0,
    multiband_split_hz: float | None = None,
    upper_band_ratio: float = 0.30,
) -> tuple[NDArray[np.float64], float]:
    """Zero-latency 3 ms lookahead + 1.5 ms fast-attack kick-triggered sidechain ducking.

    Replaces slow symmetric 1-pole lfilter (which ducked 50-80 ms late!) with true fast-attack
    / tempo-synced-release control-rate ballistics + 3 ms lookahead so Beat 1 sub clears
    instantly for the 4x4 kick punch while snapping back tightly on the offbeat.
    """
    target = _ensure_stereo(target_stereo)
    drums = _ensure_stereo(drums_stereo)
    n_samples = min(target.shape[0], drums.shape[0])
    target_depth = max(0.0, min(12.0, float(depth_db)))
    nyquist = 0.5 * float(sample_rate)
    if (
        target_depth <= 0.0
        or sample_rate <= 0
        or n_samples <= 64
        or nyquist <= 200.0
        or float(np.max(np.abs(drums[:n_samples]))) <= 1e-12
    ):
        return target.copy(), 0.0

    low_norm = max(0.001, min(0.85, 35.0 / nyquist))
    high_norm = max(low_norm + 0.005, min(0.92, 130.0 / nyquist))
    sos_kick = np.asarray(
        signal.butter(2, [low_norm, high_norm], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    kick_band = _safe_sos_apply(sos_kick, drums[:n_samples])
    kick_mono = np.abs(0.5 * (kick_band[:, 0] + kick_band[:, 1]))

    hold_samples = max(3, round(0.004 * float(sample_rate)))
    held = np.asarray(
        ndimage.maximum_filter1d(kick_mono, size=hold_samples, mode="nearest"),
        dtype=np.float64,
    )

    # Control-rate asymmetric attack (1.5 ms) / release (tempo-synced) envelope + 3 ms lookahead
    hop = max(1, round(0.0005 * float(sample_rate)))  # 0.5 ms control step
    n_blocks = max(1, (n_samples + hop - 1) // hop)
    padded_len = n_blocks * hop
    held_pad = (
        np.pad(held, (0, padded_len - n_samples), mode="edge") if padded_len > n_samples else held
    )
    block_peak = np.max(held_pad.reshape(n_blocks, hop), axis=1)

    dt_sec = hop / float(sample_rate)
    att_sec = max(0.0005, float(attack_ms) * 1e-3)
    rel_sec = max(0.015, float(release_ms) * 1e-3)
    a_att = math.exp(-dt_sec / att_sec)
    a_rel = math.exp(-dt_sec / rel_sec)

    env_blk = np.empty(n_blocks, dtype=np.float64)
    cur = float(block_peak[0])
    for idx in range(n_blocks):
        x = float(block_peak[idx])
        coeff = a_att if x > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * x
        env_blk[idx] = cur

    # Shift envelope earlier by lookahead_ms so gain dips right BEFORE kick transient arrives
    la_blocks = max(0, round((float(lookahead_ms) * 1e-3) / dt_sec))
    if 0 < la_blocks < n_blocks:
        env_blk = np.concatenate([env_blk[la_blocks:], np.zeros(la_blocks, dtype=np.float64)])

    smooth_env = np.repeat(env_blk, hop)[:n_samples]

    env_std = float(np.std(smooth_env))
    env_max = float(np.max(smooth_env))
    if env_std < 1e-7 or env_max < 1e-5:
        return target.copy(), 0.0

    thresh = float(np.median(smooth_env)) + 1.35 * env_std
    peak_above = max(env_max - thresh, 1e-9)
    if env_max <= thresh:
        return target.copy(), 0.0

    trigger = np.clip((smooth_env - thresh) / peak_above, 0.0, 1.0)
    duck_db_curve = -target_depth * trigger
    gain = np.power(10.0, duck_db_curve / 20.0)
    max_duck_db = round(float(-np.min(duck_db_curve)), 3)

    out = target.copy()
    if (
        multiband_split_hz is not None
        and float(multiband_split_hz) > 20.0
        and nyquist > float(multiband_split_hz) + 50.0
    ):
        split_norm = max(0.002, min(0.90, float(multiband_split_hz) / nyquist))
        sos_split = np.asarray(
            signal.butter(2, split_norm, btype="lowpass", output="sos"),
            dtype=np.float64,
        )
        low_band = _safe_sos_apply(sos_split, target[:n_samples])
        high_band = target[:n_samples] - low_band
        clamped_ratio = max(0.0, min(1.0, float(upper_band_ratio)))
        upper_gain = np.power(10.0, (-target_depth * clamped_ratio * trigger) / 20.0)
        out[:n_samples] = low_band * gain[:, np.newaxis] + high_band * upper_gain[:, np.newaxis]
    else:
        out[:n_samples] = target[:n_samples] * gain[:, np.newaxis]
    return np.ascontiguousarray(out), max_duck_db


def apply_analog_console_warmth(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    drive: float = 0.20,
    stereo_width_above_250hz: float = 1.16,
) -> NDArray[np.float64]:
    """Apply subtle even-order console warmth above 130 Hz and M/S width expansion above 250 Hz."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or data.shape[0] <= 64 or nyquist <= 400.0:
        return data.copy()
    if float(np.max(np.abs(data))) <= 1e-12:
        return data.copy()

    sub_cut = min(0.90, 130.0 / nyquist)
    wide_cut = min(0.92, 250.0 / nyquist)
    sos_sub = np.asarray(signal.butter(2, sub_cut, btype="lowpass", output="sos"), dtype=np.float64)
    sos_lowmid = np.asarray(
        signal.butter(2, wide_cut, btype="lowpass", output="sos"), dtype=np.float64
    )

    sub_band = _safe_sos_apply(sos_sub, data)
    above_130 = data - sub_band
    low_250 = _safe_sos_apply(sos_lowmid, above_130)
    high_250 = above_130 - low_250

    d = max(0.0, min(1.0, float(drive)))

    def _warm_tape(x: NDArray[np.float64]) -> NDArray[np.float64]:
        if d <= 0.0:
            return x
        asym = x + (0.14 * d) * (x * x)
        asym = asym - np.mean(asym, axis=0, keepdims=True)
        k = 1.0 + 0.6 * d
        return np.asarray(np.tanh(k * asym) / k, dtype=np.float64)

    warm_lowmid = _warm_tape(low_250)
    # Strip 2nd-order difference-tone intermodulation below 120 Hz so <120 Hz stereo sub stays pure
    sos_diff_hp = np.asarray(
        signal.butter(2, min(0.88, 120.0 / nyquist), btype="highpass", output="sos"),
        dtype=np.float64,
    )
    warm_lowmid = _safe_sos_apply(sos_diff_hp, warm_lowmid)
    warm_high = _warm_tape(high_250)

    width = max(0.8, min(1.45, float(stereo_width_above_250hz)))
    mid_hi = 0.5 * (warm_high[:, 0] + warm_high[:, 1])
    side_hi = 0.5 * (warm_high[:, 0] - warm_high[:, 1]) * width
    widened_high = np.column_stack([mid_hi + side_hi, mid_hi - side_hi])

    return np.ascontiguousarray(sub_band + warm_lowmid + widened_high)


def polish_vocal_stem(
    vocals_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    skip_pre_eq_and_deess: bool = False,
) -> NDArray[np.float64]:
    """Apply 95 Hz HPF, ratio de-esser, anti-AI warmth/nasal tame, presence, and mono-safe throw."""
    data = _ensure_stereo(vocals_stereo)
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or data.shape[0] <= 64 or nyquist <= 6000.0:
        return data.copy()
    if float(np.max(np.abs(data))) <= 1e-12:
        return data.copy()

    cleaned = data.copy()
    if not skip_pre_eq_and_deess:
        # 1. 95 Hz LR4 HPF to strip sub rumble from vocal stem
        sos_hpf = np.asarray(
            signal.butter(2, min(0.90, 95.0 / nyquist), btype="highpass", output="sos"),
            dtype=np.float64,
        )
        cleaned = _safe_sos_apply(sos_hpf, cleaned)

        # 2. Ratio-keyed sibilance de-esser (5.5-10.5 kHz vs 300-3000 Hz body, max -3.2 dB)
        sib_low = min(0.92, 5500.0 / nyquist)
        sib_high = min(0.96, min(10500.0, 0.46 * float(sample_rate)) / nyquist)
        vbody_lo = min(0.84, 300.0 / nyquist)
        vbody_hi = min(0.90, 3000.0 / nyquist)
        if sib_high > sib_low + 0.01 and vbody_hi > vbody_lo + 0.01:
            sos_sib = np.asarray(
                signal.butter(2, [sib_low, sib_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            sos_vb = np.asarray(
                signal.butter(2, [vbody_lo, vbody_hi], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            sib_band = _safe_sos_apply(sos_sib, cleaned)
            vb_band = _safe_sos_apply(sos_vb, cleaned)
            sib_env = np.asarray(
                ndimage.uniform_filter1d(
                    0.5 * (np.abs(sib_band[:, 0]) + np.abs(sib_band[:, 1])),
                    size=max(3, round(0.006 * float(sample_rate))),
                    mode="nearest",
                ),
                dtype=np.float64,
            )
            vb_env = np.asarray(
                ndimage.uniform_filter1d(
                    0.5 * (np.abs(vb_band[:, 0]) + np.abs(vb_band[:, 1])),
                    size=max(5, round(0.025 * float(sample_rate))),
                    mode="nearest",
                ),
                dtype=np.float64,
            )
            sib_ratio = sib_env / (vb_env + 1e-5)
            excess = np.clip((sib_ratio - 0.65) / 1.10, 0.0, 1.0)
            excess_smooth = np.asarray(
                ndimage.uniform_filter1d(
                    excess, size=max(3, round(0.012 * float(sample_rate))), mode="nearest"
                ),
                dtype=np.float64,
            )
            sib_gain = np.power(10.0, (-3.2 * excess_smooth) / 20.0)
            cleaned = (cleaned - sib_band) + sib_band * sib_gain[:, np.newaxis]

        # 2b. Subtle analog chest warmth (230-420 Hz even-order saturation for build hooks)
        ch_low = min(0.84, 230.0 / nyquist)
        ch_high = min(0.90, 420.0 / nyquist)
        if ch_high > ch_low + 0.005:
            sos_ch = np.asarray(
                signal.butter(2, [ch_low, ch_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            chest_band = _safe_sos_apply(sos_ch, cleaned)
            chest_warm = chest_band + 0.12 * (chest_band * chest_band)
            chest_warm = chest_warm - np.mean(chest_warm, axis=0, keepdims=True)
            chest_warm = np.asarray(np.tanh(1.15 * chest_warm) / 1.15, dtype=np.float64)
            chest_boost = 10.0 ** (0.75 / 20.0) - 1.0
            cleaned = cleaned + chest_warm * chest_boost

        # 2c. Dynamic AI-nasal formant tamer (1.6-2.5 kHz ONLY when nasal energy exceeds vocal body)
        nas_low = min(0.86, 1600.0 / nyquist)
        nas_high = min(0.92, 2500.0 / nyquist)
        body_low = min(0.82, 250.0 / nyquist)
        body_high = min(0.88, 1200.0 / nyquist)
        if nas_high > nas_low + 0.01 and body_high > body_low + 0.01:
            sos_nas = np.asarray(
                signal.butter(2, [nas_low, nas_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            sos_body = np.asarray(
                signal.butter(2, [body_low, body_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            nasal_band = _safe_sos_apply(sos_nas, cleaned)
            body_band = _safe_sos_apply(sos_body, cleaned)
            nasal_rms = float(np.sqrt(np.mean(np.square(nasal_band))) + 1e-12)
            body_rms = float(np.sqrt(np.mean(np.square(body_band))) + 1e-12)
            nasal_ratio = nasal_rms / body_rms
            if nasal_ratio > 0.72:
                tame_frac = min(1.0, (nasal_ratio - 0.72) / 0.65)
                tame_gain = 10.0 ** ((-1.6 * tame_frac) / 20.0)
                cleaned = (cleaned - nasal_band) + nasal_band * tame_gain

        # 3. Gentle +1.0 dB studio vocal presence (2.8-4.5 kHz)
        pres_low = min(0.88, 2800.0 / nyquist)
        pres_high = min(0.94, 4500.0 / nyquist)
        if pres_high > pres_low + 0.01:
            sos_pres = np.asarray(
                signal.butter(2, [pres_low, pres_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            pres_band = _safe_sos_apply(sos_pres, cleaned)
            pres_boost = 10.0 ** (1.0 / 20.0) - 1.0
            cleaned = cleaned + pres_band * pres_boost

    # 4. Gentle center vocal focus
    mid = 0.5 * (cleaned[:, 0] + cleaned[:, 1])
    side = 0.5 * (cleaned[:, 0] - cleaned[:, 1]) * 0.78
    focused = np.column_stack([mid + side, mid - side])

    # 5. Mono-compatible pure Side-only stereo vocal dub micro-throw (0.0 dB mono comb-filtering!)
    throw_low = min(0.85, 600.0 / nyquist)
    throw_high = min(0.92, 3500.0 / nyquist)
    d_left = round(0.018 * float(sample_rate))
    d_right = round(0.026 * float(sample_rate))
    if throw_high > throw_low + 0.01 and focused.shape[0] > max(d_left, d_right) + 32:
        sos_throw = np.asarray(
            signal.butter(2, [throw_low, throw_high], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        throw_mono = _safe_sos_apply(sos_throw, np.column_stack([mid, mid]))[:, 0]
        wet = np.zeros_like(focused)
        wet[d_left:, 0] = throw_mono[:-d_left]
        wet[d_right:, 1] = throw_mono[:-d_right]
        w_side = 0.5 * (wet[:, 0] - wet[:, 1])
        throw_gain = 10.0 ** (-21.0 / 20.0)
        focused = focused + np.column_stack([w_side, -w_side]) * throw_gain

    return np.ascontiguousarray(focused)


def apply_parallel_drum_glue_and_air(
    drums_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    air_boost_db: float = 1.1,
) -> NDArray[np.float64]:
    """Blend 90 Hz HPF NYC/SSL parallel drum glue (sub-kick stays linear!) + clean Silk Air."""
    data = _ensure_stereo(drums_stereo)
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or data.shape[0] <= 64 or float(np.max(np.abs(data))) <= 1e-12:
        return data.copy()

    # High-pass parallel saturation at 90 Hz so <90 Hz sub-kick fundamental never squares off
    if nyquist > 300.0 and data.shape[0] > 128:
        sos_hp90 = np.asarray(
            signal.butter(2, min(0.88, 90.0 / nyquist), btype="highpass", output="sos"),
            dtype=np.float64,
        )
        hp_drums = _safe_sos_apply(sos_hp90, data)
    else:
        hp_drums = data
    sat = np.tanh(2.0 * hp_drums) / 2.0
    glued = 0.82 * data + 0.18 * sat

    # +1.1 dB (or custom) 9-15 kHz Silk Air shelf ONLY when drum shimmer is clean (< 0.035)
    drum_shimmer, _ = measure_hf_shimmer_and_mud(glued, sample_rate)
    if drum_shimmer < 0.035 and nyquist > 10000.0 and air_boost_db > 0.0:
        air_low = min(0.90, 9000.0 / nyquist)
        air_high = min(0.96, min(15000.0, 0.46 * float(sample_rate)) / nyquist)
        if air_high > air_low + 0.01:
            sos_air = np.asarray(
                signal.butter(2, [air_low, air_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            air_band = _safe_sos_apply(sos_air, glued)
            air_boost = 10.0 ** (float(air_boost_db) / 20.0) - 1.0
            glued = glued + air_band * air_boost

    return np.ascontiguousarray(glued)


def apply_bass_harmonic_warmth(
    bass_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    drive: float = 0.28,
    sub_harmonic_projection: float = 0.22,
) -> NDArray[np.float64]:
    """Keep <85 Hz pure mono sub untouched; add clean 2nd-order warmth & carve 280-390 Hz."""
    data = _ensure_stereo(bass_stereo)
    nyquist = 0.5 * float(sample_rate)
    d = max(0.0, min(1.0, float(drive)))
    proj = max(0.0, min(1.0, float(sub_harmonic_projection)))
    if (
        (d <= 0.0 and proj <= 0.0)
        or sample_rate <= 0
        or data.shape[0] <= 64
        or nyquist <= 500.0
        or float(np.max(np.abs(data))) <= 1e-12
    ):
        return data.copy()

    # Pure <85 Hz sub remains strictly clean & mono
    sub_cut = min(0.85, 85.0 / nyquist)
    sos_pure_sub = np.asarray(
        signal.butter(2, sub_cut, btype="lowpass", output="sos"),
        dtype=np.float64,
    )
    pure_sub = _safe_sos_apply(sos_pure_sub, data)
    pure_sub_m = 0.5 * (pure_sub[:, 0] + pure_sub[:, 1])
    pure_sub_mono = np.column_stack([pure_sub_m, pure_sub_m])
    above_85 = data - pure_sub

    # Clean 2nd-order even-harmonic warmth on 110-260 Hz (zero harsh odd-harmonic dubstep fuzz!)
    ub_low = min(0.86, 110.0 / nyquist)
    ub_high = min(0.92, 260.0 / nyquist)
    if ub_high <= ub_low + 0.005:
        return np.ascontiguousarray(pure_sub_mono + above_85)

    out_above = above_85
    if d > 0.0:
        sos_ub = np.asarray(
            signal.butter(2, [ub_low, ub_high], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        upper_bass = _safe_sos_apply(sos_ub, above_85)
        asym = upper_bass + (0.20 * d) * (upper_bass * upper_bass)
        asym = asym - np.mean(asym, axis=0, keepdims=True)
        k = 1.0 + 0.35 * d
        warm_ub = np.asarray(np.tanh(k * asym) / k, dtype=np.float64)
        out_above = (above_85 - upper_bass) + warm_ub

    # Musical club bass contour: +1.1 dB chest knock (125-185 Hz) & -1.5 dB mud carve (280-390 Hz)
    kn_lo, kn_hi = min(0.84, 125.0 / nyquist), min(0.88, 185.0 / nyquist)
    if kn_hi > kn_lo + 0.003:
        sos_kn = np.asarray(
            signal.butter(2, [kn_lo, kn_hi], btype="bandpass", output="sos"), dtype=np.float64
        )
        out_above = out_above + _safe_sos_apply(sos_kn, out_above) * (10.0 ** (1.1 / 20.0) - 1.0)
    md_lo, md_hi = min(0.86, 280.0 / nyquist), min(0.92, 390.0 / nyquist)
    if md_hi > md_lo + 0.004:
        sos_md = np.asarray(
            signal.butter(2, [md_lo, md_hi], btype="bandpass", output="sos"), dtype=np.float64
        )
        out_above = out_above - _safe_sos_apply(sos_md, out_above) * (1.0 - 10.0 ** (-1.5 / 20.0))

    # Phone/Club Sub-Harmonic Projection: pure 2nd-order harmonics (110-260 Hz, low odd tanh)
    if proj > 0.0:
        sf_low = max(0.001, min(0.80, 42.0 / nyquist))
        sf_high = max(sf_low + 0.003, min(0.86, 105.0 / nyquist))
        pr_low = max(0.003, min(0.86, 110.0 / nyquist))
        pr_high = max(pr_low + 0.005, min(0.92, 260.0 / nyquist))
        if pr_high > pr_low + 0.005:
            sos_sf = np.asarray(
                signal.butter(2, [sf_low, sf_high], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            sub_fund = _safe_sos_apply(sos_sf, data)
            sub_fund_m = 0.5 * (sub_fund[:, 0] + sub_fund[:, 1])
            sub_rms = float(np.sqrt(np.mean(np.square(sub_fund_m))))
            if sub_rms > 1e-4:
                norm = np.clip(sub_fund_m / max(sub_rms * 2.5, 1e-6), -1.5, 1.5)
                harm_raw = (norm * norm - float(np.mean(norm * norm))) + 0.10 * np.tanh(1.5 * norm)
                sos_pr = np.asarray(
                    signal.butter(2, [pr_low, pr_high], btype="bandpass", output="sos"),
                    dtype=np.float64,
                )
                harm_band = _safe_sos_apply(sos_pr, np.column_stack([harm_raw, harm_raw]))[:, 0]
                harm_rms = float(np.sqrt(np.mean(np.square(harm_band))))
                if harm_rms > 1e-8:
                    scale = (sub_rms / harm_rms) * (0.24 * proj)
                    proj_m = harm_band * scale
                    out_above = out_above + np.column_stack([proj_m, proj_m])

    # Strip residual <85 Hz crossover stereo side leakage from out_above so sub stays locked mono
    out_above_mid = 0.5 * (out_above[:, 0] + out_above[:, 1])
    out_above_side = 0.5 * (out_above[:, 0] - out_above[:, 1])
    low_side_leak = _safe_sos_apply(
        sos_pure_sub, np.column_stack([out_above_side, out_above_side])
    )[:, 0]
    clean_side = out_above_side - low_side_leak
    out_above_clean = np.column_stack([out_above_mid + clean_side, out_above_mid - clean_side])

    return np.ascontiguousarray(pure_sub_mono + out_above_clean)


CRATE_EQ_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_30_90", 30.0, 90.0),
    ("punch_90_220", 90.0, 220.0),
    ("low_mid_220_500", 220.0, 500.0),
    ("mid_500_2000", 500.0, 2000.0),
    ("presence_2k_6k", 2000.0, 6000.0),
    ("air_6k_14k", 6000.0, 14000.0),
)


def _compute_vocal_activity_mask(
    vocals_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    low_hz: float = 250.0,
    high_hz: float = 4500.0,
    hold_ms: float = 15.0,
    release_ms: float = 65.0,
) -> NDArray[np.float64]:
    """Compute a smooth 0.0-1.0 vocal activity envelope over the vocal presence band."""
    voc = _ensure_stereo(vocals_stereo)
    n_samples = voc.shape[0]
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or n_samples <= 64 or nyquist <= low_hz + 100.0:
        return np.zeros(n_samples, dtype=np.float64)

    lo_norm = max(0.001, min(0.88, low_hz / nyquist))
    hi_norm = max(lo_norm + 0.01, min(0.94, min(high_hz, 0.46 * float(sample_rate)) / nyquist))
    sos_voc = np.asarray(
        signal.butter(2, [lo_norm, hi_norm], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    voc_band = _safe_sos_apply(sos_voc, voc)
    voc_rms = float(np.sqrt(np.mean(np.square(voc_band))))
    voc_mono_abs = np.abs(0.5 * (voc_band[:, 0] + voc_band[:, 1]))
    if voc_rms < 0.004 or float(np.max(voc_mono_abs)) < 0.008:
        return np.zeros(n_samples, dtype=np.float64)

    hold_samples = max(3, round(hold_ms * 1e-3 * float(sample_rate)))
    held = np.asarray(
        ndimage.maximum_filter1d(voc_mono_abs, size=hold_samples, mode="nearest"),
        dtype=np.float64,
    )
    rel_samples = max(8.0, release_ms * 1e-3 * float(sample_rate))
    alpha = math.exp(-1.0 / rel_samples)
    smooth_env = np.asarray(
        signal.lfilter([1.0 - alpha], [1.0, -alpha], held),
        dtype=np.float64,
    )
    env_max = float(np.max(smooth_env))
    if env_max < 0.008:
        return np.zeros(n_samples, dtype=np.float64)

    noise_floor = max(0.005, min(float(np.percentile(smooth_env, 15)), env_max * 0.22))
    thresh = noise_floor + 0.12 * max(env_max - noise_floor, 0.0)
    p95 = float(np.percentile(smooth_env, 95))
    if p95 <= thresh:
        return np.zeros(n_samples, dtype=np.float64)
    return np.asarray(
        np.clip((smooth_env - thresh) / max(p95 - thresh, 1e-6), 0.0, 1.0),
        dtype=np.float64,
    )


def suppress_dub_vocal_bleed(
    other_stereo: NDArray[np.float64],
    vocals_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    max_mid_duck_db: float = 19.5,
    drums_stereo: NDArray[np.float64] | None = None,
    max_breakdown_side_duck_db: float = 15.0,
    max_stereo_vocal_side_duck_db: float = 12.0,
    pre_attack_ms: float = 12.0,
) -> tuple[NDArray[np.float64], float]:
    """Suppress vocal bleed inside `other` Mid 220-6200 Hz keyed by extracted `vocals` stem.

    Preserves stereo Side energy (Rhodes, pads) during active drum sections when vocals are
    center-panned, while carving center vocal ghosting and pitched chops during vocal phrases
    with smooth pre-attack lookahead. When `drums_stereo` is provided, applies deeper
    breakdown-aware stereo Side reverb ducking (240-5800 Hz, up to `max_breakdown_side_duck_db`)
    strictly when kick energy drops out so floating stereo vocal reverb tails vanish cleanly in
    stripped Club Dub breakdowns. Additionally keys off wide stereo vocal Side energy
    (`vocals_L - vocals_R`) so stereo vocal doubles/chops are ducked without touching mono-vocal
    drop Side pads.
    """
    other = _ensure_stereo(other_stereo)
    vocals = _ensure_stereo(vocals_stereo)
    n_samples = min(other.shape[0], vocals.shape[0])
    clamped_duck = max(0.0, min(26.0, float(max_mid_duck_db)))
    clamped_side_duck = max(0.0, min(22.0, float(max_breakdown_side_duck_db)))
    clamped_stereo_side_duck = max(0.0, min(20.0, float(max_stereo_vocal_side_duck_db)))
    nyquist = 0.5 * float(sample_rate)
    if (
        clamped_duck <= 0.0
        or sample_rate <= 0
        or n_samples <= 64
        or nyquist <= 4500.0
        or float(np.max(np.abs(other[:n_samples]))) <= 1e-12
    ):
        return other.copy(), 0.0

    activity = _compute_vocal_activity_mask(
        vocals[:n_samples],
        sample_rate,
        low_hz=220.0,
        high_hz=6200.0,
        hold_ms=18.0,
        release_ms=95.0,
    )
    if float(np.max(activity)) <= 1e-4:
        return other.copy(), 0.0

    # Symmetric pre-attack lookahead + short smooth so sharp consonant/chop hits don't slip through
    pre_samples = max(1, round(max(0.0, float(pre_attack_ms)) * 1e-3 * float(sample_rate)))
    if pre_samples > 2 and n_samples > pre_samples * 2:
        activity = np.asarray(
            ndimage.maximum_filter1d(activity, size=2 * pre_samples + 1, mode="nearest"),
            dtype=np.float64,
        )
        smooth_win = max(3, pre_samples // 2)
        activity = np.asarray(
            ndimage.uniform_filter1d(activity, size=smooth_win, mode="nearest"),
            dtype=np.float64,
        )
        activity = np.clip(activity, 0.0, 1.0)

    mid = 0.5 * (other[:n_samples, 0] + other[:n_samples, 1])
    side = 0.5 * (other[:n_samples, 0] - other[:n_samples, 1])
    lo_norm = max(0.002, min(0.88, 220.0 / nyquist))
    hi_norm = max(lo_norm + 0.01, min(0.95, min(6200.0, 0.46 * float(sample_rate)) / nyquist))
    sos_mid = np.asarray(
        signal.butter(2, [lo_norm, hi_norm], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    mid_band = _safe_sos_apply(sos_mid, np.column_stack([mid, mid]))[:, 0]

    duck_db_curve = -clamped_duck * activity
    mid_gain = np.power(10.0, duck_db_curve / 20.0)
    mid_cleaned = (mid - mid_band) + mid_band * mid_gain

    side_duck_db_curve = np.zeros(n_samples, dtype=np.float64)

    # 1. Breakdown-aware stereo Side reverb suppression (strictly when kick drops out)
    if drums_stereo is not None and clamped_side_duck > 0.0:
        drums = _ensure_stereo(drums_stereo)
        d_len = min(n_samples, drums.shape[0])
        if d_len > 64:
            breakdown_mask = np.zeros(n_samples, dtype=np.float64)
            k_lo = max(0.001, min(0.85, 35.0 / nyquist))
            k_hi = max(k_lo + 0.005, min(0.92, 130.0 / nyquist))
            sos_kick = np.asarray(
                signal.butter(2, [k_lo, k_hi], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            kick_band = _safe_sos_apply(sos_kick, drums[:d_len])
            kick_abs = np.abs(0.5 * (kick_band[:, 0] + kick_band[:, 1]))
            win = max(32, min(round(2.0 * float(sample_rate)), max(32, d_len // 4)))
            kick_slow = np.asarray(
                ndimage.uniform_filter1d(kick_abs, size=win, mode="nearest"),
                dtype=np.float64,
            )
            p75_kick = float(np.percentile(kick_slow, 75))
            if p75_kick > 1e-4:
                bd_thresh = 0.30 * p75_kick
                breakdown_mask[:d_len] = np.clip(
                    (bd_thresh - kick_slow) / max(bd_thresh, 1e-6),
                    0.0,
                    1.0,
                )
            else:
                breakdown_mask[:d_len] = 1.0

            reverb_activity = _compute_vocal_activity_mask(
                vocals[:n_samples],
                sample_rate,
                low_hz=220.0,
                high_hz=5800.0,
                hold_ms=28.0,
                release_ms=340.0,
            )
            bd_side_mask = breakdown_mask * reverb_activity
            if float(np.max(bd_side_mask)) > 1e-4:
                side_duck_db_curve = np.maximum(
                    side_duck_db_curve, clamped_side_duck * bd_side_mask
                )

    # 2. Stereo vocal-side-keyed bleed suppression (identically 0 when vocals are pure mono)
    if clamped_stereo_side_duck > 0.0:
        voc_side = 0.5 * (vocals[:n_samples, 0] - vocals[:n_samples, 1])
        if float(np.max(np.abs(voc_side))) > 0.008:
            voc_side_activity = _compute_vocal_activity_mask(
                np.column_stack([voc_side, voc_side]),
                sample_rate,
                low_hz=240.0,
                high_hz=5800.0,
                hold_ms=18.0,
                release_ms=140.0,
            )
            if float(np.max(voc_side_activity)) > 1e-4:
                side_duck_db_curve = np.maximum(
                    side_duck_db_curve, clamped_stereo_side_duck * voc_side_activity
                )

    side_cleaned = side
    if float(np.max(side_duck_db_curve)) > 1e-3:
        s_lo = max(0.002, min(0.88, 240.0 / nyquist))
        s_hi = max(s_lo + 0.01, min(0.95, min(5800.0, 0.46 * float(sample_rate)) / nyquist))
        sos_side = np.asarray(
            signal.butter(2, [s_lo, s_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        side_band = _safe_sos_apply(sos_side, np.column_stack([side, side]))[:, 0]
        side_gain = np.power(10.0, (-side_duck_db_curve) / 20.0)
        side_cleaned = (side - side_band) + side_band * side_gain

    out = other.copy()
    out[:n_samples, 0] = mid_cleaned + side_cleaned
    out[:n_samples, 1] = mid_cleaned - side_cleaned
    max_duck_applied = round(float(-np.min(duck_db_curve)), 3)
    return np.ascontiguousarray(out), max_duck_applied


def apply_vocal_sub_demasking(
    vocals_stereo: NDArray[np.float64],
    bass_stereo: NDArray[np.float64] | None,
    other_stereo: NDArray[np.float64] | None,
    drums_stereo: NDArray[np.float64] | None,
    sample_rate: int,
    *,
    bass_pocket_db: float = 2.2,
    other_pocket_db: float = 1.8,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    float,
]:
    """Carve breakdown vocal HPF clarity and vocal-keyed mid-bass/synth pockets (<120 Hz safe)."""
    voc = _ensure_stereo(vocals_stereo)
    bass_out = _ensure_stereo(bass_stereo).copy() if bass_stereo is not None else None
    other_out = _ensure_stereo(other_stereo).copy() if other_stereo is not None else None
    n_samples = voc.shape[0]
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or n_samples <= 64 or nyquist <= 3000.0:
        return voc.copy(), bass_out, other_out, 0.0

    activity = _compute_vocal_activity_mask(
        voc,
        sample_rate,
        low_hz=250.0,
        high_hz=4000.0,
        hold_ms=15.0,
        release_ms=80.0,
    )
    if float(np.max(activity)) <= 1e-4:
        return voc.copy(), bass_out, other_out, 0.0

    # 1. Breakdown-aware 165 Hz HPF on vocals (cleans low-mid chest rumble when kick drops out)
    breakdown_mask = np.zeros(n_samples, dtype=np.float64)
    if drums_stereo is not None:
        drums = _ensure_stereo(drums_stereo)
        d_len = min(n_samples, drums.shape[0])
        if d_len > 64:
            k_lo = max(0.001, min(0.85, 35.0 / nyquist))
            k_hi = max(k_lo + 0.005, min(0.92, 130.0 / nyquist))
            sos_kick = np.asarray(
                signal.butter(2, [k_lo, k_hi], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            kick_band = _safe_sos_apply(sos_kick, drums[:d_len])
            kick_abs = np.abs(0.5 * (kick_band[:, 0] + kick_band[:, 1]))
            win = max(32, min(round(2.0 * float(sample_rate)), max(32, d_len // 4)))
            kick_slow = np.asarray(
                ndimage.uniform_filter1d(kick_abs, size=win, mode="nearest"),
                dtype=np.float64,
            )
            p75_kick = float(np.percentile(kick_slow, 75))
            if p75_kick > 1e-4:
                bd_thresh = 0.30 * p75_kick
                breakdown_mask[:d_len] = np.clip(
                    (bd_thresh - kick_slow) / max(bd_thresh, 1e-6),
                    0.0,
                    1.0,
                )
            else:
                breakdown_mask[:d_len] = 1.0
    else:
        breakdown_mask[:] = 1.0

    sos_voc_hpf = np.asarray(
        signal.butter(2, min(0.90, 165.0 / nyquist), btype="highpass", output="sos"),
        dtype=np.float64,
    )
    voc_hpf = _safe_sos_apply(sos_voc_hpf, voc)
    blend_bd = (breakdown_mask * activity)[:, np.newaxis]
    voc_out = np.ascontiguousarray(voc * (1.0 - blend_bd) + voc_hpf * blend_bd)

    max_demask_db = 0.0
    # 2. Vocal-keyed 150-380 Hz pocket on bass (strictly leaves <120 Hz mono sub untouched)
    clamped_bass_db = max(0.0, min(6.0, float(bass_pocket_db)))
    if bass_out is not None and clamped_bass_db > 0.0:
        b_len = min(n_samples, bass_out.shape[0])
        b_lo = max(0.002, min(0.88, 150.0 / nyquist))
        b_hi = max(b_lo + 0.005, min(0.92, 380.0 / nyquist))
        sos_bp = np.asarray(
            signal.butter(2, [b_lo, b_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        bass_mid = _safe_sos_apply(sos_bp, bass_out[:b_len])
        bass_duck_db = -clamped_bass_db * activity[:b_len]
        bass_gain = np.power(10.0, bass_duck_db / 20.0)
        bass_out[:b_len] = (bass_out[:b_len] - bass_mid) + bass_mid * bass_gain[:, np.newaxis]
        bass_out = np.ascontiguousarray(bass_out)
        max_demask_db = max(max_demask_db, float(-np.min(bass_duck_db)))

    # 3. Vocal-keyed 250-2600 Hz pocket on other (synths/Rhodes)
    clamped_other_db = max(0.0, min(6.0, float(other_pocket_db)))
    if other_out is not None and clamped_other_db > 0.0:
        o_len = min(n_samples, other_out.shape[0])
        o_lo = max(0.002, min(0.88, 250.0 / nyquist))
        o_hi = max(o_lo + 0.01, min(0.94, 2600.0 / nyquist))
        sos_op = np.asarray(
            signal.butter(2, [o_lo, o_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        other_mid = _safe_sos_apply(sos_op, other_out[:o_len])
        other_duck_db = -clamped_other_db * activity[:o_len]
        other_gain = np.power(10.0, other_duck_db / 20.0)
        other_out[:o_len] = (other_out[:o_len] - other_mid) + other_mid * other_gain[:, np.newaxis]
        other_out = np.ascontiguousarray(other_out)
        max_demask_db = max(max_demask_db, float(-np.min(other_duck_db)))

    return voc_out, bass_out, other_out, round(max_demask_db, 3)


def apply_crate_spectral_match(
    stereo: NDArray[np.float64],
    sample_rate: int,
    target_band_db: Mapping[str, float],
    *,
    max_correction_db: float = 2.0,
    blend: float = 0.55,
) -> tuple[NDArray[np.float64], bool]:
    """Gently nudge 6 club EQ bands toward personal Crate DNA (clamped +/-max_correction_db)."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sample_rate)
    clamped_max = max(0.0, min(6.0, float(max_correction_db)))
    clamped_blend = max(0.0, min(1.0, float(blend)))
    if (
        not target_band_db
        or clamped_max <= 0.0
        or clamped_blend <= 0.0
        or sample_rate <= 0
        or data.shape[0] <= 128
        or nyquist <= 4000.0
        or float(np.max(np.abs(data))) <= 1e-12
    ):
        return data.copy(), False

    # Wave 43 Guard: Never apply a corrupted/over-dark Crate DNA profile that muffles club air
    # (e.g. an unstratified dark rip with air_6k_14k < -16.5 dB caused -26.5 dB dead highs!).
    raw_air = target_band_db.get("air_6k_14k")
    raw_pres = target_band_db.get("presence_2k_6k")
    if (
        raw_air is not None
        and math.isfinite(float(raw_air))
        and float(raw_air) < -16.5
        and raw_pres is not None
        and math.isfinite(float(raw_pres))
        and float(raw_pres) < -15.0
    ):
        return data.copy(), False

    mono = 0.5 * (data[:, 0] + data[:, 1])
    max_fft = min(mono.size, int(sample_rate) * 24)
    start = max(0, (mono.size - max_fft) // 2)
    seg = mono[start : start + max_fft]
    psd = np.square(np.abs(np.fft.rfft(seg * np.hanning(seg.size))))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sample_rate))
    total_e = float(np.sum(psd)) + 1e-18

    adjustment = np.zeros_like(data)
    applied_any = False
    for band_name, lo_hz, hi_hz in CRATE_EQ_BANDS:
        if band_name not in target_band_db:
            continue
        try:
            target_val = float(target_band_db[band_name])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(target_val):
            continue

        eff_hi = min(hi_hz, 0.46 * float(sample_rate))
        if eff_hi <= lo_hz * 1.15:
            continue
        mask = (freqs >= lo_hz) & (freqs < eff_hi)
        if not np.any(mask):
            continue
        band_power = float(np.sum(psd[mask]))
        current_db = 10.0 * math.log10(max(band_power / total_e, 1e-12))
        raw_delta = (target_val - current_db) * clamped_blend
        min_delta = (
            -min(1.2, clamped_max)
            if band_name in ("presence_2k_6k", "air_6k_14k")
            else -clamped_max
        )
        delta_db = max(min_delta, min(clamped_max, raw_delta))
        if abs(delta_db) < 0.08:
            continue

        lo_norm = max(0.001, min(0.90, lo_hz / nyquist))
        hi_norm = max(lo_norm + 0.005, min(0.95, eff_hi / nyquist))
        sos = np.asarray(
            signal.butter(2, [lo_norm, hi_norm], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        band_sig = _safe_sos_apply(sos, data)
        if band_name == "sub_30_90":
            sub_m = 0.5 * (band_sig[:, 0] + band_sig[:, 1])
            band_sig = np.column_stack([sub_m, sub_m])
        gain_delta = (10.0 ** (delta_db / 20.0)) - 1.0
        adjustment += band_sig * gain_delta
        applied_any = True

    if not applied_any:
        return data.copy(), False

    matched = np.ascontiguousarray(data + adjustment)
    matched = _safe_headroom_normalize(matched, headroom_dbfs=-0.8)
    return matched, True


def _band_rms(stereo: NDArray[np.float64], sample_rate: int, cutoff_hz: float, btype: str) -> float:
    nyquist = 0.5 * float(sample_rate)
    if stereo.shape[0] < 64 or nyquist <= cutoff_hz + 50.0:
        return 0.0
    wn = max(0.001, min(0.94, cutoff_hz / nyquist))
    sos = np.asarray(signal.butter(2, wn, btype=btype, output="sos"), dtype=np.float64)
    filt = _safe_sos_apply(sos, stereo)
    return float(np.sqrt(np.mean(np.square(filt))) + 1e-12)


def measure_long_horizon_drift(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    min_duration_sec: float = 24.0,
) -> LongHorizonDriftReport:
    """Measure late-song (55-90%) HF >4 kHz dulling and stereo narrowing vs early body (15-50%)."""
    data = _ensure_stereo(stereo)
    if sample_rate <= 0 or data.shape[0] < 128:
        return LongHorizonDriftReport()
    duration_sec = float(data.shape[0]) / float(sample_rate)
    if duration_sec < float(min_duration_sec) or float(np.max(np.abs(data))) <= 1e-9:
        return LongHorizonDriftReport(duration_sec=duration_sec)

    n = data.shape[0]
    early = data[int(0.15 * n) : int(0.50 * n)]
    late = data[int(0.55 * n) : int(0.90 * n)]
    if early.shape[0] < 128 or late.shape[0] < 128:
        return LongHorizonDriftReport(duration_sec=duration_sec)

    early_body = _band_rms(early, sample_rate, 120.0, "highpass")
    late_body = _band_rms(late, sample_rate, 120.0, "highpass")
    if early_body <= 1e-6 or late_body <= 1e-6:
        return LongHorizonDriftReport(duration_sec=duration_sec)

    early_hf = _band_rms(early, sample_rate, 4000.0, "highpass")
    late_hf = _band_rms(late, sample_rate, 4000.0, "highpass")
    early_hf_ratio = max(early_hf / early_body, 1e-9)
    late_hf_ratio = max(late_hf / late_body, 1e-9)
    hf_air_drift_db = 20.0 * math.log10(late_hf_ratio / early_hf_ratio)

    # Stereo width (>250 Hz Side / Mid ratio)
    nyquist = 0.5 * float(sample_rate)
    if nyquist > 400.0:
        sos_hi = np.asarray(
            signal.butter(2, min(0.92, 250.0 / nyquist), btype="highpass", output="sos"),
            dtype=np.float64,
        )
        early_hi = _safe_sos_apply(sos_hi, early)
        late_hi = _safe_sos_apply(sos_hi, late)
    else:
        early_hi, late_hi = early, late

    early_mid_rms = float(
        np.sqrt(np.mean(np.square(0.5 * (early_hi[:, 0] + early_hi[:, 1])))) + 1e-12
    )
    early_side_rms = float(
        np.sqrt(np.mean(np.square(0.5 * (early_hi[:, 0] - early_hi[:, 1])))) + 1e-12
    )
    late_mid_rms = float(np.sqrt(np.mean(np.square(0.5 * (late_hi[:, 0] + late_hi[:, 1])))) + 1e-12)
    late_side_rms = float(
        np.sqrt(np.mean(np.square(0.5 * (late_hi[:, 0] - late_hi[:, 1])))) + 1e-12
    )
    early_side_ratio = early_side_rms / early_mid_rms
    late_side_ratio = late_side_rms / late_mid_rms
    if early_side_ratio >= 0.03:
        stereo_width_drift_pct = (
            (late_side_ratio - early_side_ratio) / max(early_side_ratio, 1e-6)
        ) * 100.0
    else:
        stereo_width_drift_pct = 0.0

    needs_comp = hf_air_drift_db < -1.2 or stereo_width_drift_pct < -12.0
    return LongHorizonDriftReport(
        duration_sec=round(duration_sec, 2),
        hf_air_drift_db=round(hf_air_drift_db, 3),
        stereo_width_drift_pct=round(stereo_width_drift_pct, 2),
        needs_compensation=needs_comp,
    )


def compensate_long_horizon_drift(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    min_duration_sec: float = 24.0,
) -> tuple[NDArray[np.float64], LongHorizonDriftReport]:
    """Restore late-track >4 kHz air (<=+2.4 dB) & >250 Hz width (<=1.24x); <120 Hz untouched."""
    data = _ensure_stereo(stereo)
    report = measure_long_horizon_drift(data, sample_rate, min_duration_sec=min_duration_sec)
    if not report.needs_compensation or sample_rate <= 0 or data.shape[0] < 128:
        return data.copy(), report

    nyquist = 0.5 * float(sample_rate)
    if nyquist <= 4500.0:
        return data.copy(), report

    n = data.shape[0]
    start_idx = int(0.50 * n)
    end_idx = max(start_idx + 1, int(0.95 * n))
    ramp = np.zeros(n, dtype=np.float64)
    ramp_len = end_idx - start_idx
    if ramp_len > 1:
        ramp[start_idx:end_idx] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_len)))
    if end_idx < n:
        ramp[end_idx:] = 1.0

    out = data.copy()
    air_boost_db = 0.0
    width_boost = 1.0

    # 1. Restore >4 kHz air progressively across the second half (strictly capped at +2.4 dB)
    if report.hf_air_drift_db < -1.2:
        air_boost_db = min(2.4, max(0.0, (-report.hf_air_drift_db - 0.6) * 0.65))
        if air_boost_db > 0.05:
            sos_air = np.asarray(
                signal.butter(2, min(0.92, 4000.0 / nyquist), btype="highpass", output="sos"),
                dtype=np.float64,
            )
            air_band = _safe_sos_apply(sos_air, out)
            gain_delta = (10.0 ** (air_boost_db / 20.0)) - 1.0
            out = out + air_band * (gain_delta * ramp[:, np.newaxis])

    # 2. Restore >250 Hz stereo Side width progressively (<120 Hz mono sub stays 100% untouched)
    if report.stereo_width_drift_pct < -12.0:
        width_boost = min(1.24, 1.0 + max(0.0, (-report.stereo_width_drift_pct - 8.0) / 160.0))
        if width_boost > 1.005:
            sos_hi = np.asarray(
                signal.butter(2, min(0.92, 250.0 / nyquist), btype="highpass", output="sos"),
                dtype=np.float64,
            )
            hi_band = _safe_sos_apply(sos_hi, out)
            low_band = out - hi_band
            mid_hi = 0.5 * (hi_band[:, 0] + hi_band[:, 1])
            side_hi = 0.5 * (hi_band[:, 0] - hi_band[:, 1])
            eff_width = 1.0 + (width_boost - 1.0) * ramp
            side_scaled = side_hi * eff_width
            widened_hi = np.column_stack([mid_hi + side_scaled, mid_hi - side_scaled])
            out = low_band + widened_hi

    updated_report = LongHorizonDriftReport(
        duration_sec=report.duration_sec,
        hf_air_drift_db=report.hf_air_drift_db,
        stereo_width_drift_pct=report.stereo_width_drift_pct,
        needs_compensation=True,
        air_boost_applied_db=round(air_boost_db, 3),
        width_boost_applied=round(width_boost, 3),
    )
    return np.ascontiguousarray(out), updated_report


def _genre_tuned_config(
    target_genre: str, config: ClubHumanizerConfig | None
) -> ClubHumanizerConfig:
    if config is not None:
        return config
    g = (target_genre or "uk_garage").strip().lower()
    if g == "tech_house":
        return ClubHumanizerConfig(
            shimmer_strength=0.58,
            mud_cut_db=2.0,
            drum_transient_attack=0.35,
            kick_sidechain_bass_db=5.2,
            kick_sidechain_other_db=2.2,
            sidechain_release_ms=115.0,
            bass_harmonic_drive=0.26,
            bass_sub_projection=0.20,
        )
    if g in ("speed_garage", "bassline"):
        return ClubHumanizerConfig(
            shimmer_strength=0.58,
            mud_cut_db=1.9,
            drum_transient_attack=0.34,
            kick_sidechain_bass_db=4.5,
            kick_sidechain_other_db=1.9,
            sidechain_release_ms=95.0,
            bass_harmonic_drive=0.32,
            bass_sub_projection=0.26,
        )
    return ClubHumanizerConfig(
        kick_sidechain_bass_db=4.5,
        kick_sidechain_other_db=1.8,
        sidechain_release_ms=102.0,
        bass_harmonic_drive=0.28,
        bass_sub_projection=0.22,
    )


def apply_console_bus_glue(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    ratio: float = 2.2,
    max_gr_db: float = 2.6,
    hpf_sidechain_hz: float = 95.0,
    attack_ms: float = 28.0,
    release_ms: float = 105.0,
) -> tuple[NDArray[np.float64], float]:
    """Transparent SSL-style stereo bus glue compressor with <95 Hz HPF sidechain detector.

    Welds drums, bass, vocals, and synth stems into one studio console bus while keeping
    deep sub-bass from pumping hi-hats and preserving sharp kick/snare transients.
    """
    data = _ensure_stereo(stereo)
    n = data.shape[0]
    nyquist = 0.5 * float(sample_rate)
    clamped_ratio = max(1.1, min(4.0, float(ratio)))
    clamped_max_gr = max(0.0, min(6.0, float(max_gr_db)))
    if (
        clamped_max_gr <= 0.0
        or sample_rate <= 0
        or n <= 128
        or nyquist <= 200.0
        or float(np.max(np.abs(data))) <= 1e-6
    ):
        return data.copy(), 0.0

    # High-pass sidechain detector so <95 Hz sub fundamentals never cause audible pumping
    sc_cut = max(0.002, min(0.45, float(hpf_sidechain_hz) / nyquist))
    sos_sc = np.asarray(signal.butter(2, sc_cut, btype="highpass", output="sos"), dtype=np.float64)
    sc_sig = _safe_sos_apply(sos_sc, data)
    sc_abs = np.maximum(np.abs(sc_sig[:, 0]), np.abs(sc_sig[:, 1]))

    # Downsampled 2 ms control-rate envelope for fast, deterministic O(N) attack/release ballistics
    hop = max(1, round(0.002 * float(sample_rate)))
    n_blocks = max(1, (n + hop - 1) // hop)
    padded_len = n_blocks * hop
    sc_pad = np.pad(sc_abs, (0, padded_len - n), mode="edge") if padded_len > n else sc_abs
    block_rms = np.sqrt(np.mean(np.square(sc_pad.reshape(n_blocks, hop)), axis=1) + 1e-18)

    dt_sec = hop / float(sample_rate)
    a_att = math.exp(-dt_sec / max(0.005, float(attack_ms) / 1000.0))
    a_rel = math.exp(-dt_sec / max(0.020, float(release_ms) / 1000.0))
    env = np.empty(n_blocks, dtype=np.float64)
    cur = float(block_rms[0])
    for idx in range(n_blocks):
        x = float(block_rms[idx])
        coeff = a_att if x > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * x
        env[idx] = cur

    active_env = env[env > 1e-5]
    if active_env.size == 0:
        return data.copy(), 0.0

    # Adaptive soft-knee threshold anchored at 72nd percentile of active detector RMS
    thresh_lin = float(np.percentile(active_env, 72.0))
    thresh_db = 20.0 * math.log10(max(thresh_lin, 1e-7))
    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))
    over_db = env_db - thresh_db
    knee_db = 4.0
    slope = 1.0 - (1.0 / clamped_ratio)

    gr_db = np.zeros(n_blocks, dtype=np.float64)
    hard_mask = over_db >= (0.5 * knee_db)
    soft_mask = (over_db > (-0.5 * knee_db)) & (~hard_mask)
    gr_db[hard_mask] = over_db[hard_mask] * slope
    if np.any(soft_mask):
        x_k = over_db[soft_mask] + 0.5 * knee_db
        gr_db[soft_mask] = (slope * x_k * x_k) / (2.0 * knee_db)
    gr_db = np.clip(gr_db, 0.0, clamped_max_gr)

    mean_gr_db = float(np.mean(gr_db[gr_db > 0.05])) if np.any(gr_db > 0.05) else 0.0
    if mean_gr_db <= 0.02:
        return data.copy(), 0.0

    # Linearly interpolate smooth control-rate gain curve back to sample rate
    block_centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * float(hop)
    gain_blocks = np.power(10.0, -gr_db / 20.0)
    sample_idx = np.arange(n, dtype=np.float64)
    gain_full = np.interp(sample_idx, block_centers, gain_blocks)
    glued = data * gain_full[:, np.newaxis]

    # Neutral RMS makeup gain (bounded <= +2.2 dB so we never clip headroom)
    rms_in = float(np.sqrt(np.mean(np.square(data))) + 1e-12)
    rms_out = float(np.sqrt(np.mean(np.square(glued))) + 1e-12)
    makeup = min(10.0 ** (2.2 / 20.0), max(1.0, rms_in / rms_out))
    glued = glued * makeup
    return np.ascontiguousarray(glued), round(mean_gr_db, 3)


def measure_psychoacoustic_ear_pleasure(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    bpm: float = 130.0,
) -> EarPleasureReport:
    """Measure Fletcher-Munson ear harshness, chest punch, loop monotony & drop breath."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or data.shape[0] < 512 or nyquist <= 5500.0:
        return EarPleasureReport()
    mono = 0.5 * (data[:, 0] + data[:, 1])
    if float(np.max(np.abs(data))) <= 1e-12:
        return EarPleasureReport()

    # Use active middle body (up to 45s) for spectral ear-pleasure profile
    max_s = min(mono.size, int(sample_rate) * 45)
    start_s = max(0, (mono.size - max_s) // 2)
    seg = mono[start_s : start_s + max_s]
    win = np.hanning(seg.size)
    psd = np.square(np.abs(np.fft.rfft(seg * win)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sample_rate))

    def _band_rms(lo_hz: float, hi_hz: float) -> float:
        mask = (freqs >= lo_hz) & (freqs <= min(hi_hz, 0.48 * float(sample_rate)))
        if not np.any(mask):
            return 0.0
        return float(math.sqrt(max(0.0, float(np.sum(psd[mask])))))

    warm_body = _band_rms(100.0, 250.0)
    chest_punch = _band_rms(100.0, 220.0)
    harsh_ear_canal = _band_rms(2400.0, 5000.0)
    ref_full = _band_rms(55.0, 4500.0) + 1e-12

    ear_harshness = harsh_ear_canal / (warm_body + 1e-12)
    chest_warmth = chest_punch / ref_full

    # Measure 8-bar-to-8-bar phrase monotony across the track body (catches dead copy-paste loops)
    clamped_bpm = max(85.0, min(180.0, float(bpm) if bpm > 0.0 else 130.0))
    phrase_sec = 8.0 * (4.0 * 60.0 / clamped_bpm)
    phrase_samples = max(sample_rate * 4, round(phrase_sec * float(sample_rate)))
    loop_monotony = 0.0
    if mono.size >= phrase_samples * 3:
        n_phrases = min(10, mono.size // phrase_samples)
        band_edges = (40.0, 110.0, 250.0, 600.0, 1500.0, 3500.0, 7000.0, 14000.0)
        phrase_feats: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
        for i in range(n_phrases):
            chunk = mono[i * phrase_samples : (i + 1) * phrase_samples]
            chunk_rms = float(np.sqrt(np.mean(np.square(chunk))))
            if chunk_rms < 1e-4:
                continue
            w = np.hanning(chunk.size)
            # True window-normalized PSD (independent of chunk length -> zero positive-offset bias)
            norm_denom = float(np.sum(w * w)) * float(sample_rate) + 1e-12
            c_psd = np.square(np.abs(np.fft.rfft(chunk * w))) / norm_denom
            c_f = np.fft.rfftfreq(chunk.size, d=1.0 / float(sample_rate))
            b_db = np.asarray(
                [
                    10.0
                    * math.log10(
                        float(np.sum(c_psd[(c_f >= band_edges[b]) & (c_f < band_edges[b + 1])]))
                        + 1e-12
                    )
                    for b in range(len(band_edges) - 1)
                ],
                dtype=np.float64,
            )
            # Zero-mean relative spectral shape (dB tilt across 7 perceptual bands)
            spec_rel = b_db - float(np.mean(b_db))
            sub_len = chunk.size // 8
            env_arr = np.asarray(
                [
                    float(np.sqrt(np.mean(np.square(chunk[j * sub_len : (j + 1) * sub_len]))))
                    for j in range(8)
                ],
                dtype=np.float64,
            )
            env_rel = env_arr - float(np.mean(env_arr))
            phrase_feats.append((spec_rel, env_rel, chunk_rms))
        if len(phrase_feats) >= 2:
            sims: list[float] = []
            for i in range(len(phrase_feats) - 1):
                s0, e0, r0 = phrase_feats[i]
                s1, e1, r1 = phrase_feats[i + 1]
                sn0 = float(np.linalg.norm(s0))
                sn1 = float(np.linalg.norm(s1))
                spec_sim = (
                    max(0.0, min(1.0, float(np.dot(s0, s1) / (sn0 * sn1))))
                    if (sn0 > 1e-6 and sn1 > 1e-6)
                    else 1.0
                )
                en0 = float(np.linalg.norm(e0))
                en1 = float(np.linalg.norm(e1))
                if en0 <= 1e-5 and en1 <= 1e-5:
                    env_sim = 1.0
                elif en0 <= 1e-5 or en1 <= 1e-5:
                    env_sim = 0.0
                else:
                    env_sim = max(0.0, min(1.0, float(np.dot(e0, e1) / (en0 * en1))))
                energy_match = min(r0, r1) / max(r0, r1, 1e-9)
                pair_sim = (0.50 * spec_sim + 0.50 * env_sim) * energy_match
                sims.append(max(0.0, min(1.0, pair_sim)))
            loop_monotony = max(0.0, min(1.0, float(np.percentile(sims, 75))))

    # Measure drop tension-breath contrast (pre-peak 2s dip vs peak 4s energy)
    drop_breath_db = 0.0
    win_2s = max(sample_rate, int(sample_rate * 2))
    if mono.size >= win_2s * 5:
        n_w = mono.size // win_2s
        rms_seq = np.asarray(
            [
                float(np.sqrt(np.mean(np.square(mono[k * win_2s : (k + 1) * win_2s])))) + 1e-9
                for k in range(n_w)
            ],
            dtype=np.float64,
        )
        p80 = float(np.percentile(rms_seq, 80))
        best_step = 0.0
        for k in range(1, n_w - 1):
            if rms_seq[k] >= p80 * 0.90:
                step_db = 20.0 * math.log10(rms_seq[k] / rms_seq[k - 1])
                if step_db > best_step:
                    best_step = step_db
        drop_breath_db = max(0.0, min(18.0, best_step))

    # Real-world Club Rig & Small Speaker Translation Audit:
    # 1. Mono sub correlation (<130 Hz): +1.0 = rock-solid Funktion-One sub, <0.65 = phase mud
    sub_seg = data[start_s : start_s + max_s]
    mono_sub_corr = 1.0
    if nyquist > 200.0 and sub_seg.shape[0] > 128:
        sos_sub = np.asarray(
            signal.butter(2, min(0.85, 130.0 / nyquist), btype="lowpass", output="sos"),
            dtype=np.float64,
        )
        sub_st = _safe_sos_apply(sos_sub, sub_seg)
        l_sub = sub_st[:, 0]
        r_sub = sub_st[:, 1]
        denom = float(math.sqrt(float(np.sum(l_sub * l_sub) * np.sum(r_sub * r_sub))))
        if denom > 1e-12:
            mono_sub_corr = max(-1.0, min(1.0, float(np.sum(l_sub * r_sub)) / denom))

    # 2. Small-speaker bass translation (110-280 Hz upper-bass harmonic presence vs 35-95 Hz sub)
    sub_fund = _band_rms(35.0, 95.0)
    upper_bass = _band_rms(110.0, 280.0)
    small_speaker_trans = min(1.5, upper_bass / (sub_fund + 1e-9)) if sub_fund > 1e-7 else 0.85

    # Composite Ear-Pleasure score (0.0-10.0)
    harsh_pen = max(0.0, (ear_harshness - 0.42) * 5.2)
    sub_phase_pen = max(0.0, (0.75 - mono_sub_corr) * 2.5)
    phone_trans_pen = max(0.0, (0.35 - small_speaker_trans) * 2.0)
    warmth_pts = min(2.4, max(0.4, chest_warmth * 7.5))
    evolution_pts = max(0.5, 2.6 - max(0.0, (loop_monotony - 0.92) * 28.0))
    breath_pts = min(2.2, 0.8 + drop_breath_db * 0.35)
    raw_score = (
        2.8 + warmth_pts + evolution_pts + breath_pts - harsh_pen - sub_phase_pen - phone_trans_pen
    )
    score = max(0.0, min(10.0, raw_score))

    return EarPleasureReport(
        ear_harshness_2p5_5khz=round(ear_harshness, 4),
        chest_warmth_100_220hz=round(chest_warmth, 4),
        loop_monotony_index=round(loop_monotony, 4),
        drop_breath_contrast_db=round(drop_breath_db, 2),
        ear_pleasure_score=round(score, 2),
        mono_sub_correlation=round(mono_sub_corr, 4),
        small_speaker_bass_translation=round(small_speaker_trans, 4),
    )


def apply_psychoacoustic_ear_pleasure_contour(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    max_harsh_cut_db: float = 2.6,
    pultec_chest_db: float = 0.85,
    pultec_sub_db: float = 0.55,
    mud_carve_db: float = 0.85,
    room_depth_db: float = -26.0,
) -> tuple[NDArray[np.float64], float, EarPleasureReport]:
    """Apply Fletcher-Munson ear-canal harshness taming, Pultec chest punch & 3D stereo depth.

    Pure NumPy/SciPy ($0 extra GPU):
    1. Dynamic 2.4-5.0 kHz ear-canal glare dip ONLY when harshness exceeds warm-record ratio.
    2. Pultec analog contour: tight mono <95 Hz weight + warm 105-205 Hz chest punch + clean
       275-405 Hz boxy-mud dip.
    3. Subtle 3D soundstage depth (>550 Hz side-only short micro-ambience) + silky 10.5-16 kHz
       air sheen when shimmer is clean, preserving 100% mono sub correlation below 120 Hz.
    """
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sample_rate)
    if (
        sample_rate <= 0
        or data.shape[0] <= 128
        or nyquist <= 6000.0
        or float(np.max(np.abs(data))) <= 1e-12
    ):
        return data.copy(), 0.0, EarPleasureReport()

    before = measure_psychoacoustic_ear_pleasure(data, sample_rate)
    out = data.copy()
    tamed_db = 0.0

    # 1. Wave 41: Dynamic control-rate Fletcher-Munson 2.4-5.0 kHz ear-canal glare suppressor
    # (12 ms attack / 65 ms release clamps sustained AI metallic glare up to -3.2 dB while leaving
    # crisp <15 ms hi-hat & clap transients untouched!).
    if before.ear_harshness_2p5_5khz > 0.34 and max_harsh_cut_db > 0.0:
        excess = min(1.0, (before.ear_harshness_2p5_5khz - 0.34) / 0.55)
        max_dyn_cut_db = round(min(3.2, float(max_harsh_cut_db) * excess), 3)
        if max_dyn_cut_db >= 0.15:
            h_lo = min(0.86, 2400.0 / nyquist)
            h_hi = min(0.93, 5000.0 / nyquist)
            if h_hi > h_lo + 0.01:
                sos_h = np.asarray(
                    signal.butter(2, [h_lo, h_hi], btype="bandpass", output="sos"),
                    dtype=np.float64,
                )
                harsh_band = _safe_sos_apply(sos_h, out)
                # Control-rate RMS envelope at ~2 ms hop (48kHz -> 96 samples)
                hop = max(16, round(0.002 * float(sample_rate)))
                n_total = harsh_band.shape[0]
                n_blocks = max(1, (n_total + hop - 1) // hop)
                pad_len = n_blocks * hop - n_total
                h_mono = 0.5 * (harsh_band[:, 0] + harsh_band[:, 1])
                h_padded = np.pad(h_mono, (0, pad_len), mode="constant") if pad_len > 0 else h_mono
                blk_rms = np.sqrt(np.mean(np.square(h_padded.reshape(n_blocks, hop)), axis=1))
                # 12 ms attack ignores <12 ms transient snaps; 65 ms release smoothly rides glare
                dt_blk = float(hop) / float(sample_rate)
                a_att = math.exp(-dt_blk / 0.012)
                a_rel = math.exp(-dt_blk / 0.065)
                env_blk = np.empty(n_blocks, dtype=np.float64)
                cur = float(blk_rms[0]) if n_blocks > 0 else 0.0
                for b_i in range(n_blocks):
                    x_b = float(blk_rms[b_i])
                    if x_b > cur:
                        cur = a_att * cur + (1.0 - a_att) * x_b
                    else:
                        cur = a_rel * cur + (1.0 - a_rel) * x_b
                    env_blk[b_i] = cur
                # Anchor threshold at 25th percentile so steady-state AI glare gets full suppression
                # while <12 ms drum transients bypass the 12 ms attack envelope cleanly.
                thresh = max(1e-5, float(np.percentile(env_blk, 25)) * 0.85)
                ceiling_ref = max(thresh * 1.35, float(np.percentile(env_blk, 95)))
                over = np.clip((env_blk - thresh) / max(1e-6, ceiling_ref - thresh), 0.0, 1.0)
                cut_blk_db = max_dyn_cut_db * (0.60 + 0.40 * over)
                gain_blk = np.power(10.0, -cut_blk_db / 20.0)
                # Upsample control gain linearly to sample rate
                blk_centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * float(hop)
                sample_idx = np.arange(n_total, dtype=np.float64)
                gain_h_env = np.interp(sample_idx, blk_centers, gain_blk)
                out = (out - harsh_band) + harsh_band * gain_h_env[:, np.newaxis]
                tamed_db = round(float(np.mean(cut_blk_db)), 3)

    # 2. Pultec analog low-end weight (52-95 Hz mono) + tactile chest punch (105-205 Hz)
    if pultec_sub_db > 0.0:
        s_lo = max(0.001, min(0.80, 52.0 / nyquist))
        s_hi = max(s_lo + 0.003, min(0.86, 95.0 / nyquist))
        sos_s = np.asarray(
            signal.butter(2, [s_lo, s_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        sub_b = _safe_sos_apply(sos_s, out)
        sub_m = 0.5 * (sub_b[:, 0] + sub_b[:, 1])
        sub_boost = 10.0 ** (float(pultec_sub_db) / 20.0) - 1.0
        out = out + np.column_stack([sub_m, sub_m]) * sub_boost

    if pultec_chest_db > 0.0 and before.chest_warmth_100_220hz < 0.36:
        c_lo = max(0.003, min(0.82, 105.0 / nyquist))
        c_hi = max(c_lo + 0.005, min(0.88, 205.0 / nyquist))
        sos_c = np.asarray(
            signal.butter(2, [c_lo, c_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        chest_b = _safe_sos_apply(sos_c, out)
        chest_m = 0.5 * (chest_b[:, 0] + chest_b[:, 1])
        chest_boost = 10.0 ** (float(pultec_chest_db) / 20.0) - 1.0
        out = out + np.column_stack([chest_m, chest_m]) * chest_boost

    if mud_carve_db > 0.0:
        m_lo = max(0.008, min(0.84, 275.0 / nyquist))
        m_hi = max(m_lo + 0.008, min(0.90, 405.0 / nyquist))
        sos_m = np.asarray(
            signal.butter(2, [m_lo, m_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        mud_b = _safe_sos_apply(sos_m, out)
        mud_gain = 10.0 ** (-float(mud_carve_db) / 20.0)
        out = (out - mud_b) + mud_b * mud_gain

    # 3. 3D Soundstage Micro-Depth (side-only short room ambience >550 Hz; zero mono collapse)
    d_l = round(0.011 * float(sample_rate))
    d_r = round(0.017 * float(sample_rate))
    if out.shape[0] > max(d_l, d_r) + 64 and nyquist > 4800.0:
        r_lo = min(0.82, 550.0 / nyquist)
        r_hi = min(0.92, 4200.0 / nyquist)
        if r_hi > r_lo + 0.01:
            sos_r = np.asarray(
                signal.butter(2, [r_lo, r_hi], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            mid_sig = 0.5 * (out[:, 0] + out[:, 1])
            room_src = _safe_sos_apply(sos_r, np.column_stack([mid_sig, mid_sig]))[:, 0]
            wet_room = np.zeros_like(out)
            wet_room[d_l:, 0] = room_src[:-d_l]
            wet_room[d_r:, 1] = -room_src[:-d_r]
            # Keep strictly side-only so mono sum is mathematically unaffected
            w_side = 0.5 * (wet_room[:, 0] - wet_room[:, 1])
            room_gain = 10.0 ** (float(room_depth_db) / 20.0)
            out = out + np.column_stack([w_side, -w_side]) * room_gain

    # 4. Silky Console Air (+0.8 dB 10.5-16 kHz ONLY when shimmer is already clean)
    shimmer_now, _ = measure_hf_shimmer_and_mud(out, sample_rate)
    if shimmer_now < 0.032 and nyquist > 11500.0:
        a_lo = min(0.90, 10500.0 / nyquist)
        a_hi = min(0.96, min(16000.0, 0.46 * float(sample_rate)) / nyquist)
        if a_hi > a_lo + 0.01:
            sos_a = np.asarray(
                signal.butter(2, [a_lo, a_hi], btype="bandpass", output="sos"),
                dtype=np.float64,
            )
            air_b = _safe_sos_apply(sos_a, out)
            air_boost = 10.0 ** (0.8 / 20.0) - 1.0
            out = out + air_b * air_boost

    after = measure_psychoacoustic_ear_pleasure(out, sample_rate)
    return np.ascontiguousarray(out), round(tamed_db, 3), after


def humanize_club_mix_2bus(
    input_path: Path,
    output_path: Path,
    *,
    target_genre: str = "uk_garage",
    config: ClubHumanizerConfig | None = None,
    target_band_db: Mapping[str, float] | None = None,
    crate_eq_blend: float = 0.55,
) -> ClubHumanizerResult:
    """Apply deterministic 2-bus De-AI club finishing before `master_for_club()`."""
    cfg = _genre_tuned_config(target_genre, config)
    stereo, sr = load_stereo_audio(input_path)
    data = _ensure_stereo(stereo)

    shimmer_before, mud_before = measure_hf_shimmer_and_mud(data, sr)
    crest_before = _compute_crest_db(data)

    # Wave 43 Transparent 2-Bus Finishing: preserve native 48 kHz phase coherence, hi-hat sparkle,
    # and transient snap! Only attenuate shimmer or carve mud when measurements actually warrant it.
    stage = data
    if shimmer_before > 0.048:
        stage = attenuate_diffusion_shimmer(
            stage, sr, strength=min(0.45, cfg.shimmer_strength * 0.75)
        )
    if mud_before > 0.40:
        stage = carve_low_mid_mud(stage, sr, cut_db=min(1.6, cfg.mud_cut_db))
    stage = apply_analog_console_warmth(
        stage,
        sr,
        drive=min(0.18, cfg.analog_drive * 0.60),
        stereo_width_above_250hz=min(1.06, cfg.stereo_width_above_250hz),
    )
    stage, ear_tamed_db, ear_report = apply_psychoacoustic_ear_pleasure_contour(
        stage,
        sr,
        mud_carve_db=0.0 if mud_before < 0.34 else 0.75,
        pultec_sub_db=0.0,
    )
    stage, bus_glue_gr_db = apply_console_bus_glue(stage, sr, ratio=1.8, max_gr_db=1.6)
    stage, drift_report = compensate_long_horizon_drift(stage, sr)
    crate_eq_applied = False
    if target_band_db and crate_eq_blend > 0.0:
        stage, crate_eq_applied = apply_crate_spectral_match(
            stage, sr, target_band_db, blend=crate_eq_blend
        )
    finished = _safe_headroom_normalize(stage, headroom_dbfs=cfg.headroom_dbfs)

    shimmer_after, mud_after = measure_hf_shimmer_and_mud(finished, sr)
    crest_after = _compute_crest_db(finished)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), finished, sr, subtype="PCM_24", format="WAV")
    return ClubHumanizerResult(
        output_path=output_path,
        mode="2bus_de_ai_finisher",
        sample_rate=sr,
        shimmer_index_before=shimmer_before,
        shimmer_index_after=shimmer_after,
        mud_ratio_before=mud_before,
        mud_ratio_after=mud_after,
        crest_before_db=crest_before,
        crest_after_db=crest_after,
        sidechain_duck_db=0.0,
        stems_processed=("mix_2bus",),
        vocal_demask_db=0.0,
        dub_bleed_suppression_db=0.0,
        crate_eq_applied=crate_eq_applied,
        long_horizon_hf_drift_db=drift_report.hf_air_drift_db,
        long_horizon_width_drift_pct=drift_report.stereo_width_drift_pct,
        long_horizon_compensated=drift_report.needs_compensation,
        console_bus_glue_gr_db=bus_glue_gr_db,
        ear_harshness_tamed_db=ear_tamed_db,
        ear_pleasure_score_after=ear_report.ear_pleasure_score,
    )


def _apply_tempo_synced_dub_micro_echo(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    bpm: float = 132.0,
    send_db: float = -20.5,
) -> tuple[NDArray[np.float64], bool]:
    """Add subtle tempo-synced dotted-8th/quarter stereo dub throw on 650-3400 Hz band only."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sample_rate)
    clamped_bpm = max(85.0, min(185.0, float(bpm) if bpm > 0.0 else 132.0))
    d_left = round(0.75 * (60.0 / clamped_bpm) * float(sample_rate))  # dotted 8th
    d_right = round(1.00 * (60.0 / clamped_bpm) * float(sample_rate))  # quarter note
    if (
        sample_rate <= 0
        or nyquist <= 4000.0
        or data.shape[0] <= max(d_left, d_right) + 64
        or float(np.max(np.abs(data))) <= 1e-6
    ):
        return data.copy(), False
    lo = max(0.01, min(0.82, 650.0 / nyquist))
    hi = max(lo + 0.01, min(0.92, 3400.0 / nyquist))
    sos = np.asarray(signal.butter(2, [lo, hi], btype="bandpass", output="sos"), dtype=np.float64)
    mid_src = 0.5 * (data[:, 0] + data[:, 1])
    filt = _safe_sos_apply(sos, np.column_stack([mid_src, mid_src]))[:, 0]
    wet = np.zeros_like(data)
    wet[d_left:, 0] = filt[:-d_left]
    wet[d_right:, 1] = filt[:-d_right]
    # Keep strictly wide stereo throw with subtle feedback tap
    gain = 10.0 ** (float(send_db) / 20.0)
    return np.ascontiguousarray(data + wet * gain), True


def apply_parallel_ny_drum_crush(
    drums_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    blend_db: float = -11.5,
    drive: float = 1.75,
) -> tuple[NDArray[np.float64], bool]:
    """Blend a classic New York parallel drum-smash bus (`65-6000 Hz`) beneath dry crisp drums.

    Adds dense analog club weight and rimshot/snare body without flattening dry transient snap.
    """
    data = _ensure_stereo(drums_stereo)
    nyquist = 0.5 * float(sample_rate)
    if (
        sample_rate <= 0
        or data.shape[0] <= 128
        or nyquist <= 6500.0
        or float(np.max(np.abs(data))) <= 1e-6
    ):
        return data.copy(), False
    lo = max(0.002, min(0.80, 65.0 / nyquist))
    hi = max(lo + 0.01, min(0.92, 6000.0 / nyquist))
    sos = np.asarray(signal.butter(2, [lo, hi], btype="bandpass", output="sos"), dtype=np.float64)
    body = _safe_sos_apply(sos, data)
    env = np.asarray(
        ndimage.uniform_filter1d(
            0.5 * (np.abs(body[:, 0]) + np.abs(body[:, 1])),
            size=max(8, round(0.014 * float(sample_rate))),
        ),
        dtype=np.float64,
    )
    ref_rms = float(np.sqrt(np.mean(np.square(body))) + 1e-9)
    excess = np.maximum(0.0, env / max(ref_rms * 0.75, 1e-6) - 1.0)
    comp_gain = (1.0 / np.power(1.0 + excess, 0.55))[:, np.newaxis]
    crushed = np.tanh(body * comp_gain * float(drive)) / math.tanh(float(drive))
    wet_gain = 10.0 ** (float(blend_db) / 20.0)
    out = data + crushed * wet_gain
    in_peak = float(np.max(np.abs(data)))
    out_peak = float(np.max(np.abs(out)))
    if out_peak > max(in_peak * 1.04, 1e-6):
        out = out * ((in_peak * 1.04) / out_peak)
    return np.ascontiguousarray(out), True


def rebalance_club_stems_like_pro_engineer(
    stems: dict[str, NDArray[np.float64]],
    sample_rate: int,
    *,
    bpm: float = 132.0,
    target_genre: str = "uk_garage",
    stem_gain_overrides_db: Mapping[str, float] | None = None,
    extra_bass_punch: bool = False,
    extra_dub_space: bool = False,
    drums_already_glued: bool = False,
    bass_already_warmed: bool = False,
) -> tuple[dict[str, NDArray[np.float64]], float, float, bool]:
    """Re-mix isolated 4 stems to pro club balance (punchy drums/sub front, tucked wide synths).

    Fixes the #1 AI music mix tell where `other` synths/pads sit too loud and dry in the center
    while `drums` sit recessed. Strictly preserves `<120 Hz` mono sub and drum transients,
    caps cumulative `other` stereo side/mid <= 0.72, prevents double saturation, and honors
    live producer stem faders.
    """
    out = {k: v.copy() for k, v in stems.items()}
    drums = out.get("drums")
    bass = out.get("bass")
    other = out.get("other")
    vocals = out.get("vocals")

    drums_db_applied = 0.0
    other_db_applied = 0.0
    dub_space_applied = False
    other_send_db = -16.8 if extra_dub_space else -21.5
    vocal_send_db = -15.8 if extra_dub_space else -20.0

    def _rms(arr: NDArray[np.float64] | None) -> float:
        if arr is None or arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(arr))))

    d_rms = _rms(drums)
    b_rms = _rms(bass)
    o_rms = _rms(other)

    # 1. Tuck overly loud `other` synth wall behind drums+bass & cap stereo side/mid <= 0.72
    if drums is not None and other is not None and d_rms > 1e-5 and o_rms > 1e-5:
        ratio_od = o_rms / d_rms
        # Pro club target: `other` sits around 0.55-0.68x of drum RMS so kick/snare/sub dominate
        target_cap = 0.62 if target_genre in ("tech_house", "bassline", "speed_garage") else 0.68
        if ratio_od > target_cap:
            excess_db = 20.0 * math.log10(ratio_od / target_cap)
            tuck_db = -min(3.2, round(excess_db * 0.72, 2))
            if abs(tuck_db) >= 0.15:
                other = other * (10.0 ** (tuck_db / 20.0))
                other_db_applied = tuck_db
        # Subtle wide stereo pocket above 340 Hz on `other` with strict side/mid <= 0.72 phase cap
        nyquist = 0.5 * float(sample_rate)
        if sample_rate > 0 and other.shape[0] > 128 and nyquist > 500.0:
            sos_hi = np.asarray(
                signal.butter(2, min(0.88, 340.0 / nyquist), btype="highpass", output="sos"),
                dtype=np.float64,
            )
            o_hi = _safe_sos_apply(sos_hi, other)
            o_lo = other - o_hi
            m_hi = 0.5 * (o_hi[:, 0] + o_hi[:, 1])
            s_hi = 0.5 * (o_hi[:, 0] - o_hi[:, 1]) * (1.18 if extra_dub_space else 1.12)
            m_rms = float(np.sqrt(np.mean(np.square(m_hi))) + 1e-9)
            s_rms = float(np.sqrt(np.mean(np.square(s_hi))) + 1e-9)
            if (s_rms / m_rms) > 0.72:
                s_hi = s_hi * ((0.72 * m_rms) / s_rms)
            other = np.column_stack([o_lo[:, 0] + m_hi + s_hi, o_lo[:, 1] + m_hi - s_hi])
        if extra_dub_space:
            other, did_dub_o = _apply_tempo_synced_dub_micro_echo(
                other, sample_rate, bpm=bpm, send_db=other_send_db
            )
            dub_space_applied = dub_space_applied or did_dub_o
        out["other"] = other

    # 2. Layer NY parallel drum bus (only if not already glued!) + lift recessed drums forward
    if drums is not None and d_rms > 1e-5:
        if not drums_already_glued:
            drums, _ = apply_parallel_ny_drum_crush(drums, sample_rate, blend_db=-11.5, drive=1.75)
        if b_rms > 1e-5 or o_rms > 1e-5:
            body_ref = max(b_rms, _rms(out.get("other")))
            if body_ref > d_rms * 1.10:
                deficit_db = 20.0 * math.log10(body_ref / (d_rms * 1.05))
                boost_db = min(1.8, round(deficit_db * 0.65, 2))
                if boost_db >= 0.2:
                    drums = drums * (10.0 ** (boost_db / 20.0))
                    drums_db_applied = boost_db
        out["drums"] = drums

    # 3. Single-pass Bass Translation Punch (never double-saturates an already warmed bass stem!)
    if bass is not None and _rms(bass) > 1e-5:
        bass_out = bass
        nyquist_b = 0.5 * float(sample_rate)
        needs_auto_trans_punch = False
        if sample_rate > 0 and bass.shape[0] > 512 and nyquist_b > 400.0:
            b_mono = 0.5 * (bass[:, 0] + bass[:, 1])
            b_seg = b_mono[: min(b_mono.size, int(sample_rate * 20))]
            bw = np.hanning(b_seg.size)
            b_psd = np.square(np.abs(np.fft.rfft(b_seg * bw)))
            b_f = np.fft.rfftfreq(b_seg.size, d=1.0 / float(sample_rate))
            sub_e = float(np.sqrt(np.sum(b_psd[(b_f >= 35.0) & (b_f <= 95.0)]) + 1e-18))
            up_e = float(np.sqrt(np.sum(b_psd[(b_f >= 110.0) & (b_f <= 280.0)]) + 1e-18))
            if sub_e > 1e-6 and (up_e / sub_e) < 0.45:
                needs_auto_trans_punch = True

        if extra_bass_punch:
            if not bass_already_warmed:
                bass_out = apply_bass_harmonic_warmth(
                    bass_out, sample_rate, drive=0.65, sub_harmonic_projection=0.35
                )
            bass_out = bass_out * (10.0 ** (1.45 / 20.0))
        elif needs_auto_trans_punch:
            if not bass_already_warmed:
                bass_out = apply_bass_harmonic_warmth(
                    bass_out, sample_rate, drive=0.45, sub_harmonic_projection=0.28
                )
            bass_out = bass_out * (10.0 ** (0.95 / 20.0))
        out["bass"] = bass_out

    # 4. Tempo-synced dub throw on vocals ONLY when extra_dub_space=True (keep default hooks dry!)
    if extra_dub_space and vocals is not None and _rms(vocals) > 1e-5:
        v_dub, did_dub_v = _apply_tempo_synced_dub_micro_echo(
            vocals, sample_rate, bpm=bpm, send_db=vocal_send_db
        )
        out["vocals"] = v_dub
        dub_space_applied = dub_space_applied or did_dub_v

    # 5. Apply explicit producer live stem fader overrides (`-9.0..+6.0 dB` per stem role)
    if stem_gain_overrides_db:
        for role in ("drums", "bass", "vocals", "other"):
            if role not in out or role not in stem_gain_overrides_db:
                continue
            try:
                g_db = max(-9.0, min(6.0, float(stem_gain_overrides_db[role])))
            except (TypeError, ValueError):
                continue
            if abs(g_db) >= 0.05:
                out[role] = out[role] * (10.0 ** (g_db / 20.0))
                if role == "drums":
                    drums_db_applied += g_db
                elif role == "other":
                    other_db_applied += g_db

    return out, round(drums_db_applied, 2), round(other_db_applied, 2), dub_space_applied


def humanize_club_stems_mixdown(
    stem_paths: Mapping[str, Path],
    output_path: Path,
    *,
    target_genre: str = "uk_garage",
    config: ClubHumanizerConfig | None = None,
    target_band_db: Mapping[str, float] | None = None,
    crate_eq_blend: float = 0.55,
    dub_vocal_bleed_ref: Path | None = None,
    bpm: float = 132.0,
    stem_gain_overrides_db: Mapping[str, float] | None = None,
    extra_bass_punch: bool = False,
    extra_dub_space: bool = False,
    skip_vocal_pre_polish: bool = False,
) -> ClubHumanizerResult:
    """Process separated `drums`, `bass`, `vocals`, `other` stems and sum into a club mixdown."""
    cfg = _genre_tuned_config(target_genre, config)
    g_low = (target_genre or "uk_garage").strip().lower()
    clamped_bpm = max(112.0, min(155.0, float(bpm) if bpm > 0.0 else 132.0))
    beat_ms = 60000.0 / clamped_bpm
    # Wave 39: Tempo-synced sidechain release breathes cleanly back up on the offbeat
    if config is None:
        if g_low == "tech_house":
            eff_sc_release_ms = round(min(145.0, 0.30 * beat_ms), 1)
        else:
            eff_sc_release_ms = round(min(115.0, 0.28 * beat_ms), 1)
    else:
        eff_sc_release_ms = float(cfg.sidechain_release_ms)

    loaded: dict[str, NDArray[np.float64]] = {}
    sample_rate = 48000
    min_len: int | None = None
    for role in ("drums", "bass", "vocals", "other"):
        path = stem_paths.get(role)
        if path is not None and Path(path).is_file():
            arr, sr = load_stereo_audio(Path(path))
            stereo = _ensure_stereo(arr)
            sample_rate = int(sr)
            loaded[role] = stereo
            min_len = stereo.shape[0] if min_len is None else min(min_len, stereo.shape[0])

    if not loaded or min_len is None or min_len == 0:
        raise FileNotFoundError(
            "humanize_club_stems_mixdown requires at least one readable stem WAV"
        )

    for role in list(loaded):
        loaded[role] = loaded[role][:min_len]

    raw_sum = np.zeros((min_len, 2), dtype=np.float64)
    for arr in loaded.values():
        raw_sum += arr
    shimmer_before, mud_before = measure_hf_shimmer_and_mud(raw_sum, sample_rate)
    crest_before = _compute_crest_db(raw_sum)

    processed: dict[str, NDArray[np.float64]] = {}
    max_sidechain_db = 0.0
    vocal_demask_db = 0.0
    dub_bleed_suppression_db = 0.0
    bass_harmonic_projected = False

    drums_proc: NDArray[np.float64] | None = None
    nyquist = 0.5 * float(sample_rate)
    if "drums" in loaded:
        d = attenuate_diffusion_shimmer(loaded["drums"], sample_rate, strength=cfg.shimmer_strength)
        d = shape_drum_transients(
            d,
            sample_rate,
            attack_boost=cfg.drum_transient_attack,
            sustain_tighten=cfg.drum_sustain_tighten,
            top_sustain_tighten=0.26 if g_low == "tech_house" else 0.20,
        )
        d = apply_parallel_drum_glue_and_air(
            d, sample_rate, air_boost_db=1.3 if g_low == "uk_garage" else 1.1
        )
        # Lock <115 Hz kick fundamental cleanly to mono before summing
        if min_len > 64 and nyquist > 220.0:
            sos_dl = np.asarray(
                signal.butter(2, min(0.88, 115.0 / nyquist), btype="lowpass", output="sos"),
                dtype=np.float64,
            )
            d_low = _safe_sos_apply(sos_dl, d)
            d_low_m = 0.5 * (d_low[:, 0] + d_low[:, 1])
            d_hi = d - d_low
            d = np.column_stack([d_low_m + d_hi[:, 0], d_low_m + d_hi[:, 1]])
        drums_proc = d
        processed["drums"] = d

    bass_warmed_once = False
    if "bass" in loaded:
        b = loaded["bass"]
        # Phase-coherent mono lock below 130 Hz on bass stem
        if min_len > 64 and nyquist > 200.0:
            sos_lp = np.asarray(
                signal.butter(2, min(0.90, 130.0 / nyquist), btype="lowpass", output="sos"),
                dtype=np.float64,
            )
            low = _safe_sos_apply(sos_lp, b)
            low_m = 0.5 * (low[:, 0] + low[:, 1])
            high = b - low
            b = np.column_stack([low_m + high[:, 0], low_m + high[:, 1]])
        eff_bass_drive = min(0.65, cfg.bass_harmonic_drive + (0.20 if extra_bass_punch else 0.0))
        eff_bass_proj = min(0.45, cfg.bass_sub_projection + (0.12 if extra_bass_punch else 0.0))
        b = apply_bass_harmonic_warmth(
            b,
            sample_rate,
            drive=eff_bass_drive,
            sub_harmonic_projection=eff_bass_proj,
        )
        bass_warmed_once = True
        bass_harmonic_projected = eff_bass_proj > 0.0
        if drums_proc is not None:
            b, _ = align_bass_kick_sub_polarity(drums_proc, b, sample_rate)
            b, duck_b = apply_kick_sidechain_ducking(
                b,
                drums_proc,
                sample_rate,
                depth_db=cfg.kick_sidechain_bass_db,
                release_ms=eff_sc_release_ms,
                attack_ms=1.5,
                lookahead_ms=3.0,
                multiband_split_hz=150.0,
                upper_band_ratio=0.30,
            )
            max_sidechain_db = max(max_sidechain_db, duck_b)
        processed["bass"] = b

    if "vocals" in loaded:
        v = polish_vocal_stem(
            loaded["vocals"], sample_rate, skip_pre_eq_and_deess=skip_vocal_pre_polish
        )
        processed["vocals"] = v

    if "other" in loaded:
        o = loaded["other"]
        # High-pass `other` synths/chords at 95 Hz LR4 so synths never pollute mono club sub
        if min_len > 64 and nyquist > 220.0:
            sos_ohp = np.asarray(
                signal.butter(2, min(0.88, 95.0 / nyquist), btype="highpass", output="sos"),
                dtype=np.float64,
            )
            o = _safe_sos_apply(sos_ohp, o)
        o = attenuate_diffusion_shimmer(o, sample_rate, strength=cfg.shimmer_strength * 0.85)
        o = carve_low_mid_mud(o, sample_rate, cut_db=cfg.mud_cut_db)
        if drums_proc is not None:
            o, duck_o = apply_kick_sidechain_ducking(
                o,
                drums_proc,
                sample_rate,
                depth_db=cfg.kick_sidechain_other_db,
                release_ms=eff_sc_release_ms,
                attack_ms=1.5,
                lookahead_ms=3.0,
            )
            max_sidechain_db = max(max_sidechain_db, duck_o)
        # Gentle +0.9 dB >9 kHz vibrant UKG club air sheen when shimmer is clean
        if g_low == "uk_garage" and nyquist > 10000.0:
            o_shim, _ = measure_hf_shimmer_and_mud(o, sample_rate)
            if o_shim < 0.032:
                sos_uair = np.asarray(
                    signal.butter(
                        2,
                        [min(0.90, 9000.0 / nyquist), min(0.96, 15000.0 / nyquist)],
                        btype="bandpass",
                        output="sos",
                    ),
                    dtype=np.float64,
                )
                o = o + _safe_sos_apply(sos_uair, o) * (10.0 ** (0.9 / 20.0) - 1.0)
        processed["other"] = o

    if "vocals" in processed:
        voc_cl, bass_cl, other_cl, vocal_demask_db = apply_vocal_sub_demasking(
            processed["vocals"],
            processed.get("bass"),
            processed.get("other"),
            drums_proc,
            sample_rate,
        )
        processed["vocals"] = voc_cl
        if bass_cl is not None:
            processed["bass"] = bass_cl
        if other_cl is not None:
            processed["other"] = other_cl
    elif (
        dub_vocal_bleed_ref is not None
        and Path(dub_vocal_bleed_ref).is_file()
        and "other" in processed
    ):
        ref_arr, _ref_sr = load_stereo_audio(Path(dub_vocal_bleed_ref))
        ref_vocals = _ensure_stereo(ref_arr)[:min_len]
        cleaned_other, dub_bleed_suppression_db = suppress_dub_vocal_bleed(
            processed["other"],
            ref_vocals,
            sample_rate,
            drums_stereo=drums_proc,
        )
        processed["other"] = cleaned_other

    # Wave 25/29/39: Single-pass Pro-Engineer 4-Stem Rebalancing & Live Sculptor Faders
    processed, rebal_drums_db, rebal_other_db, dub_space_ok = (
        rebalance_club_stems_like_pro_engineer(
            processed,
            sample_rate,
            bpm=bpm,
            target_genre=target_genre,
            stem_gain_overrides_db=stem_gain_overrides_db,
            extra_bass_punch=extra_bass_punch,
            extra_dub_space=extra_dub_space,
            drums_already_glued=drums_proc is not None,
            bass_already_warmed=bass_warmed_once,
        )
    )

    summed = np.zeros((min_len, 2), dtype=np.float64)
    for arr in processed.values():
        summed += arr

    summed = apply_analog_console_warmth(
        summed,
        sample_rate,
        drive=cfg.analog_drive * 0.5,
        stereo_width_above_250hz=1.04,
    )
    summed, ear_tamed_db, ear_report = apply_psychoacoustic_ear_pleasure_contour(
        summed, sample_rate
    )
    summed, bus_glue_gr_db = apply_console_bus_glue(summed, sample_rate, ratio=2.2, max_gr_db=2.6)
    summed, drift_report = compensate_long_horizon_drift(summed, sample_rate)
    crate_eq_applied = False
    if target_band_db:
        summed, crate_eq_applied = apply_crate_spectral_match(
            summed, sample_rate, target_band_db, blend=crate_eq_blend
        )
    # Wave 39: Gentle 17.8 kHz ultrasonic aliasing roll-off for clean Pioneer CDJ-3000 DAC headroom
    if sample_rate >= 44100 and min_len > 128 and nyquist > 18500.0:
        sos_cdj = np.asarray(
            signal.butter(2, min(0.95, 17800.0 / nyquist), btype="lowpass", output="sos"),
            dtype=np.float64,
        )
        summed = _safe_sos_apply(sos_cdj, summed)
    finished = _safe_headroom_normalize(summed, headroom_dbfs=cfg.headroom_dbfs)

    shimmer_after, mud_after = measure_hf_shimmer_and_mud(finished, sample_rate)
    crest_after = _compute_crest_db(finished)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), finished, sample_rate, subtype="PCM_24", format="WAV")
    return ClubHumanizerResult(
        output_path=output_path,
        mode="4stem_hybrid_club_mixdown",
        sample_rate=sample_rate,
        shimmer_index_before=shimmer_before,
        shimmer_index_after=shimmer_after,
        mud_ratio_before=mud_before,
        mud_ratio_after=mud_after,
        crest_before_db=crest_before,
        crest_after_db=crest_after,
        sidechain_duck_db=round(max_sidechain_db, 3),
        stems_processed=tuple(sorted(processed.keys())),
        vocal_demask_db=round(vocal_demask_db, 3),
        dub_bleed_suppression_db=round(dub_bleed_suppression_db, 3),
        crate_eq_applied=crate_eq_applied,
        long_horizon_hf_drift_db=drift_report.hf_air_drift_db,
        long_horizon_width_drift_pct=drift_report.stereo_width_drift_pct,
        long_horizon_compensated=drift_report.needs_compensation,
        bass_harmonic_projected=bass_harmonic_projected,
        console_bus_glue_gr_db=bus_glue_gr_db,
        ear_harshness_tamed_db=ear_tamed_db,
        ear_pleasure_score_after=ear_report.ear_pleasure_score,
        stem_rebalance_drums_db=rebal_drums_db,
        stem_rebalance_other_db=rebal_other_db,
        dub_space_applied=dub_space_ok,
    )
