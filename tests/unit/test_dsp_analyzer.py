"""Deterministic offline unit tests for `packages/mcp_dsp_analyzer`."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer import (
    BeatThisResult,
    PitchTrackResult,
    StemSeparationResult,
    analyze_track,
    compute_loudness_metrics,
    compute_sub_mono_correlation,
    estimate_key_camelot,
)

CAMELOT_RE = re.compile(r"^(?:[1-9]|1[0-2])[AB]$")


def _synthesize_club_fixture(
    *,
    sample_rate: int = 48000,
    duration_sec: float = 8.0,
    bpm: float = 132.0,
    invert_sub_phase: bool = False,
) -> NDArray[np.float64]:
    """Generate a deterministic stereo WAV signal: 60Hz sub + A-minor triad + 4x4 clicks."""
    n_samples = int(sample_rate * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    # 60 Hz sub-bass sine
    sub_l = 0.25 * np.sin(2.0 * np.pi * 60.0 * t)
    sub_r = -sub_l if invert_sub_phase else sub_l.copy()

    # A minor triad (A3=220Hz, C4=261.63Hz, E4=329.63Hz) above sub crossover
    chord = (
        0.10 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.08 * np.sin(2.0 * np.pi * 329.63 * t)
    )

    # Crisp click impulses on every quarter-note beat for deterministic BPM & crest factor
    clicks = np.zeros(n_samples, dtype=np.float64)
    beat_period = 60.0 / bpm
    click_len = int(0.015 * sample_rate)
    click_t = np.arange(click_len, dtype=np.float64) / float(sample_rate)
    click_env = np.exp(-click_t / 0.003)
    click_wave = 0.45 * click_env * np.sin(2.0 * np.pi * 1200.0 * click_t)

    beat_idx = 0
    while True:
        start = round(beat_idx * beat_period * sample_rate)
        if start + click_len >= n_samples:
            break
        clicks[start : start + click_len] += click_wave
        beat_idx += 1

    left = np.clip(sub_l + chord + clicks, -0.95, 0.95)
    right = np.clip(sub_r + chord + clicks, -0.95, 0.95)
    return np.column_stack([left, right])


def test_sub_mono_correlation_mono_vs_inverted_phase() -> None:
    sr = 48000
    mono_sub = _synthesize_club_fixture(sample_rate=sr, duration_sec=4.0, invert_sub_phase=False)
    inverted_sub = _synthesize_club_fixture(sample_rate=sr, duration_sec=4.0, invert_sub_phase=True)

    corr_mono = compute_sub_mono_correlation(mono_sub, sr, cutoff_hz=120.0)
    corr_inverted = compute_sub_mono_correlation(inverted_sub, sr, cutoff_hz=120.0)

    assert corr_mono > 0.98
    assert corr_inverted < -0.98
    assert -1.0 <= corr_inverted <= 1.0
    assert -1.0 <= corr_mono <= 1.0


def test_loudness_true_peak_and_crest_factor_bounds() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    # Pure 1 kHz sine at -6 dBFS amplitude (0.5): expected crest factor ~3.01 dB, peak ~-6.02 dBTP
    sine = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    stereo_sine = np.column_stack([sine, sine])

    metrics = compute_loudness_metrics(stereo_sine, sr)
    assert -12.0 < metrics.integrated_lufs < -6.0
    assert metrics.true_peak_dbtp == pytest.approx(-6.02, abs=0.15)
    assert metrics.crest_factor_db == pytest.approx(3.01, abs=0.1)

    # Club mix with transient clicks should exhibit a higher crest factor than a pure sine
    club_mix = _synthesize_club_fixture(sample_rate=sr, duration_sec=4.0)
    club_metrics = compute_loudness_metrics(club_mix, sr)
    assert club_metrics.crest_factor_db > metrics.crest_factor_db
    assert club_metrics.true_peak_dbtp <= 0.5


def test_camelot_key_detection_valid_format_and_triad_accuracy() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    # Pure A minor triad (A, C, E)
    a_minor = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.25 * np.sin(2.0 * np.pi * 329.63 * t)
    )
    camelot, musical = estimate_key_camelot(a_minor, sr)
    assert CAMELOT_RE.fullmatch(camelot)
    assert camelot == "8A"
    assert musical == "A minor"


def test_analyze_track_cpu_returns_valid_dsp_analysis_report(tmp_path: Path) -> None:
    sr = 48000
    wav_path = tmp_path / "synthetic_ukg_132bpm.wav"
    audio = _synthesize_club_fixture(
        sample_rate=sr,
        duration_sec=10.0,
        bpm=132.0,
        invert_sub_phase=False,
    )
    sf.write(str(wav_path), audio, sr, subtype="PCM_24")

    report = analyze_track(wav_path)

    assert isinstance(report, DSPAnalysisReport)
    assert report.bpm > 0.0
    assert 0.0 <= report.bpm_confidence <= 1.0
    assert report.downbeat_sec >= 0.0
    assert len(report.beat_grid_sec) >= 4
    assert 45.0 <= report.swing_ratio_pct <= 75.0
    assert CAMELOT_RE.fullmatch(report.key_camelot)
    assert report.sub_mono_correlation_120hz > 0.95
    assert -30.0 < report.integrated_lufs < 0.0
    assert report.true_peak_dbtp <= 0.5
    assert report.crest_factor_db > 3.0
    assert len(report.structural_segments) >= 1
    assert report.stem_b2_keys == {}


def test_analyze_track_with_injected_gpu_adapter(tmp_path: Path) -> None:
    sr = 48000
    wav_path = tmp_path / "synthetic_gpu_override.wav"
    audio = _synthesize_club_fixture(sample_rate=sr, duration_sec=6.0, bpm=136.0)
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")

    class _MockGPUAdapter:
        def separate_stems(
            self,
            audio_path: Path,
            output_dir: Path,
            *,
            model_name: str = "bs_roformer",
        ) -> StemSeparationResult:
            _ = (audio_path, output_dir)
            return StemSeparationResult(
                stem_b2_keys={
                    "drums": "stems/t1/drums.wav",
                    "bass": "stems/t1/bass.wav",
                    "vocals": "stems/t1/vocals.wav",
                    "other": "stems/t1/other.wav",
                },
                model_name=model_name,
            )

        def track_beats(self, audio_path: Path) -> BeatThisResult:
            _ = audio_path
            return BeatThisResult(
                bpm=136.0,
                bpm_confidence=0.99,
                downbeat_sec=0.01,
                beat_grid_sec=[0.01, 0.4512, 0.8924, 1.3335],
            )

        def estimate_pitch(self, audio_path: Path) -> PitchTrackResult:
            _ = audio_path
            return PitchTrackResult(
                f0_hz=[60.0, 60.0],
                confidence=[0.95, 0.96],
                key_camelot="9A",
                key_musical="E minor",
            )

    report = analyze_track(wav_path, gpu_adapter=_MockGPUAdapter())

    assert report.bpm == 136.0
    assert report.bpm_confidence == 0.99
    assert report.key_camelot == "9A"
    assert report.key_musical == "E minor"
    assert set(report.stem_b2_keys) == {"drums", "bass", "vocals", "other"}
