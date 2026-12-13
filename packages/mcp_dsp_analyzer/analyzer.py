"""Track DSP analyzer orchestrating deterministic CPU metrics and optional GPU adapters."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer.dsp_metrics import (
    compute_loudness_metrics,
    compute_sub_mono_correlation,
    estimate_key_camelot,
    estimate_rhythm_and_grid,
    estimate_structural_segments,
    load_stereo_audio,
    to_mono,
)
from packages.mcp_dsp_analyzer.gpu_adapter import CPUFallbackGPUAdapter, GPUAnalyzerAdapter


def analyze_track(
    audio_path: Path,
    *,
    gpu_adapter: GPUAnalyzerAdapter | None = None,
    stem_output_dir: Path | None = None,
    stem_b2_keys: Mapping[str, str] | None = None,
    stem_model_name: str = "bs_roformer",
) -> DSPAnalysisReport:
    """Analyze an audio file and return a validated `DSPAnalysisReport`."""
    stereo, sample_rate = load_stereo_audio(audio_path)
    mono = to_mono(stereo)

    sub_corr = compute_sub_mono_correlation(stereo, sample_rate, cutoff_hz=120.0)
    loudness = compute_loudness_metrics(stereo, sample_rate)
    rhythm = estimate_rhythm_and_grid(mono, sample_rate)
    key_camelot, key_musical = estimate_key_camelot(mono, sample_rate)

    adapter: GPUAnalyzerAdapter = (
        gpu_adapter if gpu_adapter is not None else CPUFallbackGPUAdapter()
    )

    bpm = rhythm.bpm
    bpm_confidence = rhythm.bpm_confidence
    downbeat_sec = rhythm.downbeat_sec
    beat_grid_sec = rhythm.beat_grid_sec

    gpu_beats = adapter.track_beats(audio_path)
    if gpu_beats is not None:
        bpm = gpu_beats.bpm
        bpm_confidence = gpu_beats.bpm_confidence
        downbeat_sec = gpu_beats.downbeat_sec
        beat_grid_sec = gpu_beats.beat_grid_sec

    gpu_pitch = adapter.estimate_pitch(audio_path)
    if gpu_pitch is not None and gpu_pitch.key_camelot and gpu_pitch.key_musical:
        key_camelot = gpu_pitch.key_camelot
        key_musical = gpu_pitch.key_musical

    merged_stem_keys: dict[str, str] = dict(stem_b2_keys) if stem_b2_keys is not None else {}

    temp_stem_dir: Path | None = None
    try:
        target_stem_dir = stem_output_dir
        if target_stem_dir is None:
            temp_stem_dir = Path(tempfile.mkdtemp(prefix="audio_swarm_stems_"))
            target_stem_dir = temp_stem_dir
        stem_result = adapter.separate_stems(
            audio_path,
            target_stem_dir,
            model_name=stem_model_name,
        )
        merged_stem_keys.update(stem_result.stem_b2_keys)
    finally:
        if temp_stem_dir is not None and temp_stem_dir.exists():
            shutil.rmtree(temp_stem_dir)

    segments = estimate_structural_segments(
        mono,
        sample_rate,
        bpm=bpm,
        downbeat_sec=downbeat_sec,
    )

    return DSPAnalysisReport(
        bpm=bpm,
        bpm_confidence=bpm_confidence,
        downbeat_sec=downbeat_sec,
        beat_grid_sec=beat_grid_sec,
        swing_ratio_pct=rhythm.swing_ratio_pct,
        key_camelot=key_camelot,
        key_musical=key_musical,
        sub_mono_correlation_120hz=round(sub_corr, 4),
        integrated_lufs=loudness.integrated_lufs,
        true_peak_dbtp=loudness.true_peak_dbtp,
        crest_factor_db=loudness.crest_factor_db,
        structural_segments=segments,
        stem_b2_keys=merged_stem_keys,
    )
