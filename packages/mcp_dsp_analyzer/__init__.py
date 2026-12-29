"""Deterministic CPU DSP physics analyzer and injectable GPU worker adapter."""

from packages.mcp_dsp_analyzer.analyzer import analyze_track
from packages.mcp_dsp_analyzer.beatgrid_cues import (
    HOTCUE_COLORS,
    BeatgridHotcueAnalysis,
    DJHotCue,
    build_structural_hotcues,
    extract_beatgrid_and_hotcues,
)
from packages.mcp_dsp_analyzer.dsp_metrics import (
    LoudnessMetrics,
    RhythmMetrics,
    compute_loudness_metrics,
    compute_sub_mono_correlation,
    estimate_key_camelot,
    estimate_rhythm_and_grid,
    estimate_structural_segments,
    load_stereo_audio,
    to_mono,
)
from packages.mcp_dsp_analyzer.gpu_adapter import (
    BeatThisResult,
    CPUFallbackGPUAdapter,
    GPUAnalyzerAdapter,
    PitchTrackResult,
    StemSeparationResult,
)
from packages.mcp_dsp_analyzer.integrity import (
    AudioIntegrityReport,
    audit_audio_integrity,
)

__all__ = [
    "HOTCUE_COLORS",
    "AudioIntegrityReport",
    "BeatThisResult",
    "BeatgridHotcueAnalysis",
    "CPUFallbackGPUAdapter",
    "DJHotCue",
    "GPUAnalyzerAdapter",
    "LoudnessMetrics",
    "PitchTrackResult",
    "RhythmMetrics",
    "StemSeparationResult",
    "analyze_track",
    "audit_audio_integrity",
    "build_structural_hotcues",
    "compute_loudness_metrics",
    "compute_sub_mono_correlation",
    "estimate_key_camelot",
    "estimate_rhythm_and_grid",
    "estimate_structural_segments",
    "extract_beatgrid_and_hotcues",
    "load_stereo_audio",
    "to_mono",
]
