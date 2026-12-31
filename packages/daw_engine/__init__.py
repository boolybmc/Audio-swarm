"""BOOLY AUDIO v3 Headless REAPER WildFX DAG Engine + Hybrid Drum/Sub Resynthesis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from packages.daw_engine.dag_schema import (
    FXFormat,
    FXSetting,
    MixerProject,
    SidechainRoute,
    TrackChain,
    TrackRole,
)
from packages.daw_engine.reaper_runner import (
    RenderBackend,
    RenderResult,
    find_reaper_binary,
    render_project,
    render_project_fallback,
    render_project_reaper,
)
from packages.daw_engine.resynth import (
    DEFAULT_SAMPLE_RATE,
    DrumResynthResult,
    SubResynthResult,
    load_stereo_resampled,
    resynthesize_drum_transients,
    resynthesize_phase_locked_sub,
    synth_ukg_clap_oneshot,
    synth_ukg_hat_closed_oneshot,
    synth_ukg_kick_oneshot,
    synth_ukg_snare_oneshot,
)
from packages.daw_engine.rpp_compiler import compile_mixer_project_to_rpp, write_rpp

if TYPE_CHECKING:
    from packages.daw_engine.pipeline import (
        V3DawResynthResult,
        build_club_mixer_project,
        run_v3_daw_resynth,
    )

_PIPELINE_EXPORTS = frozenset(
    {"V3DawResynthResult", "build_club_mixer_project", "run_v3_daw_resynth"}
)


def __getattr__(name: str) -> Any:
    if name in _PIPELINE_EXPORTS:
        from packages.daw_engine import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "DrumResynthResult",
    "FXFormat",
    "FXSetting",
    "MixerProject",
    "RenderBackend",
    "RenderResult",
    "SidechainRoute",
    "SubResynthResult",
    "TrackChain",
    "TrackRole",
    "V3DawResynthResult",
    "build_club_mixer_project",
    "compile_mixer_project_to_rpp",
    "find_reaper_binary",
    "load_stereo_resampled",
    "render_project",
    "render_project_fallback",
    "render_project_reaper",
    "resynthesize_drum_transients",
    "resynthesize_phase_locked_sub",
    "run_v3_daw_resynth",
    "synth_ukg_clap_oneshot",
    "synth_ukg_hat_closed_oneshot",
    "synth_ukg_kick_oneshot",
    "synth_ukg_snare_oneshot",
    "write_rpp",
]
