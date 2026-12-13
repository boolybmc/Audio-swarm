"""Multi-engine neural audio synthesis specifications and request validation."""

from __future__ import annotations

from dataclasses import dataclass

from packages.contracts import SynthesisEngine, SynthesisMode, SynthesisRequest

STABLE_AUDIO_SFX_MAX_DURATION_SEC = 45.0


class EngineValidationError(ValueError):
    """Raised when a `SynthesisRequest` violates target engine capabilities or caps."""


@dataclass(frozen=True)
class EngineSpec:
    """Capability and guardrail specification for a neural audio synthesis engine."""

    engine: SynthesisEngine
    display_name: str
    license: str
    supported_modes: tuple[SynthesisMode, ...]
    supports_lokr_adapter: bool
    supports_repaint_window: bool
    max_duration_sec: float
    recommended_gpu: str


ENGINE_SPECS: dict[SynthesisEngine, EngineSpec] = {
    "ace_step_15_xl_sft": EngineSpec(
        engine="ace_step_15_xl_sft",
        display_name="ACE-Step 1.5 XL SFT",
        license="MIT",
        supported_modes=("cover", "repaint", "lego", "vocal_to_bgm"),
        supports_lokr_adapter=True,
        supports_repaint_window=True,
        max_duration_sec=360.0,
        recommended_gpu="L4",
    ),
    "ace_step_15_xl_base": EngineSpec(
        engine="ace_step_15_xl_base",
        display_name="ACE-Step 1.5 XL Base",
        license="MIT",
        supported_modes=("cover", "repaint", "lego", "vocal_to_bgm"),
        supports_lokr_adapter=True,
        supports_repaint_window=True,
        max_duration_sec=360.0,
        recommended_gpu="L4",
    ),
    "diffrhythm_plus": EngineSpec(
        engine="diffrhythm_plus",
        display_name="DiffRhythm+",
        license="Apache-2.0",
        supported_modes=("cover", "vocal_to_bgm"),
        supports_lokr_adapter=False,
        supports_repaint_window=False,
        max_duration_sec=285.0,
        recommended_gpu="L4",
    ),
    "stable_audio_sfx": EngineSpec(
        engine="stable_audio_sfx",
        display_name="Stable Audio SFX",
        license="Community",
        supported_modes=("lego", "cover"),
        supports_lokr_adapter=False,
        supports_repaint_window=False,
        max_duration_sec=STABLE_AUDIO_SFX_MAX_DURATION_SEC,
        recommended_gpu="L4",
    ),
}


def get_engine_spec(engine: SynthesisEngine) -> EngineSpec:
    """Return the immutable `EngineSpec` for a registered synthesis engine."""
    return ENGINE_SPECS[engine]


def validate_synthesis_request(request: SynthesisRequest) -> EngineSpec:
    """Validate a `SynthesisRequest` against engine-specific modes, windows, and duration caps."""
    spec = get_engine_spec(request.engine)

    if request.mode not in spec.supported_modes:
        raise EngineValidationError(
            f"Engine '{request.engine}' does not support mode '{request.mode}'; "
            f"supported modes: {spec.supported_modes}"
        )

    if request.duration_sec > spec.max_duration_sec:
        raise EngineValidationError(
            f"Engine '{request.engine}' duration_sec {request.duration_sec:.2f}s exceeds "
            f"maximum {spec.max_duration_sec:.2f}s"
        )

    if request.adapter_id is not None and not spec.supports_lokr_adapter:
        raise EngineValidationError(
            f"Engine '{request.engine}' does not support LoKr adapter '{request.adapter_id}'"
        )

    if request.repaint_window_sec is not None:
        if not spec.supports_repaint_window:
            raise EngineValidationError(
                f"Engine '{request.engine}' does not support repaint_window_sec"
            )
        _, window_end = request.repaint_window_sec
        if window_end > request.duration_sec:
            raise EngineValidationError(
                f"repaint_window_sec end ({window_end:.2f}s) exceeds "
                f"duration_sec ({request.duration_sec:.2f}s)"
            )
    elif request.mode == "repaint":
        raise EngineValidationError(
            "mode='repaint' requires an explicit repaint_window_sec=(start_sec, end_sec)"
        )

    return spec
