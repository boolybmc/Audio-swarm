"""Injectable synthesis backend protocol and typed MCP tool server."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from packages.contracts import (
    CriticVerdict,
    DSPAnalysisReport,
    GenreRecipe,
    SynthesisEngine,
    SynthesisMode,
    SynthesisStage,
)
from packages.mcp_neural_synth.engines import ENGINE_SPECS, validate_synthesis_request
from packages.mcp_neural_synth.prompt_builder import (
    ConditioningPayload,
    compile_synthesis_conditioning,
)


@dataclass(frozen=True)
class SynthExecutionResult:
    """Result returned by a cloud GPU or mocked synthesis execution backend."""

    output_path: Path
    engine: SynthesisEngine
    stage: SynthesisStage
    duration_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SynthExecutionBackend(Protocol):
    """Protocol implemented by cloud GPU workers or deterministic offline mocks."""

    def execute(
        self,
        conditioning: ConditioningPayload,
        *,
        source_audio_path: Path | None,
        output_path: Path,
    ) -> SynthExecutionResult:
        """Render audio to `output_path` for the compiled `ConditioningPayload`."""
        ...


class NeuralSynthMCPServer:
    """MCP server exposing engine discovery, conditioning compilation, and neural synthesis."""

    def __init__(self, backend: SynthExecutionBackend) -> None:
        self._backend = backend

    @staticmethod
    def tool_definitions() -> list[dict[str, str]]:
        return [
            {
                "name": "synth_list_engines",
                "description": (
                    "List registered neural synthesis engines (ACE-Step 1.5, DiffRhythm+, "
                    "Stable Audio SFX) and their guardrails."
                ),
            },
            {
                "name": "synth_compile_conditioning",
                "description": (
                    "Compile a GenreRecipe, DSPAnalysisReport, and optional CriticVerdict into "
                    "a validated SynthesisRequest and conditioning payload."
                ),
            },
            {
                "name": "synth_run_generation",
                "description": (
                    "Validate a ConditioningPayload and dispatch synthesis through the configured "
                    "cloud GPU backend."
                ),
            },
        ]

    @staticmethod
    def list_engines() -> list[dict[str, Any]]:
        """Return metadata for all supported synthesis engines."""
        return [asdict(spec) for spec in ENGINE_SPECS.values()]

    @staticmethod
    def compile_conditioning(
        recipe: GenreRecipe,
        analysis: DSPAnalysisReport,
        *,
        stage: SynthesisStage = "drop_preview_16bar",
        engine: SynthesisEngine = "ace_step_15_xl_sft",
        mode: SynthesisMode = "cover",
        cover_strength: float = 0.65,
        adapter_id: str | None = None,
        repaint_window_sec: tuple[float, float] | None = None,
        duration_sec: float | None = None,
        prior_verdict: CriticVerdict | None = None,
    ) -> ConditioningPayload:
        """Compile and validate a synthesis conditioning payload."""
        return compile_synthesis_conditioning(
            recipe,
            analysis,
            stage=stage,
            engine=engine,
            mode=mode,
            cover_strength=cover_strength,
            adapter_id=adapter_id,
            repaint_window_sec=repaint_window_sec,
            duration_sec=duration_sec,
            prior_verdict=prior_verdict,
        )

    def run_synthesis(
        self,
        conditioning: ConditioningPayload,
        *,
        output_path: Path,
        source_audio_path: Path | None = None,
    ) -> SynthExecutionResult:
        """Validate request constraints and execute synthesis via the injected backend."""
        validate_synthesis_request(conditioning.request)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return self._backend.execute(
            conditioning,
            source_audio_path=source_audio_path,
            output_path=output_path,
        )
