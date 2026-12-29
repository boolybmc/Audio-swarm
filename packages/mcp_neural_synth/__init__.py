"""Multi-engine neural audio synthesis specifications, prompt compiler, and MCP server."""

from packages.mcp_neural_synth.engines import (
    ENGINE_SPECS,
    STABLE_AUDIO_SFX_MAX_DURATION_SEC,
    EngineSpec,
    EngineValidationError,
    get_engine_spec,
    validate_synthesis_request,
)
from packages.mcp_neural_synth.lyria_backend import (
    LYRIA_ESTIMATED_COST_USD,
    LYRIA_MODEL_IDS,
    LyriaBillingRequiredError,
    LyriaSynthesisResult,
    synthesize_with_lyria,
)
from packages.mcp_neural_synth.prompt_builder import (
    ConditioningPayload,
    compile_synthesis_conditioning,
)
from packages.mcp_neural_synth.server import (
    NeuralSynthMCPServer,
    SynthExecutionBackend,
    SynthExecutionResult,
)

__all__ = [
    "ENGINE_SPECS",
    "LYRIA_ESTIMATED_COST_USD",
    "LYRIA_MODEL_IDS",
    "STABLE_AUDIO_SFX_MAX_DURATION_SEC",
    "ConditioningPayload",
    "EngineSpec",
    "EngineValidationError",
    "LyriaBillingRequiredError",
    "LyriaSynthesisResult",
    "NeuralSynthMCPServer",
    "SynthExecutionBackend",
    "SynthExecutionResult",
    "compile_synthesis_conditioning",
    "get_engine_spec",
    "synthesize_with_lyria",
    "validate_synthesis_request",
]
