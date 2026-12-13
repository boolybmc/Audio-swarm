"""Deterministic offline unit tests for `packages/mcp_neural_synth`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from packages.contracts import (
    CriticVerdict,
    DSPAnalysisReport,
    SegmentMarker,
    SynthesisRequest,
)
from packages.hive_mind import load_seed_recipes
from packages.mcp_neural_synth import (
    ENGINE_SPECS,
    ConditioningPayload,
    EngineValidationError,
    NeuralSynthMCPServer,
    SynthExecutionResult,
    compile_synthesis_conditioning,
    validate_synthesis_request,
)


def _sample_analysis() -> DSPAnalysisReport:
    return DSPAnalysisReport(
        bpm=132.0,
        bpm_confidence=0.98,
        downbeat_sec=0.01,
        beat_grid_sec=[0.01, 0.4645, 0.9191],
        swing_ratio_pct=60.0,
        key_camelot="8A",
        key_musical="A minor",
        sub_mono_correlation_120hz=0.96,
        integrated_lufs=-8.5,
        true_peak_dbtp=-1.1,
        crest_factor_db=7.5,
        structural_segments=[
            SegmentMarker(label="drop", start_sec=0.0, end_sec=29.09, start_bar=0, end_bar=16)
        ],
    )


def test_all_four_engines_validate_valid_requests() -> None:
    assert set(ENGINE_SPECS) == {
        "ace_step_15_xl_sft",
        "ace_step_15_xl_base",
        "diffrhythm_plus",
        "stable_audio_sfx",
    }

    requests = [
        SynthesisRequest(
            engine="ace_step_15_xl_sft",
            mode="repaint",
            cover_strength=0.70,
            adapter_id="lokr-ukg-v1",
            repaint_window_sec=(8.0, 24.0),
            duration_sec=64.0,
            stage="full_render",
        ),
        SynthesisRequest(
            engine="ace_step_15_xl_base",
            mode="lego",
            cover_strength=0.60,
            adapter_id="lokr-speed-garage",
            duration_sec=32.0,
            stage="drop_preview_16bar",
        ),
        SynthesisRequest(
            engine="diffrhythm_plus",
            mode="vocal_to_bgm",
            cover_strength=0.55,
            duration_sec=180.0,
            stage="full_render",
        ),
        SynthesisRequest(
            engine="stable_audio_sfx",
            mode="lego",
            cover_strength=0.50,
            duration_sec=12.0,
            stage="drop_preview_16bar",
        ),
    ]

    for req in requests:
        spec = validate_synthesis_request(req)
        assert spec.engine == req.engine


def test_stable_audio_sfx_over_45s_and_invalid_engine_options_rejected() -> None:
    # Frozen Pydantic contract enforces stable_audio_sfx <= 45.0s
    with pytest.raises(ValidationError, match=r"45\.0"):
        SynthesisRequest(
            engine="stable_audio_sfx",
            mode="lego",
            cover_strength=0.50,
            duration_sec=45.5,
            stage="drop_preview_16bar",
        )

    # DiffRhythm+ does not support LoKr adapters or repaint mode
    bad_adapter = SynthesisRequest(
        engine="diffrhythm_plus",
        mode="cover",
        cover_strength=0.5,
        adapter_id="lokr-unsupported",
        duration_sec=60.0,
        stage="full_render",
    )
    with pytest.raises(EngineValidationError, match="LoKr adapter"):
        validate_synthesis_request(bad_adapter)

    bad_repaint = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="repaint",
        cover_strength=0.5,
        repaint_window_sec=None,
        duration_sec=30.0,
        stage="drop_preview_16bar",
    )
    with pytest.raises(EngineValidationError, match="repaint_window_sec"):
        validate_synthesis_request(bad_repaint)


def test_prompt_compiler_injects_retry_feedback_and_executes_mock_backend(tmp_path: Path) -> None:
    recipe = load_seed_recipes()[0]  # uk_garage
    analysis = _sample_analysis()

    prior_verdict = CriticVerdict(
        dsp_hard_pass=False,
        dsp_failures=["sub_mono_correlation_120hz (0.6200) < 0.85"],
        clap2_anchor_sim=0.70,
        clap2_text_sim=0.55,
        gemini_structure_score=None,
        composite_score=0.52,
        accepted=False,
        actionable_feedback="Tighten mono sub below 120 Hz and preserve vocal hook.",
    )

    conditioning = compile_synthesis_conditioning(
        recipe,
        analysis,
        stage="drop_preview_16bar",
        engine="ace_step_15_xl_sft",
        cover_strength=0.65,
        prior_verdict=prior_verdict,
    )

    assert conditioning.request.stage == "drop_preview_16bar"
    assert conditioning.request.cover_strength == pytest.approx(0.55, abs=1e-3)
    assert any("mono sine sub-bass" in adj for adj in conditioning.retry_adjustments)
    assert "Tighten mono sub below 120 Hz" in conditioning.text_prompt
    assert conditioning.to_dict()["key_camelot"] == "8A"

    seen: list[ConditioningPayload] = []

    class _MockSynthBackend:
        def execute(
            self,
            payload: ConditioningPayload,
            *,
            source_audio_path: Path | None,
            output_path: Path,
        ) -> SynthExecutionResult:
            _ = source_audio_path
            seen.append(payload)
            output_path.write_bytes(b"RIFF-SYNTH-MOCK")
            return SynthExecutionResult(
                output_path=output_path,
                engine=payload.request.engine,
                stage=payload.request.stage,
                duration_sec=payload.request.duration_sec,
                metadata={"mock": True},
            )

    server = NeuralSynthMCPServer(backend=_MockSynthBackend())
    assert len(server.list_engines()) == 4

    out_wav = tmp_path / "rendered_drop.wav"
    res = server.run_synthesis(conditioning, output_path=out_wav)
    assert res.output_path == out_wav
    assert out_wav.read_bytes() == b"RIFF-SYNTH-MOCK"
    assert len(seen) == 1
