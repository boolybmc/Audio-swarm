"""Prompt and conditioning compiler mapping recipes, DSP analysis, and critic feedback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from packages.contracts import (
    CriticVerdict,
    DSPAnalysisReport,
    GenreRecipe,
    SynthesisEngine,
    SynthesisMode,
    SynthesisRequest,
    SynthesisStage,
)
from packages.mcp_neural_synth.engines import get_engine_spec, validate_synthesis_request


@dataclass(frozen=True)
class ConditioningPayload:
    """Validated `SynthesisRequest` paired with structured engine conditioning parameters."""

    request: SynthesisRequest
    text_prompt: str
    negative_prompt: str
    bpm: float
    key_camelot: str
    key_musical: str
    swing_ratio_pct: float
    drum_pattern_notes: str
    bass_synth_patch: dict[str, Any] = field(default_factory=dict)
    retry_adjustments: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize conditioning payload into a JSON-compatible dictionary."""
        return {
            "request": self.request.model_dump(mode="json"),
            "text_prompt": self.text_prompt,
            "negative_prompt": self.negative_prompt,
            "bpm": self.bpm,
            "key_camelot": self.key_camelot,
            "key_musical": self.key_musical,
            "swing_ratio_pct": self.swing_ratio_pct,
            "drum_pattern_notes": self.drum_pattern_notes,
            "bass_synth_patch": dict(self.bass_synth_patch),
            "retry_adjustments": list(self.retry_adjustments),
        }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _default_duration_for_stage(
    stage: SynthesisStage,
    bpm: float,
    recipe: GenreRecipe,
    max_duration_sec: float,
) -> float:
    bar_sec = 4.0 * (60.0 / bpm)
    if stage == "drop_preview_16bar":
        raw_sec = 16.0 * bar_sec
    else:
        total_bars = sum(recipe.arrangement_bars.values()) or 64
        raw_sec = float(total_bars) * bar_sec
    return round(min(raw_sec, max_duration_sec), 2)


def compile_synthesis_conditioning(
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
    """Compile a `GenreRecipe`, `DSPAnalysisReport`, and optional critic feedback into a request."""
    spec = get_engine_spec(engine)

    target_bpm = round(_clamp(analysis.bpm, recipe.bpm_range[0], recipe.bpm_range[1]), 2)
    target_swing = round(
        _clamp(analysis.swing_ratio_pct, recipe.swing_pct_range[0], recipe.swing_pct_range[1]),
        2,
    )

    resolved_duration = (
        round(duration_sec, 2)
        if duration_sec is not None
        else _default_duration_for_stage(stage, target_bpm, recipe, spec.max_duration_sec)
    )

    adjusted_strength = cover_strength
    retry_adjustments: list[str] = []
    negative_terms = [
        "muddy sub-bass",
        "phase-cancelled low end",
        "clipping distortion",
        "off-grid tempo drift",
    ]

    if prior_verdict is not None and not prior_verdict.accepted:
        feedback = prior_verdict.actionable_feedback.strip()
        if feedback:
            retry_adjustments.append(f"Critic feedback: {feedback}")
        for failure in prior_verdict.dsp_failures:
            retry_adjustments.append(f"Fix DSP failure: {failure}")
            if "sub_mono" in failure:
                retry_adjustments.append("Enforce pure mono sine sub-bass below 120 Hz")
            if "crest_factor" in failure or "true_peak" in failure:
                retry_adjustments.append("Preserve punchy transient headroom and drum dynamics")
            if "bpm" in failure:
                retry_adjustments.append(f"Lock strictly to {target_bpm:.2f} BPM quantization")

        if prior_verdict.clap2_anchor_sim < 0.78:
            adjusted_strength = _clamp(adjusted_strength - 0.10, 0.15, 0.95)
            retry_adjustments.append(
                f"Lowered cover_strength to {adjusted_strength:.2f} to preserve anchor identity"
            )
        elif prior_verdict.clap2_text_sim < 0.42:
            adjusted_strength = _clamp(adjusted_strength + 0.10, 0.15, 0.95)
            retry_adjustments.append(
                f"Raised cover_strength to {adjusted_strength:.2f} for stronger genre adherence"
            )

    request = SynthesisRequest(
        engine=engine,
        mode=mode,
        cover_strength=round(_clamp(adjusted_strength, 0.15, 0.95), 3),
        adapter_id=adapter_id,
        repaint_window_sec=repaint_window_sec,
        duration_sec=resolved_duration,
        stage=stage,
    )
    validate_synthesis_request(request)

    bass_arch = str(recipe.bass_synth_patch.get("architecture", "club_sub_bass"))
    stage_label = "16-bar club drop preview" if stage == "drop_preview_16bar" else "full club mix"
    prompt_parts = [
        f"Genre: {recipe.genre.replace('_', ' ')} ({stage_label}).",
        f"Tempo: {target_bpm:.2f} BPM, Swing: {target_swing:.1f}%, "
        f"Key: {analysis.key_musical} ({analysis.key_camelot}).",
        f"Drums: {recipe.drum_pattern_notes}",
        f"Bass design: {bass_arch} (mono sub below 120 Hz).",
        f"Target loudness: {recipe.target_lufs:.1f} LUFS.",
    ]
    if retry_adjustments:
        prompt_parts.append("Retry directives: " + "; ".join(retry_adjustments))

    return ConditioningPayload(
        request=request,
        text_prompt=" ".join(prompt_parts),
        negative_prompt=", ".join(negative_terms),
        bpm=target_bpm,
        key_camelot=analysis.key_camelot,
        key_musical=analysis.key_musical,
        swing_ratio_pct=target_swing,
        drum_pattern_notes=recipe.drum_pattern_notes,
        bass_synth_patch=dict(recipe.bass_synth_patch),
        retry_adjustments=retry_adjustments,
    )
