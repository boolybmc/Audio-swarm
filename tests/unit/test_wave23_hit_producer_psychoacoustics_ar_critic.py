"""Wave 23 unit tests: Hit-Producer Brain, Ear-Pleasure Contour, Natural Record & A&R Critic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from packages.club_midside_master import (
    apply_psychoacoustic_ear_pleasure_contour,
    build_dj_extended_club_mix,
    humanize_club_mix_2bus,
    measure_psychoacoustic_ear_pleasure,
)
from packages.orchestrator.adversarial_critic import evaluate_adversarial_critic
from packages.orchestrator.hit_producer_brain import compose_hit_producer_blueprint
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt


def _synth_harsh_club_loop(sr: int = 48000, duration_sec: float = 8.0) -> np.ndarray:
    """Synthesize stereo audio with brittle 3.5 kHz digital glare over a thin 120 Hz bass."""
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / float(sr)
    low = 0.18 * np.sin(2.0 * np.pi * 65.0 * t) + 0.15 * np.sin(2.0 * np.pi * 150.0 * t)
    harsh_glare = 0.32 * np.sin(2.0 * np.pi * 3600.0 * t) + 0.22 * np.sin(2.0 * np.pi * 4300.0 * t)
    mono = np.clip(low + harsh_glare, -0.92, 0.92)
    return np.column_stack([mono, mono])


def test_hit_producer_blueprint_breaks_textbook_loop_and_rotates_on_retries() -> None:
    """HitProducerBlueprint emits concrete centerpiece hooks, 4-bar ear-candy & rotates styles."""
    bp0 = compose_hit_producer_blueprint(
        target_genre="uk_garage",
        resolved_bpm=134.0,
        melodic_density="bass_hook_stabs",
        attempt_index=0,
    )
    bp1 = compose_hit_producer_blueprint(
        target_genre="uk_garage",
        resolved_bpm=134.0,
        melodic_density="bass_hook_stabs",
        attempt_index=1,
    )
    assert bp0.arrangement_style == "hook_tease_club"
    assert bp1.arrangement_style == "cold_drop_anthem"
    assert "Signature Hook Centerpiece:" in bp0.to_global_fragment()
    assert "Human Ear-Candy:" in bp0.to_global_fragment()
    assert "Ear-Pleasure Tone:" in bp0.to_global_fragment()
    assert "16-bar DJ mix-in intro" not in bp0.arrangement_arc


def test_prompt_compiler_weaves_hit_producer_brain_and_anti_loop_negatives() -> None:
    """compile_taste_scaps_prompt embeds centerpiece hook, psychoacoustic tone & anti-glare CFG."""
    compiled = compile_taste_scaps_prompt(
        target_genre="tech_house",
        creative_prompt="Dark hypnotic rolling London club weapon",
        explicit_target_bpm=129.0,
    )
    assert len(compiled.scaps_prompt) <= 1800
    assert compiled.arrangement_style in ("hook_tease_club", "cold_drop_anthem", "hypnotic_roller")
    assert compiled.centerpiece_hook != ""
    assert "harsh 3khz to 5khz digital glare" in compiled.negative_prompt
    assert "generic stock loop" in compiled.negative_prompt
    assert "16-bar DJ mix-in intro" not in compiled.scaps_prompt


def test_psychoacoustic_ear_pleasure_contour_tames_harsh_glare_and_preserves_mono_sub(
    tmp_path: Path,
) -> None:
    """Fletcher-Munson contour reduces 2.4-5 kHz harsh glare while keeping <120 Hz mono-locked."""
    sr = 48000
    harsh = _synth_harsh_club_loop(sr=sr, duration_sec=6.0)
    before = measure_psychoacoustic_ear_pleasure(harsh, sr, bpm=130.0)
    _processed, tamed_db, after = apply_psychoacoustic_ear_pleasure_contour(harsh, sr)

    assert tamed_db >= 1.0
    assert after.ear_harshness_2p5_5khz < before.ear_harshness_2p5_5khz
    assert after.ear_pleasure_score >= before.ear_pleasure_score

    # Verify full 2-bus humanizer wires and reports ear_harshness_tamed_db
    in_wav = tmp_path / "harsh_in.wav"
    out_wav = tmp_path / "warm_out.wav"
    sf.write(str(in_wav), harsh, sr, subtype="PCM_24")
    res = humanize_club_mix_2bus(in_wav, out_wav, target_genre="tech_house")
    assert res.output_path.is_file()
    assert res.ear_harshness_tamed_db > 0.0
    assert res.ear_pleasure_score_after > 0.0


def test_dj_natural_record_mode_never_splices_robotic_16bar_bookends(tmp_path: Path) -> None:
    """natural_record keeps native duration & computes 5 beat-locked Serato/Rekordbox hotcues."""
    sr = 48000
    dur_sec = 24.0
    t = np.arange(int(sr * dur_sec), dtype=np.float64) / float(sr)
    sig = 0.35 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([sig, sig])
    in_wav = tmp_path / "natural_in.wav"
    out_wav = tmp_path / "natural_out.wav"
    sf.write(str(in_wav), stereo, sr, subtype="PCM_24")

    res = build_dj_extended_club_mix(
        in_wav,
        out_wav,
        bpm=130.0,
        arrangement_mode="natural_record",
    )
    assert res.output_path.is_file()
    assert res.intro_bars == 0
    assert res.outro_bars == 0
    assert abs(res.total_duration_sec - dur_sec) <= 1.5
    assert len(res.hotcues) == 5


def test_veteran_ar_critic_prompt_removes_sycophantic_anchoring_and_enforces_harshness_guard(
    tmp_path: Path,
) -> None:
    """Gemini Critic uses 5.5-baseline anti-inflation prompt and backstops harshness red flag."""
    sr = 48000
    harsh = _synth_harsh_club_loop(sr=sr, duration_sec=6.0)
    wav = tmp_path / "candidate_harsh.wav"
    sf.write(str(wav), harsh, sr, subtype="PCM_24")

    captured_prompts: list[str] = []

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            inp = kwargs.get("input") or []
            for part in inp:
                if isinstance(part, dict) and part.get("type") == "text":
                    captured_prompts.append(str(part.get("text") or ""))

            class _Resp:
                output_text = (
                    '{"muse_critique_reasoning": {"groove_notes": "flat", '
                    '"originality_notes": "generic loop", "artifact_notes": "harsh 3.5k", '
                    '"arrangement_notes": "repetitive", "dj_playability_notes": "skip"}, '
                    '"groove_pocket": 6.4, "transformation_originality": 5.8, '
                    '"mix_artifact_audit": 6.0, "arrangement_energy_arc": 6.2, '
                    '"weak_section_start_sec": null, "weak_section_end_sec": null, '
                    '"dj_playability": 6.0, "hard_red_flags": ["generic_loop_no_hook"], '
                    '"harsh_verdict": "Generic loop, would not drop at 1 AM.", '
                    '"mutations": {"pre_clean_vocals": false, "remix_strength": 0.72, '
                    '"retake_at_sec": null, "retake_end_sec": null, '
                    '"chain_mrt3_role": null, "prompt_addendum": "Add unforgettable hook"}}'
                )

            return _Resp()

    class _FakeClient:
        interactions = _FakeInteractions()

    crit = evaluate_adversarial_critic(
        wav,
        target_genre="tech_house",
        is_private_unreleased=False,
        gemini_client=_FakeClient(),
        clap2_scorer=lambda _a, _b, _c: (0.82, 0.30),
    )
    assert captured_prompts, "Expected Gemini critic prompt to be captured"
    p = captured_prompts[0]
    assert "Assume every candidate starts at 5.5/10" in p
    assert "generic_loop_no_hook" in p
    assert "fatiguing_digital_harshness" in p
    assert "Automated Groove Diagnostic: ON TARGET" not in p
    assert crit.passed is False
    assert "generic_loop_no_hook" in crit.hard_red_flags
    assert "fatiguing_digital_harshness" in crit.hard_red_flags
    assert "ear_pleasure" in crit.diagnostics
