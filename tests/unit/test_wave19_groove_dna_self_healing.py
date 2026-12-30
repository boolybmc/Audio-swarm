"""Wave 19 deterministic offline unit tests:
- Club Groove Reference DNA blueprints (`config/groove_reference_dna.yaml`) covering House,
  Tech House, UK Garage, Speed Garage, and Bass House with Booly Signature Twists.
- Deterministic DSP groove physics (`measure_club_groove_physics`) & reference profiling.
- Self-diagnosing gap detection (`straight_robotic_groove`, `melodic_pad_overload`,
  `flat_sub_drone_no_kick_pocket`, `too_clone_like_low_uniqueness`) with actionable auto-fixes.
- Closed-loop Critic (`adversarial_critic.py`) & Autopilot (`autopilot_producer.py`) wiring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.orchestrator.adversarial_critic import (
    AdversarialCritique,
    CriticMutations,
    evaluate_adversarial_critic,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.orchestrator.groove_analyzer import (
    diagnose_club_groove,
    extract_reference_groove_profile,
    get_groove_blueprint,
    load_groove_blueprints,
    measure_club_groove_physics,
)


def _write_wav(path: Path, stereo: np.ndarray, sr: int = 48000) -> Path:
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def _make_swung_ukg_club_track(sr: int = 48000, duration_sec: float = 12.0) -> np.ndarray:
    bpm = 134.0
    n = int(sr * duration_sec)
    sig = np.zeros(n, dtype=np.float64)
    step = round(((60.0 / bpm) / 4.0) * sr)
    rng = np.random.default_rng(7)
    for idx in range(0, n // step):
        pos = idx * step
        slot = idx % 16
        # 2-step UKG kick on slots 0/10, snare on 4/12, ghost rim/hats on offbeats
        if slot in (0, 10):
            hl = min(int(0.11 * sr), n - pos)
            ht = np.arange(hl, dtype=np.float64) / float(sr)
            sig[pos : pos + hl] += (
                0.65
                * np.sin(2.0 * np.pi * (50.0 + 70.0 * np.exp(-ht * 35.0)) * ht)
                * np.exp(-ht * 22.0)
            )
        if slot in (4, 12):
            hl = min(int(0.06 * sr), n - pos)
            ht = np.arange(hl, dtype=np.float64) / float(sr)
            sig[pos : pos + hl] += 0.45 * rng.standard_normal(hl) * np.exp(-ht * 45.0)
        if slot in (2, 3, 6, 7, 11, 14, 15):
            hl = min(int(0.03 * sr), n - pos)
            ht = np.arange(hl, dtype=np.float64) / float(sr)
            sig[pos : pos + hl] += 0.35 * rng.standard_normal(hl) * np.exp(-ht * 80.0)
        # Modulated UKG wobble bass stabs (not a static drone!)
        if slot in (2, 6, 8, 14):
            bl = min(int(0.14 * sr), n - pos)
            bt = np.arange(bl, dtype=np.float64) / float(sr)
            freq = 120.0 + 180.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * bt))
            sig[pos : pos + bl] += 0.38 * np.sin(2.0 * np.pi * freq * bt) * np.exp(-bt * 8.0)
    return np.column_stack([sig, sig])


def _make_static_melodic_drone(sr: int = 48000, duration_sec: float = 12.0) -> np.ndarray:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Continuous flat sub drone + continuous sustained chord pad (zero swing, zero kick pocket!)
    sig = (
        0.35 * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 554.37 * t)
        + 0.22 * np.sin(2.0 * np.pi * 659.25 * t)
        + 0.18 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    return np.column_stack([sig, sig])


def test_groove_blueprints_cover_all_five_club_genres() -> None:
    blueprints = load_groove_blueprints()
    for g in ("uk_garage", "tech_house", "house", "speed_garage", "bassline"):
        assert g in blueprints
        bp = get_groove_blueprint(g)
        assert bp.booly_signature_twist
        assert len(bp.core_groove_techniques) >= 3
    # Alias resolution maps bass_house -> bassline and deep_house -> house
    assert get_groove_blueprint("bass_house").genre == "bassline"
    assert get_groove_blueprint("deep_house").genre == "house"


def test_diagnose_club_groove_distinguishes_authentic_groove_from_melodic_drone(
    tmp_path: Path,
) -> None:
    ukg_wav = _write_wav(tmp_path / "ukg_club.wav", _make_swung_ukg_club_track())
    drone_wav = _write_wav(tmp_path / "static_drone.wav", _make_static_melodic_drone())

    good_phys = measure_club_groove_physics(ukg_wav, bpm=134.0)
    bad_phys = measure_club_groove_physics(drone_wav, bpm=134.0)
    assert good_phys.offbeat_syncopation_ratio > bad_phys.offbeat_syncopation_ratio
    assert good_phys.low_band_pulse_depth > bad_phys.low_band_pulse_depth
    assert bad_phys.harmonic_clutter_ratio > good_phys.harmonic_clutter_ratio

    good_diag = diagnose_club_groove(
        ukg_wav,
        target_genre="uk_garage",
        melodic_density="percussive_raw",
        vocal_mode="build_hook_only",
    )
    bad_diag = diagnose_club_groove(
        drone_wav,
        target_genre="uk_garage",
        melodic_density="percussive_raw",
        vocal_mode="short_vocal_hook",
    )
    assert good_diag.groove_match_score > bad_diag.groove_match_score
    assert bad_diag.is_on_target is False
    bad_symptoms = {g.symptom for g in bad_diag.diagnosed_gaps}
    assert "melodic_pad_overload" in bad_symptoms
    assert "flat_sub_drone_no_kick_pocket" in bad_symptoms
    assert bad_diag.recommended_auto_fix.force_melodic_density == "percussive_raw"
    assert bad_diag.recommended_auto_fix.prompt_addendum

    # Reference groove profile extracts cleanly from real reference files
    ref_prof = extract_reference_groove_profile([ukg_wav], target_genre="uk_garage", bpm_hint=134.0)
    assert ref_prof is not None
    assert ref_prof.reference_count == 1

    # Anti-clone uniqueness guard catches clap2_anchor_sim > 0.93
    clone_diag = diagnose_club_groove(ukg_wav, target_genre="uk_garage", clap2_anchor_sim=0.96)
    assert any(g.symptom == "too_clone_like_low_uniqueness" for g in clone_diag.diagnosed_gaps)
    assert clone_diag.recommended_auto_fix.remix_strength_delta >= 0.12
    assert clone_diag.recommended_auto_fix.lora_scale_delta < 0.0


def test_critic_and_autopilot_apply_groove_self_healing_auto_fix(tmp_path: Path) -> None:
    drone_wav = _write_wav(tmp_path / "static_drone.wav", _make_static_melodic_drone())
    critique = evaluate_adversarial_critic(
        drone_wav,
        target_genre="tech_house",
        is_private_unreleased=True,
        melodic_density="percussive_raw",
    )
    assert "groove_diagnostic" in critique.diagnostics
    gd = critique.diagnostics["groove_diagnostic"]
    assert gd["is_on_target"] is False
    assert gd["why_not_on_target_summary"].startswith("OFF TARGET")

    seen_params: list[dict[str, Any]] = []

    def _fake_executor(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_params.append(dict(params))
        return AttemptRunOutcome(
            job_id=f"job-{params['attempt']}",
            audio_path=drone_wav,
            aiff_path=drone_wav,
            mp3_path=drone_wav,
            engine_used="ace_step_15_xl_sft",
            model_mode="ace_step_15_xl_sft_gpu",
            is_fallback=False,
            estimated_cost_usd=0.05,
        )

    def _fake_critic(_outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        if params["attempt"] == 1:
            return AdversarialCritique(
                groove_pocket=6.5,
                transformation_originality=6.8,
                mix_artifact_audit=8.5,
                arrangement_energy_arc=7.0,
                weak_section_start_sec=None,
                dj_playability=7.2,
                overall_score=7.0,
                pass_threshold=8.5,
                passed=False,
                hard_red_flags=(),
                harsh_verdict="KILL: too melodic/pad-heavy for raw Tech House",
                mutations=CriticMutations(
                    pre_clean_vocals=False,
                    remix_strength=0.68,
                    retake_at_sec=None,
                    chain_mrt3_role=None,
                    prompt_addendum="",
                ),
                diagnostics={"groove_diagnostic": gd},
            )
        return AdversarialCritique(
            groove_pocket=9.3,
            transformation_originality=9.0,
            mix_artifact_audit=9.2,
            arrangement_energy_arc=9.0,
            weak_section_start_sec=None,
            dj_playability=9.2,
            overall_score=9.15,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="PASS: raw percussive Tech House locked",
            mutations=CriticMutations(
                pre_clean_vocals=False,
                remix_strength=0.74,
                retake_at_sec=None,
                chain_mrt3_role=None,
                prompt_addendum="",
            ),
            diagnostics={"groove_diagnostic": {"is_on_target": True, "groove_match_score": 9.2}},
        )

    cfg = AutopilotSessionConfig(
        filenames=("",),
        target_genre="tech_house",
        engine="ace_step_15_xl_sft",
        target_tracks=1,
        max_attempts=2,
        rights_attestation_confirmed=True,
        is_private_unreleased=True,
        lora_adapter_name="booly_club_v2",
        lora_scale=0.70,
        vocal_mode="short_vocal_hook",
        melodic_density="melodic_soul",
        digest_path=tmp_path / "digest.json",
        taste_memory_path=tmp_path / "taste.json",
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest.json",
        run_history_path=tmp_path / "history.json",
    )
    res = run_autopilot_session(
        cfg,
        attempt_executor=_fake_executor,
        critic_evaluator=_fake_critic,
    )
    assert res.status == "completed"
    assert len(seen_params) == 2
    # Attempt 2 automatically self-healed to percussive_raw + build_hook_only + appended fix prompt!
    assert seen_params[1]["melodic_density"] == "percussive_raw"
    assert seen_params[1]["vocal_mode"] == "build_hook_only"
    assert "raw percussive" in seen_params[1]["creative_prompt"].lower()
