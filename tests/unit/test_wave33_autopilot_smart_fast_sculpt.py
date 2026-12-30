"""Wave 33 offline unit tests: Autopilot Smart Fast-Sculpt (v1 -> v2) automatic wire-up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from packages.orchestrator.adversarial_critic import (
    AdversarialCritique,
    CriticMutations,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)


def test_autopilot_automatically_fast_sculpts_high_groove_polite_bass_take(
    tmp_path: Path,
) -> None:
    seen_params: list[dict[str, Any]] = []
    dummy_wav = tmp_path / "take.wav"
    dummy_wav.write_bytes(b"RIFF0000WAVEfmt ")

    def _fake_exec(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_params.append(dict(params))
        att = int(params["attempt"])
        return AttemptRunOutcome(
            job_id=f"job-attempt-{att}",
            audio_path=dummy_wav,
            aiff_path=dummy_wav,
            mp3_path=dummy_wav,
            drive_aiff_file_id=f"drive-aiff-{att}",
            drive_mp3_file_id=f"drive-mp3-{att}",
            engine_used="ace_step_15_xl_sft",
            model_mode="ace_step_15_xl_sft_gpu",
            is_fallback=False,
            estimated_cost_usd=0.04
            if params.get("sculpt_action") == "stem_rebalance_only"
            else 0.08,
        )

    def _fake_critic(outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        att = int(params["attempt"])
        if att == 1:
            return AdversarialCritique(
                overall_score=8.35,
                passed=False,
                pass_threshold=8.5,
                groove_pocket=9.0,
                transformation_originality=8.5,
                mix_artifact_audit=7.8,
                arrangement_energy_arc=8.4,
                dj_playability=8.3,
                hard_red_flags=(),
                harsh_verdict="Killer 2-step groove & vocal hook, bass slightly polite.",
                mutations=CriticMutations(remix_strength=0.68),
                diagnostics={
                    "groove_diagnostic": {"is_on_target": True, "groove_match_score": 9.1},
                    "ear_pleasure": {"small_speaker_bass_translation": 0.36},
                },
            )
        return AdversarialCritique(
            overall_score=9.25,
            passed=True,
            pass_threshold=8.5,
            groove_pocket=9.3,
            transformation_originality=9.0,
            mix_artifact_audit=9.2,
            arrangement_energy_arc=9.1,
            dj_playability=9.5,
            hard_red_flags=(),
            harsh_verdict="Sculpted v2 slams on club rigs and small speakers alike.",
            mutations=CriticMutations(remix_strength=0.68),
            diagnostics={
                "groove_diagnostic": {"is_on_target": True, "groove_match_score": 9.3},
                "ear_pleasure": {"small_speaker_bass_translation": 0.68},
            },
        )

    cfg = AutopilotSessionConfig(
        filenames=("",),
        target_genre="uk_garage",
        engine="ace_step_15_xl_sft",
        target_tracks=1,
        max_attempts=3,
        pass_score_threshold=8.5,
        session_budget_cap_usd=0.60,
        rights_attestation_confirmed=True,
        digest_path=tmp_path / "autopilot_digest.json",
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        taste_memory_path=tmp_path / "taste_memory.json",
    )

    result = run_autopilot_session(
        cfg,
        attempt_executor=_fake_exec,
        critic_evaluator=_fake_critic,
        env={},
    )
    digest = result.digest

    assert digest["status"] == "completed"
    assert len(seen_params) == 2
    # Attempt 1 ran normal generation; Attempt 2 automatically ran fast stem_rebalance_only sculpt!
    assert seen_params[0].get("sculpt_action", "") == ""
    assert seen_params[1]["sculpt_action"] == "stem_rebalance_only"
    assert seen_params[1]["main_drive_file_id"] == "drive-aiff-1"
    assert seen_params[1]["parent_job_id"] == "job-attempt-1"
    assert seen_params[1]["extra_bass_punch"] is True
    assert seen_params[1]["stem_gains_db"]["bass"] >= 3.0
    assert digest["tracks"][0]["status"] == "shortlisted"
    assert (
        digest["tracks"][0]["attempts"][0]["smart_fast_sculpt_next"]["preset"] == "club_sub_punch"
    )
