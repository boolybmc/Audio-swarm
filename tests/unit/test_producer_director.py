"""Deterministic offline unit tests for the Autonomous Executive Producer Director."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from packages.orchestrator.adversarial_critic import (
    AdversarialCritique,
    CriticMutations,
)
from packages.orchestrator.autopilot_producer import AttemptRunOutcome
from packages.orchestrator.producer_director import (
    DirectorRunConfig,
    SystemIntelligenceSnapshot,
    load_artist_dna_catalog,
    plan_director_brief,
    run_director_session,
    select_best_human_engine,
)
from packages.orchestrator.taste_learner import (
    GenreLearnedPriors,
    LearnedProducerProfile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_dummy_wav(path: Path) -> Path:
    sr = 48000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * 65.0 * t)
    stereo = np.stack([sig, sig], axis=-1).astype(np.float32)
    sf.write(path, stereo, sr, subtype="PCM_16")
    return path


def test_artist_dna_catalog_covers_all_four_genres_and_originality_twists() -> None:
    catalog = load_artist_dna_catalog()
    assert len(catalog.artists) >= 24
    assert len(catalog.originality_twists) >= 8
    assert "metallic hi-hat sheen" in catalog.global_negative_prompt.lower()

    for genre in ("uk_garage", "speed_garage", "bassline", "tech_house"):
        matches = catalog.for_genre(genre)
        assert len(matches) >= 3, f"Expected >= 3 artist DNA profiles for {genre}"

    assert catalog.by_id("sammy_virji") is not None
    assert catalog.by_id("Chris Lake") is not None
    assert catalog.by_id("silva_bumpa") is not None
    assert catalog.by_id("overmono") is not None


def test_plan_director_brief_zero_artist_name_leak_and_human_finishing_defaults() -> None:
    catalog = load_artist_dna_catalog()
    snap = SystemIntelligenceSnapshot(
        cached_models={
            "ace_step_xl_sft": True,
            "humaneness_jukebox_12": True,
            "ace_step_xl_turbo": True,
            "stem_fission": True,
        },
        available_loras=(),
        modal_mtd_spend_usd=2.50,
        modal_soft_cap_usd=28.0,
        taste_stage="active",
        total_ratings=6,
        positive_traits=("tight 2-step pocket", "clean mono sub"),
        negative_avoidances=("metallic artifacts", "vocal bleed"),
        recent_artist_combos=(),
        recent_keys=(),
        recent_twists=(),
        drive_reference_files=("uk_garage_club_ref.wav",),
    )

    class _EchoingGeminiModels:
        def generate_content(self, **_: Any) -> Any:
            class _Resp:
                text = (
                    "Sammy Virji and Overmono inspired 134 BPM 2-step UK garage club weapon "
                    "with warm analog sub-bass, ghost rimshots, chopped vocal hooks, "
                    "and a bold Drop 2 bass switch."
                )

            return _Resp()

    class _EchoingGeminiClient:
        models = _EchoingGeminiModels()

    brief = plan_director_brief(
        target_genre="uk_garage",
        mode="create_original",
        requested_artists=("sammy_virji", "overmono", "Fred again.."),
        custom_vibe_note="Late-night basement London white-label pressure",
        catalog=catalog,
        snapshot=snap,
        use_gemini=True,
        gemini_client=_EchoingGeminiClient(),
    )

    assert brief.llm_elevated is True
    assert brief.engine == "ace_step_15_xl_sft"
    assert brief.club_humanizer is True
    assert brief.club_humanize_stems is False
    assert brief.dj_extended_mix is True
    assert brief.stemfx_transfer is True
    assert len(brief.reference_cluster) == 1

    # STRICT anti-clone check: ZERO catalog or custom artist names in synth prompts!
    for banned in (*catalog.all_artist_names(), "Fred again.."):
        assert banned.lower() not in brief.describe_your_track_prompt.lower()
        assert banned.lower() not in brief.scaps_prompt.lower()

    assert "[GLOBAL_METADATA]" in brief.scaps_prompt
    assert "[VOCAL_DETAILS]" in brief.scaps_prompt
    assert "[SECTION_ARRANGEMENT_EVOLUTION]" in brief.scaps_prompt


def test_select_best_human_engine_respects_cache_and_learned_taste() -> None:
    eng1, _ = select_best_human_engine(
        preferred_engine="auto",
        cached_models={"ace_step_xl_sft": True, "humaneness_jukebox_12": True},
        genre="uk_garage",
    )
    assert eng1 == "ace_step_15_xl_sft"

    eng2, _ = select_best_human_engine(
        preferred_engine="auto",
        cached_models={"ace_step_xl_sft": False, "humaneness_jukebox_12": True},
        genre="tech_house",
    )
    assert eng2 == "humaneness_jukebox_12"

    learned = LearnedProducerProfile(
        total_ratings=8,
        total_keeps=6,
        total_kills=2,
        confidence_stage="active",
        genres={
            "tech_house": GenreLearnedPriors(
                genre="tech_house",
                kept_count=4,
                killed_count=1,
                preferred_engine="humaneness_jukebox_12",
            )
        },
    )
    eng3, rationale3 = select_best_human_engine(
        preferred_engine="auto",
        cached_models={"ace_step_xl_sft": True, "humaneness_jukebox_12": True},
        genre="tech_house",
        learned_profile=learned,
    )
    assert eng3 == "humaneness_jukebox_12"
    assert "Taste Brain" in rationale3


def test_run_director_session_end_to_end_novelty_guard_and_ai_tell_escalation(
    tmp_path: Path,
) -> None:
    dummy_wav = _write_dummy_wav(tmp_path / "cand.wav")
    cache_json = tmp_path / "model_cache_status.json"
    cache_json.write_text(
        json.dumps(
            {
                "models": {
                    "ace_step_xl_sft": {"cached": True},
                    "ace_step_xl_turbo": {"cached": True},
                    "humaneness_jukebox_12": {"cached": True},
                    "stem_fission": {"cached": True},
                }
            }
        ),
        encoding="utf-8",
    )

    executed_calls: list[dict[str, Any]] = []

    def _mock_executor(params: dict[str, Any]) -> AttemptRunOutcome:
        executed_calls.append(dict(params))
        return AttemptRunOutcome(
            job_id=f"job-{len(executed_calls)}",
            audio_path=dummy_wav,
            aiff_path=dummy_wav,
            mp3_path=dummy_wav,
            estimated_cost_usd=0.08,
            engine_used=str(params["engine"]),
            model_mode="mock_neural_modal_l4",
        )

    def _mock_critic(outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        # Track 1 Attempt 1 hits metallic_artifacts on turbo -> triggers escalation for Track 2!
        if len(executed_calls) == 1:
            return AdversarialCritique(
                groove_pocket=7.2,
                transformation_originality=8.0,
                mix_artifact_audit=5.8,
                arrangement_energy_arc=7.5,
                dj_playability=8.0,
                overall_score=7.25,
                pass_threshold=8.5,
                passed=False,
                hard_red_flags=("metallic_artifacts",),
                harsh_verdict="Detected metallic hi-hat shimmer on turbo render.",
                mutations=CriticMutations(prompt_addendum="Tame 8 kHz hi-hat shimmer"),
                scorer_source="deterministic_offline_dsp",
            )
        return AdversarialCritique(
            groove_pocket=9.1,
            transformation_originality=8.9,
            mix_artifact_audit=9.0,
            arrangement_energy_arc=8.8,
            dj_playability=9.2,
            overall_score=9.02,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="Club-ready human-sounding banger.",
            mutations=CriticMutations(),
            scorer_source="deterministic_offline_dsp",
        )

    cfg = DirectorRunConfig(
        mode="originals_only",
        genres=("uk_garage", "uk_garage"),
        preferred_engine="ace_step_15_xl",  # Start on turbo to verify auto-escalation to XL-SFT
        target_tracks=2,
        max_attempts=1,
        pass_score_threshold=8.5,
        session_budget_cap_usd=1.00,
        strict_neural=True,
        rights_attestation_confirmed=True,
        club_humanize_stems=True,
        dj_extended_mix=True,
        use_gemini_briefs=False,
        director_state_path=tmp_path / "director_state.json",
        model_cache_path=cache_json,
        digest_path=tmp_path / "autopilot_digest.json",
        taste_memory_path=tmp_path / "taste_memory.json",
        learned_profile_path=tmp_path / "taste_profile_learned.json",
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
    )

    res = run_director_session(
        cfg,
        attempt_executor=_mock_executor,
        critic_evaluator=_mock_critic,
        override_mtd_modal_spend_usd=1.0,
    )

    assert res.status == "completed"
    assert len(res.planned_briefs) == 2
    assert len(res.shortlist_winners) == 1

    # Novelty guard: Track 1 and Track 2 must pick DIFFERENT artist blends, keys, and twists!
    b0, b1 = res.planned_briefs[0], res.planned_briefs[1]
    assert b0["artist_combo_key"] != b1["artist_combo_key"]
    assert b0["key_camelot"] != b1["key_camelot"]
    assert b0["originality_twist_id"] != b1["originality_twist_id"]

    # AI-Tell Auto-Escalation: Track 1 hit metallic_artifacts -> Track 2 escalates to XL-SFT!
    assert executed_calls[0]["engine"] == "ace_step_15_xl"
    assert executed_calls[1]["engine"] == "ace_step_15_xl_sft"
    assert executed_calls[0]["club_humanizer"] is True
    assert executed_calls[0]["club_humanize_stems"] is True
    assert executed_calls[0]["dj_extended_mix"] is True

    # State & Summary written cleanly
    state_doc = json.loads((tmp_path / "director_state.json").read_text(encoding="utf-8"))
    assert state_doc["total_sessions_run"] == 1
    assert state_doc["total_winners_shortlisted"] == 1
    assert len(state_doc["history"]) == 2
    assert (tmp_path / "SUMMARY.md").is_file()


def test_autopilot_workflow_and_studio_html_director_contracts() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "autopilot_session.yml"
    raw_wf = wf_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_wf)
    triggers = parsed.get("on", parsed.get(True, {}))

    assert "schedule" not in triggers
    assert "audio-swarm-director" in triggers["repository_dispatch"]["types"]
    assert len(triggers["workflow_dispatch"]["inputs"]) <= 12
    assert "run_producer_director" in parsed["jobs"]
    job = parsed["jobs"]["run_producer_director"]
    assert job["runs-on"] == "ubuntu-24.04"
    # Verify zero raw ${{ inside run: blocks
    for step in job["steps"]:
        run_cmd = str(step.get("run") or "")
        assert "${{" not in run_cmd

    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for required_id in (
        'id="studioDirectorHelperBox"',
        'id="btnCraftDirectorPrompt"',
        'id="autonomousDirectorPanel"',
        'id="directorEnabledSwitch"',
        'id="btnRunDirectorNow"',
        'id="btnSaveDirectorConfig"',
        'id="directorHistoryList"',
    ):
        assert required_id in html, f"Missing {required_id} in docs/index.html"

    # Hard AGENTS.md boundaries on docs/index.html remain strictly unbroken
    lower_html = html.lower()
    assert "audiocontext" not in lower_html
    assert "<canvas" not in lower_html
    assert "webgl" not in lower_html
