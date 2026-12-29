"""Wave 5 tests: CLAP2-L calibration, temporal overlap, Director/Autopilot & Studio UX."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.agents.critic import CalibratedThreeGateCritic, load_critic_policy
from packages.contracts import DSPAnalysisReport, TrackManifest
from packages.orchestrator.adversarial_critic import (
    AdversarialCritique,
    CriticMutations,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.orchestrator.producer_director import (
    DirectorRunConfig,
    run_director_session,
)
from packages.orchestrator.runner import build_clap2_music_prompt
from packages.workers.modal_worker import _compute_simple_spectral_cosine

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_manifest() -> TrackManifest:
    return TrackManifest(
        track_id=uuid4(),
        source_drive_file_id="drive-test-123",
        staging_b2_key="staging/test_track.wav",
        original_filename="test_track.wav",
        source_sha256="a" * 64,
        duration_sec=180.0,
        target_genre="uk_garage",
        rights_attestation_confirmed=True,
        is_private_unreleased=False,
    )


def _make_passing_dsp() -> DSPAnalysisReport:
    return DSPAnalysisReport(
        bpm=134.0,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.448, 0.896, 1.343],
        key_camelot="8A",
        key_musical="A minor",
        swing_ratio_pct=56.0,
        sub_mono_correlation_120hz=0.98,
        integrated_lufs=-8.5,
        true_peak_dbtp=-1.05,
        crest_factor_db=9.2,
    )


def _write_wav(path: Path, stereo: np.ndarray, sr: int = 48000) -> Path:
    sf.write(str(path), stereo.astype(np.float32), sr, subtype="PCM_16")
    return path


class _FakeCLAP2Scorer:
    def __init__(self, anchor_sim: float, text_sim: float, last_mode: str) -> None:
        self._anchor_sim = anchor_sim
        self._text_sim = text_sim
        self.last_mode = last_mode

    def score(
        self,
        candidate_audio_path: Path,
        *,
        anchor_audio_path: Path | None,
        text_prompt: str,
        model_id: str,
    ) -> tuple[float, float]:
        return self._anchor_sim, self._text_sim


class _FakeGeminiCritic:
    def __init__(self, score: float = 0.85) -> None:
        self._score = score

    def score_structure(
        self,
        candidate_audio_path: Path,
        *,
        allowed_scope: Any,
        target_genre: Any,
    ) -> tuple[float, str]:
        return self._score, "Tight club groove and crisp arrangement."


def test_build_clap2_music_prompt_strips_mastering_jargon_and_scaps() -> None:
    caption = (
        "[GLOBAL_METADATA] Punchy UK garage VIP with swung 2-step snares, warm Rhodes stabs, "
        "target -8.5 LUFS, -1.0 dBTP, sub_mono 0.99 [VOCAL_DETAILS] chopped R&B vocal hook "
        "[SECTION_ARRANGEMENT_EVOLUTION] tight 16-bar club drop"
    )
    prompt = build_clap2_music_prompt("uk_garage", songwriter_caption=caption, bpm=134.0)
    assert "lufs" not in prompt.lower()
    assert "dbtp" not in prompt.lower()
    assert "sub_mono" not in prompt.lower()
    assert "[GLOBAL_METADATA]" not in prompt
    assert "[VOCAL_DETAILS]" not in prompt
    assert "[SECTION_ARRANGEMENT_EVOLUTION]" not in prompt
    assert "uk garage" in prompt.lower()
    assert "rhodes" in prompt.lower()
    assert len(prompt) <= 260

    fallback_prompt = build_clap2_music_prompt("speed_garage", bpm=136.0)
    assert "speed garage" in fallback_prompt.lower()
    assert "136 BPM" in fallback_prompt
    assert "lufs" not in fallback_prompt.lower()


def test_critic_open_clip_threshold_and_legacy_backcompat(tmp_path: Path) -> None:
    policy = load_critic_policy()
    assert policy.min_text_prompt_cosine == 0.42
    assert policy.min_text_prompt_cosine_open_clip == 0.16

    manifest = _make_manifest()
    dsp = _make_passing_dsp()
    missing_audio = tmp_path / "nonexistent.wav"

    # Real GPU CLAP2-L OpenCLIP at 0.21 passes Gate 2 (>= 0.16) and preserves raw 0.21 telemetry
    open_clip_pass = CalibratedThreeGateCritic(
        clap2_scorer=_FakeCLAP2Scorer(0.89, 0.21, "clap2_l_open_clip"),
        gemini_critic=_FakeGeminiCritic(0.85),
        policy=policy,
    ).evaluate(
        missing_audio,
        dsp,
        manifest,
        target_bpm=134.0,
        text_prompt="UK garage club track",
    )
    assert open_clip_pass.accepted is True
    assert open_clip_pass.clap2_text_sim == 0.21
    assert open_clip_pass.composite_score > 0.80

    # Real GPU CLAP2-L OpenCLIP below 0.16 still fails Gate 2
    open_clip_fail = CalibratedThreeGateCritic(
        clap2_scorer=_FakeCLAP2Scorer(0.89, 0.11, "clap2_l_open_clip"),
        gemini_critic=_FakeGeminiCritic(0.85),
        policy=policy,
    ).evaluate(
        missing_audio,
        dsp,
        manifest,
        target_bpm=134.0,
        text_prompt="UK garage club track",
    )
    assert open_clip_fail.accepted is False
    assert "0.16" in open_clip_fail.actionable_feedback

    # Legacy spectral scorer keeps strict 0.42 threshold
    legacy_fail = CalibratedThreeGateCritic(
        clap2_scorer=_FakeCLAP2Scorer(0.89, 0.21, "spectral_anchor_cpu"),
        gemini_critic=_FakeGeminiCritic(0.85),
        policy=policy,
    ).evaluate(
        missing_audio,
        dsp,
        manifest,
        target_bpm=134.0,
        text_prompt="UK garage club track",
    )
    assert legacy_fail.accepted is False
    assert "0.42" in legacy_fail.actionable_feedback


def test_temporal_spectral_overlap_catches_copies_and_clears_remixes(tmp_path: Path) -> None:
    sr = 24000
    dur = 6.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)

    # Track A: alternating low bass burst on even quarters, high perc/chord burst on odd quarters
    slot_a = (np.floor(t * 2.0).astype(int) % 2) == 0
    sig_a = np.where(
        slot_a,
        0.55 * np.sin(2.0 * np.pi * 65.0 * t) + 0.20 * np.sin(2.0 * np.pi * 180.0 * t),
        0.35 * np.sin(2.0 * np.pi * 1400.0 * t) + 0.25 * np.sin(2.0 * np.pi * 4200.0 * t),
    )

    # Gain-scaled near-identical copy of Track A -> must still trigger timid overlap (>= 0.98)
    sig_copy = 0.65 * sig_a

    # Track B: SAME overall EQ band power as Track A, but inverted rhythmic/melodic structure!
    slot_b = (np.floor(t * 2.0).astype(int) % 2) == 1
    sig_b = np.where(
        slot_b,
        0.55 * np.sin(2.0 * np.pi * 65.0 * t) + 0.20 * np.sin(2.0 * np.pi * 180.0 * t),
        0.35 * np.sin(2.0 * np.pi * 1400.0 * t) + 0.25 * np.sin(2.0 * np.pi * 4200.0 * t),
    )

    wav_a = _write_wav(tmp_path / "source.wav", np.column_stack([sig_a, sig_a]), sr=sr)
    wav_copy = _write_wav(tmp_path / "copy.wav", np.column_stack([sig_copy, sig_copy]), sr=sr)
    wav_remix = _write_wav(tmp_path / "remix.wav", np.column_stack([sig_b, sig_b]), sr=sr)

    sim_copy = _compute_simple_spectral_cosine(wav_a, wav_copy)
    sim_remix = _compute_simple_spectral_cosine(wav_a, wav_remix)

    assert sim_copy is not None and sim_copy >= 0.98
    assert sim_remix is not None and sim_remix < 0.88


def test_autopilot_carries_clap2_deliverables_and_shortlist_dub(tmp_path: Path) -> None:
    aiff_path = tmp_path / "winner.aiff"
    mp3_path = tmp_path / "winner.mp3"
    dub_path = tmp_path / "winner_dub.mp3"
    for p in (aiff_path, mp3_path, dub_path):
        p.write_bytes(b"RIFF-fake-audio")

    fake_drive = MagicMock()
    fake_drive.resolve_shortlist_folder_id.return_value = "shortlist_folder_123"

    def _upload_shortlist(local_path: Path, *, shortlist_folder_id: str, remote_name: str) -> Any:
        entry = MagicMock()
        entry.file_id = f"fid_{remote_name}"
        entry.web_view_link = f"https://drive.google.com/file/d/fid_{remote_name}/view"
        return entry

    fake_drive.upload_shortlist.side_effect = _upload_shortlist

    def _exec(params: dict[str, Any]) -> AttemptRunOutcome:
        return AttemptRunOutcome(
            job_id="job-w5-01",
            audio_path=mp3_path,
            aiff_path=aiff_path,
            mp3_path=mp3_path,
            dub_mp3_path=dub_path,
            drive_aiff_link="https://drive.google.com/file/d/aiff1/view",
            drive_mp3_link="https://drive.google.com/file/d/mp31/view",
            drive_dub_mp3_link="https://drive.google.com/file/d/dub1/view",
            drive_acapella_mp3_link="https://drive.google.com/file/d/aca1/view",
            drive_stems_pack_link="https://drive.google.com/file/d/pack1/view",
            clap2_anchor_sim=0.88,
            clap2_text_sim=0.29,
            clap2_scorer_mode="clap2_l_open_clip",
            clap2_tunejury_score=7.4,
            engine_used="ace_music_v1_flash",
            model_mode="ace_music_v1_flash_gpu",
        )

    def _crit(outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        return AdversarialCritique(
            groove_pocket=8.8,
            transformation_originality=8.9,
            mix_artifact_audit=8.7,
            arrangement_energy_arc=8.6,
            weak_section_start_sec=None,
            dj_playability=9.0,
            overall_score=8.8,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="PASS (8.80/8.5): Crisp UKG club banger.",
            mutations=CriticMutations(),
        )

    cfg = AutopilotSessionConfig(
        filenames=("",),
        target_genre="speed_garage",
        engine="ace_music_v1_flash",
        target_tracks=1,
        max_attempts=1,
        pass_score_threshold=8.5,
        rights_attestation_confirmed=True,
        summary_path=tmp_path / "SUMMARY.md",
        digest_path=tmp_path / "digest.json",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        taste_memory_path=tmp_path / "taste_memory.json",
    )

    res = run_autopilot_session(
        cfg,
        attempt_executor=_exec,
        critic_evaluator=_crit,
        drive_client=fake_drive,
        modal_monthly_spend_usd=0.62,
    )

    assert len(res.shortlist_winners) == 1
    winner = res.shortlist_winners[0]
    assert winner["clap2_scorer_mode"] == "clap2_l_open_clip"
    assert winner["clap2_tunejury_score"] == 7.4
    assert winner["drive_dub_mp3_link"] == "https://drive.google.com/file/d/dub1/view"
    assert winner["drive_acapella_mp3_link"] == "https://drive.google.com/file/d/aca1/view"
    assert winner["drive_stems_pack_link"] == "https://drive.google.com/file/d/pack1/view"
    assert winner["shortlist_dub_mp3_link"].endswith("_dub.mp3/view")
    assert fake_drive.upload_shortlist.call_count == 3

    attempt_rec = res.digest["tracks"][0]["attempts"][0]
    assert attempt_rec["clap2_scorer_mode"] == "clap2_l_open_clip"
    assert attempt_rec["clap2_tunejury_score"] == 7.4
    assert attempt_rec["clap2_text_sim"] == 0.29


def test_director_auto_resolves_drive_only_when_live_and_avoids_double_scaps(
    tmp_path: Path,
) -> None:
    seen_prompts: list[str] = []

    def _mock_exec(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_prompts.append(str(params.get("creative_prompt") or ""))
        return AttemptRunOutcome(
            job_id="dir-test-1",
            audio_path=None,
            engine_used="ace_music_v1_flash",
            model_mode="ace_music_v1_flash_gpu",
        )

    def _mock_crit(outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        return AdversarialCritique(
            groove_pocket=8.7,
            transformation_originality=8.8,
            mix_artifact_audit=8.7,
            arrangement_energy_arc=8.6,
            weak_section_start_sec=None,
            dj_playability=8.9,
            overall_score=8.75,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="PASS",
            mutations=CriticMutations(),
        )

    fake_env = {
        "GDRIVE_CLIENT_ID": "cid",
        "GDRIVE_CLIENT_SECRET": "csec",
        "GDRIVE_REFRESH_TOKEN": "rtok",
    }

    cfg = DirectorRunConfig(
        mode="originals_only",
        genres=("speed_garage",),
        target_tracks=1,
        max_attempts=1,
        use_gemini_briefs=False,
        rights_attestation_confirmed=True,
        director_state_path=tmp_path / "director_state.json",
        digest_path=tmp_path / "digest.json",
        taste_memory_path=tmp_path / "taste_memory.json",
        learned_profile_path=tmp_path / "learned.json",
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
    )

    # With attempt_executor injected (offline test), Director must NOT auto-instantiate Drive
    with (
        patch("packages.orchestrator.producer_director.GoogleDriveBYOSClient") as m_dir_drive,
        patch(
            "packages.orchestrator.autopilot_producer.GoogleDriveBYOSClient.from_env",
            side_effect=RuntimeError("offline_test_no_drive"),
        ),
    ):
        run_director_session(
            cfg,
            attempt_executor=_mock_exec,
            critic_evaluator=_mock_crit,
            env=fake_env,
            override_mtd_modal_spend_usd=0.0,
        )
        m_dir_drive.from_env.assert_not_called()

    assert len(seen_prompts) == 1
    assert "[GLOBAL_METADATA]" not in seen_prompts[0]
    assert "[SECTION_ARRANGEMENT_EVOLUTION]" not in seen_prompts[0]

    # When live (attempt_executor=None and drive_client=None), Drive auto-resolves from env
    fake_live_drive = MagicMock()
    fake_live_drive.list_input_tracks.return_value = []
    fake_live_drive.resolve_references_folder_id.return_value = ""

    with (
        patch(
            "packages.orchestrator.producer_director.GoogleDriveBYOSClient.from_env",
            return_value=fake_live_drive,
        ) as m_live_from,
        patch(
            "packages.orchestrator.producer_director.run_autopilot_session",
        ) as m_ap,
    ):
        m_ap.return_value = MagicMock(
            status="completed",
            halt_reason=None,
            shortlist_winners=[],
            digest={"session_spend_usd": 0.0, "tracks": []},
        )
        run_director_session(cfg, env=fake_env, override_mtd_modal_spend_usd=0.0)
        m_live_from.assert_called_once_with(fake_env)
        assert m_ap.call_args.kwargs["drive_client"] is fake_live_drive


def test_studio_and_listen_room_wave5_ux_invariants() -> None:
    studio_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "raw.githubusercontent.com/${repo}/main/${repoPath}" in studio_html
    assert 'p.set("acapellaFileId", histAcapellaFileId)' in studio_html
    assert 'p.set("sourceFileId", histSourceFileId)' in studio_html
    assert 'p.set("stemsPack", links.stemsPack)' in studio_html
    assert 'a.textContent = "Acapella ↗"' in studio_html
    assert 'a.textContent = "4-Stem Pack ↗"' in studio_html

    # Hard Studio guardrails preserved
    for forbidden in ("AudioContext", "webkitAudioContext", "<audio", "<canvas", "webgl"):
        assert forbidden not in studio_html

    listen_html = (REPO_ROOT / "docs" / "listen" / "index.html").read_text(encoding="utf-8")
    assert "flex-shrink: 0;" in listen_html
    assert 'params.get("fileId") || params.get("main")' in listen_html
    assert 'params.get("dubFileId") || params.get("dub")' in listen_html
    assert 'params.get("acapellaFileId") || params.get("acapella")' in listen_html
    assert 'params.get("sourceFileId") || params.get("source")' in listen_html
    assert 'params.get("name") || params.get("title")' in listen_html
