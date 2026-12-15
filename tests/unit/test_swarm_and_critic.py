"""Deterministic offline unit tests for `packages/agents` (3-Gate Critic & LangGraph Swarm)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]

from packages.agents import (
    DEFAULT_GEMINI_AUDIO_CRITIC_MODEL,
    CalibratedThreeGateCritic,
    GoogleGenAIAudioCritic,
    SwarmDependencies,
    resolve_gemini_audio_critic_model,
    run_swarm_pipeline,
)
from packages.contracts import (
    DSPAnalysisReport,
    JobTicket,
    SegmentMarker,
    TargetGenre,
    TrackManifest,
)
from packages.hive_mind import HiveMindStore
from packages.mcp_dj_metadata_bridge import read_dj_metadata_tags
from packages.mcp_neural_synth import (
    ConditioningPayload,
    NeuralSynthMCPServer,
    SynthExecutionResult,
)


def _write_clean_club_wav(
    path: Path, *, sample_rate: int = 48000, duration_sec: float = 4.0
) -> None:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sub = 0.22 * np.sin(2.0 * np.pi * 60.0 * t)
    chord = 0.08 * np.sin(2.0 * np.pi * 220.0 * t) + 0.06 * np.sin(2.0 * np.pi * 329.63 * t)
    clicks = np.zeros(n, dtype=np.float64)
    beat_period = 60.0 / 132.0
    click_len = int(0.012 * sample_rate)
    ct = np.arange(click_len, dtype=np.float64) / float(sample_rate)
    click_wave = 0.65 * np.exp(-ct / 0.0025) * np.sin(2.0 * np.pi * 1400.0 * ct)
    idx = 0
    while True:
        start = round(idx * beat_period * sample_rate)
        if start + click_len >= n:
            break
        clicks[start : start + click_len] += click_wave
        idx += 1
    sig = np.clip(sub + chord + clicks, -0.85, 0.85)
    sf.write(str(path), np.column_stack([sig, sig]), sample_rate, subtype="PCM_24")


def _make_manifest(*, is_private_unreleased: bool = True) -> TrackManifest:
    return TrackManifest(
        track_id=uuid4(),
        source_drive_file_id="drive-src-1",
        source_sha256="a" * 64,
        original_filename="ukg_dubplate.wav",
        staging_b2_key="staging/ukg_dubplate.wav",
        sample_rate=48000,
        duration_sec=180.0,
        rights_attestation_confirmed=True,
        is_private_unreleased=is_private_unreleased,
        target_genre="uk_garage",
    )


def _make_good_dsp(
    *, bpm: float = 132.0, sub_corr: float = 0.96, tp: float = -1.05, cf: float = 7.8
) -> DSPAnalysisReport:
    return DSPAnalysisReport(
        bpm=bpm,
        bpm_confidence=0.98,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.4545, 0.9091, 1.3636],
        swing_ratio_pct=60.0,
        key_camelot="8A",
        key_musical="A minor",
        sub_mono_correlation_120hz=sub_corr,
        integrated_lufs=-8.5,
        true_peak_dbtp=tp,
        crest_factor_db=cf,
        structural_segments=[
            SegmentMarker(label="intro", start_sec=0.0, end_sec=2.0, start_bar=0, end_bar=1),
            SegmentMarker(label="drop", start_sec=2.0, end_sec=4.0, start_bar=1, end_bar=2),
        ],
    )


class _FixedCLAP2:
    def __init__(self, anchor: float, text: float) -> None:
        self.anchor = anchor
        self.text = text

    def score(
        self,
        candidate_audio_path: Path,
        *,
        anchor_audio_path: Path | None,
        text_prompt: str,
        model_id: str,
    ) -> tuple[float, float]:
        _ = (candidate_audio_path, anchor_audio_path, text_prompt, model_id)
        return self.anchor, self.text


class _SpyGeminiCritic:
    def __init__(self, score: float = 0.91) -> None:
        self.calls: int = 0
        self.score_val = score

    def score_structure(
        self,
        candidate_audio_path: Path,
        *,
        allowed_scope: Sequence[str],
        target_genre: TargetGenre,
    ) -> tuple[float, str]:
        _ = (candidate_audio_path, allowed_scope, target_genre)
        self.calls += 1
        return self.score_val, "Clean arrangement flow and harmonic balance."


def test_critic_gate1_dsp_hard_failure_and_gate2_clap2_failure(tmp_path: Path) -> None:
    audio = tmp_path / "cand.wav"
    audio.write_bytes(b"mock")
    manifest = _make_manifest(is_private_unreleased=True)

    # Gate 1 DSP failure -> dsp_hard_pass=False and accepted=False
    critic = CalibratedThreeGateCritic(clap2_scorer=_FixedCLAP2(0.88, 0.55))
    bad_dsp = _make_good_dsp(sub_corr=0.40, tp=-0.2, cf=4.0, bpm=145.0)
    verdict = critic.evaluate(
        audio,
        bad_dsp,
        manifest,
        target_bpm=132.0,
        text_prompt="UKG 2-step",
    )
    assert verdict.dsp_hard_pass is False
    assert verdict.accepted is False
    assert len(verdict.dsp_failures) == 4

    # Gate 2 CLAP2 failure -> dsp_hard_pass=True but accepted=False
    weak_clap_critic = CalibratedThreeGateCritic(clap2_scorer=_FixedCLAP2(0.65, 0.30))
    verdict2 = weak_clap_critic.evaluate(
        audio,
        _make_good_dsp(),
        manifest,
        target_bpm=132.0,
        text_prompt="UKG 2-step",
    )
    assert verdict2.dsp_hard_pass is True
    assert verdict2.accepted is False
    assert "CLAP2" in verdict2.actionable_feedback


def test_critic_gate3_privacy_block_skips_gemini_on_private_unreleased(tmp_path: Path) -> None:
    audio = tmp_path / "private_dub.wav"
    audio.write_bytes(b"mock")

    spy_gemini = _SpyGeminiCritic(score=0.92)
    critic = CalibratedThreeGateCritic(
        clap2_scorer=_FixedCLAP2(0.85, 0.55),
        gemini_critic=spy_gemini,
    )

    # Private unreleased track: MUST skip Gemini completely
    private_manifest = _make_manifest(is_private_unreleased=True)
    v_private = critic.evaluate(
        audio,
        _make_good_dsp(),
        private_manifest,
        target_bpm=132.0,
        text_prompt="UKG 2-step",
    )
    assert v_private.accepted is True
    assert v_private.gemini_structure_score is None
    assert spy_gemini.calls == 0

    # Public released track: Gemini Gate 3 IS invoked
    public_manifest = _make_manifest(is_private_unreleased=False)
    v_public = critic.evaluate(
        audio,
        _make_good_dsp(),
        public_manifest,
        target_bpm=132.0,
        text_prompt="UKG 2-step",
    )
    assert v_public.accepted is True
    assert v_public.gemini_structure_score == 0.92
    assert spy_gemini.calls == 1


def test_langgraph_swarm_happy_path_drop_preview_to_full_render_completed(tmp_path: Path) -> None:
    source_wav = tmp_path / "source_ukg.wav"
    _write_clean_club_wav(source_wav)

    stages_seen: list[str] = []

    class _CopyingSynthBackend:
        def execute(
            self,
            conditioning: ConditioningPayload,
            *,
            source_audio_path: Path | None,
            output_path: Path,
        ) -> SynthExecutionResult:
            stages_seen.append(conditioning.request.stage)
            assert source_audio_path is not None
            output_path.write_bytes(source_audio_path.read_bytes())
            return SynthExecutionResult(
                output_path=output_path,
                engine=conditioning.request.engine,
                stage=conditioning.request.stage,
                duration_sec=conditioning.request.duration_sec,
            )

    mock_store = MagicMock(spec=HiveMindStore)
    mock_store.search_similar_recipes.return_value = []
    mock_store.log_critic_reward.return_value = uuid4()

    deps = SwarmDependencies(
        synth_server=NeuralSynthMCPServer(backend=_CopyingSynthBackend()),
        critic=CalibratedThreeGateCritic(clap2_scorer=_FixedCLAP2(0.87, 0.55)),
        hive_mind_store=mock_store,
        analyze_fn=lambda _p: _make_good_dsp(),
    )

    manifest = _make_manifest(is_private_unreleased=True)
    ticket = JobTicket(
        job_id=uuid4(),
        track_id=manifest.track_id,
        status="queued",
        compute_tier="modal_l4",
    )

    final_state = run_swarm_pipeline(
        manifest=manifest,
        ticket=ticket,
        source_audio_path=source_wav,
        work_dir=tmp_path / "work",
        deps=deps,
    )

    assert stages_seen == ["drop_preview_16bar", "full_render"]
    assert final_state["ticket"].status == "completed"
    assert final_state["verdict"].accepted is True
    assert mock_store.log_critic_reward.call_count == 2

    tagged_wav = Path(final_state["ticket"].output_artifacts["dj_tagged_wav"])
    assert tagged_wav.is_file()
    decoded = read_dj_metadata_tags(tagged_wav)
    assert decoded.key_camelot == "8A"
    assert decoded.bpm is not None and decoded.bpm > 0.0


def test_langgraph_swarm_retry_loop_capped_at_max_retries_2(tmp_path: Path) -> None:
    source_wav = tmp_path / "source_retry.wav"
    _write_clean_club_wav(source_wav)

    attempts: list[ConditioningPayload] = []

    class _RecordingBackend:
        def execute(
            self,
            conditioning: ConditioningPayload,
            *,
            source_audio_path: Path | None,
            output_path: Path,
        ) -> SynthExecutionResult:
            attempts.append(conditioning)
            assert source_audio_path is not None
            output_path.write_bytes(source_audio_path.read_bytes())
            return SynthExecutionResult(
                output_path=output_path,
                engine=conditioning.request.engine,
                stage=conditioning.request.stage,
                duration_sec=conditioning.request.duration_sec,
            )

    mock_store = MagicMock(spec=HiveMindStore)
    mock_store.search_similar_recipes.return_value = []
    mock_store.log_critic_reward.return_value = uuid4()

    deps = SwarmDependencies(
        synth_server=NeuralSynthMCPServer(backend=_RecordingBackend()),
        critic=CalibratedThreeGateCritic(clap2_scorer=_FixedCLAP2(0.50, 0.25)),
        hive_mind_store=mock_store,
        analyze_fn=lambda _p: _make_good_dsp(sub_corr=0.45),
    )

    manifest = _make_manifest(is_private_unreleased=True)
    ticket = JobTicket(
        job_id=uuid4(),
        track_id=manifest.track_id,
        status="queued",
        compute_tier="modal_l4",
    )

    final_state = run_swarm_pipeline(
        manifest=manifest,
        ticket=ticket,
        source_audio_path=source_wav,
        work_dir=tmp_path / "work_retry",
        deps=deps,
    )

    # 1 initial attempt + 2 retries = 3 total attempts, capped at max_retries=2
    assert len(attempts) == 3
    assert final_state["retry_count"] == 2
    assert final_state["ticket"].status == "failed"
    assert mock_store.log_critic_reward.call_count == 3
    # Subsequent retries must include prior critic feedback
    assert attempts[0].retry_adjustments == []
    assert len(attempts[1].retry_adjustments) > 0
    assert len(attempts[2].retry_adjustments) > 0


def test_no_hardcoded_gemini_2_models_and_default_is_gemini_35_flash_lite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    packages_dir = repo_root / "packages"
    for py_file in packages_dir.rglob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "gemini-2.5-flash" not in source, f"Found deprecated model in {py_file}"
        assert "gemini-2." not in source, f"Found deprecated gemini-2.* model in {py_file}"

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert DEFAULT_GEMINI_AUDIO_CRITIC_MODEL == "gemini-3.5-flash-lite"
    assert resolve_gemini_audio_critic_model({}) == "gemini-3.5-flash-lite"

    fake_client = MagicMock()
    critic = GoogleGenAIAudioCritic(client=fake_client)
    assert critic.model == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-override")
    assert resolve_gemini_audio_critic_model() == "gemini-3.5-flash-override"
    assert GoogleGenAIAudioCritic(client=fake_client).model == "gemini-3.5-flash-override"
