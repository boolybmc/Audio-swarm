"""Unit tests for Anti-Static Integrity Gate, Modal ODE+APG/5Hz LM fixes, and DJ Extended Mix."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from scipy import signal  # type: ignore[import-untyped]

from packages.agents.critic import CalibratedThreeGateCritic
from packages.club_midside_master.dj_extended_mix import build_dj_extended_club_mix
from packages.contracts import DSPAnalysisReport, TrackManifest
from packages.mcp_dsp_analyzer import analyze_track, audit_audio_integrity
from packages.orchestrator.adversarial_critic import (
    compute_ai_tell_audit,
    evaluate_adversarial_critic,
)
from packages.orchestrator.reward_engine import evaluate_three_pillar_reward
from packages.orchestrator.runner import (
    AudioIntegrityGateError,
    SpectralAnchorCLAP2Scorer,
    run_cli_orchestration,
)
from packages.workers import modal_worker as modal_worker_mod


def _write_stereo(path: Path, data: np.ndarray, sr: int = 48000, subtype: str = "PCM_24") -> Path:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr, sr, subtype=subtype)
    return path


def _make_club_beat(duration_sec: float = 10.0, sr: int = 48000, bpm: float = 132.0) -> np.ndarray:
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(7)
    out = 0.25 * np.sin(2.0 * np.pi * 55.0 * t) + 0.14 * np.sin(2.0 * np.pi * 220.0 * t)
    beat_sec = 60.0 / bpm
    n_beats = int(duration_sec / beat_sec)
    for b in range(n_beats):
        i0 = int(b * beat_sec * sr)
        if i0 + 4800 < n:
            kt = np.arange(4800, dtype=np.float64) / float(sr)
            out[i0 : i0 + 4800] += (
                0.55
                * np.sin(2.0 * np.pi * (120.0 * np.exp(-kt * 30.0) + 48.0) * kt)
                * np.exp(-kt * 12.0)
            )
        i1 = i0 + int(0.5 * beat_sec * sr)
        if i1 + 1000 < n:
            ht = np.arange(1000, dtype=np.float64) / float(sr)
            out[i1 : i1 + 1000] += 0.10 * rng.standard_normal(1000) * np.exp(-ht * 45.0)
    out = np.clip(out, -0.9, 0.9)
    return np.column_stack([out, out]).astype(np.float32)


def _make_white_noise(duration_sec: float = 6.0, sr: int = 48000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = round(duration_sec * sr)
    noise = (0.30 * rng.standard_normal((n, 2))).astype(np.float32)
    return np.clip(noise, -0.95, 0.95)


def test_audit_audio_integrity_rejects_all_corrupt_modes_and_accepts_music(tmp_path: Path) -> None:
    sr = 48000
    # 1. Gaussian white noise
    wn = _make_white_noise(6.0, sr=sr)
    wn_path = _write_stereo(tmp_path / "white_noise.wav", wn, sr=sr)
    r_wn = audit_audio_integrity(wn_path)
    assert r_wn.passed is False
    assert r_wn.is_static_or_noise is True
    assert "ultrasonic_static_blowup" in r_wn.failure_reasons
    assert "broadband_static_no_tonal_peaks" in r_wn.failure_reasons

    # 2. 15.5 kHz low-passed white noise (simulates MP3-compressed static)
    sos_lp = signal.butter(6, 15500.0, btype="low", fs=sr, output="sos")
    wn_lp = np.column_stack(
        [signal.sosfilt(sos_lp, wn[:, 0]), signal.sosfilt(sos_lp, wn[:, 1])]
    ).astype(np.float32)
    wn_lp_path = _write_stereo(tmp_path / "white_noise_lp15k.wav", wn_lp, sr=sr)
    r_lp = audit_audio_integrity(wn_lp_path)
    assert r_lp.passed is False
    assert r_lp.is_static_or_noise is True
    assert "broadband_static_no_tonal_peaks" in r_lp.failure_reasons

    # 3. Pink noise (1/f)
    freqs = np.fft.rfftfreq(wn.shape[0], d=1.0 / sr)
    spec = np.fft.rfft(wn[:, 0].astype(np.float64)) / np.maximum(np.sqrt(freqs), 1.0)
    pn = np.fft.irfft(spec, n=wn.shape[0])
    pn = (0.30 * pn / (np.max(np.abs(pn)) + 1e-9)).astype(np.float32)
    pn_path = _write_stereo(tmp_path / "pink_noise.wav", pn, sr=sr)
    r_pn = audit_audio_integrity(pn_path)
    assert r_pn.passed is False
    assert r_pn.is_static_or_noise is True

    # 4. Ultrasonic >18 kHz noise burst overlaid on a faint tone
    t = np.arange(sr * 4, dtype=np.float64) / sr
    sos_hp = signal.butter(6, 18500.0, btype="high", fs=sr, output="sos")
    rng = np.random.default_rng(11)
    ultra_noise = signal.sosfilt(sos_hp, rng.standard_normal(sr * 4))
    ultra_sig = 0.20 * np.sin(2.0 * np.pi * 220.0 * t) + 0.45 * ultra_noise
    ultra_path = _write_stereo(tmp_path / "ultra_blowup.wav", ultra_sig.astype(np.float32), sr=sr)
    r_ultra = audit_audio_integrity(ultra_path)
    assert r_ultra.passed is False
    assert r_ultra.is_static_or_noise is True
    assert "ultrasonic_static_blowup" in r_ultra.failure_reasons

    # 5. Constant DC flatline & silence
    dc_path = _write_stereo(tmp_path / "dc_flat.wav", np.full((sr * 2, 2), 0.15, dtype=np.float32))
    r_dc = audit_audio_integrity(dc_path)
    assert r_dc.passed is False
    assert r_dc.is_silent_or_collapsed is True
    assert "silent_or_dc_flatline" in r_dc.failure_reasons

    sil_path = _write_stereo(tmp_path / "silence.wav", np.zeros((sr * 2, 2), dtype=np.float32))
    r_sil = audit_audio_integrity(sil_path)
    assert r_sil.passed is False
    assert "silent_or_dc_flatline" in r_sil.failure_reasons

    # 6. NaN samples (FLOAT WAV preserves NaNs on disk)
    nan_arr = _make_club_beat(2.0, sr=sr)
    nan_arr[100:110, 0] = np.nan
    nan_path = _write_stereo(tmp_path / "nan.wav", nan_arr, sr=sr, subtype="FLOAT")
    r_nan = audit_audio_integrity(nan_path)
    assert r_nan.passed is False
    assert r_nan.has_non_finite is True
    assert "non_finite_samples" in r_nan.failure_reasons

    # 7. 48s track collapsing to silence after 8s
    col_arr = np.zeros((sr * 48, 2), dtype=np.float32)
    col_arr[: sr * 8] = _make_club_beat(8.0, sr=sr)
    col_path = _write_stereo(tmp_path / "collapse_48s.wav", col_arr, sr=sr)
    r_col = audit_audio_integrity(col_path)
    assert r_col.passed is False
    assert r_col.is_silent_or_collapsed is True
    assert "severe_section_collapse" in r_col.failure_reasons

    # 8. Clean synthetic club beat & 2-tone harmonic sine fixtures MUST PASS
    club_path = _write_stereo(tmp_path / "club_beat.wav", _make_club_beat(10.0, sr=sr), sr=sr)
    r_club = audit_audio_integrity(club_path)
    assert r_club.passed is True
    assert r_club.failure_reasons == ()

    t2 = np.arange(sr * 4, dtype=np.float64) / sr
    sine2 = 0.35 * np.sin(2.0 * np.pi * 55.0 * t2) + 0.30 * np.sin(2.0 * np.pi * 220.0 * t2)
    sine_path = _write_stereo(tmp_path / "sine_2tone.wav", sine2.astype(np.float32), sr=sr)
    r_sine = audit_audio_integrity(sine_path)
    assert r_sine.passed is True
    assert r_sine.failure_reasons == ()


def test_condense_acestep_dit_caption_preserves_descriptors_under_560_chars() -> None:
    verbose = (
        "[GLOBAL_METADATA] Dark 132 BPM UK Garage dubplate in A minor, crisp 2-step shuffle. "
        + ("Punchy 909 kick and warm analog Reese bass. " * 25)
        + " | [VOCAL_DETAILS] Dry chopped UK soul vocals with zero bleed. "
        + " | [SECTION_ARRANGEMENT_EVOLUTION] 16-bar DJ intro into heavy drop. "
        + " | Dark 132 BPM UK Garage dubplate in A minor, crisp 2-step shuffle."
    )
    assert len(verbose) > 1200
    condensed = modal_worker_mod._condense_acestep_dit_caption(verbose, max_chars=560)
    assert len(condensed) <= 560
    assert "[GLOBAL_METADATA]" not in condensed
    assert "[VOCAL_DETAILS]" not in condensed
    assert "Dark 132 BPM UK Garage dubplate" in condensed


def test_acestep_v15_handler_sft_params_cover_mapping_retry_and_5hz_lm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    sft_dir = cache_dir / "acestep-v15-xl-sft"
    core_dir = cache_dir / "acestep-v15-core"
    for d in (sft_dir, core_dir / "vae", core_dir / "Qwen3-Embedding-0.6B"):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")

    src_wav = _write_stereo(tmp_path / "src.wav", _make_club_beat(4.0))
    call_log: list[dict[str, Any]] = []
    events: list[str] = []

    class _FakeGenParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeGenConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeHandler:
        def initialize_service(self, **_kwargs: Any) -> tuple[str, bool]:
            events.append("dit_init")
            return ("ok", True)

    mode_holder = {"output": "music"}

    def _fake_generate_music(
        _handler: Any,
        _llm: Any,
        params: Any,
        _config: Any,
        *,
        save_dir: str = "",
        **_kwargs: Any,
    ) -> Any:
        call_log.append(dict(params.kwargs))
        out_file = Path(save_dir) / f"out_{len(call_log)}.wav"
        if mode_holder["output"] == "static":
            _write_stereo(out_file, _make_white_noise(4.0))
        else:
            _write_stereo(out_file, _make_club_beat(4.0))
        return types.SimpleNamespace(success=True, audios=[{"path": str(out_file)}])

    fake_pkg = types.ModuleType("acestep")
    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeGenParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeGenConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate_music  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", fake_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    # 1. SFT text2music without cached 5Hz LM -> use_adg=False, ode, shift=1.0, gs=6.0, cover=1.0
    out1 = tmp_path / "sft_t2m.wav"
    ok1, err1, mode1, _ckpt1 = modal_worker_mod._run_acestep_v15_handler(
        model_dir=sft_dir,
        cache_dir=cache_dir,
        source_wav_path=tmp_path / "missing.wav",
        output_wav_path=out1,
        prompt="Dark UKG dubplate 132 BPM",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_STEP_XL_SFT_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"bpm": 132, "key_musical": "A minor", "guidance_method": "apg"},
        effective_engine="ace_step_15_xl_sft",
    )
    assert ok1 is True, f"unexpected error: {err1}"
    assert mode1 == "ace_step_15_xl_sft_gpu"
    p1 = call_log[-1]
    assert p1["use_adg"] is False
    assert p1["infer_method"] == "ode"
    assert p1["shift"] == pytest.approx(1.0)
    assert p1["guidance_scale"] == pytest.approx(6.0)
    assert p1["audio_cover_strength"] == pytest.approx(1.0)

    # 2. Cover mode maps remix_strength inversely: 0.85 -> <0.50, 0.25 -> >0.85
    for r_str, lo, hi in [(0.85, 0.25, 0.50), (0.25, 0.85, 0.96)]:
        ok_c, err_c, _, _ = modal_worker_mod._run_acestep_v15_handler(
            model_dir=sft_dir,
            cache_dir=cache_dir,
            source_wav_path=src_wav,
            output_wav_path=tmp_path / f"cover_{r_str}.wav",
            prompt="UKG club flip",
            duration_sec=30.0,
            checkpoint_id=modal_worker_mod.MODAL_ACE_STEP_XL_SFT_REPO,
            routed_flash_to_xl_turbo=False,
            has_source_audio=True,
            retake_at_sec=None,
            remix_strength=r_str,
            lora_path=None,
            lora_scale=0.75,
            conditioning={"bpm": 132},
            effective_engine="ace_step_15_xl_sft",
        )
        assert ok_c is True, f"unexpected error: {err_c}"
        acs = call_log[-1]["audio_cover_strength"]
        assert lo <= acs <= hi

    # 3. Static output triggers ONE safe retry and rejects with audio_integrity_failed
    call_log.clear()
    mode_holder["output"] = "static"
    static_out = tmp_path / "static_fail.wav"
    ok_s, err_s, _, _ = modal_worker_mod._run_acestep_v15_handler(
        model_dir=sft_dir,
        cache_dir=cache_dir,
        source_wav_path=tmp_path / "missing.wav",
        output_wav_path=static_out,
        prompt="UKG test",
        duration_sec=30.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_STEP_XL_SFT_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"bpm": 132},
        effective_engine="ace_step_15_xl_sft",
    )
    assert ok_s is False
    assert err_s is not None and err_s.startswith("audio_integrity_failed:")
    assert len(call_log) == 2  # initial pass + 1 conservative retry
    assert not static_out.exists()

    # 4. Cached 5Hz LM runs BEFORE DiT init, unloads cleanly, passes audio_codes & cover=0.65
    mode_holder["output"] = "music"
    events.clear()
    call_log.clear()
    lm_dir = core_dir / modal_worker_mod.MODAL_ACE_STEP_5HZ_LM_DIRNAME
    lm_dir.mkdir(parents=True, exist_ok=True)
    (lm_dir / "config.json").write_text("{}", encoding="utf-8")

    class _FakeLLMHandler:
        def initialize(self, **_kwargs: Any) -> tuple[str, bool]:
            events.append("lm_init")
            return ("ok", True)

        def generate_with_stop_condition(self, **_kwargs: Any) -> dict[str, Any]:
            events.append("lm_generate")
            return {
                "success": True,
                "audio_codes": "<|audio_code_101|><|audio_code_202|>",
            }

        def unload(self) -> None:
            events.append("lm_unload")

    fake_llm_mod = types.ModuleType("acestep.llm_inference")
    fake_llm_mod.LLMHandler = _FakeLLMHandler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep.llm_inference", fake_llm_mod)

    out_lm = tmp_path / "sft_with_lm.wav"
    ok_lm, err_lm, _, _ = modal_worker_mod._run_acestep_v15_handler(
        model_dir=sft_dir,
        cache_dir=cache_dir,
        source_wav_path=tmp_path / "missing.wav",
        output_wav_path=out_lm,
        prompt="Dark UKG dubplate 132 BPM",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_STEP_XL_SFT_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"bpm": 132, "key_musical": "A minor"},
        effective_engine="ace_step_15_xl_sft",
    )
    assert ok_lm is True, f"unexpected error: {err_lm}"
    assert events == ["lm_init", "lm_generate", "lm_unload", "dit_init"]
    assert call_log[-1]["audio_codes"] == "<|audio_code_101|><|audio_code_202|>"
    assert call_log[-1]["audio_cover_strength"] == pytest.approx(0.65)


def test_dj_extended_mix_handles_arbitrary_durations_without_broadcast_crash(
    tmp_path: Path,
) -> None:
    for dur in (35.0, 45.0, 90.0):
        in_wav = _write_stereo(tmp_path / f"in_{int(dur)}s.wav", _make_club_beat(dur, sr=48000))
        out_wav = tmp_path / f"ext_{int(dur)}s.wav"
        res = build_dj_extended_club_mix(in_wav, out_wav, bpm=132.0)
        assert res.output_path.is_file()
        assert res.total_duration_sec > dur + 40.0
        assert len(res.hotcues) == 5
        assert audit_audio_integrity(out_wav).passed is True


def test_critics_reward_clap2_and_runner_pre_upload_gate_block_white_noise(
    tmp_path: Path,
) -> None:
    noise_wav = _write_stereo(tmp_path / "noise_master.wav", _make_white_noise(6.0))
    noise_dsp = analyze_track(noise_wav)

    # 1. SpectralAnchorCLAP2Scorer returns (0.0, 0.0) on white noise
    scorer = SpectralAnchorCLAP2Scorer()
    a_sim, t_sim = scorer.score(
        noise_wav, anchor_audio_path=None, text_prompt="UK garage club master", model_id="clap2-l"
    )
    assert a_sim == 0.0
    assert t_sim == 0.0

    # 2. CalibratedThreeGateCritic hard-fails Gate 1 on white noise
    from uuid import uuid4

    manifest = TrackManifest(
        track_id=uuid4(),
        source_drive_file_id="drive-test",
        source_sha256="a" * 64,
        original_filename="noise_master.wav",
        staging_b2_key="staging/noise_master.wav",
        duration_sec=6.0,
        rights_attestation_confirmed=True,
        is_private_unreleased=True,
        target_genre="uk_garage",
    )
    safe_dsp = DSPAnalysisReport(
        bpm=132.0,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.4545, 0.9091, 1.3636],
        key_camelot="8A",
        key_musical="A minor",
        integrated_lufs=-8.5,
        true_peak_dbtp=-1.2,
        crest_factor_db=7.5,
        sub_mono_correlation_120hz=0.96,
        swing_ratio_pct=58.0,
        structural_segments=[],
    )
    critic = CalibratedThreeGateCritic(clap2_scorer=scorer, gemini_critic=None)
    verdict = critic.evaluate(
        noise_wav, safe_dsp, manifest, target_bpm=132.0, text_prompt="uk garage"
    )
    assert verdict.dsp_hard_pass is False
    assert verdict.accepted is False
    assert any("audio_integrity_failed" in f for f in verdict.dsp_failures)

    # 3. evaluate_three_pillar_reward clamps composite <= 1.0 and flags static
    rew = evaluate_three_pillar_reward(noise_wav, target_genre="uk_garage", dsp_report=noise_dsp)
    assert rew.composite_reward_score <= 1.0
    assert "static_or_white_noise" in rew.artifact_flags

    # 4. compute_ai_tell_audit & evaluate_adversarial_critique reject static
    ai_tell = compute_ai_tell_audit(noise_wav, dsp_report=noise_dsp)
    assert ai_tell.human_authenticity_score <= 1.0
    assert "static_or_white_noise" in ai_tell.ai_tell_flags

    adv = evaluate_adversarial_critic(
        candidate_audio_path=noise_wav,
        target_genre="uk_garage",
        dsp_report=safe_dsp,
        is_private_unreleased=True,
    )
    assert adv.passed is False
    assert "static_or_white_noise" in adv.hard_red_flags
    assert "audio_integrity_failed" in adv.hard_red_flags

    # 5. runner.py hard pre-upload gate aborts with AudioIntegrityGateError & ZERO Drive upload
    drive_uploads: list[str] = []

    class _FakeDrive:
        def upload_master(self, *_args: Any, **_kwargs: Any) -> Any:
            drive_uploads.append("uploaded")
            return types.SimpleNamespace(
                file_id="bad",
                name="bad.aiff",
                mime_type="audio/aiff",
                size_bytes=100,
                web_view_link="https://example.com",
            )

        def upload_output(self, *_args: Any, **_kwargs: Any) -> Any:
            return self.upload_master()

        def list_audio_files(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            return []

        def close(self) -> None:
            return None

    class _FakeB2:
        provider = "b2"

        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {}
            self.config = types.SimpleNamespace(
                endpoint_url="https://s3.us-west-004.backblazeb2.com",
                bucket_name="bucket",
                access_key_id="k",
                secret_access_key="s",
                region_name="us-west-004",
                provider="b2",
            )

        def upload_file(self, local_path: Path, key: str, **_kwargs: Any) -> str:
            self.objects[key] = Path(local_path).read_bytes()
            return key

        def download_file(self, key: str, local_path: Path) -> Path:
            Path(local_path).parent.mkdir(parents=True, exist_ok=True)
            Path(local_path).write_bytes(self.objects[key])
            return Path(local_path)

    class _FakeStore:
        def __init__(self) -> None:
            self.tickets: list[Any] = []

        def apply_schema(self) -> None:
            return None

        def seed_genre_recipes(self, _recipes: Any = None) -> int:
            return 0

        def upsert_genre_recipe(self, recipe: Any) -> Any:
            return recipe

        def upsert_track_manifest(self, manifest: Any) -> Any:
            return manifest

        def upsert_dsp_report(self, report: Any) -> Any:
            return report

        def upsert_job_ticket(self, ticket: Any) -> Any:
            self.tickets.append(ticket)
            return ticket

        def acquire_job_lease(self, _job_id: Any, *, owner: str, ttl_seconds: int = 900) -> Any:
            _ = (owner, ttl_seconds)
            return self.tickets[-1] if self.tickets else None

        def release_job_lease(self, _job_id: Any, *, owner: str) -> None:
            _ = owner
            return None

        def acquire_lease(self, *_args: Any, **_kwargs: Any) -> Any:
            return self.tickets[-1] if self.tickets else True

        def release_lease(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def list_recipes(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def get_genre_recipes(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def query_similar_recipes(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def record_reward_event(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def record_critic_reward(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def log_critic_reward(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def list_recent_rewards(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def close(self) -> None:
            return None

    fake_b2 = _FakeB2()

    def _static_modal_synth(**kwargs: Any) -> dict[str, Any]:
        out_key = str(kwargs["b2_output_key"])
        fake_b2.objects[out_key] = noise_wav.read_bytes()
        return {
            "status": "completed",
            "b2_output_key": out_key,
            "compute_tier": "modal_l4",
            "engine_used": "ace_step_15_xl_sft",
            "gpu_type": "L4",
            "model_mode": "ace_step_15_xl_sft_gpu",
            "checkpoint": modal_worker_mod.MODAL_ACE_STEP_XL_SFT_REPO,
            "is_fallback": False,
            "estimated_cost_usd": 0.02,
            "elapsed_sec": 1.0,
        }

    with pytest.raises(AudioIntegrityGateError, match="Blocked Google Drive upload"):
        run_cli_orchestration(
            filename="",
            genre="uk_garage",
            rights_confirmed=True,
            private_unreleased=True,
            engine="ace_step_15_xl_sft",
            creative_prompt="Dark 132 BPM UKG dubplate",
            club_humanizer=False,
            dj_extended_mix=False,
            summary_path=tmp_path / "SUMMARY.md",
            latest_status_path=tmp_path / "latest_status.json",
            run_history_path=tmp_path / "run_history.json",
            palettes_json_path=tmp_path / "palettes.json",
            drive_client=_FakeDrive(),  # type: ignore[arg-type]
            b2_client=fake_b2,  # type: ignore[arg-type]
            hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
            modal_synth_invoker=_static_modal_synth,
            env={
                "GDRIVE_CLIENT_ID": "id",
                "GDRIVE_CLIENT_SECRET": "sec",
                "GDRIVE_REFRESH_TOKEN": "tok",
                "B2_ENDPOINT_URL": "https://b2.example.com",
                "B2_BUCKET_NAME": "bucket",
                "B2_KEY_ID": "key",
                "B2_APP_KEY": "app",
                "NEON_DATABASE_URL": "postgres://user:pass@host/db",
                "MODAL_TOKEN_ID": "mtid",
                "MODAL_TOKEN_SECRET": "mtsec",
            },
        )
    assert drive_uploads == []
