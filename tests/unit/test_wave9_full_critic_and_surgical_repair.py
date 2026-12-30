"""Wave 9 unit tests: Full-Track 210s Gemini Critic, surgical repair, and Jukebox VRAM guards."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from packages.contracts import SynthesisRequest
from packages.orchestrator.adversarial_critic import (
    ADVERSARIAL_CRITIC_JSON_SCHEMA,
    CRITIC_PREVIEW_BITRATE,
    CRITIC_PREVIEW_MAX_SEC,
    AdversarialCritique,
    CriticMutations,
    _prepare_upload_audio_path,
    evaluate_adversarial_critic,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.workers import modal_worker


def _make_club_wav(
    path: Path,
    *,
    duration_sec: float = 20.0,
    sr: int = 48000,
    dip_window: tuple[float, float] | None = None,
) -> Path:
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Punchy 132 BPM pulse + harmonic chord so DSP integrity passes cleanly
    beat_hz = 132.0 / 60.0
    env = 0.45 + 0.55 * np.maximum(0.0, np.sin(2.0 * np.pi * beat_hz * t)) ** 4
    sig = (
        0.30 * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 660.0 * t)
    ) * env
    if dip_window is not None:
        s0 = max(0, int(dip_window[0] * sr))
        s1 = min(n, int(dip_window[1] * sr))
        sig[s0:s1] *= 0.12
    stereo = np.column_stack([sig, sig * 0.96]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def test_prepare_upload_audio_path_uses_210s_96k_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _make_club_wav(tmp_path / "full_track.wav", duration_sec=4.0)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"ID3-fake-mp3-210s")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(
        "packages.orchestrator.adversarial_critic.shutil.which", lambda _name: "/usr/bin/ffmpeg"
    )
    monkeypatch.setattr("packages.orchestrator.adversarial_critic.subprocess.run", _fake_run)

    preview_path, mime = _prepare_upload_audio_path(wav, out_dir)
    assert mime == "audio/mpeg"
    assert preview_path.is_file()
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == str(CRITIC_PREVIEW_MAX_SEC) == "210"
    assert "-b:a" in cmd and cmd[cmd.index("-b:a") + 1] == CRITIC_PREVIEW_BITRATE == "96k"


def test_critic_weak_section_end_sec_offline_and_gemini_roundtrip(tmp_path: Path) -> None:
    # 1. Schema keeps MuseCritic first and exposes optional weak_section_end_sec & retake_end_sec
    assert "weak_section_end_sec" in ADVERSARIAL_CRITIC_JSON_SCHEMA["properties"]
    assert (
        "retake_end_sec" in ADVERSARIAL_CRITIC_JSON_SCHEMA["properties"]["mutations"]["properties"]
    )
    assert "weak_section_end_sec" not in ADVERSARIAL_CRITIC_JSON_SCHEMA["required"]

    # 2. Offline critic detects weak dip window and emits weak_section_end_sec
    wav = _make_club_wav(tmp_path / "dip_track.wav", duration_sec=24.0, dip_window=(8.0, 14.0))
    offline = evaluate_adversarial_critic(
        wav,
        target_genre="uk_garage",
        is_private_unreleased=True,
    )
    assert offline.weak_section_start_sec is not None
    assert offline.weak_section_end_sec is not None
    assert offline.weak_section_end_sec > offline.weak_section_start_sec
    serialized = offline.to_dict()
    assert serialized["weak_section_end_sec"] == offline.weak_section_end_sec
    assert "retake_end_sec" in serialized["mutations"]

    # 3. Mocked Gemini critic WITH explicit weak_section_end_sec & retake_end_sec
    prompts_seen: list[str] = []

    class _FakeInteractions:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def create(self, **kwargs: Any) -> Any:
            inp = kwargs.get("input") or []
            if inp and isinstance(inp[0], dict):
                prompts_seen.append(str(inp[0].get("text") or ""))
            return types.SimpleNamespace(output_text=json.dumps(self._payload))

    explicit_payload = {
        "muse_critique_reasoning": {
            "groove_notes": "Tight 2-step pocket.",
            "originality_notes": "Fresh bassline.",
            "artifact_notes": "Clean transients.",
            "arrangement_notes": "Stuck vocal chop loop at 8s-16s.",
            "dj_playability_notes": "Club-ready.",
        },
        "groove_pocket": 8.6,
        "transformation_originality": 8.4,
        "mix_artifact_audit": 8.5,
        "arrangement_energy_arc": 7.2,
        "weak_section_start_sec": 8.0,
        "weak_section_end_sec": 16.0,
        "dj_playability": 8.8,
        "hard_red_flags": [],
        "harsh_verdict": "Localized vocal loop fatigue at 8s-16s.",
        "mutations": {
            "pre_clean_vocals": False,
            "remix_strength": 0.68,
            "retake_at_sec": 8.0,
            "retake_end_sec": 16.0,
            "chain_mrt3_role": None,
            "prompt_addendum": "Break up repetitive vocal chop loop.",
        },
    }
    fake_client_explicit = types.SimpleNamespace(interactions=_FakeInteractions(explicit_payload))
    res_explicit = evaluate_adversarial_critic(
        wav,
        target_genre="uk_garage",
        is_private_unreleased=False,
        gemini_client=fake_client_explicit,
    )
    assert res_explicit.scorer_source == "gemini_3_5_flash_lite"
    assert res_explicit.weak_section_start_sec == pytest.approx(8.0)
    assert res_explicit.weak_section_end_sec == pytest.approx(16.0)
    assert res_explicit.mutations.retake_at_sec == pytest.approx(8.0)
    assert res_explicit.mutations.retake_end_sec == pytest.approx(16.0)
    assert prompts_seen and "210 seconds" in prompts_seen[0]

    # 4. Mocked Gemini critic WITHOUT new fields still parses cleanly and derives end window
    legacy_payload = {
        **explicit_payload,
        "mutations": {
            "pre_clean_vocals": False,
            "remix_strength": 0.68,
            "retake_at_sec": 8.0,
            "chain_mrt3_role": None,
            "prompt_addendum": "Fix breakdown.",
        },
    }
    legacy_payload.pop("weak_section_end_sec")
    fake_client_legacy = types.SimpleNamespace(interactions=_FakeInteractions(legacy_payload))
    res_legacy = evaluate_adversarial_critic(
        wav,
        target_genre="uk_garage",
        is_private_unreleased=False,
        gemini_client=fake_client_legacy,
    )
    assert res_legacy.weak_section_start_sec == pytest.approx(8.0)
    assert res_legacy.weak_section_end_sec is not None
    assert res_legacy.weak_section_end_sec > 8.0
    assert res_legacy.mutations.retake_end_sec is not None
    assert res_legacy.mutations.retake_end_sec > 8.0


def test_flash_cli_replace_and_fallback_to_retake(tmp_path: Path) -> None:
    src = _make_club_wav(tmp_path / "src.wav", duration_sec=4.0)
    model_dir = tmp_path / "flash_model"
    model_dir.mkdir()

    # Case A: `acemusic replace --from --to` succeeds
    out_a = tmp_path / "out_a" / "repaired.wav"
    out_a.parent.mkdir(parents=True)
    cmds_a: list[list[str]] = []

    def _run_replace_ok(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmds_a.append(list(cmd))
        sub = cmd[1] if len(cmd) > 1 else ""
        if sub == "upload":
            return subprocess.CompletedProcess(cmd, 0, stdout='{"id": "song1234"}', stderr="")
        if sub == "replace":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    ok, err, mode, _ckpt = modal_worker._run_acemusic_flash_cli(
        acemusic_bin="acemusic",
        model_dir=model_dir,
        source_wav_path=src,
        output_wav_path=out_a,
        prompt="Tight UKG club groove",
        duration_sec=120.0,
        checkpoint_id="ACE-Music/ACE-Music-V1-Flash",
        conditioning={"lyrics": "[Drop]\nHold tight"},
        retake_at_sec=96.0,
        retake_end_sec=112.0,
        run_cmd=_run_replace_ok,
    )
    assert ok is True
    assert err is None
    assert mode == "ace_music_v1_flash_replace_gpu"
    replace_cmds = [c for c in cmds_a if len(c) > 1 and c[1] == "replace"]
    assert len(replace_cmds) == 1
    assert (
        "--from" in replace_cmds[0] and replace_cmds[0][replace_cmds[0].index("--from") + 1] == "96"
    )
    assert "--to" in replace_cmds[0] and replace_cmds[0][replace_cmds[0].index("--to") + 1] == "112"
    assert "--lyrics-file" in replace_cmds[0]

    # Case B: `acemusic replace` returns unknown subcommand -> falls back cleanly to `retake`
    out_b = tmp_path / "out_b" / "retaken.wav"
    out_b.parent.mkdir(parents=True)
    cmds_b: list[list[str]] = []

    def _run_replace_unknown(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmds_b.append(list(cmd))
        sub = cmd[1] if len(cmd) > 1 else ""
        if sub == "upload":
            return subprocess.CompletedProcess(cmd, 0, stdout='{"id": "song5678"}', stderr="")
        if sub == "replace":
            return subprocess.CompletedProcess(
                cmd, 2, stdout="", stderr="error: unrecognized subcommand 'replace'"
            )
        if sub == "retake":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    ok_b, err_b, mode_b, _ = modal_worker._run_acemusic_flash_cli(
        acemusic_bin="acemusic",
        model_dir=model_dir,
        source_wav_path=src,
        output_wav_path=out_b,
        prompt="Tight UKG club groove",
        duration_sec=120.0,
        checkpoint_id="ACE-Music/ACE-Music-V1-Flash",
        conditioning={},
        retake_at_sec=96.0,
        retake_end_sec=112.0,
        run_cmd=_run_replace_unknown,
    )
    assert ok_b is True
    assert err_b is None
    assert mode_b == "ace_music_v1_flash_gpu"
    assert any(len(c) > 1 and c[1] == "retake" for c in cmds_b)


def test_try_run_flash_surgical_repair_falls_back_to_mit_xl_sft_repaint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "models_cache"
    flash_dir = cache_dir / "ace-music-v1-flash"
    sft_dir = cache_dir / "acestep-v15-xl-sft"
    flash_dir.mkdir(parents=True)
    sft_dir.mkdir(parents=True)
    (flash_dir / "config.json").write_text("{}", encoding="utf-8")
    (sft_dir / "config.json").write_text("{}", encoding="utf-8")

    src = _make_club_wav(tmp_path / "src.wav", duration_sec=4.0)
    out = tmp_path / "repaired.wav"

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(modal_worker.shutil, "which", lambda _name: "/usr/local/bin/acemusic")

    monkeypatch.setattr(
        modal_worker,
        "_run_acemusic_flash_cli",
        lambda **_kwargs: (
            False,
            "acemusic_encode_exit_1:audio-encoder_not_installed",
            "dsp_ace_music_v1_flash_fallback",
            modal_worker.MODAL_ACE_MUSIC_FLASH_REPO,
        ),
    )

    repaint_calls: list[dict[str, Any]] = []

    def _fake_v15_handler(**kwargs: Any) -> tuple[bool, str | None, str, str]:
        repaint_calls.append(dict(kwargs))
        Path(kwargs["output_wav_path"]).write_bytes(src.read_bytes())
        return (
            True,
            None,
            "ace_step_15_xl_sft_a2a_routed",
            modal_worker.MODAL_ACE_STEP_XL_SFT_REPO,
        )

    monkeypatch.setattr(modal_worker, "_run_acestep_v15_handler", _fake_v15_handler)

    req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="repaint",
        stage="full_render",
        duration_sec=120.0,
        cover_strength=0.65,
    )
    ok, err, mode, ckpt = modal_worker._try_run_ace_step_15_xl_gpu(
        req,
        source_wav_path=src,
        output_wav_path=out,
        conditioning={"text_prompt": "UKG club repair", "retake_end_sec": 116.0},
        cache_dir=cache_dir,
        resolved_engine="ace_music_v1_flash",
        retake_at_sec=100.0,
    )
    assert ok is True
    assert err is None
    assert mode == "ace_step_15_xl_sft_a2a_routed"
    assert ckpt == modal_worker.MODAL_ACE_STEP_XL_SFT_REPO
    assert len(repaint_calls) == 1
    assert repaint_calls[0]["effective_engine"] == "ace_step_15_xl_sft"
    assert repaint_calls[0]["retake_at_sec"] == pytest.approx(100.0)
    assert repaint_calls[0]["repaint_end_sec"] == pytest.approx(116.0)


def test_jukebox_handler_sequential_vram_safe_and_wall_clock_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    jukebox_dir = cache_dir / "humaneness-jukebox-1.2"
    (jukebox_dir / "dit").mkdir(parents=True)
    (jukebox_dir / "dit" / "dit_full_bf16.pt").write_bytes(b"fake-dit")

    base_xl_dir = cache_dir / "acestep-v15-xl-turbo"
    base_xl_dir.mkdir(parents=True)
    (base_xl_dir / "config.json").write_text('{"is_turbo": true}', encoding="utf-8")

    core_dir = cache_dir / "acestep-v15-core"
    (core_dir / "vae").mkdir(parents=True)
    (core_dir / "Qwen3-Embedding-0.6B").mkdir(parents=True)

    cand_wav_src = _make_club_wav(tmp_path / "cand_src.wav", duration_sec=4.0)
    out_wav = tmp_path / "jukebox_out.wav"

    batch_sizes_seen: list[int] = []
    lm_num_cands_seen: list[int] = []
    clock = [0.0]

    class _FakeHandler:
        def initialize_service(self, **_kwargs: Any) -> tuple[str, bool]:
            return "ok", True

    class _FakeParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.batch_size = int(kwargs.get("batch_size", 1))

    def _fake_generate(
        _handler: Any,
        _lm: Any,
        _params: Any,
        gen_cfg: _FakeConfig,
        save_dir: str = "",
    ) -> Any:
        batch_sizes_seen.append(gen_cfg.batch_size)
        # Advance synthetic wall clock by 12s per candidate so 20s wall budget stops early
        clock[0] += 12.0
        dest = Path(save_dir) / "sample.wav"
        dest.write_bytes(cand_wav_src.read_bytes())
        return types.SimpleNamespace(success=True, audios=[{"path": str(dest)}])

    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("acestep")
    monkeypatch.setitem(sys.modules, "acestep", fake_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    monkeypatch.setattr(modal_worker, "_ensure_acestep_v15_core_components", lambda _c: core_dir)
    monkeypatch.setattr(modal_worker, "_apply_jukebox_12_dit_overlay", lambda _h, _p: None)
    monkeypatch.setattr(
        modal_worker, "_reinitialize_acestep_v15_nonpersistent_buffers", lambda _h: None
    )
    monkeypatch.setattr(
        modal_worker,
        "_generate_5hz_lm_audio_codes",
        lambda **kwargs: lm_num_cands_seen.append(int(kwargs["num_candidates"])) or ["c0", "c1"],
    )
    monkeypatch.setattr(
        modal_worker, "_score_candidates_via_modal_clap2_batch", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(modal_worker.time, "monotonic", lambda: clock[0])

    outcome = modal_worker._run_acestep_v15_handler(
        model_dir=jukebox_dir,
        cache_dir=cache_dir,
        source_wav_path=tmp_path / "missing.wav",
        output_wav_path=out_wav,
        prompt="Bassline club cut 136 BPM",
        duration_sec=60.0,  # < 90s to prove is_jukebox_overlay forces sequential VRAM-safe mode
        checkpoint_id=modal_worker.MODAL_HUMANENESS_JUKEBOX_12_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"num_candidates": 4, "quality_mode": "studio", "acestep_max_wall_sec": 20.0},
        effective_engine="humaneness_jukebox_12",
    )
    assert outcome is not None
    ok, err, mode, _ckpt = outcome
    assert ok is True
    assert err is None
    assert mode == "humaneness_jukebox_12_gpu"
    assert lm_num_cands_seen == [2]
    # Sequential batch_size=1 AND stopped early after 2 candidates (24s >= 20s * 0.72)
    assert batch_sizes_seen == [1, 1]


def test_autopilot_schedules_surgical_repair_and_clears_on_blocking_flags(tmp_path: Path) -> None:
    audio_file = _make_club_wav(tmp_path / "cand.wav", duration_sec=4.0)
    seen_params: list[dict[str, Any]] = []

    def _exec(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_params.append(dict(params))
        return AttemptRunOutcome(
            job_id=f"job-{params['attempt']}",
            audio_path=audio_file,
            mp3_path=audio_file,
            estimated_cost_usd=0.08,
            engine_used="ace_music_v1_flash",
            model_mode="ace_music_v1_flash_gpu",
            synth_b2_key=f"synth/attempt-{params['attempt']}.wav",
        )

    def _critic(_outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        att = int(params["attempt"])
        if att == 1:
            # High-scoring localized defect -> MUST trigger surgical repair on Attempt 2
            return AdversarialCritique(
                groove_pocket=8.8,
                transformation_originality=8.5,
                mix_artifact_audit=8.4,
                arrangement_energy_arc=7.1,
                weak_section_start_sec=104.0,
                weak_section_end_sec=120.0,
                dj_playability=8.6,
                overall_score=8.1,
                pass_threshold=8.5,
                passed=False,
                hard_red_flags=(),
                harsh_verdict="Stuck vocal chop loop at 104s-120s.",
                mutations=CriticMutations(
                    pre_clean_vocals=False,
                    remix_strength=0.68,
                    retake_at_sec=104.0,
                    retake_end_sec=120.0,
                    prompt_addendum="Replace repetitive chop loop at 104s-120s.",
                ),
            )
        if att == 2:
            # Blocking hard_red_flag -> MUST clear surgical_source_b2_key for Attempt 3
            return AdversarialCritique(
                groove_pocket=5.0,
                transformation_originality=4.0,
                mix_artifact_audit=5.0,
                arrangement_energy_arc=6.0,
                weak_section_start_sec=40.0,
                weak_section_end_sec=56.0,
                dj_playability=5.0,
                overall_score=7.6,
                pass_threshold=8.5,
                passed=False,
                hard_red_flags=("timid_remix",),
                harsh_verdict="Timid remix; restart fresh.",
                mutations=CriticMutations(
                    pre_clean_vocals=False,
                    remix_strength=0.82,
                    retake_at_sec=40.0,
                    retake_end_sec=56.0,
                    prompt_addendum="Push bolder transformation.",
                ),
            )
        return AdversarialCritique(
            groove_pocket=9.0,
            transformation_originality=8.8,
            mix_artifact_audit=8.9,
            arrangement_energy_arc=8.7,
            dj_playability=9.0,
            overall_score=8.9,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="Club winner.",
            mutations=CriticMutations(),
        )

    cfg = AutopilotSessionConfig(
        filenames=(),
        target_genre="uk_garage",
        engine="ace_music_v1_flash",
        target_tracks=1,
        max_attempts=3,
        pass_score_threshold=8.5,
        session_budget_cap_usd=1.0,
        strict_neural=True,
        rights_attestation_confirmed=True,
        is_private_unreleased=True,
        summary_path=tmp_path / "SUMMARY.md",
        digest_path=tmp_path / "digest.json",
        latest_status_path=tmp_path / "latest.json",
        run_history_path=tmp_path / "history.json",
        taste_memory_path=tmp_path / "taste.json",
    )
    res = run_autopilot_session(cfg, attempt_executor=_exec, critic_evaluator=_critic)
    assert res.status == "completed"
    assert len(seen_params) == 3

    # Attempt 1 starts fresh
    assert seen_params[0]["surgical_source_b2_key"] == ""
    assert seen_params[0]["retake_at_sec"] is None
    assert seen_params[0]["retake_end_sec"] is None

    # Attempt 2 receives surgical repair window + Attempt 1's synth_b2_key
    assert seen_params[1]["surgical_source_b2_key"] == "synth/attempt-1.wav"
    assert seen_params[1]["retake_at_sec"] == pytest.approx(104.0)
    assert seen_params[1]["retake_end_sec"] == pytest.approx(120.0)
    att1_log = res.digest["tracks"][0]["attempts"][0]
    assert att1_log["surgical_repair_next"] == {"from_sec": 104.0, "to_sec": 120.0}

    # Attempt 3 clears surgical_source_b2_key because Attempt 2 had `timid_remix`
    assert seen_params[2]["surgical_source_b2_key"] == ""
