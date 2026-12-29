"""Unit tests for Frontier Music Quality Upgrade:
- Gemini Songwriter & Producer Prompt Translator (`songwriter_planner.py`)
- ACE-Music V1 Flash v0.4.3 CLI (`--lyrics-file`, `--plan`, `--seed`, Best-of-N, integrity retry,
  license-gated private-prep `--style`/`--hissyfilter`)
- MIT ScragVAE auto-activation & warmup target
- Native Google Lyria 4 & Lyria 3.5 backend (`lyria_backend.py`)
- Runner prompt hygiene (zero DSP spec jargon in `text_prompt`), engine step resolution, and
  auto-`stem_fission_large` when `dj_extended_mix=True`
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import packages.workers.modal_worker as modal_worker_mod
from packages.mcp_neural_synth import (
    LyriaBillingRequiredError,
    synthesize_with_lyria,
)
from packages.orchestrator.runner import (
    SYNTH_ENGINE_CHOICES,
    _resolve_engine_inference_steps,
    resolve_contract_synthesis_engine,
    run_cli_orchestration,
)
from packages.orchestrator.songwriter_planner import (
    GENRE_ANTI_CHEESE_NEGATIVES,
    plan_song_blueprint,
    scrub_artist_names_to_sonic_physics,
)


def _write_clean_club_wav(path: Path, *, duration_sec: float = 4.0, sr: int = 48000) -> Path:
    """Write a clean stereo 48 kHz musical sine+sub WAV that passes audit_audio_integrity."""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # 132 BPM kick envelope + 55 Hz mono sub + 220/330 Hz warm chord motion
    beat = (t * (132.0 / 60.0)) % 1.0
    kick_env = np.exp(-beat * 18.0)
    sub = 0.28 * np.sin(2.0 * np.pi * 55.0 * t)
    chord_l = 0.14 * np.sin(2.0 * np.pi * 220.0 * t) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 0.5 * t))
    chord_r = 0.14 * np.sin(2.0 * np.pi * 261.63 * t) * (0.6 + 0.4 * np.cos(2.0 * np.pi * 0.5 * t))
    kick = 0.30 * np.sin(2.0 * np.pi * (90.0 * np.exp(-beat * 14.0) + 45.0) * t) * kick_env
    left = np.clip(sub + kick + chord_l, -0.85, 0.85)
    right = np.clip(sub + kick + chord_r, -0.85, 0.85)
    stereo = np.stack([left, right], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def _write_static_noise_wav(path: Path, *, duration_sec: float = 4.0, sr: int = 48000) -> Path:
    """Write full-scale white noise that MUST fail audit_audio_integrity."""
    rng = np.random.default_rng(7)
    noise = rng.uniform(-0.98, 0.98, size=(int(sr * duration_sec), 2)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), noise, sr, subtype="PCM_16")
    return path


def test_songwriter_planner_offline_scrubs_artists_strips_dsp_jargon_and_builds_plan_yaml() -> None:
    plan = plan_song_blueprint(
        creative_prompt=(
            "Dark London UK garage banger like Sammy Virji and Interplanetary Criminal "
            "with chopped UK female vocal hook, Target loudness: -8.5 LUFS, Camelot 8A, "
            "mono sub <120 Hz, 16-bar club drop preview"
        ),
        target_genre="uk_garage",
        bpm=132.0,
        key_musical="A minor",
        duration_sec=120.0,
        is_private_unreleased=True,
        env={},
    )
    assert plan.source == "deterministic_genre_blueprint"
    assert plan.is_instrumental is False
    assert len(plan.producer_caption) <= 420
    low_cap = plan.producer_caption.lower()
    for banned in (
        "sammy virji",
        "interplanetary criminal",
        "lufs",
        "camelot",
        "120 hz",
        "16-bar club drop preview",
    ):
        assert banned not in low_cap
    assert "[Intro -" in plan.lyrics_with_tags
    assert "[Drop 1 -" in plan.lyrics_with_tags
    assert "brass horns" in plan.negative_prompt.lower()
    assert "saxophone" in plan.negative_prompt.lower()
    assert "80s disco" in plan.negative_prompt.lower()

    yaml_text = plan.to_flash_plan_yaml()
    lines = [ln for ln in yaml_text.strip().splitlines() if ln.strip()]
    assert any(ln == "bpm: 132" for ln in lines)
    assert any(ln == "keyscale: A minor" for ln in lines)
    assert any(ln == "language: en" for ln in lines)
    assert any(ln == "timesignature: 4" for ln in lines)
    assert any(ln.startswith("caption: ") for ln in lines)
    # Single-line field: value format (no multi-line wrapped caption lines)
    assert all(": " in ln for ln in lines)


def test_songwriter_planner_instrumental_mode_and_gemini_json_integration() -> None:
    inst_plan = plan_song_blueprint(
        creative_prompt="Dark 134 BPM instrumental dub mix UK garage roller, no vocals",
        target_genre="uk_garage",
        bpm=134.0,
        key_musical="F minor",
        is_private_unreleased=True,
        env={},
    )
    assert inst_plan.is_instrumental is True
    assert inst_plan.language == "instrumental"
    assert "[Intro -" in inst_plan.lyrics_with_tags
    # Instrumental plan omits `language:` line for Flash `--plan`
    assert "language:" not in inst_plan.to_flash_plan_yaml()

    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            assert kwargs["model"] == "gemini-helium"
            payload = {
                "producer_caption": (
                    "Dark underground London UK garage like Sammy Virji, skippy 2-step drums, "
                    "warped FM wobble bass, moody Rhodes chords, dry chopped female vocal hook, "
                    "-8.9 LUFS"
                ),
                "lyrics_with_tags": (
                    "[Intro - Swung Hats, Rhodes]\n\n"
                    "[Drop 1 - Full 2-Step, Warped Bass]\n"
                    "Hold tight in the basement heat\n(Feel the bass)"
                ),
                "is_instrumental": False,
                "bpm": 132,
                "keyscale": "A minor",
                "negative_prompt": "trumpet, cheesy sax",
            }
            return types.SimpleNamespace(text=json.dumps(payload))

    fake_client = types.SimpleNamespace(models=_FakeModels())
    gem_plan = plan_song_blueprint(
        creative_prompt="Sammy Virji dark UKG vocal banger",
        target_genre="uk_garage",
        bpm=132.0,
        key_musical="A minor",
        is_private_unreleased=False,
        gemini_client=fake_client,
    )
    assert gem_plan.source == "gemini_songwriter"
    assert "sammy virji" not in gem_plan.producer_caption.lower()
    assert "lufs" not in gem_plan.producer_caption.lower()
    assert "Hold tight in the basement heat" in gem_plan.lyrics_with_tags
    assert "brass horns" in gem_plan.negative_prompt.lower()
    assert "cheesy sax" in gem_plan.negative_prompt.lower()
    assert "sammy virji" not in scrub_artist_names_to_sonic_physics("like Sammy Virji").lower()
    assert "brass horns" in GENRE_ANTI_CHEESE_NEGATIVES["uk_garage"].lower()


def test_acemusic_flash_cli_lyrics_plan_best_of_n_integrity_retry_and_license_gate(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "ace-music-v1-flash"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    src_wav = tmp_path / "missing.wav"
    ref_wav = _write_clean_club_wav(tmp_path / "ref_club.wav", duration_sec=3.0)

    # 1. Commercial Best-of-2 run: verifies --lyrics-file, --plan, --seed, --whole-song,
    #    ranking, and that --style/--hissyfilter are NEVER emitted without private-prep flag.
    seen_cmds: list[list[str]] = []
    call_num = {"run": 0}

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        seen_cmds.append(list(cmd))
        sub = cmd[1] if len(cmd) > 1 else ""
        if sub == "run":
            call_num["run"] += 1
            out_path = Path(cmd[cmd.index("-o") + 1])
            # Candidate 1 is pure white noise (should be rejected by integrity gate!),
            # Candidate 2 is clean club audio (must be selected!).
            if call_num["run"] == 1:
                _write_static_noise_wav(out_path, duration_sec=3.0)
            else:
                _write_clean_club_wav(out_path, duration_sec=3.0)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    out_wav = tmp_path / "out_best2" / "flash_best.wav"
    out_wav.parent.mkdir(parents=True)
    rank_out: dict[str, Any] = {}
    ok, reason, mode, ckpt = modal_worker_mod._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        model_dir=model_dir,
        source_wav_path=src_wav,
        output_wav_path=out_wav,
        prompt="Dark London UK garage 2-step club track",
        duration_sec=120.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO,
        conditioning={
            "num_candidates": 2,
            "seed": 100,
            "bpm": 132,
            "key_musical": "A minor",
            "lyrics": "[Intro - Swung Hats]\n\n[Drop 1 - Wobble Bass]\nHold tight tonight",
            "flash_plan_yaml": (
                "bpm: 132\n"
                "caption: Dark UK garage\n"
                "duration: 120\n"
                "keyscale: A minor\n"
                "language: en\n"
                "timesignature: 4\n"
            ),
            "allow_noncommercial_private_prep": False,
        },
        reference_wav_path=ref_wav,
        ranking_out=rank_out,
        run_cmd=_fake_runner,
    )
    assert ok is True
    assert reason is None
    assert mode == "ace_music_v1_flash_gpu"
    assert ckpt == modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO
    assert out_wav.is_file()
    run_cmds = [c for c in seen_cmds if len(c) > 1 and c[1] == "run"]
    assert len(run_cmds) == 2
    for rc in run_cmds:
        assert "--lyrics-file" in rc
        assert "--plan" in rc
        assert "--seed" in rc
        assert "--whole-song" in rc
        assert "--style" not in rc
        assert "--hissyfilter" not in rc
        assert "--sheetsage2" not in rc
        assert "--audio-encoder" not in rc
    seed0 = run_cmds[0][run_cmds[0].index("--seed") + 1]
    seed1 = run_cmds[1][run_cmds[1].index("--seed") + 1]
    assert seed0 != seed1

    # 2. Private-prep gate: ONLY when allow_noncommercial_private_prep=True AND encoder cached
    (model_dir / "audio-encoder").mkdir(parents=True)
    (model_dir / "audio-encoder" / "hissyfilter.safetensors").write_bytes(b"weights")
    seen_nc: list[list[str]] = []

    def _fake_runner_nc(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        seen_nc.append(list(cmd))
        if len(cmd) > 1 and cmd[1] == "run":
            out_path = Path(cmd[cmd.index("-o") + 1])
            _write_clean_club_wav(out_path, duration_sec=3.0)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    out_nc = tmp_path / "out_nc" / "flash_nc.wav"
    out_nc.parent.mkdir(parents=True)
    ok_nc, _, _, _ = modal_worker_mod._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        model_dir=model_dir,
        source_wav_path=src_wav,
        output_wav_path=out_nc,
        prompt="Dark UK garage private dub",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO,
        conditioning={"allow_noncommercial_private_prep": True, "bpm": 132},
        reference_wav_path=ref_wav,
        run_cmd=_fake_runner_nc,
    )
    assert ok_nc is True
    nc_run_cmd = next(c for c in seen_nc if len(c) > 1 and c[1] == "run")
    assert "--style" in nc_run_cmd
    assert "--style-as" in nc_run_cmd
    assert "--hissyfilter" in nc_run_cmd


def test_acemusic_flash_cli_nanovllm_int8_target_fallback_and_wall_budget(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "ace-music-v1-flash"
    lm_int8_dir = model_dir / "lm-int8"
    lm_int8_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (lm_int8_dir / "config.json").write_text("{}", encoding="utf-8")
    src_wav = tmp_path / "missing.wav"

    # 1. Cached lm-int8/config.json -> nanovllm + --target <lm-int8> and NO --bits flag
    seen_int8: list[list[str]] = []
    seen_envs: list[dict[str, str]] = []

    def _runner_int8(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_int8.append(list(cmd))
        if isinstance(kwargs.get("env"), dict):
            seen_envs.append(dict(kwargs["env"]))
        if len(cmd) > 1 and cmd[1] == "run":
            out_path = Path(cmd[cmd.index("-o") + 1])
            _write_clean_club_wav(out_path, duration_sec=3.0)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    out_int8 = tmp_path / "out_int8" / "flash.wav"
    out_int8.parent.mkdir(parents=True)
    rank_int8: dict[str, Any] = {}
    ok_1, reason_1, mode_1, _ = modal_worker_mod._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        model_dir=model_dir,
        source_wav_path=src_wav,
        output_wav_path=out_int8,
        prompt="Dark UK garage 132 BPM",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO,
        conditioning={"bpm": 132},
        ranking_out=rank_int8,
        run_cmd=_runner_int8,
    )
    assert ok_1 is True
    assert reason_1 is None
    assert mode_1 == "ace_music_v1_flash_gpu"
    start_cmd_1 = seen_int8[0]
    assert start_cmd_1[1:3] == ["service", "start"]
    assert "--lm-backend" in start_cmd_1
    assert start_cmd_1[start_cmd_1.index("--lm-backend") + 1] == "nanovllm"
    assert "--target" in start_cmd_1
    assert start_cmd_1[start_cmd_1.index("--target") + 1] == str(lm_int8_dir)
    assert "--bits" not in start_cmd_1
    assert seen_envs and seen_envs[0].get("ACEMUSIC_AUTO_CONFIG") == "0"
    assert seen_envs[0].get("ACEMUSIC_COMPILE") == "0"
    svc_log_env = seen_envs[0].get("ACEMUSIC_SERVICE_LOG", "")
    assert "acemusic_lib" in svc_log_env and svc_log_env.endswith("service.log")
    assert rank_int8.get("flash_lm_backend") == "nanovllm:lm-int8"
    assert isinstance(rank_int8.get("flash_service_start_sec"), float)

    # 2. nanovllm TimeoutExpired -> caught cleanly, falls back to transformers --staged
    seen_fb: list[list[str]] = []

    def _runner_fallback(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_fb.append(list(cmd))
        if cmd[1:3] == ["service", "start"] and "nanovllm" in cmd:
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=int(kwargs.get("timeout") or 120),
                output="",
                stderr="triton compile timeout",
            )
        if len(cmd) > 1 and cmd[1] == "run":
            out_path = Path(cmd[cmd.index("-o") + 1])
            _write_clean_club_wav(out_path, duration_sec=3.0)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    out_fb = tmp_path / "out_fb" / "flash_fb.wav"
    out_fb.parent.mkdir(parents=True)
    rank_fb: dict[str, Any] = {}
    ok_2, reason_2, mode_2, _ = modal_worker_mod._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        model_dir=model_dir,
        source_wav_path=src_wav,
        output_wav_path=out_fb,
        prompt="Dark UK garage 132 BPM",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO,
        conditioning={"bpm": 132},
        ranking_out=rank_fb,
        run_cmd=_runner_fallback,
    )
    assert ok_2 is True
    assert reason_2 is None
    assert mode_2 == "ace_music_v1_flash_gpu"
    start_cmds_2 = [c for c in seen_fb if c[1:3] == ["service", "start"]]
    assert len(start_cmds_2) == 2
    assert "nanovllm" in start_cmds_2[0]
    assert "transformers" in start_cmds_2[1]
    assert "--staged" in start_cmds_2[1]
    assert rank_fb.get("flash_lm_backend") == "transformers:staged"

    # 2b. Dual start failure surfaces service.log tail in returned reason
    def _runner_dual_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        env_map = kwargs.get("env") or {}
        svc_log = env_map.get("ACEMUSIC_SERVICE_LOG")
        if svc_log and cmd[1:3] == ["service", "start"]:
            Path(svc_log).write_text("FATAL: CUDA OOM during decoder init\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    out_fail = tmp_path / "out_fail" / "flash_fail.wav"
    out_fail.parent.mkdir(parents=True)
    ok_fail, reason_fail, mode_fail, _ = modal_worker_mod._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        model_dir=model_dir,
        source_wav_path=src_wav,
        output_wav_path=out_fail,
        prompt="Dark UK garage 132 BPM",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO,
        conditioning={"bpm": 132},
        run_cmd=_runner_dual_fail,
    )
    assert ok_fail is False
    assert mode_fail == "dsp_ace_music_v1_flash_fallback"
    assert reason_fail is not None and "CUDA OOM during decoder init" in reason_fail

    # 3. Wall-clock guard: num_candidates=3 with flash_max_wall_sec=0.0 stops after 1 valid take
    seen_wall: list[list[str]] = []

    def _runner_wall(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        seen_wall.append(list(cmd))
        if len(cmd) > 1 and cmd[1] == "run":
            out_path = Path(cmd[cmd.index("-o") + 1])
            _write_clean_club_wav(out_path, duration_sec=3.0)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    out_wall = tmp_path / "out_wall" / "flash_wall.wav"
    out_wall.parent.mkdir(parents=True)
    rank_wall: dict[str, Any] = {}
    ok_3, reason_3, mode_3, _ = modal_worker_mod._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        model_dir=model_dir,
        source_wav_path=src_wav,
        output_wav_path=out_wall,
        prompt="Dark UK garage 132 BPM",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_MUSIC_FLASH_REPO,
        conditioning={"bpm": 132, "num_candidates": 3, "flash_max_wall_sec": 0.0},
        ranking_out=rank_wall,
        run_cmd=_runner_wall,
    )
    assert ok_3 is True
    assert reason_3 is None
    assert mode_3 == "ace_music_v1_flash_gpu"
    wall_runs = [c for c in seen_wall if len(c) > 1 and c[1] == "run"]
    assert len(wall_runs) == 1
    assert rank_wall.get("num_candidates") == 1
    assert rank_wall.get("flash_lm_backend") == "nanovllm:lm-int8"


def test_modal_synth_image_trailing_gcc_layer_preserves_cached_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_ops: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeImg:
        def apt_install(self, *args: Any, **_kwargs: Any) -> _FakeImg:
            recorded_ops.append(("apt_install", args))
            return self

        def pip_install(self, *args: Any, **_kwargs: Any) -> _FakeImg:
            recorded_ops.append(("pip_install", args))
            return self

        def run_commands(self, *args: Any, **_kwargs: Any) -> _FakeImg:
            recorded_ops.append(("run_commands", args))
            return self

        def add_local_python_source(self, *args: Any, **_kwargs: Any) -> _FakeImg:
            recorded_ops.append(("add_local_python_source", args))
            return self

        def add_local_dir(self, *args: Any, **_kwargs: Any) -> _FakeImg:
            recorded_ops.append(("add_local_dir", args))
            return self

        def add_local_file(self, *args: Any, **_kwargs: Any) -> _FakeImg:
            recorded_ops.append(("add_local_file", args))
            return self

    class _FakeImgCls:
        @staticmethod
        def debian_slim(**_kwargs: Any) -> _FakeImg:
            return _FakeImg()

    class _FakeVolume:
        @staticmethod
        def from_name(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"args": args, "kwargs": kwargs}

    class _FakeModal:
        App = staticmethod(lambda name: {"app_name": name})
        Volume = _FakeVolume
        Image = _FakeImgCls

    monkeypatch.setattr(modal_worker_mod, "modal", _FakeModal)
    modal_worker_mod._build_modal_runtime_objects()

    run_indices = [i for i, (op, _) in enumerate(recorded_ops) if op == "run_commands"]
    local_src_idx = next(
        i for i, (op, _) in enumerate(recorded_ops) if op == "add_local_python_source"
    )
    assert len(run_indices) >= 3
    trailing_run_cmds = " ".join(str(a) for a in recorded_ops[run_indices[-1]][1])
    assert "gcc libc6-dev" in trailing_run_cmds
    assert run_indices[-1] < local_src_idx


def test_scragvae_warmup_inventory_and_handler_symlink_activation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "scragvae" in modal_worker_mod.MODAL_WARMUP_TARGETS
    assert modal_worker_mod.MODAL_ACE_MUSIC_FLASH_RELEASE_TAG == "v0.4.3"

    cache_root = tmp_path / "models_cache"
    downloaded_repos: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, token: str | None) -> None:
        _ = token
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}", encoding="utf-8")
        (dest / "diffusion_pytorch_model.safetensors").write_bytes(b"scrag")
        downloaded_repos.append((repo_id, dest))

    res = modal_worker_mod.execute_modal_warmup_weights(
        target="scragvae",
        cache_dir=cache_root,
        hf_downloader=_fake_dl,
    )
    assert res["warmup_results"]["scragvae"] == "cached"
    assert downloaded_repos[0][0] == modal_worker_mod.MODAL_SCRAGVAE_REPO
    assert res["models"]["scragvae"]["cached"] is True

    # Verify _run_acestep_v15_handler symlinks checkpoints/vae -> core_dir/scragvae
    xl_sft_dir = cache_root / "acestep-v15-xl-sft"
    xl_sft_dir.mkdir(parents=True)
    (xl_sft_dir / "config.json").write_text("{}", encoding="utf-8")
    core_dir = cache_root / "acestep-v15-core"
    (core_dir / "vae").mkdir(parents=True, exist_ok=True)
    (core_dir / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (core_dir / "Qwen3-Embedding-0.6B").mkdir(parents=True, exist_ok=True)
    (core_dir / "Qwen3-Embedding-0.6B" / "config.json").write_text("{}", encoding="utf-8")

    observed: dict[str, Any] = {}

    class _FakeHandler:
        def initialize_service(self, **kwargs: Any) -> tuple[str, bool]:
            proj = Path(kwargs["project_root"])
            vae_link = proj / "checkpoints" / "vae"
            observed["vae_target"] = vae_link.resolve()
            return "ok", True

    class _FakeParams:
        def __init__(self, **kwargs: Any) -> None:
            observed["inference_steps"] = kwargs.get("inference_steps")

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs

    def _fake_generate(handler: Any, llm: Any, params: Any, cfg: Any, save_dir: str) -> Any:
        _ = (handler, llm, params, cfg)
        out_p = _write_clean_club_wav(Path(save_dir) / "cand.wav", duration_sec=3.0)
        return types.SimpleNamespace(success=True, audios=[{"path": str(out_p)}])

    fake_acestep = types.ModuleType("acestep")
    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", fake_acestep)
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    out_wav = tmp_path / "xl_sft_scrag.wav"
    outcome = modal_worker_mod._run_acestep_v15_handler(
        model_dir=xl_sft_dir,
        cache_dir=cache_root,
        source_wav_path=tmp_path / "none.wav",
        output_wav_path=out_wav,
        prompt="Dark UK garage club roller",
        duration_sec=90.0,
        checkpoint_id=modal_worker_mod.MODAL_ACE_STEP_XL_SFT_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"quality_mode": "studio"},
        effective_engine="ace_step_15_xl_sft",
    )
    assert outcome is not None
    assert outcome[0] is True
    assert observed["vae_target"] == (core_dir / "scragvae").resolve()
    assert observed["inference_steps"] == 48


def test_lyria_4_and_35_backend_wav_multiturn_ref_and_paid_tier_error(tmp_path: Path) -> None:
    sample_wav = _write_clean_club_wav(tmp_path / "lyria_mock_src.wav", duration_sec=4.0)
    wav_b64 = base64.b64encode(sample_wav.read_bytes()).decode("ascii")
    captured_calls: list[dict[str, Any]] = []

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            captured_calls.append(dict(kwargs))
            return types.SimpleNamespace(
                id="int-lyria-42",
                outputs=[
                    types.SimpleNamespace(type="text", text="PLAN: 132 BPM A minor UKG"),
                    types.SimpleNamespace(type="audio", data=wav_b64, mime_type="audio/wav"),
                ],
            )

    fake_client = types.SimpleNamespace(interactions=_FakeInteractions())
    out_wav = tmp_path / "lyria_out.wav"
    res = synthesize_with_lyria(
        engine="lyria_4",
        producer_caption="Dark underground London UK garage club banger",
        output_wav_path=out_wav,
        lyrics_with_tags="[Drop 1 - Full 2-Step]\nMidnight pressure",
        is_instrumental=False,
        bpm=132,
        keyscale="A minor",
        duration_sec=120.0,
        reference_instrumental_wav=sample_wav,
        previous_interaction_id="int-prev-01",
        client=fake_client,
    )
    assert res.model_id == "lyria-4"
    assert res.interaction_id == "int-lyria-42"
    assert res.estimated_cost_usd == pytest.approx(0.10)
    assert res.integrity_passed is True
    assert out_wav.is_file()
    assert captured_calls[0]["model"] == "lyria-4"
    assert captured_calls[0]["response_format"] == {"type": "audio", "mime_type": "audio/wav"}
    assert captured_calls[0]["previous_interaction_id"] == "int-prev-01"
    assert isinstance(captured_calls[0]["input"], list)
    assert captured_calls[0]["input"][1]["type"] == "audio"

    # Paid-tier billing error must raise LyriaBillingRequiredError with actionable guidance
    class _BillingErrorInteractions:
        def create(self, **kwargs: Any) -> Any:
            _ = kwargs
            raise RuntimeError("403 PERMISSION_DENIED: lyria-4 is not available on the free tier")

    with pytest.raises(LyriaBillingRequiredError, match=r"Paid-tier Gemini API key"):
        synthesize_with_lyria(
            engine="lyria_4",
            producer_caption="UKG club track",
            output_wav_path=tmp_path / "fail.wav",
            client=types.SimpleNamespace(interactions=_BillingErrorInteractions()),
        )

    assert "lyria_4" in SYNTH_ENGINE_CHOICES
    assert "lyria_35" in SYNTH_ENGINE_CHOICES
    assert resolve_contract_synthesis_engine("lyria_4") == "ace_step_15_xl_sft"
    assert _resolve_engine_inference_steps("ace_step_15_xl_sft", "studio") == 48
    assert _resolve_engine_inference_steps("humaneness_jukebox_12", "studio") == 52
    assert _resolve_engine_inference_steps("ace_step_15_xl", "studio") == 10


def test_runner_clean_caption_xl_sft_48_steps_and_dj_extended_mix_auto_stem_fission(
    tmp_path: Path,
) -> None:
    """Verify runner passes clean producer caption (zero DSP jargon), 48 steps for XL-SFT studio,
    and automatically invokes `stem_fission_large` when `dj_extended_mix=True`."""
    from packages.contracts import GenreRecipe, JobTicket
    from packages.mcp_gdrive_byos import DriveFileEntry

    synth_wav = _write_clean_club_wav(tmp_path / "synth_source.wav", duration_sec=6.0)
    b2_blobs: dict[str, bytes] = {}
    seen_synth_calls: list[dict[str, Any]] = []
    seen_roformer_calls: list[dict[str, Any]] = []

    class _FakeDrive:
        def list_files(self, folder_id: str) -> list[DriveFileEntry]:
            _ = folder_id
            return []

        def upload_file(self, local_path: Path, folder_id: str, **kwargs: Any) -> DriveFileEntry:
            _ = (folder_id, kwargs)
            return DriveFileEntry(
                file_id=f"drv-{local_path.name}",
                name=local_path.name,
                mime_type="audio/mpeg",
                size_bytes=local_path.stat().st_size,
            )

        def upload_output(
            self,
            local_path: Path,
            *,
            output_folder_id: str | None = None,
            remote_name: str | None = None,
            manifest: Any = None,
        ) -> DriveFileEntry:
            _ = (output_folder_id, manifest)
            name = remote_name or local_path.name
            return DriveFileEntry(
                file_id=f"drv-{name}",
                name=name,
                mime_type="audio/aiff" if name.endswith(".aiff") else "audio/mpeg",
                size_bytes=local_path.stat().st_size,
            )

        def get_file_metadata(self, file_id: str) -> DriveFileEntry:
            return DriveFileEntry(file_id=file_id, name="track.wav", mime_type="audio/wav")

        @property
        def config(self) -> Any:
            return types.SimpleNamespace(
                input_folder_id="in",
                output_folder_id="out",
                shortlist_folder_id="short",
                reference_folder_id="ref",
            )

    class _FakeB2:
        provider = "backblaze_b2"
        config = types.SimpleNamespace(
            endpoint_url="https://s3.us-west-004.backblazeb2.com",
            bucket_name="test-bucket",
            access_key_id="k",
            secret_access_key="s",
            region_name="us-west-004",
            provider="backblaze_b2",
        )

        def upload_file(self, local_path: Path, key: str, **kwargs: Any) -> str:
            _ = kwargs
            b2_blobs[key] = local_path.read_bytes()
            return key

        def download_file(self, key: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b2_blobs[key])
            return dest

        def delete_object(self, key: str) -> None:
            b2_blobs.pop(key, None)

        def to_worker_config(self) -> dict[str, str]:
            return {"provider": "backblaze_b2", "bucket": "test"}

    class _FakeStore:
        def apply_schema(self) -> None:
            pass

        def seed_genre_recipes(self) -> None:
            pass

        def upsert_job_ticket(self, ticket: JobTicket) -> JobTicket:
            return ticket

        def acquire_lease(
            self, job_id: Any, owner: str, ttl_seconds: int = 600
        ) -> JobTicket | None:
            _ = (job_id, owner, ttl_seconds)
            return None

        def release_lease(self, job_id: Any, owner: str) -> None:
            _ = (job_id, owner)

        def list_genre_recipes(self, target_genre: str) -> list[GenreRecipe]:
            _ = target_genre
            return []

        def record_reward_score(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def log_critic_reward(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def close(self) -> None:
            pass

    def _fake_synth(**kwargs: Any) -> dict[str, Any]:
        seen_synth_calls.append(dict(kwargs))
        out_key = str(kwargs["b2_output_key"])
        b2_blobs[out_key] = synth_wav.read_bytes()
        return {
            "b2_output_key": out_key,
            "engine_used": kwargs["engine"],
            "model_mode": f"{kwargs['engine']}_gpu",
            "gpu_type": "L4",
            "is_fallback": False,
            "elapsed_sec": 4.2,
        }

    def _fake_roformer(**kwargs: Any) -> dict[str, Any]:
        seen_roformer_calls.append(dict(kwargs))
        prefix = str(kwargs["b2_output_prefix"])
        stems: dict[str, str] = {}
        for role in ("drums", "bass", "vocals", "other"):
            k = f"{prefix}/{role}.wav"
            b2_blobs[k] = synth_wav.read_bytes()
            stems[role] = k
        return {"stems_b2_keys": stems, "model_mode": "stem_fission_large_gpu"}

    res = run_cli_orchestration(
        filename="",
        genre="uk_garage",
        engine="ace_step_15_xl_sft",
        creative_prompt="Dark London UKG like Sammy Virji with chopped vocal hook",
        studio_mode="create",
        quality_mode="studio",
        dj_extended_mix=True,
        club_humanize_stems=False,
        rights_confirmed=True,
        private_unreleased=True,
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "docs" / "latest_status.json",
        run_history_path=tmp_path / "docs" / "run_history.json",
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        b2_client=_FakeB2(),  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        modal_synth_invoker=_fake_synth,
        modal_roformer_invoker=_fake_roformer,
        env={"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "sec"},
    )
    assert res.ticket.status == "completed"
    assert len(seen_synth_calls) == 1
    cond = seen_synth_calls[0]["conditioning"]
    # Clean musical caption (NO robotic DSP spec-sheet jargon, NO artist name)
    assert "lufs" not in cond["text_prompt"].lower()
    assert "camelot" not in cond["text_prompt"].lower()
    assert "sammy virji" not in cond["text_prompt"].lower()
    # XL-SFT studio gets 48 steps (NOT throttled to Turbo 10!)
    assert cond["inference_steps"] == 48
    # dj_extended_mix=True auto-triggers stem_fission_large even when club_humanize_stems=False
    assert any(c.get("separation_mode") == "stem_fission_large" for c in seen_roformer_calls)

    # Producer director prefers ACE-Music V1 Flash for Create Original and XL-SFT for Remix
    from packages.orchestrator.producer_director import select_best_human_engine

    both_cached = {"ace_music_v1_flash": True, "ace_step_xl_sft": True}
    eng_create, _ = select_best_human_engine(
        preferred_engine="auto", cached_models=both_cached, genre="uk_garage", is_remix=False
    )
    eng_remix, _ = select_best_human_engine(
        preferred_engine="auto", cached_models=both_cached, genre="uk_garage", is_remix=True
    )
    assert eng_create == "ace_music_v1_flash"
    assert eng_remix == "ace_step_15_xl_sft"
