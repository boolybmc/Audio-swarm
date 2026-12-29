"""Unit tests for DJ-Ready production upgrades:
Meta Stem Fission, ACE-Step 1.5 XL-SFT, Hybrid Club Humanizer, DJ Extended Club Mix,
MusicMorpher beat-aligned reference conditioning, TuneJury CLAP2-L preference head,
GroovaScore vocal-vs-instrumental rubric split, MuQ-Eval CC-BY-NC quarantine,
and Silent Radar Dec 2026 baseline updates.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.signal as scipy_signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
import yaml

from packages.club_midside_master import (
    build_dj_extended_club_mix,
    humanize_club_mix_2bus,
    humanize_club_stems_mixdown,
    measure_hf_shimmer_and_mud,
)
from packages.mcp_gdrive_byos.drive_client import DriveFileEntry
from packages.orchestrator.adversarial_critic import (
    compute_ai_tell_audit,
    evaluate_adversarial_critic,
    score_tunejury_clap2_head,
)
from packages.orchestrator.runner import (
    _CLUB_HUMANIZER_DEFAULT_ENGINES,
    _ZERO_INPUT_CREATE_ENGINES,
    SYNTH_ENGINE_CHOICES,
    run_cli_orchestration,
)
from packages.radar_agent.seed_baseline import BASELINE_MODELS, build_baseline_payload
from packages.workers.modal_worker import (
    MODAL_ACE_STEP_XL_SFT_REPO,
    MODAL_SEPARATION_MODES,
    MODAL_STEM_FISSION_REPO,
    MODAL_WARMUP_TARGETS,
    NONCOMMERCIAL_EXPERIMENTAL_TOOLS,
    StrictNeuralExecutionError,
    _resolve_engine_cache_dir,
    _run_acestep_v15_handler,
    enforce_noncommercial_private_prep_guard,
    execute_modal_clap2_score,
    execute_modal_stem_separation,
    execute_modal_warmup_weights,
    inspect_model_cache_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_wav(path: Path, stereo: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(stereo, dtype=np.float32), sr, subtype="PCM_24")
    return path


def _make_shimmer_mud_club_mix(sr: int = 48000, duration_sec: float = 4.0) -> np.ndarray:
    """Synthetic club mix with broadband 6-14 kHz diffusion shimmer and 280 Hz low-mid mud."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(1337)

    # 132 BPM kick pulses + continuous sub + excessive 280 Hz mud
    kick = np.zeros(n, dtype=np.float64)
    beat_samples = int(sr * (60.0 / 132.0))
    for pos in range(0, n, beat_samples):
        seg = min(int(0.14 * sr), n - pos)
        tk = np.arange(seg, dtype=np.float64) / float(sr)
        env = np.exp(-tk * 24.0)
        freq = 120.0 * np.exp(-tk * 28.0) + 48.0
        kick[pos : pos + seg] += 0.55 * env * np.sin(2.0 * np.pi * np.cumsum(freq) / sr)

    sub = 0.22 * np.sin(2.0 * np.pi * 62.0 * t)
    mud = 0.34 * np.sin(2.0 * np.pi * 280.0 * t) + 0.18 * np.sin(2.0 * np.pi * 340.0 * t)

    # Realistic broadband 6-14 kHz diffusion shimmer (bandpassed white noise)
    sos_hf = scipy_signal.butter(
        3, [6500.0 / (0.5 * sr), 13500.0 / (0.5 * sr)], btype="bandpass", output="sos"
    )
    hf_noise_l = 0.42 * scipy_signal.sosfiltfilt(sos_hf, rng.standard_normal(n))
    hf_noise_r = 0.42 * scipy_signal.sosfiltfilt(sos_hf, rng.standard_normal(n))

    left = kick + sub + mud + hf_noise_l
    right = kick + sub + mud * 0.96 + hf_noise_r
    stereo = np.column_stack([left, right])
    peak = float(np.max(np.abs(stereo)))
    return stereo * (0.85 / max(peak, 1e-6))


class _FakeS3:
    """In-memory boto3-compatible S3 client double for Modal worker offline unit tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(
        self, filename: str, bucket: str, key: str, ExtraArgs: dict[str, Any] | None = None
    ) -> None:
        _ = ExtraArgs
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        dest = Path(filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.objects[(bucket, key)])


def _test_b2_cfg() -> dict[str, str]:
    return {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-test",
        "access_key_id": "test-key",
        "secret_access_key": "test-secret",
        "region_name": "us-west-004",
        "provider": "b2",
    }


def test_modal_worker_stem_fission_and_xl_sft_constants_and_layer_order() -> None:
    assert "stem_fission_large" in MODAL_SEPARATION_MODES
    assert "stem_fission_fast" in MODAL_SEPARATION_MODES
    assert "stem_fission_dereverb" in MODAL_SEPARATION_MODES
    assert "stem_fission" in MODAL_WARMUP_TARGETS
    assert "ace_step_xl_sft" in MODAL_WARMUP_TARGETS
    assert "muq_eval_critic" in NONCOMMERCIAL_EXPERIMENTAL_TOOLS

    with pytest.raises(PermissionError, match="commercial use is forbidden"):
        enforce_noncommercial_private_prep_guard(
            "muq_eval_critic", allow_noncommercial_private_prep=False
        )

    assert _resolve_engine_cache_dir("ace_step_15_xl_sft", Path("/models_cache")) == Path(
        "/models_cache/acestep-v15-xl-sft"
    )

    # Confirm non-destructive surgery_image layer ordering in modal_worker.py source
    worker_src = (REPO_ROOT / "packages/workers/modal_worker.py").read_text(encoding="utf-8")
    idx_sep = worker_src.index("from audio_separator.separator import Separator")
    idx_fission = worker_src.index("git+https://github.com/facebookresearch/stem-fission.git")
    idx_local = worker_src.index('.add_local_python_source("packages")', idx_sep)
    assert idx_sep < idx_fission < idx_local


def test_modal_warmup_and_inventory_for_stem_fission_and_xl_sft(tmp_path: Path) -> None:
    downloaded: list[tuple[str, str]] = []

    def fake_downloader(repo_id: str, local_dir: Path, _token: str | None) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "model.safetensors").write_bytes(b"weights" * 1024)
        downloaded.append((repo_id, local_dir.name))

    res_sf = execute_modal_warmup_weights(
        target="stem_fission",
        cache_dir=tmp_path,
        hf_downloader=fake_downloader,
    )
    assert res_sf["warmup_results"]["stem_fission"] == "cached"
    assert (MODAL_STEM_FISSION_REPO, "stem-fission") in downloaded

    res_sft = execute_modal_warmup_weights(
        target="ace_step_xl_sft",
        cache_dir=tmp_path,
        hf_downloader=fake_downloader,
    )
    assert res_sft["warmup_results"]["ace_step_xl_sft"] == "cached"
    assert (MODAL_ACE_STEP_XL_SFT_REPO, "acestep-v15-xl-sft") in downloaded

    # Seed TuneJury checkpoint file to verify inventory flag
    clap_dir = tmp_path / "clap2-l"
    clap_dir.mkdir(parents=True, exist_ok=True)
    (clap_dir / "B1L_clap2_large_audio_only.pt").write_bytes(b"pt" * 64)

    inv = inspect_model_cache_inventory(tmp_path)
    assert inv["models"]["stem_fission"]["cached"] is True
    assert inv["models"]["ace_step_xl_sft"]["cached"] is True
    assert inv["models"]["clap2_l"]["tunejury_b1l_cached"] is True


def test_execute_modal_stem_separation_stem_fission_mock_and_strict_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    src_stereo = np.column_stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2)
    src_path = _write_wav(tmp_path / "src.wav", src_stereo, sr=sr)

    s3 = _FakeS3()
    b2_cfg = _test_b2_cfg()
    s3.upload_file(str(src_path), b2_cfg["bucket_name"], "input/src.wav")

    # 1. Strict neural raises when Stem Fission weights aren't cached
    with pytest.raises(StrictNeuralExecutionError):
        execute_modal_stem_separation(
            b2_source_key="input/src.wav",
            b2_output_prefix="stems/test_strict",
            separation_mode="stem_fission_large",
            b2_config=b2_cfg,
            cache_dir=tmp_path / "empty_cache",
            s3_client=s3,
            strict_neural=True,
        )

    # 2. Non-strict falls back cleanly to DSP 4-stem split
    fb = execute_modal_stem_separation(
        b2_source_key="input/src.wav",
        b2_output_prefix="stems/test_fb",
        separation_mode="stem_fission_fast",
        b2_config=b2_cfg,
        cache_dir=tmp_path / "empty_cache",
        s3_client=s3,
        strict_neural=False,
    )
    assert fb["is_fallback"] is True
    assert set(fb["stems_b2_keys"].keys()) >= {"drums", "bass", "vocals", "other", "instrumental"}

    # 3. Mocked StemSeparator executes stem_fission_large, stem_fission_dereverb (isolated vocal),
    #    and stem_fission_full_dereverb (2-stage full mix + extracted vocal dereverb)
    cache_dir = tmp_path / "models_cache"
    sf_cache = cache_dir / "stem-fission"
    sf_cache.mkdir(parents=True, exist_ok=True)
    for ckpt_name in (
        "stem-fission-v1-Large-encoder-0.pt",
        "stem-fission-v1-Large-vocals-0.pt",
        "stem-fission-v1-Large-drums-0.pt",
        "stem-fission-v1-Large-bass-0.pt",
        "stem-fission-dereverb-v1-Large-encoder-0.pt",
        "stem-fission-dereverb-v1-Large-separator-0.pt",
    ):
        (sf_cache / ckpt_name).write_bytes(b"ok")

    calls: list[str] = []

    class _FakeStemSeparator:
        def __init__(self, model_name: str = "v1-Large") -> None:
            self.model_name = model_name
            calls.append(model_name)

        @classmethod
        def from_pretrained(
            cls, model_name: str = "v1-Large", **_kwargs: Any
        ) -> _FakeStemSeparator:
            return cls(model_name=model_name)

        def separate(self, _waveform: Any, _sr: int) -> dict[str, np.ndarray]:
            n = 24000
            ones = np.full((2, n), 0.1, dtype=np.float32)
            if "dereverb" in self.model_name:
                return {"vocals": ones, "reverb": ones * 0.2}
            return {
                "vocals": ones * 0.5,
                "drums": ones * 0.4,
                "bass": ones * 0.3,
                "other": ones * 0.2,
            }

    fake_pkg = types.ModuleType("stem_fission")
    fake_pkg.StemSeparator = _FakeStemSeparator  # type: ignore[attr-defined]
    fake_pkg.load_audio = lambda _p: (np.zeros((2, 24000), dtype=np.float32), sr)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stem_fission", fake_pkg)

    res_large = execute_modal_stem_separation(
        b2_source_key="input/src.wav",
        b2_output_prefix="stems/test_large",
        separation_mode="stem_fission_large",
        b2_config=b2_cfg,
        cache_dir=cache_dir,
        s3_client=s3,
        strict_neural=True,
    )
    assert res_large["is_fallback"] is False
    assert res_large["model_mode"] == "stem_fission_v1_large_gpu"
    assert set(res_large["stems_b2_keys"].keys()) == {
        "vocals",
        "drums",
        "bass",
        "other",
        "instrumental",
    }

    # Direct isolated-vocal dereverb (matches main contract)
    res_direct_derev = execute_modal_stem_separation(
        b2_source_key="input/src.wav",
        b2_output_prefix="stems/test_direct_derev",
        separation_mode="stem_fission_dereverb",
        b2_config=b2_cfg,
        cache_dir=cache_dir,
        s3_client=s3,
        strict_neural=True,
    )
    assert res_direct_derev["is_fallback"] is False
    assert res_direct_derev["model_mode"] == "stem_fission_dereverb_gpu"
    assert set(res_direct_derev["stems_b2_keys"].keys()) == {
        "vocals",
        "reverb",
        "instrumental",
    }

    # 2-stage full-mix 4-stem + vocal dereverb
    calls.clear()
    res_full_derev = execute_modal_stem_separation(
        b2_source_key="input/src.wav",
        b2_output_prefix="stems/test_full_derev",
        separation_mode="stem_fission_full_dereverb",
        b2_config=b2_cfg,
        cache_dir=cache_dir,
        s3_client=s3,
        strict_neural=True,
    )
    assert res_full_derev["is_fallback"] is False
    assert res_full_derev["model_mode"] == "stem_fission_full_dereverb_gpu"
    assert "clean_instrumental_b2_key" in res_full_derev
    assert set(res_full_derev["stems_b2_keys"].keys()) >= {
        "vocals",
        "vocal_reverb",
        "drums",
        "bass",
        "other",
        "instrumental",
    }
    assert calls == ["v1-Large", "dereverb-v1-Large"]


def test_ace_step_15_xl_sft_handler_cfg_and_engine_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "ace_step_15_xl_sft" in SYNTH_ENGINE_CHOICES
    assert "ace_step_15_xl_sft" in _ZERO_INPUT_CREATE_ENGINES
    assert "ace_step_15_xl_sft" in _CLUB_HUMANIZER_DEFAULT_ENGINES

    cache_dir = tmp_path / "models_cache"
    model_dir = cache_dir / "acestep-v15-xl-sft"
    model_dir.mkdir(parents=True, exist_ok=True)
    core_dir = cache_dir / "acestep-v15-core"
    (core_dir / "vae").mkdir(parents=True, exist_ok=True)
    (core_dir / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (core_dir / "Qwen3-Embedding-0.6B").mkdir(parents=True, exist_ok=True)
    (core_dir / "Qwen3-Embedding-0.6B" / "config.json").write_text("{}", encoding="utf-8")

    src_wav = _write_wav(tmp_path / "src.wav", np.zeros((48000, 2), dtype=np.float32), sr=48000)
    out_wav = tmp_path / "sft_out.wav"

    captured_params: dict[str, Any] = {}

    class _FakeGenParams:
        def __init__(
            self,
            *,
            task_type: str = "",
            caption: str = "",
            inference_steps: int = 8,
            guidance_scale: float = 1.0,
            use_adg: bool = False,
            infer_method: str = "ode",
            shift: float = 3.0,
            **_kwargs: Any,
        ) -> None:
            captured_params["task_type"] = task_type
            captured_params["caption"] = caption
            captured_params["inference_steps"] = inference_steps
            captured_params["guidance_scale"] = guidance_scale
            captured_params["use_adg"] = use_adg
            captured_params["infer_method"] = infer_method
            captured_params["shift"] = shift

    class _FakeGenConfig:
        def __init__(self, **_kwargs: Any) -> None:
            pass

    class _FakeHandler:
        def initialize_service(self, **_kwargs: Any) -> tuple[str, bool]:
            return ("ready", True)

    def _fake_generate_music(
        _handler: Any,
        _llm: Any,
        _params: Any,
        _config: Any,
        *,
        save_dir: str = "",
        **_kwargs: Any,
    ) -> Any:
        rendered = Path(save_dir) / "cand_0.wav"
        t_axis = np.arange(48000, dtype=np.float32) / 48000.0
        tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        _write_wav(rendered, np.column_stack([tone, tone]), sr=48000)
        return types.SimpleNamespace(success=True, audios=[{"path": str(rendered)}])

    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeGenParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeGenConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate_music  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", types.ModuleType("acestep"))
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    ok, err, mode, ckpt = _run_acestep_v15_handler(
        model_dir=model_dir,
        cache_dir=cache_dir,
        source_wav_path=src_wav,
        output_wav_path=out_wav,
        prompt="UK Garage club dubplate",
        duration_sec=30.0,
        checkpoint_id=MODAL_ACE_STEP_XL_SFT_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
        conditioning={"bpm": 132.0, "key_musical": "F minor"},
        effective_engine="ace_step_15_xl_sft",
    )
    assert ok is True, f"Unexpected handler error: {err}"
    assert mode == "ace_step_15_xl_sft_gpu"
    assert ckpt == MODAL_ACE_STEP_XL_SFT_REPO
    assert captured_params["inference_steps"] == 44
    assert captured_params["guidance_scale"] == pytest.approx(6.0)
    assert captured_params["use_adg"] is False
    assert captured_params["infer_method"] == "ode"
    assert captured_params["shift"] == pytest.approx(1.0)
    assert out_wav.is_file()


def test_club_humanizer_2bus_and_stems_reduce_ai_tells(tmp_path: Path) -> None:
    sr = 48000
    raw = _make_shimmer_mud_club_mix(sr=sr, duration_sec=4.0)
    in_wav = _write_wav(tmp_path / "ai_mix.wav", raw, sr=sr)
    out_2bus = tmp_path / "humanized_2bus.wav"

    res_2bus = humanize_club_mix_2bus(in_wav, out_2bus, target_genre="uk_garage")
    assert res_2bus.output_path.is_file()
    assert res_2bus.mode == "2bus_de_ai_finisher"
    assert res_2bus.shimmer_index_after < res_2bus.shimmer_index_before
    assert res_2bus.mud_ratio_after <= res_2bus.mud_ratio_before
    audio_2bus, out_sr = sf.read(str(out_2bus), always_2d=True)
    assert out_sr == sr
    assert np.all(np.isfinite(audio_2bus))
    peak_dbfs = 20.0 * np.log10(max(float(np.max(np.abs(audio_2bus))), 1e-12))
    assert peak_dbfs <= -1.4

    # 4-stem mixdown with real kick-triggered sidechain ducking on continuous sub-bass
    n = sr * 3
    t = np.arange(n, dtype=np.float64) / float(sr)
    kick_only = np.zeros((n, 2), dtype=np.float64)
    beat = int(sr * 0.5)
    for pos in range(0, n, beat):
        seg = min(int(0.12 * sr), n - pos)
        tk = np.arange(seg, dtype=np.float64) / float(sr)
        k = 0.75 * np.exp(-tk * 25.0) * np.sin(2.0 * np.pi * 65.0 * tk)
        kick_only[pos : pos + seg, 0] += k
        kick_only[pos : pos + seg, 1] += k
    bass_only = np.column_stack(
        [0.45 * np.sin(2.0 * np.pi * 55.0 * t), 0.35 * np.sin(2.0 * np.pi * 55.0 * t + 0.5)]
    )
    vocals_only = np.column_stack(
        [0.25 * np.sin(2.0 * np.pi * 800.0 * t) + 0.2 * np.sin(2.0 * np.pi * 7500.0 * t)] * 2
    )
    other_only = np.column_stack([0.25 * np.sin(2.0 * np.pi * 310.0 * t)] * 2)

    stems = {
        "drums": _write_wav(tmp_path / "drums.wav", kick_only, sr=sr),
        "bass": _write_wav(tmp_path / "bass.wav", bass_only, sr=sr),
        "vocals": _write_wav(tmp_path / "vocals.wav", vocals_only, sr=sr),
        "other": _write_wav(tmp_path / "other.wav", other_only, sr=sr),
    }
    out_stems = tmp_path / "humanized_stems.wav"
    res_stems = humanize_club_stems_mixdown(stems, out_stems, target_genre="tech_house")
    assert res_stems.output_path.is_file()
    assert res_stems.mode == "4stem_hybrid_club_mixdown"
    assert res_stems.sidechain_duck_db > 0.5
    assert set(res_stems.stems_processed) == {"drums", "bass", "vocals", "other"}
    audio_stems, _ = sf.read(str(out_stems), always_2d=True)
    assert np.all(np.isfinite(audio_stems))

    # Safe on tiny / silent audio
    tiny_wav = _write_wav(tmp_path / "tiny.wav", np.zeros((32, 2), dtype=np.float32), sr=sr)
    res_tiny = humanize_club_mix_2bus(tiny_wav, tmp_path / "tiny_out.wav")
    assert res_tiny.output_path.is_file()
    sh_zero, mud_zero = measure_hf_shimmer_and_mud(np.zeros((32, 2), dtype=np.float64), sr)
    assert sh_zero == 0.0 and mud_zero == 0.0


def test_dj_extended_club_mix_2bus_and_stem_modes(tmp_path: Path) -> None:
    sr = 48000
    bpm = 132.0
    bar_sec = 4.0 * (60.0 / bpm)
    main_sec = 8.0 * bar_sec  # 8 bars
    n = round(sr * main_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    main = np.column_stack(
        [0.4 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 1200 * t)] * 2
    )
    main_wav = _write_wav(tmp_path / "main.wav", main, sr=sr)

    # 2-bus mode
    ext_2bus = build_dj_extended_club_mix(
        main_wav,
        tmp_path / "ext_2bus.wav",
        bpm=bpm,
        intro_bars=8,
        outro_bars=8,
    )
    assert ext_2bus.output_path.is_file()
    assert ext_2bus.used_stems is False
    assert ext_2bus.total_duration_sec > main_sec + 10.0
    assert len(ext_2bus.hotcues) == 5
    cue_times = [c.position_ms for c in ext_2bus.hotcues]
    assert cue_times == sorted(cue_times)
    assert [c.name for c in ext_2bus.hotcues] == ["Intro", "Drop 1", "Breakdown", "Drop 2", "Outro"]

    # Stem-backed mode
    drums_wav = _write_wav(tmp_path / "ext_drums.wav", main * 0.7, sr=sr)
    bass_wav = _write_wav(tmp_path / "ext_bass.wav", main * 0.5, sr=sr)
    ext_stems = build_dj_extended_club_mix(
        main_wav,
        tmp_path / "ext_stems.wav",
        bpm=bpm,
        stem_paths={"drums": drums_wav, "bass": bass_wav},
        intro_bars=8,
        outro_bars=8,
    )
    assert ext_stems.used_stems is True
    assert ext_stems.output_path.is_file()
    assert len(ext_stems.hotcues) == 5


def test_ai_tell_audit_and_groovascore_instrumental_vs_vocal_rubric(tmp_path: Path) -> None:
    sr = 48000
    n = sr * 3
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(77)
    sos_hf = scipy_signal.butter(
        3, [7000.0 / (0.5 * sr), 13000.0 / (0.5 * sr)], btype="bandpass", output="sos"
    )
    hf_haze_l = 0.75 * scipy_signal.sosfiltfilt(sos_hf, rng.standard_normal(n))
    hf_haze_r = 0.75 * scipy_signal.sosfiltfilt(sos_hf, rng.standard_normal(n))
    sub = 0.15 * np.sin(2.0 * np.pi * 60.0 * t)
    heavy_shimmer = np.column_stack([sub + hf_haze_l, sub + hf_haze_r])
    heavy_shimmer = heavy_shimmer * (0.85 / max(float(np.max(np.abs(heavy_shimmer))), 1e-6))

    # 1. Pure heavy-shimmer instrumental triggers diffusion_hf_shimmer & instrumental_club rubric
    shimmer_wav = _write_wav(tmp_path / "shimmer_inst.wav", heavy_shimmer, sr=sr)
    audit_inst = compute_ai_tell_audit(shimmer_wav, vocal_hint=False)
    assert audit_inst.rubric_mode == "instrumental_club"
    assert audit_inst.hf_shimmer_index > 0.30
    assert "diffusion_hf_shimmer" in audit_inst.ai_tell_flags

    critique_inst = evaluate_adversarial_critic(
        shimmer_wav,
        target_genre="uk_garage",
        text_prompt="instrumental club dubplate roller",
        is_private_unreleased=True,
    )
    assert "vocal_bleed" not in critique_inst.hard_red_flags

    # 2. Vocal-hinted mix uses vocal_club rubric
    audit_vox = compute_ai_tell_audit(shimmer_wav, vocal_hint=True)
    assert audit_vox.rubric_mode == "vocal_club"


def test_tunejury_clap2_head_fail_soft_and_modal_clap2_field(tmp_path: Path) -> None:
    # Missing checkpoint fails soft to None
    emb = np.ones((1, 512), dtype=np.float32)
    assert score_tunejury_clap2_head(emb, checkpoint_path=tmp_path / "missing.pt") is None

    # Mocked torch_module verifying `net.` state_dict key stripping & calibrated [0, 10] sigmoid
    ckpt = tmp_path / "B1L_clap2_large_audio_only.pt"
    ckpt.write_bytes(b"fake-pt")
    loaded_keys: list[str] = []

    class _FakeScalar:
        def __init__(self, val: float) -> None:
            self._val = val

        def reshape(self, *_args: Any) -> list[_FakeScalar]:
            return [self]

        def item(self) -> float:
            return self._val

    class _FakeSeq:
        def __init__(self, *_layers: Any) -> None:
            self.eval_called = False

        def load_state_dict(self, state: dict[str, Any], *, strict: bool = True) -> None:
            assert strict is True
            loaded_keys.extend(sorted(state.keys()))

        def eval(self) -> None:
            self.eval_called = True

        def __call__(self, _x: Any) -> _FakeScalar:
            return _FakeScalar(1.2)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_exc: Any) -> None:
            return None

    class _FakeInput:
        def unsqueeze(self, _dim: int) -> _FakeInput:
            return self

    fake_nn = types.SimpleNamespace(
        Linear=lambda *_a, **_k: "lin",
        BatchNorm1d=lambda *_a, **_k: "bn",
        ReLU=lambda *_a, **_k: "relu",
        Dropout=lambda *_a, **_k: "drop",
        Sequential=_FakeSeq,
    )
    fake_torch = types.SimpleNamespace(
        nn=fake_nn,
        load=lambda *_a, **_k: {"net.0.weight": 1, "net.0.bias": 0},
        no_grad=lambda: _NoGrad(),
        from_numpy=lambda _arr: _FakeInput(),
    )
    tj_score = score_tunejury_clap2_head(emb, checkpoint_path=ckpt, torch_module=fake_torch)
    assert loaded_keys == ["0.bias", "0.weight"]
    assert tj_score is not None
    assert 7.0 <= tj_score <= 8.0

    # Modal CLAP2 scorer fallback includes tunejury_preference_score key
    sr = 48000
    wav = _write_wav(tmp_path / "cand.wav", np.zeros((sr, 2), dtype=np.float32), sr=sr)
    res = execute_modal_clap2_score(
        candidate_audio_path=wav,
        text_prompt="uk garage club",
        cache_dir=tmp_path / "empty",
    )
    assert "tunejury_preference_score" in res


def test_musicmorpher_reference_beat_alignment_in_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)
    ref_audio = np.column_stack([0.35 * np.sin(2 * np.pi * 110 * t)] * 2)
    ref_wav = _write_wav(tmp_path / "ref_124.wav", ref_audio, sr=sr)
    src_wav = _write_wav(tmp_path / "src_132.wav", ref_audio, sr=sr)

    grid_lock_calls: list[tuple[float, float]] = []

    def fake_grid_lock(
        input_path: Path,
        output_path: Path,
        *,
        source_bpm: float,
        target_bpm: float,
        **_kwargs: Any,
    ) -> Any:
        grid_lock_calls.append((source_bpm, target_bpm))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(input_path.read_bytes())
        return types.SimpleNamespace(output_path=output_path)

    monkeypatch.setattr("packages.orchestrator.runner.grid_lock_stem", fake_grid_lock)

    class _FakeDrive:
        def list_input_files(self) -> list[Any]:
            return [
                DriveFileEntry(
                    file_id="drv-1",
                    name="src_132.wav",
                    mime_type="audio/wav",
                    size_bytes=src_wav.stat().st_size,
                )
            ]

        def list_input_tracks(self, *, folder_id: str | None = None) -> list[Any]:
            _ = folder_id
            return self.list_input_files()

        def resolve_input_file(self, filename: str, *, file_id: str | None = None) -> Any:
            return DriveFileEntry(
                file_id=file_id or "drv-1",
                name=filename,
                mime_type="audio/wav",
                size_bytes=src_wav.stat().st_size,
            )

        def find_file_in_input(self, filename: str) -> Any:
            return self.resolve_input_file(filename)

        def get_file_metadata(self, file_id: str) -> Any:
            return self.resolve_input_file("src_132.wav", file_id=file_id)

        def download_file(self, _file_id: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src_wav.read_bytes())
            return dest

        def download_track(
            self,
            file_id: str,
            dest: Path,
            *,
            rights_attestation_confirmed: bool = False,
        ) -> tuple[Path, str]:
            _ = rights_attestation_confirmed
            out = self.download_file(file_id, dest)
            return out, "a" * 64

        def upload_master(self, local_path: Path, *, remote_name: str | None = None) -> Any:
            return DriveFileEntry(
                file_id=f"out-{local_path.suffix}",
                name=remote_name or local_path.name,
                mime_type="audio/aiff" if local_path.suffix == ".aiff" else "audio/mpeg",
                size_bytes=local_path.stat().st_size if local_path.is_file() else 0,
                web_view_link=f"https://drive.google.com/file/d/out-{local_path.suffix}/view",
            )

        def upload_output(
            self, local_path: Path, *, remote_name: str | None = None, **_kwargs: Any
        ) -> Any:
            return self.upload_master(local_path, remote_name=remote_name)

        def close(self) -> None:
            return None

    class _FakeB2:
        provider = "b2"

        def __init__(self) -> None:
            self.blobs: dict[str, bytes] = {}
            self.config = types.SimpleNamespace(
                endpoint_url="https://s3.us-west-004.backblazeb2.com",
                bucket_name="bucket",
                access_key_id="k",
                secret_access_key="s",
                region_name="us-west-004",
                provider="b2",
            )

        def upload_file(self, src: Path, key: str, **_kwargs: Any) -> str:
            self.blobs[key] = src.read_bytes()
            return key

        def download_file(self, key: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(self.blobs.get(key, src_wav.read_bytes()))
            return dest

    class _FakeStore:
        def __init__(self) -> None:
            self.tickets: list[Any] = []

        def apply_schema(self) -> None:
            return None

        def seed_genre_recipes(self, recipes: Any = None) -> int:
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

    b2 = _FakeB2()

    def fake_modal_synth(**kwargs: Any) -> dict[str, Any]:
        out_key = str(kwargs["b2_output_key"])
        b2.blobs[out_key] = src_wav.read_bytes()
        return {
            "b2_output_key": out_key,
            "compute_tier": "modal_l4",
            "engine_used": "ace_step_15_xl_sft",
            "gpu_type": "L4",
            "model_mode": "ace_step_15_xl_sft_gpu",
            "is_fallback": False,
            "checkpoint": MODAL_ACE_STEP_XL_SFT_REPO,
            "estimated_cost_usd": 0.02,
            "elapsed_sec": 1.1,
        }

    # Force a clean 124 BPM reference vs 132 BPM source mismatch via cluster_analyzer
    from packages.orchestrator.cluster_analyzer import SoundClusterAnalysis

    fake_cluster = SoundClusterAnalysis(
        references=[{"filename": "ref_124.wav", "weight": 1.0, "bpm": 124.0}],
        cluster_dna={
            "target_bpm": 124.0,
            "target_key_camelot": "4A",
            "target_key_musical": "F minor",
            "target_swing_ratio": 57.0,
            "target_lufs": -9.0,
            "target_crest_factor_db": 8.0,
            "target_sub_mono_120hz": 0.99,
            "spectral_band_profile": [0.4, 0.35, 0.25],
        },
        blueprint="UKG reference cluster",
        blueprint_source="offline_test",
        reference_wavs=[ref_wav],
        normalized_weights=[1.0],
    )
    monkeypatch.setattr(
        "packages.orchestrator.runner.analyze_sound_cluster",
        lambda *_a, **_kw: fake_cluster,
    )

    from packages.contracts import DSPAnalysisReport

    orig_analyze = __import__(
        "packages.orchestrator.runner", fromlist=["analyze_track"]
    ).analyze_track

    def fake_analyze_132(path: Path) -> DSPAnalysisReport:
        rep = orig_analyze(path)
        return rep.model_copy(update={"bpm": 132.0})

    monkeypatch.setattr("packages.orchestrator.runner.analyze_track", fake_analyze_132)

    res = run_cli_orchestration(
        filename="src_132.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="ace_step_15_xl_sft",
        reference_cluster_json=json.dumps([{"filename": "ref_124.wav", "weight": 1.0}]),
        cluster_matchering_enabled=False,
        club_humanizer=True,
        dj_extended_mix=True,
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        palettes_json_path=tmp_path / "sound_palettes.json",
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        b2_client=b2,  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        modal_synth_invoker=fake_modal_synth,
        scratch_base_dir=tmp_path / "scratch",
        env={},
    )
    assert res.ticket.status == "completed"
    assert grid_lock_calls == [(124.0, 132.0)]


def test_silent_radar_dec2026_baseline_seed_hygiene() -> None:
    rows = build_baseline_payload()["models"]
    by_id = {r["entity_id"]: r for r in rows}

    # Meta Stem Fission is #1 in Stem Sep and commercial UPGRADE_TRIGGER
    sf_row = by_id["hf:facebook/stem-fission"]
    assert sf_row["category"] == "Stem Sep"
    assert sf_row["rank_current"] == 1
    assert sf_row["upgrade_triggered"] is True
    assert sf_row["status_badge"] == "UPGRADE_TRIGGER"

    # Existing commercial triggers preserved + TuneJury B1L added
    assert by_id["hf:archimickey/SubRoformer"]["upgrade_triggered"] is True
    assert by_id["hf:TuneJury/tunejury-clap2-b1l"]["upgrade_triggered"] is True

    # MusicMorpher & Prism tracked on Radar
    assert by_id["arxiv:2612.35949"]["status_badge"] == "TRACKED"
    assert by_id["arxiv:2612.37037"]["status_badge"] == "TRACKED"

    # GroovaScore (Academic-Research-Only) and MuQ-Eval (CC-BY-NC-4.0) strictly blocked
    for blocked_id in ("hf:inclusionAI/GroovaScore", "hf:zhudi2825/MuQ-Eval-A1"):
        row = by_id[blocked_id]
        assert row["upgrade_triggered"] is False
        assert row["status_badge"] == "PRIVATE_DJ_PREP_ONLY"

    assert any(m.entity_id == "hf:ACE-Music/acestep-v15-xl-sft" for m in BASELINE_MODELS)


def test_workflows_and_studio_ui_dj_ready_invariants() -> None:
    # 1. swarm_dispatch.yml
    swarm_wf_text = (REPO_ROOT / ".github/workflows/swarm_dispatch.yml").read_text(encoding="utf-8")
    swarm_wf = yaml.safe_load(swarm_wf_text)
    triggers = swarm_wf.get("on") or swarm_wf.get(True)
    assert "schedule" not in triggers
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert len(inputs) <= 15
    assert "ace_step_15_xl_sft" in inputs["engine"]["options"]
    assert "stem_fission_large" in inputs["separation_mode"]["options"]
    assert "stem_fission_fast" in inputs["separation_mode"]["options"]
    assert "stem_fission_dereverb" in inputs["separation_mode"]["options"]
    for job in swarm_wf["jobs"].values():
        for step in job.get("steps", []):
            assert "${{" not in str(step.get("run", ""))

    # 2. warmup_modal_weights.yml
    warm_wf = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/warmup_modal_weights.yml").read_text(encoding="utf-8")
    )
    warm_triggers = warm_wf.get("on") or warm_wf.get(True)
    assert "schedule" not in warm_triggers
    warm_opts = warm_triggers["workflow_dispatch"]["inputs"]["target"]["options"]
    assert "stem_fission" in warm_opts
    assert "ace_step_xl_sft" in warm_opts

    # 3. docs/index.html invariants
    html = (REPO_ROOT / "docs/index.html").read_text(encoding="utf-8")
    for required_token in (
        "ace_step_15_xl_sft",
        "stem_fission_large",
        "stem_fission_fast",
        "stem_fission_dereverb",
        "clubHumanizerCheck",
        "clubHumanizeStemsCheck",
        "djExtendedMixCheck",
    ):
        assert required_token in html
    lowered = html.lower()
    for forbidden in ("audiocontext", "webkitaudiocontext", "<audio", "<canvas", "webgl"):
        assert forbidden not in lowered
