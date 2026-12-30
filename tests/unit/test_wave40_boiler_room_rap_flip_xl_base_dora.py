"""Wave 40 unit tests: Boiler Room Rap Flip, XL-Base Complete/NoFSQ/Heun, DoRA+EMA, and Sculptor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from packages.orchestrator.remix_from_scratch import (
    marry_acapella_to_scratch_instrumental,
    select_optimal_vocal_tempo_fold,
)
from packages.orchestrator.runner import (
    SYNTH_ENGINE_CHOICES,
    _is_zero_input_create_request,
    _resolve_engine_inference_steps,
    resolve_contract_synthesis_engine,
)
from packages.orchestrator.song_sculptor import (
    SCULPT_QUICK_PRESETS,
    compile_sculpt_plan,
)
from packages.orchestrator.taste_learner import (
    _POSITIVE_PHRASE_PATTERNS,
    _RED_FLAG_PATTERNS,
)
from packages.workers.lora_trainer import TasteLoRATrainSpec
from packages.workers.modal_worker import (
    MODAL_ACE_STEP_XL_BASE_REPO,
    MODAL_WARMUP_TARGETS,
    _resolve_engine_cache_dir,
    _run_acestep_v15_handler,
    execute_modal_warmup_weights,
)


def test_wave40_binary_bar_preserving_tempo_fold_blocks_3_4_trainwreck() -> None:
    """Default tempo fold only allows 1x/2x/0.5x so 4-bar rap phrases never fold into 3/4 time."""
    # 90 BPM -> 136 BPM must NOT pick 1.5x (which would distort 4-bar phrase boundaries)
    p90 = select_optimal_vocal_tempo_fold(90.0, 136.0)
    assert p90.fold_mode in ("direct_1x", "double_time_2x", "half_time_0_5x")
    assert p90.fold_mode != "triplet_pocket_1_5x"
    assert abs(p90.stretch_ratio - (136.0 / (90.0 * 1.5))) > 0.10

    # 68 BPM half-time rap -> 136 BPM double-time Speed Garage cleanly uses 2x fold (~1.0 ratio)
    p68 = select_optimal_vocal_tempo_fold(68.0, 136.0)
    assert p68.fold_mode == "double_time_2x"
    assert math.isclose(p68.effective_source_bpm, 136.0, abs_tol=1e-3)
    assert 0.96 <= p68.stretch_ratio <= 1.04

    # 134 BPM -> 136 BPM stays at 1x direct stretch
    p134 = select_optimal_vocal_tempo_fold(134.0, 136.0)
    assert p134.fold_mode == "direct_1x"
    assert 1.0 <= p134.stretch_ratio <= 1.03


def test_wave40_midside_vocal_pocket_carve_and_real_drop_onset_detection(tmp_path: Path) -> None:
    """Mid-Side carving clears 700-3500 Hz Mid during active rap & detects real Drop 1/Drop 2."""
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * 60.0 / bpm
    total_bars = 44
    n_samples = round(total_bars * bar_sec * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Instrumental with quiet intro (bars 0-9), loud Drop 1 (bars 10-21),
    # breakdown (bars 22-25), and loud Drop 2 (bars 26-43).
    inst = np.zeros((n_samples, 2), dtype=np.float64)
    sub_wave = 0.45 * np.sin(2.0 * np.pi * 62.0 * t)
    mid_wave = 0.22 * np.sin(2.0 * np.pi * 1400.0 * t)
    side_wave = 0.14 * np.sin(2.0 * np.pi * 1800.0 * t)
    for bar_idx in range(total_bars):
        s0 = round(bar_idx * bar_sec * sr)
        s1 = min(n_samples, round((bar_idx + 1) * bar_sec * sr))
        gain = 1.0 if (10 <= bar_idx < 22) or (26 <= bar_idx < 44) else 0.10
        inst[s0:s1, 0] = gain * (sub_wave[s0:s1] + mid_wave[s0:s1] + side_wave[s0:s1])
        inst[s0:s1, 1] = gain * (sub_wave[s0:s1] + mid_wave[s0:s1] - side_wave[s0:s1])

    # Active vocal spanning bars 8-30 (with breath gap on bars 16-18) so Drop 1 & Drop 2 stops fire
    voc = np.zeros((n_samples, 2), dtype=np.float64)
    for b_start, b_end in ((8, 16), (18, 30)):
        v0 = round(b_start * bar_sec * sr)
        v1 = round(b_end * bar_sec * sr)
        v_sig = 0.32 * np.sin(2.0 * np.pi * 1200.0 * t[v0:v1])
        voc[v0:v1, 0] = v_sig
        voc[v0:v1, 1] = v_sig

    inst_path = tmp_path / "inst.wav"
    voc_path = tmp_path / "voc.wav"
    out_path = tmp_path / "remix.wav"
    sf.write(str(inst_path), inst.astype(np.float32), sr)
    sf.write(str(voc_path), voc.astype(np.float32), sr)

    res = marry_acapella_to_scratch_instrumental(
        instrumental_path=inst_path,
        acapella_path=voc_path,
        output_path=out_path,
        source_bpm=136.0,
        target_bpm=136.0,
        vocal_drop_stop=True,
    )
    assert res.output_path.is_file()
    assert res.vocal_pocket_carve_db > 0.5
    assert res.vocal_drop_stops_applied >= 1
    out_audio, out_sr = sf.read(str(res.output_path), always_2d=True)
    assert out_sr == sr
    assert np.all(np.isfinite(out_audio))
    # Verify Side stereo width survives in Drop 2 (not collapsed by Mid-Side vocal pocket carving)
    d2_s0 = round(28 * bar_sec * sr)
    d2_s1 = round(34 * bar_sec * sr)
    side_d2 = 0.5 * (out_audio[d2_s0:d2_s1, 0] - out_audio[d2_s0:d2_s1, 1])
    assert float(np.sqrt(np.mean(side_d2**2))) > 0.04


def test_wave40_xl_base_complete_cover_nofsq_heun_and_warmup(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """ACE-Step 1.5 XL-Base routes complete/cover-nofsq/Heun/retake_variance cleanly & warms up."""
    assert "ace_step_xl_base" in MODAL_WARMUP_TARGETS
    assert "ace_step_15_xl_base" in SYNTH_ENGINE_CHOICES
    assert resolve_contract_synthesis_engine("ace_step_15_xl_base") == "ace_step_15_xl_base"
    assert _resolve_engine_inference_steps("ace_step_15_xl_base", "studio") == 50
    assert _is_zero_input_create_request(
        engine="ace_step_15_xl_base",
        filename="__CREATE_ORIGINAL__",
        main_drive_file_id="",
        studio_mode="",
    )
    assert _resolve_engine_cache_dir("ace_step_15_xl_base", tmp_path) == (
        tmp_path / "acestep-v15-xl-base"
    )

    # Warmup target downloads MODAL_ACE_STEP_XL_BASE_REPO -> acestep-v15-xl-base
    downloaded: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}", encoding="utf-8")
        downloaded.append((repo_id, dest))

    warm_res = execute_modal_warmup_weights(
        target="ace_step_xl_base",
        cache_dir=tmp_path,
        hf_downloader=_fake_dl,
    )
    assert warm_res["warmup_results"]["ace_step_xl_base"] == "cached"
    assert downloaded == [(MODAL_ACE_STEP_XL_BASE_REPO, tmp_path / "acestep-v15-xl-base")]

    # Exercise _run_acestep_v15_handler with stubbed acestep classes for `complete` + Heun ODE
    core_dir = tmp_path / "acestep-v15-core"
    for sub in ("vae", "Qwen3-Embedding-0.6B"):
        (core_dir / sub).mkdir(parents=True, exist_ok=True)
    model_dir = tmp_path / "acestep-v15-xl-base"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    src_wav = tmp_path / "dry_rap_acapella.wav"
    out_wav = tmp_path / "xl_base_complete.wav"
    t = np.arange(48000 * 8, dtype=np.float32) / 48000.0
    stereo = np.stack([0.25 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1)
    sf.write(str(src_wav), stereo, 48000)

    captured_params: list[dict[str, Any]] = []
    captured_configs: list[dict[str, Any]] = []

    @dataclass
    class _FakeGenParams:
        task_type: str = ""
        caption: str = ""
        instruction: str = ""
        chunk_mask_mode: str = ""
        instrumental: bool = False
        duration: float = 0.0
        inference_steps: int = 0
        guidance_scale: float = 0.0
        cfg_interval_start: float = 0.0
        cfg_interval_end: float = 1.0
        sampler_mode: str = "euler"
        velocity_ema_factor: float = 0.0
        cover_noise_strength: float = 0.0
        audio_cover_strength: float = 1.0
        retake_variance: float = 0.0
        seed: int = -1
        audio_codes: Any = None
        extra: dict[str, Any] = field(default_factory=dict)

        def __post_init__(self) -> None:
            captured_params.append(dict(self.__dict__))

    @dataclass
    class _FakeGenConfig:
        batch_size: int = 1
        audio_format: str = "wav32"
        use_random_seed: bool = True
        seeds: list[int] | None = None

        def __post_init__(self) -> None:
            captured_configs.append(dict(self.__dict__))

    class _FakeHandler:
        def initialize_service(self, **_kwargs: Any) -> tuple[str, bool]:
            return "ok", True

    def _fake_generate(
        _handler: Any,
        _lm: Any,
        _params: Any,
        _config: Any,
        *,
        save_dir: str,
    ) -> Any:
        out_file = Path(save_dir) / "gen_0.wav"
        sf.write(str(out_file), stereo, 48000)
        return type("Res", (), {"success": True, "audios": [{"path": str(out_file)}]})()

    import types

    fake_handler_mod = types.SimpleNamespace(AceStepHandler=_FakeHandler)
    fake_inf_mod = types.SimpleNamespace(
        GenerationConfig=_FakeGenConfig,
        GenerationParams=_FakeGenParams,
        generate_music=_fake_generate,
    )
    monkeypatch.setattr(
        "packages.workers.modal_worker._ensure_acestep_v15_core_components",
        lambda *_a, **_kw: core_dir,
    )
    import sys

    monkeypatch.setitem(sys.modules, "acestep", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    ok, err, mode, ckpt = _run_acestep_v15_handler(
        effective_engine="ace_step_15_xl_base",
        checkpoint_id=MODAL_ACE_STEP_XL_BASE_REPO,
        model_dir=model_dir,
        cache_dir=tmp_path,
        source_wav_path=src_wav,
        output_wav_path=out_wav,
        prompt="2026 bouncy 4x4 speed garage beat around dry rap vocal",
        conditioning={
            "complete_from_vocal": True,
            "quality_mode": "master",
            "retake_variance": 0.28,
            "seed": 4242,
            "bpm": 136,
            "key_musical": "A minor",
        },
        duration_sec=8.0,
        has_source_audio=True,
        routed_flash_to_xl_turbo=False,
        retake_at_sec=None,
        repaint_end_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.0,
        reference_wav_path=None,
    )
    assert ok, err
    assert mode == "ace_step_15_xl_base_gpu"
    assert ckpt == MODAL_ACE_STEP_XL_BASE_REPO
    assert captured_params
    p0 = captured_params[0]
    assert p0["task_type"] == "complete"
    assert p0["instrumental"] is False
    assert p0["audio_codes"] is None
    assert p0["chunk_mask_mode"] == "auto"
    assert "DRUMS | BASS | SYNTH | PERCUSSION" in p0["instruction"]
    assert p0["sampler_mode"] == "heun"
    assert p0["inference_steps"] == 28
    assert math.isclose(p0["cfg_interval_end"], 0.92, abs_tol=1e-4)
    assert math.isclose(p0["velocity_ema_factor"], 0.08, abs_tol=1e-4)
    assert math.isclose(p0["retake_variance"], 0.28, abs_tol=1e-4)
    assert captured_configs[0]["use_random_seed"] is False
    assert captured_configs[0]["seeds"] == [4242]

    # Also verify `cover-nofsq` on low remix_strength (<= 0.55)
    captured_params.clear()
    ok2, err2, _, _ = _run_acestep_v15_handler(
        effective_engine="ace_step_15_xl_sft",
        checkpoint_id="ACE-Step/acestep-v15-xl-sft",
        model_dir=model_dir,
        cache_dir=tmp_path,
        source_wav_path=src_wav,
        output_wav_path=tmp_path / "cover_nofsq.wav",
        prompt="4x4 Nu-UKG groove cover",
        conditioning={"quality_mode": "fast", "bpm": 134},
        duration_sec=8.0,
        has_source_audio=True,
        routed_flash_to_xl_turbo=False,
        retake_at_sec=None,
        repaint_end_sec=None,
        remix_strength=0.45,
        lora_path=None,
        lora_scale=0.0,
        reference_wav_path=None,
    )
    assert ok2, err2
    assert captured_params[0]["task_type"] == "cover-nofsq"
    assert 0.08 <= captured_params[0]["cover_noise_strength"] <= 0.22


def test_wave40_dora_ema_lora_spec_sculptor_recipes_and_workflows() -> None:
    """Verify DoRA+MLP+EMA LoRA spec, 2026 Sculptor recipes, taste_learner, and workflow limits."""
    spec = TasteLoRATrainSpec()
    assert spec.use_dora is True
    assert spec.use_ema is True
    assert math.isclose(spec.ema_decay, 0.985, abs_tol=1e-4)
    assert math.isclose(spec.learning_rate, 1e-4, rel_tol=1e-3)
    assert math.isclose(spec.lora_dropout, 0.08, abs_tol=1e-4)
    assert math.isclose(spec.cfg_ratio, 0.20, abs_tol=1e-4)
    assert set(spec.target_modules) >= {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }

    for recipe_id in (
        "nu_ukg_4x4_bounce",
        "boiler_room_rap_flip",
        "micro_variation_fresh_drop",
        "silky_minimal_tech_pocket",
    ):
        assert recipe_id in SCULPT_QUICK_PRESETS

    complete_plan = compile_sculpt_plan(
        sculpt_action="keep_vocal_complete_xl",
        parent_job_id="parent-rap-01",
    )
    assert complete_plan.resolved_engine_override == "ace_step_15_xl_base"
    assert complete_plan.resolved_complete_from_vocal is True

    micro_plan = compile_sculpt_plan(
        sculpt_action="micro_variation_seed",
        parent_job_id="parent-ukg-01",
    )
    assert micro_plan.resolved_retake_variance is not None
    assert 0.20 <= micro_plan.resolved_retake_variance <= 0.40

    # Verify taste_learner tracks modern 4x4 Nu-UKG traits + half-time dubstep drift
    pos_text = "Insane bubbly organ bass with rock-solid 4x4 kick lock and crisp off-beat hats"
    neg_text = "Boring half-time dubstep drift with fuzzy bass"
    positives = [label for label, pat in _POSITIVE_PHRASE_PATTERNS if pat.search(pos_text)]
    negatives = [label for label, pat in _RED_FLAG_PATTERNS if pat.search(neg_text)]
    assert "bubbly organ bass" in positives
    assert "4x4 kick lock" in positives
    assert "half-time dubstep drift" in negatives

    # Verify workflow guardrails (<= 25 inputs, no schedule:, XL-Base, song_versions.json)
    repo_root = Path(__file__).resolve().parents[2]
    for wf_rel in (
        ".github/workflows/warmup_modal_weights.yml",
        ".github/workflows/swarm_dispatch.yml",
    ):
        wf_text = (repo_root / wf_rel).read_text(encoding="utf-8")
        wf_doc = yaml.safe_load(wf_text)
        on_block = wf_doc.get("on") or wf_doc.get(True) or {}
        assert "schedule" not in on_block
        wd_inputs = (on_block.get("workflow_dispatch") or {}).get("inputs") or {}
        assert len(wd_inputs) <= 25

    warm_yaml = yaml.safe_load(
        (repo_root / ".github/workflows/warmup_modal_weights.yml").read_text(encoding="utf-8")
    )
    warm_on = warm_yaml.get("on") or warm_yaml.get(True) or {}
    assert "ace_step_xl_base" in warm_on["workflow_dispatch"]["inputs"]["target"]["options"]

    dispatch_text = (repo_root / ".github/workflows/swarm_dispatch.yml").read_text(encoding="utf-8")
    assert "ace_step_15_xl_base" in dispatch_text
    assert "docs/song_versions.json" in dispatch_text
