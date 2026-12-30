"""Deterministic offline unit tests for the Compounding Producer Taste & Audio Quality Engine.

Covers:
- `packages/orchestrator/taste_learner.py` & `taste_memory.py` (Bayesian strength, recency &
  signal-source weighting, Keep/Kill traits, 8-D acoustic centroid affinity, LoRA readiness,
  auto-generated secret-free `taste_profile_learned.json`)
- `packages/orchestrator/prompt_compiler.py` (universal 3-block SCAPs, Cluster Blueprint prefix,
  safe auto-applied defaults that never select uncached LoRAs, Camelot-to-musical conversion)
- `packages/workers/modal_worker.py` (`_filter_supported_kwargs`, `_run_acestep_v15_handler`
  native BPM/keyscale/timesignature/reference_audio/batch_size/2000-char captions, and
  `rank_synthesis_candidates` Best-of-N reranking)
- `packages/orchestrator/runner.py`, `adversarial_critic.py`, & `autopilot_producer.py`
  (`quality_mode="studio"` -> 2 candidates/10 steps, Sound Cluster reference timbre staging,
  `stemfx_transfer` sub-bass-safe full-mix routing, `lavasr_vocal_restore` vocal-only guard,
  bounded critic taste calibration, and Autopilot soft-positive Shortlist feedback)
- `packages/orchestrator/dataset_clusterer.py` & `open_dataset_bridge.py` (cosine K-Means++
  clustering + outlier pruning, 48 kHz SCAPs LoRA export + silence gate, commercial allowlist &
  strict CC-BY-NC quarantine)
- `docs/index.html` & GitHub Actions workflow guardrails
"""

from __future__ import annotations

import json
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

import packages.orchestrator.runner as runner_mod
import packages.workers.modal_worker as modal_worker_mod
from packages.contracts import DSPAnalysisReport
from packages.orchestrator.adversarial_critic import evaluate_adversarial_critic
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.orchestrator.dataset_clusterer import (
    VaultTrackDNA,
    cluster_sonic_vault,
    export_acestep_lora_bundle,
)
from packages.orchestrator.open_dataset_bridge import (
    NonCommercialDatasetBlockedError,
    enforce_dataset_license_gate,
    extract_pdmx_cadence_priors,
    fetch_cleared_freesound_cc0_metadata,
    list_commercial_safe_datasets,
)
from packages.orchestrator.prompt_compiler import (
    camelot_to_musical_key,
    compile_taste_scaps_prompt,
)
from packages.orchestrator.taste_learner import (
    dsp_signature_to_vector,
    extract_dsp_signature,
    learn_producer_taste_profile,
    load_learned_taste_profile,
    score_candidate_taste_affinity,
)
from packages.orchestrator.taste_memory import TasteMemoryStore
from packages.workers.stemfx_bridge import LavaSRVocalStemOnlyError, restore_vocal_stem_lavasr

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_club_wav(
    path: Path,
    *,
    duration_sec: float = 2.5,
    sample_rate: int = 48000,
    sub_hz: float = 55.0,
    mid_hz: float = 440.0,
    amplitude: float = 0.35,
    clip: bool = False,
    silent: bool = False,
) -> Path:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    if silent:
        stereo = np.zeros((n, 2), dtype=np.float32)
    else:
        # 132 BPM pulse envelope + mono sub + stereo mid
        pulse = 0.65 + 0.35 * np.sin(2.0 * np.pi * (132.0 / 60.0) * t)
        sub = amplitude * 0.60 * np.sin(2.0 * np.pi * sub_hz * t) * pulse
        mid_l = amplitude * 0.30 * np.sin(2.0 * np.pi * mid_hz * t)
        mid_r = amplitude * 0.30 * np.sin(2.0 * np.pi * (mid_hz * 1.12) * t)
        left = sub + mid_l
        right = sub + mid_r
        if clip:
            left = np.clip(left * 5.0, -1.0, 1.0)
            right = np.clip(right * 5.0, -1.0, 1.0)
        stereo = np.column_stack([left, right]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sample_rate, subtype="PCM_24", format="WAV")
    return path


def _make_dsp_report(
    *,
    bpm: float = 132.0,
    key_camelot: str = "3A",
    key_musical: str = "Bb minor",
    swing: float = 59.0,
    crest: float = 8.2,
    lufs: float = -8.9,
    sub_mono: float = 0.98,
) -> DSPAnalysisReport:
    return DSPAnalysisReport(
        bpm=bpm,
        bpm_confidence=0.92,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.4545, 0.9091, 1.3636],
        key_camelot=key_camelot,
        key_musical=key_musical,
        swing_ratio_pct=swing,
        integrated_lufs=lufs,
        true_peak_dbtp=-1.05,
        crest_factor_db=crest,
        sub_mono_correlation_120hz=sub_mono,
    )


def test_taste_learner_bayesian_strength_traits_affinity_and_lora_readiness(
    tmp_path: Path,
) -> None:
    """Verify Bayesian strength shift, trait extraction, centroid affinity, and LoRA readiness."""
    kept_sig = {
        "bpm": 132.0,
        "swing_ratio_pct": 60.0,
        "crest_factor_db": 8.4,
        "integrated_lufs": -8.8,
        "sub_mono_corr": 0.99,
        "spec_low": 0.72,
        "spec_mid": 0.56,
        "spec_high": 0.41,
    }
    killed_sig = {
        "bpm": 116.0,
        "swing_ratio_pct": 50.0,
        "crest_factor_db": 3.5,
        "integrated_lufs": -14.0,
        "sub_mono_corr": 0.35,
        "spec_low": 0.25,
        "spec_mid": 0.65,
        "spec_high": 0.72,
    }

    # Cold start returns neutral 0.50 affinity
    cold = learn_producer_taste_profile([])
    assert cold.confidence_stage == "cold_start"
    assert score_candidate_taste_affinity(kept_sig, cold, genre="uk_garage") == 0.5

    # Build 6 Kept + 2 Killed entries in TasteMemoryStore (auto-writes learned JSON)
    mem_path = tmp_path / "taste_memory.json"
    learned_path = tmp_path / "taste_profile_learned.json"
    store = TasteMemoryStore(json_path=mem_path, learned_profile_path=learned_path, env={})

    for idx in range(6):
        store.record_feedback(
            job_id=f"job-keep-{idx}",
            track_filename=f"ukg_weapon_{idx}.wav",
            verdict="keep",
            target_genre="uk_garage",
            critic_score=9.1,
            notes="tight 2-step pocket, clean mono sub, punchy drums, crisp vocals",
            engine="ace_step_15_xl",
            remix_strength=0.76,
            creative_prompt="dark UK garage club flip",
            dsp_signature=kept_sig,
            lora_adapter_name="dark_ukg_signature",
            pre_clean_vocals=True,
            stemfx_transfer=True,
            signal_source="explicit_user",
        )
    for idx in range(2):
        store.record_feedback(
            job_id=f"job-kill-{idx}",
            track_filename=f"muddy_fail_{idx}.wav",
            verdict="kill",
            target_genre="uk_garage",
            critic_score=5.2,
            notes="vocal bleed and metallic shimmer, too timid remix ghp_supersecret12345678",
            engine="ace_step_15_xl",
            remix_strength=0.35,
            dsp_signature=killed_sig,
            signal_source="explicit_user",
        )

    assert learned_path.is_file()
    raw_learned = learned_path.read_text(encoding="utf-8")
    assert "ghp_" not in raw_learned
    learned = load_learned_taste_profile(learned_path)
    assert learned is not None
    assert learned.total_keeps == 6
    assert learned.total_kills == 2
    assert learned.confidence_stage in ("calibrated", "personalized")

    priors = learned.for_genre("uk_garage")
    assert priors is not None
    # Optimal remix strength shifts well above baseline 0.65 toward Kept 0.76 and away from 0.35
    assert priors.optimal_remix_strength is not None
    assert priors.optimal_remix_strength > 0.70
    assert priors.lora_ready is True
    assert priors.lora_progress_pct >= 75
    assert priors.preferred_lora == "dark_ukg_signature"
    assert priors.recommended_pre_clean_vocals is True
    assert priors.recommended_stemfx_transfer is True

    assert any("2-step" in t or "mono sub" in t for t in learned.positive_traits)
    assert any("vocal bleed" in t or "metallic" in t for t in learned.negative_avoidances)

    kept_affinity = score_candidate_taste_affinity(kept_sig, learned, genre="uk_garage")
    killed_affinity = score_candidate_taste_affinity(killed_sig, learned, genre="uk_garage")
    assert kept_affinity > 0.70
    assert killed_affinity < 0.30

    # Verify signal_source weighting: explicit_user outweighs autopilot_shortlist
    explicit_higher = learn_producer_taste_profile(
        [
            {
                "verdict": "keep",
                "target_genre": "tech_house",
                "remix_strength": 0.82,
                "signal_source": "explicit_user",
            },
            {
                "verdict": "keep",
                "target_genre": "tech_house",
                "remix_strength": 0.42,
                "signal_source": "autopilot_shortlist",
            },
        ]
    )
    th_priors = explicit_higher.for_genre("tech_house")
    assert th_priors is not None and th_priors.optimal_remix_strength is not None
    assert th_priors.optimal_remix_strength > 0.66

    # extract_dsp_signature + vector sanity
    sig_from_report = extract_dsp_signature(_make_dsp_report())
    vec = dsp_signature_to_vector(sig_from_report)
    assert len(vec) == 8
    assert pytest.approx(float(np.linalg.norm(vec)), abs=1e-4) == 1.0


def test_prompt_compiler_scaps_cluster_prefix_and_safe_lora_guard() -> None:
    """Verify 3-block SCAPs, Cluster Blueprint prefix, Camelot, and uncached LoRA guard."""
    assert camelot_to_musical_key("3A") == "Bb minor"
    assert camelot_to_musical_key("8A") == "A minor"
    assert camelot_to_musical_key("12B") == "E major"

    learned = learn_producer_taste_profile(
        [
            {
                "verdict": "keep",
                "target_genre": "uk_garage",
                "remix_strength": 0.78,
                "notes": "tight 2-step pocket, clean mono sub",
                "lora_adapter_name": "my_custom_ukg.safetensors",
                "pre_clean_vocals": True,
                "stemfx_transfer": True,
                "signal_source": "explicit_user",
            }
            for _ in range(4)
        ]
        + [
            {
                "verdict": "kill",
                "target_genre": "uk_garage",
                "remix_strength": 0.32,
                "notes": "vocal bleed and metallic shimmer",
                "signal_source": "explicit_user",
            }
        ]
    )

    # Empty prompt still compiles guaranteed 3-block SCAPs and NEVER selects uncached LoRA
    compiled_uncached = compile_taste_scaps_prompt(
        target_genre="uk_garage",
        creative_prompt="",
        source_dsp=_make_dsp_report(bpm=133.0, key_camelot="3A", key_musical="Bb minor"),
        cluster_blueprint="punchy 2-step reference groove with warm FM organ",
        learned_profile=learned,
        auto_apply_taste=True,
        available_loras=[],
    )
    for block in ("[GLOBAL_METADATA]", "[VOCAL_DETAILS]", "[SECTION_ARRANGEMENT_EVOLUTION]"):
        assert block in compiled_uncached.scaps_prompt
    assert "Cluster Blueprint:" in compiled_uncached.scaps_prompt
    assert len(compiled_uncached.scaps_prompt) <= 1800
    assert compiled_uncached.taste_overrides_applied.get("lora_adapter_name") is None
    assert float(compiled_uncached.taste_overrides_applied["remix_strength"]) > 0.65
    assert compiled_uncached.taste_overrides_applied.get("pre_clean_vocals") is True
    assert "avoid:" not in compiled_uncached.scaps_prompt.lower()
    assert "vocal bleed" in compiled_uncached.negative_prompt.lower()
    assert compiled_uncached.guidance_method == "apg"

    # When LoRA IS cached in available_loras, auto-apply can select it; explicit flags win
    compiled_cached = compile_taste_scaps_prompt(
        target_genre="uk_garage",
        creative_prompt="keep it minimal",
        learned_profile=learned,
        auto_apply_taste=True,
        explicit_remix_strength=0.45,
        explicit_pre_clean_vocals=False,
        available_loras=["my_custom_ukg.safetensors"],
    )
    assert compiled_cached.taste_overrides_applied.get("lora_adapter_name") == (
        "my_custom_ukg.safetensors"
    )
    assert "remix_strength" not in compiled_cached.taste_overrides_applied
    assert "pre_clean_vocals" not in compiled_cached.taste_overrides_applied


def test_modal_worker_native_acestep_conditioning_and_best_of_n_reranking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _filter_supported_kwargs, native ACE-Step 1.5 params, and Best-of-N reranking."""

    @dataclass
    class _MiniParams:
        caption: str = ""
        bpm: int | None = None
        keyscale: str = ""

    filtered = modal_worker_mod._filter_supported_kwargs(
        _MiniParams,
        {"caption": "ok", "bpm": 132, "keyscale": "Bb minor", "unknown_future_arg": 999},
    )
    assert filtered == {"caption": "ok", "bpm": 132, "keyscale": "Bb minor"}

    # 1. Deterministic rank_synthesis_candidates picks clean taste-aligned candidate
    source_wav = _make_club_wav(tmp_path / "source.wav", sub_hz=55.0, mid_hz=440.0)
    cand_silent = _make_club_wav(tmp_path / "cand_silent.wav", silent=True)
    cand_clipped = _make_club_wav(tmp_path / "cand_clipped.wav", clip=True, mid_hz=1200.0)
    cand_clean = _make_club_wav(
        tmp_path / "cand_clean.wav",
        sub_hz=58.0,
        mid_hz=660.0,
        amplitude=0.32,
    )
    best_idx, best_path, rank_report = modal_worker_mod.rank_synthesis_candidates(
        [cand_silent, cand_clipped, cand_clean],
        source_wav_path=source_wav,
        target_genre="uk_garage",
        target_bpm=132.0,
        remix_strength=0.70,
    )
    assert best_idx == 2
    assert best_path == cand_clean
    assert rank_report["num_candidates"] == 3
    assert rank_report["selected_index"] == 2
    assert len(rank_report["candidates"]) == 3

    # 2. _run_acestep_v15_handler passes >500-char caption + native conditioning & batch_size
    captured_params: dict[str, Any] = {}
    captured_config: dict[str, Any] = {}

    class _FakeHandler:
        def initialize_service(self, **_kwargs: Any) -> tuple[str, bool]:
            return ("initialized", True)

    @dataclass
    class _FakeGenParams:
        task_type: str = "cover"
        caption: str = ""
        lyrics: str = ""
        duration: float = 10.0
        inference_steps: int = 8
        guidance_scale: float = 7.0
        seed: int = 42
        src_audio: str | None = None
        reference_audio: str | None = None
        audio_cover_strength: float = 0.5
        bpm: int | None = None
        keyscale: str = ""
        timesignature: str = ""
        infer_method: str = "ode"
        thinking: bool = False
        use_cot_caption: bool = False
        use_cot_metas: bool = False
        use_cot_language: bool = False
        repainting_start: float = 0.0
        repainting_end: float = 0.0

    @dataclass
    class _FakeGenConfig:
        batch_size: int = 1
        use_random_seed: bool = False
        seeds: list[int] | None = None
        audio_format: str = "wav"

    def _fake_generate_music(
        _handler: Any,
        _llm: Any,
        params: Any,
        config: Any,
        save_dir: str | None = None,
    ) -> Any:
        captured_params.update(params.__dict__)
        captured_config.update(config.__dict__)
        out_dir = Path(save_dir or tmp_path)
        c0 = _make_club_wav(out_dir / "gen_0.wav", silent=True)
        c1 = _make_club_wav(out_dir / "gen_1.wav", clip=True)
        c2 = _make_club_wav(out_dir / "gen_2.wav", sub_hz=60.0, mid_hz=620.0, amplitude=0.30)
        return types.SimpleNamespace(
            success=True,
            error=None,
            audios=[{"path": str(c0)}, {"path": str(c1)}, {"path": str(c2)}],
        )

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

    cache_dir = tmp_path / "cache"
    model_dir = cache_dir / "acestep-v15-xl-turbo"
    core_dir = cache_dir / "acestep-v15-core"
    for d in (model_dir, core_dir / "vae", core_dir / "Qwen3-Embedding-0.6B"):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")

    ref_wav = _make_club_wav(tmp_path / "ref_timbre.wav", sub_hz=52.0, mid_hz=520.0)
    out_wav = tmp_path / "winner_out.wav"
    long_scaps_prompt = (
        "[GLOBAL_METADATA] UK Garage 132 BPM Bb minor, tight 2-step shuffle, mono sub <120Hz. "
        + ("Warm analog Reese bass and crisp shuffled hats. " * 14)
        + "\n[VOCAL_DETAILS] Dry chopped foreground vocals with zero bleed."
        + "\n[SECTION_ARRANGEMENT_EVOLUTION] 8-bar club intro into high-impact drop."
    )
    assert len(long_scaps_prompt) > 650

    ranking_out: dict[str, Any] = {}
    res = modal_worker_mod._run_acestep_v15_handler(
        model_dir=model_dir,
        cache_dir=cache_dir,
        source_wav_path=source_wav,
        output_wav_path=out_wav,
        prompt=long_scaps_prompt,
        duration_sec=2.5,
        checkpoint_id="ACE-Music/acestep-v15-xl-turbo",
        routed_flash_to_xl_turbo=False,
        has_source_audio=True,
        retake_at_sec=None,
        remix_strength=0.72,
        lora_path=None,
        lora_scale=0.75,
        conditioning={
            "target_genre": "uk_garage",
            "bpm": 132.4,
            "key_musical": "Bb minor",
            "key_camelot": "3A",
            "num_candidates": 3,
            "inference_steps": 12,
        },
        reference_wav_path=ref_wav,
        ranking_out=ranking_out,
    )
    assert res is not None
    ran_ok, fb_reason, _mode, _ckpt = res
    assert ran_ok is True
    assert fb_reason is None
    assert out_wav.is_file()
    assert 200 <= len(captured_params["caption"]) <= 600
    assert captured_params["bpm"] == 132
    assert captured_params["keyscale"] == "Bb minor"
    assert captured_params["timesignature"] == "4"
    assert captured_params["reference_audio"] == str(ref_wav)
    assert captured_params["infer_method"] == "ode"
    assert captured_params["inference_steps"] == 12
    assert captured_config["batch_size"] == 3
    assert ranking_out["num_candidates"] == 3
    assert ranking_out["selected_index"] == 2


def test_runner_critic_and_autopilot_compounding_quality_wiring(
    tmp_path: Path,
) -> None:
    """Verify quality_mode, StemFX routing, LavaSR guard, critic calibration & Autopilot."""
    # 1. Quality mode resolution
    assert runner_mod._resolve_quality_mode("fast") == ("fast", 1, 8)
    assert runner_mod._resolve_quality_mode("studio") == ("studio", 3, 10)
    assert runner_mod._resolve_quality_mode("master") == ("master", 4, 12)
    assert runner_mod._resolve_quality_mode("unknown") == ("fast", 1, 8)

    # 2. LavaSR vocal-only guard blocks full mixes
    full_mix = _make_club_wav(tmp_path / "full_mix.wav")
    with pytest.raises(LavaSRVocalStemOnlyError):
        restore_vocal_stem_lavasr(full_mix, tmp_path / "bad_out.wav", stem_role="full_mix")

    # 3. Critic taste_affinity_score applies bounded [-0.4, +0.4] calibration
    base_critique = evaluate_adversarial_critic(
        full_mix,
        dsp_report=_make_dsp_report(),
        target_genre="uk_garage",
        is_private_unreleased=True,
        clap2_anchor_sim=0.72,
        taste_affinity_score=0.50,
    )
    high_aff = evaluate_adversarial_critic(
        full_mix,
        dsp_report=_make_dsp_report(),
        target_genre="uk_garage",
        is_private_unreleased=True,
        clap2_anchor_sim=0.72,
        taste_affinity_score=1.0,
    )
    low_aff = evaluate_adversarial_critic(
        full_mix,
        dsp_report=_make_dsp_report(),
        target_genre="uk_garage",
        is_private_unreleased=True,
        clap2_anchor_sim=0.72,
        taste_affinity_score=0.0,
    )
    assert high_aff.taste_affinity_score == 1.0
    assert low_aff.taste_affinity_score == 0.0
    assert 0.0 <= (high_aff.overall_score - base_critique.overall_score) <= 0.41
    assert 0.0 <= (base_critique.overall_score - low_aff.overall_score) <= 0.41

    # 4. Autopilot seeds Attempt 1 from learned taste & auto-records soft-positive shortlist win
    mem_path = tmp_path / "ap_taste_memory.json"
    learned_path = tmp_path / "ap_taste_learned.json"
    store = TasteMemoryStore(json_path=mem_path, learned_profile_path=learned_path, env={})
    prior_sig = extract_dsp_signature(_make_dsp_report())
    for i in range(4):
        store.record_feedback(
            job_id=f"prior-{i}",
            track_filename=f"prior_{i}.wav",
            verdict="keep",
            target_genre="uk_garage",
            critic_score=9.0,
            notes="tight 2-step pocket, clean mono sub",
            engine="ace_step_15_xl",
            remix_strength=0.80,
            dsp_signature=prior_sig,
            pre_clean_vocals=True,
            stemfx_transfer=True,
            signal_source="explicit_user",
        )

    seen_attempt_kwargs: list[dict[str, Any]] = []

    def _fake_executor(req: dict[str, Any]) -> AttemptRunOutcome:
        seen_attempt_kwargs.append(dict(req))
        return AttemptRunOutcome(
            job_id="ap-job-1",
            audio_path=full_mix,
            aiff_path=full_mix,
            mp3_path=full_mix,
            clap2_anchor_sim=0.74,
            estimated_cost_usd=0.05,
            is_fallback=False,
            engine_used="ace_step_15_xl",
        )

    ap_res = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=("demo.wav",),
            target_genre="uk_garage",
            engine="ace_step_15_xl",
            target_tracks=1,
            max_attempts=2,
            pass_score_threshold=3.0,
            session_budget_cap_usd=1.0,
            digest_path=tmp_path / "digest.json",
            summary_path=tmp_path / "SUMMARY.md",
            latest_status_path=tmp_path / "latest_status.json",
            run_history_path=tmp_path / "run_history.json",
            taste_memory_path=mem_path,
            is_private_unreleased=True,
        ),
        taste_store=store,
        attempt_executor=_fake_executor,
        critic_evaluator=None,
        modal_monthly_spend_usd=0.0,
        env={},
    )
    assert ap_res.status == "completed"
    assert len(ap_res.shortlist_winners) == 1
    assert len(seen_attempt_kwargs) == 1
    assert seen_attempt_kwargs[0]["remix_strength"] > 0.70
    assert seen_attempt_kwargs[0]["pre_clean_vocals"] is True
    assert seen_attempt_kwargs[0]["stemfx_transfer"] is True
    assert seen_attempt_kwargs[0]["quality_mode"] == "studio"
    first_attempt = ap_res.digest["tracks"][0]["attempts"][0]
    assert first_attempt["taste_affinity_score"] is not None

    # Soft-positive shortlist win was auto-recorded into TasteMemoryStore
    entries = store.list_feedback()
    assert any(e.signal_source == "autopilot_shortlist" and e.verdict == "keep" for e in entries)
    digest_doc = json.loads((tmp_path / "digest.json").read_text(encoding="utf-8"))
    assert "learned_taste_summary" in digest_doc

    # 5. Runner wires quality_mode="studio", reference timbre key, and full-mix StemFX cleanly
    ref_wav = _make_club_wav(tmp_path / "ref_ukg.wav", sub_hz=55.0, mid_hz=440.0)
    seen_modal_calls: list[dict[str, Any]] = []

    class _FakeDrive:
        def __init__(self) -> None:
            self.files: dict[str, Path] = {"src-id": full_mix, "ref-id": ref_wav}

        def get_file_metadata(self, file_id: str) -> Any:
            p = self.files.get(file_id, full_mix)
            return types.SimpleNamespace(
                file_id=file_id,
                name=p.name,
                mime_type="audio/wav",
                size_bytes=p.stat().st_size,
            )

        def list_input_tracks(self) -> list[Any]:
            return [
                types.SimpleNamespace(
                    file_id="src-id",
                    name="demo.wav",
                    mime_type="audio/wav",
                    size_bytes=full_mix.stat().st_size,
                )
            ]

        def list_reference_tracks(self, *, create_if_missing: bool = True) -> list[Any]:
            _ = create_if_missing
            return [
                types.SimpleNamespace(
                    file_id="ref-id",
                    name="ref_ukg.wav",
                    mime_type="audio/wav",
                    size_bytes=ref_wav.stat().st_size,
                )
            ]

        def download_track(self, file_id: str, dest: Path, **_kwargs: Any) -> tuple[Path, str]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = self.files.get(file_id, full_mix).read_bytes()
            dest.write_bytes(data)
            return dest, "0" * 64

        def upload_output(
            self,
            local_path: Path,
            remote_name: str | None = None,
            **_kwargs: Any,
        ) -> Any:
            @dataclass
            class _UploadedEntry:
                file_id: str
                name: str
                web_view_link: str

            name = remote_name or local_path.name
            return _UploadedEntry(
                file_id=f"up-{name}",
                name=name,
                web_view_link=f"https://drive.google.com/file/d/up-{name}/view",
            )

        def close(self) -> None:
            return None

    class _FakeB2:
        provider = "backblaze_b2"
        config = types.SimpleNamespace(
            bucket_name="fake-b2-bucket",
            endpoint_url="https://s3.us-west-004.backblazeb2.com",
            access_key_id="fake-key",
            secret_access_key="fake-secret",
            region_name="us-west-004",
            provider="backblaze_b2",
        )

        def __init__(self) -> None:
            self.uploaded: dict[str, bytes] = {}

        def upload_file(self, local_path: Path, key: str, **_kwargs: Any) -> str:
            self.uploaded[key] = local_path.read_bytes()
            return f"s3://fake-b2-bucket/{key}"

        def download_file(self, key: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(self.uploaded.get(key, full_mix.read_bytes()))
            return dest

        def delete_object(self, key: str) -> None:
            self.uploaded.pop(key, None)

        def delete_prefix(self, prefix: str) -> int:
            keys = [k for k in list(self.uploaded) if k.startswith(prefix)]
            for k in keys:
                self.uploaded.pop(k, None)
            return len(keys)

    class _FakeStore:
        def __init__(self) -> None:
            self._ticket: Any = None

        def apply_schema(self) -> None:
            return None

        def seed_genre_recipes(self) -> None:
            return None

        def upsert_job_ticket(self, ticket: Any) -> Any:
            self._ticket = ticket
            return ticket

        def acquire_lease(self, *_args: Any, **_kwargs: Any) -> Any:
            return self._ticket

        def log_critic_reward(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def release_lease(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def close(self) -> None:
            return None

    fake_b2 = _FakeB2()

    def _fake_modal_invoke(**kwargs: Any) -> dict[str, Any]:
        seen_modal_calls.append(dict(kwargs))
        out_key = str(kwargs["b2_output_key"])
        fake_b2.uploaded[out_key] = full_mix.read_bytes()
        return {
            "status": "completed",
            "mode": "neural",
            "is_fallback": False,
            "engine_used": "ace_step_15_xl",
            "checkpoint": "ACE-Music/acestep-v15-xl-turbo",
            "b2_output_key": out_key,
            "reference_timbre_used": bool(kwargs.get("b2_reference_audio_key")),
            "candidate_ranking": {
                "num_candidates": int(kwargs["conditioning"]["num_candidates"]),
                "selected_index": 1,
                "winner_score": 0.87,
                "candidates": [],
            },
        }

    summary_path = tmp_path / "runner_summary.md"
    latest_path = tmp_path / "runner_latest.json"
    history_path = tmp_path / "runner_history.json"
    result = runner_mod.run_cli_orchestration(
        filename="demo.wav",
        genre="uk_garage",
        engine="ace_step_15_xl",
        creative_prompt="punchy UKG flip",
        main_drive_file_id="src-id",
        reference_cluster_json=json.dumps(
            [{"filename": "ref_ukg.wav", "drive_file_id": "ref-id", "weight": 1.0}]
        ),
        cluster_matchering_enabled=False,
        stemfx_transfer=True,
        quality_mode="studio",
        auto_apply_taste=True,
        taste_memory_path=mem_path,
        rights_confirmed=True,
        private_unreleased=True,
        summary_path=summary_path,
        latest_status_path=latest_path,
        run_history_path=history_path,
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        b2_client=fake_b2,  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        modal_synth_invoker=_fake_modal_invoke,
        env={"MODAL_TOKEN_ID": "test-id", "MODAL_TOKEN_SECRET": "test-secret"},
    )
    assert result.ticket.status == "completed"
    assert len(seen_modal_calls) == 1
    modal_call = seen_modal_calls[0]
    assert modal_call["conditioning"]["num_candidates"] == 3
    assert modal_call["conditioning"]["inference_steps"] == 10
    assert modal_call["conditioning"]["b2_reference_audio_key"]
    assert "[GLOBAL_METADATA]" in modal_call["conditioning"]["scaps_prompt"]
    assert "Cluster Blueprint:" in modal_call["conditioning"]["scaps_prompt"]
    assert "lufs" not in modal_call["conditioning"]["text_prompt"].lower()

    latest_doc = json.loads(latest_path.read_text(encoding="utf-8"))
    assert latest_doc["quality_mode"] == "studio"
    assert latest_doc["candidate_ranking"]["num_candidates"] == 3
    assert latest_doc["stemfx_telemetry"]["applied"] is True
    # Full-mix StemFX used club-safe drums bus (32 Hz HPF), NOT 95 Hz other + double vocals
    assert latest_doc["stemfx_telemetry"]["stems_processed"] == ["drums"]


def test_dataset_clusterer_and_open_dataset_license_quarantine(tmp_path: Path) -> None:
    """Verify cosine K-Means++ clustering, outlier pruning, LoRA export, and CC-BY-NC blocking."""
    # 1. Cosine K-Means++ clusters 2 genres cleanly and prunes an outlier
    ukg_tracks = []
    for idx in range(6):
        wav = _make_club_wav(
            tmp_path / f"ukg_{idx}.wav", duration_sec=6.2, sub_hz=55.0, mid_hz=440.0
        )
        sig = {
            "bpm": 132.0 + idx * 0.2,
            "swing_ratio_pct": 60.0,
            "crest_factor_db": 8.2,
            "integrated_lufs": -8.9,
            "sub_mono_corr": 0.99,
            "spec_low": 0.72,
            "spec_mid": 0.55,
            "spec_high": 0.42,
        }
        vec = dsp_signature_to_vector(sig)
        ukg_tracks.append(
            VaultTrackDNA(
                path=wav,
                filename=wav.name,
                bpm=132.0 + idx * 0.2,
                key_camelot="3A",
                key_musical="Bb minor",
                swing_ratio_pct=60.0,
                crest_factor_db=8.2,
                integrated_lufs=-8.9,
                sub_mono_corr=0.99,
                spectral_profile=(0.72, 0.55, 0.42),
                dsp_signature=sig,
                vector=vec,
            )
        )
    outlier_wav = _make_club_wav(tmp_path / "outlier_ambient.wav", duration_sec=4.2, silent=True)
    outlier_sig = {
        "bpm": 72.0,
        "swing_ratio_pct": 50.0,
        "crest_factor_db": 16.0,
        "integrated_lufs": -24.0,
        "sub_mono_corr": 0.05,
        "spec_low": 0.05,
        "spec_mid": 0.20,
        "spec_high": 0.97,
    }
    outlier_vec = dsp_signature_to_vector(outlier_sig)
    outlier = VaultTrackDNA(
        path=outlier_wav,
        filename=outlier_wav.name,
        bpm=72.0,
        key_camelot="1A",
        key_musical="Ab minor",
        swing_ratio_pct=50.0,
        crest_factor_db=16.0,
        integrated_lufs=-24.0,
        sub_mono_corr=0.05,
        spectral_profile=(0.05, 0.20, 0.97),
        dsp_signature=outlier_sig,
        vector=outlier_vec,
    )

    clustered = cluster_sonic_vault(
        [*ukg_tracks, outlier],
        max_clusters=1,
        outlier_cosine_threshold=0.80,
        target_genre="uk_garage",
    )
    assert len(clustered.clusters) == 1
    assert len(clustered.pruned_outliers) == 1
    assert clustered.pruned_outliers[0].filename == "outlier_ambient.wav"

    # 2. Export 48 kHz 24-bit stereo SCAPs LoRA bundle + silence gate + lora_ready
    bundle_dir = tmp_path / "lora_bundle"
    manifest = export_acestep_lora_bundle(
        clustered.clusters[0],
        bundle_dir,
        style_name="booly_dark_ukg",
        target_genre="uk_garage",
        segment_sec=2.0,
        min_rms_db=-34.0,
    )
    assert manifest.lora_ready is True
    assert manifest.segment_count == 18
    meta_lines = (bundle_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(meta_lines) == 18
    first_rec = json.loads(meta_lines[0])
    assert "[GLOBAL_METADATA]" in first_rec["caption"]
    assert "[VOCAL_DETAILS]" in first_rec["caption"]
    assert "[SECTION_ARRANGEMENT_EVOLUTION]" in first_rec["caption"]
    seg_info = sf.info(first_rec["audio_path"])
    assert seg_info.samplerate == 48000
    assert seg_info.channels == 2

    # Silent track is rejected by -34 dBFS RMS gate
    silent_cluster = cluster_sonic_vault([outlier], max_clusters=1).clusters[0]
    silent_manifest = export_acestep_lora_bundle(
        silent_cluster,
        tmp_path / "silent_bundle",
        style_name="silent_test",
        segment_sec=4.0,
        min_rms_db=-34.0,
    )
    assert silent_manifest.segment_count == 0
    assert silent_manifest.rejected_silent_segments >= 1
    assert silent_manifest.lora_ready is False

    # 3. Commercial-safe dataset allowlist vs strict CC-BY-NC quarantine
    safe_ids = {d.dataset_id for d in list_commercial_safe_datasets()}
    assert {"openmusic_cc0", "openmusic_pdmx", "freesound_cc0"}.issubset(safe_ids)
    for safe_id in ("openmusic_cc0", "openmusic_pdmx", "freesound_cc0"):
        gate = enforce_dataset_license_gate(safe_id, allow_noncommercial_private_prep=False)
        assert gate["commercial_release_allowed"] is True
        assert gate["license_stamp"] == "COMMERCIAL_SAFE"

    for nc_id in ("mtg_jamendo", "fma_mixed", "musdb18_hq", "gigamidi"):
        with pytest.raises(NonCommercialDatasetBlockedError):
            enforce_dataset_license_gate(nc_id, allow_noncommercial_private_prep=False)
        stamped = enforce_dataset_license_gate(nc_id, allow_noncommercial_private_prep=True)
        assert stamped["commercial_release_allowed"] is False
        assert stamped["license_stamp"] == "NON_COMMERCIAL_PRIVATE_PREP_ONLY"

    # Freesound CC0 fetcher filters out any non-CC0 item even if injected
    cc0_rows = fetch_cleared_freesound_cc0_metadata(
        "uk garage snare",
        fetcher=lambda _url: {
            "results": [
                {
                    "id": 1,
                    "name": "snare_cc0.wav",
                    "duration": 0.4,
                    "tags": ["ukg", "snare"],
                    "license": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "url": "https://freesound.org/s/1/",
                },
                {
                    "id": 2,
                    "name": "snare_nc.wav",
                    "duration": 0.4,
                    "tags": ["snare"],
                    "license": "https://creativecommons.org/licenses/by-nc/4.0/",
                    "url": "https://freesound.org/s/2/",
                },
            ]
        },
    )
    assert len(cc0_rows) == 1
    assert cc0_rows[0]["name"] == "snare_cc0.wav"

    pdmx_priors = extract_pdmx_cadence_priors(
        [
            {"key": "Bb minor", "chords": ["Bbm7", "GbMaj7", "Fm7", "Bbm7"], "bpm": 132},
            {"key": "Bb minor", "chords": ["Bbm7", "GbMaj7", "Fm7", "Bbm7"], "bpm": 134},
        ],
        target_genre="uk_garage",
    )
    assert pdmx_priors["commercial_release_allowed"] is True
    assert pdmx_priors["top_keys"][0] == "Bb minor"


def test_studio_html_and_workflow_compounding_taste_guardrails() -> None:
    """Verify docs/index.html & workflows honor all Audio-swarm hard boundaries."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    html_lower = html.lower()

    # Required new UI controls & telemetry bindings
    for token in (
        "qualityModeChips",
        "autoApplyTasteCheck",
        "quality_mode",
        "auto_apply_taste",
        "docs/taste_profile_learned.json",
        "Learned Producer Brain",
        "learnedTasteBrainCard",
        "tasteBrainStageBadge",
        "loraReadinessBar",
    ):
        assert token in html, f"Missing expected Studio token: {token}"

    # Zero banned browser APIs or secret prefixes
    for banned in (
        "audiocontext",
        "webkitaudiocontext",
        "<audio",
        "<canvas",
        "webgl",
        "ghp_",
        "github_pat_",
        "aizasy",
        "sk-",
    ):
        assert banned not in html_lower, f"Forbidden token found in docs/index.html: {banned}"

    # Every repository_dispatch client_payload must have strictly 1 top-level key (`job`)
    dispatch_matches = re.findall(r"client_payload:\s*\{([^}]+)\}", html)
    assert len(dispatch_matches) >= 3
    for body in dispatch_matches:
        assert re.fullmatch(r"\s*job(?:\s*:\s*[A-Za-z_][A-Za-z0-9_]*)?\s*", body), (
            f"Non-1-key client_payload detected: {body!r}"
        )

    # All workflows: zero schedule:, <= 25 workflow_dispatch inputs, zero raw ${{ }} in run:
    for wf_path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        triggers = wf.get("on", wf.get(True, {}))
        assert "schedule" not in triggers, f"Forbidden schedule: in {wf_path.name}"
        wd = triggers.get("workflow_dispatch") if isinstance(triggers, dict) else None
        if isinstance(wd, dict):
            inputs = wd.get("inputs") or {}
            assert len(inputs) <= 25, f"Too many inputs in {wf_path.name}: {len(inputs)}"
        for job in (wf.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                assert "${{" not in str(step.get("run") or ""), (
                    f"Unquoted GitHub expression in run: of {wf_path.name}"
                )
