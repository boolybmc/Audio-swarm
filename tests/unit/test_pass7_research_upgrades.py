"""Deterministic offline unit tests for Pass 7: Research-Winning Audio Model Upgrades.

Verifies:
- SubRoformer 48kHz 4-stem warmup, routing, strict mode, and MUSDB18-HQ dataset_license_notice
- CC-BY-NC 4.0 commercial quarantine enforcement (facebook/DeFormer & MuScriptor)
- LavaSR v2 vocal-stem-only guard & 48 kHz restoration (Apache-2.0, <500 MB VRAM)
- StemFX + MultiAFx reference style embeddings, human-readable FX chains & B2 Modal hook
- SCAPs 3-block structured captions ([GLOBAL_METADATA], [VOCAL_DETAILS],
  [SECTION_ARRANGEMENT_EVOLUTION])
- MuseCritic critique-before-score JSON schema order + Audiobox Aesthetics (CC-BY 4.0) + CLAP2-L
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

import packages.workers.modal_worker as modal_worker_module
from packages.orchestrator import (
    ADVERSARIAL_CRITIC_JSON_SCHEMA,
    AUDIOBOX_AESTHETICS_LICENSE,
    CLAP2_MODEL_ID,
    SCAPS_REQUIRED_BLOCKS,
    build_deterministic_cluster_blueprint,
    compute_audiobox_aesthetics,
    compute_clap2_metrics,
    evaluate_adversarial_critic,
    generate_cluster_blueprint,
)
from packages.workers import (
    LAVASR_LICENSE,
    LAVASR_MAX_VRAM_MB,
    MODAL_SUBROFORMER_REPO,
    NONCOMMERCIAL_PRIVATE_PREP_STAMP,
    STEMFX_REPO_ID,
    LavaSRVocalStemOnlyError,
    apply_stemfx_transfer,
    enforce_noncommercial_private_prep_guard,
    execute_modal_lavasr_vocal_restore,
    execute_modal_stem_separation,
    execute_modal_stemfx_transfer,
    execute_modal_warmup_weights,
    execute_noncommercial_experimental_tool,
    inspect_model_cache_inventory,
    restore_vocal_stem_lavasr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_wav(
    path: Path,
    *,
    duration_sec: float = 2.0,
    sample_rate: int = 48000,
    freq_hz: float = 440.0,
) -> Path:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sub = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
    mid_l = 0.16 * np.sin(2.0 * np.pi * freq_hz * t)
    mid_r = 0.16 * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)
    stereo = np.column_stack([sub + mid_l, sub + mid_r]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sample_rate, subtype="PCM_24", format="WAV")
    return path


class _FakeS3:
    def __init__(self, initial: dict[tuple[str, str], bytes] | None = None) -> None:
        self.objects: dict[tuple[str, str], bytes] = dict(initial or {})
        self.metadata: dict[tuple[str, str], dict[str, Any]] = {}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def upload_file(
        self,
        filename: str,
        bucket: str,
        key: str,
        ExtraArgs: dict[str, Any] | None = None,
    ) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()
        if ExtraArgs:
            self.metadata[(bucket, key)] = dict(ExtraArgs)


def test_subroformer_48k_warmup_routing_and_musdb18hq_license_notice(tmp_path: Path) -> None:
    """Verify SubRoformer warmup, routing, strict check, and MUSDB18-HQ license notice."""
    # 1. warmup_modal_weights.yml exposes `subroformer`
    warmup_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml").read_text(
            encoding="utf-8"
        )
    )
    triggers = warmup_wf.get("on", warmup_wf.get(True, {}))
    assert "schedule" not in triggers
    assert "subroformer" in triggers["workflow_dispatch"]["inputs"]["target"]["options"]

    # 2. Warmup caches archimickey/SubRoformer to /models_cache/subroformer & reports license notice
    downloaded_repos: list[tuple[str, Path]] = []

    def _fake_hf_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        downloaded_repos.append((repo_id, dest))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "subroformer_48k.ckpt").write_bytes(b"subroformer-weights")

    cache_root = tmp_path / "models_cache"
    inv = execute_modal_warmup_weights(
        target="subroformer",
        cache_dir=cache_root,
        hf_downloader=_fake_hf_dl,
    )
    assert downloaded_repos == [(MODAL_SUBROFORMER_REPO, cache_root / "subroformer")]
    assert inv["warmup_results"] == {"subroformer": "cached"}
    sub_entry = inv["models"]["subroformer"]
    assert sub_entry["cached"] is True
    assert sub_entry["repo_id"] == "archimickey/SubRoformer"
    assert "MUSDB18-HQ" in sub_entry["dataset_license_notice"]

    empty_inv = inspect_model_cache_inventory(tmp_path / "empty_cache")
    assert empty_inv["models"]["subroformer"]["cached"] is False
    assert "MUSDB18-HQ" in empty_inv["models"]["subroformer"]["dataset_license_notice"]

    # 3. execute_modal_stem_separation with subroformer_4stem_48k
    wav_file = _make_wav(tmp_path / "src.wav", duration_sec=2.0)
    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-p7",
        "access_key_id": "key-p7",
        "secret_access_key": "secret-p7",
    }
    fake_s3 = _FakeS3({("audio-swarm-p7", "staging/p7/src.wav"): wav_file.read_bytes()})

    # Strict mode raises when weights missing
    with pytest.raises(modal_worker_module.StrictNeuralExecutionError, match="subroformer"):
        execute_modal_stem_separation(
            b2_source_key="staging/p7/src.wav",
            b2_output_prefix="stems/p7/strict",
            separation_mode="subroformer_4stem_48k",
            strict_neural=True,
            b2_config=b2_cfg,
            cache_dir=tmp_path / "empty_cache",
            s3_client=fake_s3,
        )

    # Non-strict fallback produces all 4 stems + instrumental and attaches MUSDB18-HQ notice
    fb_res = execute_modal_stem_separation(
        b2_source_key="staging/p7/src.wav",
        b2_output_prefix="stems/p7/fb",
        separation_mode="subroformer_4stem_48k",
        strict_neural=False,
        b2_config=b2_cfg,
        cache_dir=tmp_path / "empty_cache",
        s3_client=fake_s3,
    )
    assert fb_res["separation_mode"] == "subroformer_4stem_48k"
    assert fb_res["model_mode"] == "dsp_midside_subroformer_fallback"
    assert fb_res["checkpoint"] == "archimickey/SubRoformer"
    assert "MUSDB18-HQ" in fb_res["dataset_license_notice"]
    assert set(fb_res["stems_b2_keys"].keys()) == {
        "vocals",
        "drums",
        "bass",
        "other",
        "instrumental",
    }

    # Injected neural runner returns subroformer_4stem_48k_gpu + dataset_license_notice
    def _mock_subroformer(
        src: Path, mode: str, out_dir: Path, _cache: Path
    ) -> tuple[dict[str, Path], None]:
        assert mode == "subroformer_4stem_48k"
        stems: dict[str, Path] = {}
        for role in ("vocals", "drums", "bass", "other", "instrumental"):
            p = out_dir / f"{role}.wav"
            p.write_bytes(src.read_bytes())
            stems[role] = p
        return stems, None

    gpu_res = execute_modal_stem_separation(
        b2_source_key="staging/p7/src.wav",
        b2_output_prefix="stems/p7/gpu",
        separation_mode="subroformer_4stem_48k",
        strict_neural=True,
        b2_config=b2_cfg,
        cache_dir=cache_root,
        s3_client=fake_s3,
        separator_runner=_mock_subroformer,
    )
    assert gpu_res["is_fallback"] is False
    assert gpu_res["model_mode"] == "subroformer_4stem_48k_gpu"
    assert "MUSDB18-HQ" in gpu_res["dataset_license_notice"]
    zip_meta = fake_s3.metadata[("audio-swarm-p7", "stems/p7/gpu/stems.zip")]["Metadata"]
    assert "MUSDB18-HQ" in zip_meta["dataset_license_notice"]


def test_noncommercial_cc_by_nc_quarantine_enforcement(tmp_path: Path) -> None:
    """Verify DeFormer 12-stem & MuScriptor refuse commercial use and stamp private DJ prep."""
    src_wav = _make_wav(tmp_path / "dubplate.wav", duration_sec=1.0)

    # Default allow_noncommercial_private_prep=False MUST refuse both CC-BY-NC 4.0 tools
    for tool_id in ("deformer_12stem", "muscriptor_audio_to_midi"):
        with pytest.raises(
            modal_worker_module.NonCommercialLicenseQuarantineError, match=r"CC-BY-NC-4\.0"
        ):
            enforce_noncommercial_private_prep_guard(tool_id)
        with pytest.raises(
            modal_worker_module.NonCommercialLicenseQuarantineError, match="private DJ prep"
        ):
            execute_noncommercial_experimental_tool(
                tool_id,
                src_wav,
                tmp_path / f"blocked_{tool_id}",
                allow_noncommercial_private_prep=False,
            )

    # Explicit allow_noncommercial_private_prep=True runs and stamps outputs strictly
    out_def = execute_noncommercial_experimental_tool(
        "deformer_12stem",
        src_wav,
        tmp_path / "private_deformer",
        allow_noncommercial_private_prep=True,
    )
    assert out_def["repo_id"] == "facebook/DeFormer"
    assert out_def["upstream_license"] == "CC-BY-NC-4.0"
    assert out_def["license_stamp"] == NONCOMMERCIAL_PRIVATE_PREP_STAMP
    assert out_def["commercial_release_allowed"] is False
    stamp_file = Path(out_def["license_stamp_file"])
    assert stamp_file.is_file()
    assert NONCOMMERCIAL_PRIVATE_PREP_STAMP in stamp_file.read_text(encoding="utf-8")

    out_mus = execute_noncommercial_experimental_tool(
        "muscriptor_audio_to_midi",
        src_wav,
        tmp_path / "private_muscriptor",
        allow_noncommercial_private_prep=True,
    )
    assert out_mus["repo_id"] == "MuScriptor"
    assert out_mus["license_stamp"] == "NON_COMMERCIAL_PRIVATE_PREP_ONLY"
    assert out_mus["commercial_release_allowed"] is False


def test_lavasr_v2_vocal_stem_only_guard_and_48k_restoration(tmp_path: Path) -> None:
    """Verify LavaSR v2 refuses full mixes/non-vocals and restores isolated vocal stems to 48k."""
    muffled_vocal = _make_wav(tmp_path / "muffled_acapella.wav", sample_rate=16000, freq_hz=880.0)
    out_vocal = tmp_path / "restored_vocal_48k.wav"

    # Refuses full mixes & all non-vocal stem roles
    for forbidden_role in ("full_mix", "mix", "instrumental", "drums", "bass", "other", ""):
        with pytest.raises(LavaSRVocalStemOnlyError, match="isolated vocal stems"):
            restore_vocal_stem_lavasr(muffled_vocal, out_vocal, stem_role=forbidden_role)

    # Succeeds on isolated vocal stem & upsamples/restores to 48 kHz
    res = restore_vocal_stem_lavasr(muffled_vocal, out_vocal, stem_role="vocals")
    assert res.applied is True
    assert res.stem_role == "vocals"
    assert res.sample_rate == 48000
    assert res.license == LAVASR_LICENSE == "Apache-2.0"
    assert res.vram_budget_mb <= LAVASR_MAX_VRAM_MB == 500
    assert out_vocal.is_file()
    info = sf.info(str(out_vocal))
    assert info.samplerate == 48000

    # Modal B2 hook also enforces vocal-only guard
    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-p7",
        "access_key_id": "key-p7",
        "secret_access_key": "secret-p7",
    }
    fake_s3 = _FakeS3({("audio-swarm-p7", "stems/p7/vocals.wav"): muffled_vocal.read_bytes()})
    with pytest.raises(LavaSRVocalStemOnlyError):
        execute_modal_lavasr_vocal_restore(
            b2_vocal_key="stems/p7/vocals.wav",
            b2_output_key="stems/p7/bad.wav",
            stem_role="full_mix",
            b2_config=b2_cfg,
            s3_client=fake_s3,
        )

    modal_res = execute_modal_lavasr_vocal_restore(
        b2_vocal_key="stems/p7/vocals.wav",
        b2_output_key="stems/p7/vocals_48k.wav",
        stem_role="acapella",
        b2_config=b2_cfg,
        s3_client=fake_s3,
    )
    assert modal_res["applied"] is True
    assert modal_res["sample_rate"] == 48000
    assert ("audio-swarm-p7", "stems/p7/vocals_48k.wav") in fake_s3.objects


def test_stemfx_multiafx_chain_telemetry_and_modal_hook(tmp_path: Path) -> None:
    """Verify StemFX extracts 4-stem embeddings, predicts readable chains, and renders mix."""
    stems = {
        "drums": _make_wav(tmp_path / "drums.wav", freq_hz=220.0),
        "bass": _make_wav(tmp_path / "bass.wav", freq_hz=65.0),
        "vocals": _make_wav(tmp_path / "vocals.wav", freq_hz=880.0),
        "other": _make_wav(tmp_path / "other.wav", freq_hz=520.0),
    }
    ref1 = _make_wav(tmp_path / "ref1.wav", freq_hz=330.0)
    ref2 = _make_wav(tmp_path / "ref2.wav", freq_hz=660.0)
    out_mix = tmp_path / "stemfx_mix.wav"

    res = apply_stemfx_transfer(
        stems,
        [ref1, ref2],
        [0.7, 0.3],
        out_mix,
        target_genre="uk_garage",
    )
    assert res.applied is True
    assert res.checkpoint == STEMFX_REPO_ID == "barry-mir/stemfx"
    assert set(res.stems_processed) == {"drums", "bass", "vocals", "other"}
    assert set(res.reference_style_embeddings.keys()) == {"drums", "bass", "vocals", "other"}
    assert res.predicted_fx_chains["bass"]["stereo_width"] == 0.0  # Mono sub/bass invariant
    assert len(res.fx_chain_summary) == 4
    assert any("drums: HPF" in line for line in res.fx_chain_summary)
    assert out_mix.is_file() and out_mix.stat().st_size > 0

    # Modal B2 hook renders & uploads with deterministic passthrough option
    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-p7",
        "access_key_id": "key-p7",
        "secret_access_key": "secret-p7",
    }
    fake_s3 = _FakeS3(
        {
            ("audio-swarm-p7", "stems/drums.wav"): stems["drums"].read_bytes(),
            ("audio-swarm-p7", "stems/bass.wav"): stems["bass"].read_bytes(),
            ("audio-swarm-p7", "stems/vocals.wav"): stems["vocals"].read_bytes(),
            ("audio-swarm-p7", "stems/other.wav"): stems["other"].read_bytes(),
            ("audio-swarm-p7", "refs/r1.wav"): ref1.read_bytes(),
        }
    )
    modal_fx = execute_modal_stemfx_transfer(
        stem_b2_keys={
            "drums": "stems/drums.wav",
            "bass": "stems/bass.wav",
            "vocals": "stems/vocals.wav",
            "other": "stems/other.wav",
        },
        ref_b2_keys=["refs/r1.wav"],
        b2_output_key="mix/stemfx_out.wav",
        target_genre="speed_garage",
        b2_config=b2_cfg,
        s3_client=fake_s3,
        passthrough=True,
    )
    assert modal_fx["applied"] is True
    assert modal_fx["mode"] == "stemfx_passthrough"
    assert ("audio-swarm-p7", "mix/stemfx_out.wav") in fake_s3.objects


def test_scaps_three_block_blueprint_and_musecritic_audiobox_clap2_fusion(tmp_path: Path) -> None:
    """Verify 3-block SCAPs captions, MuseCritic schema order, Audiobox & CLAP2-L fusion."""
    # 1. SCAPs 3-block caption from deterministic DSP & Gemini paths
    dna = {
        "target_bpm": 134.0,
        "target_key_camelot": "8A",
        "target_key_musical": "A minor",
        "target_swing_ratio": 59.5,
        "target_lufs": -8.4,
        "target_crest_factor_db": 8.1,
        "target_sub_mono_120hz": 0.98,
        "spectral_band_profile": [0.65, 0.55, 0.25],
    }
    refs = [{"filename": "ref_ukg.wav", "weight": 1.0}]
    det_bp = build_deterministic_cluster_blueprint(dna, refs, target_genre="uk_garage")
    for block_tag in SCAPS_REQUIRED_BLOCKS:
        assert block_tag in det_bp
    assert det_bp.index("[GLOBAL_METADATA]") < det_bp.index("[VOCAL_DETAILS]")
    assert det_bp.index("[VOCAL_DETAILS]") < det_bp.index("[SECTION_ARRANGEMENT_EVOLUTION]")

    class _FakeModels:
        @staticmethod
        def generate_content(**_kwargs: Any) -> Any:
            return type("_R", (), {"text": "Punchy UKG 2-step groove with warm mono Reese sub."})()

    gem_bp, gem_src = generate_cluster_blueprint(
        dna,
        refs,
        target_genre="uk_garage",
        is_private_unreleased=False,
        gemini_client=type("_C", (), {"models": _FakeModels()})(),
    )
    assert gem_src == "gemini_3_5_flash_lite"
    for block_tag in SCAPS_REQUIRED_BLOCKS:
        assert block_tag in gem_bp

    # 2. MuseCritic critique-before-score JSON schema field ordering
    prop_keys = list(ADVERSARIAL_CRITIC_JSON_SCHEMA["properties"].keys())
    req_keys = list(ADVERSARIAL_CRITIC_JSON_SCHEMA["required"])
    assert prop_keys[0] == "muse_critique_reasoning"
    assert req_keys[0] == "muse_critique_reasoning"
    for score_axis in (
        "groove_pocket",
        "transformation_originality",
        "mix_artifact_audit",
        "arrangement_energy_arc",
        "dj_playability",
    ):
        assert prop_keys.index("muse_critique_reasoning") < prop_keys.index(score_axis)
        assert req_keys.index("muse_critique_reasoning") < req_keys.index(score_axis)

    # 3. Audiobox Aesthetics (CE/CU/PC/PQ, CC-BY 4.0) + CLAP2-L fusion in offline critic
    cand_wav = _make_wav(tmp_path / "cand_p7.wav", duration_sec=4.0, freq_hz=440.0)
    anchor_wav = _make_wav(tmp_path / "anchor_p7.wav", duration_sec=4.0, freq_hz=660.0)

    ab = compute_audiobox_aesthetics(cand_wav)
    assert ab.license == AUDIOBOX_AESTHETICS_LICENSE == "CC-BY-4.0"
    assert 0.0 <= ab.ce <= 10.0 and 0.0 <= ab.cu <= 10.0
    assert 0.0 <= ab.pc <= 10.0 and 0.0 <= ab.pq <= 10.0

    clap2 = compute_clap2_metrics(cand_wav, anchor_audio_path=anchor_wav, text_prompt="uk garage")
    assert clap2.model_id == CLAP2_MODEL_ID == "projects.laion.ai/clap2"
    assert clap2.anchor_sim is not None and 0.0 <= clap2.anchor_sim <= 1.0
    assert clap2.text_sim is not None and 0.0 <= clap2.text_sim <= 1.0

    critique = evaluate_adversarial_critic(
        cand_wav,
        target_genre="uk_garage",
        is_private_unreleased=True,
        anchor_audio_path=anchor_wav,
        text_prompt="uk garage club roller",
        audiobox_predictor=lambda _p: {"CE": 8.9, "CU": 9.1, "PC": 8.5, "PQ": 9.2},
        clap2_scorer=lambda _c, _a, _t: (0.83, 0.77),
    )
    assert critique.audiobox_aesthetics is not None
    assert critique.audiobox_aesthetics.pq == pytest.approx(9.2)
    assert critique.audiobox_aesthetics.license == "CC-BY-4.0"
    assert critique.clap2_metrics is not None
    assert critique.clap2_metrics.anchor_sim == pytest.approx(0.83)
    assert critique.clap2_metrics.text_sim == pytest.approx(0.77)
    assert set(critique.muse_critique_reasoning.keys()) == {
        "groove_notes",
        "originality_notes",
        "artifact_notes",
        "arrangement_notes",
        "dj_playability_notes",
    }
    serialized = critique.to_dict()
    assert next(iter(serialized.keys())) == "muse_critique_reasoning"
    assert serialized["audiobox_aesthetics"]["PQ"] == pytest.approx(9.2)
    assert serialized["clap2_metrics"]["model_id"] == "projects.laion.ai/clap2"
    assert json.dumps(serialized)
    _ = io


def test_subroformer_nested_checkpoint_discovery_and_native_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify nested SubRoformer checkpoint/config discovery (skip coreml) and native inference."""
    import types

    cache_root = tmp_path / "models_cache"
    sub_dir = cache_root / "subroformer"
    # Mirror real archimickey/SubRoformer repo layout including CoreML assets to ignore
    (sub_dir / "coreml" / "base-4stem-fp16-v1").mkdir(parents=True)
    (sub_dir / "coreml" / "base-4stem-fp16-v1" / "dsp.safetensors").write_bytes(b"coreml-dsp")
    (sub_dir / "coreml" / "base-4stem-fp16-v1" / "config.yaml").write_text(
        "backend: coreml\n", encoding="utf-8"
    )
    (sub_dir / "checkpoints").mkdir(parents=True)
    base_ckpt = sub_dir / "checkpoints" / "subroformer_base_4stem_1400000_ema.safetensors"
    fp16_ckpt = (
        sub_dir
        / "checkpoints"
        / "subroformer_base_4stem_1400000_ema_perceptual_finetuned_200000_fp16.safetensors"
    )
    perceptual_ckpt = (
        sub_dir
        / "checkpoints"
        / "subroformer_base_4stem_1400000_ema_perceptual_finetuned_200000.safetensors"
    )
    base_ckpt.write_bytes(b"base")
    fp16_ckpt.write_bytes(b"fp16")
    perceptual_ckpt.write_bytes(b"perceptual-full")
    (sub_dir / "configs").mkdir(parents=True)
    base_cfg = sub_dir / "configs" / "sbroformer_base_4stem.yaml"
    silu_cfg = sub_dir / "configs" / "sbroformer_base_4stem_silu.yaml"
    base_cfg.write_text("audio:\n  sample_rate: 48000\n", encoding="utf-8")
    silu_cfg.write_text("audio:\n  sample_rate: 48000\n", encoding="utf-8")

    found_ckpt, found_cfg = modal_worker_module._find_subroformer_checkpoint_and_config(sub_dir)
    assert found_ckpt == perceptual_ckpt
    assert found_cfg == base_cfg

    # Pre-create stale raw_out file to prove _try_run_subroformer_separator clears it for mode='x'
    src_wav = _make_wav(tmp_path / "mix.wav", duration_sec=1.0, freq_hz=220.0)
    out_dir = tmp_path / "out_stems"
    stale_raw = out_dir / "subroformer_raw"
    stale_raw.mkdir(parents=True)
    (stale_raw / "vocals.wav").write_bytes(b"stale")

    called_args: dict[str, Any] = {}

    def _fake_separate_file(
        config_path: str | None,
        checkpoint_path: str | None,
        input_path: str,
        output_dir: str,
        *,
        device: str = "auto",
        precision: str = "auto",
        hop_ratio: int = 4,
        batch_size: int = 1,
        local_files_only: bool = False,
        backend: str = "torch",
    ) -> list[Path]:
        out_p = Path(output_dir)
        assert not (out_p / "vocals.wav").exists(), "raw_out must be cleared before mode='x' write"
        out_p.mkdir(parents=True, exist_ok=True)
        called_args.update(
            {
                "config_path": config_path,
                "checkpoint_path": checkpoint_path,
                "input_path": input_path,
                "device": device,
                "precision": precision,
                "hop_ratio": hop_ratio,
                "batch_size": batch_size,
                "local_files_only": local_files_only,
                "backend": backend,
            }
        )
        written: list[Path] = []
        for idx, stem in enumerate(("vocals", "drums", "bass", "other")):
            p = _make_wav(out_p / f"{stem}.wav", duration_sec=1.0, freq_hz=110.0 * (idx + 1))
            written.append(p)
        return written

    fake_engine = types.SimpleNamespace(separate_file=_fake_separate_file)
    orig_import = modal_worker_module.importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "subroformer.inference.engine":
            return fake_engine
        return orig_import(name, package)

    monkeypatch.setattr(modal_worker_module.importlib, "import_module", _mock_import)

    stems, err = modal_worker_module._try_run_subroformer_separator(
        src_wav,
        out_dir=out_dir,
        cache_dir=cache_root,
    )
    assert err is None
    assert stems is not None
    assert set(stems.keys()) == {"vocals", "drums", "bass", "other", "instrumental"}
    assert called_args["checkpoint_path"] == str(perceptual_ckpt)
    assert called_args["config_path"] == str(base_cfg)
    assert called_args["local_files_only"] is True
    assert called_args["backend"] == "torch"
    inst_data, inst_sr = sf.read(str(stems["instrumental"]), dtype="float64", always_2d=True)
    assert inst_sr == 48000
    assert inst_data.shape[0] > 0
    assert float(np.max(np.abs(inst_data))) > 0.05
