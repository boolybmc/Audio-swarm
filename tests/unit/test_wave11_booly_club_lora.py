"""Wave 11 unit tests: copyright-clean Taste LoRA (`booly_club_v1`) training & activation."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from packages.mcp_gdrive_byos.b2_staging import B2Config, B2StagingClient
from packages.mcp_gdrive_byos.drive_client import DriveFileEntry
from packages.orchestrator.train_taste_lora import (
    enrich_shortlist_track_metadata,
    run_train_taste_lora_pipeline,
    select_shortlist_master_entries,
)
from packages.workers.lora_trainer import (
    COPYRIGHT_CLEAN_PROVENANCE_TAG,
    LoRAProvenanceViolationError,
    TasteLoRATrainSpec,
    _patch_acestep_soundfile_audio_loader,
    build_acestep_dataset_json,
    sanitize_adapter_name,
    slice_club_training_segments,
    validate_shortlist_provenance,
)
from packages.workers.modal_worker import (
    _DEPLOY_SPEC,
    MODAL_TRAIN_LORA_FUNCTION_NAME,
    _run_acestep_v15_handler,
    execute_modal_train_taste_lora,
    inspect_model_cache_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_club_wav(
    path: Path,
    *,
    duration_sec: float,
    sr: int = 44100,
    amplitude: float = 0.25,
    channels: int = 2,
) -> Path:
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 134 BPM kick pulse + harmonic synth bed
    env = 0.4 + 0.6 * (0.5 * (1.0 + np.sin(2.0 * np.pi * (134.0 / 60.0) * t)))
    wave = (
        amplitude
        * env
        * (0.6 * np.sin(2.0 * np.pi * 55.0 * t) + 0.4 * np.sin(2.0 * np.pi * 220.0 * t))
    )
    data = np.stack([wave, wave * 0.95], axis=1) if channels == 2 else wave[:, None]
    sf.write(str(path), data.astype(np.float32), sr, subtype="PCM_16")
    return path


class _FakeLocalStagingClient:
    """In-memory / local-directory fake matching B2StagingClient for offline unit tests."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)
        self.config = B2Config.modal_volume("audio-swarm-staging-test")
        self.provider = "modal_volume"
        self.uploaded_keys: list[str] = []
        self.downloaded_keys: list[str] = []
        self.cleaned_prefixes: list[str] = []

    def upload_file(
        self,
        local_path: Path,
        b2_key: str,
        *,
        content_type: str | None = None,
        metadata: Any = None,
    ) -> str:
        del content_type, metadata
        key = b2_key.lstrip("/")
        dest = self._root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(local_path.read_bytes())
        self.uploaded_keys.append(key)
        return key

    def download_file(self, b2_key: str, dest_path: Path) -> Path:
        key = b2_key.lstrip("/")
        src = self._root / key
        if not src.is_file():
            raise FileNotFoundError(f"Missing staged key: {key}")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(src.read_bytes())
        self.downloaded_keys.append(key)
        return dest_path

    def delete_object(self, b2_key: str) -> None:
        target = self._root / b2_key.lstrip("/")
        if target.is_file():
            target.unlink()

    def cleanup_prefix(self, prefix: str) -> None:
        self.cleaned_prefixes.append(prefix)


class _FakeVolume:
    def __init__(self) -> None:
        self.reloaded = 0
        self.committed = 0

    def reload(self) -> None:
        self.reloaded += 1

    def commit(self) -> None:
        self.committed += 1


def test_provenance_and_adapter_name_hygiene() -> None:
    """Copyright provenance guard accepts AI Shortlist winners and rejects commercial/ref inputs."""
    assert sanitize_adapter_name("booly_club_v1") == "booly_club_v1"
    assert sanitize_adapter_name("  UKG-Master_2  ") == "ukg-master_2"

    for bad_name in ("", "../escape", "a/b", "bad name!", "x"):
        with pytest.raises(ValueError):
            sanitize_adapter_name(bad_name)

    valid_samples = [
        {
            "filename": "original_speed_garage_1_speed_garage_shortlist_655337dd.aiff",
            "provenance": "ai_generated_shortlist",
            "source_folder": "Audio-swarm/Shortlist",
        }
    ]
    checked = validate_shortlist_provenance(valid_samples)
    assert len(checked) == 1

    with pytest.raises(LoRAProvenanceViolationError):
        validate_shortlist_provenance([])

    # Reject References folder
    with pytest.raises(LoRAProvenanceViolationError, match="Shortlist"):
        validate_shortlist_provenance(
            [
                {
                    "filename": "original_ukg_1.aiff",
                    "provenance": "ai_generated_shortlist",
                    "source_folder": "Audio-swarm/References",
                }
            ]
        )

    # Reject Input folder
    with pytest.raises(LoRAProvenanceViolationError, match="Shortlist"):
        validate_shortlist_provenance(
            [
                {
                    "filename": "original_ukg_1.aiff",
                    "provenance": "ai_generated_shortlist",
                    "source_folder": "Audio-swarm/Input",
                }
            ]
        )

    # Reject wrong provenance tag
    with pytest.raises(LoRAProvenanceViolationError, match="provenance"):
        validate_shortlist_provenance(
            [
                {
                    "filename": "original_ukg_1.aiff",
                    "provenance": "user_upload",
                    "source_folder": "Audio-swarm/Shortlist",
                }
            ]
        )

    # Reject commercial "Artist - Title" naming without AI shortlist prefix/tag
    with pytest.raises(LoRAProvenanceViolationError, match="third-party commercial"):
        validate_shortlist_provenance(
            [
                {
                    "filename": "Sammy Virji - Shell A Verse (Extended).mp3",
                    "provenance": "ai_generated_shortlist",
                    "source_folder": "Audio-swarm/Shortlist",
                }
            ]
        )


def test_slice_club_training_segments_and_dataset_json(tmp_path: Path) -> None:
    """Slicer produces 48 kHz stereo PCM_16 non-overlapping windows and drops silent tracks."""
    long_track = _write_club_wav(tmp_path / "winner.wav", duration_sec=60.0, sr=44100)
    out_dir = tmp_path / "segs"
    segs = slice_club_training_segments(
        long_track,
        out_dir,
        sample_prefix="shortlist_01_ukg",
        segment_sec=15.0,
        max_segments=3,
    )
    assert len(segs) == 3
    prev_end = 0.0
    for seg in segs:
        wav_path = Path(seg["path"])
        assert wav_path.is_file()
        info = sf.info(str(wav_path))
        assert info.samplerate == 48000
        assert info.channels == 2
        assert seg["start_sec"] >= prev_end - 0.05
        prev_end = seg["start_sec"] + seg["duration_sec"]
        assert seg["rms_db"] > -40.0

    # Silence gate rejects near-silent files
    silent_track = _write_club_wav(tmp_path / "silent.wav", duration_sec=10.0, amplitude=0.0002)
    assert (
        slice_club_training_segments(
            silent_track,
            tmp_path / "silent_segs",
            sample_prefix="silent",
            segment_sec=8.0,
            max_segments=2,
        )
        == []
    )

    # dataset.json builder matches ACE-Step V2 preprocess schema
    ds_json = build_acestep_dataset_json(
        [
            {
                "filename": segs[0]["filename"],
                "audio_path": segs[0]["filename"],
                "caption": "134 BPM UKG club roller",
                "genre": "uk_garage",
                "bpm": 133.93,
                "keyscale": "G minor",
                "duration": segs[0]["duration_sec"],
                "source_drive_file_id": "drive-file-1",
                "source_track_name": "original_uk_garage_1.aiff",
            }
        ],
        tmp_path / "dataset.json",
        custom_tag="booly_club_signature",
    )
    parsed = json.loads(ds_json.read_text(encoding="utf-8"))
    assert parsed["metadata"]["custom_tag"] == "booly_club_signature"
    assert parsed["metadata"]["provenance"] == COPYRIGHT_CLEAN_PROVENANCE_TAG
    assert len(parsed["samples"]) == 1
    assert parsed["samples"][0]["bpm"] == 134
    assert parsed["samples"][0]["provenance"] == "ai_generated_shortlist"
    assert parsed["samples"][0]["source_folder"] == "Audio-swarm/Shortlist"


def test_scan_model_cache_inventory_detects_peft_lora_dirs_and_safetensors(tmp_path: Path) -> None:
    """Cache inventory scans both PEFT adapter dirs (with manifest) and legacy .safetensors."""
    loras_dir = tmp_path / "loras"
    loras_dir.mkdir(parents=True)

    # 1. Legacy standalone .safetensors
    (loras_dir / "legacy_ukg.safetensors").write_bytes(b"x" * 2048)

    # 2. PEFT LoRA directory with lora_manifest.json
    peft_dir = loras_dir / "booly_club_v1"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8"
    )
    (peft_dir / "adapter_model.safetensors").write_bytes(b"w" * 4096)
    (peft_dir / "lora_manifest.json").write_text(
        json.dumps(
            {
                "adapter_type": "peft_lora",
                "base_model": "ACE-Music/acestep-v15-xl-sft",
                "base_variant": "xl_sft",
                "lora_rank": 16,
                "completed_steps": 120,
                "initial_loss": 0.412,
                "final_loss": 0.198,
                "copyright_clean": True,
                "provenance": COPYRIGHT_CLEAN_PROVENANCE_TAG,
                "source_shortlist_count": 6,
                "updated_utc": "2026-12-30T04:30:00Z",
            }
        ),
        encoding="utf-8",
    )

    # 3. Incomplete dir (missing adapter_config.json) + hidden staging dir -> both ignored
    incomplete = loras_dir / "broken_dir"
    incomplete.mkdir()
    (incomplete / "adapter_model.safetensors").write_bytes(b"z" * 1024)
    hidden = loras_dir / ".staging_tmp"
    hidden.mkdir()
    (hidden / "adapter_config.json").write_text("{}", encoding="utf-8")
    (hidden / "adapter_model.safetensors").write_bytes(b"z" * 1024)

    inv = inspect_model_cache_inventory(tmp_path, last_warmup_target="lora:booly_club_v1")
    loras = inv["loras"]
    assert [item["name"] for item in loras] == ["booly_club_v1", "legacy_ukg"]

    booly = loras[0]
    assert booly["adapter_type"] == "peft_lora"
    assert booly["base_variant"] == "xl_sft"
    assert booly["lora_rank"] == 16
    assert booly["completed_steps"] == 120
    assert booly["copyright_clean"] is True
    assert booly["provenance"] == COPYRIGHT_CLEAN_PROVENANCE_TAG
    assert booly["source_shortlist_count"] == 6
    assert booly["size_mb"] > 0.0

    legacy = loras[1]
    assert legacy["adapter_type"] == "safetensors"
    assert legacy["filename"] == "legacy_ukg.safetensors"


def test_acestep_v15_handler_lora_activation_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_run_acestep_v15_handler activates LoRA, sets scale, and preserves lora_loaded_ok."""
    cache_dir = tmp_path / "cache"
    model_dir = cache_dir / "acestep-v15-xl-sft"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    core_dir = cache_dir / "acestep-v15-core"
    (core_dir / "vae").mkdir(parents=True)
    (core_dir / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (core_dir / "Qwen3-Embedding-0.6B").mkdir(parents=True)
    (core_dir / "Qwen3-Embedding-0.6B" / "config.json").write_text("{}", encoding="utf-8")
    lora_dir = cache_dir / "loras" / "booly_club_v1"
    lora_dir.mkdir(parents=True)
    (lora_dir / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="utf-8")
    (lora_dir / "adapter_model.safetensors").write_bytes(b"weights")

    calls: list[tuple[str, Any]] = []

    class _FakeHandler:
        def __init__(self, fail_lora: bool = False) -> None:
            self._fail_lora = fail_lora
            self.model = None

        def initialize_service(self, **kwargs: Any) -> tuple[str, bool]:
            del kwargs
            return "ok", True

        def add_lora(self, path: str) -> str:
            calls.append(("add_lora", path))
            if self._fail_lora:
                return "❌ Failed to load LoRA: bad config"
            return f"✅ LoRA loaded from {path}"

        def set_use_lora(self, enabled: bool) -> str:
            calls.append(("set_use_lora", enabled))
            return "✅ LoRA enabled"

        def set_lora_scale(self, scale: float) -> str:
            calls.append(("set_lora_scale", scale))
            return f"✅ LoRA scale: {scale:.2f}"

    class _FakeParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    def _fake_generate(
        handler: Any, llm: Any, params: Any, config: Any, save_dir: str, **kwargs: Any
    ) -> Any:
        del handler, llm, params, config, kwargs
        out = Path(save_dir) / "cand_0.wav"
        _write_club_wav(out, duration_sec=6.0, sr=48000, amplitude=0.35)
        return types.SimpleNamespace(success=True, audios=[{"path": str(out)}], error=None)

    # Case 1: Successful LoRA activation
    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = lambda: _FakeHandler(fail_lora=False)  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("acestep")

    monkeypatch.setitem(sys.modules, "acestep", fake_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    out_wav = tmp_path / "out_ok.wav"
    ranking_out: dict[str, Any] = {}
    res = _run_acestep_v15_handler(
        model_dir=model_dir,
        cache_dir=cache_dir,
        checkpoint_id="ACE-Music/acestep-v15-xl-sft",
        prompt="UKG white-label 134 BPM",
        duration_sec=6.0,
        source_wav_path=tmp_path / "none.wav",
        output_wav_path=out_wav,
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=lora_dir,
        lora_scale=0.70,
        conditioning={"num_candidates": 1, "bpm": 134, "key_musical": "G minor"},
        ranking_out=ranking_out,
        effective_engine="ace_step_15_xl_sft",
    )
    assert res is not None and res[0] is True
    assert ("add_lora", str(lora_dir)) in calls
    assert ("set_use_lora", True) in calls
    assert ("set_lora_scale", 0.7) in calls
    assert ranking_out["lora_loaded_ok"] is True
    assert ranking_out["lora_adapter_name"] == "booly_club_v1"
    assert ranking_out["lora_scale"] == 0.7

    # Case 2: LoRA load returns ❌ -> falls back to base XL and marks lora_loaded_ok=False
    calls.clear()
    fake_handler_mod.AceStepHandler = lambda: _FakeHandler(fail_lora=True)  # type: ignore[attr-defined]
    ranking_fail: dict[str, Any] = {}
    res_fail = _run_acestep_v15_handler(
        model_dir=model_dir,
        cache_dir=cache_dir,
        checkpoint_id="ACE-Music/acestep-v15-xl-sft",
        prompt="UKG white-label 134 BPM",
        duration_sec=6.0,
        source_wav_path=tmp_path / "none.wav",
        output_wav_path=tmp_path / "out_fail.wav",
        routed_flash_to_xl_turbo=False,
        has_source_audio=False,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=lora_dir,
        lora_scale=0.70,
        conditioning={"num_candidates": 1},
        ranking_out=ranking_fail,
        effective_engine="ace_step_15_xl_sft",
    )
    assert res_fail is not None and res_fail[0] is True
    assert ranking_fail["lora_loaded_ok"] is False
    assert ("set_use_lora", True) not in calls


def test_execute_modal_train_taste_lora_end_to_end_and_provenance_block(tmp_path: Path) -> None:
    """Modal trainer downloads staged dataset, enforces provenance, trains, commits & scans."""
    staging_root = tmp_path / "staging"
    staging = _FakeLocalStagingClient(staging_root)
    cache_dir = tmp_path / "models_cache"
    vol = _FakeVolume()

    seg_wav = _write_club_wav(tmp_path / "seg1.wav", duration_sec=10.0, sr=48000)
    seg_key = staging.upload_file(seg_wav, "lora_train/run1/audio/shortlist_01_seg1.wav")

    # 1. Poisoned dataset (References folder) MUST be blocked BEFORE audio download
    bad_ds_path = tmp_path / "bad_dataset.json"
    bad_ds_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "filename": "shortlist_01_seg1.wav",
                        "provenance": "ai_generated_shortlist",
                        "source_folder": "Audio-swarm/References",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    bad_ds_key = staging.upload_file(bad_ds_path, "lora_train/run1/bad_dataset.json")
    with pytest.raises(LoRAProvenanceViolationError):
        execute_modal_train_taste_lora(
            dataset_b2_key=bad_ds_key,
            audio_b2_keys=[seg_key],
            adapter_name="booly_club_v1",
            b2_client=staging,  # type: ignore[arg-type]
            cache_dir=cache_dir,
            volume=vol,
        )
    assert seg_key not in staging.downloaded_keys

    # 2. Clean AI Shortlist dataset succeeds, persists PEFT dir, commits volume, refreshes inventory
    good_ds_path = build_acestep_dataset_json(
        [
            {
                "filename": "shortlist_01_seg1.wav",
                "audio_path": "shortlist_01_seg1.wav",
                "caption": "134 BPM speed garage",
                "genre": "speed_garage",
                "bpm": 134,
                "keyscale": "F minor",
                "duration": 10.0,
                "provenance": "ai_generated_shortlist",
                "source_folder": "Audio-swarm/Shortlist",
                "source_drive_file_id": "id-1",
                "source_track_name": "original_speed_garage_1.aiff",
            }
        ],
        tmp_path / "good_dataset.json",
    )
    good_ds_key = staging.upload_file(good_ds_path, "lora_train/run1/dataset.json")

    def _fake_gpu_trainer(
        spec: TasteLoRATrainSpec,
        audio_dir: Path,
        ds_json: Path,
        c_dir: Path,
        *,
        volume: Any = None,
        reinit_buffers_fn: Any = None,
        log_fn: Any = None,
    ) -> dict[str, Any]:
        del reinit_buffers_fn, log_fn
        assert (audio_dir / "shortlist_01_seg1.wav").is_file()
        parsed_ds = json.loads(ds_json.read_text(encoding="utf-8"))
        assert Path(parsed_ds["samples"][0]["audio_path"]).is_file()
        out_dir = c_dir / "loras" / spec.adapter_name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter_config.json").write_text(
            '{"peft_type":"LORA","r":16}', encoding="utf-8"
        )
        (out_dir / "adapter_model.safetensors").write_bytes(b"a" * 4096)
        manifest = {
            "adapter_name": spec.adapter_name,
            "adapter_type": "peft_lora",
            "base_model": "ACE-Music/acestep-v15-xl-sft",
            "base_variant": spec.base_variant,
            "lora_rank": spec.lora_rank,
            "completed_steps": spec.max_steps,
            "initial_loss": 0.45,
            "final_loss": 0.18,
            "copyright_clean": True,
            "provenance": COPYRIGHT_CLEAN_PROVENANCE_TAG,
            "source_shortlist_count": 1,
        }
        (out_dir / "lora_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if volume is not None:
            volume.commit()
        return {
            "status": "completed",
            "adapter_name": spec.adapter_name,
            "adapter_dir": str(out_dir),
            "manifest": manifest,
        }

    result = execute_modal_train_taste_lora(
        dataset_b2_key=good_ds_key,
        audio_b2_keys=[seg_key],
        adapter_name="booly_club_v1",
        base_variant="xl_sft",
        max_steps=80,
        b2_client=staging,  # type: ignore[arg-type]
        cache_dir=cache_dir,
        volume=vol,
        trainer_fn=_fake_gpu_trainer,
    )
    assert result["status"] == "completed"
    assert result["adapter_name"] == "booly_club_v1"
    assert vol.reloaded == 2
    assert vol.committed == 1
    inv_loras = result["cache_inventory"]["loras"]
    assert len(inv_loras) == 1
    assert inv_loras[0]["name"] == "booly_club_v1"
    assert inv_loras[0]["copyright_clean"] is True


def test_orchestrator_shortlist_selection_and_pipeline(tmp_path: Path) -> None:
    """Orchestrator selects lossless Main Shortlist AIFFs, excludes dubs, and writes status."""
    entries = [
        DriveFileEntry("f1", "original_speed_garage_1_shortlist_655337dd.aiff", "audio/x-aiff"),
        DriveFileEntry("f2", "original_speed_garage_1_shortlist_655337dd.mp3", "audio/mpeg"),
        DriveFileEntry("f3", "original_speed_garage_1_shortlist_655337dd_dub.mp3", "audio/mpeg"),
        DriveFileEntry("f4", "original_tech_house_1_shortlist_e01e31bb.mp3", "audio/mpeg"),
    ]
    selected = select_shortlist_master_entries(entries)
    assert [e.file_id for e in selected] == ["f1", "f4"]

    meta = enrich_shortlist_track_metadata(
        entries[0],
        taste_memory_data={
            "entries": [
                {
                    "job_id": "655337dd-54a7-47b7-8e76-ee49f56ce4b2",
                    "target_genre": "speed_garage",
                    "creative_prompt": "134 BPM F-minor warped speed garage weapon",
                    "dsp_signature": {"bpm": 133.93},
                }
            ]
        },
        run_history_data={
            "runs": [
                {
                    "job_id": "655337dd-54a7-47b7-8e76-ee49f56ce4b2",
                    "target_genre": "speed_garage",
                    "sound_cluster": {"target_key_musical": "F minor"},
                }
            ]
        },
    )
    assert meta["genre"] == "speed_garage"
    assert meta["bpm"] == 133.93
    assert meta["keyscale"] == "F minor"
    assert meta["provenance"] == "ai_generated_shortlist"

    # Must refuse confirm_ai_shortlist_only=False
    with pytest.raises(LoRAProvenanceViolationError):
        run_train_taste_lora_pipeline(confirm_ai_shortlist_only=False)

    # Mocked end-to-end pipeline
    source_audio = _write_club_wav(tmp_path / "src.wav", duration_sec=35.0, sr=48000)
    staging = _FakeLocalStagingClient(tmp_path / "stage")

    class _FakeDrive:
        def resolve_shortlist_folder_id(self, *, create_if_missing: bool = False) -> str:
            del create_if_missing
            return "folder-shortlist"

        def list_folder_tracks(self, folder_id: str) -> list[DriveFileEntry]:
            assert folder_id == "folder-shortlist"
            return [
                DriveFileEntry("id1", "original_uk_garage_1_shortlist_a9b9a291.wav", "audio/wav"),
                DriveFileEntry(
                    "id2", "original_uk_garage_1_shortlist_a9b9a291_dub.mp3", "audio/mpeg"
                ),
            ]

        def download_track(
            self,
            file_id: str,
            dest_path: Path,
            *,
            rights_attestation_confirmed: bool = False,
        ) -> tuple[Path, str]:
            assert file_id == "id1"
            assert rights_attestation_confirmed is True
            dest_path.write_bytes(source_audio.read_bytes())
            return dest_path, "deadbeef"

    captured_kwargs: dict[str, Any] = {}

    def _fake_remote(**kwargs: Any) -> dict[str, Any]:
        captured_kwargs.update(kwargs)
        return {
            "status": "completed",
            "adapter_name": kwargs["adapter_name"],
            "manifest": {
                "completed_steps": kwargs["max_steps"],
                "initial_loss": 0.41,
                "final_loss": 0.19,
                "size_mb": 48.2,
                "copyright_clean": True,
            },
            "cache_inventory": {
                "schema_version": "1.0",
                "loras": [{"name": kwargs["adapter_name"], "copyright_clean": True}],
            },
        }

    status_out = tmp_path / "model_cache_status.json"
    res = run_train_taste_lora_pipeline(
        adapter_name="booly_club_v1",
        base_variant="xl_sft",
        max_steps=60,
        segment_sec=15.0,
        segments_per_track=2,
        confirm_ai_shortlist_only=True,
        model_cache_status_path=status_out,
        taste_memory_path=tmp_path / "missing_taste.json",
        run_history_path=tmp_path / "missing_history.json",
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        staging_client=staging,  # type: ignore[arg-type]
        remote_trainer=_fake_remote,
    )
    assert res["status"] == "completed"
    assert captured_kwargs["require_shortlist_provenance"] is True
    assert len(captured_kwargs["audio_b2_keys"]) == 2
    assert len(staging.cleaned_prefixes) == 1
    saved_status = json.loads(status_out.read_text(encoding="utf-8"))
    assert saved_status["loras"][0]["name"] == "booly_club_v1"


def test_workflow_and_modal_guardrails_wave11() -> None:
    """Verify train_taste_lora.yml and Modal deploy spec honor all $0/month guardrails."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "train_taste_lora.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    wf_yaml = yaml.safe_load(wf_text)

    on_block = wf_yaml.get("on", wf_yaml.get(True, {}))
    assert "schedule" not in on_block
    assert "workflow_dispatch" in on_block
    inputs = on_block["workflow_dispatch"]["inputs"]
    assert 1 <= len(inputs) <= 25
    assert "confirm_ai_shortlist_only" in inputs

    # Ensure zero raw `${{ ... }}` interpolation inside any `run:` script block
    for job in wf_yaml["jobs"].values():
        for step in job.get("steps", []):
            run_script = step.get("run", "")
            assert "${{" not in run_script, f"Raw interpolation found in run: {step.get('name')}"

    # Modal worker guardrails
    assert MODAL_TRAIN_LORA_FUNCTION_NAME == "train_taste_lora"
    assert _DEPLOY_SPEC["gpu_preference"] == ["L4", "A10G"]
    assert _DEPLOY_SPEC["scaledown_window"] == 15
    assert _DEPLOY_SPEC["max_containers"] == 2
    assert _DEPLOY_SPEC["timeout"] == 600
    assert _DEPLOY_SPEC["startup_timeout"] == 300
    assert _DEPLOY_SPEC["region"] is None
    assert _DEPLOY_SPEC["shared_endpoint"] is False
    assert _DEPLOY_SPEC["use_sandbox"] is False
    assert isinstance(B2StagingClient(B2Config.modal_volume()), B2StagingClient)


def test_select_shortlist_preserves_distinct_file_ids_with_same_filename() -> None:
    """Two distinct Shortlist AIFF winners with identical Drive filenames are both kept."""
    entries = [
        DriveFileEntry("f1", "original_uk_garage_1_uk_garage_shortlist_a1.aiff", "audio/x-aiff"),
        DriveFileEntry("f2", "original_uk_garage_1_uk_garage_shortlist_a1.aiff", "audio/x-aiff"),
        DriveFileEntry("f3", "original_uk_garage_1_uk_garage_shortlist_a1.mp3", "audio/mpeg"),
        DriveFileEntry("f4", "original_uk_garage_1_uk_garage_shortlist_a1_dub.mp3", "audio/mpeg"),
        DriveFileEntry("f5", "original_tech_house_1_tech_house_shortlist_a1.mp3", "audio/mpeg"),
    ]
    selected = select_shortlist_master_entries(entries, max_tracks=12)
    assert [e.file_id for e in selected] == ["f1", "f2", "f5"]


def test_patch_acestep_soundfile_audio_loader_replaces_and_restores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Soundfile patch replaces torchaudio.load path, returns [2, N] at 48k, and restores."""
    wav_path = _write_club_wav(tmp_path / "club_seg.wav", duration_sec=4.0, sr=48000)

    def _broken_torchaudio_loader(
        audio_path: str, target_sample_rate: int, max_duration: float
    ) -> Any:
        del audio_path, target_sample_rate, max_duration
        raise RuntimeError("torchcodec is not installed")

    prep_audio_mod = types.ModuleType("acestep.training.dataset_builder_modules.preprocess_audio")
    prep_audio_mod.load_audio_stereo = _broken_torchaudio_loader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", types.ModuleType("acestep"))
    monkeypatch.setitem(sys.modules, "acestep.training", types.ModuleType("acestep.training"))
    monkeypatch.setitem(
        sys.modules,
        "acestep.training.dataset_builder_modules",
        types.ModuleType("acestep.training.dataset_builder_modules"),
    )
    monkeypatch.setitem(
        sys.modules,
        "acestep.training.dataset_builder_modules.preprocess_audio",
        prep_audio_mod,
    )

    class _FakeTorch:
        @staticmethod
        def from_numpy(arr: np.ndarray) -> np.ndarray:
            return arr

    with _patch_acestep_soundfile_audio_loader(torch_module=_FakeTorch):
        audio_tensor, sr = prep_audio_mod.load_audio_stereo(str(wav_path), 48000, 2.0)  # type: ignore[attr-defined]
        assert sr == 48000
        assert audio_tensor.shape == (2, 96000)
        assert audio_tensor.dtype == np.float32

    assert prep_audio_mod.load_audio_stereo is _broken_torchaudio_loader  # type: ignore[attr-defined]
