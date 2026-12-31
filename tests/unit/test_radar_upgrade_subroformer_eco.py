"""Deterministic offline unit tests for Radar Upgrade PR: AlbyteECO/SubRoformer-Eco.

Verifies:
- Commercial MIT license metadata, repo ID (`AlbyteECO/SubRoformer-Eco`), Ramen soup checkpoint,
  `<= 1.0 GB` VRAM fit on NVIDIA L4 (`24 GB`), and explicit MUSDB18-HQ upstream provenance notice
- Zero new pip layers on `surgery_image` (reuses cached `archimickey/SubRoformer` installation)
- `warmup_modal_weights.yml` and `swarm_dispatch.yml` expose `subroformer_eco` /
  `subroformer_eco_4stem_48k` with zero `schedule:` triggers and `<= 25` inputs
- `seed_baseline.py` keeps `hf:facebook/stem-fission` #1 in `Stem Sep` (`97.15`) and ranks
  `hf:AlbyteECO/SubRoformer-Eco` #2 (`93.45`, delta `+7.95` vs incumbent)
- Checkpoint/config resolution skips `dsp.safetensors`, `experimental/` INT8, and `coreml/`,
  and falls back cleanly from `subroformer-eco/` -> `subroformer/` -> `subroformer.configs`
- Mocked `separate_file` execution, `strict_neural=True` guard, non-strict DSP fallback,
  B2 metadata provenance propagation, and `try/finally` scratch dir cleanup on success/failure
"""

from __future__ import annotations

import importlib
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

import packages.workers.modal_worker as modal_worker_module
from packages.radar_agent.seed_baseline import (
    build_baseline_payload,
    compute_composite_score,
)
from packages.workers import (
    MODAL_SEPARATION_MODES,
    MODAL_SUBROFORMER_ECO_CKPT_FILENAME,
    MODAL_SUBROFORMER_ECO_LICENSE,
    MODAL_SUBROFORMER_ECO_LICENSE_NOTICE,
    MODAL_SUBROFORMER_ECO_MAX_VRAM_GB,
    MODAL_SUBROFORMER_ECO_REPO,
    MODAL_WARMUP_TARGETS,
    StrictNeuralExecutionError,
    execute_modal_stem_separation,
    execute_modal_warmup_weights,
    inspect_model_cache_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_wav(
    path: Path,
    *,
    duration_sec: float = 1.0,
    sample_rate: int = 48000,
    freq_hz: float = 220.0,
) -> Path:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    left = 0.25 * np.sin(2.0 * np.pi * freq_hz * t) + 0.1 * np.sin(2.0 * np.pi * 660.0 * t)
    right = 0.25 * np.sin(2.0 * np.pi * freq_hz * t) + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)
    stereo = np.column_stack([left, right]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sample_rate, subtype="PCM_24", format="WAV")
    return path


class _FakeS3:
    def __init__(self, initial: dict[tuple[str, str], bytes]) -> None:
        self.objects = dict(initial)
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
        self.metadata[(bucket, key)] = dict(ExtraArgs or {})


def test_subroformer_eco_metadata_baseline_workflows_and_zero_new_pip_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MIT metadata, L4 VRAM fit, baseline ranking (#2 behind Stem Fission), & workflows."""
    assert MODAL_SUBROFORMER_ECO_REPO == "AlbyteECO/SubRoformer-Eco"
    assert MODAL_SUBROFORMER_ECO_LICENSE == "MIT"
    assert MODAL_SUBROFORMER_ECO_MAX_VRAM_GB <= 1.0
    assert MODAL_SUBROFORMER_ECO_CKPT_FILENAME == "weights/subroformer_eco_final_v2.safetensors"
    assert "MUSDB18-HQ" in MODAL_SUBROFORMER_ECO_LICENSE_NOTICE
    assert "CC-BY-4.0" in MODAL_SUBROFORMER_ECO_LICENSE_NOTICE
    assert "subroformer_eco_4stem_48k" in MODAL_SEPARATION_MODES
    assert "subroformer_eco" in MODAL_WARMUP_TARGETS

    # Verify seed_baseline keeps Stem Fission #1 and ranks SubRoformer-Eco #2
    payload = build_baseline_payload()
    by_id = {m["entity_id"]: m for m in payload["models"]}
    sf_row = by_id["hf:facebook/stem-fission"]
    eco_row = by_id["hf:AlbyteECO/SubRoformer-Eco"]
    assert sf_row["rank_current"] == 1
    assert eco_row["category"] == "Stem Sep"
    assert eco_row["rank_current"] == 2
    assert eco_row["license"] == "MIT"
    assert eco_row["is_noncommercial"] is False
    assert eco_row["commercial_allowed"] is True
    assert eco_row["upgrade_triggered"] is True
    assert eco_row["status_badge"] == "UPGRADE_TRIGGER"
    assert eco_row["l4_fit_score"] >= 80.0
    assert eco_row["license_score"] >= 72.0
    assert eco_row["delta_vs_incumbent"] >= 3.0
    assert "MUSDB18-HQ" in eco_row["dataset_license_notice"]
    assert eco_row["composite_score"] == pytest.approx(
        compute_composite_score(
            quality_score=95.5,
            l4_fit_score=98.0,
            license_score=84.0,
            velocity_score=93.0,
        )
    )
    assert eco_row["composite_score"] == pytest.approx(93.45)
    assert eco_row["delta_vs_incumbent"] == pytest.approx(7.95)

    # Verify workflows remain strictly event-driven (zero schedule:)
    warmup_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml").read_text(
            encoding="utf-8"
        )
    )
    warmup_triggers = warmup_wf.get("on", warmup_wf.get(True, {}))
    assert "schedule" not in warmup_triggers
    assert "subroformer_eco" in warmup_triggers["workflow_dispatch"]["inputs"]["target"]["options"]
    assert len(warmup_triggers["workflow_dispatch"]["inputs"]) <= 25

    dispatch_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml").read_text(encoding="utf-8")
    )
    dispatch_triggers = dispatch_wf.get("on", dispatch_wf.get(True, {}))
    assert "schedule" not in dispatch_triggers
    sep_options = dispatch_triggers["workflow_dispatch"]["inputs"]["separation_mode"]["options"]
    assert "subroformer_eco_4stem_48k" in sep_options
    assert len(dispatch_triggers["workflow_dispatch"]["inputs"]) <= 25

    # Verify zero new pip layers or banned deps added to surgery_image
    recorded_ops: list[tuple[str, tuple[Any, ...]]] = []

    class _RecImg:
        def apt_install(self, *args: Any, **_kwargs: Any) -> _RecImg:
            recorded_ops.append(("apt_install", args))
            return self

        def pip_install(self, *args: Any, **_kwargs: Any) -> _RecImg:
            recorded_ops.append(("pip_install", args))
            return self

        def run_commands(self, *args: Any, **_kwargs: Any) -> _RecImg:
            recorded_ops.append(("run_commands", args))
            return self

        def add_local_python_source(self, *args: Any, **_kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_python_source", args))
            return self

        def add_local_dir(self, *args: Any, **_kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_dir", args))
            return self

        def add_local_file(self, *args: Any, **_kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_file", args))
            return self

    class _FakeImgCls:
        @staticmethod
        def debian_slim(python_version: str = "3.12") -> _RecImg:
            return _RecImg()

    class _FakeModal:
        Image = _FakeImgCls

    monkeypatch.setattr(modal_worker_module, "modal", _FakeModal)
    _ = modal_worker_module._build_modal_surgery_image()

    all_cmds = " ".join(str(a) for _, args in recorded_ops for a in args).lower()
    assert "archimickey/subroformer.git" in all_cmds
    assert "subroformer-eco" not in all_cmds
    for banned in ("tensorflow", "yt-dlp", "madmom", "crepe", "paddlepaddle", "chromadb"):
        assert banned not in all_cmds


def test_subroformer_eco_checkpoint_config_resolution_and_warmup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify resolver skips dsp/int8/coreml and resolves YAML from subroformer or package."""
    cache_root = tmp_path / "models_cache"
    eco_dir = cache_root / "subroformer-eco"
    (eco_dir / "weights").mkdir(parents=True)
    (eco_dir / "experimental").mkdir(parents=True)
    (eco_dir / "coreml").mkdir(parents=True)

    (eco_dir / "weights" / "dsp.safetensors").write_bytes(b"dsp")
    (eco_dir / "experimental" / "subroformer_eco_core_int8.onnx").write_bytes(b"int8")
    (eco_dir / "coreml" / "subroformer_eco_final_v2.safetensors").write_bytes(b"coreml")
    expected_ckpt = eco_dir / "weights" / "subroformer_eco_final_v2.safetensors"
    expected_ckpt.write_bytes(b"ramen-weights")

    # 1. Config fallback via cached /models_cache/subroformer/configs/sbroformer_base_4stem.yaml
    base_dir = cache_root / "subroformer"
    base_cfg = base_dir / "configs" / "sbroformer_base_4stem.yaml"
    base_cfg.parent.mkdir(parents=True)
    base_cfg.write_text("audio:\n  sample_rate: 48000\n", encoding="utf-8")

    ckpt, cfg = modal_worker_module._resolve_subroformer_eco_checkpoint_and_config(
        eco_dir, base_dir
    )
    assert ckpt == expected_ckpt
    assert cfg == base_cfg

    # 2. Config fallback via subroformer.configs.get_config_path when base_dir absent
    pkg_cfg = tmp_path / "pkg_sbroformer_base_4stem.yaml"
    pkg_cfg.write_text("audio:\n  sample_rate: 48000\n", encoding="utf-8")

    def _get_pkg_cfg(name: str) -> Path | None:
        return pkg_cfg if name == "sbroformer_base_4stem.yaml" else None

    fake_configs = types.ModuleType("subroformer.configs")
    fake_configs.get_config_path = _get_pkg_cfg  # type: ignore[attr-defined]
    real_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "subroformer.configs":
            return fake_configs
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)
    ckpt2, cfg2 = modal_worker_module._resolve_subroformer_eco_checkpoint_and_config(
        eco_dir, tmp_path / "missing_base"
    )
    assert ckpt2 == expected_ckpt
    assert cfg2 == pkg_cfg

    # 3. Warmup target downloads into /models_cache/subroformer-eco and reports notice
    seen_downloads: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        seen_downloads.append((repo_id, dest))
        (dest / "weights").mkdir(parents=True, exist_ok=True)
        (dest / "weights" / "subroformer_eco_final_v2.safetensors").write_bytes(b"weights")

    warmup_cache = tmp_path / "warmup_cache"
    res = execute_modal_warmup_weights(
        target="subroformer_eco",
        cache_dir=warmup_cache,
        hf_downloader=_fake_dl,
    )
    assert seen_downloads == [(MODAL_SUBROFORMER_ECO_REPO, warmup_cache / "subroformer-eco")]
    assert res["warmup_results"]["subroformer_eco"] == "cached"
    inv = inspect_model_cache_inventory(warmup_cache)
    assert inv["models"]["subroformer_eco"]["cached"] is True
    assert "MUSDB18-HQ" in inv["models"]["subroformer_eco"]["dataset_license_notice"]


def test_subroformer_eco_mocked_separation_strict_fallback_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify mocked GPU inference, strict_neural guard, non-strict fallback, & scratch cleanup."""
    src_wav = _make_wav(tmp_path / "mix_48k.wav")
    src_bytes = src_wav.read_bytes()
    b2_env = {
        "bucket_name": "test-bucket",
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "access_key_id": "key-id",
        "secret_access_key": "app-key",
    }

    # Track scratch temp directories to verify try/finally cleanup on success & failure
    created_tmp_dirs: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def _track_mkdtemp(*args: Any, **kwargs: Any) -> str:
        path = Path(real_mkdtemp(*args, **kwargs))
        created_tmp_dirs.append(path)
        return str(path)

    monkeypatch.setattr(tempfile, "mkdtemp", _track_mkdtemp)

    # 1. strict_neural=True blocks fallback when weights are not cached and cleans scratch dir
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    with pytest.raises(StrictNeuralExecutionError, match="subroformer_eco_4stem_48k"):
        execute_modal_stem_separation(
            b2_source_key="in/mix.wav",
            b2_output_prefix="out/eco_strict",
            separation_mode="subroformer_eco_4stem_48k",
            strict_neural=True,
            b2_config=b2_env,
            cache_dir=empty_cache,
            s3_client=_FakeS3({("test-bucket", "in/mix.wav"): src_bytes}),
        )
    assert created_tmp_dirs and all(not p.exists() for p in created_tmp_dirs)

    # 2. strict_neural=False falls back cleanly with honest metadata + license notice
    fb_s3 = _FakeS3({("test-bucket", "in/mix.wav"): src_bytes})
    fb_res = execute_modal_stem_separation(
        b2_source_key="in/mix.wav",
        b2_output_prefix="out/eco_fb",
        separation_mode="subroformer_eco_4stem_48k",
        strict_neural=False,
        b2_config=b2_env,
        cache_dir=empty_cache,
        s3_client=fb_s3,
    )
    assert fb_res["is_fallback"] is True
    assert fb_res["model_mode"] == "dsp_midside_subroformer_eco_fallback"
    assert fb_res["checkpoint"] == MODAL_SUBROFORMER_ECO_REPO
    assert "MUSDB18-HQ" in fb_res["dataset_license_notice"]
    assert all(
        k in fb_res["stems_b2_keys"] for k in ("vocals", "drums", "bass", "other", "instrumental")
    )

    # 3. Mocked subroformer.inference.engine executes Eco checkpoint & sums instrumental
    cache_dir = tmp_path / "populated_cache"
    eco_ckpt = cache_dir / "subroformer-eco" / "weights" / "subroformer_eco_final_v2.safetensors"
    eco_ckpt.parent.mkdir(parents=True)
    eco_ckpt.write_bytes(b"ramen-weights")
    base_cfg = cache_dir / "subroformer" / "configs" / "sbroformer_base_4stem.yaml"
    base_cfg.parent.mkdir(parents=True)
    base_cfg.write_text("audio:\n  sample_rate: 48000\n", encoding="utf-8")

    captured_call: dict[str, Any] = {}
    fake_engine = types.ModuleType("subroformer.inference.engine")

    def _fake_separate_file(
        cfg_path: str,
        ckpt_path: str,
        input_path: str,
        out_dir: str,
        **kwargs: Any,
    ) -> list[str]:
        captured_call["cfg_path"] = Path(cfg_path)
        captured_call["ckpt_path"] = Path(ckpt_path)
        captured_call["kwargs"] = kwargs
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for idx, stem in enumerate(("vocals", "drums", "bass", "other"), start=1):
            p = _make_wav(out / f"{stem}.wav", duration_sec=0.5, freq_hz=110.0 * idx)
            written.append(str(p))
        return written

    fake_engine.separate_file = _fake_separate_file  # type: ignore[attr-defined]
    real_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "subroformer.inference.engine":
            return fake_engine
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)

    gpu_s3 = _FakeS3({("test-bucket", "in/mix.wav"): src_bytes})
    gpu_res = execute_modal_stem_separation(
        b2_source_key="in/mix.wav",
        b2_output_prefix="out/eco_gpu",
        separation_mode="subroformer_eco_4stem_48k",
        strict_neural=True,
        b2_config=b2_env,
        cache_dir=cache_dir,
        s3_client=gpu_s3,
    )
    assert captured_call["ckpt_path"] == eco_ckpt
    assert captured_call["cfg_path"] == base_cfg
    assert captured_call["kwargs"]["local_files_only"] is True
    assert gpu_res["is_fallback"] is False
    assert gpu_res["model_mode"] == "subroformer_eco_4stem_48k_gpu"
    assert gpu_res["checkpoint"] == MODAL_SUBROFORMER_ECO_REPO
    assert "MUSDB18-HQ" in gpu_res["dataset_license_notice"]
    assert all(
        k in gpu_res["stems_b2_keys"] for k in ("vocals", "drums", "bass", "other", "instrumental")
    )
    zip_meta = gpu_s3.metadata[("test-bucket", "out/eco_gpu/stems.zip")]
    assert "MUSDB18-HQ" in zip_meta["Metadata"]["dataset_license_notice"]
    assert all(not p.exists() for p in created_tmp_dirs)
