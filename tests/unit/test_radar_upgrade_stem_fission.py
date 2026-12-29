"""Deterministic offline unit tests for Radar Upgrade PR: Meta FAIR Stem Fission.

Verifies:
- Commercial MIT license metadata, repo ID (`facebook/stem-fission`), pinned git ref (`c8c32fd`),
  7 GB bf16 VRAM fit on NVIDIA L4 (24 GB), and 48 kHz stereo I/O support
- Additive `stem-fission` `.run_commands(...)` layer on `surgery_image` preserves all cached
  PyTorch / `SubRoformer` / `open_clip_torch>=4.2.1` layers and excludes banned dependencies
- `warmup_modal_weights.yml` and `swarm_dispatch.yml` expose Stem Fission with zero `schedule:`
- `seed_baseline.py` ranks `hf:facebook/stem-fission` #1 in `Stem Sep` as commercial
  `UPGRADE_TRIGGER` (`97.15`, delta `+11.65` vs incumbent)
- Mocked `stem_fission` 4-stem (`v1-Large`) & vocal dereverb (`dereverb-v1-Large`) execution,
  `strict_neural=True` guard, non-strict DSP fallback, B2 staging metadata, and `try/finally`
  scratch cleanup on both success and failure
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
    MODAL_STEM_FISSION_GIT_REF,
    MODAL_STEM_FISSION_LICENSE,
    MODAL_STEM_FISSION_MAX_VRAM_GB,
    MODAL_STEM_FISSION_MODELS,
    MODAL_STEM_FISSION_REPO,
    MODAL_WARMUP_TARGETS,
    execute_modal_stem_separation,
    execute_modal_warmup_weights,
    inspect_model_cache_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_wav(
    path: Path,
    *,
    duration_sec: float = 1.5,
    sample_rate: int = 48000,
    freq_hz: float = 220.0,
) -> Path:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    left = 0.28 * np.sin(2.0 * np.pi * freq_hz * t) + 0.12 * np.sin(2.0 * np.pi * 660.0 * t)
    right = 0.28 * np.sin(2.0 * np.pi * freq_hz * t) + 0.12 * np.sin(2.0 * np.pi * 880.0 * t)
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


def _populate_mock_stem_fission_cache(cache_root: Path, variant: str = "v1-Large") -> Path:
    sf_dir = cache_root / "stem-fission"
    sf_dir.mkdir(parents=True, exist_ok=True)
    if variant == "v1-Large":
        files = [
            "stem-fission-v1-Large-encoder-8045edcd.pt",
            "stem-fission-v1-Large-vocals-9b7b98a7.pt",
            "stem-fission-v1-Large-drums-d6cba0a7.pt",
            "stem-fission-v1-Large-bass-ebeedc44.pt",
        ]
    elif variant == "dereverb-v1-Large":
        files = [
            "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
            "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt",
        ]
    else:
        files = [
            "stem-fission-v1-Small-encoder-da2aaa09.pt",
            "stem-fission-v1-Small-separator-967e9642.pt",
        ]
    for name in files:
        (sf_dir / name).write_bytes(b"pt-weights")
    return sf_dir


def test_stem_fission_metadata_workflows_baseline_and_additive_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MIT metadata, L4 VRAM fit, baseline ranking, workflow safety & image layer order."""
    assert MODAL_STEM_FISSION_REPO == "facebook/stem-fission"
    assert MODAL_STEM_FISSION_LICENSE == "MIT"
    assert MODAL_STEM_FISSION_GIT_REF == "c8c32fd"
    assert MODAL_STEM_FISSION_MODELS == ("v1-Large", "v1-Small", "dereverb-v1-Large")
    assert MODAL_STEM_FISSION_MAX_VRAM_GB <= 7.0
    assert "stem_fission_4stem" in MODAL_SEPARATION_MODES
    assert "stem_fission_dereverb" in MODAL_SEPARATION_MODES
    assert "stem_fission" in MODAL_WARMUP_TARGETS

    # Verify seed_baseline ranks Stem Fission #1 in Stem Sep as commercial UPGRADE_TRIGGER
    payload = build_baseline_payload()
    by_id = {m["entity_id"]: m for m in payload["models"]}
    sf_row = by_id["hf:facebook/stem-fission"]
    assert sf_row["category"] == "Stem Sep"
    assert sf_row["rank_current"] == 1
    assert sf_row["license"] == "MIT"
    assert sf_row["is_noncommercial"] is False
    assert sf_row["commercial_allowed"] is True
    assert sf_row["upgrade_triggered"] is True
    assert sf_row["status_badge"] == "UPGRADE_TRIGGER"
    assert sf_row["l4_fit_score"] >= 80.0
    assert sf_row["license_score"] >= 72.0
    assert sf_row["delta_vs_incumbent"] >= 3.0
    assert sf_row["composite_score"] == pytest.approx(
        compute_composite_score(
            quality_score=98.5,
            l4_fit_score=95.0,
            license_score=98.0,
            velocity_score=96.0,
        )
    )
    assert sf_row["composite_score"] == pytest.approx(97.15)
    assert sf_row["delta_vs_incumbent"] == pytest.approx(11.65)

    # Verify workflows remain strictly event-driven (zero schedule:) and expose Stem Fission
    warmup_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml").read_text(
            encoding="utf-8"
        )
    )
    warmup_triggers = warmup_wf.get("on", warmup_wf.get(True, {}))
    assert "schedule" not in warmup_triggers
    assert "stem_fission" in warmup_triggers["workflow_dispatch"]["inputs"]["target"]["options"]
    assert len(warmup_triggers["workflow_dispatch"]["inputs"]) <= 25

    dispatch_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml").read_text(encoding="utf-8")
    )
    dispatch_triggers = dispatch_wf.get("on", dispatch_wf.get(True, {}))
    assert "schedule" not in dispatch_triggers
    sep_options = dispatch_triggers["workflow_dispatch"]["inputs"]["separation_mode"]["options"]
    assert "stem_fission_4stem" in sep_options
    assert "stem_fission_dereverb" in sep_options
    assert len(dispatch_triggers["workflow_dispatch"]["inputs"]) <= 25

    # Verify additive surgery_image layer order preserves all existing cached layers verbatim
    recorded_ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _RecImg:
        def apt_install(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("apt_install", args, kwargs))
            return self

        def pip_install(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("pip_install", args, kwargs))
            return self

        def run_commands(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("run_commands", args, kwargs))
            return self

        def add_local_python_source(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_python_source", args, kwargs))
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_dir", args, kwargs))
            return self

        def add_local_file(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_file", args, kwargs))
            return self

    class _FakeImgCls:
        @staticmethod
        def debian_slim(python_version: str = "3.12") -> _RecImg:
            assert python_version == "3.12"
            return _RecImg()

    class _FakeModal:
        Image = _FakeImgCls

    monkeypatch.setattr(modal_worker_module, "modal", _FakeModal)
    _ = modal_worker_module._build_modal_surgery_image()

    op_names = [op for op, _, _ in recorded_ops]
    sub_idx = next(
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "run_commands" and any("archimickey/SubRoformer.git" in str(a) for a in args)
    )
    clap2_idx = next(
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "run_commands" and any("open_clip_torch>=4.2.1" in str(a) for a in args)
    )
    sf_idx = next(
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "run_commands"
        and any("facebookresearch/stem-fission.git@c8c32fd" in str(a) for a in args)
    )
    local_src_idx = op_names.index("add_local_python_source")
    assert sub_idx < clap2_idx < sf_idx < local_src_idx

    sf_cmds = " ".join(str(a) for a in recorded_ops[sf_idx][1])
    assert "--no-deps" in sf_cmds
    assert "from stem_fission import StemSeparator, load_audio, save_wav" in sf_cmds
    for banned in (
        "tensorflow",
        "yt-dlp",
        "madmom",
        "crepe",
        "paddlepaddle",
        "chromadb",
        "torchcodec",
    ):
        assert banned.lower() not in sf_cmds.lower()


def test_stem_fission_warmup_checkpoint_checks_and_mocked_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify warmup caching, incomplete-weight checks, and mocked 4-stem + dereverb inference."""
    cache_root = tmp_path / "models_cache"
    downloaded: list[tuple[str, Path]] = []
    commit_count = 0

    class _SpyVol:
        def commit(self) -> None:
            nonlocal commit_count
            commit_count += 1

    def _fake_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        downloaded.append((repo_id, dest))
        _populate_mock_stem_fission_cache(dest.parent, variant="v1-Large")
        _populate_mock_stem_fission_cache(dest.parent, variant="dereverb-v1-Large")

    inv = execute_modal_warmup_weights(
        target="stem_fission",
        cache_dir=cache_root,
        volume=_SpyVol(),
        hf_downloader=_fake_dl,
    )
    assert commit_count == 1
    assert downloaded == [(MODAL_STEM_FISSION_REPO, cache_root / "stem-fission")]
    assert inv["warmup_results"] == {"stem_fission": "cached"}
    assert inv["models"]["stem_fission"]["cached"] is True
    assert inv["models"]["stem_fission"]["repo_id"] == "facebook/stem-fission"
    assert "MIT" in inv["models"]["stem_fission"]["license_notice"]

    empty_inv = inspect_model_cache_inventory(tmp_path / "empty_cache")
    assert empty_inv["models"]["stem_fission"]["cached"] is False

    # Missing encoder / missing part MUST fail gracefully without importing stem_fission
    src_wav = _make_wav(tmp_path / "song_48k.wav", duration_sec=1.0, sample_rate=48000)
    partial_cache = tmp_path / "partial_cache"
    partial_dir = partial_cache / "stem-fission"
    partial_dir.mkdir(parents=True)
    (partial_dir / "stem-fission-v1-Large-vocals-9b7b98a7.pt").write_bytes(b"v")
    stems_none, reason = modal_worker_module._try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_4stem",
        out_dir=tmp_path / "out_partial",
        cache_dir=partial_cache,
    )
    assert stems_none is None
    assert reason is not None and reason.startswith("stem_fission_encoder_missing:")

    (partial_dir / "stem-fission-v1-Large-encoder-8045edcd.pt").write_bytes(b"e")
    stems_none, reason = modal_worker_module._try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_4stem",
        out_dir=tmp_path / "out_missing_parts",
        cache_dir=partial_cache,
    )
    assert stems_none is None
    assert reason == "stem_fission_parts_missing:drums,bass"

    # Mock `stem_fission` module for both v1-Large 4-stem and dereverb-v1-Large
    seen_calls: list[dict[str, Any]] = []

    class _FakeSeparator:
        def __init__(self, variant: str, stems: list[str] | None, quality: str) -> None:
            self.variant = variant
            self.stems = stems
            self.quality = quality

        @classmethod
        def from_pretrained(
            cls,
            model_name: str,
            *,
            stems: list[str] | None = None,
            weights_dir: str | None = None,
            quality: str = "highest",
        ) -> _FakeSeparator:
            seen_calls.append(
                {
                    "model_name": model_name,
                    "stems": stems,
                    "weights_dir": weights_dir,
                    "quality": quality,
                }
            )
            assert weights_dir == str(cache_root / "stem-fission")
            return cls(model_name, stems, quality)

        def separate(self, waveform: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
            assert sample_rate == 48000
            if self.variant == "dereverb-v1-Large":
                return {
                    "vocals": waveform * 0.8,
                    "reverb": waveform * 0.2,
                }
            return {
                "vocals": waveform * 0.25,
                "drums": waveform * 0.25,
                "bass": waveform * 0.25,
                "other": waveform * 0.25,
            }

    def _fake_load_audio(path_str: str) -> tuple[np.ndarray, int]:
        arr, sr = sf.read(path_str, dtype="float32", always_2d=True)
        return arr.T, int(sr)

    def _fake_save_wav(path_str: str, tensor: np.ndarray, sample_rate: int) -> None:
        sf.write(path_str, tensor.T, sample_rate, subtype="FLOAT", format="WAV")

    fake_sf_mod = types.SimpleNamespace(
        StemSeparator=_FakeSeparator,
        load_audio=_fake_load_audio,
        save_wav=_fake_save_wav,
    )
    orig_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "stem_fission":
            return fake_sf_mod
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)

    out_4stem = tmp_path / "out_4stem"
    stems_4, err_4 = modal_worker_module._try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_4stem",
        out_dir=out_4stem,
        cache_dir=cache_root,
    )
    assert err_4 is None
    assert stems_4 is not None
    assert set(stems_4.keys()) == {"vocals", "drums", "bass", "other", "instrumental"}
    inst_info = sf.info(str(stems_4["instrumental"]))
    assert inst_info.samplerate == 48000
    assert inst_info.channels == 2

    out_derev = tmp_path / "out_derev"
    stems_d, err_d = modal_worker_module._try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_dereverb",
        out_dir=out_derev,
        cache_dir=cache_root,
    )
    assert err_d is None
    assert stems_d is not None
    assert set(stems_d.keys()) == {"vocals", "reverb", "instrumental"}
    assert seen_calls[0]["model_name"] == "v1-Large"
    assert seen_calls[1]["model_name"] == "dereverb-v1-Large"


def test_execute_modal_stem_separation_stem_fission_strict_fallback_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify strict_neural guard, fallback, B2 zip metadata & try/finally scratch cleanup."""
    src_wav = _make_wav(tmp_path / "club_48k.wav", duration_sec=1.0, sample_rate=48000)
    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-sf",
        "access_key_id": "key-sf",
        "secret_access_key": "secret-sf",
    }
    fake_s3 = _FakeS3({("audio-swarm-sf", "staging/sf/club.wav"): src_wav.read_bytes()})

    created_dirs: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def _tracking_mkdtemp(prefix: str = "") -> str:
        d = real_mkdtemp(prefix=prefix)
        created_dirs.append(Path(d))
        return d

    monkeypatch.setattr(tempfile, "mkdtemp", _tracking_mkdtemp)

    # 1. strict_neural=True raises cleanly and wipes scratch directory
    with pytest.raises(modal_worker_module.StrictNeuralExecutionError, match="stem-fission"):
        execute_modal_stem_separation(
            b2_source_key="staging/sf/club.wav",
            b2_output_prefix="stems/sf/strict",
            separation_mode="stem_fission_4stem",
            strict_neural=True,
            b2_config=b2_cfg,
            cache_dir=tmp_path / "empty_cache",
            s3_client=fake_s3,
        )
    assert created_dirs and all(not d.exists() for d in created_dirs)

    # 2. strict_neural=False falls back honestly with MIT license notice and wipes scratch dir
    created_dirs.clear()
    fb_res = execute_modal_stem_separation(
        b2_source_key="staging/sf/club.wav",
        b2_output_prefix="stems/sf/fb",
        separation_mode="stem_fission_4stem",
        strict_neural=False,
        b2_config=b2_cfg,
        cache_dir=tmp_path / "empty_cache",
        s3_client=fake_s3,
    )
    assert fb_res["is_fallback"] is True
    assert fb_res["model_mode"] == "dsp_midside_stem_fission_fallback"
    assert fb_res["checkpoint"] == "facebook/stem-fission"
    assert "MIT" in fb_res["dataset_license_notice"]
    assert set(fb_res["stems_b2_keys"].keys()) == {
        "vocals",
        "drums",
        "bass",
        "other",
        "instrumental",
    }
    assert created_dirs and all(not d.exists() for d in created_dirs)

    # 3. Mocked neural runner returns stem_fission_v1_large_gpu & commits zip metadata
    created_dirs.clear()

    def _mock_runner(
        src: Path, mode: str, out_dir: Path, _cache: Path
    ) -> tuple[dict[str, Path], None]:
        assert mode == "stem_fission_4stem"
        stems: dict[str, Path] = {}
        for role in ("vocals", "drums", "bass", "other", "instrumental"):
            p = out_dir / f"{role}.wav"
            p.write_bytes(src.read_bytes())
            stems[role] = p
        return stems, None

    gpu_res = execute_modal_stem_separation(
        b2_source_key="staging/sf/club.wav",
        b2_output_prefix="stems/sf/gpu",
        separation_mode="stem_fission_4stem",
        strict_neural=True,
        b2_config=b2_cfg,
        cache_dir=tmp_path / "cache_ok",
        s3_client=fake_s3,
        separator_runner=_mock_runner,
    )
    assert gpu_res["is_fallback"] is False
    assert gpu_res["model_mode"] == "stem_fission_v1_large_gpu"
    assert gpu_res["checkpoint"] == "facebook/stem-fission"
    assert "14.97 dB" in gpu_res["dataset_license_notice"]
    zip_meta = fake_s3.metadata[("audio-swarm-sf", "stems/sf/gpu/stems.zip")]["Metadata"]
    assert "MIT-licensed" in zip_meta["dataset_license_notice"]
    assert created_dirs and all(not d.exists() for d in created_dirs)

    # 4. Dereverb runner returns stem_fission_dereverb_gpu
    created_dirs.clear()

    def _mock_dereverb(
        src: Path, mode: str, out_dir: Path, _cache: Path
    ) -> tuple[dict[str, Path], None]:
        assert mode == "stem_fission_dereverb"
        stems: dict[str, Path] = {}
        for role in ("vocals", "reverb", "instrumental"):
            p = out_dir / f"{role}.wav"
            p.write_bytes(src.read_bytes())
            stems[role] = p
        return stems, None

    derev_res = execute_modal_stem_separation(
        b2_source_key="staging/sf/club.wav",
        b2_output_prefix="stems/sf/dereverb",
        separation_mode="stem_fission_dereverb",
        strict_neural=True,
        b2_config=b2_cfg,
        cache_dir=tmp_path / "cache_ok",
        s3_client=fake_s3,
        separator_runner=_mock_dereverb,
    )
    assert derev_res["is_fallback"] is False
    assert derev_res["model_mode"] == "stem_fission_dereverb_gpu"
    assert set(derev_res["stems_b2_keys"].keys()) == {"vocals", "reverb", "instrumental"}
    assert created_dirs and all(not d.exists() for d in created_dirs)
