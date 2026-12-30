"""Deterministic offline unit tests for the LavaSR v2 commercial upgrade (`YatharthS/LavaSR`).

Covers:
- Verified Hugging Face repo ID (`YatharthS/LavaSR`, fixing previous GitHub-slug bug),
  Apache-2.0 license, <500 MB VRAM budget, and `MODAL_WARMUP_TARGETS` registration.
- `warmup_modal_weights.yml` (`lavasr_v2`, zero `schedule:`, <=25 inputs) and `deploy_modal.yml`
  (`packages/workers/stemfx_bridge.py` auto-deploy path, zero `schedule:`).
- Additive `surgery_image` `.run_commands(...)` layer strictly after `stem-fission` and before
  `add_local_python_source("packages")` with `--no-deps`, pinned SHAs, and zero banned packages.
- Warmup caching & inventory, `LavaEnhance2` v2 invocation, `1.28s` batch-padding trim, strict
  vocal-stem-only guard, honest `is_fallback`/`fallback_reason` reporting, and `try/finally`
  scratch cleanup in `execute_modal_lavasr_vocal_restore`.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from packages.workers import modal_worker as modal_worker_module
from packages.workers.modal_worker import (
    MODAL_LAVASR_GIT_REF,
    MODAL_LAVASR_LICENSE,
    MODAL_LAVASR_MAX_VRAM_GB,
    MODAL_LAVASR_REPO,
    MODAL_LAVASR_VOCOS_GIT_REF,
    MODAL_WARMUP_TARGETS,
    execute_modal_lavasr_vocal_restore,
    execute_modal_warmup_weights,
)
from packages.workers.stemfx_bridge import (
    LAVASR_CACHE_SUBDIR,
    LAVASR_GITHUB_URL,
    LAVASR_LICENSE,
    LAVASR_MAX_VRAM_MB,
    LAVASR_REPO_ID,
    LavaSRVocalStemOnlyError,
    restore_vocal_stem_lavasr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    duration_sec: float = 0.5,
) -> Path:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([sig, sig])
    sf.write(str(path), stereo, sample_rate, subtype="PCM_24", format="WAV")
    return path


def _populate_fake_lavasr_v2_cache(cache_root: Path) -> Path:
    model_dir = cache_root / LAVASR_CACHE_SUBDIR
    (model_dir / "denoiser").mkdir(parents=True, exist_ok=True)
    (model_dir / "enhancer_v2").mkdir(parents=True, exist_ok=True)
    (model_dir / "denoiser" / "denoiser.bin").write_bytes(b"denoiser")
    (model_dir / "enhancer_v2" / "pytorch_model.bin").write_bytes(b"enhancer-v2")
    (model_dir / "enhancer_v2" / "config.yaml").write_text("backbone: vocos\n", encoding="utf-8")
    return model_dir


def test_lavasr_v2_constants_workflows_and_additive_surgery_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HF repo ID fix, Apache-2.0 metadata, workflow wiring, and Modal layer order."""
    assert LAVASR_REPO_ID == MODAL_LAVASR_REPO == "YatharthS/LavaSR"
    assert LAVASR_GITHUB_URL == "https://github.com/ysharma3501/LavaSR"
    assert LAVASR_LICENSE == MODAL_LAVASR_LICENSE == "Apache-2.0"
    assert LAVASR_MAX_VRAM_MB == 500
    assert MODAL_LAVASR_MAX_VRAM_GB <= 0.5
    assert "lavasr_v2" in MODAL_WARMUP_TARGETS

    warmup_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml").read_text(
            encoding="utf-8"
        )
    )
    warmup_triggers = warmup_wf.get("on", warmup_wf.get(True, {}))
    assert "schedule" not in warmup_triggers
    assert "lavasr_v2" in warmup_triggers["workflow_dispatch"]["inputs"]["target"]["options"]
    assert len(warmup_triggers["workflow_dispatch"]["inputs"]) <= 25

    deploy_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "deploy_modal.yml").read_text(encoding="utf-8")
    )
    deploy_triggers = deploy_wf.get("on", deploy_wf.get(True, {}))
    assert "schedule" not in deploy_triggers
    assert "packages/workers/stemfx_bridge.py" in deploy_triggers["push"]["paths"]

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
    lava_idx = next(
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "run_commands"
        and any(f"ysharma3501/LavaSR.git@{MODAL_LAVASR_GIT_REF}" in str(a) for a in args)
    )
    local_src_idx = op_names.index("add_local_python_source")
    assert sub_idx < clap2_idx < sf_idx < lava_idx < local_src_idx

    lava_cmds = " ".join(str(a) for a in recorded_ops[lava_idx][1])
    assert "--no-deps" in lava_cmds
    assert "encodec==0.1.1" in lava_cmds
    assert f"langtech-bsc/vocos.git@{MODAL_LAVASR_VOCOS_GIT_REF}" in lava_cmds
    assert "from LavaSR.model import LavaEnhance2" in lava_cmds
    for banned in (
        "tensorflow",
        "yt-dlp",
        "madmom",
        "crepe",
        "paddlepaddle",
        "chromadb",
        "torchcodec",
    ):
        assert banned not in lava_cmds.lower()


def test_lavasr_v2_warmup_and_mocked_lavaenhance2_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify warmup cache, LavaEnhance2 API contract, 1.28s trim, and fallback reasons."""
    cache_root = tmp_path / "models_cache"
    downloaded: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        downloaded.append((repo_id, dest))
        (dest / "denoiser").mkdir(parents=True, exist_ok=True)
        (dest / "enhancer_v2").mkdir(parents=True, exist_ok=True)
        (dest / "denoiser" / "denoiser.bin").write_bytes(b"d")
        (dest / "enhancer_v2" / "pytorch_model.bin").write_bytes(b"e")
        (dest / "enhancer_v2" / "config.yaml").write_text("backbone: vocos\n", encoding="utf-8")

    class _FakeVolume:
        def __init__(self) -> None:
            self.committed = False

        def commit(self) -> None:
            self.committed = True

    vol = _FakeVolume()
    inv = execute_modal_warmup_weights(
        "lavasr_v2",
        cache_dir=cache_root,
        volume=vol,
        hf_downloader=_fake_dl,
    )
    assert downloaded == [("YatharthS/LavaSR", cache_root / "lavasr-v2")]
    assert vol.committed is True
    assert inv["volume_committed"] is True
    assert inv["models"]["lavasr_v2"]["cached"] is True
    assert inv["models"]["lavasr_v2"]["repo_id"] == "YatharthS/LavaSR"

    # Mock LavaSR.model.LavaEnhance2 returning padded 1.28s buffer (61,440 samples @ 48 kHz)
    calls: list[dict[str, Any]] = []

    class _FakeLavaEnhance2:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            calls.append({"init_path": model_path, "device": device})

        def load_audio(self, file_path: str, input_sr: int = 16000) -> tuple[np.ndarray, int]:
            calls.append({"load_path": file_path, "input_sr": input_sr})
            return np.zeros((1, 8000), dtype=np.float32), input_sr

        def enhance(
            self,
            wav: Any,
            enhance: bool = True,
            denoise: bool = True,
            batch: bool = False,
        ) -> np.ndarray:
            calls.append(
                {
                    "shape": tuple(np.asarray(wav).shape),
                    "enhance": enhance,
                    "denoise": denoise,
                    "batch": batch,
                }
            )
            # Simulate LavaSR 1.28s batch padding (61,440 > 24,000 expected for 0.5s @ 48 kHz)
            t = np.linspace(0.0, 1.28, int(48000 * 1.28), endpoint=False)
            return (0.4 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)

    fake_pkg = types.ModuleType("LavaSR")
    fake_model_mod = types.ModuleType("LavaSR.model")
    fake_model_mod.LavaEnhance2 = _FakeLavaEnhance2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "LavaSR", fake_pkg)
    monkeypatch.setitem(sys.modules, "LavaSR.model", fake_model_mod)
    importlib.invalidate_caches()

    vocal_in = _write_synthetic_wav(
        tmp_path / "muffled_vocal.wav",
        sample_rate=16000,
        duration_sec=0.5,
    )
    out_wav = tmp_path / "restored_vocal_48k.wav"

    # Strict vocal-stem-only guard still blocks non-vocal stems and full mixes
    for bad_role in ("full_mix", "instrumental", "drums", "bass", "other"):
        with pytest.raises(LavaSRVocalStemOnlyError):
            restore_vocal_stem_lavasr(
                vocal_in,
                tmp_path / "blocked.wav",
                stem_role=bad_role,
                cache_dir=cache_root,
            )

    res = restore_vocal_stem_lavasr(
        vocal_in,
        out_wav,
        stem_role="vocals",
        cache_dir=cache_root,
        denoise=False,
        batch=True,
    )
    assert res.applied is True
    assert res.mode == "lavasr_v2_neural_gpu"
    assert res.checkpoint == "YatharthS/LavaSR"
    assert res.license == "Apache-2.0"
    assert res.is_fallback is False
    assert res.fallback_reason is None
    assert res.sample_rate == 48000
    assert calls[0]["init_path"] == str(cache_root / "lavasr-v2")
    assert calls[1]["input_sr"] == 16000
    assert calls[2]["enhance"] is True
    assert calls[2]["denoise"] is False
    assert calls[2]["batch"] is True

    # Confirm 1.28s padding was trimmed back to exact 0.5s (24,000 stereo frames @ 48 kHz)
    info = sf.info(str(out_wav))
    assert info.samplerate == 48000
    assert info.channels == 2
    assert info.frames == 24000

    # Incomplete cache must report honest fallback_reason instead of silent swallow
    incomplete_root = tmp_path / "incomplete_cache"
    (incomplete_root / LAVASR_CACHE_SUBDIR).mkdir(parents=True, exist_ok=True)
    fb_res = restore_vocal_stem_lavasr(
        vocal_in,
        tmp_path / "fb_vocal_48k.wav",
        stem_role="vocals",
        cache_dir=incomplete_root,
    )
    assert fb_res.is_fallback is True
    assert fb_res.mode == "lavasr_v2_offline_harmonic_fallback"
    assert fb_res.fallback_reason is not None
    assert "lavasr_v2_checkpoint_incomplete" in fb_res.fallback_reason

    # Verify runtime error inside LavaEnhance2 also records sanitized fallback_reason
    class _BrokenEnhance2(_FakeLavaEnhance2):
        def enhance(self, *args: Any, **kwargs: Any) -> np.ndarray:
            raise RuntimeError("mock_cuda_error")

    fake_model_mod.LavaEnhance2 = _BrokenEnhance2  # type: ignore[attr-defined]
    err_res = restore_vocal_stem_lavasr(
        vocal_in,
        tmp_path / "err_vocal_48k.wav",
        stem_role="acapella",
        cache_dir=cache_root,
    )
    assert err_res.is_fallback is True
    assert err_res.fallback_reason == "RuntimeError: mock_cuda_error"


def test_execute_modal_lavasr_vocal_restore_wires_options_and_cleans_scratch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify execute_modal_lavasr_vocal_restore forwards options and cleans temp dirs."""
    vocal_in = _write_synthetic_wav(tmp_path / "vocal_in.wav", sample_rate=16000, duration_sec=0.25)
    raw_bytes = vocal_in.read_bytes()
    created_dirs: list[Path] = []
    real_mkdtemp = modal_worker_module.tempfile.mkdtemp

    def _tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        d = Path(real_mkdtemp(*args, **kwargs))
        created_dirs.append(d)
        return str(d)

    monkeypatch.setattr(modal_worker_module.tempfile, "mkdtemp", _tracking_mkdtemp)

    class _FakeS3:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {
                ("audio-swarm-lavasr", "stems/vocals.wav"): raw_bytes
            }

        def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
            return {"ContentLength": len(self.objects[(Bucket, Key)])}

        def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
            Path(Filename).write_bytes(self.objects[(Bucket, Key)])

        def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: Any = None) -> None:
            self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    fake_s3 = _FakeS3()
    cache_root = tmp_path / "modal_cache"
    _populate_fake_lavasr_v2_cache(cache_root)

    payload = execute_modal_lavasr_vocal_restore(
        b2_vocal_key="stems/vocals.wav",
        b2_output_key="stems/vocals_48k.wav",
        stem_role="vocals",
        input_sr=16000,
        denoise=False,
        batch=True,
        b2_config={
            "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
            "bucket_name": "audio-swarm-lavasr",
            "access_key_id": "test-key",
            "secret_access_key": "test-secret",
        },
        cache_dir=cache_root,
        s3_client=fake_s3,
    )
    assert payload["checkpoint"] == "YatharthS/LavaSR"
    assert payload["license"] == "Apache-2.0"
    assert payload["sample_rate"] == 48000
    assert payload["is_fallback"] is True
    assert payload["fallback_reason"] is not None
    assert "LavaSR" in payload["fallback_reason"]
    assert payload["b2_output_key"] == "stems/vocals_48k.wav"
    assert ("audio-swarm-lavasr", "stems/vocals_48k.wav") in fake_s3.objects
    assert created_dirs and all(not d.exists() for d in created_dirs)
