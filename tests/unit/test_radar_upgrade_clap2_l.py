"""Deterministic offline unit tests for Radar Upgrade PR: CLAP2-L (`laion/clap2-large-audioxl-s1B`).

Verifies:
- Commercial Apache-2.0 metadata, 32 kHz mono resample, <=30 s segment pooling, <=2.8 GB VRAM spec
- Additive `open_clip_torch>=4.2.1` layer on `surgery_image` preserves all cached base layers
  and strictly avoids `LAION-AI/clap2` banned dependencies (`tensorflow`, `yt-dlp`, `torchcrepe`)
- `warmup_modal_weights.yml` exposes `clap2_l` with zero `schedule:` triggers
- Mocked `open_clip` & B2 scoring, `try/finally` scratch cleanup on success & failure,
  and deterministic offline fallback when weights or `open_clip` are unavailable
"""

from __future__ import annotations

import contextlib
import re
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

import packages.orchestrator.adversarial_critic as critic_mod
import packages.workers.modal_worker as modal_worker_module
from packages.orchestrator import (
    CLAP2_HF_REPO_ID,
    CLAP2_LICENSE,
    CLAP2_MAX_SEGMENT_SEC,
    CLAP2_MODEL_ID,
    CLAP2_SAMPLE_RATE_HZ,
    compute_clap2_metrics,
    evaluate_adversarial_critic,
)
from packages.workers import (
    MODAL_CLAP2_FUNCTION_NAME,
    MODAL_CLAP2_LICENSE,
    MODAL_CLAP2_MAX_VRAM_GB,
    MODAL_CLAP2_REPO,
    MODAL_WARMUP_TARGETS,
    execute_modal_clap2_score,
    execute_modal_warmup_weights,
    inspect_model_cache_inventory,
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
    left = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    right = 0.25 * np.sin(2.0 * np.pi * (freq_hz * 1.12) * t)
    stereo = np.column_stack([left, right]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sample_rate, subtype="PCM_16", format="WAV")
    return path


class _FakeS3:
    def __init__(self, initial: dict[tuple[str, str], bytes]) -> None:
        self.objects = dict(initial)

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])


def _build_fake_open_clip(
    *,
    seen_segment_paths: list[str],
    seen_prompts: list[str],
    seen_model_refs: list[str],
    fail_encode: bool = False,
) -> tuple[Any, Any]:
    class _FakeModel:
        def eval(self) -> None:
            return None

        def encode_audio(self, batch: dict[str, Any], normalize: bool = True) -> np.ndarray:
            assert normalize is True
            if fail_encode:
                raise RuntimeError("simulated clap2 encode failure")
            path_tag = str(batch["path"][0])
            if "anchor" in path_tag:
                return np.array([0.8, 0.6, 0.0], dtype=np.float32)
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

        def encode_text(self, tokens: list[str], normalize: bool = True) -> np.ndarray:
            assert normalize is True
            seen_prompts.extend(tokens)
            return np.array([0.6, 0.8, 0.0], dtype=np.float32)

    def _preprocess_factory() -> Any:
        def _proc(audio_file: str) -> dict[str, np.ndarray]:
            seen_segment_paths.append(audio_file)
            info = sf.info(audio_file)
            assert info.samplerate == CLAP2_SAMPLE_RATE_HZ
            assert info.channels == 1
            return {"path": np.array([audio_file])}

        return _proc

    def _create_model(model_ref: str) -> tuple[_FakeModel, Any]:
        seen_model_refs.append(model_ref)
        return _FakeModel(), _preprocess_factory

    def _get_tokenizer(_model_ref: str) -> Any:
        return lambda texts: list(texts)

    fake_open_clip = types.SimpleNamespace(
        create_model_from_pretrained=_create_model,
        get_tokenizer=_get_tokenizer,
    )
    fake_torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
    return fake_open_clip, fake_torch


def test_clap2_metadata_workflow_and_surgery_additive_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Apache-2.0 metadata, warmup target, additive image layer & zero banned deps."""
    assert CLAP2_HF_REPO_ID == MODAL_CLAP2_REPO == "laion/clap2-large-audioxl-s1B"
    assert CLAP2_LICENSE == MODAL_CLAP2_LICENSE == "Apache-2.0"
    assert MODAL_CLAP2_MAX_VRAM_GB <= 2.8
    assert CLAP2_SAMPLE_RATE_HZ == 32000
    assert CLAP2_MAX_SEGMENT_SEC == 30.0
    assert "clap2_l" in MODAL_WARMUP_TARGETS
    assert "clap2_l" not in ("roformer", "subroformer", "ace_step_xl_turbo")

    warmup_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml").read_text(
            encoding="utf-8"
        )
    )
    triggers = warmup_wf.get("on", warmup_wf.get(True, {}))
    assert "schedule" not in triggers
    assert "clap2_l" in triggers["workflow_dispatch"]["inputs"]["target"]["options"]
    assert len(triggers["workflow_dispatch"]["inputs"]) <= 25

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
    local_src_idx = op_names.index("add_local_python_source")
    assert sub_idx < clap2_idx < local_src_idx

    clap2_cmds = " ".join(str(a) for a in recorded_ops[clap2_idx][1])
    assert "import open_clip" in clap2_cmds
    for banned in (
        "tensorflow",
        "yt-dlp",
        "madmom",
        "crepe",
        "paddlepaddle",
        "chromadb",
        "LAION-AI/clap2",
    ):
        assert banned.lower() not in clap2_cmds.lower()

    worker_src = (REPO_ROOT / "packages" / "workers" / "modal_worker.py").read_text(
        encoding="utf-8"
    )
    assert re.search(
        r"score_clap2_similarity_modal\s*=\s*app\.function\([^)]*image=surgery_image",
        worker_src,
        flags=re.DOTALL,
    )
    assert MODAL_CLAP2_FUNCTION_NAME == "score_clap2_similarity"


def test_clap2_segment_pooling_resample_prompt_norm_and_scratch_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify 48k->32k mono resample, 34s track -> 2 segments, prompt norm & finally cleanup."""
    assert (
        critic_mod._normalize_clap2_text_prompt("UK GARAGE CLUB ROLLER") == "uk garage club roller"
    )
    assert critic_mod._normalize_clap2_text_prompt("Warm UKG bass.") == "Warm UKG bass."

    cand_34s = _make_wav(tmp_path / "cand_long.wav", duration_sec=34.0, sample_rate=48000)
    anchor_2s = _make_wav(tmp_path / "anchor.wav", duration_sec=2.0, sample_rate=48000)
    cache_root = tmp_path / "models_cache"
    (cache_root / "clap2-l").mkdir(parents=True)
    (cache_root / "clap2-l" / "open_clip_pytorch_model.safetensors").write_bytes(b"weights")

    created_dirs: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def _tracking_mkdtemp(prefix: str = "") -> str:
        d = real_mkdtemp(prefix=prefix)
        created_dirs.append(Path(d))
        return d

    monkeypatch.setattr(critic_mod.tempfile, "mkdtemp", _tracking_mkdtemp)

    seen_segs: list[str] = []
    seen_prompts: list[str] = []
    seen_refs: list[str] = []
    fake_open_clip, fake_torch = _build_fake_open_clip(
        seen_segment_paths=seen_segs,
        seen_prompts=seen_prompts,
        seen_model_refs=seen_refs,
    )

    a_sim, t_sim = critic_mod._score_clap2_open_clip(
        cand_34s,
        anchor_audio_path=anchor_2s,
        text_prompt="PUNCHY UK GARAGE ROLLER",
        cache_dir=cache_root,
        open_clip_module=fake_open_clip,
        torch_module=fake_torch,
    )
    assert seen_refs == [f"local-dir:{cache_root / 'clap2-l'}"]
    assert len([p for p in seen_segs if "cand_long" in p]) == 2  # 30s + 4s
    assert len([p for p in seen_segs if "anchor" in p]) == 1
    assert seen_prompts == ["punchy uk garage roller"]
    assert a_sim == pytest.approx(0.8)
    assert t_sim == pytest.approx(0.6)
    assert created_dirs and all(not d.exists() for d in created_dirs)

    # Confirm try/finally wipes scratch dir even when inference throws
    created_dirs.clear()
    failing_oc, failing_torch = _build_fake_open_clip(
        seen_segment_paths=[],
        seen_prompts=[],
        seen_model_refs=[],
        fail_encode=True,
    )
    with pytest.raises(RuntimeError, match="simulated clap2 encode failure"):
        critic_mod._score_clap2_open_clip(
            anchor_2s,
            cache_dir=cache_root,
            open_clip_module=failing_oc,
            torch_module=failing_torch,
        )
    assert created_dirs and all(not d.exists() for d in created_dirs)


def test_clap2_metrics_critic_warmup_and_modal_worker_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify warmup inventory, compute_clap2_metrics live+fallback, and Modal B2 scoring."""
    cache_root = tmp_path / "models_cache"
    downloaded: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        downloaded.append((repo_id, dest))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "open_clip_pytorch_model.safetensors").write_bytes(b"clap2")

    inv = execute_modal_warmup_weights(
        target="clap2_l",
        cache_dir=cache_root,
        hf_downloader=_fake_dl,
    )
    assert downloaded == [(MODAL_CLAP2_REPO, cache_root / "clap2-l")]
    assert inv["warmup_results"] == {"clap2_l": "cached"}
    assert inv["models"]["clap2_l"]["cached"] is True
    assert inv["models"]["clap2_l"]["repo_id"] == "laion/clap2-large-audioxl-s1B"
    assert "Apache-2.0" in inv["models"]["clap2_l"]["license_notice"]

    empty_inv = inspect_model_cache_inventory(tmp_path / "empty_cache")
    assert empty_inv["models"]["clap2_l"]["cached"] is False

    cand_wav = _make_wav(tmp_path / "cand.wav", duration_sec=2.0, freq_hz=330.0)
    anchor_wav = _make_wav(tmp_path / "anchor.wav", duration_sec=2.0, freq_hz=440.0)

    # 1. Offline fallback when cache is absent
    fb = compute_clap2_metrics(
        cand_wav,
        anchor_audio_path=anchor_wav,
        text_prompt="uk garage",
        cache_dir=tmp_path / "empty_cache",
    )
    assert fb.model_id == CLAP2_MODEL_ID
    assert fb.source == "deterministic_spectral_fallback"

    # 2. Mocked real open_clip path when cache_dir/clap2-l exists
    fake_oc, fake_torch = _build_fake_open_clip(
        seen_segment_paths=[],
        seen_prompts=[],
        seen_model_refs=[],
    )
    orig_import = critic_mod.importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "open_clip":
            return fake_oc
        if name == "torch":
            return fake_torch
        return orig_import(name, package)

    monkeypatch.setattr(critic_mod.importlib, "import_module", _mock_import)
    live = compute_clap2_metrics(
        cand_wav,
        anchor_audio_path=anchor_wav,
        text_prompt="uk garage roller",
        cache_dir=cache_root,
    )
    assert live.source == "clap2_l_open_clip"
    assert live.anchor_sim == pytest.approx(0.8)
    assert live.text_sim == pytest.approx(0.6)

    critique = evaluate_adversarial_critic(
        cand_wav,
        target_genre="uk_garage",
        is_private_unreleased=True,
        anchor_audio_path=anchor_wav,
        text_prompt="uk garage roller",
        clap2_cache_dir=cache_root,
    )
    assert critique.clap2_metrics is not None
    assert critique.clap2_metrics.source == "clap2_l_open_clip"

    # 3. Modal worker B2 wrapper + guaranteed cleanup
    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-clap2",
        "access_key_id": "key-c2",
        "secret_access_key": "secret-c2",
    }
    fake_s3 = _FakeS3(
        {
            ("audio-swarm-clap2", "staging/cand.wav"): cand_wav.read_bytes(),
            ("audio-swarm-clap2", "staging/anchor.wav"): anchor_wav.read_bytes(),
        }
    )
    res = execute_modal_clap2_score(
        b2_candidate_key="staging/cand.wav",
        b2_anchor_key="staging/anchor.wav",
        text_prompt="uk garage club mix",
        b2_config=b2_cfg,
        cache_dir=cache_root,
        s3_client=fake_s3,
    )
    assert res["model_mode"] == "clap2_l_open_clip"
    assert res["is_fallback"] is False
    assert res["license"] == "Apache-2.0"
    assert res["vram_budget_gb"] == pytest.approx(2.8)
    assert res["sample_rate_internal_hz"] == 32000
    assert res["max_segment_sec"] == 30.0
    assert res["anchor_sim"] == pytest.approx(0.8)
    assert res["text_sim"] == pytest.approx(0.6)
